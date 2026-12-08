"""Apple Silicon MLX backend ported from `photon_mlx` (bottom-up encoder + multi-head + trainer)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from ..schemas import AdapterConfig, FailedAttempt, HeadMeta, HeadSpec, SpanItem
from ..train.losses import (
    guard_focal_loss_mlx,
    recursive_consistency_loss_mlx,
    span_ranking_bce_loss_mlx,
)
from ..weights import load_weights as _load_weights_file
from ..weights import save_weights as _save_weights_file
from .backbone import BackboneProtocol, DummyBackbone, compute_level_valid_steps
from .protocol import (
    EncodedTextResult,
    GuardBackendResult,
    ScoreSpansBackendResult,
    TrainStepMetrics,
)

# ---------------------------------------------------------------------------
# Blocks ported from photon_mlx/blocks.py & photon_mlx/model.py
# ---------------------------------------------------------------------------


def precompute_rope_mlx(
    dim: int,
    max_len: int,
    theta: float = 1_000_000.0,
    *,
    scaling: str = "none",
    scale_factor: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Precompute `(cos, sin)` RoPE tables of shape `(max_len, dim // 2)`."""
    eff_theta = theta * (scale_factor ** (dim / (dim - 2))) if scaling == "ntk" else theta
    freqs = 1.0 / (float(eff_theta) ** (mx.arange(0, dim, 2).astype(mx.float32) / dim))
    t = mx.arange(max_len).astype(mx.float32)
    angles = t[:, None] * freqs[None, :]
    return mx.cos(angles), mx.sin(angles)


def _apply_rope_mlx(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply adjacent-pair rotary PE to `x` of shape `(B, H, T, D)`."""
    seq_len = x.shape[2]
    cos_t = cos[:seq_len].reshape(1, 1, seq_len, -1)
    sin_t = sin[:seq_len].reshape(1, 1, seq_len, -1)
    xr = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = xr[..., 0], xr[..., 1]
    o1 = x1 * cos_t - x2 * sin_t
    o2 = x1 * sin_t + x2 * cos_t
    return mx.stack([o1, o2], axis=-1).reshape(x.shape)


def _causal_mask_mlx(seq_len: int) -> mx.array:
    mask = mx.full((seq_len, seq_len), float("-inf"), dtype=mx.float32)
    return mx.triu(mask, k=1)


def _masked_mean_along_time_mlx(tensor: mx.array, valid_steps: mx.array) -> mx.array:
    """Masked mean pool along time axis of `(B, T, D)` tensor with zero-length safety."""
    seq_len = tensor.shape[1]
    pos = mx.arange(seq_len, dtype=mx.int32)[None, :]
    mask = (pos < valid_steps[:, None]).astype(mx.float32)
    masked_sum = mx.sum(tensor * mask[..., None], axis=1)
    denom = mx.maximum(mx.sum(mask, axis=1, keepdims=True), 1.0)
    return masked_sum / denom


class MlxAttention(nn.Module):
    """Multi-head / GQA self-attention ported from `photon_mlx.blocks.Attention`."""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = (
            self.k_proj(x)
            .reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        v = (
            self.v_proj(x)
            .reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        q = _apply_rope_mlx(q, cos, sin)
        k = _apply_rope_mlx(k, cos, sin)

        if self.n_kv_heads < self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = mx.repeat(k, rep, axis=1)
            v = mx.repeat(v, rep, axis=1)

        attn = (q @ k.swapaxes(-2, -1)) * self.scale
        if mask is not None:
            attn = attn + mask
        attn = mx.softmax(attn, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1)
        return self.o_proj(out)


class MlxFeedForward(nn.Module):
    """SwiGLU FFN ported from `photon_mlx.blocks.FeedForward`."""

    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MlxTransformerBlock(nn.Module):
    """Pre-norm LLaMA-style Transformer block ported from `photon_mlx.blocks.TransformerBlock`."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        ffn_dim: int,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(dim, eps=norm_eps)
        self.attn = MlxAttention(dim, n_heads, n_kv_heads, head_dim)
        self.ffn_norm = nn.RMSNorm(dim, eps=norm_eps)
        self.ffn = MlxFeedForward(dim, ffn_dim)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        x = x + self.attn(self.attn_norm(x), cos, sin, mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MlxChunker(nn.Module):
    """ConcatChunker (lv=0) / LinearChunker (lv>=1) ported from `photon_mlx.model`."""

    def __init__(self, chunk_size: int, dim: int) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.proj = nn.Linear(chunk_size * dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        bsz, seq_len, dim = x.shape
        c = self.chunk_size
        return self.proj(x.reshape(bsz, seq_len // c, c * dim))


class MlxPhotonAdapter(nn.Module):
    """Trainable PHOTON bottom-up hierarchical adapter in MLX."""

    def __init__(self, adapter_cfg: AdapterConfig, backbone_hidden_size: int) -> None:
        super().__init__()
        self.cfg = adapter_cfg
        self.backbone_hidden_size = backbone_hidden_size
        d = adapter_cfg.hidden_size

        self.input_pre_norm = nn.RMSNorm(backbone_hidden_size, eps=adapter_cfg.norm_eps)
        self.feature_dropout = (
            nn.Dropout(adapter_cfg.feature_dropout) if adapter_cfg.feature_dropout > 0.0 else None
        )
        self.input_proj = nn.Linear(backbone_hidden_size, d, bias=False)
        self.input_norm = nn.RMSNorm(d, eps=adapter_cfg.norm_eps)

        self.chunkers: list[MlxChunker] = []
        self.encoders: list[list[MlxTransformerBlock]] = []
        for lv, cs in enumerate(adapter_cfg.chunk_sizes):
            self.chunkers.append(MlxChunker(cs, d))
            self.encoders.append(
                [
                    MlxTransformerBlock(
                        dim=d,
                        n_heads=adapter_cfg.num_attention_heads,
                        n_kv_heads=adapter_cfg.num_key_value_heads,
                        head_dim=adapter_cfg.head_dim,
                        ffn_dim=adapter_cfg.intermediate_size,
                        norm_eps=adapter_cfg.norm_eps,
                    )
                    for _ in range(adapter_cfg.encoder_layers_per_level[lv])
                ]
            )

        self.level_weights = mx.zeros((adapter_cfg.levels + 1,), dtype=mx.float32)
        self.output_norm = nn.RMSNorm(d, eps=adapter_cfg.norm_eps)

        self._rope_cos, self._rope_sin = precompute_rope_mlx(
            adapter_cfg.head_dim,
            adapter_cfg.max_position_embeddings,
            adapter_cfg.rope_theta,
            scaling=adapter_cfg.rope_scaling,
            scale_factor=adapter_cfg.rope_scale_factor,
        )
        # Materialize RoPE tables immediately so cross-thread inference never references
        # an unevaluated graph attached to another thread's Metal stream.
        mx.eval(self._rope_cos, self._rope_sin)

    def forward_levels(
        self,
        hidden: mx.array,
        valid_lengths: mx.array,
    ) -> tuple[mx.array, mx.array, list[mx.array]]:
        """Run bottom-up encoding and return `(repr_vec, coarse_vec, level_vecs)`."""
        align = self.cfg.chunk_alignment
        seq_len = int(hidden.shape[1])
        if seq_len == 0 or seq_len % align != 0:
            raise ValueError(f"Expected sequence length multiple of {align}, got T={seq_len}")

        h = hidden.astype(mx.float32)
        if self.cfg.l2_normalize_input:
            h_norm = mx.sqrt(mx.sum(h * h, axis=-1, keepdims=True) + 1e-8)
            h = h / h_norm
        h = self.input_pre_norm(h)
        if self.training and self.feature_dropout is not None:
            h = self.feature_dropout(h)
        x = self.input_norm(self.input_proj(h))
        level_tensors: list[mx.array] = [x]
        for lv in range(self.cfg.levels):
            x = self.chunkers[lv](x)
            lv_len = int(x.shape[1])
            mask = _causal_mask_mlx(lv_len)
            for block in self.encoders[lv]:
                x = block(x, self._rope_cos, self._rope_sin, mask)
            level_tensors.append(x)

        vl_int = valid_lengths.astype(mx.int32)
        level_vecs: list[mx.array] = []
        stride = 1
        for lv_idx, tensor in enumerate(level_tensors):
            if lv_idx == 0:
                valid_steps = vl_int
            else:
                stride *= self.cfg.chunk_sizes[lv_idx - 1]
                valid_steps = mx.where(vl_int == 0, 0, (vl_int + stride - 1) // stride)
            level_vecs.append(_masked_mean_along_time_mlx(tensor, valid_steps))

        weights = mx.softmax(self.level_weights, axis=0)
        fused = mx.zeros_like(level_vecs[0])
        for i, vec in enumerate(level_vecs):
            fused = fused + weights[i] * vec

        # Preserve exact zero vectors for completely empty inputs (valid_lengths == 0).
        non_empty = (vl_int > 0).astype(mx.float32)[:, None]
        repr_vec = self.output_norm(fused) * non_empty
        coarse_vec = level_vecs[-1] * non_empty
        return repr_vec, coarse_vec, level_vecs


def _row_cosine_mlx(a: mx.array, b: mx.array, eps: float = 1e-8) -> mx.array:
    """Element-wise row cosine similarity `(..., D) -> (...,)`."""
    na = mx.sqrt(mx.sum(a * a, axis=-1) + eps)
    nb = mx.sqrt(mx.sum(b * b, axis=-1) + eps)
    return mx.sum(a * b, axis=-1) / (na * nb + eps)


class MlxSignalHead(nn.Module):
    """Interaction MLP head with learnable cosine-similarity Residual Prior."""

    def __init__(self, hidden_size: int, spec: HeadSpec, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.spec = spec
        self.fc1 = nn.Linear(5 * hidden_size, spec.head_hidden_dim, bias=True)
        self.norm = nn.RMSNorm(spec.head_hidden_dim, eps=norm_eps)
        self.fc2 = nn.Linear(spec.head_hidden_dim, spec.out_dim, bias=True)
        self.residual_alpha = mx.full((spec.out_dim,), float(spec.residual_init), dtype=mx.float32)

    def __call__(self, primary: mx.array, context_a: mx.array, context_b: mx.array) -> mx.array:
        z = mx.concatenate(
            [primary, context_a, context_b, primary * context_a, primary * context_b],
            axis=-1,
        )
        mlp_logits = self.fc2(self.norm(nn.silu(self.fc1(z))))
        if self.spec.head_type == "span_scorer":
            cos_sim = _row_cosine_mlx(primary, context_a)[..., None]
            return mlp_logits + self.residual_alpha[None, :] * cos_sim

        cos_repeat = _row_cosine_mlx(primary, context_a)
        ctx_b_norm = mx.sqrt(mx.sum(context_b * context_b, axis=-1) + 1e-8)
        has_ctx_b = (ctx_b_norm > 1e-3).astype(mx.float32)
        drift_prior = has_ctx_b * (1.0 - _row_cosine_mlx(primary, context_b))
        res_feats = mx.stack([cos_repeat, drift_prior], axis=-1)
        return mlp_logits + self.residual_alpha[None, :] * res_feats


class MlxSignalModel(nn.Module):
    """Composite MLX module holding the shared adapter and dynamically mounted signal heads."""

    def __init__(
        self,
        adapter_cfg: AdapterConfig,
        backbone_hidden_size: int,
        head_specs: dict[str, HeadSpec],
    ) -> None:
        super().__init__()
        self.adapter = MlxPhotonAdapter(adapter_cfg, backbone_hidden_size)
        self.heads: dict[str, MlxSignalHead] = {
            name: MlxSignalHead(adapter_cfg.hidden_size, spec, norm_eps=adapter_cfg.norm_eps)
            for name, spec in head_specs.items()
        }


# ---------------------------------------------------------------------------
# Gradient tree helpers ported from photon_mlx/trainer.py & checkpoint.py
# ---------------------------------------------------------------------------


def _flatten_mlx_tree(tree: Any, prefix: str = "") -> dict[str, mx.array]:
    flat: dict[str, mx.array] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            flat.update(_flatten_mlx_tree(v, f"{prefix}{k}."))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            flat.update(_flatten_mlx_tree(v, f"{prefix}{i}."))
    elif isinstance(tree, mx.array):
        flat[prefix.rstrip(".")] = tree
    return flat


def _tree_add(a: Any, b: Any) -> Any:
    if isinstance(a, dict):
        return {k: _tree_add(a[k], b[k]) for k in a}
    if isinstance(a, list):
        return [_tree_add(ai, bi) for ai, bi in zip(a, b, strict=True)]
    return a + b


def _tree_scale(tree: Any, scale: float) -> Any:
    if isinstance(tree, dict):
        return {k: _tree_scale(v, scale) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_tree_scale(v, scale) for v in tree]
    return tree * scale


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class MlxSignalBackend:
    """Trainable & serving SignalBackend powered by Apple Silicon MLX."""

    backend_name: str = "mlx"

    def __init__(
        self,
        adapter_cfg: AdapterConfig,
        *,
        backbone: BackboneProtocol | None = None,
        head_specs: dict[str, HeadSpec] | None = None,
        seed: int = 42,
    ) -> None:
        mx.random.seed(seed)
        self.adapter_cfg = adapter_cfg
        self.backbone: BackboneProtocol = backbone or DummyBackbone()
        self.backbone_id = self.backbone.backbone_id
        self.hidden_size = adapter_cfg.hidden_size

        specs = (
            dict(head_specs)
            if head_specs is not None
            else {
                "span_scorer": HeadSpec(
                    head_type="span_scorer",
                    head_hidden_dim=adapter_cfg.hidden_size,
                    out_dim=1,
                    temperature=1.0,
                ),
                "guard": HeadSpec(
                    head_type="guard",
                    head_hidden_dim=adapter_cfg.hidden_size,
                    out_dim=2,
                    temperature=[1.0, 1.0],
                ),
            }
        )
        self.head_specs: dict[str, HeadSpec] = specs
        self.model = MlxSignalModel(adapter_cfg, self.backbone.hidden_size, specs)
        self.model.eval()
        mx.eval(self.model.parameters())

        self._optimizer: optim.AdamW | None = None
        self._optimizer_wd: float | None = None

    @property
    def loaded_heads(self) -> list[str]:
        return sorted(self.head_specs.keys())

    def register_head(self, name: str, spec: HeadSpec) -> None:
        """Dynamically attach or replace a signal head on top of the shared adapter."""
        self.head_specs[name] = spec
        self.model.heads[name] = MlxSignalHead(
            self.hidden_size, spec, norm_eps=self.adapter_cfg.norm_eps
        )
        mx.eval(self.model.heads[name].parameters())
        self._optimizer = None

    def unload_head(self, name: str) -> bool:
        """Dynamically detach a mounted signal head."""
        existed = name in self.head_specs
        self.head_specs.pop(name, None)
        self.model.heads.pop(name, None)
        if existed:
            self._optimizer = None
        return existed

    def set_head_temperature(self, head_name: str, temperature: float | list[float]) -> None:
        if head_name not in self.head_specs:
            raise KeyError(f"Unknown head: {head_name!r}")
        spec = self.head_specs[head_name]
        self.head_specs[head_name] = HeadSpec(
            head_type=spec.head_type,
            head_hidden_dim=spec.head_hidden_dim,
            out_dim=spec.out_dim,
            temperature=temperature,
        )

    def _get_optimizer(self, learning_rate: float, weight_decay: float) -> optim.AdamW:
        if self._optimizer is None or self._optimizer_wd != weight_decay:
            self._optimizer = optim.AdamW(
                learning_rate=learning_rate,
                weight_decay=weight_decay,
            )
            self._optimizer_wd = weight_decay
        else:
            self._optimizer.learning_rate = learning_rate
        return self._optimizer

    def encode_hidden(
        self,
        hidden: np.ndarray,
        valid_lengths: np.ndarray,
    ) -> EncodedTextResult:
        """Encode precomputed backbone hidden states `(B, T, D_in)` via the PHOTON adapter."""
        if hidden.shape[0] == 0:
            empty = np.zeros((0, self.hidden_size), dtype=np.float32)
            return EncodedTextResult(repr_vecs=empty, coarse_vecs=empty)
        self.model.eval()
        h_mx = mx.array(np.ascontiguousarray(hidden, dtype=np.float32))
        v_mx = mx.array(np.ascontiguousarray(valid_lengths, dtype=np.int32))
        repr_mx, coarse_mx, _ = self.model.adapter.forward_levels(h_mx, v_mx)
        mx.eval(repr_mx, coarse_mx)
        return EncodedTextResult(
            repr_vecs=np.asarray(repr_mx, dtype=np.float32),
            coarse_vecs=np.asarray(coarse_mx, dtype=np.float32),
        )

    def _encode_texts_mx(self, texts: list[str]) -> tuple[mx.array, mx.array]:
        """Encode texts staying purely on Metal Unified Memory when `MlxNativeBackbone` is active."""
        self.model.eval()
        zero_copy_fn = getattr(self.backbone, "encode_batch_mlx", None)
        if callable(zero_copy_fn):
            h_mx, v_mx = zero_copy_fn(
                texts,
                alignment=self.adapter_cfg.chunk_alignment,
                max_position_embeddings=self.adapter_cfg.max_position_embeddings,
            )
            repr_mx, coarse_mx, _ = self.model.adapter.forward_levels(h_mx, v_mx)
            return repr_mx, coarse_mx

        hidden, valid = self.backbone.encode_batch(
            texts,
            alignment=self.adapter_cfg.chunk_alignment,
            max_position_embeddings=self.adapter_cfg.max_position_embeddings,
        )
        h_mx = mx.array(np.ascontiguousarray(hidden, dtype=np.float32))
        v_mx = mx.array(np.ascontiguousarray(valid, dtype=np.int32))
        repr_mx, coarse_mx, _ = self.model.adapter.forward_levels(h_mx, v_mx)
        return repr_mx, coarse_mx

    def encode_texts(self, texts: list[str]) -> EncodedTextResult:
        if not texts:
            empty = np.zeros((0, self.hidden_size), dtype=np.float32)
            return EncodedTextResult(repr_vecs=empty, coarse_vecs=empty)
        repr_mx, coarse_mx = self._encode_texts_mx(texts)
        mx.eval(repr_mx, coarse_mx)
        return EncodedTextResult(
            repr_vecs=np.asarray(repr_mx, dtype=np.float32),
            coarse_vecs=np.asarray(coarse_mx, dtype=np.float32),
        )

    def _resolve_span_heads(self, head_names: list[str] | None) -> list[str]:
        if head_names:
            for h in head_names:
                if h not in self.head_specs or self.head_specs[h].head_type != "span_scorer":
                    raise KeyError(f"Span scorer head {h!r} is not loaded")
            return list(head_names)
        available = [n for n, s in self.head_specs.items() if s.head_type == "span_scorer"]
        if not available:
            raise KeyError("No span_scorer head is loaded")
        return ["span_scorer"] if "span_scorer" in available else [available[0]]

    def score_spans(
        self,
        *,
        intent: str,
        spans: list[SpanItem],
        session_state: np.ndarray | None = None,
        head_names: list[str] | None = None,
    ) -> ScoreSpansBackendResult:
        if not spans:
            return ScoreSpansBackendResult(calibrated_probs=[], raw_logits=[])

        active_heads = self._resolve_span_heads(head_names)
        # Single fused backbone + adapter pass for [intent, *spans]
        all_repr_mx, all_coarse_mx = self._encode_texts_mx([intent, *[s.text for s in spans]])
        n = len(spans)
        intent_vec_mx = all_repr_mx[0]  # (D,)
        chunk_mx = all_repr_mx[1:]  # (N, D)
        intent_exp = mx.broadcast_to(intent_vec_mx[None, :], (n, self.hidden_size))
        if session_state is not None and session_state.shape == (self.hidden_size,):
            sess_np = np.asarray(session_state, dtype=np.float32)
        else:
            sess_np = np.zeros((self.hidden_size,), dtype=np.float32)
        sess_exp = mx.broadcast_to(mx.array(sess_np)[None, :], (n, self.hidden_size))

        head_logits_mx: list[mx.array] = [
            self.model.heads[h_name](chunk_mx, intent_exp, sess_exp).reshape(n)
            for h_name in active_heads
        ]
        mx.eval(*head_logits_mx, all_repr_mx, all_coarse_mx[0])

        head_probs: dict[str, list[float]] = {}
        head_logits: list[np.ndarray] = []
        head_prob_arrs: list[np.ndarray] = []
        for h_name, logits_mx in zip(active_heads, head_logits_mx, strict=True):
            logits_np = np.asarray(logits_mx, dtype=np.float32)
            temp = float(self.head_specs[h_name].temperature_vector()[0])
            probs_np = _sigmoid_np(logits_np / temp)
            head_probs[h_name] = [float(p) for p in probs_np]
            head_logits.append(logits_np)
            head_prob_arrs.append(probs_np)

        mean_probs = np.mean(np.stack(head_prob_arrs, axis=0), axis=0)
        mean_logits = np.mean(np.stack(head_logits, axis=0), axis=0)

        all_repr_np = np.asarray(all_repr_mx, dtype=np.float32)
        intent_np = all_repr_np[0]
        spans_np = all_repr_np[1:]
        intent_sims = [max(0.0, _cosine_np(intent_np, spans_np[i])) for i in range(n)]
        session_sims = [max(0.0, _cosine_np(sess_np, spans_np[i])) for i in range(n)]

        return ScoreSpansBackendResult(
            calibrated_probs=[float(p) for p in mean_probs],
            raw_logits=[float(v) for v in mean_logits],
            head_probs=head_probs,
            intent_sims=intent_sims,
            session_sims=session_sims,
            intent_coarse=np.asarray(all_coarse_mx[0], dtype=np.float32).copy(),
            span_repr_vecs=spans_np.copy(),
        )

    def score_guard(
        self,
        *,
        proposed_action: str,
        failed_history: str,
        session_state: np.ndarray | None = None,
        target_files: list[str] | None = None,
        allowed_scope: list[str] | None = None,
        failed_attempts: list[FailedAttempt] | None = None,
        head_name: str = "guard",
    ) -> GuardBackendResult:
        del failed_attempts
        if head_name not in self.head_specs or self.head_specs[head_name].head_type != "guard":
            raise KeyError(f"Guard head {head_name!r} is not loaded")

        action_text = proposed_action
        if target_files:
            action_text = f"{action_text} | files: {', '.join(target_files)}"
        if allowed_scope:
            action_text = f"{action_text} | scope: {', '.join(allowed_scope)}"

        repr_mx, _ = self._encode_texts_mx([action_text, failed_history])
        action_mx = repr_mx[0:1]
        failed_mx = repr_mx[1:2]
        if session_state is not None and session_state.shape == (self.hidden_size,):
            sess_mx = mx.array(np.asarray(session_state, dtype=np.float32)[None, :])
        else:
            sess_mx = mx.zeros((1, self.hidden_size), dtype=mx.float32)

        logits_mx = self.model.heads[head_name](action_mx, failed_mx, sess_mx).reshape(2)
        mx.eval(logits_mx)
        logits_np = np.asarray(logits_mx, dtype=np.float32)
        temps = np.asarray(self.head_specs[head_name].temperature_vector(), dtype=np.float32)
        probs_np = _sigmoid_np(logits_np / temps)

        return GuardBackendResult(
            repeat_failure_prob=float(probs_np[0]),
            scope_drift_prob=float(probs_np[1]),
            repeat_failure_logit=float(logits_np[0]),
            scope_drift_logit=float(logits_np[1]),
        )

    def predict_spans_from_hidden(
        self,
        sample: dict[str, Any],
        *,
        head_name: str = "span_scorer",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(raw_logits, calibrated_probs)` of shape `(N,)` from cached backbone features."""
        self.model.eval()
        i_h = mx.array(sample["intent_hidden"])
        i_v = mx.array(sample["intent_valid"])
        s_h = mx.array(sample["spans_hidden"])
        s_v = mx.array(sample["spans_valid"])
        intent_repr, _, _ = self.model.adapter.forward_levels(i_h, i_v)
        spans_repr, _, _ = self.model.adapter.forward_levels(s_h, s_v)
        n = int(spans_repr.shape[0])

        if sample.get("session_hidden") is not None:
            c_h = mx.array(sample["session_hidden"])
            c_v = mx.array(sample["session_valid"])
            _, sess_coarse, _ = self.model.adapter.forward_levels(c_h, c_v)
        else:
            sess_coarse = mx.zeros((1, self.hidden_size), dtype=mx.float32)

        intent_exp = mx.broadcast_to(intent_repr, (n, self.hidden_size))
        sess_exp = mx.broadcast_to(sess_coarse, (n, self.hidden_size))
        logits_mx = self.model.heads[head_name](spans_repr, intent_exp, sess_exp).reshape(n)
        mx.eval(logits_mx)
        logits_np = np.asarray(logits_mx, dtype=np.float32)
        temp = float(self.head_specs[head_name].temperature_vector()[0])
        return logits_np, _sigmoid_np(logits_np / temp)

    def predict_guard_from_hidden(
        self,
        batch: dict[str, Any],
        *,
        head_name: str = "guard",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(raw_logits, calibrated_probs)` of shape `(B, 2)` from cached backbone features."""
        self.model.eval()
        a_repr, _, _ = self.model.adapter.forward_levels(
            mx.array(batch["action_hidden"]), mx.array(batch["action_valid"])
        )
        f_repr, _, _ = self.model.adapter.forward_levels(
            mx.array(batch["failed_hidden"]), mx.array(batch["failed_valid"])
        )
        if batch.get("session_hidden") is not None:
            _, s_coarse, _ = self.model.adapter.forward_levels(
                mx.array(batch["session_hidden"]), mx.array(batch["session_valid"])
            )
        else:
            s_coarse = mx.zeros((int(a_repr.shape[0]), self.hidden_size), dtype=mx.float32)

        logits_mx = self.model.heads[head_name](a_repr, f_repr, s_coarse)
        mx.eval(logits_mx)
        logits_np = np.asarray(logits_mx, dtype=np.float32)
        temps = np.asarray(self.head_specs[head_name].temperature_vector(), dtype=np.float32)
        return logits_np, _sigmoid_np(logits_np / temps[None, :])

    def train_step_spans(
        self,
        micro_batches: list[dict[str, Any]],
        *,
        head_name: str = "span_scorer",
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        ranking_margin: float = 0.5,
        ranking_loss_weight: float = 0.5,
        bce_loss_weight: float = 1.0,
        label_smoothing: float = 0.0,
        recursive_loss_weight: float = 0.0,
        detach_session_state: bool = False,
    ) -> TrainStepMetrics:
        if not micro_batches:
            return TrainStepMetrics(total_loss=0.0, primary_loss=0.0)
        self.model.train()
        optimizer = self._get_optimizer(learning_rate, weight_decay)

        def _loss_fn(model: MlxSignalModel, sample: dict[str, Any]) -> tuple[mx.array, mx.array]:
            i_repr, _, i_levels = model.adapter.forward_levels(
                mx.array(sample["intent_hidden"]), mx.array(sample["intent_valid"])
            )
            s_repr, _, s_levels = model.adapter.forward_levels(
                mx.array(sample["spans_hidden"]), mx.array(sample["spans_valid"])
            )
            n = int(s_repr.shape[0])
            if sample.get("session_hidden") is not None:
                _, sess_coarse, _ = model.adapter.forward_levels(
                    mx.array(sample["session_hidden"]), mx.array(sample["session_valid"])
                )
                if detach_session_state:
                    sess_coarse = mx.stop_gradient(sess_coarse)
            else:
                sess_coarse = mx.zeros((1, self.hidden_size), dtype=mx.float32)

            intent_exp = mx.broadcast_to(i_repr, (n, self.hidden_size))
            sess_exp = mx.broadcast_to(sess_coarse, (n, self.hidden_size))
            logits = model.heads[head_name](s_repr, intent_exp, sess_exp).reshape(n)
            labels = mx.array(sample["labels"], dtype=mx.float32)

            primary, _, _ = span_ranking_bce_loss_mlx(
                logits,
                labels,
                margin=ranking_margin,
                ranking_weight=ranking_loss_weight,
                bce_weight=bce_loss_weight,
                label_smoothing=label_smoothing,
            )
            if recursive_loss_weight > 0.0:
                aux = 0.5 * (
                    recursive_consistency_loss_mlx(i_levels)
                    + recursive_consistency_loss_mlx(s_levels)
                )
                total = primary + recursive_loss_weight * aux
            else:
                aux = mx.array(0.0, dtype=mx.float32)
                total = primary
            return total, aux

        loss_and_grad = nn.value_and_grad(self.model, lambda m, s: _loss_fn(m, s)[0])

        accum_grads: Any = None
        total_val = 0.0
        aux_val = 0.0
        for sample in micro_batches:
            loss_mx, grads = loss_and_grad(self.model, sample)
            _, aux_mx = _loss_fn(self.model, sample)
            mx.eval(loss_mx, aux_mx)
            total_val += float(loss_mx.item())
            aux_val += float(aux_mx.item())
            accum_grads = grads if accum_grads is None else _tree_add(accum_grads, grads)

        n_micro = float(len(micro_batches))
        if len(micro_batches) > 1:
            accum_grads = _tree_scale(accum_grads, 1.0 / n_micro)

        grad_norm_val = 0.0
        if max_grad_norm > 0.0:
            accum_grads, norm_mx = optim.clip_grad_norm(accum_grads, max_norm=max_grad_norm)
            mx.eval(norm_mx)
            grad_norm_val = float(norm_mx.item())

        optimizer.update(self.model, accum_grads)
        mx.eval(self.model.parameters(), optimizer.state)
        self.model.eval()

        avg_total = total_val / n_micro
        avg_aux = aux_val / n_micro
        return TrainStepMetrics(
            total_loss=avg_total,
            primary_loss=avg_total - recursive_loss_weight * avg_aux,
            auxiliary_loss=avg_aux,
            grad_norm=grad_norm_val,
        )

    def train_step_guard(
        self,
        micro_batches: list[dict[str, Any]],
        *,
        head_name: str = "guard",
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
        recursive_loss_weight: float = 0.0,
        detach_session_state: bool = False,
    ) -> TrainStepMetrics:
        if not micro_batches:
            return TrainStepMetrics(total_loss=0.0, primary_loss=0.0)
        self.model.train()
        optimizer = self._get_optimizer(learning_rate, weight_decay)

        def _loss_fn(model: MlxSignalModel, batch: dict[str, Any]) -> tuple[mx.array, mx.array]:
            a_repr, _, a_levels = model.adapter.forward_levels(
                mx.array(batch["action_hidden"]), mx.array(batch["action_valid"])
            )
            f_repr, _, f_levels = model.adapter.forward_levels(
                mx.array(batch["failed_hidden"]), mx.array(batch["failed_valid"])
            )
            bsz = int(a_repr.shape[0])
            if batch.get("session_hidden") is not None:
                _, sess_coarse, _ = model.adapter.forward_levels(
                    mx.array(batch["session_hidden"]), mx.array(batch["session_valid"])
                )
                if detach_session_state:
                    sess_coarse = mx.stop_gradient(sess_coarse)
            else:
                sess_coarse = mx.zeros((bsz, self.hidden_size), dtype=mx.float32)

            logits = model.heads[head_name](a_repr, f_repr, sess_coarse)
            targets = mx.array(batch["targets"], dtype=mx.float32)
            primary = guard_focal_loss_mlx(
                logits,
                targets,
                alpha=focal_alpha,
                gamma=focal_gamma,
                label_smoothing=label_smoothing,
            )
            if recursive_loss_weight > 0.0:
                aux = 0.5 * (
                    recursive_consistency_loss_mlx(a_levels)
                    + recursive_consistency_loss_mlx(f_levels)
                )
                total = primary + recursive_loss_weight * aux
            else:
                aux = mx.array(0.0, dtype=mx.float32)
                total = primary
            return total, aux

        loss_and_grad = nn.value_and_grad(self.model, lambda m, b: _loss_fn(m, b)[0])

        accum_grads: Any = None
        total_val = 0.0
        aux_val = 0.0
        for batch in micro_batches:
            loss_mx, grads = loss_and_grad(self.model, batch)
            _, aux_mx = _loss_fn(self.model, batch)
            mx.eval(loss_mx, aux_mx)
            total_val += float(loss_mx.item())
            aux_val += float(aux_mx.item())
            accum_grads = grads if accum_grads is None else _tree_add(accum_grads, grads)

        n_micro = float(len(micro_batches))
        if len(micro_batches) > 1:
            accum_grads = _tree_scale(accum_grads, 1.0 / n_micro)

        grad_norm_val = 0.0
        if max_grad_norm > 0.0:
            accum_grads, norm_mx = optim.clip_grad_norm(accum_grads, max_norm=max_grad_norm)
            mx.eval(norm_mx)
            grad_norm_val = float(norm_mx.item())

        optimizer.update(self.model, accum_grads)
        mx.eval(self.model.parameters(), optimizer.state)
        self.model.eval()

        avg_total = total_val / n_micro
        avg_aux = aux_val / n_micro
        return TrainStepMetrics(
            total_loss=avg_total,
            primary_loss=avg_total - recursive_loss_weight * avg_aux,
            auxiliary_loss=avg_aux,
            grad_norm=grad_norm_val,
        )

    def export_state_dict(
        self,
        *,
        artifact_type: str = "bundle",
        head_name: str | None = None,
    ) -> tuple[dict[str, np.ndarray], HeadMeta]:
        """Export canonical float32 NumPy tensors and paired `HeadMeta`."""
        mx.eval(self.model.parameters())
        all_flat = {
            k: np.ascontiguousarray(np.asarray(v, dtype=np.float32))
            for k, v in _flatten_mlx_tree(self.model.parameters()).items()
        }

        if artifact_type == "adapter":
            tensors = {k: v for k, v in all_flat.items() if k.startswith("adapter.")}
            meta = HeadMeta(
                artifact_type="adapter",
                backbone_id=self.backbone_id,
                backbone_hidden_size=self.backbone.hidden_size,
                hidden_size=self.hidden_size,
                adapter_config=self.adapter_cfg,
                heads={},
                created_by_backend=self.backend_name,
            )
            return tensors, meta

        if artifact_type == "head":
            if head_name is None or head_name not in self.head_specs:
                raise KeyError(f"Head {head_name!r} is not loaded")
            prefix = f"heads.{head_name}."
            tensors = {k: v for k, v in all_flat.items() if k.startswith(prefix)}
            meta = HeadMeta(
                artifact_type="head",
                backbone_id=self.backbone_id,
                backbone_hidden_size=self.backbone.hidden_size,
                hidden_size=self.hidden_size,
                adapter_config=None,
                heads={head_name: self.head_specs[head_name]},
                created_by_backend=self.backend_name,
            )
            return tensors, meta

        meta = HeadMeta(
            artifact_type="bundle",
            backbone_id=self.backbone_id,
            backbone_hidden_size=self.backbone.hidden_size,
            hidden_size=self.hidden_size,
            adapter_config=self.adapter_cfg,
            heads=dict(self.head_specs),
            created_by_backend=self.backend_name,
        )
        return all_flat, meta

    def save_weights(
        self,
        path: str | Path,
        *,
        artifact_type: str = "bundle",
        head_name: str | None = None,
    ) -> tuple[Path, Path]:
        tensors, meta = self.export_state_dict(artifact_type=artifact_type, head_name=head_name)
        return _save_weights_file(path, tensors, meta)

    def load_weights(
        self,
        path: str | Path,
        *,
        mount_head_name: str | None = None,
    ) -> HeadMeta:
        tensors, meta = _load_weights_file(
            path,
            expected_backbone_id=self.backbone_id,
            expected_backbone_hidden_size=self.backbone.hidden_size,
            expected_hidden_size=self.hidden_size,
            expected_adapter_config=self.adapter_cfg,
            mount_head_name=mount_head_name,
        )
        for h_name, spec in meta.heads.items():
            if h_name not in self.head_specs or self.head_specs[h_name] != spec:
                self.register_head(h_name, spec)

        items = [(k, mx.array(v)) for k, v in tensors.items()]
        self.model.load_weights(items, strict=False)
        self.model.eval()
        mx.eval(self.model.parameters())
        self._optimizer = None
        return meta


# Keep symbol referenced for parity test diagnostics
_ = (math, compute_level_valid_steps)
