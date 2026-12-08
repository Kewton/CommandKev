"""NVIDIA CUDA / CPU PyTorch backend ported from `torch_ref` with exact MLX weight parity."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schemas import AdapterConfig, FailedAttempt, HeadMeta, HeadSpec, SpanItem
from ..train.losses import (
    guard_focal_loss_torch,
    recursive_consistency_loss_torch,
    span_ranking_bce_loss_torch,
)
from ..weights import load_weights as _load_weights_file
from ..weights import save_weights as _save_weights_file
from .backbone import BackboneProtocol, DummyBackbone, cuda_native_bf16_supported
from .protocol import (
    EncodedTextResult,
    GuardBackendResult,
    ScoreSpansBackendResult,
    TrainStepMetrics,
)

# ---------------------------------------------------------------------------
# Blocks ported from torch_ref/model.py with unified real cos/sin RoPE
# ---------------------------------------------------------------------------


logger = logging.getLogger(__name__)


class TorchRMSNorm(nn.Module):
    """RMSNorm matching `mlx.nn.RMSNorm` and `torch_ref.model.RMSNorm`."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * norm).type_as(x) * self.weight


def precompute_rope_torch(
    dim: int,
    max_len: int,
    theta: float = 1_000_000.0,
    *,
    scaling: str = "none",
    scale_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute `(cos, sin)` RoPE tables matching `precompute_rope_mlx` exactly."""
    eff_theta = theta * (scale_factor ** (dim / (dim - 2))) if scaling == "ntk" else theta
    freqs = 1.0 / (float(eff_theta) ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_len, dtype=torch.float32)
    angles = t[:, None] * freqs[None, :]
    return torch.cos(angles), torch.sin(angles)


def _apply_rope_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply adjacent-pair real cos/sin rotary PE matching `_apply_rope_mlx`."""
    seq_len = x.size(2)
    cos_t = cos[:seq_len].reshape(1, 1, seq_len, -1).to(device=x.device, dtype=x.dtype)
    sin_t = sin[:seq_len].reshape(1, 1, seq_len, -1).to(device=x.device, dtype=x.dtype)
    xr = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = xr[..., 0], xr[..., 1]
    o1 = x1 * cos_t - x2 * sin_t
    o2 = x1 * sin_t + x2 * cos_t
    return torch.stack([o1, o2], dim=-1).reshape(x.shape)


def _causal_mask_torch(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    return torch.triu(mask, diagonal=1)


def _masked_mean_along_time_torch(tensor: torch.Tensor, valid_steps: torch.Tensor) -> torch.Tensor:
    """Masked mean pool along time axis of `(B, T, D)` tensor with zero-length safety."""
    seq_len = tensor.size(1)
    pos = torch.arange(seq_len, device=tensor.device, dtype=torch.int32).unsqueeze(0)
    mask = (pos < valid_steps.unsqueeze(1)).to(dtype=tensor.dtype)
    masked_sum = (tensor * mask.unsqueeze(-1)).sum(dim=1)
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    return masked_sum / denom


class TorchAttention(nn.Module):
    """Multi-head / GQA self-attention ported from `torch_ref.model.Attention`."""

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

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope_torch(q, cos, sin)
        k = _apply_rope_torch(k, cos, sin)

        if self.n_kv_heads < self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn + mask
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
        return self.o_proj(out)


class TorchFeedForward(nn.Module):
    """SwiGLU FFN ported from `torch_ref.model.FeedForward`."""

    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TorchTransformerBlock(nn.Module):
    """Pre-norm Transformer block matching `MlxTransformerBlock` parameter names exactly."""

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
        self.attn_norm = TorchRMSNorm(dim, eps=norm_eps)
        self.attn = TorchAttention(dim, n_heads, n_kv_heads, head_dim)
        self.ffn_norm = TorchRMSNorm(dim, eps=norm_eps)
        self.ffn = TorchFeedForward(dim, ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class TorchChunker(nn.Module):
    """ConcatChunker / LinearChunker matching `MlxChunker` parameter names."""

    def __init__(self, chunk_size: int, dim: int) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.proj = nn.Linear(chunk_size * dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        c = self.chunk_size
        return self.proj(x.reshape(bsz, seq_len // c, c * dim))


class TorchPhotonAdapter(nn.Module):
    """Trainable PHOTON bottom-up hierarchical adapter in PyTorch."""

    def __init__(self, adapter_cfg: AdapterConfig, backbone_hidden_size: int) -> None:
        super().__init__()
        self.cfg = adapter_cfg
        self.backbone_hidden_size = backbone_hidden_size
        d = adapter_cfg.hidden_size

        self.input_pre_norm = TorchRMSNorm(backbone_hidden_size, eps=adapter_cfg.norm_eps)
        self.feature_dropout = (
            nn.Dropout(adapter_cfg.feature_dropout) if adapter_cfg.feature_dropout > 0.0 else None
        )
        self.input_proj = nn.Linear(backbone_hidden_size, d, bias=False)
        self.input_norm = TorchRMSNorm(d, eps=adapter_cfg.norm_eps)
        self.chunkers = nn.ModuleList([TorchChunker(cs, d) for cs in adapter_cfg.chunk_sizes])
        self.encoders = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        TorchTransformerBlock(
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
                for lv in range(adapter_cfg.levels)
            ]
        )
        self.level_weights = nn.Parameter(torch.zeros(adapter_cfg.levels + 1, dtype=torch.float32))
        self.output_norm = TorchRMSNorm(d, eps=adapter_cfg.norm_eps)

        rope_cos, rope_sin = precompute_rope_torch(
            adapter_cfg.head_dim,
            adapter_cfg.max_position_embeddings,
            adapter_cfg.rope_theta,
            scaling=adapter_cfg.rope_scaling,
            scale_factor=adapter_cfg.rope_scale_factor,
        )
        self.register_buffer("_rope_cos", rope_cos, persistent=False)
        self.register_buffer("_rope_sin", rope_sin, persistent=False)

    def forward_levels(
        self,
        hidden: torch.Tensor,
        valid_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        align = self.cfg.chunk_alignment
        seq_len = int(hidden.size(1))
        if seq_len == 0 or seq_len % align != 0:
            raise ValueError(f"Expected sequence length multiple of {align}, got T={seq_len}")

        h = hidden.float()
        if self.cfg.l2_normalize_input:
            h_norm = torch.sqrt((h * h).sum(dim=-1, keepdim=True) + 1e-8)
            h = h / h_norm
        h = self.input_pre_norm(h)
        if self.training and self.feature_dropout is not None:
            h = self.feature_dropout(h)
        x = self.input_norm(self.input_proj(h))
        level_tensors: list[torch.Tensor] = [x]
        cos_buf: torch.Tensor = self._rope_cos  # type: ignore[assignment]
        sin_buf: torch.Tensor = self._rope_sin  # type: ignore[assignment]
        for lv in range(self.cfg.levels):
            x = self.chunkers[lv](x)
            lv_len = int(x.size(1))
            mask = _causal_mask_torch(lv_len, x.device, x.dtype)
            blocks: nn.ModuleList = self.encoders[lv]  # type: ignore[assignment]
            for block in blocks:
                x = block(x, cos_buf, sin_buf, mask)
            level_tensors.append(x)

        vl_int = valid_lengths.to(device=x.device, dtype=torch.int32)
        level_vecs: list[torch.Tensor] = []
        stride = 1
        for lv_idx, tensor in enumerate(level_tensors):
            if lv_idx == 0:
                valid_steps = vl_int
            else:
                stride *= self.cfg.chunk_sizes[lv_idx - 1]
                valid_steps = torch.where(
                    vl_int == 0,
                    torch.zeros_like(vl_int),
                    (vl_int + stride - 1) // stride,
                )
            level_vecs.append(_masked_mean_along_time_torch(tensor, valid_steps))

        weights = F.softmax(self.level_weights, dim=0)
        fused = torch.zeros_like(level_vecs[0])
        for i, vec in enumerate(level_vecs):
            fused = fused + weights[i] * vec

        non_empty = (vl_int > 0).to(dtype=fused.dtype).unsqueeze(-1)
        repr_vec = self.output_norm(fused) * non_empty
        coarse_vec = level_vecs[-1] * non_empty
        return repr_vec, coarse_vec, level_vecs


def _row_cosine_torch(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Element-wise row cosine similarity `(..., D) -> (...,)` matching `_row_cosine_mlx`."""
    na = torch.sqrt((a * a).sum(dim=-1) + eps)
    nb = torch.sqrt((b * b).sum(dim=-1) + eps)
    return (a * b).sum(dim=-1) / (na * nb + eps)


class TorchSignalHead(nn.Module):
    """Interaction MLP head with learnable cosine-similarity Residual Prior matching MLX."""

    def __init__(self, hidden_size: int, spec: HeadSpec, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.spec = spec
        self.fc1 = nn.Linear(5 * hidden_size, spec.head_hidden_dim, bias=True)
        self.norm = TorchRMSNorm(spec.head_hidden_dim, eps=norm_eps)
        self.fc2 = nn.Linear(spec.head_hidden_dim, spec.out_dim, bias=True)
        self.residual_alpha = nn.Parameter(
            torch.full((spec.out_dim,), float(spec.residual_init), dtype=torch.float32)
        )

    def forward(
        self,
        primary: torch.Tensor,
        context_a: torch.Tensor,
        context_b: torch.Tensor,
    ) -> torch.Tensor:
        z = torch.cat(
            [primary, context_a, context_b, primary * context_a, primary * context_b],
            dim=-1,
        )
        mlp_logits = self.fc2(self.norm(F.silu(self.fc1(z))))
        if self.spec.head_type == "span_scorer":
            cos_sim = _row_cosine_torch(primary, context_a).unsqueeze(-1)
            return mlp_logits + self.residual_alpha.unsqueeze(0) * cos_sim

        cos_repeat = _row_cosine_torch(primary, context_a)
        ctx_b_norm = torch.sqrt((context_b * context_b).sum(dim=-1) + 1e-8)
        has_ctx_b = (ctx_b_norm > 1e-3).to(dtype=mlp_logits.dtype)
        drift_prior = has_ctx_b * (1.0 - _row_cosine_torch(primary, context_b))
        res_feats = torch.stack([cos_repeat, drift_prior], dim=-1)
        return mlp_logits + self.residual_alpha.unsqueeze(0) * res_feats


class TorchSignalModel(nn.Module):
    """Composite PyTorch module holding the shared adapter and dynamically mounted heads."""

    def __init__(
        self,
        adapter_cfg: AdapterConfig,
        backbone_hidden_size: int,
        head_specs: dict[str, HeadSpec],
    ) -> None:
        super().__init__()
        self.adapter = TorchPhotonAdapter(adapter_cfg, backbone_hidden_size)
        self.heads = nn.ModuleDict(
            {
                name: TorchSignalHead(adapter_cfg.hidden_size, spec, norm_eps=adapter_cfg.norm_eps)
                for name, spec in head_specs.items()
            }
        )


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class TorchSignalBackend:
    """Trainable & serving SignalBackend powered by PyTorch (CUDA with bf16 AMP / CPU fallback)."""

    backend_name: str = "torch"

    def __init__(
        self,
        adapter_cfg: AdapterConfig,
        *,
        backbone: BackboneProtocol | None = None,
        head_specs: dict[str, HeadSpec] | None = None,
        device: str = "auto",
        use_amp: bool = False,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        # Policy: select CUDA on NVIDIA hosts; use CPU on non-CUDA hosts for deterministic parity.
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.device = torch.device(resolved)
        self.amp_dtype: torch.dtype | None = None
        if use_amp and self.device.type == "cuda":
            if cuda_native_bf16_supported(self.device):
                self.use_amp = True
                self.amp_dtype = torch.bfloat16
            else:
                logger.warning(
                    "CUDA device %s does not natively support bfloat16 (e.g., Turing T4 SM 7.5); "
                    "disabling AMP and falling back to float32 for training stability and MLX parity.",
                    self.device,
                )
                self.use_amp = False
        else:
            self.use_amp = False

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
        self.model = TorchSignalModel(adapter_cfg, self.backbone.hidden_size, specs).to(self.device)
        self.model.eval()

        self._optimizer: torch.optim.AdamW | None = None
        self._optimizer_wd: float | None = None

    @property
    def loaded_heads(self) -> list[str]:
        return sorted(self.head_specs.keys())

    def register_head(self, name: str, spec: HeadSpec) -> None:
        """Dynamically attach or replace a signal head on top of the shared adapter."""
        self.head_specs[name] = spec
        self.model.heads[name] = TorchSignalHead(
            self.hidden_size, spec, norm_eps=self.adapter_cfg.norm_eps
        ).to(self.device)
        self._optimizer = None

    def unload_head(self, name: str) -> bool:
        """Dynamically detach a mounted signal head."""
        existed = name in self.head_specs
        self.head_specs.pop(name, None)
        if name in self.model.heads:
            del self.model.heads[name]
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

    def _get_optimizer(self, learning_rate: float, weight_decay: float) -> torch.optim.AdamW:
        if self._optimizer is None or self._optimizer_wd != weight_decay:
            self._optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
            self._optimizer_wd = weight_decay
        else:
            for group in self._optimizer.param_groups:
                group["lr"] = learning_rate
        return self._optimizer

    def _amp_ctx(self) -> Any:
        if self.use_amp and self.device.type == "cuda" and self.amp_dtype is not None:
            return torch.amp.autocast("cuda", dtype=self.amp_dtype)
        return nullcontext()

    def encode_hidden(
        self,
        hidden: np.ndarray,
        valid_lengths: np.ndarray,
    ) -> EncodedTextResult:
        if hidden.shape[0] == 0:
            empty = np.zeros((0, self.hidden_size), dtype=np.float32)
            return EncodedTextResult(repr_vecs=empty, coarse_vecs=empty)
        self.model.eval()
        with torch.no_grad():
            h_t = torch.from_numpy(np.ascontiguousarray(hidden, dtype=np.float32)).to(self.device)
            v_t = torch.from_numpy(np.ascontiguousarray(valid_lengths, dtype=np.int32)).to(
                self.device
            )
            repr_t, coarse_t, _ = self.model.adapter.forward_levels(h_t, v_t)
        return EncodedTextResult(
            repr_vecs=repr_t.detach().cpu().float().numpy(),
            coarse_vecs=coarse_t.detach().cpu().float().numpy(),
        )

    def encode_texts(self, texts: list[str]) -> EncodedTextResult:
        if not texts:
            empty = np.zeros((0, self.hidden_size), dtype=np.float32)
            return EncodedTextResult(repr_vecs=empty, coarse_vecs=empty)
        hidden, valid = self.backbone.encode_batch(
            texts,
            alignment=self.adapter_cfg.chunk_alignment,
            max_position_embeddings=self.adapter_cfg.max_position_embeddings,
        )
        return self.encode_hidden(hidden, valid)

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
        all_enc = self.encode_texts([intent, *[s.text for s in spans]])

        n = len(spans)
        if session_state is not None and session_state.shape == (self.hidden_size,):
            sess_np = np.asarray(session_state, dtype=np.float32)
        else:
            sess_np = np.zeros((self.hidden_size,), dtype=np.float32)

        self.model.eval()
        with torch.no_grad():
            intent_t = torch.from_numpy(all_enc.repr_vecs[0]).to(self.device)
            intent_exp = intent_t.unsqueeze(0).expand(n, self.hidden_size)
            sess_exp = torch.from_numpy(sess_np).to(self.device).unsqueeze(0).expand(n, -1)
            chunk_t = torch.from_numpy(all_enc.repr_vecs[1:]).to(self.device)

            head_probs: dict[str, list[float]] = {}
            head_logits: list[np.ndarray] = []
            head_prob_arrs: list[np.ndarray] = []
            for h_name in active_heads:
                logits_t = self.model.heads[h_name](chunk_t, intent_exp, sess_exp).reshape(n)
                logits_np = logits_t.detach().cpu().float().numpy()
                temp = float(self.head_specs[h_name].temperature_vector()[0])
                probs_np = _sigmoid_np(logits_np / temp)
                head_probs[h_name] = [float(p) for p in probs_np]
                head_logits.append(logits_np)
                head_prob_arrs.append(probs_np)

        mean_probs = np.mean(np.stack(head_prob_arrs, axis=0), axis=0)
        mean_logits = np.mean(np.stack(head_logits, axis=0), axis=0)

        intent_np = all_enc.repr_vecs[0]
        spans_np = all_enc.repr_vecs[1:]
        intent_sims = [max(0.0, _cosine_np(intent_np, spans_np[i])) for i in range(n)]
        session_sims = [max(0.0, _cosine_np(sess_np, spans_np[i])) for i in range(n)]

        return ScoreSpansBackendResult(
            calibrated_probs=[float(p) for p in mean_probs],
            raw_logits=[float(v) for v in mean_logits],
            head_probs=head_probs,
            intent_sims=intent_sims,
            session_sims=session_sims,
            intent_coarse=all_enc.coarse_vecs[0].copy(),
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

        enc = self.encode_texts([action_text, failed_history])
        self.model.eval()
        with torch.no_grad():
            action_t = torch.from_numpy(enc.repr_vecs[0:1]).to(self.device)
            failed_t = torch.from_numpy(enc.repr_vecs[1:2]).to(self.device)
            if session_state is not None and session_state.shape == (self.hidden_size,):
                sess_t = torch.from_numpy(np.asarray(session_state, dtype=np.float32)[None, :]).to(
                    self.device
                )
            else:
                sess_t = torch.zeros((1, self.hidden_size), dtype=torch.float32, device=self.device)
            logits_t = self.model.heads[head_name](action_t, failed_t, sess_t).reshape(2)
            logits_np = logits_t.detach().cpu().float().numpy()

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
        self.model.eval()
        with torch.no_grad():
            i_repr, _, _ = self.model.adapter.forward_levels(
                torch.from_numpy(sample["intent_hidden"]).to(self.device),
                torch.from_numpy(sample["intent_valid"]).to(self.device),
            )
            s_repr, _, _ = self.model.adapter.forward_levels(
                torch.from_numpy(sample["spans_hidden"]).to(self.device),
                torch.from_numpy(sample["spans_valid"]).to(self.device),
            )
            n = int(s_repr.size(0))
            if sample.get("session_hidden") is not None:
                _, sess_coarse, _ = self.model.adapter.forward_levels(
                    torch.from_numpy(sample["session_hidden"]).to(self.device),
                    torch.from_numpy(sample["session_valid"]).to(self.device),
                )
            else:
                sess_coarse = torch.zeros(
                    (1, self.hidden_size), dtype=torch.float32, device=self.device
                )
            logits_t = self.model.heads[head_name](
                s_repr, i_repr.expand(n, -1), sess_coarse.expand(n, -1)
            ).reshape(n)
            logits_np = logits_t.detach().cpu().float().numpy()
        temp = float(self.head_specs[head_name].temperature_vector()[0])
        return logits_np, _sigmoid_np(logits_np / temp)

    def predict_guard_from_hidden(
        self,
        batch: dict[str, Any],
        *,
        head_name: str = "guard",
    ) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        with torch.no_grad():
            a_repr, _, _ = self.model.adapter.forward_levels(
                torch.from_numpy(batch["action_hidden"]).to(self.device),
                torch.from_numpy(batch["action_valid"]).to(self.device),
            )
            f_repr, _, _ = self.model.adapter.forward_levels(
                torch.from_numpy(batch["failed_hidden"]).to(self.device),
                torch.from_numpy(batch["failed_valid"]).to(self.device),
            )
            if batch.get("session_hidden") is not None:
                _, s_coarse, _ = self.model.adapter.forward_levels(
                    torch.from_numpy(batch["session_hidden"]).to(self.device),
                    torch.from_numpy(batch["session_valid"]).to(self.device),
                )
            else:
                s_coarse = torch.zeros(
                    (int(a_repr.size(0)), self.hidden_size),
                    dtype=torch.float32,
                    device=self.device,
                )
            logits_t = self.model.heads[head_name](a_repr, f_repr, s_coarse)
            logits_np = logits_t.detach().cpu().float().numpy()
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
        optimizer.zero_grad(set_to_none=True)

        n_micro = float(len(micro_batches))
        total_val = 0.0
        aux_val = 0.0

        for sample in micro_batches:
            with self._amp_ctx():
                i_repr, _, i_levels = self.model.adapter.forward_levels(
                    torch.from_numpy(sample["intent_hidden"]).to(self.device),
                    torch.from_numpy(sample["intent_valid"]).to(self.device),
                )
                s_repr, _, s_levels = self.model.adapter.forward_levels(
                    torch.from_numpy(sample["spans_hidden"]).to(self.device),
                    torch.from_numpy(sample["spans_valid"]).to(self.device),
                )
                n = int(s_repr.size(0))
                if sample.get("session_hidden") is not None:
                    _, sess_coarse, _ = self.model.adapter.forward_levels(
                        torch.from_numpy(sample["session_hidden"]).to(self.device),
                        torch.from_numpy(sample["session_valid"]).to(self.device),
                    )
                    if detach_session_state:
                        sess_coarse = sess_coarse.detach()
                else:
                    sess_coarse = torch.zeros(
                        (1, self.hidden_size), dtype=torch.float32, device=self.device
                    )

                logits = self.model.heads[head_name](
                    s_repr, i_repr.expand(n, -1), sess_coarse.expand(n, -1)
                ).reshape(n)
                labels = torch.from_numpy(np.asarray(sample["labels"], dtype=np.float32)).to(
                    self.device
                )
                primary, _, _ = span_ranking_bce_loss_torch(
                    logits.float(),
                    labels,
                    margin=ranking_margin,
                    ranking_weight=ranking_loss_weight,
                    bce_weight=bce_loss_weight,
                    label_smoothing=label_smoothing,
                )
                if recursive_loss_weight > 0.0:
                    aux = 0.5 * (
                        recursive_consistency_loss_torch(i_levels)
                        + recursive_consistency_loss_torch(s_levels)
                    )
                    loss = primary + recursive_loss_weight * aux
                else:
                    aux = torch.zeros((), dtype=torch.float32, device=self.device)
                    loss = primary

            (loss / n_micro).backward()
            total_val += float(loss.detach().cpu().item())
            aux_val += float(aux.detach().cpu().item())

        grad_norm_val = 0.0
        if max_grad_norm > 0.0:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
            grad_norm_val = float(grad_norm_t.detach().cpu().item())

        optimizer.step()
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
        optimizer.zero_grad(set_to_none=True)

        n_micro = float(len(micro_batches))
        total_val = 0.0
        aux_val = 0.0

        for batch in micro_batches:
            with self._amp_ctx():
                a_repr, _, a_levels = self.model.adapter.forward_levels(
                    torch.from_numpy(batch["action_hidden"]).to(self.device),
                    torch.from_numpy(batch["action_valid"]).to(self.device),
                )
                f_repr, _, f_levels = self.model.adapter.forward_levels(
                    torch.from_numpy(batch["failed_hidden"]).to(self.device),
                    torch.from_numpy(batch["failed_valid"]).to(self.device),
                )
                bsz = int(a_repr.size(0))
                if batch.get("session_hidden") is not None:
                    _, sess_coarse, _ = self.model.adapter.forward_levels(
                        torch.from_numpy(batch["session_hidden"]).to(self.device),
                        torch.from_numpy(batch["session_valid"]).to(self.device),
                    )
                    if detach_session_state:
                        sess_coarse = sess_coarse.detach()
                else:
                    sess_coarse = torch.zeros(
                        (bsz, self.hidden_size), dtype=torch.float32, device=self.device
                    )

                logits = self.model.heads[head_name](a_repr, f_repr, sess_coarse)
                targets = torch.from_numpy(np.asarray(batch["targets"], dtype=np.float32)).to(
                    self.device
                )
                primary = guard_focal_loss_torch(
                    logits.float(),
                    targets,
                    alpha=focal_alpha,
                    gamma=focal_gamma,
                    label_smoothing=label_smoothing,
                )
                if recursive_loss_weight > 0.0:
                    aux = 0.5 * (
                        recursive_consistency_loss_torch(a_levels)
                        + recursive_consistency_loss_torch(f_levels)
                    )
                    loss = primary + recursive_loss_weight * aux
                else:
                    aux = torch.zeros((), dtype=torch.float32, device=self.device)
                    loss = primary

            (loss / n_micro).backward()
            total_val += float(loss.detach().cpu().item())
            aux_val += float(aux.detach().cpu().item())

        grad_norm_val = 0.0
        if max_grad_norm > 0.0:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
            grad_norm_val = float(grad_norm_t.detach().cpu().item())

        optimizer.step()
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
        all_flat = {
            k: np.ascontiguousarray(v.detach().cpu().float().numpy(), dtype=np.float32)
            for k, v in self.model.state_dict().items()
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

        torch_state = {
            k: torch.from_numpy(v).to(device=self.device, dtype=torch.float32)
            for k, v in tensors.items()
        }
        self.model.load_state_dict(torch_state, strict=False)
        self.model.eval()
        self._optimizer = None
        return meta
