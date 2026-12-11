"""Frozen backbone extractors (Dummy, MLX Native via mlx-lm, HuggingFace PyTorch) and alignment."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import sys
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from ..config import BackboneConfig
from ..deps import convert_import_error
from ..paths import is_hf_repo_cached

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
_DOWNLOAD_NOTICE = (
    "初回のみベースモデル {backbone_id} を Hugging Face からダウンロードします"
    "（数分かかる場合があります）"
)


def _announce_download(backbone_id: str, model_path: str | None) -> None:
    """Tell the user once, before loading, that the base model must be downloaded."""
    if model_path or is_hf_repo_cached(backbone_id):
        return
    print(_DOWNLOAD_NOTICE.format(backbone_id=backbone_id), file=sys.stderr, flush=True)


def cuda_native_bf16_supported(device: Any | None = None) -> bool:
    """Return True only when the target CUDA device natively supports bfloat16 (SM 8.0+).

    PyTorch 2.3+ defaults ``torch.cuda.is_bf16_supported(including_emulation=True)``, which
    returns ``True`` on Turing GPUs such as Google Colab T4 (Compute Capability 7.5) via
    software emulation. Checking both compute capability (``major >= 8``) and
    ``including_emulation=False`` ensures T4 GPUs reliably trigger the safe fallback path.
    """
    import torch

    if device is not None:
        dev_type = getattr(device, "type", None)
        if dev_type is not None and dev_type != "cuda":
            return False
        if isinstance(device, str) and not device.startswith("cuda"):
            return False

    if not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None):
        return True

    try:
        major, _ = torch.cuda.get_device_capability(device)
        if int(major) < 8:
            return False
    except Exception:
        pass

    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        try:
            major, _ = torch.cuda.get_device_capability(device)
            return int(major) >= 8
        except Exception:
            return bool(torch.cuda.is_bf16_supported())


def truncate_token_ids(
    token_ids: list[int],
    max_tokens: int,
    *,
    strategy: Literal["head_tail", "head", "tail"] = "head_tail",
) -> list[int]:
    """Truncate a token sequence preserving both head (location) and tail (traceback/error)."""
    if len(token_ids) <= max_tokens:
        return token_ids
    if max_tokens <= 0:
        return []
    if strategy == "head":
        return token_ids[:max_tokens]
    if strategy == "tail":
        return token_ids[-max_tokens:]
    head_len = max_tokens // 2
    tail_len = max_tokens - head_len
    if head_len == 0:
        return token_ids[-tail_len:]
    return token_ids[:head_len] + token_ids[-tail_len:]


def compute_level_valid_steps(
    valid_lengths: np.ndarray,
    chunk_sizes: list[int],
) -> list[np.ndarray]:
    """Compute per-level valid step counts for token (stride=1) and each chunked level."""
    vl = np.asarray(valid_lengths, dtype=np.int32).reshape(-1)
    steps: list[np.ndarray] = [vl]
    stride = 1
    for cs in chunk_sizes:
        stride *= int(cs)
        lvl = np.where(vl == 0, 0, (vl + stride - 1) // stride).astype(np.int32)
        steps.append(lvl)
    return steps


def pad_hidden_batch(
    sequences: list[np.ndarray],
    *,
    hidden_size: int,
    alignment: int,
    max_position_embeddings: int,
    tail_priority: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize variable-length hidden sequences into a chunk-aligned float32 batch."""
    if alignment < 1:
        raise ValueError(f"alignment must be >= 1, got {alignment}")
    max_aligned = (max_position_embeddings // alignment) * alignment
    if max_aligned < alignment:
        raise ValueError(
            f"max_position_embeddings ({max_position_embeddings}) < alignment ({alignment})"
        )

    batch_size = len(sequences)
    if batch_size == 0:
        return (
            np.zeros((0, alignment, hidden_size), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    clipped: list[np.ndarray] = []
    valid_lens: list[int] = []
    for seq in sequences:
        arr = np.asarray(seq, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != hidden_size:
            raise ValueError(
                f"Expected hidden sequence shape (T, {hidden_size}), got {tuple(arr.shape)}"
            )
        t_raw = int(arr.shape[0])
        if t_raw == 0:
            clipped.append(np.zeros((0, hidden_size), dtype=np.float32))
            valid_lens.append(0)
        elif t_raw > max_aligned:
            sliced = arr[-max_aligned:] if tail_priority else arr[:max_aligned]
            clipped.append(sliced)
            valid_lens.append(max_aligned)
        else:
            clipped.append(arr)
            valid_lens.append(t_raw)

    max_len = max(valid_lens)
    target_len = alignment if max_len == 0 else int(math.ceil(max_len / alignment) * alignment)
    target_len = min(target_len, max_aligned)

    batch = np.zeros((batch_size, target_len, hidden_size), dtype=np.float32)
    for i, arr in enumerate(clipped):
        length = valid_lens[i]
        if length > 0:
            batch[i, :length, :] = arr[:length, :]

    return batch, np.asarray(valid_lens, dtype=np.int32)


@runtime_checkable
class BackboneProtocol(Protocol):
    """Frozen feature extractor producing token-level hidden states."""

    backbone_id: str
    hidden_size: int

    def encode_sequence(self, text: str) -> np.ndarray: ...

    def encode_batch(
        self,
        texts: list[str],
        *,
        alignment: int,
        max_position_embeddings: int,
        tail_priority: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]: ...


class DummyBackbone:
    """Deterministic frozen hash-embedding backbone for unit tests, parity checks, and CI."""

    def __init__(
        self,
        *,
        backbone_id: str = "dummy-hash-64",
        hidden_size: int = 64,
        vocab_size: int = 4096,
        max_tokens: int = 256,
        truncation_strategy: Literal["head_tail", "head", "tail"] = "head_tail",
        seed: int = 202604,
    ) -> None:
        self.backbone_id = backbone_id
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens
        self.truncation_strategy = truncation_strategy

        rng = np.random.default_rng(seed + hidden_size)
        table = rng.standard_normal((vocab_size, hidden_size)).astype(np.float32)
        norms = np.linalg.norm(table, axis=1, keepdims=True)
        self._table = (table / np.maximum(norms, 1e-8)).astype(np.float32)

    def _tokenize(self, text: str) -> list[int]:
        if not text or not text.strip():
            return []
        tokens = _WORD_RE.findall(text.lower())
        ids: list[int] = []
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            ids.append(int.from_bytes(digest, "little") % self.vocab_size)
        return truncate_token_ids(ids, self.max_tokens, strategy=self.truncation_strategy)

    def encode_sequence(self, text: str) -> np.ndarray:
        """Encode a single text to `(T_raw, hidden_size)` float32 hidden states."""
        ids = self._tokenize(text)
        if not ids:
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        return self._table[np.asarray(ids, dtype=np.int32)].copy()

    def encode_batch(
        self,
        texts: list[str],
        *,
        alignment: int,
        max_position_embeddings: int,
        tail_priority: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        seqs = [self.encode_sequence(t) for t in texts]
        return pad_hidden_batch(
            seqs,
            hidden_size=self.hidden_size,
            alignment=alignment,
            max_position_embeddings=max_position_embeddings,
            tail_priority=tail_priority,
        )


def _extract_mlx_hidden_size(model: Any) -> int:
    """Resolve text hidden_size from an `mlx-lm` model or multimodal wrapper."""
    args = getattr(model, "args", None)
    if args is not None:
        if hasattr(args, "hidden_size") and getattr(args, "hidden_size", None) is not None:
            return int(args.hidden_size)
        text_cfg = getattr(args, "text_config", None)
        if isinstance(text_cfg, dict) and "hidden_size" in text_cfg:
            return int(text_cfg["hidden_size"])
        if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
            return int(text_cfg.hidden_size)
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    embed = getattr(inner, "embed_tokens", None)
    if embed is not None and hasattr(embed, "weight"):
        return int(embed.weight.shape[-1])
    raise ValueError(f"Could not determine hidden_size from mlx-lm model {type(model).__name__}")


class MlxNativeBackbone:
    """Zero-copy Apple Silicon MLX native backbone powered by `mlx-lm` (no PyTorch MPS)."""

    def __init__(
        self,
        model_id: str,
        *,
        model_path: str | None = None,
        max_tokens: int = 256,
        truncation_strategy: Literal["head_tail", "head", "tail"] = "head_tail",
        micro_batch_size: int = 24,
    ) -> None:
        try:
            import mlx.core as mx
            import mlx_lm
        except ModuleNotFoundError as exc:
            missing = convert_import_error(
                exc,
                purpose="the MLX backbone",
                extra="mlx",
            )
            if missing is not None:
                raise missing from exc
            raise

        self._mx: Any = mx
        self.backbone_id = model_id
        self.max_tokens = max_tokens
        self.truncation_strategy = truncation_strategy
        self._micro_batch_size = max(1, int(micro_batch_size))

        _announce_download(model_id, model_path)
        source = model_path if model_path else model_id
        raw_model, tokenizer = mlx_lm.load(source)
        # Skip multimodal vision tower and unwrap directly to the text hidden-state encoder.
        lm = getattr(raw_model, "language_model", raw_model)
        inner = getattr(lm, "model", lm)
        inner.eval()
        # Materialize all weights up front so cross-thread FastAPI inference stays stream-safe.
        mx.eval(inner.parameters())

        self._model: Any = inner
        self._tokenizer: Any = tokenizer
        self.hidden_size: int = _extract_mlx_hidden_size(raw_model)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", 0)
        self._pad_token_id: int = int(pad_id or 0)

    def _encode_ids(self, text: str) -> list[int]:
        if not text or not text.strip():
            return []
        ids = list(self._tokenizer.encode(text, add_special_tokens=False))
        return truncate_token_ids(ids, self.max_tokens, strategy=self.truncation_strategy)

    def encode_batch_mlx(
        self,
        texts: list[str],
        *,
        alignment: int,
        max_position_embeddings: int,
    ) -> tuple[Any, Any]:
        """Zero-copy MLX hidden-state extraction returning `(hidden_mx, valid_lengths_mx)`."""
        mx = self._mx
        max_aligned = (max_position_embeddings // alignment) * alignment
        if max_aligned < alignment:
            raise ValueError(
                f"max_position_embeddings ({max_position_embeddings}) < alignment ({alignment})"
            )

        bsz = len(texts)
        if bsz == 0:
            return (
                mx.zeros((0, alignment, self.hidden_size), dtype=mx.float32),
                mx.zeros((0,), dtype=mx.int32),
            )

        effective_max = min(self.max_tokens, max_aligned)
        all_ids = [
            truncate_token_ids(
                self._encode_ids(t), effective_max, strategy=self.truncation_strategy
            )
            for t in texts
        ]
        valid_lens = [len(ids) for ids in all_ids]
        max_len = max(valid_lens)
        if max_len == 0:
            return (
                mx.zeros((bsz, alignment, self.hidden_size), dtype=mx.float32),
                mx.zeros((bsz,), dtype=mx.int32),
            )

        target_len = min(int(math.ceil(max_len / alignment) * alignment), max_aligned)
        non_empty_indices = [i for i, vl in enumerate(valid_lens) if vl > 0]

        # Run batched causal forward only on non-empty rows, right-padded to batch max_len.
        # Because causal attention masks future positions, valid positions 0..vl-1 are
        # strictly unaffected by right padding tokens.
        out_rows: dict[int, Any] = {}
        for start in range(0, len(non_empty_indices), self._micro_batch_size):
            sub_indices = non_empty_indices[start : start + self._micro_batch_size]
            sub_ids = [all_ids[i] for i in sub_indices]
            sub_max = max(len(ids) for ids in sub_ids)
            padded_ids = [ids + [self._pad_token_id] * (sub_max - len(ids)) for ids in sub_ids]
            id_arr = mx.array(padded_ids, dtype=mx.int32)
            hidden_sub = self._model(id_arr).astype(mx.float32)  # (b_sub, sub_max, D_in)

            # Zero out right-padding slots and pad along time to `target_len`.
            pos = mx.arange(sub_max, dtype=mx.int32)[None, :]
            sub_vl = mx.array([len(ids) for ids in sub_ids], dtype=mx.int32)
            valid_mask = (pos < sub_vl[:, None]).astype(mx.float32)[..., None]
            hidden_sub = hidden_sub * valid_mask
            if sub_max < target_len:
                pad_tail = mx.zeros(
                    (len(sub_indices), target_len - sub_max, self.hidden_size),
                    dtype=mx.float32,
                )
                hidden_sub = mx.concatenate([hidden_sub, pad_tail], axis=1)

            for local_i, orig_i in enumerate(sub_indices):
                out_rows[orig_i] = hidden_sub[local_i]

        zero_row = mx.zeros((target_len, self.hidden_size), dtype=mx.float32)
        stacked = mx.stack([out_rows.get(i, zero_row) for i in range(bsz)], axis=0)
        vl_mx = mx.array(valid_lens, dtype=mx.int32)
        return stacked, vl_mx

    def encode_sequences(self, texts: list[str]) -> list[np.ndarray]:
        """Encode texts into unpadded float32 NumPy arrays (used by Feature Cache & parity tests)."""
        if not texts:
            return []
        mx = self._mx
        all_ids = [self._encode_ids(t) for t in texts]
        non_empty = [i for i, ids in enumerate(all_ids) if ids]
        results: list[np.ndarray] = [
            np.zeros((0, self.hidden_size), dtype=np.float32) for _ in texts
        ]
        for start in range(0, len(non_empty), self._micro_batch_size):
            sub_indices = non_empty[start : start + self._micro_batch_size]
            sub_ids = [all_ids[i] for i in sub_indices]
            sub_max = max(len(ids) for ids in sub_ids)
            padded = [ids + [self._pad_token_id] * (sub_max - len(ids)) for ids in sub_ids]
            hidden_mx = self._model(mx.array(padded, dtype=mx.int32)).astype(mx.float32)
            mx.eval(hidden_mx)
            hidden_np = np.asarray(hidden_mx, dtype=np.float32)
            for local_i, orig_i in enumerate(sub_indices):
                vl = len(sub_ids[local_i])
                results[orig_i] = np.ascontiguousarray(hidden_np[local_i, :vl, :], dtype=np.float32)
        return results

    def encode_sequence(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        return self.encode_sequences([text])[0]

    def encode_batch(
        self,
        texts: list[str],
        *,
        alignment: int,
        max_position_embeddings: int,
        tail_priority: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        seqs = self.encode_sequences(texts)
        return pad_hidden_batch(
            seqs,
            hidden_size=self.hidden_size,
            alignment=alignment,
            max_position_embeddings=max_position_embeddings,
            tail_priority=tail_priority,
        )


class HuggingFaceBackbone:
    """Lazy-imported frozen HuggingFace PyTorch backbone (NVIDIA CUDA / Linux / CPU)."""

    def __init__(
        self,
        model_id: str,
        *,
        model_path: str | None = None,
        max_tokens: int = 256,
        truncation_strategy: Literal["head_tail", "head", "tail"] = "head_tail",
        device: str = "auto",
        micro_batch_size: int = 16,
    ) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ModuleNotFoundError as exc:
            missing = convert_import_error(
                exc,
                purpose="the HuggingFace backbone",
                extra="torch",
            )
            if missing is not None:
                raise missing from exc
            raise

        self._torch: Any = torch
        if device == "auto":
            if torch.cuda.is_available():
                resolved = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                resolved = "mps"
            else:
                resolved = "cpu"
        else:
            resolved = device
        self._device = torch.device(resolved)
        self.backbone_id = model_id
        self.max_tokens = max_tokens
        self.truncation_strategy = truncation_strategy
        self._micro_batch_size = max(1, int(micro_batch_size))

        _announce_download(model_id, model_path)
        source = model_path if model_path else model_id
        load_kwargs: dict[str, Any] = {}
        if model_path:
            load_kwargs["local_files_only"] = True

        self._tokenizer = AutoTokenizer.from_pretrained(source, **load_kwargs)
        if self._tokenizer.pad_token is None and self._tokenizer.eos_token is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._pad_token_id: int = int(
            self._tokenizer.pad_token_id
            if self._tokenizer.pad_token_id is not None
            else (self._tokenizer.eos_token_id or 0)
        )

        model_kwargs = dict(load_kwargs)
        selected_dtype: Any | None = None
        if self._device.type == "cuda":
            if cuda_native_bf16_supported(self._device):
                selected_dtype = torch.bfloat16
            else:
                logger.warning(
                    "CUDA device %s does not natively support bfloat16 (e.g., Turing T4 SM 7.5); "
                    "falling back to float16 for HuggingFaceBackbone %r.",
                    self._device,
                    source,
                )
                selected_dtype = torch.float16
        elif self._device.type == "mps":
            selected_dtype = torch.bfloat16

        self._dtype: Any | None = selected_dtype
        if selected_dtype is not None:
            model_kwargs["dtype"] = selected_dtype

        try:
            raw_model = AutoModel.from_pretrained(source, **model_kwargs)
        except TypeError as exc:
            if selected_dtype is not None and "dtype" in str(exc):
                legacy_kwargs = dict(load_kwargs)
                legacy_kwargs["torch_dtype"] = selected_dtype
                raw_model = AutoModel.from_pretrained(source, **legacy_kwargs)
            else:
                raise
        # Unwrap multimodal wrapper models (e.g., Qwen3_5Model) to their text encoder.
        text_model = getattr(raw_model, "language_model", raw_model)
        text_model.eval()
        for param in text_model.parameters():
            param.requires_grad_(False)
        text_model.to(self._device)
        self._model = text_model

        cfg = raw_model.config
        hidden_size = getattr(cfg, "hidden_size", None)
        if hidden_size is None:
            text_cfg = getattr(cfg, "text_config", None)
            hidden_size = getattr(text_cfg, "hidden_size", None)
        if hidden_size is None:
            raise ValueError(f"Could not determine hidden_size from config of {source!r}")
        self.hidden_size = int(hidden_size)

    def _encode_non_empty_batch(self, texts: list[str]) -> list[np.ndarray]:
        """Run batched forward pass with head-tail truncation and unpadded slicing."""
        torch = self._torch
        results: list[np.ndarray] = []
        for start in range(0, len(texts), self._micro_batch_size):
            chunk = texts[start : start + self._micro_batch_size]
            token_lists = [
                truncate_token_ids(
                    list(self._tokenizer.encode(t, add_special_tokens=False)),
                    self.max_tokens,
                    strategy=self.truncation_strategy,
                )
                for t in chunk
            ]
            lengths = [len(ids) for ids in token_lists]
            max_len = max(lengths)
            if max_len == 0:
                results.extend([np.zeros((0, self.hidden_size), dtype=np.float32) for _ in chunk])
                continue

            padded = [ids + [self._pad_token_id] * (max_len - len(ids)) for ids in token_lists]
            attn_mask = [[1] * len(ids) + [0] * (max_len - len(ids)) for ids in token_lists]
            input_ids = torch.tensor(padded, dtype=torch.long, device=self._device)
            attention_mask_dev = torch.tensor(attn_mask, dtype=torch.long, device=self._device)

            with torch.no_grad():
                outputs = self._model(input_ids=input_ids, attention_mask=attention_mask_dev)
                hidden_batch = outputs.last_hidden_state.detach().cpu().float().numpy()

            for row_idx, valid_len in enumerate(lengths):
                if valid_len <= 0:
                    results.append(np.zeros((0, self.hidden_size), dtype=np.float32))
                else:
                    results.append(
                        np.ascontiguousarray(hidden_batch[row_idx, :valid_len, :], dtype=np.float32)
                    )
        return results

    def encode_sequence(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        return self._encode_non_empty_batch([text])[0]

    def encode_sequences(self, texts: list[str]) -> list[np.ndarray]:
        """Encode a list of texts into unpadded `(T_i, hidden_size)` arrays using batched inference."""
        non_empty_indices = [i for i, t in enumerate(texts) if t and t.strip()]
        seqs: list[np.ndarray] = [np.zeros((0, self.hidden_size), dtype=np.float32) for _ in texts]
        if non_empty_indices:
            non_empty_texts = [texts[i] for i in non_empty_indices]
            encoded = self._encode_non_empty_batch(non_empty_texts)
            for idx, arr in zip(non_empty_indices, encoded, strict=True):
                seqs[idx] = arr
        return seqs

    def encode_batch(
        self,
        texts: list[str],
        *,
        alignment: int,
        max_position_embeddings: int,
        tail_priority: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        seqs = self.encode_sequences(texts)
        return pad_hidden_batch(
            seqs,
            hidden_size=self.hidden_size,
            alignment=alignment,
            max_position_embeddings=max_position_embeddings,
            tail_priority=tail_priority,
        )


def _mlx_lm_available() -> bool:
    try:
        import mlx.core as mx
        import mlx_lm  # noqa: F401

        _ = mx.array([0.0], dtype=mx.float32)
        mx.eval(_)
        return True
    except Exception:
        return False


def build_backbone(
    cfg: BackboneConfig,
    *,
    preferred_backend: str = "auto",
) -> BackboneProtocol:
    """Instantiate a frozen backbone from `BackboneConfig`.

    When ``cfg.kind == "auto"`` (or ``"mlx_native"``), selects ``MlxNativeBackbone`` on
    Apple Silicon MLX runs and ``HuggingFaceBackbone`` on PyTorch/CUDA runs.
    """
    if cfg.kind == "dummy":
        return DummyBackbone(
            backbone_id=cfg.backbone_id,
            hidden_size=cfg.hidden_size,
            max_tokens=cfg.max_tokens,
            truncation_strategy=cfg.truncation_strategy,
        )
    if cfg.kind == "mlx_native":
        return MlxNativeBackbone(
            cfg.backbone_id,
            model_path=cfg.model_path,
            max_tokens=cfg.max_tokens,
            truncation_strategy=cfg.truncation_strategy,
            micro_batch_size=cfg.micro_batch_size,
        )
    if cfg.kind == "auto":
        if preferred_backend == "mlx":
            # Explicit MLX request: let MlxNativeBackbone report the exact missing
            # package instead of silently loading the PyTorch backbone.
            return MlxNativeBackbone(
                cfg.backbone_id,
                model_path=cfg.model_path,
                max_tokens=cfg.max_tokens,
                truncation_strategy=cfg.truncation_strategy,
                micro_batch_size=cfg.micro_batch_size,
            )
        if preferred_backend == "auto" and _mlx_lm_available():
            return MlxNativeBackbone(
                cfg.backbone_id,
                model_path=cfg.model_path,
                max_tokens=cfg.max_tokens,
                truncation_strategy=cfg.truncation_strategy,
                micro_batch_size=cfg.micro_batch_size,
            )
        return HuggingFaceBackbone(
            cfg.backbone_id,
            model_path=cfg.model_path,
            max_tokens=cfg.max_tokens,
            truncation_strategy=cfg.truncation_strategy,
            device=cfg.device,
            micro_batch_size=cfg.micro_batch_size,
        )
    if cfg.kind == "huggingface":
        return HuggingFaceBackbone(
            cfg.backbone_id,
            model_path=cfg.model_path,
            max_tokens=cfg.max_tokens,
            truncation_strategy=cfg.truncation_strategy,
            device=cfg.device,
            micro_batch_size=cfg.micro_batch_size,
        )
    raise ValueError(f"Unsupported backbone kind: {cfg.kind!r}")
