"""Frozen backbone extractors (DummyBackbone and lazy HuggingFaceBackbone) and length alignment."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..config import BackboneConfig

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def compute_level_valid_steps(
    valid_lengths: np.ndarray,
    chunk_sizes: list[int],
) -> list[np.ndarray]:
    """Compute per-level valid step counts for token (stride=1) and each chunked level.

    Level 0: ``valid_lengths`` (token stride = 1)
    Level k >= 1 (stride S_k = prod(chunk_sizes[:k])):
        ``0`` if ``valid_lengths == 0`` else ``ceil(valid_lengths / S_k)``.
    """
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
    """Normalize variable-length hidden sequences into a chunk-aligned float32 batch.

    Contract:
    - ``max_aligned = (max_position_embeddings // alignment) * alignment``
    - ``T_raw == 0`` -> zero-padded to batch ``T >= alignment`` with ``valid_len = 0``
    - ``T_raw > max_aligned`` -> truncated to ``max_aligned`` (tail-first when ``tail_priority=True``)
    - ``0 < T_raw <= max_aligned`` -> right-padded with ``0.0`` to a multiple of ``alignment``
    """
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
        seed: int = 202604,
    ) -> None:
        self.backbone_id = backbone_id
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens

        rng = np.random.default_rng(seed + hidden_size)
        table = rng.standard_normal((vocab_size, hidden_size)).astype(np.float32)
        norms = np.linalg.norm(table, axis=1, keepdims=True)
        self._table = (table / np.maximum(norms, 1e-8)).astype(np.float32)

    def _tokenize(self, text: str) -> list[int]:
        if not text or not text.strip():
            return []
        tokens = _WORD_RE.findall(text.lower())[: self.max_tokens]
        ids: list[int] = []
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            ids.append(int.from_bytes(digest, "little") % self.vocab_size)
        return ids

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


class HuggingFaceBackbone:
    """Lazy-imported frozen HuggingFace AutoModel feature extractor (e.g. `Qwen/Qwen3.5-4B-Base`)."""

    def __init__(
        self,
        model_id: str,
        *,
        model_path: str | None = None,
        max_tokens: int = 256,
        device: str = "auto",
        micro_batch_size: int = 16,
    ) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceBackbone requires `torch` and `transformers` "
                "(install with `uv sync --extra torch --extra train`)."
            ) from exc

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
        self._micro_batch_size = max(1, int(micro_batch_size))

        source = model_path if model_path else model_id
        load_kwargs: dict[str, Any] = {}
        if model_path:
            load_kwargs["local_files_only"] = True

        self._tokenizer = AutoTokenizer.from_pretrained(source, **load_kwargs)
        if self._tokenizer.pad_token is None and self._tokenizer.eos_token is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model_kwargs = dict(load_kwargs)
        if self._device.type in ("cuda", "mps"):
            model_kwargs["dtype"] = torch.bfloat16

        raw_model = AutoModel.from_pretrained(source, **model_kwargs)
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
        """Run batched forward pass on non-empty texts and slice to true unpadded token lengths."""
        results: list[np.ndarray] = []
        for start in range(0, len(texts), self._micro_batch_size):
            chunk = texts[start : start + self._micro_batch_size]
            encoded = self._tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"].to(self._device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask_dev = attention_mask.to(self._device)
                lengths = attention_mask.sum(dim=1).tolist()
            else:
                attention_mask_dev = None
                lengths = [int(input_ids.shape[1])] * len(chunk)

            if input_ids.shape[1] == 0:
                results.extend([np.zeros((0, self.hidden_size), dtype=np.float32) for _ in chunk])
                continue

            with self._torch.no_grad():
                outputs = self._model(input_ids=input_ids, attention_mask=attention_mask_dev)
                hidden_batch = outputs.last_hidden_state.detach().cpu().float().numpy()

            for row_idx, length in enumerate(lengths):
                valid_len = int(length)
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


def build_backbone(cfg: BackboneConfig) -> BackboneProtocol:
    """Instantiate a frozen backbone from `BackboneConfig`."""
    if cfg.kind == "dummy":
        return DummyBackbone(
            backbone_id=cfg.backbone_id,
            hidden_size=cfg.hidden_size,
            max_tokens=cfg.max_tokens,
        )
    if cfg.kind == "huggingface":
        return HuggingFaceBackbone(
            cfg.backbone_id,
            model_path=cfg.model_path,
            max_tokens=cfg.max_tokens,
            device=cfg.device,
        )
    raise ValueError(f"Unsupported backbone kind: {cfg.kind!r}")
