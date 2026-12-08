"""Leak-free group splitting (`task_id` / `repo`) and Backbone Feature Cache."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np

from ..backends.backbone import BackboneProtocol, pad_hidden_batch
from ..schemas import AdapterConfig, GuardTrainingExample, SpanTrainingExample

_RecordT = TypeVar("_RecordT", SpanTrainingExample, GuardTrainingExample)


class DataContaminationError(ValueError):
    """Raised when benchmark-excluded task IDs are detected in a training split."""


def load_exclude_task_ids(path: str | Path) -> set[str]:
    """Load task IDs to exclude from either a newline-delimited text file or JSON file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return set()
    if p.suffix.lower() == ".json" or text.startswith(("[", "{")):
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return {str(item).strip() for item in parsed if str(item).strip()}
        if isinstance(parsed, dict) and isinstance(parsed.get("task_ids"), list):
            return {str(item).strip() for item in parsed["task_ids"] if str(item).strip()}
        raise ValueError(
            f"Unsupported JSON format in {p}: expected list of task IDs or {{'task_ids': [...]}}"
        )
    ids: set[str] = set()
    for line in text.splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith("#"):
            ids.add(cleaned)
    return ids


def filter_excluded_examples(
    examples: list[_RecordT],
    exclude_task_ids: set[str] | None,
) -> tuple[list[_RecordT], int]:
    """Remove any examples whose `task_id` belongs to `exclude_task_ids`."""
    if not exclude_task_ids:
        return list(examples), 0
    kept = [ex for ex in examples if ex.task_id not in exclude_task_ids]
    return kept, len(examples) - len(kept)


def assert_no_excluded_tasks(
    examples: list[_RecordT],
    exclude_task_ids: set[str] | None,
    *,
    split_name: str = "train",
) -> None:
    """Audit that zero excluded benchmark task IDs appear in `examples`."""
    if not exclude_task_ids:
        return
    leaked = sorted({ex.task_id for ex in examples if ex.task_id in exclude_task_ids})
    if leaked:
        raise DataContaminationError(
            f"Benchmark contamination detected in {split_name} split: "
            f"{len(leaked)} excluded task_id(s) present ({leaked[:5]})"
        )


def split_by_group(
    examples: list[_RecordT],
    *,
    group_key: Literal["task_id", "repo"] = "task_id",
    val_ratio: float = 0.2,
    seed: int = 42,
    exclude_task_ids: set[str] | None = None,
) -> tuple[list[_RecordT], list[_RecordT]]:
    """Split examples into `(train, val)` strictly grouped by `task_id` or `repo`.

    Guarantees zero leakage: no group key value ever appears in both splits, and
    no task in `exclude_task_ids` can enter the train split.
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    filtered, _ = filter_excluded_examples(examples, exclude_task_ids)
    if not filtered:
        return [], []

    grouped: dict[str, list[_RecordT]] = {}
    for ex in filtered:
        key = str(getattr(ex, group_key))
        grouped.setdefault(key, []).append(ex)

    groups = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)

    if val_ratio == 0.0 or len(groups) == 1:
        val_group_set: set[str] = set()
    else:
        n_val = max(1, int(round(len(groups) * val_ratio)))
        n_val = min(n_val, len(groups) - 1)
        val_group_set = set(groups[:n_val])

    train_split: list[_RecordT] = []
    val_split: list[_RecordT] = []
    for g in groups:
        if g in val_group_set:
            val_split.extend(grouped[g])
        else:
            train_split.extend(grouped[g])

    # Hard invariants: zero group overlap & zero benchmark contamination.
    train_ids = {str(getattr(ex, group_key)) for ex in train_split}
    val_ids = {str(getattr(ex, group_key)) for ex in val_split}
    if not train_ids.isdisjoint(val_ids):
        raise AssertionError("Data leakage detected between train and val splits")
    assert_no_excluded_tasks(train_split, exclude_task_ids, split_name="train")

    return train_split, val_split


class BackboneFeatureCache:
    """In-memory and optional `.npz` disk cache for frozen backbone token-level outputs."""

    def __init__(
        self,
        backbone: BackboneProtocol,
        *,
        disk_cache_path: str | Path | None = None,
    ) -> None:
        self.backbone = backbone
        if disk_cache_path is not None:
            raw_path = Path(disk_cache_path)
            self.disk_cache_path: Path | None = (
                raw_path if raw_path.suffix == ".npz" else Path(f"{raw_path}.npz")
            )
        else:
            self.disk_cache_path = None
        self._store: dict[str, np.ndarray] = {}
        self.hits: int = 0
        self.misses: int = 0

        if self.disk_cache_path is not None and self.disk_cache_path.is_file():
            self.load_from_disk(self.disk_cache_path)

    def _cache_key(self, text: str) -> str:
        raw = f"{self.backbone.backbone_id}\0{text}".encode()
        return hashlib.sha256(raw).hexdigest()

    def get_sequence(self, text: str) -> np.ndarray:
        """Return cached `(T_raw, D_in)` float32 hidden states, computing only on cache miss."""
        key = self._cache_key(text)
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        arr = np.ascontiguousarray(self.backbone.encode_sequence(text), dtype=np.float32)
        self._store[key] = arr
        return arr

    def get_batch(
        self,
        texts: list[str],
        *,
        alignment: int,
        max_position_embeddings: int,
        tail_priority: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        keys = [self._cache_key(t) for t in texts]
        missing_texts: list[str] = []
        missing_keys: list[str] = []
        seen_missing: set[str] = set()
        for text, key in zip(texts, keys, strict=True):
            if key not in self._store and key not in seen_missing:
                seen_missing.add(key)
                missing_texts.append(text)
                missing_keys.append(key)

        if missing_texts:
            batch_fn = getattr(self.backbone, "encode_sequences", None)
            if callable(batch_fn):
                computed = batch_fn(missing_texts)
            else:
                computed = [self.backbone.encode_sequence(t) for t in missing_texts]
            for key, arr in zip(missing_keys, computed, strict=True):
                self._store[key] = np.ascontiguousarray(arr, dtype=np.float32)
            self.misses += len(missing_keys)
            # Duplicate misses within the same batch count as hits after first materialization
            self.hits += len(texts) - len(missing_keys)
        else:
            self.hits += len(texts)

        seqs = [self._store[k] for k in keys]
        return pad_hidden_batch(
            seqs,
            hidden_size=self.backbone.hidden_size,
            alignment=alignment,
            max_position_embeddings=max_position_embeddings,
            tail_priority=tail_priority,
        )

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return float(self.hits / total) if total > 0 else 0.0

    def __len__(self) -> int:
        return len(self._store)

    def save_to_disk(self, path: str | Path | None = None) -> Path:
        raw_target = Path(path) if path is not None else self.disk_cache_path
        if raw_target is None:
            raise ValueError("No disk cache path specified")
        target = raw_target if raw_target.suffix == ".npz" else Path(f"{raw_target}.npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            with tmp_path.open("wb") as fh:
                np.savez(fh, **self._store)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    def load_from_disk(self, path: str | Path) -> int:
        loaded = 0
        with np.load(str(path), allow_pickle=False) as archive:
            for key in archive.files:
                self._store[key] = np.ascontiguousarray(archive[key], dtype=np.float32)
                loaded += 1
        return loaded


def build_span_micro_batches(
    examples: list[SpanTrainingExample],
    cache: BackboneFeatureCache,
    adapter_cfg: AdapterConfig,
) -> list[dict[str, Any]]:
    """Materialize cached hidden-feature micro-batches for SpanScorerHead training/eval."""
    align = adapter_cfg.chunk_alignment
    max_pos = adapter_cfg.max_position_embeddings
    batches: list[dict[str, Any]] = []

    for ex in examples:
        i_h, i_v = cache.get_batch([ex.intent], alignment=align, max_position_embeddings=max_pos)
        s_h, s_v = cache.get_batch(
            [s.text for s in ex.spans], alignment=align, max_position_embeddings=max_pos
        )
        if ex.session_context.strip():
            c_h, c_v = cache.get_batch(
                [ex.session_context], alignment=align, max_position_embeddings=max_pos
            )
        else:
            c_h, c_v = None, None
        batches.append(
            {
                "task_id": ex.task_id,
                "intent_hidden": i_h,
                "intent_valid": i_v,
                "spans_hidden": s_h,
                "spans_valid": s_v,
                "session_hidden": c_h,
                "session_valid": c_v,
                "labels": np.asarray(ex.labels, dtype=np.float32),
                "spans": ex.spans,
            }
        )
    return batches


def build_guard_micro_batches(
    examples: list[GuardTrainingExample],
    cache: BackboneFeatureCache,
    adapter_cfg: AdapterConfig,
    *,
    micro_batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Materialize cached hidden-feature micro-batches for GuardHead training/eval."""
    align = adapter_cfg.chunk_alignment
    max_pos = adapter_cfg.max_position_embeddings
    batches: list[dict[str, Any]] = []

    for start in range(0, len(examples), micro_batch_size):
        chunk = examples[start : start + micro_batch_size]
        a_h, a_v = cache.get_batch(
            [ex.proposed_action for ex in chunk],
            alignment=align,
            max_position_embeddings=max_pos,
        )
        f_h, f_v = cache.get_batch(
            [ex.failed_history for ex in chunk],
            alignment=align,
            max_position_embeddings=max_pos,
        )
        has_sess = any(ex.session_context.strip() for ex in chunk)
        if has_sess:
            c_h, c_v = cache.get_batch(
                [ex.session_context for ex in chunk],
                alignment=align,
                max_position_embeddings=max_pos,
            )
        else:
            c_h, c_v = None, None
        targets = np.asarray(
            [[ex.repeat_failure_label, ex.scope_drift_label] for ex in chunk],
            dtype=np.float32,
        )
        batches.append(
            {
                "action_hidden": a_h,
                "action_valid": a_v,
                "failed_hidden": f_h,
                "failed_valid": f_v,
                "session_hidden": c_h,
                "session_valid": c_v,
                "targets": targets,
            }
        )
    return batches
