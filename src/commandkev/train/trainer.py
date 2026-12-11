"""Unified MLX / PyTorch training orchestration ported from `photon_mlx.trainer`."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..backends.backbone import build_backbone
from ..config import EarlyStoppingConfig, TrainConfig, TrainingHyperparams
from ..data.dataset import (
    BackboneFeatureCache,
    build_guard_micro_batches,
    build_span_micro_batches,
)
from ..deps import convert_import_error
from ..schemas import GuardTrainingExample, SpanTrainingExample

_EVAL_ONLY_KEYS = frozenset(
    {
        "val_loss",
        "best",
        "best_step",
        "best_val_loss",
        "patience_counter",
        "early_stopped",
        "early_stop_reason",
    }
)


@dataclass
class TrainState:
    """Mutable training loop state mirrored from `photon_mlx.trainer.TrainState`."""

    epoch: int = 0
    step: int = 0
    best_val_loss: float = float("inf")
    best_step: int = 0
    patience_counter: int = 0
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)


@dataclass
class TrainResult:
    """Summary returned by `train_model`."""

    weights_path: Path
    meta_path: Path
    log_path: Path
    backend_name: str
    epochs_run: int
    steps_run: int
    initial_train_loss: float
    final_train_loss: float
    best_val_loss: float
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    train_losses: list[float]
    val_losses: list[float]
    feature_cache_path: Path | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "weights_path": str(self.weights_path),
            "meta_path": str(self.meta_path),
            "log_path": str(self.log_path),
            "backend_name": self.backend_name,
            "epochs_run": self.epochs_run,
            "steps_run": self.steps_run,
            "initial_train_loss": round(self.initial_train_loss, 6),
            "final_train_loss": round(self.final_train_loss, 6),
            "best_val_loss": round(self.best_val_loss, 6),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "feature_cache_path": (
                str(self.feature_cache_path) if self.feature_cache_path is not None else None
            ),
        }


def select_backend_name(requested: str = "auto") -> str:
    """Resolve `'auto'` to `'mlx'` when Apple Silicon Metal is available, else `'torch'`."""
    if requested in ("mlx", "torch"):
        return requested
    if requested != "auto":
        raise ValueError(f"Unsupported training backend: {requested!r}")
    try:
        import mlx.core as mx

        _ = mx.array([0.0], dtype=mx.float32)
        mx.eval(_)
        return "mlx"
    except Exception:
        return "torch"


def build_trainable_backend(
    cfg: TrainConfig,
    *,
    backend_name: str = "auto",
) -> Any:
    """Instantiate an MLX or PyTorch backend configured from `TrainConfig`."""
    resolved = select_backend_name(backend_name)
    backbone = build_backbone(cfg.backbone, preferred_backend=resolved)
    if resolved == "mlx":
        try:
            from ..backends.mlx_backend import MlxSignalBackend
        except ImportError as exc:
            missing = convert_import_error(
                exc,
                purpose="'kev train / calibrate / eval / bench'",
                extra="mlx",
                fallback_module="mlx",
            )
            if missing is not None:
                raise missing from exc
            raise

        return MlxSignalBackend(
            cfg.adapter,
            backbone=backbone,
            head_specs=dict(cfg.heads),
            seed=cfg.training.seed,
        )

    try:
        from ..backends.torch_backend import TorchSignalBackend
    except ImportError as exc:
        missing = convert_import_error(
            exc,
            purpose="'kev train / calibrate / eval / bench'",
            extra="torch",
            fallback_module="torch",
        )
        if missing is not None:
            raise missing from exc
        raise

    return TorchSignalBackend(
        cfg.adapter,
        backbone=backbone,
        head_specs=dict(cfg.heads),
        device=cfg.backbone.device,
        use_amp=cfg.training.use_amp,
        seed=cfg.training.seed,
    )


def _lr_at_step(step: int, total_steps: int, hp: TrainingHyperparams) -> float:
    """Linear warmup + cosine decay learning rate schedule."""
    if total_steps <= 1:
        return hp.learning_rate
    warmup_steps = int(total_steps * hp.warmup_ratio)
    if warmup_steps > 0 and step < warmup_steps:
        frac = (step + 1) / float(warmup_steps)
        return max(1e-7, hp.learning_rate * frac)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return hp.min_learning_rate + (hp.learning_rate - hp.min_learning_rate) * cosine


def _update_early_stopping(
    state: TrainState,
    val_loss: float,
    es_cfg: EarlyStoppingConfig,
) -> tuple[bool, bool]:
    """Pure early-stopping state transition mirrored from `photon_mlx.trainer`."""
    improved = val_loss < state.best_val_loss - es_cfg.min_delta
    if improved:
        state.best_val_loss = val_loss
        state.best_step = state.step
        state.patience_counter = 0
    else:
        state.patience_counter += 1
    should_stop = es_cfg.enabled and state.patience_counter >= es_cfg.patience
    return improved, should_stop


def _write_train_log(log_path: Path, entry: dict[str, Any]) -> None:
    clean = {k: v for k, v in entry.items() if k not in _EVAL_ONLY_KEYS}
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(clean, ensure_ascii=False) + "\n")


def _write_eval_log(log_path: Path, entry: dict[str, Any]) -> None:
    if "val_loss" not in entry:
        raise ValueError("eval log entry must include val_loss")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _span_val_loss_np(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    margin: float,
    ranking_weight: float,
    bce_weight: float,
    label_smoothing: float,
) -> float:
    clipped = np.clip(logits, -60.0, 60.0)
    smooth_y = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
    bce = float(np.mean(np.logaddexp(0.0, clipped) - clipped * smooth_y))
    pos_mask = labels > 0.5
    neg_mask = ~pos_mask
    if np.any(pos_mask) and np.any(neg_mask):
        diff = logits[pos_mask, None] - logits[None, neg_mask]
        ranking = float(np.mean(np.maximum(margin - diff, 0.0)))
    else:
        ranking = 0.0
    return bce_weight * bce + ranking_weight * ranking


def _guard_val_loss_np(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    alpha: float,
    gamma: float,
    label_smoothing: float,
) -> float:
    clipped = np.clip(logits, -60.0, 60.0)
    smooth_y = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    bce = np.logaddexp(0.0, clipped) - clipped * smooth_y
    probs = 1.0 / (1.0 + np.exp(-clipped))
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    focal = alpha_t * np.power(np.maximum(1.0 - p_t, 1e-6), gamma) * bce
    return float(np.mean(focal))


def _evaluate_validation_loss(
    backend: Any,
    span_val_batches: list[dict[str, Any]],
    guard_val_batches: list[dict[str, Any]],
    *,
    hp: TrainingHyperparams,
    span_head_name: str,
    guard_head_name: str,
) -> float:
    losses: list[float] = []
    if span_val_batches and span_head_name in backend.head_specs:
        for sample in span_val_batches:
            logits, _ = backend.predict_spans_from_hidden(sample, head_name=span_head_name)
            losses.append(
                _span_val_loss_np(
                    logits,
                    sample["labels"],
                    margin=hp.ranking_margin,
                    ranking_weight=hp.ranking_loss_weight,
                    bce_weight=hp.bce_loss_weight,
                    label_smoothing=hp.label_smoothing,
                )
            )
    if guard_val_batches and guard_head_name in backend.head_specs:
        for batch in guard_val_batches:
            logits, _ = backend.predict_guard_from_hidden(batch, head_name=guard_head_name)
            losses.append(
                _guard_val_loss_np(
                    logits,
                    batch["targets"],
                    alpha=hp.focal_alpha,
                    gamma=hp.focal_gamma,
                    label_smoothing=hp.label_smoothing,
                )
            )
    return float(np.mean(losses)) if losses else 0.0


def train_model(
    cfg: TrainConfig,
    *,
    span_train: list[SpanTrainingExample],
    span_val: list[SpanTrainingExample],
    guard_train: list[GuardTrainingExample],
    guard_val: list[GuardTrainingExample],
    output_dir: str | Path,
    backend_name: str | None = None,
    feature_cache: BackboneFeatureCache | None = None,
    feature_cache_path: str | Path | None = None,
    span_head_name: str = "span_scorer",
    guard_head_name: str = "guard",
) -> TrainResult:
    """Run end-to-end training on MLX or PyTorch with Feature Cache and Early Stopping."""
    hp = cfg.training
    resolved_backend_name = select_backend_name(backend_name or hp.backend)
    backend = build_trainable_backend(cfg, backend_name=resolved_backend_name)

    if feature_cache is not None:
        cache = feature_cache
        if feature_cache_path is not None and cache.disk_cache_path is None:
            raw_p = Path(feature_cache_path)
            cache.disk_cache_path = raw_p if raw_p.suffix == ".npz" else Path(f"{raw_p}.npz")
    else:
        cache = BackboneFeatureCache(backend.backbone, disk_cache_path=feature_cache_path)

    initial_cache_entries = len(cache)
    persisted_cache_path: Path | None = (
        cache.disk_cache_path
        if (cache.disk_cache_path is not None and cache.disk_cache_path.is_file())
        else None
    )
    cache_saved_after_warmup = False

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    span_val_batches = build_span_micro_batches(span_val, cache, cfg.adapter) if span_val else []
    guard_val_batches = (
        build_guard_micro_batches(
            guard_val, cache, cfg.adapter, micro_batch_size=hp.micro_batch_size
        )
        if guard_val
        else []
    )

    rng = random.Random(hp.seed)
    grad_accum = hp.gradient_accumulation_steps
    span_steps_per_epoch = math.ceil(len(span_train) / grad_accum) if span_train else 0
    guard_batches_count = math.ceil(len(guard_train) / hp.micro_batch_size) if guard_train else 0
    guard_steps_per_epoch = math.ceil(guard_batches_count / grad_accum) if guard_train else 0
    total_steps = max(1, hp.epochs * (span_steps_per_epoch + guard_steps_per_epoch))

    state = TrainState()
    best_path = out_dir / "best.safetensors"
    t0 = time.perf_counter()

    for epoch in range(hp.epochs):
        state.epoch = epoch + 1
        epoch_losses: list[float] = []

        # Rebuild from Feature Cache each epoch so 2nd+ epochs incur 0 backbone calls
        span_order = list(span_train)
        rng.shuffle(span_order)
        span_batches = (
            build_span_micro_batches(span_order, cache, cfg.adapter)
            if (span_order and hp.use_feature_cache)
            else build_span_micro_batches(
                span_order, BackboneFeatureCache(backend.backbone), cfg.adapter
            )
            if span_order
            else []
        )

        if span_batches and span_head_name in backend.head_specs:
            for start in range(0, len(span_batches), grad_accum):
                micro = span_batches[start : start + grad_accum]
                lr = _lr_at_step(state.step, total_steps, hp)
                metrics = backend.train_step_spans(
                    micro,
                    head_name=span_head_name,
                    learning_rate=lr,
                    weight_decay=hp.weight_decay,
                    max_grad_norm=hp.max_grad_norm,
                    ranking_margin=hp.ranking_margin,
                    ranking_loss_weight=hp.ranking_loss_weight,
                    bce_loss_weight=hp.bce_loss_weight,
                    label_smoothing=hp.label_smoothing,
                    recursive_loss_weight=hp.recursive_loss_weight,
                    detach_session_state=hp.detach_session_state,
                )
                state.step += 1
                epoch_losses.append(metrics.total_loss)
                state.train_losses.append(metrics.total_loss)

        guard_order = list(guard_train)
        rng.shuffle(guard_order)
        guard_batches = (
            build_guard_micro_batches(
                guard_order, cache, cfg.adapter, micro_batch_size=hp.micro_batch_size
            )
            if (guard_order and hp.use_feature_cache)
            else build_guard_micro_batches(
                guard_order,
                BackboneFeatureCache(backend.backbone),
                cfg.adapter,
                micro_batch_size=hp.micro_batch_size,
            )
            if guard_order
            else []
        )

        if guard_batches and guard_head_name in backend.head_specs:
            for start in range(0, len(guard_batches), grad_accum):
                micro = guard_batches[start : start + grad_accum]
                lr = _lr_at_step(state.step, total_steps, hp)
                metrics = backend.train_step_guard(
                    micro,
                    head_name=guard_head_name,
                    learning_rate=lr,
                    weight_decay=hp.weight_decay,
                    max_grad_norm=hp.max_grad_norm,
                    focal_alpha=hp.focal_alpha,
                    focal_gamma=hp.focal_gamma,
                    label_smoothing=hp.label_smoothing,
                    recursive_loss_weight=hp.recursive_loss_weight,
                    detach_session_state=hp.detach_session_state,
                )
                state.step += 1
                epoch_losses.append(metrics.total_loss)
                state.train_losses.append(metrics.total_loss)

        # Persist feature cache atomically right after epoch 1 feature extraction completes
        # so runtime disconnects (e.g., Google Colab) never lose frozen backbone features.
        if (
            not cache_saved_after_warmup
            and hp.use_feature_cache
            and cache.disk_cache_path is not None
        ):
            if len(cache) > initial_cache_entries or not cache.disk_cache_path.is_file():
                persisted_cache_path = cache.save_to_disk()
            else:
                persisted_cache_path = cache.disk_cache_path
            cache_saved_after_warmup = True

        mean_train = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        _write_train_log(
            log_path,
            {
                "kind": "train",
                "epoch": state.epoch,
                "step": state.step,
                "train_loss": round(mean_train, 6),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "cache_hits": cache.hits,
                "cache_misses": cache.misses,
            },
        )

        val_loss = (
            _evaluate_validation_loss(
                backend,
                span_val_batches,
                guard_val_batches,
                hp=hp,
                span_head_name=span_head_name,
                guard_head_name=guard_head_name,
            )
            if (span_val_batches or guard_val_batches)
            else mean_train
        )
        state.val_losses.append(val_loss)
        improved, should_stop = _update_early_stopping(state, val_loss, hp.early_stopping)
        _write_eval_log(
            log_path,
            {
                "kind": "eval",
                "epoch": state.epoch,
                "step": state.step,
                "val_loss": round(val_loss, 6),
                "best": improved,
                "best_step": state.best_step,
                "best_val_loss": round(state.best_val_loss, 6),
                "patience_counter": state.patience_counter,
                "early_stopped": should_stop,
            },
        )

        if improved:
            backend.save_weights(best_path)

        if should_stop:
            break

    if hp.early_stopping.restore_best and best_path.is_file():
        backend.load_weights(best_path)

    final_w, final_m = backend.save_weights(out_dir / "model.safetensors")

    initial_loss = state.train_losses[0] if state.train_losses else 0.0
    final_loss = state.train_losses[-1] if state.train_losses else 0.0
    return TrainResult(
        weights_path=final_w,
        meta_path=final_m,
        log_path=log_path,
        backend_name=backend.backend_name,
        epochs_run=state.epoch,
        steps_run=state.step,
        initial_train_loss=initial_loss,
        final_train_loss=final_loss,
        best_val_loss=state.best_val_loss,
        cache_hits=cache.hits,
        cache_misses=cache.misses,
        cache_hit_rate=cache.hit_rate,
        train_losses=state.train_losses,
        val_losses=state.val_losses,
        feature_cache_path=persisted_cache_path,
    )
