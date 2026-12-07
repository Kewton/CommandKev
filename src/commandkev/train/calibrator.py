"""Post-hoc Temperature Scaling probability calibration minimizing validation NLL / ECE."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import TrainConfig
from ..data.dataset import (
    BackboneFeatureCache,
    build_guard_micro_batches,
    build_span_micro_batches,
)
from ..schemas import GuardTrainingExample, SpanTrainingExample
from ..weights import update_head_temperature
from .trainer import build_trainable_backend


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Binary negative log-likelihood at given positive temperature."""
    if logits.size == 0:
        return 0.0
    scaled = np.clip(logits / max(float(temperature), 1e-6), -60.0, 60.0)
    loss = np.logaddexp(0.0, scaled) - scaled * labels
    return float(np.mean(loss))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    if probs.size == 0:
        return 0.0
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(p))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(p[mask]))
        avg_acc = float(np.mean(y[mask]))
        ece += (count / total) * abs(avg_conf - avg_acc)
    return float(ece)


def optimize_temperature_1d(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    t_min: float = 0.05,
    t_max: float = 10.0,
    grid_points: int = 60,
    golden_iters: int = 40,
) -> float:
    """Find positive temperature `T in [t_min, t_max]` minimizing binary NLL (zero scipy deps)."""
    if logits.size == 0:
        return 1.0
    log_lo = math.log(t_min)
    log_hi = math.log(t_max)
    grid = np.linspace(log_lo, log_hi, grid_points)

    best_idx = 0
    best_val = float("inf")
    for idx, log_t in enumerate(grid):
        val = compute_nll(logits, labels, math.exp(float(log_t)))
        if val < best_val:
            best_val = val
            best_idx = idx

    a = float(grid[max(0, best_idx - 1)])
    b = float(grid[min(grid_points - 1, best_idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0

    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = compute_nll(logits, labels, math.exp(c))
    fd = compute_nll(logits, labels, math.exp(d))

    for _ in range(golden_iters):
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = compute_nll(logits, labels, math.exp(c))
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = compute_nll(logits, labels, math.exp(d))

    opt_log_t = 0.5 * (a + b)
    opt_t = math.exp(opt_log_t)
    # Only move away from T=1.0 if strictly better or equal
    if compute_nll(logits, labels, 1.0) < compute_nll(logits, labels, opt_t):
        return 1.0
    return float(min(max(opt_t, t_min), t_max))


@dataclass
class HeadCalibrationMetrics:
    head_name: str
    temperature: float | list[float]
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float


@dataclass
class CalibrationReport:
    weights_path: Path
    backend_name: str
    heads: dict[str, HeadCalibrationMetrics] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "weights_path": str(self.weights_path),
            "backend_name": self.backend_name,
            "heads": {
                name: {
                    "temperature": m.temperature,
                    "nll_before": round(m.nll_before, 6),
                    "nll_after": round(m.nll_after, 6),
                    "ece_before": round(m.ece_before, 6),
                    "ece_after": round(m.ece_after, 6),
                }
                for name, m in self.heads.items()
            },
        }


def calibrate_weights(
    weights_path: str | Path,
    cfg: TrainConfig,
    *,
    span_val: list[SpanTrainingExample],
    guard_val: list[GuardTrainingExample],
    backend_name: str = "auto",
    span_head_name: str = "span_scorer",
    guard_head_name: str = "guard",
    per_class_guard: bool = True,
) -> CalibrationReport:
    """Optimize temperature parameters on validation data and update `<stem>.head_meta.json`."""
    w_path = Path(weights_path)
    backend = build_trainable_backend(cfg, backend_name=backend_name)
    backend.load_weights(w_path)
    cache = BackboneFeatureCache(backend.backbone)

    report = CalibrationReport(weights_path=w_path, backend_name=backend.backend_name)

    if span_val and span_head_name in backend.head_specs:
        span_batches = build_span_micro_batches(span_val, cache, cfg.adapter)
        all_logits: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        for sample in span_batches:
            logits, _ = backend.predict_spans_from_hidden(sample, head_name=span_head_name)
            all_logits.append(logits)
            all_labels.append(sample["labels"])
        logits_cat = np.concatenate(all_logits, axis=0)
        labels_cat = np.concatenate(all_labels, axis=0)

        nll_before = compute_nll(logits_cat, labels_cat, 1.0)
        ece_before = compute_ece(_sigmoid_np(logits_cat), labels_cat)
        opt_t = optimize_temperature_1d(logits_cat, labels_cat)
        nll_after = compute_nll(logits_cat, labels_cat, opt_t)
        ece_after = compute_ece(_sigmoid_np(logits_cat / opt_t), labels_cat)

        update_head_temperature(w_path, span_head_name, opt_t)
        report.heads[span_head_name] = HeadCalibrationMetrics(
            head_name=span_head_name,
            temperature=opt_t,
            nll_before=nll_before,
            nll_after=nll_after,
            ece_before=ece_before,
            ece_after=ece_after,
        )

    if guard_val and guard_head_name in backend.head_specs:
        guard_batches = build_guard_micro_batches(
            guard_val, cache, cfg.adapter, micro_batch_size=cfg.training.micro_batch_size
        )
        g_logits_list: list[np.ndarray] = []
        g_targets_list: list[np.ndarray] = []
        for batch in guard_batches:
            logits, _ = backend.predict_guard_from_hidden(batch, head_name=guard_head_name)
            g_logits_list.append(logits)
            g_targets_list.append(batch["targets"])
        g_logits = np.concatenate(g_logits_list, axis=0)
        g_targets = np.concatenate(g_targets_list, axis=0)

        nll_before = compute_nll(g_logits, g_targets, 1.0)
        ece_before = compute_ece(_sigmoid_np(g_logits), g_targets)

        if per_class_guard:
            t_repeat = optimize_temperature_1d(g_logits[:, 0], g_targets[:, 0])
            t_drift = optimize_temperature_1d(g_logits[:, 1], g_targets[:, 1])
            opt_temp: float | list[float] = [t_repeat, t_drift]
            scaled = np.stack([g_logits[:, 0] / t_repeat, g_logits[:, 1] / t_drift], axis=1)
        else:
            t_shared = optimize_temperature_1d(g_logits.reshape(-1), g_targets.reshape(-1))
            opt_temp = t_shared
            scaled = g_logits / t_shared

        nll_after = compute_nll(scaled, g_targets, 1.0)
        ece_after = compute_ece(_sigmoid_np(scaled), g_targets)
        update_head_temperature(w_path, guard_head_name, opt_temp)
        report.heads[guard_head_name] = HeadCalibrationMetrics(
            head_name=guard_head_name,
            temperature=opt_temp,
            nll_before=nll_before,
            nll_after=nll_after,
            ece_before=ece_before,
            ece_after=ece_after,
        )

    return report
