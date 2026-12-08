"""Regularized post-hoc Temperature Scaling and Guard operating-threshold optimization."""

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
    t_min: float = 0.5,
    t_max: float = 3.0,
    reg_lambda: float = 0.5,
    grid_points: int = 60,
    golden_iters: int = 40,
) -> float:
    """Optimize `T = exp(tau) in [t_min, t_max]` minimizing NLL + `(reg_lambda / N_val) * tau^2`.

    L2 regularization on `tau = log(T)` acts as a Bayesian prior pulling temperature back
    toward 1.0 on small validation sets, preventing runaway clamping on outlier samples.
    """
    if logits.size == 0:
        return 1.0
    n_val = float(max(int(logits.size), 1))

    def _objective(tau: float) -> float:
        temp = math.exp(tau)
        nll = compute_nll(logits, labels, temp)
        penalty = (reg_lambda / n_val) * (tau * tau)
        return nll + penalty

    log_lo = math.log(t_min)
    log_hi = math.log(t_max)
    grid = np.linspace(log_lo, log_hi, grid_points)

    best_idx = 0
    best_val = float("inf")
    for idx, log_t in enumerate(grid):
        val = _objective(float(log_t))
        if val < best_val:
            best_val = val
            best_idx = idx

    a = float(grid[max(0, best_idx - 1)])
    b = float(grid[min(grid_points - 1, best_idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0

    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = _objective(c)
    fd = _objective(d)

    for _ in range(golden_iters):
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = _objective(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = _objective(d)

    opt_tau = 0.5 * (a + b)
    if _objective(0.0) < _objective(opt_tau):
        return 1.0
    opt_t = math.exp(opt_tau)
    return float(min(max(opt_t, t_min), t_max))


def optimize_guard_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    max_fpr: float = 0.05,
    beta: float = 1.0,
    default_threshold: float = 0.7,
) -> tuple[list[float], bool]:
    """Select joint-safe operating thresholds `[t_repeat, t_drift]` under strict FPR bounds.

    Returns ``(thresholds, recovered_from_degeneration)``.
    Optimizes the joint block predicate ``(p[:, 0] >= t0) | (p[:, 1] >= t1)`` so that false
    positives from noisy classes can never combine to blow past the FPR cap. Relaxes the cap
    at most to ``max(max_fpr, 0.15)``; never falls back to unconstrained ``fpr=1.0``.
    """
    if probs.size == 0 or probs.ndim != 2 or probs.shape[1] != 2:
        return [default_threshold, default_threshold], False

    p0 = probs[:, 0]
    p1 = probs[:, 1]
    y0 = targets[:, 0] > 0.5
    y1 = targets[:, 1] > 0.5
    true_block = y0 | y1
    neg_block = ~true_block

    if not np.any(true_block):
        return [default_threshold, default_threshold], False

    default_pred = (p0 >= default_threshold) | (p1 >= default_threshold)
    default_tp = int(np.sum(default_pred & true_block))

    # Build per-class candidate grids; if a class has no positives, restrict it to a safe
    # high threshold above observed negatives so it does not emit spurious blocks.
    def _col_candidates(p_col: np.ndarray, y_col: np.ndarray) -> np.ndarray:
        if not np.any(y_col):
            safe_th = max(default_threshold, float(np.max(p_col)) + 0.01)
            return np.array([min(round(safe_th, 4), 0.99)], dtype=np.float64)
        base = np.linspace(0.25, 0.95, 36)
        quantiles = np.unique(np.clip(np.round(p_col, 2), 0.25, 0.95))
        return np.unique(np.concatenate([base, quantiles, np.array([default_threshold, 0.99])]))

    cands0 = _col_candidates(p0, y0)
    cands1 = _col_candidates(p1, y1)

    beta_sq = beta * beta
    n_neg = int(np.sum(neg_block))
    n_pos = int(np.sum(true_block))

    # Strict FPR ceilings: try max_fpr first, relaxing at most to 0.15.
    cap_steps = sorted({max_fpr, max(max_fpr, 0.10), max(max_fpr, 0.15)})
    chosen: tuple[float, float] | None = None
    chosen_tp = 0

    for fpr_cap in cap_steps:
        best_key: tuple[float, float, float] | None = None
        best_pair: tuple[float, float] | None = None
        best_tp = 0

        # Vectorize over cands1 for each th0 for fast 2D search
        for th0 in cands0:
            pred0 = p0 >= float(th0)
            pred_joint = pred0[None, :] | (p1[None, :] >= cands1[:, None])  # (C1, N)
            tp_arr = np.sum(pred_joint & true_block[None, :], axis=1)
            fp_arr = np.sum(pred_joint & neg_block[None, :], axis=1)
            fpr_arr = (
                fp_arr / float(n_neg) if n_neg > 0 else np.zeros_like(fp_arr, dtype=np.float64)
            )

            valid = (fpr_arr <= fpr_cap + 1e-12) & (tp_arr > 0)
            if not np.any(valid):
                continue

            valid_indices = np.nonzero(valid)[0]
            for idx in valid_indices:
                tp = int(tp_arr[idx])
                fp = int(fp_arr[idx])
                fn = n_pos - tp
                fpr = float(fpr_arr[idx])
                prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
                denom = beta_sq * prec + rec
                f_beta = ((1.0 + beta_sq) * prec * rec / denom) if denom > 0.0 else 0.0
                th1 = float(cands1[idx])
                # Prioritize highest F_beta, then lowest FPR, then higher (safer) thresholds
                key = (round(f_beta, 6), round(-fpr, 6), round(float(th0) + th1, 4))
                if best_key is None or key > best_key:
                    best_key = key
                    best_pair = (round(float(th0), 4), round(th1, 4))
                    best_tp = tp

        if best_pair is not None:
            chosen = best_pair
            chosen_tp = best_tp
            break

    if chosen is None:
        # No threshold pair achieved TPR > 0 within strict FPR cap; keep conservative default.
        return [default_threshold, default_threshold], False

    recovered_any = default_tp == 0 and chosen_tp > 0
    return [chosen[0], chosen[1]], recovered_any


@dataclass
class HeadCalibrationMetrics:
    head_name: str
    temperature: float | list[float]
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    recommended_threshold: float | list[float] | None = None
    recovered_from_degeneration: bool = False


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
                    "recommended_threshold": m.recommended_threshold,
                    "recovered_from_degeneration": m.recovered_from_degeneration,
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
    reg_lambda: float | None = None,
    t_min: float = 0.5,
    t_max: float = 3.0,
    guard_max_fpr: float = 0.05,
    feature_cache: BackboneFeatureCache | None = None,
    feature_cache_path: str | Path | None = None,
    backend: Any | None = None,
) -> CalibrationReport:
    """Optimize regularized temperature parameters & Guard thresholds and update metadata."""
    w_path = Path(weights_path)
    resolved_backend = (
        backend if backend is not None else build_trainable_backend(cfg, backend_name=backend_name)
    )
    resolved_backend.load_weights(w_path)
    if feature_cache is not None:
        cache = feature_cache
        if feature_cache_path is not None and cache.disk_cache_path is None:
            raw_p = Path(feature_cache_path)
            cache.disk_cache_path = raw_p if raw_p.suffix == ".npz" else Path(f"{raw_p}.npz")
    else:
        cache = BackboneFeatureCache(resolved_backend.backbone, disk_cache_path=feature_cache_path)
    initial_cache_entries = len(cache)
    eff_lambda = cfg.training.calibration_reg_lambda if reg_lambda is None else reg_lambda

    report = CalibrationReport(weights_path=w_path, backend_name=resolved_backend.backend_name)

    if span_val and span_head_name in resolved_backend.head_specs:
        span_batches = build_span_micro_batches(span_val, cache, cfg.adapter)
        all_logits: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        for sample in span_batches:
            logits, _ = resolved_backend.predict_spans_from_hidden(sample, head_name=span_head_name)
            all_logits.append(logits)
            all_labels.append(sample["labels"])
        logits_cat = np.concatenate(all_logits, axis=0)
        labels_cat = np.concatenate(all_labels, axis=0)

        nll_before = compute_nll(logits_cat, labels_cat, 1.0)
        ece_before = compute_ece(_sigmoid_np(logits_cat), labels_cat)
        opt_t = optimize_temperature_1d(
            logits_cat,
            labels_cat,
            t_min=t_min,
            t_max=t_max,
            reg_lambda=eff_lambda,
        )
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

    if guard_val and guard_head_name in resolved_backend.head_specs:
        guard_batches = build_guard_micro_batches(
            guard_val, cache, cfg.adapter, micro_batch_size=cfg.training.micro_batch_size
        )
        g_logits_list: list[np.ndarray] = []
        g_targets_list: list[np.ndarray] = []
        for batch in guard_batches:
            logits, _ = resolved_backend.predict_guard_from_hidden(batch, head_name=guard_head_name)
            g_logits_list.append(logits)
            g_targets_list.append(batch["targets"])
        g_logits = np.concatenate(g_logits_list, axis=0)
        g_targets = np.concatenate(g_targets_list, axis=0)

        nll_before = compute_nll(g_logits, g_targets, 1.0)
        ece_before = compute_ece(_sigmoid_np(g_logits), g_targets)

        if per_class_guard:
            t_repeat = optimize_temperature_1d(
                g_logits[:, 0],
                g_targets[:, 0],
                t_min=t_min,
                t_max=t_max,
                reg_lambda=eff_lambda,
            )
            t_drift = optimize_temperature_1d(
                g_logits[:, 1],
                g_targets[:, 1],
                t_min=t_min,
                t_max=t_max,
                reg_lambda=eff_lambda,
            )
            opt_temp: float | list[float] = [t_repeat, t_drift]
            scaled = np.stack([g_logits[:, 0] / t_repeat, g_logits[:, 1] / t_drift], axis=1)
        else:
            t_shared = optimize_temperature_1d(
                g_logits.reshape(-1),
                g_targets.reshape(-1),
                t_min=t_min,
                t_max=t_max,
                reg_lambda=eff_lambda,
            )
            opt_temp = t_shared
            scaled = g_logits / t_shared

        cal_probs = _sigmoid_np(scaled)
        nll_after = compute_nll(scaled, g_targets, 1.0)
        ece_after = compute_ece(cal_probs, g_targets)
        rec_thresholds, recovered = optimize_guard_thresholds(
            cal_probs, g_targets, max_fpr=guard_max_fpr, beta=1.0
        )

        update_head_temperature(
            w_path,
            guard_head_name,
            opt_temp,
            recommended_threshold=rec_thresholds,
        )
        report.heads[guard_head_name] = HeadCalibrationMetrics(
            head_name=guard_head_name,
            temperature=opt_temp,
            recommended_threshold=rec_thresholds,
            recovered_from_degeneration=recovered,
            nll_before=nll_before,
            nll_after=nll_after,
            ece_before=ece_before,
            ece_after=ece_after,
        )

    if cache.disk_cache_path is not None and (
        len(cache) > initial_cache_entries or not cache.disk_cache_path.is_file()
    ):
        cache.save_to_disk()

    return report
