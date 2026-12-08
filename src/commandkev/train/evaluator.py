"""Evaluation metrics: Recall@Budget, Guard FPR/TPR/F1, ECE, NLL, and p50/p95 latency."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..chunkers.test_log import estimate_tokens
from ..config import TrainConfig
from ..data.dataset import (
    BackboneFeatureCache,
    build_guard_micro_batches,
    build_span_micro_batches,
)
from ..schemas import GuardTrainingExample, SpanItem, SpanTrainingExample
from .calibrator import compute_ece, compute_nll
from .trainer import build_trainable_backend


@dataclass
class EvalReport:
    """Comprehensive evaluation summary for SpanScorerHead and GuardHead."""

    backend_name: str
    token_budget: int
    recall_at_budget: float
    recall_at_budget_score_only: float
    pos_mean_prob: float
    neg_mean_prob: float
    span_nll: float
    span_ece: float
    span_brier: float
    guard_fpr: float
    guard_tpr: float
    guard_f1: float
    guard_nll: float
    guard_ece: float
    latency_p50_ms: float
    latency_p95_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "backend_name": self.backend_name,
            "token_budget": self.token_budget,
            "recall_at_budget": round(self.recall_at_budget, 4),
            "recall_at_budget_score_only": round(self.recall_at_budget_score_only, 4),
            "pos_mean_prob": round(self.pos_mean_prob, 4),
            "neg_mean_prob": round(self.neg_mean_prob, 4),
            "span_nll": round(self.span_nll, 6),
            "span_ece": round(self.span_ece, 6),
            "span_brier": round(self.span_brier, 6),
            "guard_fpr": round(self.guard_fpr, 4),
            "guard_tpr": round(self.guard_tpr, 4),
            "guard_f1": round(self.guard_f1, 4),
            "guard_nll": round(self.guard_nll, 6),
            "guard_ece": round(self.guard_ece, 6),
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
        }


def _recall_under_budget(
    spans: list[SpanItem],
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    token_budget: int,
    honor_protected: bool,
) -> float | None:
    pos_indices = {i for i, y in enumerate(labels) if y > 0.5}
    if not pos_indices:
        return None

    selected: set[int] = set()
    used = 0
    if honor_protected:
        for i, sp in enumerate(spans):
            if sp.protected:
                selected.add(i)
                used += sp.token_count if sp.token_count is not None else estimate_tokens(sp.text)

    remaining = [i for i in range(len(spans)) if i not in selected]
    remaining.sort(key=lambda i: (-float(probs[i]), i))
    for i in remaining:
        cost = (
            spans[i].token_count
            if spans[i].token_count is not None
            else estimate_tokens(spans[i].text)
        )
        if used + cost <= token_budget:
            selected.add(i)
            used += cost

    return len(selected & pos_indices) / float(len(pos_indices))


def evaluate_backend(
    backend: Any,
    cfg: TrainConfig,
    *,
    span_val: list[SpanTrainingExample],
    guard_val: list[GuardTrainingExample],
    token_budget: int = 500,
    repeat_threshold: float | None = None,
    drift_threshold: float | None = None,
    span_head_name: str = "span_scorer",
    guard_head_name: str = "guard",
    latency_runs: int = 10,
    feature_cache: BackboneFeatureCache | None = None,
) -> EvalReport:
    """Evaluate a live backend instance on validation splits and measure live p50/p95 latency."""
    cache = feature_cache if feature_cache is not None else BackboneFeatureCache(backend.backbone)

    recalls_protected: list[float] = []
    recalls_score_only: list[float] = []
    all_span_logits: list[np.ndarray] = []
    all_span_probs: list[np.ndarray] = []
    all_span_labels: list[np.ndarray] = []

    if span_val and span_head_name in backend.head_specs:
        temp = float(backend.head_specs[span_head_name].temperature_vector()[0])
        span_batches = build_span_micro_batches(span_val, cache, cfg.adapter)
        for ex, sample in zip(span_val, span_batches, strict=True):
            logits, probs = backend.predict_spans_from_hidden(sample, head_name=span_head_name)
            labels = sample["labels"]
            all_span_logits.append(logits / temp)
            all_span_probs.append(probs)
            all_span_labels.append(labels)

            r_prot = _recall_under_budget(
                ex.spans, probs, labels, token_budget=token_budget, honor_protected=True
            )
            r_pure = _recall_under_budget(
                ex.spans, probs, labels, token_budget=token_budget, honor_protected=False
            )
            if r_prot is not None:
                recalls_protected.append(r_prot)
            if r_pure is not None:
                recalls_score_only.append(r_pure)

    if all_span_probs:
        sp_logits = np.concatenate(all_span_logits, axis=0)
        sp_probs = np.concatenate(all_span_probs, axis=0)
        sp_labels = np.concatenate(all_span_labels, axis=0)
        pos_mask = sp_labels > 0.5
        neg_mask = ~pos_mask
        pos_mean = float(np.mean(sp_probs[pos_mask])) if np.any(pos_mask) else 0.0
        neg_mean = float(np.mean(sp_probs[neg_mask])) if np.any(neg_mask) else 0.0
        span_nll = compute_nll(sp_logits, sp_labels, 1.0)
        span_ece = compute_ece(sp_probs, sp_labels)
        span_brier = float(np.mean((sp_probs - sp_labels) ** 2))
    else:
        pos_mean = neg_mean = span_nll = span_ece = span_brier = 0.0

    guard_fpr = guard_tpr = guard_f1 = guard_nll = guard_ece = 0.0
    if guard_val and guard_head_name in backend.head_specs:
        temps = np.asarray(
            backend.head_specs[guard_head_name].temperature_vector(), dtype=np.float32
        )
        guard_batches = build_guard_micro_batches(
            guard_val, cache, cfg.adapter, micro_batch_size=cfg.training.micro_batch_size
        )
        g_logits_l: list[np.ndarray] = []
        g_probs_l: list[np.ndarray] = []
        g_targets_l: list[np.ndarray] = []
        for batch in guard_batches:
            logits, probs = backend.predict_guard_from_hidden(batch, head_name=guard_head_name)
            g_logits_l.append(logits / temps[None, :])
            g_probs_l.append(probs)
            g_targets_l.append(batch["targets"])
        g_logits = np.concatenate(g_logits_l, axis=0)
        g_probs = np.concatenate(g_probs_l, axis=0)
        g_targets = np.concatenate(g_targets_l, axis=0)

        guard_nll = compute_nll(g_logits, g_targets, 1.0)
        guard_ece = compute_ece(g_probs, g_targets)

        default_ths = backend.head_specs[guard_head_name].threshold_vector(default=0.7)
        eff_repeat_th = default_ths[0] if repeat_threshold is None else repeat_threshold
        eff_drift_th = default_ths[1] if drift_threshold is None else drift_threshold

        # Evaluate block decision: positive if either repeat_failure or scope_drift is positive
        pred_block = (g_probs[:, 0] >= eff_repeat_th) | (g_probs[:, 1] >= eff_drift_th)
        true_block = (g_targets[:, 0] > 0.5) | (g_targets[:, 1] > 0.5)
        tp = int(np.sum(pred_block & true_block))
        fp = int(np.sum(pred_block & (~true_block)))
        fn = int(np.sum((~pred_block) & true_block))
        tn = int(np.sum((~pred_block) & (~true_block)))
        guard_fpr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
        guard_tpr = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        guard_f1 = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    # Measure real end-to-end forward latency (p50 / p95 ms)
    latencies_ms: list[float] = []
    if span_val and span_head_name in backend.head_specs:
        # Warmup
        sample_ex = span_val[0]
        backend.score_spans(intent=sample_ex.intent, spans=sample_ex.spans)
        for i in range(max(1, latency_runs)):
            ex = span_val[i % len(span_val)]
            t0 = time.perf_counter()
            backend.score_spans(intent=ex.intent, spans=ex.spans)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    elif guard_val and guard_head_name in backend.head_specs:
        sample_g = guard_val[0]
        backend.score_guard(
            proposed_action=sample_g.proposed_action, failed_history=sample_g.failed_history
        )
        for i in range(max(1, latency_runs)):
            g_ex = guard_val[i % len(guard_val)]
            t0 = time.perf_counter()
            backend.score_guard(
                proposed_action=g_ex.proposed_action, failed_history=g_ex.failed_history
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    return EvalReport(
        backend_name=backend.backend_name,
        token_budget=token_budget,
        recall_at_budget=float(np.mean(recalls_protected)) if recalls_protected else 0.0,
        recall_at_budget_score_only=float(np.mean(recalls_score_only))
        if recalls_score_only
        else 0.0,
        pos_mean_prob=pos_mean,
        neg_mean_prob=neg_mean,
        span_nll=span_nll,
        span_ece=span_ece,
        span_brier=span_brier,
        guard_fpr=guard_fpr,
        guard_tpr=guard_tpr,
        guard_f1=guard_f1,
        guard_nll=guard_nll,
        guard_ece=guard_ece,
        latency_p50_ms=p50,
        latency_p95_ms=p95,
    )


def evaluate_weights(
    weights_path: str | Path,
    cfg: TrainConfig,
    *,
    span_val: list[SpanTrainingExample],
    guard_val: list[GuardTrainingExample],
    token_budget: int = 500,
    backend_name: str = "auto",
    repeat_threshold: float | None = None,
    drift_threshold: float | None = None,
    feature_cache: BackboneFeatureCache | None = None,
    feature_cache_path: str | Path | None = None,
) -> EvalReport:
    """Load saved weights into the selected backend and run full evaluation."""
    backend = build_trainable_backend(cfg, backend_name=backend_name)
    backend.load_weights(weights_path)
    if feature_cache is not None:
        cache = feature_cache
        if feature_cache_path is not None and cache.disk_cache_path is None:
            raw_p = Path(feature_cache_path)
            cache.disk_cache_path = raw_p if raw_p.suffix == ".npz" else Path(f"{raw_p}.npz")
    else:
        cache = BackboneFeatureCache(backend.backbone, disk_cache_path=feature_cache_path)
    initial_cache_entries = len(cache)
    report = evaluate_backend(
        backend,
        cfg,
        span_val=span_val,
        guard_val=guard_val,
        token_budget=token_budget,
        repeat_threshold=repeat_threshold,
        drift_threshold=drift_threshold,
        feature_cache=cache,
    )
    if cache.disk_cache_path is not None and (
        len(cache) > initial_cache_entries or not cache.disk_cache_path.is_file()
    ):
        cache.save_to_disk()
    return report
