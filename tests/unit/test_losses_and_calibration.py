"""Unit tests for dual-backend loss functions, stop-gradient, calibration, and trainer helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from commandkev.config import EarlyStoppingConfig, TrainingHyperparams
from commandkev.train.calibrator import compute_ece, compute_nll, optimize_temperature_1d
from commandkev.train.losses import (
    guard_focal_loss_torch,
    recursive_consistency_loss_torch,
    span_ranking_bce_loss_torch,
)
from commandkev.train.trainer import (
    TrainState,
    _lr_at_step,
    _update_early_stopping,
    select_backend_name,
)


class TestLossFunctions:
    def test_span_ranking_bce_loss_edge_cases_and_monotonicity(self) -> None:
        labels = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        good_logits = torch.tensor([3.0, 2.5, -2.5, -3.0], dtype=torch.float32)
        bad_logits = torch.tensor([-2.0, -1.5, 2.0, 2.5], dtype=torch.float32)

        good_total, good_bce, good_rank = span_ranking_bce_loss_torch(good_logits, labels)
        bad_total, bad_bce, bad_rank = span_ranking_bce_loss_torch(bad_logits, labels)
        assert good_total.item() < bad_total.item()
        assert good_bce.item() < bad_bce.item()
        assert good_rank.item() == pytest.approx(0.0)
        assert bad_rank.item() > 0.0

        # All-positive or all-negative batches must yield 0 ranking loss (no NaN)
        all_pos = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        _, _, rank_pos = span_ranking_bce_loss_torch(torch.tensor([0.5, -0.2, 0.1]), all_pos)
        assert rank_pos.item() == pytest.approx(0.0)

        all_neg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        _, _, rank_neg = span_ranking_bce_loss_torch(torch.tensor([0.5, -0.2, 0.1]), all_neg)
        assert rank_neg.item() == pytest.approx(0.0)

    def test_guard_focal_loss_downweights_easy_examples(self) -> None:
        targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
        easy_logits = torch.tensor([[4.0, -4.0], [-4.0, 4.0]], dtype=torch.float32)
        hard_logits = torch.tensor([[-2.0, 2.0], [2.0, -2.0]], dtype=torch.float32)

        easy_loss = guard_focal_loss_torch(easy_logits, targets, alpha=0.75, gamma=2.0)
        hard_loss = guard_focal_loss_torch(hard_logits, targets, alpha=0.75, gamma=2.0)
        assert easy_loss.item() < 0.01
        assert hard_loss.item() > easy_loss.item() * 10.0

    def test_recursive_consistency_loss_stops_gradient_on_upper_level(self) -> None:
        lower = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
        upper = torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)

        loss = recursive_consistency_loss_torch([lower, upper])
        assert loss.item() == pytest.approx(1.0, abs=1e-5)
        loss.backward()

        # Lower receives gradient; upper MUST NOT receive gradient (prevents collapse)
        assert lower.grad is not None and float(lower.grad.abs().sum().item()) > 0.0
        assert upper.grad is None or float(upper.grad.abs().sum().item()) == 0.0

        # Single-level list returns 0.0
        single_loss = recursive_consistency_loss_torch([lower.detach()])
        assert single_loss.item() == pytest.approx(0.0)

    def test_mlx_and_torch_loss_parity(self) -> None:
        if select_backend_name("auto") != "mlx":
            pytest.skip("MLX Metal device unavailable")
        import mlx.core as mx

        from commandkev.train.losses import (
            guard_focal_loss_mlx,
            recursive_consistency_loss_mlx,
            span_ranking_bce_loss_mlx,
        )

        logits_np = np.array([1.2, -0.8, 0.4, -1.5], dtype=np.float32)
        labels_np = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        t_tot, t_bce, t_rk = span_ranking_bce_loss_torch(
            torch.from_numpy(logits_np), torch.from_numpy(labels_np)
        )
        m_tot, m_bce, m_rk = span_ranking_bce_loss_mlx(mx.array(logits_np), mx.array(labels_np))
        assert abs(float(m_tot.item()) - float(t_tot.item())) < 1e-5
        assert abs(float(m_bce.item()) - float(t_bce.item())) < 1e-5
        assert abs(float(m_rk.item()) - float(t_rk.item())) < 1e-5

        g_logits_np = np.array([[1.4, -0.7], [-1.1, 0.9]], dtype=np.float32)
        g_targets_np = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        t_f = guard_focal_loss_torch(torch.from_numpy(g_logits_np), torch.from_numpy(g_targets_np))
        m_f = guard_focal_loss_mlx(mx.array(g_logits_np), mx.array(g_targets_np))
        assert abs(float(m_f.item()) - float(t_f.item())) < 1e-5

        v0 = np.array([[0.3, -0.5, 0.8, 0.1]], dtype=np.float32)
        v1 = np.array([[0.6, 0.2, 0.5, -0.4]], dtype=np.float32)
        t_r = recursive_consistency_loss_torch([torch.from_numpy(v0), torch.from_numpy(v1)])
        m_r = recursive_consistency_loss_mlx([mx.array(v0), mx.array(v1)])
        assert abs(float(m_r.item()) - float(t_r.item())) < 1e-5


class TestCalibrationAndTrainerHelpers:
    def test_temperature_optimization_recovers_overconfident_logits(self) -> None:
        # Overconfident logits (some misclassified at magnitude 8.0) -> optimal T > 1.0
        logits = np.array([8.0, 8.0, -8.0, -8.0, 8.0, -8.0], dtype=np.float32)
        labels = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        nll_before = compute_nll(logits, labels, 1.0)
        opt_t = optimize_temperature_1d(logits, labels)
        nll_after = compute_nll(logits, labels, opt_t)

        assert opt_t > 1.5
        assert nll_after < nll_before

        # Empty inputs are safe
        assert optimize_temperature_1d(np.array([]), np.array([])) == 1.0
        assert compute_ece(np.array([]), np.array([])) == 0.0
        assert compute_nll(np.array([]), np.array([])) == 0.0

    def test_ece_bounds_and_perfect_calibration(self) -> None:
        probs = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        labels = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        assert compute_ece(probs, labels) == pytest.approx(0.0)

        wrong = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
        assert compute_ece(wrong, labels) == pytest.approx(1.0)

    def test_lr_schedule_warmup_and_cosine_decay(self) -> None:
        hp = TrainingHyperparams(learning_rate=1e-2, min_learning_rate=1e-3, warmup_ratio=0.2)
        lr0 = _lr_at_step(0, 100, hp)
        lr_mid_warm = _lr_at_step(9, 100, hp)
        lr_peak = _lr_at_step(20, 100, hp)
        lr_end = _lr_at_step(100, 100, hp)

        assert lr0 < lr_mid_warm < lr_peak
        assert lr_peak == pytest.approx(1e-2, rel=1e-2)
        assert lr_end == pytest.approx(1e-3, rel=1e-2)
        assert math.isfinite(_lr_at_step(0, 1, hp))

    def test_early_stopping_patience_and_min_delta(self) -> None:
        es = EarlyStoppingConfig(enabled=True, patience=2, min_delta=0.05)
        state = TrainState(step=1)

        imp, stop = _update_early_stopping(state, 1.0, es)
        assert imp is True and stop is False and state.best_val_loss == 1.0

        state.step = 2
        imp, stop = _update_early_stopping(state, 0.98, es)  # delta 0.02 < 0.05
        assert imp is False and stop is False and state.patience_counter == 1

        state.step = 3
        imp, stop = _update_early_stopping(state, 0.99, es)
        assert imp is False and stop is True and state.patience_counter == 2

        disabled = EarlyStoppingConfig(enabled=False, patience=1, min_delta=0.0)
        _, stop_disabled = _update_early_stopping(state, 2.0, disabled)
        assert stop_disabled is False
