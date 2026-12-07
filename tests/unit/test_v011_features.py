"""Unit tests for v0.1.1 features: Head-Tail truncation, Bottleneck/Residual, Regularized Calibrator, Presets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from commandkev.backends.backbone import DummyBackbone, truncate_token_ids
from commandkev.backends.torch_backend import TorchSignalBackend
from commandkev.config import load_train_config
from commandkev.schemas import SCHEMA_VERSION, AdapterConfig, SpanItem
from commandkev.train.calibrator import optimize_guard_thresholds, optimize_temperature_1d
from commandkev.train.losses import guard_focal_loss_torch, span_ranking_bce_loss_torch

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestHeadTailTruncationAndPresets:
    def test_truncate_token_ids_strategies(self) -> None:
        ids = list(range(20))
        assert truncate_token_ids(ids, 20) == ids
        assert truncate_token_ids(ids, 8, strategy="head") == [0, 1, 2, 3, 4, 5, 6, 7]
        assert truncate_token_ids(ids, 8, strategy="tail") == [12, 13, 14, 15, 16, 17, 18, 19]
        assert truncate_token_ids(ids, 8, strategy="head_tail") == [0, 1, 2, 3, 16, 17, 18, 19]
        assert truncate_token_ids(ids, 5, strategy="head_tail") == [0, 1, 17, 18, 19]
        assert truncate_token_ids(ids, 0) == []

    def test_all_model_presets_load_cleanly(self) -> None:
        for name, expected_id, expected_dim in (
            ("preset_qwen3_0.6b.yaml", "Qwen/Qwen3-0.6B-Base", 1024),
            ("preset_qwen3.5_0.8b.yaml", "Qwen/Qwen3.5-0.8B-Base", 1024),
            ("preset_qwen3.5_4b.yaml", "Qwen/Qwen3.5-4B-Base", 2560),
        ):
            cfg = load_train_config(REPO_ROOT / "configs" / name)
            assert cfg.backbone.backbone_id == expected_id
            assert cfg.backbone.hidden_size == expected_dim
            assert cfg.backbone.kind == "auto"
            assert cfg.backbone.truncation_strategy == "head_tail"
            assert cfg.adapter.hidden_size == 64
            assert cfg.training.weight_decay == pytest.approx(5e-2)


class TestBottleneckResidualAndRegularization:
    def test_schema_version_011_keys_and_l2_norm_option(self, tmp_path: Path) -> None:
        cfg = AdapterConfig(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            chunk_sizes=[4, 4],
            encoder_layers_per_level=[1, 1],
            max_position_embeddings=64,
            feature_dropout=0.25,
            l2_normalize_input=True,
        )
        be = TorchSignalBackend(
            cfg,
            backbone=DummyBackbone(backbone_id="dummy-hash-64", hidden_size=64),
            device="cpu",
        )
        tensors, meta = be.export_state_dict()
        assert meta.schema_version == SCHEMA_VERSION == "0.1.1"
        assert "adapter.input_pre_norm.weight" in tensors
        assert tensors["adapter.input_pre_norm.weight"].shape == (64,)
        assert "heads.span_scorer.residual_alpha" in tensors
        assert tensors["heads.span_scorer.residual_alpha"].shape == (1,)
        assert "heads.guard.residual_alpha" in tensors
        assert tensors["heads.guard.residual_alpha"].shape == (2,)

        # Eval mode must be deterministic despite feature_dropout=0.25
        spans = [SpanItem(span_id="s1", text="Traceback File src/calc.py ZeroDivisionError")]
        r1 = be.score_spans(intent="Fix ZeroDivisionError", spans=spans)
        r2 = be.score_spans(intent="Fix ZeroDivisionError", spans=spans)
        np.testing.assert_allclose(r1.raw_logits, r2.raw_logits, atol=1e-7)

        w_path, _ = be.save_weights(tmp_path / "v011.safetensors")
        be2 = TorchSignalBackend(
            cfg,
            backbone=DummyBackbone(backbone_id="dummy-hash-64", hidden_size=64),
            device="cpu",
        )
        loaded_meta = be2.load_weights(w_path)
        assert loaded_meta.schema_version == "0.1.1"

    def test_label_smoothing_prevents_zero_loss_overconfidence(self) -> None:
        logits = torch.tensor([10.0, -10.0], dtype=torch.float32)
        labels = torch.tensor([1.0, 0.0], dtype=torch.float32)

        raw_loss, _, _ = span_ranking_bce_loss_torch(logits, labels, label_smoothing=0.0)
        smooth_loss, _, _ = span_ranking_bce_loss_torch(logits, labels, label_smoothing=0.05)
        assert smooth_loss.item() > raw_loss.item()

        raw_f = guard_focal_loss_torch(
            torch.tensor([[10.0, -10.0]]), torch.tensor([[1.0, 0.0]]), label_smoothing=0.0
        )
        smooth_f = guard_focal_loss_torch(
            torch.tensor([[10.0, -10.0]]), torch.tensor([[1.0, 0.0]]), label_smoothing=0.05
        )
        assert smooth_f.item() >= raw_f.item()


class TestRegularizedCalibrationAndThresholding:
    def test_temperature_stays_clamped_and_regularized_on_tiny_outlier_set(self) -> None:
        # Extreme outlier logits that would push unregularized T to 10.0
        logits = np.array([12.0, -12.0, 12.0, -12.0], dtype=np.float32)
        labels = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
        opt_t = optimize_temperature_1d(logits, labels, t_min=0.5, t_max=3.0, reg_lambda=0.5)
        assert 0.5 <= opt_t <= 3.0

        # Stronger regularization pulls temperature closer to 1.0
        logits_mild = np.array([3.0, -3.0, 2.5, -2.5], dtype=np.float32)
        labels_mild = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        t_weak = optimize_temperature_1d(logits_mild, labels_mild, reg_lambda=0.01)
        t_strong = optimize_temperature_1d(logits_mild, labels_mild, reg_lambda=5.0)
        assert abs(t_strong - 1.0) <= abs(t_weak - 1.0) + 1e-6

    def test_guard_threshold_optimization_recovers_from_tpr_zero_degeneration(self) -> None:
        # Calibrated probabilities peaked around 0.55 for positives and 0.25 for negatives:
        # default threshold 0.70 would give TPR=0, optimizer should recover a lower safe threshold!
        probs = np.array(
            [
                [0.58, 0.15],
                [0.54, 0.20],
                [0.22, 0.62],
                [0.18, 0.56],
                [0.20, 0.18],
                [0.25, 0.22],
                [0.15, 0.19],
                [0.28, 0.21],
            ],
            dtype=np.float32,
        )
        targets = np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.float32,
        )
        ths, recovered = optimize_guard_thresholds(probs, targets, max_fpr=0.05)
        assert recovered is True
        assert 0.30 <= ths[0] <= 0.54
        assert 0.30 <= ths[1] <= 0.56
        # Verify resulting FPR == 0.0 and TPR == 1.0
        pred = (probs[:, 0] >= ths[0]) | (probs[:, 1] >= ths[1])
        true = (targets[:, 0] > 0.5) | (targets[:, 1] > 0.5)
        assert int(np.sum(pred & (~true))) == 0
        assert int(np.sum(pred & true)) == 4

    def test_guard_threshold_enforces_joint_fpr_cap_with_noisy_column(self) -> None:
        # Column 0 cleanly separates positives; column 1 has noisy ~0.55 scores on negatives.
        # Joint FPR MUST stay strictly <= 0.15 (never collapsing to fpr=1.0).
        probs = np.array(
            [
                [0.82, 0.50],
                [0.78, 0.52],
                [0.20, 0.55],
                [0.18, 0.58],
                [0.22, 0.54],
                [0.19, 0.56],
                [0.25, 0.53],
                [0.21, 0.57],
            ],
            dtype=np.float32,
        )
        targets = np.array(
            [
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.float32,
        )
        ths, _ = optimize_guard_thresholds(probs, targets, max_fpr=0.05)
        pred = (probs[:, 0] >= ths[0]) | (probs[:, 1] >= ths[1])
        true = (targets[:, 0] > 0.5) | (targets[:, 1] > 0.5)
        fp = int(np.sum(pred & (~true)))
        tn = int(np.sum((~pred) & (~true)))
        tp = int(np.sum(pred & true))
        fpr = fp / float(fp + tn)
        assert fpr <= 0.05 + 1e-9
        assert tp == 2
