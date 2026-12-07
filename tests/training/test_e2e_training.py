"""End-to-end training convergence, calibration, and evaluation tests on synthetic traces."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from commandkev.config import (
    BackboneConfig,
    EarlyStoppingConfig,
    TrainConfig,
    TrainingHyperparams,
)
from commandkev.data import extract_from_traces, generate_synthetic_traces, split_by_group
from commandkev.schemas import AdapterConfig, HeadSpec
from commandkev.train import (
    build_trainable_backend,
    calibrate_weights,
    evaluate_backend,
    evaluate_weights,
    select_backend_name,
    train_model,
)
from commandkev.weights import load_weights

pytestmark = pytest.mark.training


def _fast_train_cfg(backend: str) -> TrainConfig:
    return TrainConfig(
        backbone=BackboneConfig(kind="dummy", backbone_id="dummy-hash-64", hidden_size=64),
        adapter=AdapterConfig(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            chunk_sizes=[4, 4],
            encoder_layers_per_level=[1, 1],
            max_position_embeddings=128,
        ),
        heads={
            "span_scorer": HeadSpec(
                head_type="span_scorer",
                head_hidden_dim=32,
                out_dim=1,
                temperature=1.0,
            ),
            "guard": HeadSpec(
                head_type="guard",
                head_hidden_dim=32,
                out_dim=2,
                temperature=[1.0, 1.0],
            ),
        },
        training=TrainingHyperparams(
            backend=backend,  # type: ignore[arg-type]
            seed=42,
            learning_rate=5e-3,
            min_learning_rate=5e-4,
            warmup_ratio=0.1,
            weight_decay=1e-3,
            max_grad_norm=1.0,
            epochs=10,
            micro_batch_size=8,
            gradient_accumulation_steps=1,
            ranking_margin=0.6,
            ranking_loss_weight=0.6,
            bce_loss_weight=1.0,
            focal_alpha=0.75,
            focal_gamma=2.0,
            recursive_loss_weight=0.05,
            use_feature_cache=True,
            early_stopping=EarlyStoppingConfig(enabled=False, restore_best=True),
        ),
    )


def _backends_to_test() -> list[str]:
    backends = ["torch"]
    if select_backend_name("auto") == "mlx":
        backends.append("mlx")
    return backends


@pytest.mark.parametrize("backend_name", _backends_to_test())
def test_e2e_extract_train_calibrate_eval_convergence(tmp_path: Path, backend_name: str) -> None:
    traces = generate_synthetic_traces(num_tasks=24, seed=42)
    span_all, guard_all = extract_from_traces(traces)
    span_train, span_val = split_by_group(span_all, group_key="task_id", val_ratio=0.25, seed=42)
    guard_train, guard_val = split_by_group(guard_all, group_key="task_id", val_ratio=0.25, seed=42)

    cfg = _fast_train_cfg(backend_name)

    # Baseline before training (tight token budget so ranking order genuinely matters!)
    untrained = build_trainable_backend(cfg, backend_name=backend_name)
    before_eval = evaluate_backend(
        untrained,
        cfg,
        span_val=span_val,
        guard_val=guard_val,
        token_budget=60,
        latency_runs=3,
    )

    out_dir = tmp_path / f"run_{backend_name}"
    result = train_model(
        cfg,
        span_train=span_train,
        span_val=span_val,
        guard_train=guard_train,
        guard_val=guard_val,
        output_dir=out_dir,
        backend_name=backend_name,
    )

    assert result.weights_path.is_file()
    assert result.meta_path.is_file()
    assert result.cache_hit_rate > 0.70

    # Loss must decrease significantly from early steps to late steps
    early_loss = sum(result.train_losses[:4]) / max(len(result.train_losses[:4]), 1)
    late_loss = sum(result.train_losses[-4:]) / max(len(result.train_losses[-4:]), 1)
    assert late_loss < early_loss * 0.5, (
        f"Expected training loss to drop cleanly: early={early_loss:.4f}, late={late_loss:.4f}"
    )

    # Verify train/eval log separation invariant
    log_records = [
        json.loads(line)
        for line in result.log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_logs = [r for r in log_records if r.get("kind") == "train"]
    eval_logs = [r for r in log_records if r.get("kind") == "eval"]
    assert len(train_logs) == cfg.training.epochs
    assert len(eval_logs) == cfg.training.epochs
    assert all("val_loss" not in r for r in train_logs)
    assert all("val_loss" in r for r in eval_logs)

    # Calibrate on validation set and verify NLL does not worsen
    cal_report = calibrate_weights(
        result.weights_path,
        cfg,
        span_val=span_val,
        guard_val=guard_val,
        backend_name=backend_name,
    )
    assert (
        cal_report.heads["span_scorer"].nll_after
        <= cal_report.heads["span_scorer"].nll_before + 1e-6
    )
    assert cal_report.heads["guard"].nll_after <= cal_report.heads["guard"].nll_before + 1e-6

    _, reloaded_meta = load_weights(result.weights_path)
    assert reloaded_meta.heads["span_scorer"].temperature == pytest.approx(
        cal_report.heads["span_scorer"].temperature
    )

    # Evaluate trained & calibrated weights
    after_eval = evaluate_weights(
        result.weights_path,
        cfg,
        span_val=span_val,
        guard_val=guard_val,
        token_budget=60,
        backend_name=backend_name,
    )
    assert after_eval.pos_mean_prob > after_eval.neg_mean_prob + 0.3
    assert after_eval.recall_at_budget_score_only > before_eval.recall_at_budget_score_only
    assert after_eval.recall_at_budget >= 0.90
    assert after_eval.guard_fpr <= 0.25
    assert after_eval.latency_p50_ms > 0.0


def test_training_with_grad_accum_detach_session_and_early_stopping(tmp_path: Path) -> None:
    traces = generate_synthetic_traces(num_tasks=12, seed=7)
    span_all, guard_all = extract_from_traces(traces)
    span_train, span_val = split_by_group(span_all, group_key="task_id", val_ratio=0.25, seed=7)
    guard_train, guard_val = split_by_group(guard_all, group_key="task_id", val_ratio=0.25, seed=7)

    cfg = _fast_train_cfg("torch")
    cfg = cfg.model_copy(
        update={
            "training": cfg.training.model_copy(
                update={
                    "epochs": 6,
                    "gradient_accumulation_steps": 2,
                    "detach_session_state": True,
                    "early_stopping": EarlyStoppingConfig(
                        enabled=True, patience=2, min_delta=0.0, restore_best=True
                    ),
                }
            )
        }
    )

    res = train_model(
        cfg,
        span_train=span_train,
        span_val=span_val,
        guard_train=guard_train,
        guard_val=guard_val,
        output_dir=tmp_path / "es_run",
        backend_name="torch",
    )
    assert res.weights_path.is_file()
    assert res.epochs_run <= 6
    assert res.steps_run > 0
