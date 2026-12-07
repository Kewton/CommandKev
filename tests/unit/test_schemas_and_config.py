"""Unit tests for Pydantic v2 schemas and YAML config loaders."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from commandkev.config import (
    BackboneConfig,
    EarlyStoppingConfig,
    ServeConfig,
    TrainConfig,
    TrainingHyperparams,
    load_serve_config,
    load_train_config,
)
from commandkev.schemas import (
    SCHEMA_VERSION,
    AdapterConfig,
    AgentTraceRecord,
    GuardRequest,
    GuardTrainingExample,
    HeadMeta,
    HeadSpec,
    ScoreSpansRequest,
    SpanItem,
    SpanTrainingExample,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestAdapterConfig:
    def test_default_invariants(self) -> None:
        cfg = AdapterConfig()
        assert cfg.levels == 2
        assert cfg.chunk_alignment == 16

    def test_rejects_bool_in_numeric_fields(self) -> None:
        with pytest.raises(ValidationError):
            AdapterConfig(hidden_size=True)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            AdapterConfig(rope_theta=False)  # type: ignore[arg-type]

    def test_rejects_mismatched_levels(self) -> None:
        with pytest.raises(ValidationError):
            AdapterConfig(chunk_sizes=[4, 4], encoder_layers_per_level=[1])

    def test_rejects_invalid_gqa_heads(self) -> None:
        with pytest.raises(ValidationError):
            AdapterConfig(num_attention_heads=6, num_key_value_heads=4)

    def test_rejects_odd_head_dim(self) -> None:
        with pytest.raises(ValidationError):
            AdapterConfig(head_dim=15)

    def test_rejects_small_max_position_embeddings(self) -> None:
        with pytest.raises(ValidationError):
            AdapterConfig(chunk_sizes=[4, 4], max_position_embeddings=8)

    def test_rejects_scale_factor_below_one(self) -> None:
        with pytest.raises(ValidationError):
            AdapterConfig(rope_scaling="ntk", rope_scale_factor=0.5)

    def test_rejects_non_finite_floats(self) -> None:
        with pytest.raises(ValidationError):
            AdapterConfig(norm_eps=float("nan"))
        with pytest.raises(ValidationError):
            AdapterConfig(rope_theta=float("inf"))


class TestHeadSpecAndMeta:
    def test_span_scorer_and_guard_temperature_vectors(self) -> None:
        span_head = HeadSpec(
            head_type="span_scorer", head_hidden_dim=32, out_dim=1, temperature=1.5
        )
        assert span_head.temperature_vector() == [1.5]

        guard_scalar = HeadSpec(head_type="guard", head_hidden_dim=32, out_dim=2, temperature=1.2)
        assert guard_scalar.temperature_vector() == [1.2, 1.2]

        guard_vec = HeadSpec(
            head_type="guard",
            head_hidden_dim=32,
            out_dim=2,
            temperature=[0.8, 1.4],
        )
        assert guard_vec.temperature_vector() == [0.8, 1.4]

    def test_head_spec_rejects_invalid_out_dim_and_temperature(self) -> None:
        with pytest.raises(ValidationError):
            HeadSpec(head_type="span_scorer", out_dim=2)
        with pytest.raises(ValidationError):
            HeadSpec(head_type="guard", out_dim=1)
        with pytest.raises(ValidationError):
            HeadSpec(head_type="span_scorer", out_dim=1, temperature=[1.0])
        with pytest.raises(ValidationError):
            HeadSpec(head_type="guard", out_dim=2, temperature=[1.0])
        with pytest.raises(ValidationError):
            HeadSpec(head_type="span_scorer", out_dim=1, temperature=0.0)
        with pytest.raises(ValidationError):
            HeadSpec(head_type="span_scorer", out_dim=1, temperature=-1.0)
        with pytest.raises(ValidationError):
            HeadSpec(head_type="span_scorer", out_dim=1, temperature=True)  # type: ignore[arg-type]

    def test_head_meta_forward_compatibility_ignores_unknown_keys(self) -> None:
        meta = HeadMeta.model_validate(
            {
                "schema_version": SCHEMA_VERSION,
                "artifact_type": "head",
                "backbone_id": "dummy-hash-64",
                "backbone_hidden_size": 64,
                "hidden_size": 32,
                "heads": {
                    "span_scorer": {
                        "head_type": "span_scorer",
                        "head_hidden_dim": 32,
                        "out_dim": 1,
                        "temperature": 1.1,
                        "future_head_field": "ignored",
                    }
                },
                "future_top_level_field": 12345,
                "metadata": {"source": "unit-test"},
            }
        )
        assert meta.backbone_id == "dummy-hash-64"
        assert meta.metadata == {"source": "unit-test"}

    def test_head_meta_enforces_artifact_type_contracts(self) -> None:
        adapter_cfg = AdapterConfig(
            hidden_size=32, num_attention_heads=4, num_key_value_heads=4, head_dim=8
        )
        span_spec = HeadSpec(head_type="span_scorer", head_hidden_dim=16, out_dim=1)

        with pytest.raises(ValidationError):
            HeadMeta(
                artifact_type="adapter",
                backbone_id="b",
                backbone_hidden_size=64,
                hidden_size=32,
                adapter_config=adapter_cfg,
                heads={"span_scorer": span_spec},
            )
        with pytest.raises(ValidationError):
            HeadMeta(
                artifact_type="bundle",
                backbone_id="b",
                backbone_hidden_size=64,
                hidden_size=32,
                adapter_config=adapter_cfg,
                heads={},
            )
        with pytest.raises(ValidationError):
            HeadMeta(
                artifact_type="head",
                backbone_id="b",
                backbone_hidden_size=64,
                hidden_size=32,
                heads={
                    "a": span_spec,
                    "b": span_spec,
                },
            )
        with pytest.raises(ValidationError):
            HeadMeta(
                artifact_type="adapter",
                backbone_id="b",
                backbone_hidden_size=64,
                hidden_size=64,
                adapter_config=adapter_cfg,
            )


class TestStrictApiAndTrainingSchemas:
    def test_api_schemas_forbid_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            ScoreSpansRequest.model_validate({"intent": "fix bug", "unexpected": 1})
        with pytest.raises(ValidationError):
            GuardRequest.model_validate({"proposed_action": "pytest", "extra_key": True})
        with pytest.raises(ValidationError):
            SpanItem.model_validate({"span_id": "s1", "text": "ok", "extra": 0})

    def test_span_training_example_alignment_and_binary_labels(self) -> None:
        span = SpanItem(span_id="s1", text="FAILED test_a")
        ex = SpanTrainingExample(
            task_id="t1",
            repo="repo-a",
            intent="fix test_a",
            spans=[span],
            labels=[1.0],
        )
        assert ex.labels == [1.0]

        with pytest.raises(ValidationError):
            SpanTrainingExample(
                task_id="t1",
                repo="repo-a",
                intent="fix test_a",
                spans=[span],
                labels=[1.0, 0.0],
            )
        with pytest.raises(ValidationError):
            SpanTrainingExample(
                task_id="t1",
                repo="repo-a",
                intent="fix test_a",
                spans=[span],
                labels=[0.5],
            )

    def test_guard_training_example_and_trace_record(self) -> None:
        g = GuardTrainingExample(
            task_id="t1",
            repo="repo-a",
            failed_history="AssertionError in a.py",
            proposed_action="rerun pytest a.py",
            repeat_failure_label=1.0,
            scope_drift_label=0.0,
        )
        assert g.repeat_failure_label == 1.0

        with pytest.raises(ValidationError):
            GuardTrainingExample(
                task_id="t1",
                repo="repo-a",
                failed_history="err",
                proposed_action="act",
                repeat_failure_label=0.3,
                scope_drift_label=0.0,
            )

        trace = AgentTraceRecord(task_id="t1", repo="repo-a", intent="fix parser")
        assert trace.git_diff == ""
        with pytest.raises(ValidationError):
            AgentTraceRecord(task_id="  ", repo="repo-a", intent="fix parser")


class TestYamlConfigs:
    def test_load_default_yaml_configs(self) -> None:
        train_cfg = load_train_config(REPO_ROOT / "configs" / "train_default.yaml")
        serve_cfg = load_serve_config(REPO_ROOT / "configs" / "serve_default.yaml")

        assert isinstance(train_cfg, TrainConfig)
        assert isinstance(serve_cfg, ServeConfig)
        assert train_cfg.backbone.backbone_id == "dummy-hash-64"
        assert "span_scorer" in train_cfg.heads
        assert "guard" in train_cfg.heads
        assert serve_cfg.timeout_ms == 300
        assert serve_cfg.mode == "active"

    def test_config_rejects_invalid_values(self) -> None:
        with pytest.raises(ValidationError):
            ServeConfig(timeout_ms=0)
        with pytest.raises(ValidationError):
            ServeConfig(repeat_failure_threshold=1.5)
        with pytest.raises(ValidationError):
            TrainingHyperparams(epochs=False)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            EarlyStoppingConfig(min_delta=-0.1)
        with pytest.raises(ValidationError):
            BackboneConfig(hidden_size=0)
