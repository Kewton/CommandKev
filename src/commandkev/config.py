"""Configuration models and YAML loaders for CommandKev training and serving."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .schemas import (
    AdapterConfig,
    HeadSpec,
    _validate_finite_float,
    _validate_positive_int,
)


class BackboneConfig(BaseModel):
    """Frozen backbone feature extractor configuration."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["dummy", "huggingface", "mlx_native", "auto"] = "dummy"
    backbone_id: str = "dummy-hash-64"
    model_path: str | None = None
    hidden_size: int = 64
    max_tokens: int = 256
    truncation_strategy: Literal["head_tail", "head", "tail"] = "head_tail"
    micro_batch_size: int = 24
    device: str = "auto"

    @field_validator("hidden_size", "max_tokens", "micro_batch_size", mode="before")
    @classmethod
    def _check_ints(cls, value: Any, info: Any) -> int:
        return _validate_positive_int(value, str(info.field_name), minimum=1)


class EarlyStoppingConfig(BaseModel):
    """Early stopping policy mirrored from photon_mlx.trainer."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    patience: int = 5
    min_delta: float = 1e-4
    restore_best: bool = True

    @field_validator("patience", mode="before")
    @classmethod
    def _check_patience(cls, value: Any) -> int:
        return _validate_positive_int(value, "patience", minimum=1)

    @field_validator("min_delta", mode="before")
    @classmethod
    def _check_min_delta(cls, value: Any) -> float:
        val = _validate_finite_float(value, "min_delta")
        if val < 0.0:
            raise ValueError(f"min_delta must be >= 0.0, got {val}")
        return val


class TrainingHyperparams(BaseModel):
    """Hyperparameters for MLX and PyTorch training orchestration."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["auto", "mlx", "torch"] = "auto"
    seed: int = 42
    learning_rate: float = 3e-3
    min_learning_rate: float = 1e-4
    warmup_ratio: float = 0.1
    weight_decay: float = 5e-2
    max_grad_norm: float = 1.0
    epochs: int = 15
    micro_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    ranking_margin: float = 0.5
    ranking_loss_weight: float = 0.5
    bce_loss_weight: float = 1.0
    label_smoothing: float = 0.05
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    recursive_loss_weight: float = 0.05
    calibration_reg_lambda: float = 0.5
    detach_session_state: bool = False
    use_feature_cache: bool = True
    use_amp: bool = False
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig)

    @field_validator("seed", mode="before")
    @classmethod
    def _check_seed(cls, value: Any) -> int:
        return _validate_positive_int(value, "seed", minimum=0)

    @field_validator("epochs", "micro_batch_size", "gradient_accumulation_steps", mode="before")
    @classmethod
    def _check_pos_ints(cls, value: Any, info: Any) -> int:
        return _validate_positive_int(value, str(info.field_name), minimum=1)

    @field_validator("learning_rate", "ranking_margin", mode="before")
    @classmethod
    def _check_pos_floats(cls, value: Any, info: Any) -> float:
        return _validate_finite_float(value, str(info.field_name), positive=True)

    @field_validator("label_smoothing", mode="before")
    @classmethod
    def _check_label_smoothing(cls, value: Any) -> float:
        val = _validate_finite_float(value, "label_smoothing")
        if not 0.0 <= val < 0.5:
            raise ValueError(f"label_smoothing must be in [0.0, 0.5), got {val}")
        return val

    @field_validator(
        "min_learning_rate",
        "warmup_ratio",
        "weight_decay",
        "max_grad_norm",
        "ranking_loss_weight",
        "bce_loss_weight",
        "focal_alpha",
        "focal_gamma",
        "recursive_loss_weight",
        "calibration_reg_lambda",
        mode="before",
    )
    @classmethod
    def _check_nonneg_floats(cls, value: Any, info: Any) -> float:
        val = _validate_finite_float(value, str(info.field_name))
        if val < 0.0:
            raise ValueError(f"{info.field_name} must be >= 0.0, got {val}")
        return val


class TrainConfig(BaseModel):
    """Top-level configuration for `kev train`."""

    model_config = ConfigDict(extra="forbid")

    backbone: BackboneConfig = Field(default_factory=BackboneConfig)
    adapter: AdapterConfig = Field(default_factory=AdapterConfig)
    heads: dict[str, HeadSpec] = Field(
        default_factory=lambda: {
            "span_scorer": HeadSpec(
                head_type="span_scorer",
                head_hidden_dim=64,
                out_dim=1,
                temperature=1.0,
            ),
            "guard": HeadSpec(
                head_type="guard",
                head_hidden_dim=64,
                out_dim=2,
                temperature=[1.0, 1.0],
            ),
        }
    )
    training: TrainingHyperparams = Field(default_factory=TrainingHyperparams)


class ServeConfig(BaseModel):
    """Top-level configuration for `CommandKevEngine` and `kev serve`."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["heuristic", "mlx", "torch", "auto"] = "heuristic"
    mode: Literal["active", "shadow"] = "active"
    timeout_ms: int = 300
    max_concurrent_forwards: int = 2
    session_ttl_seconds: float = 1800.0
    max_sessions: int = 256
    max_failed_attempts: int = 32
    session_aggregation: Literal["weighted", "attention", "last"] = "weighted"
    session_decay_factor: float = 0.75
    repeat_failure_threshold: float = 0.7
    scope_drift_threshold: float = 0.7
    stale_gap_penalty: float = 0.15
    dual_score_session_weight: float = 0.20
    advisory_cooldown_turns: int = 4
    semantic_error_history_size: int = 5
    semantic_error_min_cos64: float = 0.90
    semantic_error_hybrid_threshold: float = 0.72
    semantic_error_streak_threshold: int = 3
    stagnation_read_only_streak: int = 14
    stagnation_cold_read_streak: int = 6
    stagnation_cold_relevance_threshold: float = 0.45
    stagnation_no_edit_turn_cap: int = 26
    weights_path: str | None = None
    extra_head_paths: dict[str, str] = Field(default_factory=dict)
    backbone: BackboneConfig = Field(default_factory=BackboneConfig)
    adapter: AdapterConfig = Field(default_factory=AdapterConfig)

    @field_validator(
        "timeout_ms",
        "max_concurrent_forwards",
        "max_sessions",
        "max_failed_attempts",
        "advisory_cooldown_turns",
        "semantic_error_history_size",
        "semantic_error_streak_threshold",
        "stagnation_read_only_streak",
        "stagnation_cold_read_streak",
        "stagnation_no_edit_turn_cap",
        mode="before",
    )
    @classmethod
    def _check_pos_ints(cls, value: Any, info: Any) -> int:
        return _validate_positive_int(value, str(info.field_name), minimum=1)

    @field_validator("session_ttl_seconds", mode="before")
    @classmethod
    def _check_ttl(cls, value: Any) -> float:
        return _validate_finite_float(value, "session_ttl_seconds", positive=True)

    @field_validator(
        "session_decay_factor",
        "repeat_failure_threshold",
        "scope_drift_threshold",
        "stale_gap_penalty",
        "dual_score_session_weight",
        "semantic_error_min_cos64",
        "semantic_error_hybrid_threshold",
        "stagnation_cold_relevance_threshold",
        mode="before",
    )
    @classmethod
    def _check_unit_floats(cls, value: Any, info: Any) -> float:
        val = _validate_finite_float(value, str(info.field_name))
        if not 0.0 <= val <= 1.0:
            raise ValueError(f"{info.field_name} must be in [0.0, 1.0], got {val}")
        return val


def load_train_config(path: str | Path) -> TrainConfig:
    """Load and validate a YAML training configuration file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return TrainConfig.model_validate(raw)


def load_serve_config(path: str | Path) -> ServeConfig:
    """Load and validate a YAML serving configuration file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return ServeConfig.model_validate(raw)
