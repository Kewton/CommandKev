"""Strict Pydantic v2 data contracts for CommandKev API, training JSONL, and weight metadata."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "0.1.1"


def _reject_bool_number(value: Any, field_name: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a numeric value, not bool")
    return value


def _validate_finite_float(value: Any, field_name: str, *, positive: bool = False) -> float:
    _reject_bool_number(value, field_name)
    if not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if positive and result <= 0.0:
        raise ValueError(f"{field_name} must be > 0, got {result}")
    return result


def _validate_positive_int(value: Any, field_name: str, *, minimum: int = 1) -> int:
    _reject_bool_number(value, field_name)
    if not isinstance(value, int):
        raise ValueError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}")
    return value


# ---------------------------------------------------------------------------
# Architecture & Weight Metadata Schemas (forward-compatible)
# ---------------------------------------------------------------------------


class AdapterConfig(BaseModel):
    """Configuration for the trainable PHOTON Hierarchical Adapter."""

    model_config = ConfigDict(extra="ignore")

    hidden_size: int = 256
    intermediate_size: int = 512
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    head_dim: int = 32
    chunk_sizes: list[int] = Field(default_factory=lambda: [4, 4])
    encoder_layers_per_level: list[int] = Field(default_factory=lambda: [1, 1])
    max_position_embeddings: int = 512
    rope_theta: float = 1_000_000.0
    rope_scaling: Literal["none", "ntk"] = "none"
    rope_scale_factor: float = 1.0
    norm_eps: float = 1e-5
    feature_dropout: float = 0.25
    l2_normalize_input: bool = False

    @field_validator(
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
        mode="before",
    )
    @classmethod
    def _check_positive_ints(cls, value: Any, info: Any) -> int:
        return _validate_positive_int(value, str(info.field_name), minimum=1)

    @field_validator("rope_theta", "norm_eps", mode="before")
    @classmethod
    def _check_positive_floats(cls, value: Any, info: Any) -> float:
        return _validate_finite_float(value, str(info.field_name), positive=True)

    @field_validator("rope_scale_factor", mode="before")
    @classmethod
    def _check_scale_factor(cls, value: Any) -> float:
        factor = _validate_finite_float(value, "rope_scale_factor", positive=True)
        if factor < 1.0:
            raise ValueError(f"rope_scale_factor must be >= 1.0, got {factor}")
        return factor

    @field_validator("feature_dropout", mode="before")
    @classmethod
    def _check_feature_dropout(cls, value: Any) -> float:
        p = _validate_finite_float(value, "feature_dropout")
        if not 0.0 <= p < 1.0:
            raise ValueError(f"feature_dropout must be in [0.0, 1.0), got {p}")
        return p

    @field_validator("chunk_sizes", "encoder_layers_per_level", mode="before")
    @classmethod
    def _check_int_lists(cls, value: Any, info: Any) -> list[int]:
        if not isinstance(value, list) or not value:
            raise ValueError(f"{info.field_name} must be a non-empty list of ints")
        return [_validate_positive_int(v, f"{info.field_name}[]", minimum=1) for v in value]

    @model_validator(mode="after")
    def _validate_invariants(self) -> AdapterConfig:
        if len(self.encoder_layers_per_level) != len(self.chunk_sizes):
            raise ValueError(
                "encoder_layers_per_level length must match chunk_sizes length "
                f"({len(self.encoder_layers_per_level)} != {len(self.chunk_sizes)})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads "
                f"({self.num_attention_heads} % {self.num_key_value_heads} != 0)"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {self.head_dim}")
        if self.max_position_embeddings < self.chunk_alignment:
            raise ValueError(
                f"max_position_embeddings ({self.max_position_embeddings}) must be >= "
                f"chunk_alignment ({self.chunk_alignment})"
            )
        return self

    @property
    def levels(self) -> int:
        return len(self.chunk_sizes)

    @property
    def chunk_alignment(self) -> int:
        return math.prod(self.chunk_sizes)


class HeadSpec(BaseModel):
    """Specification and calibration temperature SSOT for a single signal head."""

    model_config = ConfigDict(extra="ignore")

    head_type: Literal["span_scorer", "guard"]
    head_hidden_dim: int = 128
    out_dim: int = 1
    temperature: float | list[float] = 1.0
    recommended_threshold: float | list[float] | None = None
    residual_init: float = 1.0

    @field_validator("head_hidden_dim", "out_dim", mode="before")
    @classmethod
    def _check_dims(cls, value: Any, info: Any) -> int:
        return _validate_positive_int(value, str(info.field_name), minimum=1)

    @field_validator("residual_init", mode="before")
    @classmethod
    def _check_residual_init(cls, value: Any) -> float:
        return _validate_finite_float(value, "residual_init")

    @field_validator("recommended_threshold", mode="before")
    @classmethod
    def _check_recommended_threshold(cls, value: Any) -> float | list[float] | None:
        if value is None:
            return None
        if isinstance(value, list):
            if not value:
                raise ValueError("recommended_threshold list must be non-empty")
            out: list[float] = []
            for v in value:
                fv = _validate_finite_float(v, "recommended_threshold[]", positive=True)
                if fv >= 1.0:
                    raise ValueError(f"recommended_threshold[] must be in (0, 1), got {fv}")
                out.append(fv)
            return out
        fv = _validate_finite_float(value, "recommended_threshold", positive=True)
        if fv >= 1.0:
            raise ValueError(f"recommended_threshold must be in (0, 1), got {fv}")
        return fv

    @field_validator("temperature", mode="before")
    @classmethod
    def _check_temperature_values(cls, value: Any) -> float | list[float]:
        if isinstance(value, list):
            if not value:
                raise ValueError("temperature list must be non-empty")
            return [_validate_finite_float(v, "temperature[]", positive=True) for v in value]
        return _validate_finite_float(value, "temperature", positive=True)

    @model_validator(mode="after")
    def _validate_head_shape(self) -> HeadSpec:
        expected_out = 1 if self.head_type == "span_scorer" else 2
        if self.out_dim != expected_out:
            raise ValueError(
                f"head_type={self.head_type!r} requires out_dim={expected_out}, got {self.out_dim}"
            )
        if isinstance(self.temperature, list):
            if self.head_type == "span_scorer":
                raise ValueError("span_scorer temperature must be a scalar float")
            if len(self.temperature) != self.out_dim:
                raise ValueError(
                    f"temperature list length ({len(self.temperature)}) must equal "
                    f"out_dim ({self.out_dim})"
                )
        if isinstance(self.recommended_threshold, list):
            if self.head_type == "span_scorer":
                raise ValueError("span_scorer recommended_threshold must be a scalar float")
            if len(self.recommended_threshold) != self.out_dim:
                raise ValueError(
                    f"recommended_threshold list length ({len(self.recommended_threshold)}) "
                    f"must equal out_dim ({self.out_dim})"
                )
        return self

    def threshold_vector(self, default: float = 0.7) -> list[float]:
        """Return recommended thresholds expanded to length `out_dim`."""
        if self.recommended_threshold is None:
            return [float(default)] * self.out_dim
        if isinstance(self.recommended_threshold, list):
            return list(self.recommended_threshold)
        return [float(self.recommended_threshold)] * self.out_dim

    def temperature_vector(self) -> list[float]:
        """Return temperature expanded to length ``out_dim``."""
        if isinstance(self.temperature, list):
            return list(self.temperature)
        return [float(self.temperature)] * self.out_dim


class HeadMeta(BaseModel):
    """Metadata sidecar paired with a `.safetensors` artifact (`<stem>.head_meta.json`)."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = SCHEMA_VERSION
    artifact_type: Literal["bundle", "adapter", "head"] = "bundle"
    backbone_id: str
    backbone_hidden_size: int
    hidden_size: int
    adapter_config: AdapterConfig | None = None
    heads: dict[str, HeadSpec] = Field(default_factory=dict)
    weights_sha256: str | None = None
    created_by_backend: str = "unknown"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("backbone_hidden_size", "hidden_size", mode="before")
    @classmethod
    def _check_hidden_sizes(cls, value: Any, info: Any) -> int:
        return _validate_positive_int(value, str(info.field_name), minimum=1)

    @field_validator("backbone_id")
    @classmethod
    def _check_backbone_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("backbone_id must be non-empty")
        return value

    @model_validator(mode="after")
    def _validate_artifact_contract(self) -> HeadMeta:
        if self.adapter_config is not None and self.adapter_config.hidden_size != self.hidden_size:
            raise ValueError(
                f"adapter_config.hidden_size ({self.adapter_config.hidden_size}) != "
                f"hidden_size ({self.hidden_size})"
            )
        if self.artifact_type == "adapter":
            if self.adapter_config is None:
                raise ValueError("artifact_type='adapter' requires adapter_config")
            if self.heads:
                raise ValueError("artifact_type='adapter' must not define heads")
        elif self.artifact_type == "bundle":
            if self.adapter_config is None:
                raise ValueError("artifact_type='bundle' requires adapter_config")
            if not self.heads:
                raise ValueError("artifact_type='bundle' requires at least one head")
        elif self.artifact_type == "head" and len(self.heads) != 1:
            raise ValueError(
                f"artifact_type='head' requires exactly one head, got {len(self.heads)}"
            )
        return self


# ---------------------------------------------------------------------------
# Inference API Schemas (strict: extra="forbid")
# ---------------------------------------------------------------------------


class SpanItem(BaseModel):
    """A single candidate span/chunk submitted for scoring."""

    model_config = ConfigDict(extra="forbid")

    span_id: str
    text: str
    source_type: Literal["generic", "test_log", "grep_output", "code"] = "generic"
    protected: bool = False
    token_count: int | None = None
    retrieval_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("token_count", mode="before")
    @classmethod
    def _check_token_count(cls, value: Any) -> int | None:
        if value is None:
            return None
        return _validate_positive_int(value, "token_count", minimum=0)

    @field_validator("retrieval_score", mode="before")
    @classmethod
    def _check_retrieval_score(cls, value: Any) -> float:
        return _validate_finite_float(value, "retrieval_score")


class ScoredSpan(BaseModel):
    """Scored span keeping calibrated probability separate from budget ranking score."""

    model_config = ConfigDict(extra="forbid")

    span_id: str
    text: str
    protected: bool
    calibrated_prob: float
    ranking_score: float
    selected: bool
    token_count: int
    head_scores: dict[str, float] = Field(default_factory=dict)


class ShadowMetadata(BaseModel):
    """Non-destructive shadow-mode telemetry returned alongside safe active responses."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    would_block: bool | None = None
    would_keep_span_ids: list[str] | None = None
    scores: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0
    backend: str = ""


class GuardAdvisory(BaseModel):
    """Non-blocking post-tool advisory returned for APC-safe Soft Nudge injection."""

    model_config = ConfigDict(extra="forbid")

    trigger: Literal["none", "semantic_error_repeat", "exploration_stagnation"] = "none"
    reason: str | None = None
    consecutive_same_error: int = 0
    last_error_cosine_sim: float = 0.0
    last_error_hybrid_sim: float = 0.0
    read_only_streak: int = 0
    cold_read_streak: int = 0
    edit_count: int = 0
    recommended_nudge: str | None = None


class ScoreSpansRequest(BaseModel):
    """Request body for `POST /v1/kev/score_spans`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = None
    intent: str
    spans: list[SpanItem] = Field(default_factory=list)
    raw_text: str | None = None
    source_type: Literal["generic", "test_log", "grep_output"] = "generic"
    token_budget: int = 500
    head_names: list[str] | None = None
    update_session: bool = False
    tool_name: str = ""
    is_error: bool = False
    target_files: list[str] = Field(default_factory=list)

    @field_validator("token_budget", mode="before")
    @classmethod
    def _check_budget(cls, value: Any) -> int:
        return _validate_positive_int(value, "token_budget", minimum=1)


class ScoreSpansResponse(BaseModel):
    """Response body for `POST /v1/kev/score_spans`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = None
    mode: Literal["active", "shadow"]
    backend_used: str
    fallback_used: bool
    fallback_reason: str | None = None
    latency_ms: float
    selected_span_ids: list[str]
    spans: list[ScoredSpan]
    shadow: ShadowMetadata | None = None
    advisory: GuardAdvisory | None = None


class FailedAttempt(BaseModel):
    """Structured record of a failed agent action."""

    model_config = ConfigDict(extra="forbid")

    action: str
    error_type: str = ""
    error_message: str = ""
    target_files: list[str] = Field(default_factory=list)
    timestamp: float | None = None


class GuardRequest(BaseModel):
    """Request body for `POST /v1/kev/guard`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = None
    proposed_action: str
    target_files: list[str] = Field(default_factory=list)
    allowed_scope: list[str] = Field(default_factory=list)
    failed_attempts: list[FailedAttempt] = Field(default_factory=list)
    head_name: str = "guard"


class GuardSignal(BaseModel):
    """Calibrated probabilities and threshold triggers from GuardHead."""

    model_config = ConfigDict(extra="forbid")

    repeat_failure_prob: float
    scope_drift_prob: float
    repeat_failure_triggered: bool
    scope_drift_triggered: bool


class GuardResponse(BaseModel):
    """Response body for `POST /v1/kev/guard`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = None
    mode: Literal["active", "shadow"]
    backend_used: str
    fallback_used: bool
    fallback_reason: str | None = None
    latency_ms: float
    allow: bool
    blocked: bool
    reasons: list[str]
    signal: GuardSignal
    shadow: ShadowMetadata | None = None


class SessionEventRequest(BaseModel):
    """Request body for `POST /v1/kev/sessions/{session_id}/events`."""

    model_config = ConfigDict(extra="forbid")

    event_type: Literal[
        "observation",
        "action",
        "failure",
        "intent",
        "edit",
        "bash_ok",
        "read_only",
    ]
    text: str = ""
    error_type: str = ""
    error_message: str = ""
    target_files: list[str] = Field(default_factory=list)
    tool_name: str = ""
    is_error: bool = False
    max_span_score: float | None = None


class SessionEventResponse(BaseModel):
    """Response body for `POST /v1/kev/sessions/{session_id}/events`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    turn_count: int
    failed_attempt_count: int
    drift_score: float
    backend_used: str
    advisory: GuardAdvisory | None = None


class SessionDeleteResponse(BaseModel):
    """Response body for `DELETE /v1/kev/sessions/{session_id}`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    deleted: bool


class HealthResponse(BaseModel):
    """Response body for `GET /v1/kev/health`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    version: str
    backend: str
    mode: Literal["active", "shadow"]
    loaded_heads: list[str]
    active_sessions: int
    backbone_id: str
    switching: bool = False


# ---------------------------------------------------------------------------
# Training JSONL Schemas (strict: extra="forbid")
# ---------------------------------------------------------------------------


class TraceToolOutput(BaseModel):
    """Raw tool output captured in an agent execution trace."""

    model_config = ConfigDict(extra="forbid")

    output_id: str
    source_type: Literal["generic", "test_log", "grep_output"] = "generic"
    text: str


class TraceAction(BaseModel):
    """Single action step recorded in an agent execution trace."""

    model_config = ConfigDict(extra="forbid")

    step: int
    action: str
    target_files: list[str] = Field(default_factory=list)
    allowed_scope: list[str] = Field(default_factory=list)
    succeeded: bool = True
    error_type: str = ""
    error_message: str = ""

    @field_validator("step", mode="before")
    @classmethod
    def _check_step(cls, value: Any) -> int:
        return _validate_positive_int(value, "step", minimum=0)


class AgentTraceRecord(BaseModel):
    """Input JSONL record for `kev extract`."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    repo: str
    intent: str
    session_context: str = ""
    language: str = ""
    source: str = ""
    tool_outputs: list[TraceToolOutput] = Field(default_factory=list)
    spans: list[SpanItem] = Field(default_factory=list)
    actions: list[TraceAction] = Field(default_factory=list)
    git_diff: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("task_id", "repo")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        if not value.strip():
            raise ValueError(f"{info.field_name} must be non-empty")
        return value


class SpanTrainingExample(BaseModel):
    """Extracted supervised example for SpanScorerHead training."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    repo: str
    intent: str
    session_context: str = ""
    language: str = ""
    source: str = ""
    spans: list[SpanItem]
    labels: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("labels", mode="before")
    @classmethod
    def _check_labels(cls, value: Any) -> list[float]:
        if not isinstance(value, list) or not value:
            raise ValueError("labels must be a non-empty list")
        out: list[float] = []
        for item in value:
            val = _validate_finite_float(item, "labels[]")
            if val not in (0.0, 1.0):
                raise ValueError(f"span label must be 0.0 or 1.0, got {val}")
            out.append(val)
        return out

    @model_validator(mode="after")
    def _check_alignment(self) -> SpanTrainingExample:
        if len(self.spans) != len(self.labels):
            raise ValueError(
                f"spans length ({len(self.spans)}) must match labels length ({len(self.labels)})"
            )
        return self


class GuardTrainingExample(BaseModel):
    """Extracted supervised example for GuardHead training."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    repo: str
    session_context: str = ""
    language: str = ""
    source: str = ""
    failed_history: str
    proposed_action: str
    repeat_failure_label: float
    scope_drift_label: float
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("repeat_failure_label", "scope_drift_label", mode="before")
    @classmethod
    def _check_binary_label(cls, value: Any, info: Any) -> float:
        val = _validate_finite_float(value, str(info.field_name))
        if val not in (0.0, 1.0):
            raise ValueError(f"{info.field_name} must be 0.0 or 1.0, got {val}")
        return val
