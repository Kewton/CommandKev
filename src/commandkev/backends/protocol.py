"""Common inference and training protocol shared by Heuristic, MLX, and PyTorch backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..schemas import FailedAttempt, HeadMeta, SpanItem


@dataclass(slots=True)
class EncodedTextResult:
    """Hierarchical representations produced for a batch of texts."""

    repr_vecs: np.ndarray  # (B, D) float32
    coarse_vecs: np.ndarray  # (B, D) float32


@dataclass(slots=True)
class ScoreSpansBackendResult:
    """Backend output for span scoring."""

    calibrated_probs: list[float]
    raw_logits: list[float]
    head_probs: dict[str, list[float]] = field(default_factory=dict)
    intent_sims: list[float] = field(default_factory=list)
    session_sims: list[float] = field(default_factory=list)
    intent_coarse: np.ndarray | None = None
    span_repr_vecs: np.ndarray | None = None


@dataclass(slots=True)
class GuardBackendResult:
    """Backend output for guard signal scoring."""

    repeat_failure_prob: float
    scope_drift_prob: float
    repeat_failure_logit: float
    scope_drift_logit: float


@dataclass(slots=True)
class TrainStepMetrics:
    """Scalar loss breakdown emitted by one accumulated optimizer update step."""

    total_loss: float
    primary_loss: float
    auxiliary_loss: float = 0.0
    grad_norm: float = 0.0


@runtime_checkable
class SignalBackend(Protocol):
    """Protocol implemented by Heuristic, MLX, and PyTorch backends."""

    backend_name: str
    backbone_id: str
    hidden_size: int

    @property
    def loaded_heads(self) -> list[str]: ...

    def encode_texts(self, texts: list[str]) -> EncodedTextResult: ...

    def score_spans(
        self,
        *,
        intent: str,
        spans: list[SpanItem],
        session_state: np.ndarray | None = None,
        head_names: list[str] | None = None,
    ) -> ScoreSpansBackendResult: ...

    def score_guard(
        self,
        *,
        proposed_action: str,
        failed_history: str,
        session_state: np.ndarray | None = None,
        target_files: list[str] | None = None,
        allowed_scope: list[str] | None = None,
        failed_attempts: list[FailedAttempt] | None = None,
        head_name: str = "guard",
    ) -> GuardBackendResult: ...

    def train_step_spans(
        self,
        micro_batches: list[dict[str, Any]],
        *,
        head_name: str = "span_scorer",
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        ranking_margin: float = 0.5,
        ranking_loss_weight: float = 0.5,
        bce_loss_weight: float = 1.0,
        label_smoothing: float = 0.0,
        recursive_loss_weight: float = 0.0,
        detach_session_state: bool = False,
    ) -> TrainStepMetrics: ...

    def train_step_guard(
        self,
        micro_batches: list[dict[str, Any]],
        *,
        head_name: str = "guard",
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
        recursive_loss_weight: float = 0.0,
        detach_session_state: bool = False,
    ) -> TrainStepMetrics: ...

    def save_weights(self, path: str | Path) -> tuple[Path, Path]: ...

    def load_weights(
        self,
        path: str | Path,
        *,
        mount_head_name: str | None = None,
    ) -> HeadMeta: ...
