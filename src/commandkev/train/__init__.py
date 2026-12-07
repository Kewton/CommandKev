"""Training, calibration, and evaluation pipeline components."""

from __future__ import annotations

from .calibrator import CalibrationReport, calibrate_weights, compute_ece, compute_nll
from .evaluator import EvalReport, evaluate_backend, evaluate_weights
from .trainer import (
    TrainResult,
    TrainState,
    build_trainable_backend,
    select_backend_name,
    train_model,
)

__all__ = [
    "CalibrationReport",
    "EvalReport",
    "TrainResult",
    "TrainState",
    "build_trainable_backend",
    "calibrate_weights",
    "compute_ece",
    "compute_nll",
    "evaluate_backend",
    "evaluate_weights",
    "select_backend_name",
    "train_model",
]
