"""Execution backend contract and shared result types."""

from workflows.backends.protocol import (
    DEFAULT_BACKEND,
    DEFAULT_DEVICE,
    DEFAULT_RUNS_DIR,
    DEFAULT_VOLUME_NAME,
    BackendType,
    DeviceType,
    EvaluationResult,
    EvaluationSplit,
    ExecutionBackend,
    PreparedSnapshot,
    StagedDataset,
    TrainingResult,
    read_evaluation_result,
    read_training_result,
)

__all__ = [
    "DEFAULT_BACKEND",
    "DEFAULT_DEVICE",
    "DEFAULT_RUNS_DIR",
    "DEFAULT_VOLUME_NAME",
    "BackendType",
    "DeviceType",
    "EvaluationResult",
    "EvaluationSplit",
    "ExecutionBackend",
    "PreparedSnapshot",
    "StagedDataset",
    "TrainingResult",
    "read_evaluation_result",
    "read_training_result",
]
