"""Typed execution backend protocol, enums, defaults, and result records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED


class BackendType(StrEnum):
    """Supported workflow execution backends."""

    LOCAL = "local"
    MODAL = "modal"


class DeviceType(StrEnum):
    """Supported PyTorch execution devices."""

    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


class EvaluationSplit(StrEnum):
    """Dataset splits eligible for checkpoint evaluation."""

    VALIDATION = "validation"
    TEST = "test"


DEFAULT_BACKEND = BackendType.LOCAL
DEFAULT_DEVICE = DeviceType.CPU
DEFAULT_RUNS_DIR = Path("runs")
DEFAULT_VOLUME_NAME = "canopy-spacenet"


@dataclass(frozen=True)
class PreparedSnapshot:
    """Metadata for a locally prepared SpaceNet 2 snapshot.

    Attributes:
        dataset_name: Logical dataset directory name under the prepared root.
        snapshot_id: Content hash written into ``manifest.json``.
        aoi: SpaceNet AOI identifier (for example ``AOI_3_Paris``).
        block_size_m: Spatial split block size in metres.
        train_tiles: Number of tiles assigned to the train split.
        validation_tiles: Number of tiles assigned to the validation split.
        test_tiles: Number of tiles assigned to the held-out test split.
        manifest_path: Absolute path to the local ``manifest.json``.
    """

    dataset_name: str
    snapshot_id: str
    aoi: str
    block_size_m: float
    train_tiles: int
    validation_tiles: int
    test_tiles: int
    manifest_path: Path


@dataclass(frozen=True)
class StagedDataset:
    """Dataset reference ready for training and evaluation on a compute backend.

    Attributes:
        snapshot_id: Content hash of the prepared snapshot.
        dataset_name: Logical dataset identifier used on local disk or remote storage.
        local_manifest: Path to the local ``manifest.json``.
        execution_manifest: Manifest path used by the backend (local path or
            volume-relative POSIX path).
        backend: Backend that staged this dataset.
        uploaded: Whether data was transferred to remote storage during staging.
    """

    snapshot_id: str
    dataset_name: str
    local_manifest: Path
    execution_manifest: str
    backend: BackendType
    uploaded: bool


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed training run and its persisted artifacts.

    Attributes:
        run_id: Unique Canopy run directory name (``<UTC-timestamp>-<experiment>``).
        experiment_name: Experiment name from the versioned TOML config.
        snapshot_id: Content hash of the dataset snapshot used for training.
        git_revision: Git commit recorded in ``run.json``.
        best_epoch: Epoch selected by validation IoU (loss breaks ties).
        best_validation_iou: Foreground validation IoU at ``best_epoch``.
        local_run_dir: Local directory containing downloaded or local run artifacts.
        execution_run_path: Run directory path in the backend's execution storage.
        backend: Backend that executed training.
    """

    run_id: str
    experiment_name: str
    snapshot_id: str
    git_revision: str
    best_epoch: int
    best_validation_iou: float
    local_run_dir: Path
    execution_run_path: str
    backend: BackendType


@dataclass(frozen=True)
class EvaluationResult:
    """Metrics and artifact paths produced by evaluating a saved checkpoint.

    Attributes:
        split: Evaluated split (``validation`` or ``test``).
        snapshot_id: Content hash of the evaluated snapshot.
        iou: Micro-aggregated foreground IoU over observed pixels.
        dice: Micro-aggregated foreground Dice score over observed pixels.
        precision: Micro-aggregated foreground precision over observed pixels.
        recall: Micro-aggregated foreground recall over observed pixels.
        loss: Mean masked binary cross-entropy loss on the split.
        local_report_path: Local path to ``metrics.json``.
        execution_report_path: Report path in the backend's execution storage.
        gallery_pages: Ordered local paths to rendered prediction gallery pages.
        backend: Backend that executed evaluation.
    """

    split: EvaluationSplit
    snapshot_id: str
    iou: float
    dice: float
    precision: float
    recall: float
    loss: float
    local_report_path: Path
    execution_report_path: str
    gallery_pages: tuple[Path, ...]
    backend: BackendType


class ExecutionBackend(Protocol):
    """Provider-neutral compute contract composed by ``ComputeResource``."""

    def stage_dataset(
        self, local_manifest_path: Path, dataset_name: str
    ) -> StagedDataset:
        """Make a locally prepared snapshot available to the compute backend.

        Args:
            local_manifest_path: Local path to the prepared ``manifest.json``.
            dataset_name: Logical dataset name used to key remote storage.

        Returns:
            Staged dataset handle for downstream training and evaluation.
        """

    def train(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
    ) -> TrainingResult:
        """Train a model from a staged snapshot and versioned experiment config.

        Args:
            staged_dataset: Dataset handle returned by ``stage_dataset``.
            config_path: Path to a versioned experiment TOML file.
            run_id: Optional stable invocation ID for remote resume support.

        Returns:
            Summary of the completed run and local artifact location.
        """

    def evaluate(
        self,
        staged_dataset: StagedDataset,
        training_result: TrainingResult,
        *,
        split: EvaluationSplit,
        gallery_count: int = DEFAULT_GALLERY_COUNT,
        gallery_seed: int = DEFAULT_GALLERY_SEED,
    ) -> EvaluationResult:
        """Evaluate a trained run's best weights on one split without retraining.

        Args:
            staged_dataset: Dataset handle matching the training snapshot.
            training_result: Completed run produced by ``train``.
            split: ``validation`` during iteration or ``test`` once frozen.
            gallery_count: Maximum tiles to render in the prediction gallery.
            gallery_seed: Seed for deterministic foreground/empty gallery sampling.

        Returns:
            Evaluation metrics and local artifact paths.
        """


def read_training_result(
    local_run_dir: Path,
    *,
    execution_run_path: str,
    backend: BackendType,
) -> TrainingResult:
    """Build a typed ``TrainingResult`` from persisted Canopy run metadata.

    Args:
        local_run_dir: Local directory containing ``run.json`` and ``best_model.json``.
        execution_run_path: Run directory path in the backend's storage.
        backend: Backend that produced the run.

    Returns:
        Typed summary of the training run.
    """
    run_metadata = json.loads((local_run_dir / "run.json").read_text(encoding="utf-8"))
    best_metadata = json.loads(
        (local_run_dir / "best_model.json").read_text(encoding="utf-8")
    )
    return TrainingResult(
        run_id=str(run_metadata["run_id"]),
        experiment_name=str(run_metadata["experiment"]),
        snapshot_id=str(run_metadata["dataset_snapshot_id"]),
        git_revision=str(run_metadata["git_revision"]),
        best_epoch=int(best_metadata["epoch"]),
        best_validation_iou=float(best_metadata["validation"]["iou"]),
        local_run_dir=local_run_dir,
        execution_run_path=execution_run_path,
        backend=backend,
    )


def read_evaluation_result(
    local_report_path: Path,
    *,
    execution_report_path: str,
    split: EvaluationSplit,
    backend: BackendType,
) -> EvaluationResult:
    """Build a typed ``EvaluationResult`` from a saved ``metrics.json`` report.

    Args:
        local_report_path: Local path to the evaluation ``metrics.json``.
        execution_report_path: Report path in the backend's storage.
        split: Split that was evaluated.
        backend: Backend that produced the report.

    Returns:
        Typed summary of the evaluation metrics and gallery pages.
    """
    report = json.loads(local_report_path.read_text(encoding="utf-8"))
    metrics = report["metrics"]
    gallery_pages = tuple(
        sorted(local_report_path.parent.glob("prediction-gallery-preview-*.jpg"))
    )
    return EvaluationResult(
        split=split,
        snapshot_id=str(report["dataset_snapshot_id"]),
        iou=float(metrics["iou"]),
        dice=float(metrics["dice"]),
        precision=float(metrics["precision"]),
        recall=float(metrics["recall"]),
        loss=float(metrics["loss"]),
        local_report_path=local_report_path,
        execution_report_path=execution_report_path,
        gallery_pages=gallery_pages,
        backend=backend,
    )
