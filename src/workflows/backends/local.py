"""Local CPU/MPS/CUDA implementation of the workflow execution backend."""

from __future__ import annotations

import json
from pathlib import Path

from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from workflows.backends import (
    DEFAULT_DEVICE,
    DEFAULT_RUNS_DIR,
    BackendType,
    DeviceType,
    EvaluationResult,
    EvaluationSplit,
    StagedDataset,
    TrainingResult,
    read_evaluation_result,
    read_training_result,
)


class LocalBackend:
    """Execute Canopy training and evaluation directly on the local machine."""

    def __init__(
        self,
        *,
        device: DeviceType = DEFAULT_DEVICE,
        runs_dir: Path = DEFAULT_RUNS_DIR,
    ) -> None:
        self.device = device
        self.runs_dir = runs_dir

    def stage_dataset(
        self, local_manifest_path: Path, dataset_name: str
    ) -> StagedDataset:
        """Validate a local snapshot manifest without copying files.

        Args:
            local_manifest_path: Local path to ``manifest.json``.
            dataset_name: Logical dataset identifier.

        Returns:
            Staged dataset handle pointing to the local manifest.
        """
        resolved_manifest = local_manifest_path.resolve(strict=True)
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        return StagedDataset(
            snapshot_id=str(manifest["snapshot_id"]),
            dataset_name=dataset_name,
            local_manifest=resolved_manifest,
            execution_manifest=str(resolved_manifest),
            backend=BackendType.LOCAL,
            uploaded=False,
        )

    def train(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
    ) -> TrainingResult:
        """Train through Canopy's provider-neutral ``train_model`` engine.

        Args:
            staged_dataset: Local staged dataset handle.
            config_path: Path to the versioned experiment TOML.
            run_id: Unused for local runs; Canopy creates a timestamped run folder.

        Returns:
            Summary of the completed local run.
        """
        del run_id
        from canopy.training.engine import train_model

        run_dir = train_model(
            manifest_path=staged_dataset.local_manifest,
            config_path=config_path,
            device_name=self.device,
            runs_dir=self.runs_dir,
        )
        return read_training_result(
            run_dir,
            execution_run_path=str(run_dir),
            backend=BackendType.LOCAL,
        )

    def evaluate(
        self,
        staged_dataset: StagedDataset,
        training_result: TrainingResult,
        *,
        split: EvaluationSplit,
        gallery_count: int = DEFAULT_GALLERY_COUNT,
        gallery_seed: int = DEFAULT_GALLERY_SEED,
    ) -> EvaluationResult:
        """Evaluate saved best weights locally and write metrics plus gallery.

        Args:
            staged_dataset: Local staged dataset handle.
            training_result: Completed training run.
            split: ``validation`` or ``test``.
            gallery_count: Maximum tiles to render in the prediction gallery.
            gallery_seed: Seed for deterministic foreground/empty gallery sampling.

        Returns:
            Evaluation metrics and local artifact paths.
        """
        from canopy.evaluation.runner import evaluate_checkpoint
        from canopy.training.engine import resolve_device
        from canopy.visualisation.training import render_prediction_gallery

        output_dir = training_result.local_run_dir / "evaluation" / split
        output_dir.mkdir(parents=True, exist_ok=True)
        report, examples = evaluate_checkpoint(
            staged_dataset.local_manifest,
            training_result.local_run_dir / "best_model.pt",
            device=resolve_device(self.device),
            split=split,
            gallery_count=gallery_count,
            gallery_seed=gallery_seed,
        )
        report_path = output_dir / "metrics.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        render_prediction_gallery(examples, output_dir, split=split)
        return read_evaluation_result(
            report_path,
            execution_report_path=str(report_path),
            split=split,
            backend=BackendType.LOCAL,
        )
