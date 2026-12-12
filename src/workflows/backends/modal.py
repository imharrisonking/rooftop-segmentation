"""Modal GPU implementation of the workflow execution backend."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from workflows.backends import (
    EvaluationResult,
    EvaluationSplit,
    StagedDataset,
    TrainingResult,
)
from workflows.backends.local import (
    read_evaluation_result,
    read_training_result,
)

logger = logging.getLogger(__name__)


class ModalBackend:
    """Stage snapshots to a Modal Volume, run GPU training/eval, and sync outputs."""

    def __init__(
        self,
        *,
        runs_dir: Path = Path("runs"),
        volume_name: str = "canopy-spacenet",
    ) -> None:
        self.runs_dir = runs_dir
        self.volume_name = volume_name

    def _modal_cli(self) -> str:
        """Locate the Modal CLI in the active environment."""
        executable = shutil.which("modal")
        if executable is None:
            raise RuntimeError(
                "Modal CLI is not installed; run `uv sync --locked --extra workflows`"
            )
        return executable

    def _read_remote_snapshot_id(self, remote_manifest_path: str) -> str | None:
        """Read ``snapshot_id`` from an existing manifest on the Modal Volume.

        Args:
            remote_manifest_path: Volume-relative POSIX path to ``manifest.json``.

        Returns:
            The remote ``snapshot_id``, or ``None`` if the manifest is absent.
        """
        modal = self._modal_cli()
        with tempfile.TemporaryDirectory(prefix="canopy-modal-manifest-") as tmp_dir:
            local_copy = Path(tmp_dir) / "manifest.json"
            result = subprocess.run(
                [
                    modal,
                    "volume",
                    "get",
                    "--force",
                    self.volume_name,
                    remote_manifest_path,
                    str(local_copy),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0 or not local_copy.is_file():
                return None
            payload = json.loads(local_copy.read_text(encoding="utf-8"))
            snapshot_id = payload.get("snapshot_id")
            return str(snapshot_id) if snapshot_id is not None else None

    def _upload_snapshot(self, local_snapshot_dir: Path, remote_dir: str) -> None:
        """Upload a local prepared snapshot directory into the Modal Volume."""
        modal = self._modal_cli()
        subprocess.run(
            [
                modal,
                "volume",
                "put",
                "--force",
                self.volume_name,
                str(local_snapshot_dir),
                f"/{remote_dir.lstrip('/')}",
            ],
            check=True,
        )

    def _download_from_volume(self, remote_path: str, local_dest: Path) -> None:
        """Download a file or directory from the Modal Volume into local disk."""
        modal = self._modal_cli()
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                modal,
                "volume",
                "get",
                "--force",
                self.volume_name,
                remote_path.lstrip("/"),
                str(local_dest),
            ],
            check=True,
        )

    def _invoke_train_remote(
        self,
        manifest_relative_path: str,
        config_name: str,
        run_id: str,
        source_revision: str,
    ) -> str:
        """Invoke the remote Modal training function inside an app session."""
        from workflows.backends.modal_app import app, train_remote

        with app.run():
            return str(
                train_remote.remote(
                    manifest_relative_path,
                    config_name,
                    run_id,
                    source_revision,
                )
            )

    def _invoke_evaluate_remote(
        self,
        manifest_relative_path: str,
        run_path_relative: str,
        split: EvaluationSplit,
        gallery_count: int,
        gallery_seed: int,
    ) -> str:
        """Invoke the remote Modal evaluation function inside an app session."""
        from workflows.backends.modal_app import app, evaluate_remote

        with app.run():
            return str(
                evaluate_remote.remote(
                    manifest_relative_path,
                    run_path_relative,
                    split,
                    gallery_count,
                    gallery_seed,
                )
            )

    def _git_revision(self) -> str:
        """Return the clean local Git commit hash required for Modal runs."""
        from workflows.backends.modal_app import _git_revision

        return _git_revision()

    def stage_dataset(
        self, local_manifest_path: Path, dataset_name: str
    ) -> StagedDataset:
        """Ensure the prepared snapshot is on the Modal Volume without redundant uploads.

        If ``datasets/<dataset_name>/manifest.json`` already exists on the Volume
        with the same ``snapshot_id``, upload is skipped.

        Args:
            local_manifest_path: Local path to ``manifest.json``.
            dataset_name: Logical dataset directory name under ``datasets/``.

        Returns:
            Staged dataset handle referencing the Volume manifest.
        """
        resolved_manifest = local_manifest_path.resolve(strict=True)
        local_snapshot_id = str(
            json.loads(resolved_manifest.read_text(encoding="utf-8"))["snapshot_id"]
        )
        remote_dir = f"datasets/{dataset_name}"
        remote_manifest = f"{remote_dir}/manifest.json"
        remote_snapshot_id = self._read_remote_snapshot_id(remote_manifest)
        if remote_snapshot_id == local_snapshot_id:
            logger.info(
                "Skipping Modal upload for %s; remote snapshot_id=%s already matches",
                dataset_name,
                local_snapshot_id[:12],
            )
            uploaded = False
        else:
            logger.info(
                "Uploading dataset %s (snapshot_id=%s) to Modal Volume %s",
                dataset_name,
                local_snapshot_id[:12],
                self.volume_name,
            )
            self._upload_snapshot(resolved_manifest.parent, remote_dir)
            uploaded = True

        return StagedDataset(
            snapshot_id=local_snapshot_id,
            dataset_name=dataset_name,
            local_manifest=resolved_manifest,
            execution_manifest=remote_manifest,
            backend="modal",
            uploaded=uploaded,
        )

    def train(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
    ) -> TrainingResult:
        """Run GPU training on Modal and download the resulting run folder into ``runs/``.

        Args:
            staged_dataset: Volume-staged dataset handle.
            config_path: Versioned experiment TOML path (its basename must exist
                in ``configs/experiments``).
            run_id: Optional stable Modal invocation ID for resuming.

        Returns:
            Summary of the completed run with local downloaded artifacts.
        """
        invocation_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        source_revision = self._git_revision()
        remote_run_path = self._invoke_train_remote(
            staged_dataset.execution_manifest,
            config_path.name,
            invocation_id,
            source_revision,
        )
        run_folder_name = PurePosixPath(remote_run_path).name
        local_run_dir = (self.runs_dir / run_folder_name).resolve()
        self._download_from_volume(remote_run_path, local_run_dir)
        return read_training_result(
            local_run_dir,
            execution_run_path=remote_run_path,
            backend="modal",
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
        """Evaluate on Modal and download the split report and gallery into ``runs/``.

        Args:
            staged_dataset: Volume-staged dataset handle.
            training_result: Completed Modal training run.
            split: ``validation`` or ``test``.
            gallery_count: Maximum tiles to include in the prediction gallery.
            gallery_seed: Seed for deterministic foreground/empty gallery sampling.

        Returns:
            Evaluation metrics and local downloaded artifact paths.
        """
        remote_report_path = self._invoke_evaluate_remote(
            staged_dataset.execution_manifest,
            training_result.execution_run_path,
            split,
            gallery_count,
            gallery_seed,
        )
        remote_eval_dir = str(PurePosixPath(remote_report_path).parent)
        local_eval_dir = training_result.local_run_dir / "evaluation" / split
        self._download_from_volume(remote_eval_dir, local_eval_dir)
        return read_evaluation_result(
            local_eval_dir / "metrics.json",
            execution_report_path=remote_report_path,
            split=split,
            backend="modal",
        )
