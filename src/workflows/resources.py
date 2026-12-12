"""Dagster resource composing the configured Canopy execution backend."""

from pathlib import Path

from dagster import ConfigurableResource

from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from workflows.backends import (
    DEFAULT_BACKEND,
    DEFAULT_DEVICE,
    DEFAULT_RUNS_DIR,
    DEFAULT_VOLUME_NAME,
    BackendType,
    DeviceType,
    EvaluationResult,
    EvaluationSplit,
    ExecutionBackend,
    StagedDataset,
    TrainingResult,
)
from workflows.backends.local import LocalBackend


class ComputeResource(ConfigurableResource):
    """Configurable Dagster resource that delegates to an ``ExecutionBackend``.

    Attributes:
        backend: Execution target (``local`` or ``modal``).
        device: Local PyTorch device (``cpu``, ``mps``, or ``cuda``) when
            ``backend == BackendType.LOCAL``.
        runs_dir: Local parent directory for saved or downloaded run outputs.
        volume_name: Persistent Modal Volume name when
            ``backend == BackendType.MODAL``.
    """

    backend: BackendType = DEFAULT_BACKEND
    device: DeviceType = DEFAULT_DEVICE
    runs_dir: str = str(DEFAULT_RUNS_DIR)
    volume_name: str = DEFAULT_VOLUME_NAME

    def create_backend(self) -> ExecutionBackend:
        """Instantiate the configured execution backend."""
        if self.backend is BackendType.LOCAL:
            return LocalBackend(
                device=self.device,
                runs_dir=Path(self.runs_dir),
            )
        from workflows.backends.modal import ModalBackend

        return ModalBackend(
            runs_dir=Path(self.runs_dir),
            volume_name=self.volume_name,
        )

    def stage_dataset(
        self, local_manifest_path: Path, dataset_name: str
    ) -> StagedDataset:
        """Stage a locally prepared snapshot for the configured backend."""
        return self.create_backend().stage_dataset(local_manifest_path, dataset_name)

    def train(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
    ) -> TrainingResult:
        """Run training through the configured backend."""
        return self.create_backend().train(staged_dataset, config_path, run_id=run_id)

    def evaluate(
        self,
        staged_dataset: StagedDataset,
        training_result: TrainingResult,
        *,
        split: EvaluationSplit,
        gallery_count: int = DEFAULT_GALLERY_COUNT,
        gallery_seed: int = DEFAULT_GALLERY_SEED,
    ) -> EvaluationResult:
        """Evaluate a trained checkpoint through the configured backend."""
        return self.create_backend().evaluate(
            staged_dataset,
            training_result,
            split=split,
            gallery_count=gallery_count,
            gallery_seed=gallery_seed,
        )
