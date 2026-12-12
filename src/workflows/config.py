"""Typed Dagster configuration schemas for Canopy workflows."""

from pathlib import Path

from dagster import Config

from canopy.data.spacenet2 import (
    DEFAULT_SEED,
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
)
from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "configs" / "experiments"


def resolve_experiment_config_path(config_ref: str) -> Path:
    """Resolve an experiment config filename or path to an existing TOML file.

    Accepts either a bare filename inside ``configs/experiments/`` (for example
    ``spacenet2-unet-baseline.toml``) or an explicit relative/absolute path.

    Args:
        config_ref: Experiment TOML filename or filesystem path.

    Returns:
        Resolved path to the experiment configuration file.

    Raises:
        FileNotFoundError: If the referenced TOML file does not exist.
    """
    candidate = Path(config_ref)
    if candidate.is_file():
        return candidate.resolve(strict=True)
    in_experiments = DEFAULT_EXPERIMENTS_DIR / config_ref
    if in_experiments.is_file():
        return in_experiments.resolve(strict=True)
    raise FileNotFoundError(
        f"Experiment config not found: {config_ref!r} "
        f"(checked direct path and {DEFAULT_EXPERIMENTS_DIR})"
    )


DEFAULT_DATASET_NAME = "paris-full-1km"
DEFAULT_AOI = "AOI_3_Paris"
DEFAULT_PREPARED_DIR = "data/spacenet/prepared"
DEFAULT_EXPERIMENT_CONFIG = "spacenet2-unet-baseline.toml"


class DatasetConfig(Config):
    """Inputs for preparing a versioned SpaceNet 2 snapshot."""

    dataset_name: str = DEFAULT_DATASET_NAME
    aoi: str = DEFAULT_AOI
    images_dir: str
    labels_dir: str
    prepared_dir: str = DEFAULT_PREPARED_DIR
    experiment_config: str = DEFAULT_EXPERIMENT_CONFIG
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION
    test_fraction: float = DEFAULT_TEST_FRACTION
    seed: int = DEFAULT_SEED
    max_tiles: int | None = None


class TrainingConfig(Config):
    """Experiment recipe and optional stable run ID for training."""

    experiment_config: str = DEFAULT_EXPERIMENT_CONFIG
    run_id: str | None = None


class EvaluationConfig(Config):
    """Prediction gallery sampling settings for evaluation."""

    gallery_count: int = DEFAULT_GALLERY_COUNT
    gallery_seed: int = DEFAULT_GALLERY_SEED
