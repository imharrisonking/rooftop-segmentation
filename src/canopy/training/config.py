"""Loading and validation for versioned experiment configurations."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import NotRequired, TypedDict, cast

type NumericSetting = int | float | str


class ExperimentSettings(TypedDict):
    """Run name and random seed."""

    name: str
    seed: int | str


class ModelSettings(TypedDict):
    """Model architecture and width."""

    architecture: str
    base_channels: int | str


class DatasetSettings(TypedDict):
    """Training data loading and optional snapshot guard-band requirement."""

    image_scale: NumericSetting
    batch_size: int | str
    num_workers: int | str
    augment: NotRequired[bool]
    guard_band_m: NotRequired[NumericSetting]


class TrainingSettings(TypedDict):
    """Optimization, metrics, and checkpoint settings."""

    epochs: int | str
    optimizer: str
    loss: str
    learning_rate: NumericSetting
    weight_decay: NotRequired[NumericSetting]
    positive_weight: NumericSetting
    threshold: NumericSetting
    checkpoint_interval: int | str


class ExperimentConfig(TypedDict):
    """The versioned configuration shared by training and checkpoint evaluation."""

    schema_version: int
    experiment: ExperimentSettings
    model: ModelSettings
    dataset: DatasetSettings
    training: TrainingSettings


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load and validate a Canopy experiment configuration from TOML.

    Args:
        path: Versioned experiment configuration file.

    Returns:
        Parsed configuration with its model, dataset, and training settings.

    Raises:
        ValueError: If required sections or values are invalid.
        OSError: If the configuration file cannot be read.
        tomllib.TOMLDecodeError: If the file is not valid TOML.
    """
    with path.open("rb") as stream:
        config = cast(ExperimentConfig, tomllib.load(stream))
    validate_experiment_config(config)
    return config


def validate_experiment_config(config: ExperimentConfig) -> None:
    """Check required experiment settings and their supported ranges.

    Args:
        config: Parsed experiment settings.

    Raises:
        ValueError: If a required section, key, or value is invalid.
    """
    required = {"experiment", "model", "dataset", "training"}
    missing = required - config.keys()
    if missing:
        raise ValueError(
            f"Experiment config is missing sections: {', '.join(sorted(missing))}"
        )
    if config.get("schema_version") != 1:
        raise ValueError("Experiment config schema_version must be 1")

    experiment = config["experiment"]
    model = config["model"]
    dataset = config["dataset"]
    training = config["training"]
    if not experiment.get("name"):
        raise ValueError("experiment.name must be a non-empty string")
    if int(experiment.get("seed", 0)) < 0:
        raise ValueError("experiment.seed must be non-negative")
    if int(model.get("base_channels", 0)) < 1:
        raise ValueError("model.base_channels must be positive")
    if model.get("architecture") != "unet":
        raise ValueError("model.architecture must be 'unet'")
    if float(dataset.get("image_scale", 0)) <= 0:
        raise ValueError("dataset.image_scale must be positive")
    if "guard_band_m" in dataset and float(dataset["guard_band_m"]) < 0:
        raise ValueError("dataset.guard_band_m must be non-negative")
    if int(dataset.get("batch_size", 0)) < 1:
        raise ValueError("dataset.batch_size must be positive")
    if int(dataset.get("num_workers", -1)) < 0:
        raise ValueError("dataset.num_workers must be non-negative")
    if int(training.get("epochs", 0)) < 1:
        raise ValueError("training.epochs must be positive")
    if training.get("optimizer") != "adamw":
        raise ValueError("training.optimizer must be 'adamw'")
    if training.get("loss") != "weighted_bce_with_logits":
        raise ValueError("training.loss must be 'weighted_bce_with_logits'")
    if float(training.get("learning_rate", 0)) <= 0:
        raise ValueError("training.learning_rate must be positive")
    if float(training.get("positive_weight", 0)) <= 0:
        raise ValueError("training.positive_weight must be positive")
    if float(training.get("weight_decay", 0)) < 0:
        raise ValueError("training.weight_decay must be non-negative")
    if int(training.get("checkpoint_interval", 0)) < 1:
        raise ValueError("training.checkpoint_interval must be positive")
    threshold = float(training.get("threshold", -1))
    if not 0 <= threshold <= 1:
        raise ValueError("training.threshold must be between zero and one")


def validate_guard_band_matches_manifest(
    config: ExperimentConfig, manifest_path: Path
) -> None:
    """Ensure a configured preparation guard matches the selected snapshot.

    Args:
        config: Validated experiment configuration.
        manifest_path: Prepared snapshot manifest used for the run.

    Raises:
        ValueError: If the config and manifest use different guard distances,
            or if the manifest does not record its guard distance.
        OSError: If the manifest cannot be read.
    """
    expected = config["dataset"].get("guard_band_m")
    if expected is None:
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        actual = manifest["preparation"]["spatial_split"]["guard_band_m"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "Snapshot manifest is missing spatial_split.guard_band_m"
        ) from error
    if float(actual) != float(expected):
        raise ValueError(
            "Experiment config guard_band_m="
            f"{float(expected):g} differs from snapshot manifest guard_band_m="
            f"{float(actual):g}"
        )
