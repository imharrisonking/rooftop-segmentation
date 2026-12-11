"""Loading and validation for versioned experiment configurations."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import NotRequired, TypedDict, cast


class ExperimentSettings(TypedDict):
    """Run name and random seed."""

    name: str
    seed: int


class ModelSettings(TypedDict):
    """Model architecture and width."""

    architecture: str
    base_channels: int


class DatasetSettings(TypedDict):
    """Training data loading and optional spatial-split requirements."""

    image_scale: float
    batch_size: int
    num_workers: int
    augment: NotRequired[bool]
    block_size_m: NotRequired[float]
    guard_band_m: NotRequired[float]


class TrainingSettings(TypedDict):
    """Optimization, metrics, and checkpoint settings."""

    epochs: int
    optimizer: str
    loss: str
    learning_rate: float
    weight_decay: NotRequired[float]
    positive_weight: float
    threshold: float
    checkpoint_interval: int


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
        TypeError: If a setting has an unsupported TOML value type.
        OSError: If the configuration file cannot be read.
        tomllib.TOMLDecodeError: If the file is not valid TOML.
    """
    with path.open("rb") as stream:
        raw_config: object = tomllib.load(stream)
    config = _normalize_experiment_config(raw_config)
    validate_experiment_config(config)
    return config


def _normalize_experiment_config(raw_config: object) -> ExperimentConfig:
    """Validate TOML value types and normalize numeric settings."""
    config = _require_mapping(raw_config, "experiment config")
    required = {"experiment", "model", "dataset", "training"}
    missing = required - config.keys()
    if missing:
        raise ValueError(
            f"Experiment config is missing sections: {', '.join(sorted(missing))}"
        )

    experiment = _require_mapping(config["experiment"], "experiment")
    model = _require_mapping(config["model"], "model")
    dataset = _require_mapping(config["dataset"], "dataset")
    training = _require_mapping(config["training"], "training")

    config["schema_version"] = _require_integer(
        config.get("schema_version"), "schema_version"
    )
    experiment["name"] = _require_string(experiment.get("name"), "experiment.name")
    experiment["seed"] = _require_integer(experiment.get("seed"), "experiment.seed")
    model["architecture"] = _require_string(
        model.get("architecture"), "model.architecture"
    )
    model["base_channels"] = _require_integer(
        model.get("base_channels"), "model.base_channels"
    )
    dataset["image_scale"] = _require_float(
        dataset.get("image_scale"), "dataset.image_scale"
    )
    dataset["batch_size"] = _require_integer(
        dataset.get("batch_size"), "dataset.batch_size"
    )
    dataset["num_workers"] = _require_integer(
        dataset.get("num_workers"), "dataset.num_workers"
    )
    if "augment" in dataset and not isinstance(dataset["augment"], bool):
        raise TypeError("dataset.augment must be a boolean")
    if "block_size_m" in dataset:
        dataset["block_size_m"] = _require_float(
            dataset["block_size_m"], "dataset.block_size_m"
        )
    if "guard_band_m" in dataset:
        dataset["guard_band_m"] = _require_float(
            dataset["guard_band_m"], "dataset.guard_band_m"
        )

    training["epochs"] = _require_integer(training.get("epochs"), "training.epochs")
    training["optimizer"] = _require_string(
        training.get("optimizer"), "training.optimizer"
    )
    training["loss"] = _require_string(training.get("loss"), "training.loss")
    training["learning_rate"] = _require_float(
        training.get("learning_rate"), "training.learning_rate"
    )
    if "weight_decay" in training:
        training["weight_decay"] = _require_float(
            training["weight_decay"], "training.weight_decay"
        )
    training["positive_weight"] = _require_float(
        training.get("positive_weight"), "training.positive_weight"
    )
    training["threshold"] = _require_float(
        training.get("threshold"), "training.threshold"
    )
    training["checkpoint_interval"] = _require_integer(
        training.get("checkpoint_interval"), "training.checkpoint_interval"
    )

    config.update(
        experiment=experiment,
        model=model,
        dataset=dataset,
        training=training,
    )
    return cast(ExperimentConfig, config)


def _require_mapping(value: object, name: str) -> dict[str, object]:
    """Narrow an external TOML table to a string-keyed mapping."""
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be a TOML table with string keys")
    return cast(dict[str, object], value)


def _require_string(value: object, name: str) -> str:
    """Return a string TOML value or describe the expected type."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _require_integer(value: object, name: str) -> int:
    """Return an integer TOML value without accepting booleans or strings."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _require_float(value: object, name: str) -> float:
    """Normalize an integer or float TOML value to a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    return float(value)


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
    if experiment["seed"] < 0:
        raise ValueError("experiment.seed must be non-negative")
    if model["base_channels"] < 1:
        raise ValueError("model.base_channels must be positive")
    if model.get("architecture") != "unet":
        raise ValueError("model.architecture must be 'unet'")
    if dataset["image_scale"] <= 0:
        raise ValueError("dataset.image_scale must be positive")
    if "block_size_m" in dataset and dataset["block_size_m"] <= 0:
        raise ValueError("dataset.block_size_m must be positive")
    if dataset.get("guard_band_m", 0.0) < 0:
        raise ValueError("dataset.guard_band_m must be non-negative")
    if dataset["batch_size"] < 1:
        raise ValueError("dataset.batch_size must be positive")
    if dataset["num_workers"] < 0:
        raise ValueError("dataset.num_workers must be non-negative")
    if training["epochs"] < 1:
        raise ValueError("training.epochs must be positive")
    if training.get("optimizer") != "adamw":
        raise ValueError("training.optimizer must be 'adamw'")
    if training.get("loss") != "weighted_bce_with_logits":
        raise ValueError("training.loss must be 'weighted_bce_with_logits'")
    if training["learning_rate"] <= 0:
        raise ValueError("training.learning_rate must be positive")
    if training["positive_weight"] <= 0:
        raise ValueError("training.positive_weight must be positive")
    if training.get("weight_decay", 0.0) < 0:
        raise ValueError("training.weight_decay must be non-negative")
    if training["checkpoint_interval"] < 1:
        raise ValueError("training.checkpoint_interval must be positive")
    threshold = training["threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError("training.threshold must be between zero and one")


def validate_guard_band_matches_manifest(
    config: ExperimentConfig, manifest_path: Path
) -> None:
    """Ensure configured spatial-split settings match the selected snapshot.

    Args:
        config: Validated experiment configuration.
        manifest_path: Prepared snapshot manifest used for the run.

    Raises:
        ValueError: If the config and manifest use different guard distances
            or block sizes, or if the manifest does not record them.
        OSError: If the manifest cannot be read.
    """
    expected_guard = config["dataset"].get("guard_band_m")
    expected_block = config["dataset"].get("block_size_m")
    if expected_guard is None and expected_block is None:
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if expected_guard is not None:
        try:
            actual_guard = manifest["preparation"]["spatial_split"]["guard_band_m"]
        except (KeyError, TypeError) as error:
            raise ValueError(
                "Snapshot manifest is missing spatial_split.guard_band_m"
            ) from error
        if float(actual_guard) != float(expected_guard):
            raise ValueError(
                "Experiment config guard_band_m="
                f"{float(expected_guard):g} differs from snapshot manifest "
                f"guard_band_m={float(actual_guard):g}"
            )
    if expected_block is not None:
        try:
            actual_block = manifest["preparation"]["spatial_split"]["block_size_m"]
        except (KeyError, TypeError) as error:
            raise ValueError(
                "Snapshot manifest is missing spatial_split.block_size_m"
            ) from error
        if float(actual_block) != float(expected_block):
            raise ValueError(
                "Experiment config block_size_m="
                f"{float(expected_block):g} differs from snapshot manifest "
                f"block_size_m={float(actual_block):g}"
            )
