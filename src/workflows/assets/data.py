"""Data preparation and backend staging assets."""

from pathlib import Path

from dagster import AssetExecutionContext, MetadataValue, asset

from canopy.data.spacenet2 import DEFAULT_BLOCK_SIZE_M, prepare_spacenet2
from canopy.training.config import load_experiment_config
from workflows.backends import PreparedSnapshot, StagedDataset
from workflows.config import DatasetConfig, resolve_experiment_config_path
from workflows.resources import ComputeResource


@asset(group_name="data")
def spacenet2_snapshot(
    context: AssetExecutionContext,
    config: DatasetConfig,
) -> PreparedSnapshot:
    """Prepare a hashed SpaceNet 2 snapshot with spatial train/validation/test splits."""
    config_path = resolve_experiment_config_path(config.experiment_config)
    experiment_config = load_experiment_config(config_path)
    block_size_m = float(
        experiment_config["dataset"].get("block_size_m", DEFAULT_BLOCK_SIZE_M)
    )
    output_dir = (Path(config.prepared_dir) / config.dataset_name).resolve()
    manifest = prepare_spacenet2(
        images_dir=Path(config.images_dir),
        labels_dir=Path(config.labels_dir),
        output_dir=output_dir,
        aoi=config.aoi,
        block_size_m=block_size_m,
        validation_fraction=config.validation_fraction,
        test_fraction=config.test_fraction,
        seed=config.seed,
        max_tiles=config.max_tiles,
    )
    counts = {
        split: sum(sample["split"] == split for sample in manifest["samples"])
        for split in ("train", "validation", "test")
    }
    snapshot = PreparedSnapshot(
        dataset_name=config.dataset_name,
        snapshot_id=str(manifest["snapshot_id"]),
        aoi=str(manifest["aoi"]),
        block_size_m=block_size_m,
        train_tiles=counts["train"],
        validation_tiles=counts["validation"],
        test_tiles=counts["test"],
        manifest_path=output_dir / "manifest.json",
    )
    context.add_output_metadata(
        {
            "dataset_name": MetadataValue.text(snapshot.dataset_name),
            "snapshot_id": MetadataValue.text(snapshot.snapshot_id),
            "aoi": MetadataValue.text(snapshot.aoi),
            "block_size_m": MetadataValue.float(snapshot.block_size_m),
            "train_tiles": MetadataValue.int(snapshot.train_tiles),
            "validation_tiles": MetadataValue.int(snapshot.validation_tiles),
            "test_tiles": MetadataValue.int(snapshot.test_tiles),
            "manifest_path": MetadataValue.path(str(snapshot.manifest_path)),
        }
    )
    context.log.info(
        "Prepared SpaceNet 2 snapshot %s (%s): train=%d validation=%d test=%d",
        snapshot.dataset_name,
        snapshot.snapshot_id[:12],
        snapshot.train_tiles,
        snapshot.validation_tiles,
        snapshot.test_tiles,
    )
    return snapshot


@asset(group_name="data")
def staged_dataset(
    context: AssetExecutionContext,
    spacenet2_snapshot: PreparedSnapshot,
    compute: ComputeResource,
) -> StagedDataset:
    """Stage the prepared snapshot onto the configured execution backend."""
    staged = compute.stage_dataset(
        spacenet2_snapshot.manifest_path,
        spacenet2_snapshot.dataset_name,
    )
    context.add_output_metadata(
        {
            "dataset_name": MetadataValue.text(staged.dataset_name),
            "snapshot_id": MetadataValue.text(staged.snapshot_id),
            "backend": MetadataValue.text(staged.backend.value),
            "uploaded": MetadataValue.bool(staged.uploaded),
            "execution_manifest": MetadataValue.text(staged.execution_manifest),
        }
    )
    context.log.info(
        "Staged dataset %s on %s (uploaded=%s): %s",
        staged.dataset_name,
        staged.backend,
        staged.uploaded,
        staged.execution_manifest,
    )
    return staged
