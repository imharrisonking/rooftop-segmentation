"""CPU smoke and resume coverage for the SpaceNet 2 training workflow."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from canopy.evaluation.metrics import BinaryCounts
from canopy.models.unet import UNet
from canopy.training import engine
from canopy.training.config import (
    load_experiment_config,
    validate_spatial_split_matches_manifest,
)
from canopy.training.losses import masked_binary_cross_entropy_sum


def _prepare_smoke_snapshot(tmp_path: Path) -> Path:
    """Prepare the committed real SpaceNet subset for a training test.

    Args:
        tmp_path: Pytest-owned directory for extracted and prepared data.

    Returns:
        Path to the prepared snapshot manifest.
    """
    fixture_root = Path(__file__).parent / "fixtures" / "spacenet2" / "paris-tiny"
    source_root = tmp_path / "source"
    source_root.mkdir()
    with ZipFile(fixture_root / "smoke-data.zip") as archive:
        root = source_root.resolve()
        for member in archive.infolist():
            assert (source_root / member.filename).resolve().is_relative_to(root)
        archive.extractall(source_root)

    output_dir = tmp_path / "prepared"
    executable = shutil.which("canopy")
    assert executable is not None, (
        "Install Canopy before running the training smoke test"
    )
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    subprocess.run(
        [
            executable,
            "prepare-spacenet2",
            "--config",
            str(config_path),
            "--images-dir",
            str(source_root / "PS-RGB"),
            "--labels-dir",
            str(source_root / "geojson_buildings"),
            "--output-dir",
            str(output_dir),
            "--aoi",
            "AOI_3_Paris",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return output_dir / "manifest.json"


@pytest.mark.integration
def test_cpu_training_and_separate_validation_cli(tmp_path: Path) -> None:
    """Train one smoke epoch, reload best weights, and save validation evidence."""
    manifest_path = _prepare_smoke_snapshot(tmp_path)
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    executable = shutil.which("canopy")
    assert executable is not None
    train_result = subprocess.run(
        [
            executable,
            "train",
            "--manifest",
            str(manifest_path),
            "--config",
            str(config_path),
            "--device",
            "cpu",
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Starting training setup" in train_result.stderr
    assert "Dataset ready" in train_result.stderr
    assert "Epoch 1/1 started" in train_result.stderr
    assert "Epoch 1/1 complete" in train_result.stderr
    assert "Saved resume checkpoint" in train_result.stderr
    run_dir = Path(
        next(
            line.removeprefix("Training run: ")
            for line in train_result.stdout.splitlines()
            if line.startswith("Training run: ")
        )
    )
    assert re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z-spacenet2-unet-smoke", run_dir.name)
    assert (run_dir / "best_model.pt").is_file()
    assert (run_dir / "best_model.json").is_file()
    assert (run_dir / "latest_checkpoint.pt").is_file()
    assert (run_dir / "training-curves.png").is_file()
    metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert metadata["dataset_snapshot_id"]
    assert metadata["input_resolution"] == [650, 650]
    assert metadata["device"] == "cpu"
    assert metadata["seed"] == 42
    assert metadata["optimizer"] == "adamw"
    assert metadata["loss"] == "weighted_bce_with_logits"
    assert metadata["environment"]["pytorch"] == torch.__version__

    evaluation_dir = tmp_path / "validation"
    evaluation_result = subprocess.run(
        [
            executable,
            "evaluate",
            "--manifest",
            str(manifest_path),
            "--checkpoint",
            str(run_dir / "best_model.pt"),
            "--device",
            "cpu",
            "--split",
            "validation",
            "--output-dir",
            str(evaluation_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Starting checkpoint evaluation" in evaluation_result.stderr
    assert "Evaluation complete" in evaluation_result.stderr
    report = json.loads((evaluation_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report["split"] == "validation"
    assert report["best_epoch"] == 1
    assert (
        report["aggregation"] == "micro over all observed pixels in the selected split"
    )
    assert {"iou", "precision", "recall", "dice"} <= report["metrics"].keys()
    gallery = report["gallery"]
    assert gallery["seed"] == 42
    assert gallery["strategy"] == "seeded_foreground_empty_reservoir"
    assert gallery["foreground_tile_count"] + gallery["empty_tile_count"] == len(
        gallery["selected_tile_ids"]
    )
    assert not (evaluation_dir / "prediction-gallery.png").exists()
    assert (evaluation_dir / "prediction-gallery-preview-01.jpg").is_file()

    test_dir = tmp_path / "test"
    subprocess.run(
        [
            executable,
            "evaluate",
            "--manifest",
            str(manifest_path),
            "--checkpoint",
            str(run_dir / "best_model.pt"),
            "--device",
            "cpu",
            "--split",
            "test",
            "--output-dir",
            str(test_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    test_report = json.loads((test_dir / "metrics.json").read_text(encoding="utf-8"))
    assert test_report["split"] == "test"
    assert test_report["dataset_snapshot_id"] == report["dataset_snapshot_id"]
    assert (test_dir / "prediction-gallery-preview-01.jpg").is_file()


@pytest.mark.integration
def test_training_resumes_from_latest_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume a real-data run after a simulated interruption between epochs."""
    manifest_path = _prepare_smoke_snapshot(tmp_path)
    source_config = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    config_path = tmp_path / "two-epoch-smoke.toml"
    config_path.write_text(
        source_config.read_text(encoding="utf-8").replace("epochs = 1", "epochs = 2"),
        encoding="utf-8",
    )
    original_train_epoch = engine._train_epoch
    calls = 0

    def interrupt_before_second_epoch(
        *args: object, **kwargs: object
    ) -> dict[str, float | int]:
        """Simulate a stop after the first epoch has been checkpointed."""
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return original_train_epoch(*args, **kwargs)

    monkeypatch.setattr(engine, "_train_epoch", interrupt_before_second_epoch)
    runs_dir = tmp_path / "runs"
    checkpoint_paths: list[Path] = []
    with pytest.raises(RuntimeError, match="simulated interruption"):
        engine.train_model(
            manifest_path,
            config_path,
            device_name="cpu",
            runs_dir=runs_dir,
            checkpoint_callback=checkpoint_paths.append,
        )

    run_dirs = list(runs_dir.iterdir())
    assert len(run_dirs) == 1
    checkpoint_path = run_dirs[0] / "latest_checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert checkpoint_paths == [checkpoint_path]

    monkeypatch.setattr(engine, "_train_epoch", original_train_epoch)
    resumed_dir = engine.train_model(
        manifest_path,
        config_path,
        device_name="cpu",
        runs_dir=runs_dir,
        resume_checkpoint=checkpoint_path,
        checkpoint_callback=checkpoint_paths.append,
    )
    history = [
        json.loads(line)
        for line in (resumed_dir / "history.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["epoch"] for record in history] == [1, 2]
    assert checkpoint_paths == [checkpoint_path, checkpoint_path]
    assert (resumed_dir / "best_model.pt").is_file()


def test_unet_preserves_odd_input_resolution() -> None:
    """Verify feature upsampling returns logits on the original pixel grid."""
    model = UNet(base_channels=2)
    with torch.inference_mode():
        logits = model(torch.zeros((1, 3, 33, 35)))
    assert logits.shape == (1, 1, 33, 35)


def test_unavailable_cuda_request_does_not_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report an unavailable requested accelerator instead of using CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(engine.TrainingError, match="CUDA is unavailable"):
        engine.resolve_device("cuda")


def test_cuda_peak_memory_is_logged_in_gib(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Report allocator peak memory without requiring a physical CUDA device."""
    device = SimpleNamespace(type="cuda")
    calls: list[str] = []
    monkeypatch.setattr(engine.torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(
        engine.torch.cuda,
        "reset_peak_memory_stats",
        lambda _: calls.append("reset"),
    )
    monkeypatch.setattr(
        engine.torch.cuda,
        "max_memory_allocated",
        lambda _: 2 * 1024**3,
    )
    monkeypatch.setattr(
        engine.torch.cuda,
        "max_memory_reserved",
        lambda _: 3 * 1024**3,
    )

    with caplog.at_level(logging.INFO, logger=engine.__name__):
        engine._reset_peak_cuda_memory(device)
        engine._log_peak_cuda_memory(device)

    assert calls == ["reset"]
    assert "allocated=2.00 GiB reserved=3.00 GiB" in caplog.text


@pytest.mark.parametrize(
    ("config_name", "epochs"),
    (("spacenet2-unet-pilot-128.toml", 5), ("spacenet2-unet-pilot-256.toml", 10)),
)
def test_pilot_config_only_shortens_the_baseline_run(
    config_name: str, epochs: int
) -> None:
    """Keep pilot model/data settings aligned with baseline while shortening it."""
    config_dir = Path(__file__).parents[1] / "configs" / "experiments"
    baseline = load_experiment_config(config_dir / "spacenet2-unet-baseline.toml")
    pilot = load_experiment_config(config_dir / config_name)

    assert pilot["model"] == baseline["model"]
    assert pilot["dataset"] == baseline["dataset"]
    assert pilot["experiment"]["seed"] == baseline["experiment"]["seed"]
    assert (
        pilot["training"] | {"epochs": baseline["training"]["epochs"]}
        == baseline["training"]
    )
    assert pilot["training"]["epochs"] == epochs


def test_config_loader_normalizes_numbers_and_rejects_numeric_strings(
    tmp_path: Path,
) -> None:
    """Expose one numeric type to callers and reject stringly typed settings."""
    source = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-baseline.toml"
    ).read_text(encoding="utf-8")
    integer_numbers = source.replace("image_scale = 2047.0", "image_scale = 2047")
    integer_numbers = integer_numbers.replace(
        "positive_weight = 10.0", "positive_weight = 10"
    )
    integer_path = tmp_path / "integer-numbers.toml"
    integer_path.write_text(integer_numbers, encoding="utf-8")

    config = load_experiment_config(integer_path)
    assert type(config["dataset"]["image_scale"]) is float
    assert type(config["training"]["positive_weight"]) is float
    assert type(config["dataset"]["batch_size"]) is int

    string_path = tmp_path / "string-number.toml"
    string_path.write_text(
        integer_numbers.replace("image_scale = 2047", 'image_scale = "2047"'),
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="dataset.image_scale must be a number"):
        load_experiment_config(string_path)


def test_block_size_config_must_match_prepared_snapshot(tmp_path: Path) -> None:
    """Prevent training/evaluation configs from silently mislabeling splits."""
    config_dir = Path(__file__).parents[1] / "configs" / "experiments"
    config = load_experiment_config(config_dir / "spacenet2-unet-pilot-128.toml")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"preparation": {"spatial_split": {"block_size_m": 5000.0}}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="differs from snapshot manifest"):
        validate_spatial_split_matches_manifest(config, manifest_path)


def test_empty_foreground_metrics_are_defined() -> None:
    """Treat a correctly predicted all-background split as a perfect score."""
    counts = BinaryCounts()
    logits = torch.full((1, 1, 4, 4), -10.0)
    target = torch.zeros_like(logits)
    valid = torch.ones_like(logits)
    counts.update(logits, target, valid, threshold=0.5)
    metrics = counts.as_metrics()
    assert metrics["iou"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["dice"] == 1.0


def test_masked_loss_ignores_nodata_pixels() -> None:
    """Changing predictions at invalid pixels must not change the loss."""
    valid = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    first_logits = torch.tensor([[[[0.5, -12.0], [-0.5, 15.0]]]])
    second_logits = torch.tensor([[[[0.5, 40.0], [-0.5, -35.0]]]])
    first_loss, first_count = masked_binary_cross_entropy_sum(
        first_logits, target, valid, positive_weight=10.0
    )
    second_loss, second_count = masked_binary_cross_entropy_sum(
        second_logits, target, valid, positive_weight=10.0
    )
    assert first_count == second_count == 2
    assert torch.equal(first_loss, second_loss)


def test_s3_sync_is_opt_in_and_scoped_to_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use AWS CLI only for an explicit S3 URI and avoid deletion semantics."""
    run_dir = tmp_path / "run-123"
    run_dir.mkdir()
    monkeypatch.setattr(engine.shutil, "which", lambda _: None)
    with pytest.raises(engine.TrainingError, match="requires the AWS CLI"):
        engine.sync_directory_to_s3(run_dir, "s3://private-bucket/canopy/run-123")

    commands: list[list[str]] = []

    def fake_run(command: list[str], **_: object) -> SimpleNamespace:
        """Record the AWS CLI command without contacting a remote service."""
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(engine.shutil, "which", lambda _: "/usr/bin/aws")
    monkeypatch.setattr(engine.subprocess, "run", fake_run)
    engine.sync_directory_to_s3(run_dir, "s3://private-bucket/canopy/runs/run-123")
    assert commands == [
        [
            "/usr/bin/aws",
            "s3",
            "sync",
            str(run_dir),
            "s3://private-bucket/canopy/runs/run-123",
            "--no-progress",
        ]
    ]
