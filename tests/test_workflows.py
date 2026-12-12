"""Offline unit and CPU integration tests for Canopy's Dagster workflows."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from dagster import DagsterInstance, FilesystemIOManager

from workflows import defs
from workflows.backends import BackendType, DeviceType, EvaluationSplit, StagedDataset
from workflows.backends.modal import ModalBackend
from workflows.resources import ComputeResource

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _extract_smoke_fixture(tmp_path: Path) -> Path:
    """Extract the committed 4-tile real SpaceNet smoke fixture into ``tmp_path``."""
    archive_path = (
        Path(__file__).parent
        / "fixtures"
        / "spacenet2"
        / "paris-tiny"
        / "smoke-data.zip"
    )
    source_root = tmp_path / "source"
    source_root.mkdir()
    with ZipFile(archive_path) as archive:
        resolved_root = source_root.resolve()
        for member in archive.infolist():
            assert (
                (source_root / member.filename).resolve().is_relative_to(resolved_root)
            )
        archive.extractall(source_root)
    return source_root


def test_core_package_has_no_orchestrator_or_modal_imports() -> None:
    """Ensure ``src/canopy`` never imports Dagster, Modal, or workflow code."""
    forbidden = {"dagster", "modal", "workflows"}
    core_root = PROJECT_ROOT / "src" / "canopy"
    for path in sorted(core_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level = alias.name.split(".", 1)[0]
                    assert top_level not in forbidden, (
                        f"{path} imports forbidden package {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level = node.module.split(".", 1)[0]
                assert top_level not in forbidden, (
                    f"{path} imports from forbidden package {node.module!r}"
                )


def test_workflow_jobs_isolate_held_out_test_evaluation() -> None:
    """Verify iterative job excludes test split and test job is manual-only."""
    train_job = defs.resolve_job_def("train_and_validate_job")
    test_job = defs.resolve_job_def("evaluate_test_job")

    assert set(train_job.graph.node_names()) == {
        "spacenet2_snapshot",
        "staged_dataset",
        "trained_model",
        "validation_evaluation",
    }
    assert "test_evaluation" not in train_job.graph.node_names()
    assert set(test_job.graph.node_names()) == {"test_evaluation"}
    assert list(defs.schedules or ()) == []
    assert list(defs.sensors or ()) == []


@pytest.mark.integration
def test_train_and_validate_then_manual_test_job_offline_cpu(tmp_path: Path) -> None:
    """Run the full Dagster asset graph offline on CPU using the 4-tile smoke fixture."""
    source_root = _extract_smoke_fixture(tmp_path)
    prepared_dir = tmp_path / "prepared"
    runs_dir = tmp_path / "runs"
    io_dir = tmp_path / "dagster-io"

    train_job = defs.resolve_job_def("train_and_validate_job")
    test_job = defs.resolve_job_def("evaluate_test_job")

    compute_resource = ComputeResource(
        backend=BackendType.LOCAL,
        device=DeviceType.CPU,
        runs_dir=str(runs_dir),
    )
    io_manager = FilesystemIOManager(base_dir=str(io_dir))

    with DagsterInstance.ephemeral() as instance:
        train_result = train_job.execute_in_process(
            instance=instance,
            resources={"compute": compute_resource, "io_manager": io_manager},
            run_config={
                "ops": {
                    "spacenet2_snapshot": {
                        "config": {
                            "dataset_name": "paris-tiny-smoke",
                            "aoi": "AOI_3_Paris",
                            "images_dir": str(source_root / "PS-RGB"),
                            "labels_dir": str(source_root / "geojson_buildings"),
                            "prepared_dir": str(prepared_dir),
                            "experiment_config": "spacenet2-unet-smoke.toml",
                        }
                    },
                    "trained_model": {
                        "config": {
                            "experiment_config": "spacenet2-unet-smoke.toml",
                        }
                    },
                    "validation_evaluation": {
                        "config": {
                            "gallery_count": 4,
                            "gallery_seed": 42,
                        }
                    },
                }
            },
        )
        assert train_result.success

        run_dirs = list(runs_dir.iterdir())
        assert len(run_dirs) == 1
        run_dir = run_dirs[0]
        assert (run_dir / "best_model.pt").is_file()
        assert (run_dir / "evaluation" / "validation" / "metrics.json").is_file()
        assert (
            run_dir / "evaluation" / "validation" / "prediction-gallery-preview-01.jpg"
        ).is_file()
        assert not (run_dir / "evaluation" / "test").exists()

        test_result = test_job.execute_in_process(
            instance=instance,
            resources={"compute": compute_resource, "io_manager": io_manager},
            run_config={
                "ops": {
                    "test_evaluation": {
                        "config": {
                            "gallery_count": 4,
                            "gallery_seed": 42,
                        }
                    }
                }
            },
        )
        assert test_result.success

        test_report_path = run_dir / "evaluation" / "test" / "metrics.json"
        assert test_report_path.is_file()
        test_report = json.loads(test_report_path.read_text(encoding="utf-8"))
        assert test_report["split"] == "test"
        assert (
            run_dir / "evaluation" / "test" / "prediction-gallery-preview-01.jpg"
        ).is_file()


def test_modal_backend_skips_redundant_upload_when_snapshot_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not re-upload dataset files if the Modal Volume already has the snapshot."""
    snapshot_dir = tmp_path / "paris-full-1km"
    snapshot_dir.mkdir()
    manifest_path = snapshot_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"snapshot_id": "abc123def456"}), encoding="utf-8"
    )

    backend = ModalBackend(runs_dir=tmp_path / "runs", volume_name="canopy-spacenet")
    uploads: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        backend,
        "_read_remote_snapshot_id",
        lambda remote_path: "abc123def456",
    )
    monkeypatch.setattr(
        backend,
        "_upload_snapshot",
        lambda local_dir, remote_dir: uploads.append((local_dir, remote_dir)),
    )

    staged = backend.stage_dataset(manifest_path, "paris-full-1km")
    assert staged.uploaded is False
    assert staged.execution_manifest == "datasets/paris-full-1km/manifest.json"
    assert uploads == []


def test_modal_backend_uploads_and_downloads_train_and_eval_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upload mismatched snapshots and download remote train/eval outputs locally."""
    snapshot_dir = tmp_path / "paris-full-1km"
    snapshot_dir.mkdir()
    manifest_path = snapshot_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"snapshot_id": "snap-new-001"}), encoding="utf-8"
    )
    config_path = PROJECT_ROOT / "configs" / "experiments" / "spacenet2-unet-smoke.toml"

    backend = ModalBackend(runs_dir=tmp_path / "runs", volume_name="canopy-spacenet")
    uploads: list[tuple[Path, str]] = []
    downloads: list[tuple[str, Path]] = []

    monkeypatch.setattr(backend, "_read_remote_snapshot_id", lambda _: None)
    monkeypatch.setattr(
        backend,
        "_upload_snapshot",
        lambda local_dir, remote_dir: uploads.append((local_dir, remote_dir)),
    )
    monkeypatch.setattr(backend, "_git_revision", lambda: "deadbeef1234")
    monkeypatch.setattr(
        backend,
        "_invoke_train_remote",
        lambda manifest, cfg, run_id, rev: (
            f"runs/{run_id}/20261212T000000Z-spacenet2-unet-smoke"
        ),
    )
    monkeypatch.setattr(
        backend,
        "_invoke_evaluate_remote",
        lambda manifest, run_path, split, count, seed: (
            f"{run_path}/evaluation/{split}/metrics.json"
        ),
    )

    def fake_download(remote_path: str, local_dest: Path) -> None:
        downloads.append((remote_path, local_dest))
        local_dest.mkdir(parents=True, exist_ok=True)
        if remote_path.endswith("evaluation/validation"):
            (local_dest / "metrics.json").write_text(
                json.dumps(
                    {
                        "dataset_snapshot_id": "snap-new-001",
                        "split": "validation",
                        "metrics": {
                            "iou": 0.51,
                            "dice": 0.67,
                            "precision": 0.58,
                            "recall": 0.81,
                            "loss": 0.42,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (local_dest / "prediction-gallery-preview-01.jpg").write_bytes(b"jpg")
        else:
            (local_dest / "run.json").write_text(
                json.dumps(
                    {
                        "run_id": "20261212T000000Z-spacenet2-unet-smoke",
                        "experiment": "spacenet2-unet-smoke",
                        "dataset_snapshot_id": "snap-new-001",
                        "git_revision": "deadbeef1234",
                    }
                ),
                encoding="utf-8",
            )
            (local_dest / "best_model.json").write_text(
                json.dumps({"epoch": 1, "validation": {"iou": 0.51}}),
                encoding="utf-8",
            )

    monkeypatch.setattr(backend, "_download_from_volume", fake_download)

    staged = backend.stage_dataset(manifest_path, "paris-full-1km")
    assert isinstance(staged, StagedDataset)
    assert staged.uploaded is True
    assert uploads == [(snapshot_dir.resolve(), "datasets/paris-full-1km")]

    trained = backend.train(staged, config_path, run_id="modal-test-1")
    assert trained.run_id == "20261212T000000Z-spacenet2-unet-smoke"
    assert trained.best_epoch == 1
    assert trained.best_validation_iou == pytest.approx(0.51)
    assert (
        trained.local_run_dir
        == (tmp_path / "runs" / "20261212T000000Z-spacenet2-unet-smoke").resolve()
    )

    evaluated = backend.evaluate(staged, trained, split=EvaluationSplit.VALIDATION)
    assert evaluated.split is EvaluationSplit.VALIDATION
    assert evaluated.iou == pytest.approx(0.51)
    assert len(evaluated.gallery_pages) == 1
    assert len(downloads) == 2
