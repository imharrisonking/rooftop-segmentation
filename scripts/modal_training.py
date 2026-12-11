"""Run Canopy's existing train/evaluate workflows on Modal GPUs.

This file is a provider adapter: model architecture, datasets, optimization,
checkpoints, metrics, and figures remain implemented in ``src/canopy``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import modal

from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMOTE_PROJECT_ROOT = Path("/root/canopy")
REMOTE_CONFIG_ROOT = REMOTE_PROJECT_ROOT / "configs" / "experiments"
VOLUME_NAME = "canopy-spacenet"
VOLUME_ROOT = Path("/mnt/canopy")
VOLUME = modal.Volume.from_name(VOLUME_NAME, version=2)
PILOT_TRAIN_TIMEOUT_SECONDS = 50 * 60
PILOT_EVALUATION_TIMEOUT_SECONDS = 10 * 60

IMAGE = (
    modal.Image.debian_slim(python_version="3.15")
    .apt_install("libexpat1")
    .uv_sync(
        uv_project_dir=str(PROJECT_ROOT),
        extras=["training"],
        uv_version="0.13.13",
    )
    .add_local_python_source("canopy", copy=True)
    .add_local_dir(
        str(PROJECT_ROOT / "configs"),
        remote_path=str(REMOTE_PROJECT_ROOT / "configs"),
        copy=True,
    )
)

app = modal.App("canopy-spacenet-training")
logger = logging.getLogger(__name__)


def _volume_relative_path(path: Path, volume_root: Path) -> str:
    """Return a path relative to the resolved Modal Volume mount.

    Modal may expose the mount through a symlink, while Canopy resolves run
    directories before returning them. Resolve both sides before comparing.

    Args:
        path: Existing path inside the mounted Volume.
        volume_root: The path where the Volume is mounted in the container.

    Returns:
        POSIX path relative to the Volume root.
    """
    resolved_root = volume_root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    return resolved_path.relative_to(resolved_root).as_posix()


def _relative_volume_path(value: str) -> Path:
    """Resolve a user-supplied path beneath the mounted data volume.

    Args:
        value: POSIX path relative to the volume mount.

    Returns:
        Resolved path inside the mounted volume.

    Raises:
        ValueError: If the value is absolute or escapes the volume root.
        OSError: If the requested path does not exist.
    """
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            "Modal volume paths must be relative and stay inside the volume"
        )
    root = VOLUME_ROOT.resolve(strict=True)
    path = (root / Path(*relative.parts)).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Modal volume paths must stay inside the volume")
    return path


def _config_path(name: str) -> Path:
    """Resolve a versioned experiment TOML file baked into the image.

    Args:
        name: Basename of an experiment TOML file in ``configs/experiments``.

    Returns:
        Resolved configuration file path in the Modal image.

    Raises:
        ValueError: If the name is not a TOML basename.
        OSError: If the named experiment config is not present in the image.
    """
    if Path(name).name != name or Path(name).suffix != ".toml":
        raise ValueError("config must be a TOML filename in configs/experiments")
    return (REMOTE_CONFIG_ROOT / name).resolve(strict=True)


def _validate_run_id(run_id: str) -> str:
    """Reject run IDs that could escape their per-run volume directory.

    Args:
        run_id: User-provided or locally generated run identifier.

    Returns:
        The unchanged safe identifier.

    Raises:
        ValueError: If the run ID contains characters outside the safe set.
    """
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", run_id):
        raise ValueError("run_id may contain only letters, numbers, '.', '_' and '-'")
    return run_id


def _latest_checkpoint(run_root: Path) -> Path | None:
    """Find the newest resume checkpoint created for one Modal invocation.

    Args:
        run_root: Volume directory dedicated to the invocation's run ID.

    Returns:
        Newest checkpoint path, or ``None`` if training has not checkpointed yet.
    """
    checkpoints = list(run_root.glob("*/latest_checkpoint.pt"))
    return (
        max(checkpoints, key=lambda path: path.stat().st_mtime) if checkpoints else None
    )


def _git_revision() -> str:
    """Return a clean local Git revision to store in remote run metadata.

    Returns:
        The full commit hash of the source sent to Modal.

    Raises:
        RuntimeError: If the repository has uncommitted changes or Git metadata
            is unavailable, since those sources cannot be identified reliably.
    """
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if revision.returncode or dirty.returncode:
        raise RuntimeError("Run the Modal wrapper from a Git checkout")
    if dirty.stdout.strip():
        raise RuntimeError(
            "Commit or stash local changes before starting a reproducible Modal run"
        )
    return revision.stdout.strip()


@app.function(
    image=IMAGE,
    gpu="A10",
    cpu=2,
    memory=16384,
    timeout=PILOT_TRAIN_TIMEOUT_SECONDS,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def train_remote(
    manifest_relative_path: str,
    config_name: str,
    run_id: str,
    source_revision: str,
) -> str:
    """Call Canopy's training engine against a persistent Modal Volume.

    Modal retries reuse the same invocation ID. If an earlier attempt left a
    committed checkpoint, resume that run; return it directly if already done.

    Args:
        manifest_relative_path: Prepared snapshot manifest path on the volume.
        config_name: Experiment TOML basename baked into the Modal image.
        run_id: Stable local invocation ID, reused when manually resuming.
        source_revision: Clean local Git commit included in the run metadata.

    Returns:
        Run directory relative to the mounted Modal Volume.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Modal training request received: run_id=%s manifest=%s config=%s "
        "source_revision=%s",
        run_id,
        manifest_relative_path,
        config_name,
        source_revision[:12],
    )
    import torch

    from canopy.training.config import load_experiment_config
    from canopy.training.engine import train_model
    from canopy.visualisation.training import render_training_curves

    run_id = _validate_run_id(run_id)
    manifest_path = _relative_volume_path(manifest_relative_path)
    config_path = _config_path(config_name)
    run_root = VOLUME_ROOT / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    requested_config = load_experiment_config(config_path)
    snapshot_id = json.loads(manifest_path.read_text(encoding="utf-8"))["snapshot_id"]
    resume_checkpoint = _latest_checkpoint(run_root)
    if resume_checkpoint is not None:
        logger.info("Found resume checkpoint: %s", resume_checkpoint)
    if resume_checkpoint is not None:
        checkpoint = torch.load(
            resume_checkpoint, map_location="cpu", weights_only=True
        )
        saved_config = json.loads(
            (resume_checkpoint.parent / "resolved-config.json").read_text(
                encoding="utf-8"
            )
        )
        run_metadata = json.loads(
            (resume_checkpoint.parent / "run.json").read_text(encoding="utf-8")
        )
        if saved_config != requested_config:
            raise ValueError("Modal resume config differs from the original run config")
        if run_metadata.get("dataset_snapshot_id") != snapshot_id:
            raise ValueError("Modal resume manifest differs from the original snapshot")
        if int(checkpoint["epoch"]) >= int(requested_config["training"]["epochs"]):
            logger.info(
                "Run already reached configured epochs; returning completed run: %s",
                resume_checkpoint.parent,
            )
            history_path = resume_checkpoint.parent / "history.jsonl"
            curves_path = resume_checkpoint.parent / "training-curves.png"
            if not curves_path.is_file():
                render_training_curves(history_path, curves_path)
            VOLUME.commit()
            return _volume_relative_path(resume_checkpoint.parent, VOLUME_ROOT)

    os.environ["CANOPY_GIT_REVISION"] = source_revision
    os.environ["CANOPY_CLOUD_PROVIDER"] = "modal"
    os.environ["CANOPY_CLOUD_COMPUTE"] = (
        "gpu=A10; cpu=2 physical cores; memory=16384 MiB; region=Modal default"
    )

    def persist_checkpoint(checkpoint_path: Path) -> None:
        """Commit each newly written resume checkpoint to the Modal Volume."""
        VOLUME.commit()
        logger.info("Committed checkpoint to Modal Volume: %s", checkpoint_path)

    run_dir = train_model(
        manifest_path,
        config_path,
        device_name="cuda",
        runs_dir=run_root,
        resume_checkpoint=resume_checkpoint,
        checkpoint_callback=persist_checkpoint,
    )
    VOLUME.commit()
    return _volume_relative_path(run_dir, VOLUME_ROOT)


@app.function(
    image=IMAGE,
    gpu="A10",
    cpu=2,
    memory=16384,
    timeout=PILOT_EVALUATION_TIMEOUT_SECONDS,
    volumes={str(VOLUME_ROOT): VOLUME},
)
def evaluate_remote(
    manifest_relative_path: str,
    run_path_relative: str,
    split: str,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
) -> str:
    """Run Canopy's evaluator and persist its report/gallery to the volume.

    Args:
        manifest_relative_path: Prepared snapshot manifest path on the volume.
        run_path_relative: Run directory returned by ``train_remote``.
        split: ``validation`` or ``test``; test should follow model selection.
        gallery_count: Maximum validation/test examples to save in the gallery.
        gallery_seed: Seed used to sample foreground and empty examples.

    Returns:
        Metrics report path relative to the mounted Modal Volume.

    Raises:
        ValueError: If the split is unsupported or either path escapes the volume.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Modal evaluation request received: manifest=%s run_path=%s split=%s "
        "gallery_count=%d gallery_seed=%d",
        manifest_relative_path,
        run_path_relative,
        split,
        gallery_count,
        gallery_seed,
    )
    from canopy.evaluation.runner import evaluate_checkpoint
    from canopy.training.engine import resolve_device
    from canopy.visualisation.training import render_prediction_gallery

    if split not in {"validation", "test"}:
        raise ValueError("split must be 'validation' or 'test'")
    manifest_path = _relative_volume_path(manifest_relative_path)
    run_dir = _relative_volume_path(run_path_relative)
    output_dir = run_dir / "evaluation" / split
    report, examples = evaluate_checkpoint(
        manifest_path,
        run_dir / "best_model.pt",
        device=resolve_device("cuda"),
        split=split,  # type: ignore[arg-type]
        gallery_count=gallery_count,
        gallery_seed=gallery_seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "metrics.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    render_prediction_gallery(
        examples, output_dir / "prediction-gallery.png", split=split
    )
    VOLUME.commit()
    return _volume_relative_path(report_path, VOLUME_ROOT)


@app.local_entrypoint()
def main(
    action: str = "train",
    manifest: str = "datasets/paris-train-v1/manifest.json",
    config: str = "spacenet2-unet-baseline.toml",
    run_id: str = "",
    run_path: str = "",
    split: str = "validation",
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    gallery_seed: int = DEFAULT_GALLERY_SEED,
) -> None:
    """Dispatch a local Modal command to Canopy's remote train/evaluate logic.

    Args:
        action: ``train`` or ``evaluate``.
        manifest: Prepared snapshot manifest path relative to the Modal Volume.
        config: Experiment config filename for training.
        run_id: Optional stable ID for starting or resuming a Modal training call.
        run_path: Volume-relative run directory returned by the training action.
        split: Validation or test split for the evaluation action.
        gallery_count: Maximum validation/test examples to include in the gallery.
        gallery_seed: Seed used to sample foreground and empty examples.

    Raises:
        ValueError: If the action is invalid or evaluation lacks a run path.
        RuntimeError: If source code is dirty or lacks Git metadata.
    """
    if action == "train":
        invocation_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        revision = _git_revision()
        print(f"Modal run ID: {invocation_id}")
        remote_run_path = train_remote.remote(manifest, config, invocation_id, revision)
        print(f"Run directory in Modal Volume: {remote_run_path}")
    elif action == "evaluate":
        if not run_path:
            raise ValueError("--run-path is required for evaluation")
        report_path = evaluate_remote.remote(
            manifest, run_path, split, gallery_count, gallery_seed
        )
        print(f"Evaluation report in Modal Volume: {report_path}")
    else:
        raise ValueError("action must be 'train' or 'evaluate'")
