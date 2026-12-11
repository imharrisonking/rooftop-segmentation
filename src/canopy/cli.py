"""Command-line entry point for Canopy workflows."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from canopy.data.spacenet2 import (
    DEFAULT_BLOCK_SIZE_M,
    DEFAULT_GUARD_BAND_M,
    DEFAULT_IMAGE_PRODUCT,
    DEFAULT_SEED,
    DEFAULT_SOURCE_SPLIT,
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
    SpaceNetPreparationError,
    prepare_spacenet2,
)
from canopy.data.spacenet2 import (
    DEFAULT_GALLERY_COUNT as DEFAULT_PREPARATION_GALLERY_COUNT,
)
from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED


def _train(args: argparse.Namespace) -> int:
    """Train the U-Net configured for a local prepared snapshot.

    Args:
        args: Parsed manifest, config, device, run-directory, and resume options.

    Returns:
        The process status code: zero on success and two on workflow failure.
    """
    try:
        from canopy.training.engine import train_model
    except ModuleNotFoundError as error:
        if error.name == "torch":
            print(
                "canopy: training dependencies are not installed; run "
                "`uv sync --locked --extra training`",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        run_dir = train_model(
            manifest_path=args.manifest,
            config_path=args.config,
            device_name=args.device,
            runs_dir=args.runs_dir,
            resume_checkpoint=args.resume_checkpoint,
            s3_uri=args.s3_uri,
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    print(f"Training run: {run_dir}")
    print(f"Best model: {run_dir / 'best_model.pt'}")
    print(f"Resume checkpoint: {run_dir / 'latest_checkpoint.pt'}")
    print(f"History: {run_dir / 'history.jsonl'}")
    print(f"Training curves: {run_dir / 'training-curves.png'}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    """Evaluate a saved best model and write metrics and prediction examples.

    Args:
        args: Parsed manifest, checkpoint, device, split, gallery, and output options.

    Returns:
        The process status code: zero on success and two on workflow failure.
    """
    try:
        from canopy.evaluation.runner import evaluate_checkpoint
        from canopy.training.engine import resolve_device, sync_directory_to_s3
        from canopy.visualisation.training import render_prediction_gallery
    except ModuleNotFoundError as error:
        if error.name == "torch":
            print(
                "canopy: training dependencies are not installed; run "
                "`uv sync --locked --extra training`",
                file=sys.stderr,
            )
            return 2
        raise

    try:
        checkpoint = args.checkpoint.resolve(strict=True)
        output_dir = args.output_dir or checkpoint.parent / "evaluation" / args.split
        output_dir.mkdir(parents=True, exist_ok=True)
        report, examples = evaluate_checkpoint(
            args.manifest,
            checkpoint,
            device=resolve_device(args.device),
            split=args.split,
            gallery_count=args.gallery_count,
            gallery_seed=args.gallery_seed,
        )
        report_path = output_dir / "metrics.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        gallery_path = output_dir / "prediction-gallery.png"
        render_prediction_gallery(examples, gallery_path, split=args.split)
        run_dir = checkpoint.parent
        run_metadata_path = run_dir / "run.json"
        if run_metadata_path.is_file():
            run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
            s3_uri = run_metadata.get("s3_uri")
            if s3_uri:
                run_s3_uri = f"{s3_uri.rstrip('/')}/{run_dir.name}"
                if output_dir.resolve().is_relative_to(run_dir.resolve()):
                    sync_directory_to_s3(run_dir, run_s3_uri)
                else:
                    sync_directory_to_s3(
                        output_dir,
                        f"{run_s3_uri}/evaluation/{args.split}",
                    )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    metrics = report["metrics"]
    print(
        f"Evaluated {report['split']} split from snapshot {report['dataset_snapshot_id']}"
    )
    print(
        "Metrics: "
        + ", ".join(
            f"{name}={metrics[name]:.4f}"
            for name in ("iou", "precision", "recall", "dice")
        )
    )
    print(f"Report: {report_path}")
    print(f"Prediction gallery: {gallery_path}")
    return 0


def _prepare_spacenet2(args: argparse.Namespace) -> int:
    """Run SpaceNet preparation and report the resulting snapshot.

    Convert expected preparation and filesystem errors into a concise CLI
    message. On success, print the snapshot ID, split counts, and preview paths.

    Args:
        args: Parsed command-line options for the preparation subcommand.

    Returns:
        The process status code: zero on success and two on preparation failure.
    """
    try:
        block_size_m = args.block_size_m
        guard_band_m = args.guard_band_m
        if args.config is not None:
            from canopy.training.config import load_experiment_config

            config = load_experiment_config(args.config)
            if block_size_m is None:
                block_size_m = config["dataset"].get("block_size_m")
            if guard_band_m is None:
                guard_band_m = config["dataset"].get("guard_band_m")
        if block_size_m is None:
            block_size_m = DEFAULT_BLOCK_SIZE_M
        if guard_band_m is None:
            guard_band_m = DEFAULT_GUARD_BAND_M
        manifest = prepare_spacenet2(
            images_dir=args.images_dir,
            labels_dir=args.labels_dir,
            output_dir=args.output_dir,
            aoi=args.aoi,
            image_product=args.image_product,
            source_split=args.source_split,
            block_size_m=float(block_size_m),
            guard_band_m=float(guard_band_m),
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
            gallery_count=args.gallery_count,
            max_tiles=args.max_tiles,
        )
    except (OSError, SpaceNetPreparationError, TypeError, ValueError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    counts = {
        split: sum(sample["split"] == split for sample in manifest["samples"])
        for split in ("train", "validation", "test")
    }
    print(f"Prepared {len(manifest['samples'])} tiles for {manifest['aoi']}")
    print(f"Snapshot: {manifest['snapshot_id']}")
    print(f"Output: {args.output_dir}")
    print("Splits: " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    print(f"Split map: {args.output_dir / manifest['visualisations']['split_map']}")
    print(
        "Satellite split map: "
        f"{args.output_dir / manifest['visualisations']['split_map_satellite']}"
    )
    print(
        f"Label gallery: {args.output_dir / manifest['visualisations']['label_gallery']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for Canopy's command-line interface.

    Returns:
        A parser with the available subcommands and their options.
    """
    parser = argparse.ArgumentParser(prog="canopy")
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare = subcommands.add_parser(
        "prepare-spacenet2",
        help="build a versioned RGB imagery and footprint-mask snapshot",
    )
    prepare.add_argument("--images-dir", type=Path, required=True)
    prepare.add_argument("--labels-dir", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument(
        "--config",
        type=Path,
        help=(
            "experiment TOML; reads dataset.block_size_m and dataset.guard_band_m "
            "unless explicitly overridden"
        ),
    )
    prepare.add_argument("--aoi", required=True, help="e.g. AOI_3_Paris")
    prepare.add_argument("--image-product", default=DEFAULT_IMAGE_PRODUCT)
    prepare.add_argument(
        "--source-split", default=DEFAULT_SOURCE_SPLIT, choices=("train", "test")
    )
    prepare.add_argument(
        "--block-size-m",
        type=float,
        help=(
            f"override dataset.block_size_m from --config "
            f"(default: {DEFAULT_BLOCK_SIZE_M:g} m)"
        ),
    )
    prepare.add_argument(
        "--guard-band-m",
        type=float,
        help=f"override dataset.guard_band_m from --config (default: {DEFAULT_GUARD_BAND_M} m)",
    )
    prepare.add_argument(
        "--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION
    )
    prepare.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare.add_argument(
        "--gallery-count", type=int, default=DEFAULT_PREPARATION_GALLERY_COUNT
    )
    prepare.add_argument(
        "--max-tiles",
        type=int,
        help="deterministically sample across splits for a quick local preparation run",
    )
    prepare.set_defaults(handler=_prepare_spacenet2)

    train = subcommands.add_parser("train", help="train the SpaceNet 2 U-Net baseline")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--device", required=True, choices=("cpu", "mps", "cuda"))
    train.add_argument("--runs-dir", type=Path, default=Path("runs"))
    train.add_argument("--resume-checkpoint", type=Path)
    train.add_argument(
        "--s3-uri",
        help="optional private S3 prefix for periodic run-artifact syncing",
    )
    train.set_defaults(handler=_train)

    evaluate = subcommands.add_parser(
        "evaluate", help="evaluate a saved model without retraining"
    )
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--device", required=True, choices=("cpu", "mps", "cuda"))
    evaluate.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    evaluate.add_argument("--output-dir", type=Path)
    evaluate.add_argument("--gallery-count", type=int, default=DEFAULT_GALLERY_COUNT)
    evaluate.add_argument("--gallery-seed", type=int, default=DEFAULT_GALLERY_SEED)
    evaluate.set_defaults(handler=_evaluate)
    return parser


def main() -> int:
    """Parse command-line arguments and dispatch to the selected command.

    Returns:
        The selected command's process status code.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
