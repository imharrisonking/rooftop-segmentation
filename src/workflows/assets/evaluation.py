"""Validation and manual held-out test evaluation assets."""

from dagster import AssetExecutionContext, MetadataValue, asset

from workflows.backends import (
    EvaluationResult,
    EvaluationSplit,
    StagedDataset,
    TrainingResult,
)
from workflows.config import EvaluationConfig
from workflows.resources import ComputeResource


def _record_evaluation_metadata(
    context: AssetExecutionContext, result: EvaluationResult
) -> None:
    """Attach evaluation metrics and artifact paths to the Dagster materialization."""
    context.add_output_metadata(
        {
            "split": MetadataValue.text(result.split.value),
            "snapshot_id": MetadataValue.text(result.snapshot_id),
            "iou": MetadataValue.float(result.iou),
            "dice": MetadataValue.float(result.dice),
            "precision": MetadataValue.float(result.precision),
            "recall": MetadataValue.float(result.recall),
            "loss": MetadataValue.float(result.loss),
            "report_path": MetadataValue.path(str(result.local_report_path)),
            "gallery_pages": MetadataValue.int(len(result.gallery_pages)),
            "backend": MetadataValue.text(result.backend.value),
        }
    )


@asset(group_name="evaluation")
def validation_evaluation(
    context: AssetExecutionContext,
    staged_dataset: StagedDataset,
    trained_model: TrainingResult,
    config: EvaluationConfig,
    compute: ComputeResource,
) -> EvaluationResult:
    """Evaluate the selected checkpoint on the validation split."""
    result = compute.evaluate(
        staged_dataset,
        trained_model,
        split=EvaluationSplit.VALIDATION,
        gallery_count=config.gallery_count,
        gallery_seed=config.gallery_seed,
    )
    _record_evaluation_metadata(context, result)
    context.log.info(
        "Validation evaluation (%s): iou=%.4f dice=%.4f precision=%.4f recall=%.4f",
        result.backend,
        result.iou,
        result.dice,
        result.precision,
        result.recall,
    )
    return result


@asset(group_name="evaluation")
def test_evaluation(
    context: AssetExecutionContext,
    staged_dataset: StagedDataset,
    trained_model: TrainingResult,
    config: EvaluationConfig,
    compute: ComputeResource,
) -> EvaluationResult:
    """Evaluate a frozen model once on the held-out test split (manual job only)."""
    result = compute.evaluate(
        staged_dataset,
        trained_model,
        split=EvaluationSplit.TEST,
        gallery_count=config.gallery_count,
        gallery_seed=config.gallery_seed,
    )
    _record_evaluation_metadata(context, result)
    context.log.info(
        "Held-out test evaluation (%s): iou=%.4f dice=%.4f precision=%.4f recall=%.4f",
        result.backend,
        result.iou,
        result.dice,
        result.precision,
        result.recall,
    )
    return result
