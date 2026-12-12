"""Dagster jobs separating iterative validation from manual held-out test evaluation."""

from dagster import AssetSelection, define_asset_job

from workflows.assets import (
    spacenet2_snapshot,
    staged_dataset,
    test_evaluation,
    trained_model,
    validation_evaluation,
)

train_and_validate_job = define_asset_job(
    name="train_and_validate_job",
    selection=AssetSelection.assets(
        spacenet2_snapshot,
        staged_dataset,
        trained_model,
        validation_evaluation,
    ),
    description=(
        "Prepare SpaceNet 2 data, stage to the selected compute backend, train "
        "with validation-based selection, and evaluate on the validation split."
    ),
)

evaluate_test_job = define_asset_job(
    name="evaluate_test_job",
    selection=AssetSelection.assets(test_evaluation),
    description=(
        "Manually evaluate a frozen trained model once on the held-out test split. "
        "Do not schedule or include in iterative training runs."
    ),
)
