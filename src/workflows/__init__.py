"""Dagster definitions entry point for Canopy workflows."""

from dagster import Definitions

from workflows.assets import (
    spacenet2_snapshot,
    staged_dataset,
    test_evaluation,
    trained_model,
    validation_evaluation,
)
from workflows.jobs import evaluate_test_job, train_and_validate_job
from workflows.resources import ComputeResource


def _build_definitions() -> Definitions:
    """Build resolved Dagster definitions with a single module-level export."""
    assets = [
        spacenet2_snapshot,
        staged_dataset,
        trained_model,
        validation_evaluation,
        test_evaluation,
    ]
    resources = {"compute": ComputeResource()}
    unresolved = Definitions(
        assets=assets,
        jobs=[train_and_validate_job, evaluate_test_job],
        resources=resources,
    )
    return Definitions(
        assets=assets,
        jobs=[
            unresolved.resolve_job_def("train_and_validate_job"),
            unresolved.resolve_job_def("evaluate_test_job"),
        ],
        resources=resources,
    )


defs = _build_definitions()
