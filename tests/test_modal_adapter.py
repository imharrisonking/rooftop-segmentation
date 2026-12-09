"""Import-level checks for the optional Modal training adapter."""

from __future__ import annotations

import runpy
from pathlib import Path


def test_modal_adapter_defines_remote_train_and_evaluation_without_auth() -> None:
    """Build the Modal app definitions without contacting the Modal service."""
    adapter = Path(__file__).parents[1] / "scripts" / "modal_training.py"
    namespace = runpy.run_path(str(adapter), run_name="canopy_modal_adapter_test")

    assert namespace["VOLUME_NAME"] == "canopy-spacenet2-training-v2"
    assert namespace["app"].description == "canopy-spacenet2-training"
    assert namespace["train_remote"].name == "train_remote"
    assert namespace["evaluate_remote"].name == "evaluate_remote"
