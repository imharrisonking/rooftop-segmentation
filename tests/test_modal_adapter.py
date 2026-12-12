"""Import-level checks for the Modal training adapter."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace


def test_modal_adapter_image_and_volume_path_handling(monkeypatch, tmp_path) -> None:
    """Check Rasterio's system library and symlink-safe Volume paths."""
    image_calls = []

    class FakeImage:
        @classmethod
        def debian_slim(cls, **kwargs):
            image_calls.append(("debian_slim", kwargs))
            return cls()

        def apt_install(self, *packages):
            image_calls.append(("apt_install", packages))
            return self

        def uv_sync(self, **kwargs):
            image_calls.append(("uv_sync", kwargs))
            return self

        def add_local_python_source(self, *args, **kwargs):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

    class FakeVolume:
        @staticmethod
        def from_name(*args, **kwargs):
            return FakeVolume()

        def commit(self):
            pass

    class FakeApp:
        def __init__(self, description):
            self.description = description

        def function(self, **kwargs):
            def decorate(function):
                function.name = function.__name__
                return function

            return decorate

        def local_entrypoint(self):
            return lambda function: function

    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(App=FakeApp, Image=FakeImage, Volume=FakeVolume),
    )
    adapter = (
        Path(__file__).parents[1] / "src" / "workflows" / "backends" / "modal_app.py"
    )
    namespace = runpy.run_path(str(adapter), run_name="canopy_modal_adapter_test")

    assert ("apt_install", ("libexpat1",)) in image_calls
    assert namespace["VOLUME_NAME"] == "canopy-spacenet"
    assert namespace["app"].description == "canopy-spacenet-training"
    assert namespace["PILOT_TRAIN_TIMEOUT_SECONDS"] == 50 * 60
    assert namespace["PILOT_EVALUATION_TIMEOUT_SECONDS"] == 10 * 60
    assert namespace["train_remote"].name == "train_remote"
    assert namespace["evaluate_remote"].name == "evaluate_remote"

    backing_volume = tmp_path / "modal-volume"
    backing_volume.mkdir()
    mount_alias = tmp_path / "mnt" / "canopy"
    mount_alias.parent.mkdir()
    mount_alias.symlink_to(backing_volume, target_is_directory=True)
    run_dir = (mount_alias / "runs" / "modal-smoke-1" / "run").resolve()
    run_dir.mkdir(parents=True)

    assert namespace["_volume_relative_path"](run_dir, mount_alias) == (
        "runs/modal-smoke-1/run"
    )
