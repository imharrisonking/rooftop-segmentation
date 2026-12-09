"""Import-level checks for the Modal training adapter."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace


def test_modal_adapter_image_installs_rasterio_system_dependency(
    monkeypatch,
) -> None:
    """Keep the shared library required by Rasterio in the remote image."""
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
    adapter = Path(__file__).parents[1] / "scripts" / "modal_training.py"
    namespace = runpy.run_path(str(adapter), run_name="canopy_modal_adapter_test")

    assert ("apt_install", ("libexpat1",)) in image_calls
    assert namespace["VOLUME_NAME"] == "canopy-spacenet"
    assert namespace["app"].description == "canopy-spacenet-training"
    assert namespace["train_remote"].name == "train_remote"
    assert namespace["evaluate_remote"].name == "evaluate_remote"
