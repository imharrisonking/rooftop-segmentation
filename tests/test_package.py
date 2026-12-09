from importlib import import_module
from importlib.metadata import version


def test_installed_package_can_be_imported() -> None:
    """Verify the installed distribution exposes the expected package."""
    assert import_module("canopy").__package__ == "canopy"
    assert version("canopy-geo")
