from importlib import import_module
from importlib.metadata import version


def test_installed_package_can_be_imported():
    assert import_module("canopy").__package__ == "canopy"
    assert version("canopy-geo")
