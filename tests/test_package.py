import unittest
from importlib import import_module
from importlib.metadata import version


class PackageTests(unittest.TestCase):
    def test_installed_package_can_be_imported(self):
        self.assertEqual(import_module("canopy").__package__, "canopy")
        self.assertTrue(version("canopy-geo"))
