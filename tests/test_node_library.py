"""Inventory consistency and non-destructive restore tests, without importing ComfyUI."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from node_library.install import LIB, ROOT, main, plan


class TestLibrary(unittest.TestCase):
    def test_catalog(self):
        index = json.loads((LIB / "inventory.json").read_text())
        js = (ROOT / "custom_nodes/spark_node_details/web/catalog.js").read_text()
        catalog = json.loads(
            js.removeprefix("export const catalog = ").strip().removesuffix(";")
        )
        expected = {}
        for name, package in index.items():
            for key in package["nodes"]:
                self.assertNotIn(key, expected)
                expected[key] = [package["group"], name]
        self.assertEqual(catalog, expected)
        sources = plan(list(index))
        self.assertEqual(len(sources), len({p.name for p in sources}))

    def test_unknown_group(self):
        with self.assertRaises(ValueError):
            plan(["../outside"])

    def test_restore_keeps_existing_nodes(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "custom_nodes"
            dest.mkdir()
            argv = ["install", str(dest), "spark_text_encoder"]
            with patch.object(sys, "argv", argv):
                main()
                self.assertFalse(list(dest.iterdir()))
                argv.append("--apply")
                main()
                marker = dest / "spark_text_encoder/__init__.py"
                marker.write_text("local change")
                main()
                self.assertEqual(marker.read_text(), "local change")

    def test_previous_image_output_name_does_not_install_duplicate_nodes(self):
        old = "ComfyUI-Civitai-Two-Pass"
        self.assertEqual(plan([old]), plan(["spark_image_output"]))
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "custom_nodes"
            (dest / old).mkdir(parents=True)
            with patch.object(sys, "argv", ["install", str(dest), "spark_image_output", "--apply"]):
                main()
            self.assertTrue((dest / old).is_dir())
            self.assertFalse((dest / "spark_image_output").exists())
