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

    def test_generation_installs_current_nodes_and_example_starts_muted(self):
        packages = {p.name: p for p in plan(["generation"])}
        for name in ("spark_reference_sheet", "spark_ark_image"):
            self.assertEqual(packages[name], ROOT / "custom_nodes" / name)
            self.assertTrue(list((packages[name] / "web").glob("*.js")))
        example = json.loads((ROOT / "docs/seedream-reference-sheet.json").read_text())
        by_id = {node["id"]: node for node in example["nodes"]}
        self.assertEqual(by_id[17]["mode"], 2)
        self.assertEqual(by_id[99]["mode"], 2)
        for link, source, output, target, slot, _ in example["links"]:
            self.assertIn(link, by_id[source]["outputs"][output]["links"])
            self.assertEqual(by_id[target]["inputs"][slot]["link"], link)
        for node in example["definitions"]["subgraphs"][0]["nodes"]:
            if node["type"] in {"ByteDanceSeedreamNodeV3", "SparkArkImageGenerate"}:
                self.assertEqual(node["mode"], 2)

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
