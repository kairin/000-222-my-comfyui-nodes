"""Offline tests for the Drive-bundle staging helper; no Drive or Colab access."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "colab_prepare.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "colab_prepare_under_test", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


colab = _load_module()


def _bundle(root: Path) -> Path:
    bundle = root / "bundle"
    (bundle / "ComfyUI" / "models" / "unet").mkdir(parents=True)
    (bundle / "ComfyUI" / "custom_nodes" / "example-node").mkdir(parents=True)
    (bundle / "ComfyUI" / "main.py").write_text("print('offline')\n", encoding="utf-8")
    (bundle / "ComfyUI" / "requirements.txt").write_bytes(b"pinned-deps")
    (bundle / "ComfyUI" / "custom_nodes" / "example-node" / "__init__.py").write_text(
        "NODE_CLASS_MAPPINGS = {}\n", encoding="utf-8"
    )
    return bundle


class TestColabPrepare(unittest.TestCase):
    def test_inventory_and_prepare_copy_exact_pinned_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = _bundle(root)
            manifest = root / "manifest.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    colab.main(["inventory", str(bundle), "--output", str(manifest)]), 0
                )
            destination = root / "prepared"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    colab.main(
                        ["prepare", str(bundle), str(manifest), str(destination)]
                    ),
                    0,
                )
            inventory = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(inventory["files"]), 3)
            self.assertEqual(
                (destination / "ComfyUI" / "requirements.txt").read_bytes(),
                b"pinned-deps",
            )
            self.assertEqual(
                json.loads(
                    (destination / "SHA256SUMS.json").read_text(encoding="utf-8")
                ),
                inventory,
            )
            instructions = (destination / "COLAB_SETUP.md").read_text(encoding="utf-8")
            self.assertIn("requirements.txt", instructions)
            self.assertNotIn(str(bundle), instructions)

    def test_changed_file_is_rejected_before_copy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = _bundle(root)
            manifest = root / "manifest.json"
            colab._write_json_no_overwrite(manifest, colab.inventory(bundle))
            (bundle / "ComfyUI" / "requirements.txt").write_bytes(b"changed")
            with self.assertRaisesRegex(colab.BundleError, "SHA-256"):
                colab.prepare(bundle, manifest, root / "prepared")

    def test_symlinks_existing_destination_and_incomplete_runtime_are_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = _bundle(root)
            link = bundle / "linked-model"
            link.symlink_to(bundle / "ComfyUI" / "requirements.txt")
            with self.assertRaisesRegex(colab.BundleError, "symlinks"):
                colab.inventory(bundle)
            link.unlink()
            manifest = root / "manifest.json"
            colab._write_json_no_overwrite(manifest, colab.inventory(bundle))
            destination = root / "prepared"
            destination.mkdir()
            with self.assertRaisesRegex(colab.BundleError, "already exists"):
                colab.prepare(bundle, manifest, destination)
            incomplete = {"version": 1, "files": []}
            with self.assertRaisesRegex(colab.BundleError, "main.py"):
                colab._manifest_files(incomplete)


if __name__ == "__main__":
    unittest.main()
