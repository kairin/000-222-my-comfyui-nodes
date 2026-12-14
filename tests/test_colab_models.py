import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import colab_models as models


class ModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.row = {
            "repo": "demo/uncensored",
            "file": "a.gguf",
            "target": "llm/a.gguf",
            "bytes": 1,
            "sha256": hashlib.sha256(b"a").hexdigest(),
            "revision": "b" * 40,
        }
        self.raw = json.dumps([self.row]).encode()
        (self.root / "models.json").write_bytes(self.raw)
        self.digest = hashlib.sha256(self.raw).hexdigest()

    def run_install(self, fetch):
        models.install(self.root, self.root / "runtime", self.digest, fetch)

    def test_external_models(self):
        from scripts import colab_prepare as prep

        bundle = self.root / "bundle"
        nodes = bundle / "ComfyUI/custom_nodes"
        nodes.mkdir(parents=True)
        (nodes / "node.py").touch()
        (nodes.parent / "main.py").touch()
        inventory = self.root / "inventory.json"
        inventory.write_text(json.dumps(prep.inventory(bundle)))
        with self.assertRaises(prep.BundleError):
            prep.prepare(
                bundle, inventory, self.root / "runtime", external_models=False
            )
        prep.prepare(bundle, inventory, self.root / "runtime")
        self.assertTrue((self.root / "runtime/ComfyUI/main.py").exists())

        weight = nodes / "demo.gguf"
        weight.write_bytes(b"a")
        with self.assertRaisesRegex(prep.BundleError, "Hugging Face"):
            prep.inventory(bundle)
        forged = json.loads(inventory.read_text())
        forged["files"].append(
            {"path": "ComfyUI/models/demo.gguf", "size": 1, "sha256": "a" * 64}
        )
        with self.assertRaisesRegex(prep.BundleError, "Hugging Face"):
            prep._manifest_files(forged)

    def test_fresh_vm_downloads_again(self):
        fetch = Mock(side_effect=lambda r, p: (p / r["file"]).write_bytes(b"a"))
        self.run_install(fetch)
        models.install(self.root, self.root / "second", self.digest, fetch)
        self.assertEqual(fetch.call_count, 2)

    def test_resume(self):
        fetch = Mock(side_effect=lambda r, p: (p / r["file"]).write_bytes(b"a"))
        self.run_install(fetch)
        self.run_install(fetch)
        fetch.assert_called_once()
        self.assertEqual((self.root / ".env").read_text(), models.SETTINGS)

    def test_tamper(self):
        (self.root / "models.json").write_bytes(b"[]")
        with self.assertRaises(ValueError):
            self.run_install(None)

    def test_paths(self):
        for target in ("../a.gguf", "llm/../a.gguf", "custom_nodes/a.gguf", "llm/a.py"):
            with self.assertRaises(ValueError):
                models.validate(dict(self.row, target=target))

    def test_bad_hash(self):
        with self.assertRaises(ValueError):
            self.run_install(lambda r, p: (p / r["file"]).write_bytes(b"b"))
        self.assertFalse((self.root / "runtime/models/llm/a.gguf").exists())

    def test_denied(self):
        with self.assertRaises(RuntimeError) as err:
            self.run_install(Mock(side_effect=PermissionError("sensitive diagnostic")))
        self.assertNotIn("sensitive diagnostic", str(err.exception))

    def test_cli(self):
        colab = Mock()
        colab.userdata.get.return_value = "fixture"
        with (
            patch.dict(sys.modules, {"google.colab": colab}),
            patch.object(models.shutil, "which", return_value="/bin/hf"),
            patch.object(models.subprocess, "run") as run,
        ):
            models.download(self.row, self.root)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:2], ["/bin/hf", "download"])
        self.assertNotIn("fixture", cmd)
        self.assertEqual(run.call_args.kwargs["env"]["HF_TOKEN"], "fixture")

    def test_launcher(self):
        def inspect(cmd, check, **kwargs):
            if cmd[1] == "ssh":
                self.assertEqual(cmd[2:5], ["-s", "existing", "--"])
                return Mock(stdout="12345678-1234-1234-1234-123456789abc")
            if cmd[1] == "exec":
                code = Path(cmd[-1]).read_text()
                compile(code, "remote", "exec")
                self.assertIn("def install(", code)
                self.assertNotIn("def launch(", code)

        with (
            patch.object(models.shutil, "which", return_value="/bin/colab"),
            patch.object(models.subprocess, "run", side_effect=inspect) as run,
        ):
            models.launch("existing", self.digest)
        self.assertEqual(
            [c.args[0][1] for c in run.call_args_list], ["status", "ssh", "ssh", "exec"]
        )

    def test_changed_ssh_runtime_stops_before_exec(self):
        with (
            patch.object(models.shutil, "which", return_value="/bin/colab"),
            patch.object(
                models.subprocess,
                "run",
                side_effect=[
                    None,
                    Mock(stdout="12345678-1234-1234-1234-123456789abc"),
                    Mock(stdout="12345678-1234-1234-1234-123456789abd"),
                ],
            ) as run,
            self.assertRaises(RuntimeError),
        ):
            models.launch("existing", self.digest)
        self.assertEqual(run.call_count, 3)
