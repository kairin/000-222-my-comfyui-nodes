import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import colab_models
from scripts import colab_persistence as persist
from scripts import colab_preflight as pre


class Checks(unittest.TestCase):
    def test_cuda(self):
        import torch

        with self.assertRaises(RuntimeError):
            colab_models.check_cuda(Mock(cuda=Mock(is_available=lambda: False)))
        fake = Mock()
        fake.ones.return_value = torch.ones((4, 4))
        colab_models.check_cuda(fake)
        fake.cuda.synchronize.assert_called_once()
        fake.ones.assert_called_once_with((4, 4), device="cuda")

    def test_no_mount(self):
        with (
            patch.object(persist.os.path, "ismount", return_value=False),
            self.assertRaises(RuntimeError),
        ):
            persist.guard(Path("run"))

    def test_cloud_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "result.png").write_bytes(b"x")
            session = Mock()
            reply = session.get.return_value.json
            reply.return_value = {"files": []}
            with self.assertRaises(RuntimeError):
                persist.compare(path, "folder", session)
            info = {
                "name": "result.png",
                "size": "1",
                "sha256Checksum": hashlib.sha256(b"x").hexdigest(),
            }
            reply.return_value = {"files": [info]}
            self.assertEqual(persist.compare(path, "folder", session), 1)
            info["sha256Checksum"] = "bad"
            with self.assertRaises(RuntimeError):
                persist.compare(path, "folder", session)
            reply.return_value = {"files": [info, info]}
            with self.assertRaises(RuntimeError):
                persist.compare(path, "folder", session)

    def test_offline_build(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pre.shutil, "which", return_value=None),
            patch.object(pre.subprocess, "run") as run,
            patch.object(pre.Path, "exists", return_value=False),
        ):
            root = Path(tmp) / "extras"

            def stage(*args, **kwargs):
                (root / "packages").mkdir()
                (root / "packages/a.py").write_bytes(b"x")

            run.side_effect = stage
            pre.build(Path(tmp) / "lock", root)
            digest = hashlib.sha256((root / "runtime.json").read_bytes()).hexdigest()
            pre.verify(root, digest)
            (root / "packages/a.py").write_bytes(b"y")
            with self.assertRaises(ValueError):
                pre.verify(root, digest)

    def test_drive_paths_and_guard(self):
        from scripts import launch

        config = launch.config("a" * 64, "b" * 64, "c" * 64, "run_1")
        self.assertEqual(Path(config["root"]), Path("/content/drive/MyDrive/ComfyUI/Ideogram"))
        self.assertEqual(Path(config["root"]) / "Results", persist.RESULTS)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            new = base / "ComfyUI" / "Ideogram" / "Results"
            old = base / "Ideogram" / "Results"
            for parent in (new, old):
                parent.mkdir(parents=True)
            with (
                patch.object(persist, "RESULTS", new),
                patch.object(persist, "LEGACY_RESULTS", old),
                patch.object(persist.os.path, "ismount", return_value=True),
            ):
                persist.guard(new / "run_1")
                persist.guard(old / "existing-run")
                (new / "redirect").symlink_to(base)
                for invalid in (base / "run", new / "redirect", new / "nested" / "run", new / ".."):
                    with self.assertRaises((RuntimeError, ValueError)):
                        persist.guard(invalid)
