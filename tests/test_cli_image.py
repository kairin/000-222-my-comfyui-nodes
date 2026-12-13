import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from custom_nodes import spark_cli_image as cli
from custom_nodes.spark_civitai_export.formatter import trace


class TestCLI(unittest.TestCase):
    def test_disabled(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(cli, "invoke") as invoke,
        ):
            for server, enabled in [("0", True), ("1", False), ("0", False)]:
                os.environ["SPARK_ALLOW_CLI_IMAGES"] = server
                image, details = cli.CLIImage().generate("OpenAI Codex", "x", enabled, 1)
                self.assertEqual(type(image).__name__, "ExecutionBlocker")
                self.assertIsNone(image.message)
                self.assertIn("Preview only", details)
            invoke.assert_not_called()

    @patch.dict(os.environ, SPARK_ALLOW_CLI_IMAGES="1")
    def test_image(self):
        def fake(provider, folder, reference):
            self.assertEqual((folder / "brief.txt").read_text(), "a cup")
            self.assertTrue(reference)
            Image.new("RGB", (10, 5)).save(folder / "result.png")
            return folder / "result.png"

        with patch.object(cli, "invoke", fake):
            for provider in cli.COMMANDS:
                image, details = cli.CLIImage().generate(
                    provider, "a cup", True, 3, cli.torch.zeros(1, 12, 10, 3)
                )
                self.assertEqual(tuple(image.shape), (1, 5, 10, 3))
                self.assertIn(provider, details)
                graph = {
                    "a": {
                        "class_type": "SparkCLIImage",
                        "inputs": {
                            "provider": provider,
                            "prompt": "a cup",
                            "run_id": 3,
                        },
                    },
                    "b": {"class_type": "SaveImage", "inputs": {"images": ["a", 0]}},
                }
                report = trace(graph)["provider"]
                self.assertEqual(report["positive"], "a cup")
                self.assertNotIn("seed", report)

    def test_missing_or_link(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.png"
            with self.assertRaisesRegex(RuntimeError, "No result.png"):
                cli.load_result(path)
            path.symlink_to(Path(__file__).resolve())
            with self.assertRaises(OSError):
                cli.load_result(path)
