"""Offline compatibility checks for the two Spark prompt nodes."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image


def load_nodes(registry):
    api = MagicMock()
    api.ComfyNode = object
    api.Schema = SimpleNamespace
    api.NodeOutput = lambda *values: values
    api.Combo.Input.side_effect = lambda name, **kw: SimpleNamespace(id=name, **kw)
    api.String.Input.side_effect = lambda name, **kw: SimpleNamespace(id=name, **kw)
    modules = {
        "comfy.model_management": MagicMock(),
        "comfy_api.latest": SimpleNamespace(io=api),
        "nodes": SimpleNamespace(NODE_CLASS_MAPPINGS=registry),
    }
    path = (
        Path(__file__).resolve().parents[1]
        / "node_library/language/spark_krea_llama/__init__.py"
    )
    spec = importlib.util.spec_from_file_location("test_spark_krea", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class SparkKreaSelection(unittest.TestCase):
    def setUp(self):
        Image.init()  # Register Pillow plugins outside the temporary ComfyUI import context.
        self.chat = MagicMock()
        self.chat.SERVER = "http://127.0.0.1:18200"
        self.chat.available_models.side_effect = lambda vision_only=False: (
            ["vision"] if vision_only else ["vision", "text"]
        )
        self.registry = {"LlamaCppChat": self.chat}
        self.nodes = load_nodes(self.registry)
        self.prompt = self.nodes.KreaLocalPrompt()
        self.describe = self.nodes.KreaDescribeFiveImages
        session = patch.object(self.nodes.requests, "Session")
        self.post = session.start().return_value.__enter__.return_value.post
        self.addCleanup(session.stop)
        self.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "ok"}}]
        }
        tensor = MagicMock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.zeros(
            (2, 3, 3)
        )
        self.image = [tensor]

    def test_appended_optional_controls_and_vision_filter(self):
        fields = self.prompt.INPUT_TYPES()
        self.assertEqual(
            list(fields["required"]), ["prompt", "instructions", "max_tokens"]
        )
        self.assertEqual(list(fields["optional"]), ["image", "model", "model_override"])
        choices, options = fields["optional"]["model"]
        self.assertIn("text", choices)
        self.assertEqual(options["default"], "krea-qwen27b")
        model, override = self.describe.define_schema().inputs[-2:]
        self.assertTrue(model.optional and override.optional and override.force_input)
        self.assertEqual(model.default, "krea-qwen27b")
        self.assertIn("vision", model.options)
        self.assertNotIn("text", model.options)

    def test_saved_positional_inputs_keep_default_and_image(self):
        self.assertEqual(self.prompt.rewrite("p", "i", 384, self.image), ("ok",))
        self.assertEqual(
            self.post.call_args.args[0], "http://127.0.0.1:18200/v1/chat/completions"
        )
        payload = self.post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "krea-qwen27b")
        self.assertEqual(payload["messages"][1]["content"][1]["type"], "image_url")
        self.chat.validate_model.assert_called_once_with(
            "krea-qwen27b", vision_required=True
        )

    def test_stage_chain_only_sends_image_to_description(self):
        for middle in ("writer", "alternate"):
            self.post.reset_mock()
            description = self.describe.execute(
                {"image_1": self.image},
                "p",
                "describe",
                384,
                model_override="vision",
            )[0]
            (enhanced,) = self.prompt.rewrite(
                description, "expand", 384, model_override=middle
            )
            self.prompt.rewrite(enhanced, "format", 384, model_override="formatter")
            payloads = [call.kwargs["json"] for call in self.post.call_args_list]
            self.assertEqual(
                [p["model"] for p in payloads], ["vision", middle, "formatter"]
            )
            messages = [p["messages"][1]["content"] for p in payloads]
            self.assertEqual(
                [[item["type"] for item in msg] for msg in messages],
                [["text", "image_url"], ["text"], ["text"]],
            )
            self.assertEqual([msg[0]["text"] for msg in messages], ["p", "ok", "ok"])

    def test_independent_text_choices_and_connected_override(self):
        self.prompt.rewrite("p", "i", 384, model="text")
        self.assertEqual(self.post.call_args.kwargs["json"]["model"], "text")
        self.chat.validate_model.assert_called_once_with("text", vision_required=False)
        self.prompt.rewrite("p", "i", 384, model="vision", model_override="text")
        self.assertEqual(self.post.call_args.kwargs["json"]["model"], "text")

    def test_image_slots_keep_order_and_override(self):
        result = self.describe.execute(
            {"image_4": self.image, "image_1": self.image},
            "p",
            "i",
            384,
            model="krea-qwen27b",
            model_override="vision",
        )
        self.assertEqual(result, ("ok", "", "", "ok", ""))
        self.assertEqual(
            [call.kwargs["json"]["model"] for call in self.post.call_args_list],
            ["vision", "vision"],
        )

    def test_rejects_incompatible_override_before_post(self):
        self.chat.validate_model.side_effect = ValueError("image support unavailable")
        with self.assertRaisesRegex(RuntimeError, "image_3: .*image support"):
            self.describe.execute(
                {"image_3": self.image}, "p", "i", 384, model_override="text"
            )
        self.chat.validate_model.assert_called_once_with("text", vision_required=True)
        self.post.assert_not_called()

    def test_standalone_install_keeps_old_model_only(self):
        self.registry.clear()
        self.assertEqual(self.prompt.rewrite("p", "i", 384), ("ok",))
        with self.assertRaisesRegex(ValueError, "LlamaCppChat"):
            self.prompt.rewrite("p", "i", 384, model="unverified")
        self.post.assert_called_once()

    def test_stale_dropdown_does_not_block_a_connected_override(self):
        self.assertTrue(self.prompt.VALIDATE_INPUTS(model="removed"))
        self.assertTrue(self.describe.validate_inputs(model="removed"))
        self.prompt.rewrite("p", "i", 384, model="removed", model_override="text")
        self.describe.execute(
            {"image_2": self.image},
            "p",
            "i",
            384,
            model="removed",
            model_override="vision",
        )
        self.assertEqual(
            [call.kwargs["json"]["model"] for call in self.post.call_args_list],
            ["text", "vision"],
        )
        self.chat.validate_model.side_effect = ValueError("unavailable")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.prompt.rewrite("p", "i", 384, model="removed")
        self.assertEqual(self.post.call_count, 2)

    def test_rejects_image_without_callable_validator_before_encoding_or_post(self):
        cases = (
            ("missing", None),
            ("older", SimpleNamespace(SERVER="http://127.0.0.1:18200")),
            (
                "noncallable",
                SimpleNamespace(SERVER="http://127.0.0.1:18200", validate_model=True),
            ),
            (
                "none",
                SimpleNamespace(SERVER="http://127.0.0.1:18200", validate_model=None),
            ),
        )
        for name, chat in cases:
            with self.subTest(case=name):
                self.registry.clear()
                if chat is not None:
                    self.registry["LlamaCppChat"] = chat
                self.post.reset_mock()
                self.image[0].detach.reset_mock()
                for model in ("krea-qwen27b", "vision"):
                    with self.assertRaisesRegex(
                        ValueError, "LlamaCppChat.*validate_model"
                    ):
                        self.prompt.rewrite("p", "i", 384, self.image, model=model)
                with self.assertRaisesRegex(
                    RuntimeError, "image_1: .*LlamaCppChat.*validate_model"
                ) as ctx:
                    self.describe.execute({"image_1": self.image}, "p", "i", 384)
                self.assertIsInstance(ctx.exception.__cause__, ValueError)
                with self.assertRaisesRegex(
                    RuntimeError, "image_2: .*LlamaCppChat.*validate_model"
                ) as ctx:
                    self.describe.execute(
                        {"image_2": self.image},
                        "p",
                        "i",
                        384,
                        model_override="vision",
                    )
                self.assertIsInstance(ctx.exception.__cause__, ValueError)
                self.image[0].detach.assert_not_called()
                self.post.assert_not_called()

    def test_rejects_image_when_validator_raises_before_encoding_or_post(self):
        for exc in (
            ValueError("image support unavailable"),
            RuntimeError("Cannot verify Spark model"),
        ):
            with self.subTest(error=type(exc).__name__):
                self.chat.validate_model.reset_mock()
                self.chat.validate_model.side_effect = exc
                self.post.reset_mock()
                self.image[0].detach.reset_mock()
                with self.assertRaises(type(exc)):
                    self.prompt.rewrite("p", "i", 384, self.image)
                with self.assertRaises(RuntimeError) as ctx:
                    self.describe.execute({"image_1": self.image}, "p", "i", 384)
                self.assertIsInstance(ctx.exception.__cause__, type(exc))
                self.image[0].detach.assert_not_called()
                self.post.assert_not_called()

    def test_validator_returning_none_allows_approved_image(self):
        self.chat.validate_model.return_value = None
        self.assertEqual(self.prompt.rewrite("p", "i", 384, self.image), ("ok",))
        self.chat.validate_model.assert_called_once_with(
            "krea-qwen27b", vision_required=True
        )
        self.post.assert_called_once()

    def test_legacy_text_only_default_preserved_without_callable_validator(self):
        cases = (
            ("missing", None),
            ("older", SimpleNamespace(SERVER="http://127.0.0.1:18200")),
            (
                "noncallable",
                SimpleNamespace(
                    SERVER="http://127.0.0.1:18200", validate_model="invalid"
                ),
            ),
        )
        for name, chat in cases:
            with self.subTest(case=name):
                self.registry.clear()
                if chat is not None:
                    self.registry["LlamaCppChat"] = chat
                self.post.reset_mock()
                self.assertEqual(self.prompt.rewrite("p", "i", 384), ("ok",))
                self.post.assert_called_once_with(
                    "http://127.0.0.1:18200/v1/chat/completions",
                    json={
                        "model": "krea-qwen27b",
                        "messages": [
                            {"role": "system", "content": "i"},
                            {"role": "user", "content": [{"type": "text", "text": "p"}]},
                        ],
                        "max_tokens": 384,
                        "temperature": 0.4,
                        "reasoning_effort": "none",
                    },
                    timeout=(3, 300),
                    allow_redirects=False,
                )
                with self.assertRaisesRegex(
                    ValueError, "LlamaCppChat.*validate_model"
                ):
                    self.prompt.rewrite("p", "i", 384, model="unverified")
                self.post.assert_called_once()
