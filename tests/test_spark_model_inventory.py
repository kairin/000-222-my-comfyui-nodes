"""Exercise the actual node module with a simulated editor and router."""
import asyncio
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import requests


def load_chat():
    api = MagicMock()
    api.ComfyNode = object
    api.NodeOutput = lambda *args: args
    path = Path(__file__).resolve().parents[1] / "node_library/language/llama_cpp_chat/__init__.py"
    spec = importlib.util.spec_from_file_location("spark_test_chat", path)
    chat = importlib.util.module_from_spec(spec)
    modules = {
        spec.name: chat,
        "comfy_api.latest": SimpleNamespace(io=api, ui=MagicMock()),
        "comfy_execution.graph": MagicMock(),
        "nodes": SimpleNamespace(SaveImage=object),
        "server": SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(routes=SimpleNamespace(get=lambda path: lambda fn: fn)))),
        "spark_test_chat.ideogram_encode": MagicMock(),
    }
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(chat)
    return chat


class SparkInventoryTests(unittest.TestCase):
    def setUp(self):
        self.chat = load_chat()
        self.data = {"data": [
            {"id": "writer", "architecture": {"input_modalities": ["text"]},
             "status": {"value": "loaded"}},
            {"id": "unknown"},
            {"id": "krea-qwen27b", "architecture": {"input_modalities": ["text", "image"]}},
            {"id": "audio", "architecture": {"input_modalities": ["audio"]}},
        ]}
        session = patch.object(requests, "Session")
        self.http = session.start().return_value.__enter__.return_value
        self.addCleanup(session.stop)
        self.http.get.return_value.json.return_value = self.data

    def test_inventory_is_read_only_and_vision_is_explicit(self):
        info = self.chat.editor_inventory(self.chat.fetch_models())
        self.assertEqual(info["vision_models"], ["krea-qwen27b"])
        self.assertEqual([m["id"] for m in info["models"]], ["krea-qwen27b", "unknown", "writer"])
        self.assertEqual(info["models"][-1]["status"], "loaded")
        self.http.post.assert_not_called()
        self.http.get.assert_called_once_with(self.chat.SERVER + "/v1/models", timeout=3, allow_redirects=False)

    def test_stage_resolution_and_unused_output(self):
        stage = self.chat.NODE_CLASS_MAPPINGS["SparkPromptModels"]()
        choices = stage.INPUT_TYPES()["required"]
        inherit = self.chat.INHERIT
        self.assertEqual(choices["description_model"][0], [inherit, "krea-qwen27b"])
        self.assertEqual(stage.select("writer", "removed", inherit, "custom"), ("removed", "writer", "custom"))
        self.http.post.assert_not_called()

    def test_invalid_selection_fails_before_dispatch(self):
        for model in ("unknown", "writer", "removed"):
            with self.assertRaisesRegex(ValueError, model):
                self.chat.validate_model(model, vision_required=True)
        with self.assertRaisesRegex(ValueError, "removed"):
            self.chat.LlamaCppChat.execute("writer", "test", "", 10, 0.1, benchmark_model="removed")
        self.http.post.assert_not_called()

    def test_override_and_skip(self):
        self.chat.LlamaCppChat.execute("removed", "test", "", 10, 0.1, benchmark_model="Skip")
        self.http.get.assert_not_called()
        self.http.post.return_value.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        self.chat.LlamaCppChat.execute("removed", "test", "", 10, 0.1, benchmark_model="writer")
        self.assertEqual(self.http.post.call_args.kwargs["json"]["model"], "writer")
        self.assertEqual(self.http.post.call_count, 1)

    def test_outage_and_recovery(self):
        self.http.get.side_effect = requests.Timeout()
        with self.assertRaisesRegex(RuntimeError, "writer"):
            self.chat.validate_model("writer")
        self.http.get.side_effect = None
        self.chat.validate_model("writer")
        self.http.post.assert_not_called()

    def test_refresh_route_returns_capabilities_or_stale_status(self):
        with patch.object(self.chat, "ClientSession") as client:
            session = client.return_value.__aenter__.return_value
            session.get = MagicMock()
            response = session.get.return_value.__aenter__.return_value
            response.raise_for_status = MagicMock()
            response.json = AsyncMock(return_value=self.data)
            result = asyncio.run(self.chat.benchmark_models(None))
            self.assertEqual(json.loads(result.body)["vision_models"], ["krea-qwen27b"])
            response.json.return_value = {}
            self.assertEqual(asyncio.run(self.chat.benchmark_models(None)).status, 503)
            session.post.assert_not_called()

    def test_malformed_inventory(self):
        for payload in (None, {}, {"data": [None]}, {"data": [{"id": "x"}] * 2}):
            with self.assertRaises((TypeError, ValueError)):
                self.chat.inventory(payload)
