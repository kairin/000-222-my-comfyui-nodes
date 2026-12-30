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

    def test_status_normalization_for_model_status_and_editor_inventory(self):
        unknown_rows = (
            None,
            "bad",
            {},
            {"status": None},
            {"status": "loaded"},
            {"status": {}},
            {"status": {"value": None}},
            {"status": {"value": ""}},
            {"status": {"value": "   "}},
            {"status": {"value": 123}},
            {"status": {"value": True}},
            {"status": {"value": ["loaded"]}},
        )
        for row in unknown_rows:
            with self.subTest(row=row):
                self.assertEqual(self.chat.model_status(row), "unknown")
        self.assertEqual(self.chat.model_status({"status": {"value": " Loaded "}}), "loaded")
        self.assertEqual(self.chat.model_status({"status": {"value": " FAILED "}}), "failed")

        payload = {
            "data": [
                {"id": "null-value", "status": {"value": None}},
                {"id": "empty-value", "status": {"value": ""}},
                {"id": "space-value", "status": {"value": "   "}},
                {"id": "int-value", "status": {"value": 42}},
                {"id": "bool-value", "status": {"value": False}},
                {"id": "missing-status"},
                {"id": "null-status", "status": None},
                {"id": "str-status", "status": "loaded"},
                {"id": "padded-loaded", "status": {"value": " Loaded "}},
            ]
        }
        info = self.chat.editor_inventory(self.chat.inventory(payload))
        by_id = {entry["id"]: entry["status"] for entry in info["models"]}
        for name in (
            "null-value",
            "empty-value",
            "space-value",
            "int-value",
            "bool-value",
            "missing-status",
            "null-status",
            "str-status",
        ):
            self.assertEqual(by_id[name], "unknown")
        self.assertEqual(by_id["padded-loaded"], "loaded")

    def test_loaded_status_with_whitespace_and_case_skips_model_load(self):
        self.http.get.return_value.json.return_value = {
            "data": [
                {
                    "id": "writer",
                    "architecture": {"input_modalities": ["text"]},
                    "status": {"value": " Loaded "},
                }
            ]
        }
        self.http.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "ok"}}]
        }
        with patch.object(
            self.chat.time, "sleep", side_effect=AssertionError("unexpected load poll")
        ):
            text, timing = self.chat.LlamaCppChat.execute("writer", "test", "", 10, 0.1)
        self.assertEqual(text, "ok")
        self.assertTrue(json.loads(timing)["already_loaded"])
        self.assertEqual(self.http.post.call_count, 1)
        self.assertEqual(
            self.http.post.call_args.args[0],
            f"{self.chat.SERVER}/v1/chat/completions",
        )

    def test_null_to_loaded_status_transition_loads_once_and_completes(self):
        responses = [
            MagicMock(
                json=MagicMock(
                    return_value={
                        "data": [
                            {
                                "id": "writer",
                                "architecture": {"input_modalities": ["text"]},
                                "status": {"value": None},
                            }
                        ]
                    }
                )
            ),
            MagicMock(
                json=MagicMock(
                    return_value={"data": [{"id": "writer", "status": {"value": None}}]}
                )
            ),
            MagicMock(
                json=MagicMock(
                    return_value={"data": [{"id": "writer", "status": {"value": "loaded"}}]}
                )
            ),
        ]
        self.http.get.side_effect = responses
        self.http.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "ok"}}]
        }
        with patch.object(self.chat.time, "sleep") as sleep:
            text, timing = self.chat.LlamaCppChat.execute("writer", "test", "", 10, 0.1)
        self.assertEqual(text, "ok")
        self.assertFalse(json.loads(timing)["already_loaded"])
        sleep.assert_called_once_with(0.5)
        self.assertEqual(
            [call.args[0] for call in self.http.post.call_args_list],
            [f"{self.chat.SERVER}/models/load", f"{self.chat.SERVER}/v1/chat/completions"],
        )

    def test_malformed_and_missing_poll_status_recover_without_crashing(self):
        responses = [
            MagicMock(
                json=MagicMock(
                    return_value={
                        "data": [
                            {
                                "id": "writer",
                                "architecture": {"input_modalities": ["text"]},
                                "status": None,
                            }
                        ]
                    }
                )
            ),
            MagicMock(json=MagicMock(return_value={"data": []})),
            MagicMock(
                json=MagicMock(
                    return_value={"data": [None, {"id": "writer", "status": "bad"}]}
                )
            ),
            MagicMock(
                json=MagicMock(
                    return_value={"data": [{"id": "writer", "status": {"value": " Loaded "}}]}
                )
            ),
        ]
        self.http.get.side_effect = responses
        self.http.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "ok"}}]
        }
        with patch.object(self.chat.time, "sleep") as sleep:
            text, timing = self.chat.LlamaCppChat.execute("writer", "test", "", 10, 0.1)
        self.assertEqual(text, "ok")
        self.assertFalse(json.loads(timing)["already_loaded"])
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(
            [call.args[0] for call in self.http.post.call_args_list],
            [f"{self.chat.SERVER}/models/load", f"{self.chat.SERVER}/v1/chat/completions"],
        )

    def test_persistent_unknown_status_respects_600s_deadline_and_loads_once(self):
        for status_field in ({"value": None}, {"value": ""}, None):
            with self.subTest(status=status_field):
                self.http.post.reset_mock()
                self.http.get.side_effect = None
                self.http.get.return_value.json.return_value = {
                    "data": [
                        {
                            "id": "writer",
                            "architecture": {"input_modalities": ["text"]},
                            "status": status_field,
                        }
                    ]
                }
                start = 100.0
                now = [start]
                sleeps = []

                def fake_monotonic(clock=now):
                    return clock[0]

                def fake_sleep(seconds, clock=now, log=sleeps):
                    log.append(seconds)
                    clock[0] += seconds

                with (
                    patch.object(self.chat.time, "monotonic", side_effect=fake_monotonic),
                    patch.object(self.chat.time, "sleep", side_effect=fake_sleep),
                    self.assertRaisesRegex(
                        RuntimeError, r"Model writer did not load \(status: unknown\)\."
                    ),
                ):
                    self.chat.LlamaCppChat.execute("writer", "test", "", 10, 0.1)
                self.assertEqual(now[0] - start, 600.0)
                self.assertEqual(len(sleeps), 1200)
                self.assertTrue(all(step == 0.5 for step in sleeps))
                self.assertEqual(self.http.post.call_count, 1)
                self.assertEqual(
                    self.http.post.call_args.args[0],
                    f"{self.chat.SERVER}/models/load",
                )

    def test_terminal_error_and_failed_status_stop_without_generation(self):
        for raw_status in ("error", "failed", " Error ", "FAILED"):
            with self.subTest(status=raw_status):
                self.http.post.reset_mock()
                self.http.get.side_effect = [
                    MagicMock(
                        json=MagicMock(
                            return_value={
                                "data": [
                                    {
                                        "id": "writer",
                                        "architecture": {"input_modalities": ["text"]},
                                        "status": {"value": None},
                                    }
                                ]
                            }
                        )
                    ),
                    MagicMock(
                        json=MagicMock(
                            return_value={
                                "data": [
                                    {"id": "writer", "status": {"value": raw_status}}
                                ]
                            }
                        )
                    ),
                ]
                expected = raw_status.strip().lower()
                with (
                    patch.object(self.chat.time, "sleep") as sleep,
                    self.assertRaisesRegex(
                        RuntimeError, rf"Model writer did not load \(status: {expected}\)\."
                    ),
                ):
                    self.chat.LlamaCppChat.execute("writer", "test", "", 10, 0.1)
                sleep.assert_not_called()
                self.assertEqual(self.http.post.call_count, 1)
                self.assertEqual(
                    self.http.post.call_args.args[0],
                    f"{self.chat.SERVER}/models/load",
                )
