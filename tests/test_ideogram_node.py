"""Offline mock unit tests for LlamaCppIdeogramEncode."""

import http.client
import importlib.util
import json
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
NODE_DIR = ROOT / "node_library" / "language" / "llama_cpp_chat"
MODULE_PATH = NODE_DIR / "ideogram_encode.py"
PKG_NAME = "_test_llama_cpp_chat_ideogram"


def _load_ideogram_encode():
    saved = {
        name: sys.modules.get(name)
        for name in (
            PKG_NAME,
            f"{PKG_NAME}.ideogram_tokens",
            f"{PKG_NAME}.ideogram_wire",
            f"{PKG_NAME}.ideogram_encode",
        )
    }

    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(NODE_DIR)]

    tokens_stub = types.ModuleType(f"{PKG_NAME}.ideogram_tokens")
    tokens_stub.token_ids = lambda text: [1]

    wire_stub = types.ModuleType(f"{PKG_NAME}.ideogram_wire")
    wire_stub.fetch = lambda model, tokens: torch.zeros(
        (1, len(tokens), 53248), dtype=torch.float32
    )

    sys.modules[PKG_NAME] = pkg
    sys.modules[f"{PKG_NAME}.ideogram_tokens"] = tokens_stub
    sys.modules[f"{PKG_NAME}.ideogram_wire"] = wire_stub

    try:
        spec = importlib.util.spec_from_file_location(
            f"{PKG_NAME}.ideogram_encode", MODULE_PATH
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {MODULE_PATH}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{PKG_NAME}.ideogram_encode"] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


ideogram_encode = _load_ideogram_encode()
LlamaCppIdeogramEncode = ideogram_encode.LlamaCppIdeogramEncode


class TestLlamaCppIdeogramEncode(unittest.TestCase):
    def test_node_metadata_and_no_forced_cache_change(self):
        self.assertEqual(LlamaCppIdeogramEncode.CATEGORY, "text/llama.cpp")
        self.assertEqual(LlamaCppIdeogramEncode.FUNCTION, "encode")
        self.assertEqual(LlamaCppIdeogramEncode.RETURN_TYPES, ("CONDITIONING",))
        self.assertEqual(LlamaCppIdeogramEncode.RETURN_NAMES, ("conditioning",))

        input_types = LlamaCppIdeogramEncode.INPUT_TYPES()
        required = input_types["required"]
        optional = input_types.get("optional", {})
        self.assertIn("text", required)
        self.assertIn("model", required)
        self.assertEqual(required["model"][1]["default"], ideogram_encode.DEFAULT_MODEL)
        self.assertEqual(
            optional.get("load_model_if_needed"),
            ("BOOLEAN", {"default": False}),
        )

        self.assertNotIn("seed", required)
        self.assertNotIn("seed", optional)
        self.assertFalse(getattr(LlamaCppIdeogramEncode, "NOT_IDEMPOTENT", False))
        if hasattr(LlamaCppIdeogramEncode, "IS_CHANGED"):
            first = LlamaCppIdeogramEncode.IS_CHANGED(
                "hello", ideogram_encode.DEFAULT_MODEL
            )
            second = LlamaCppIdeogramEncode.IS_CHANGED(
                "hello", ideogram_encode.DEFAULT_MODEL
            )
            self.assertEqual(first, second)
            if isinstance(first, float):
                self.assertFalse(math.isnan(first))

    def test_encode_returns_conditioning_with_extras_metadata(self):
        fake_tokens = [151644, 872, 198, 9906, 151645]
        expected_cond = torch.arange(
            len(fake_tokens) * 53248, dtype=torch.float32
        ).reshape(1, len(fake_tokens), 53248)

        with (
            patch.object(
                ideogram_encode.ideogram_tokens, "token_ids", return_value=fake_tokens
            ) as mock_tok,
            patch.object(
                ideogram_encode.ideogram_wire, "fetch", return_value=expected_cond
            ) as mock_fetch,
        ):
            result = LlamaCppIdeogramEncode().encode(
                "hello", model=" qwen3-vl-8b-abliterated-q4 "
            )

        mock_tok.assert_called_once_with("hello")
        mock_fetch.assert_called_once_with(
            "qwen3-vl-8b-abliterated-q4", fake_tokens, load_model_if_needed=False
        )

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 1)
        conditioning = result[0]
        self.assertIsInstance(conditioning, list)
        self.assertEqual(len(conditioning), 1)

        cond, extras = conditioning[0]
        self.assertIsInstance(cond, torch.Tensor)
        self.assertEqual(tuple(cond.shape), (1, len(fake_tokens), 53248))
        self.assertEqual(cond.dtype, torch.float32)
        self.assertEqual(cond.device.type, "cpu")
        self.assertTrue(cond.is_contiguous())
        self.assertTrue(torch.isfinite(cond).all())
        self.assertTrue(torch.equal(cond, expected_cond))

        self.assertIsInstance(extras, dict)
        self.assertEqual(set(extras.keys()), {"pooled_output", "attention_mask"})
        self.assertIsNone(extras["pooled_output"])
        mask = extras["attention_mask"]
        self.assertIsInstance(mask, torch.Tensor)
        self.assertEqual(tuple(mask.shape), (1, len(fake_tokens)))
        self.assertEqual(mask.dtype, torch.long)
        self.assertTrue(
            torch.equal(mask, torch.ones((1, len(fake_tokens)), dtype=torch.long))
        )

    def test_encode_default_model_and_non_contiguous_tensor(self):
        fake_tokens = [10, 20, 30]
        base = torch.arange(6 * 53248, dtype=torch.float32).reshape(1, 6, 53248)
        non_contig = base[:, ::2, :]
        self.assertFalse(non_contig.is_contiguous())

        with (
            patch.object(
                ideogram_encode.ideogram_tokens, "token_ids", return_value=fake_tokens
            ),
            patch.object(
                ideogram_encode.ideogram_wire, "fetch", return_value=non_contig
            ) as mock_fetch,
        ):
            (conditioning,) = LlamaCppIdeogramEncode().encode("prompt")

        mock_fetch.assert_called_once_with(
            ideogram_encode.DEFAULT_MODEL, fake_tokens, load_model_if_needed=False
        )
        cond, _ = conditioning[0]
        self.assertTrue(cond.is_contiguous())
        self.assertTrue(torch.equal(cond, non_contig))

    def test_encode_rejects_invalid_text_and_model(self):
        with (
            patch.object(ideogram_encode.ideogram_tokens, "token_ids") as mock_tok,
            patch.object(ideogram_encode.ideogram_wire, "fetch") as mock_fetch,
        ):
            node = LlamaCppIdeogramEncode()
            for bad_text in (None, 123):
                with self.assertRaises(TypeError):
                    node.encode(bad_text)
            for bad_model in ("", "   ", None, 42):
                with self.assertRaises(ValueError):
                    node.encode("hello", model=bad_model)
            for bad_flag in ("true", 1, None):
                with self.assertRaises(TypeError):
                    node.encode("hello", load_model_if_needed=bad_flag)

        mock_tok.assert_not_called()
        mock_fetch.assert_not_called()

    def test_encode_rejects_invalid_token_counts(self):
        node = LlamaCppIdeogramEncode()
        for bad_tokens in ([], [1] * 513, "not-a-sequence"):
            with (
                patch.object(
                    ideogram_encode.ideogram_tokens,
                    "token_ids",
                    return_value=bad_tokens,
                ),
                patch.object(ideogram_encode.ideogram_wire, "fetch") as mock_fetch,
            ):
                with self.assertRaises(ValueError):
                    node.encode("hello")
                mock_fetch.assert_not_called()

    def test_encode_rejects_invalid_wire_tensor(self):
        fake_tokens = [1, 2, 3, 4]
        node = LlamaCppIdeogramEncode()

        with (
            patch.object(
                ideogram_encode.ideogram_tokens, "token_ids", return_value=fake_tokens
            ),
            patch.object(ideogram_encode.ideogram_wire, "fetch", return_value=[[0.0]]),
            self.assertRaises(TypeError),
        ):
            node.encode("hello")

        bad_tensors = [
            torch.zeros((1, 4, 2560), dtype=torch.float32),
            torch.zeros((1, 3, 53248), dtype=torch.float32),
            torch.zeros((1, 4, 53248), dtype=torch.float16),
            torch.full((1, 4, 53248), float("nan"), dtype=torch.float32),
            torch.full((1, 4, 53248), float("inf"), dtype=torch.float32),
        ]
        for tensor in bad_tensors:
            with (
                patch.object(
                    ideogram_encode.ideogram_tokens,
                    "token_ids",
                    return_value=fake_tokens,
                ),
                patch.object(
                    ideogram_encode.ideogram_wire, "fetch", return_value=tensor
                ),
                self.assertRaises(ValueError),
            ):
                node.encode("hello")

    def test_encode_propagates_tokenizer_and_wire_errors(self):
        node = LlamaCppIdeogramEncode()

        with (
            patch.object(
                ideogram_encode.ideogram_tokens,
                "token_ids",
                side_effect=ValueError("bad prompt"),
            ),
            patch.object(ideogram_encode.ideogram_wire, "fetch") as mock_fetch,
        ):
            with self.assertRaisesRegex(ValueError, "bad prompt"):
                node.encode("hello")
            mock_fetch.assert_not_called()

        with (
            patch.object(
                ideogram_encode.ideogram_tokens, "token_ids", return_value=[1, 2]
            ),
            patch.object(
                ideogram_encode.ideogram_wire,
                "fetch",
                side_effect=ConnectionError("router down"),
            ),
            self.assertRaisesRegex(ConnectionError, "router down"),
        ):
            node.encode("hello")

    def test_independent_chat_and_encoder_model_separation(self):
        fake_tokens = [151644, 872, 198, 9906, 151645]
        expected_cond = torch.zeros((1, len(fake_tokens), 53248), dtype=torch.float32)

        with (
            patch.object(
                ideogram_encode.ideogram_tokens, "token_ids", return_value=fake_tokens
            ) as mock_tok,
            patch.object(
                ideogram_encode.ideogram_wire, "fetch", return_value=expected_cond
            ) as mock_fetch,
        ):
            # Planner chat model (e.g. an uncensored chat model) is independent;
            # LlamaCppIdeogramEncode passes only its configured encoder model + tokens.
            node = LlamaCppIdeogramEncode()
            node.encode("refined caption", model="qwen3-vl-8b-abliterated-q4")

        mock_tok.assert_called_once_with("refined caption")
        mock_fetch.assert_called_once_with(
            "qwen3-vl-8b-abliterated-q4", fake_tokens, load_model_if_needed=False
        )

    def test_orchestration_boundary_chat_then_ideogram_encode(self):
        pkg_name = "_test_llama_cpp_chat_orch"
        module_names = (
            "aiohttp",
            "PIL",
            "PIL.Image",
            "requests",
            "comfy_api",
            "comfy_api.latest",
            "comfy_execution",
            "comfy_execution.graph",
            "nodes",
            "server",
            pkg_name,
            f"{pkg_name}.ideogram_tokens",
            f"{pkg_name}.ideogram_wire",
            f"{pkg_name}.ideogram_encode",
            f"{pkg_name}.generation_metadata",
        )
        saved = {name: sys.modules.get(name) for name in module_names}

        # Minimal ComfyUI / dependency stubs for loading __init__.py offline.
        aiohttp_mod = types.ModuleType("aiohttp")
        aiohttp_mod.ClientError = Exception
        aiohttp_mod.ClientSession = MagicMock()
        aiohttp_mod.ClientTimeout = MagicMock()
        aiohttp_mod.web = types.SimpleNamespace(json_response=MagicMock())

        pil_mod = types.ModuleType("PIL")
        pil_image_mod = types.ModuleType("PIL.Image")
        pil_mod.Image = pil_image_mod

        chat_requests: list[tuple[str, str, dict | None]] = []

        class _FakeResponse:
            def __init__(self, status_code: int, payload: dict):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self._payload = payload
                self.text = json.dumps(payload)

            def raise_for_status(self):
                if not self.ok:
                    raise RuntimeError(f"HTTP {self.status_code}")

            def json(self):
                return self._payload

        class _FakeSession:
            def __init__(self):
                self.trust_env = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, url, **kwargs):
                chat_requests.append(("GET", url, None))
                return _FakeResponse(
                    200,
                    {
                        "data": [
                            {"id": "chat-model-a", "status": {"value": "unloaded"}},
                            {"id": "encoder-model-b", "status": {"value": "unloaded"}},
                        ]
                    },
                )

            def post(self, url, json=None, **kwargs):
                chat_requests.append(("POST", url, json))
                if url.endswith("/models/load"):
                    return _FakeResponse(200, {})
                if url.endswith("/v1/chat/completions"):
                    return _FakeResponse(
                        200,
                        {
                            "choices": [
                                {
                                    "message": {"content": "refined cat prompt"},
                                    "finish_reason": "stop",
                                }
                            ]
                        },
                    )
                raise AssertionError(f"Unexpected requests POST {url}")

        requests_mod = types.ModuleType("requests")
        requests_mod.Session = _FakeSession
        requests_mod.RequestException = Exception

        class _FakeComfyNode:
            pass

        comfy_io_mod = types.SimpleNamespace(
            ComfyNode=_FakeComfyNode,
            Schema=lambda **kw: kw,
            Combo=types.SimpleNamespace(Input=lambda *a, **kw: ("COMBO", kw)),
            String=types.SimpleNamespace(
                Input=lambda *a, **kw: ("STRING", kw),
                Output=lambda *a, **kw: ("STRING",),
            ),
            Int=types.SimpleNamespace(Input=lambda *a, **kw: ("INT", kw)),
            Float=types.SimpleNamespace(Input=lambda *a, **kw: ("FLOAT", kw)),
            Image=types.SimpleNamespace(Input=lambda *a, **kw: ("IMAGE", kw)),
            NodeOutput=lambda *args: args,
        )
        comfy_api_mod = types.ModuleType("comfy_api")
        comfy_api_latest_mod = types.ModuleType("comfy_api.latest")
        comfy_api_latest_mod.io = comfy_io_mod
        comfy_api_latest_mod.ui = types.SimpleNamespace()

        comfy_exec_mod = types.ModuleType("comfy_execution")
        comfy_exec_graph_mod = types.ModuleType("comfy_execution.graph")
        comfy_exec_graph_mod.ExecutionBlocker = MagicMock()

        nodes_mod = types.ModuleType("nodes")
        nodes_mod.SaveImage = object

        class _FakePromptServer:
            class _Routes:
                @staticmethod
                def get(_path):
                    return lambda fn: fn

            instance = types.SimpleNamespace(routes=_Routes())

        server_mod = types.ModuleType("server")
        server_mod.PromptServer = _FakePromptServer

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(NODE_DIR)]

        tokens_stub = types.ModuleType(f"{pkg_name}.ideogram_tokens")
        tokens_stub.token_ids = lambda text: [151644, 872, 198, 9906]

        sys.modules.update(
            {
                "aiohttp": aiohttp_mod,
                "PIL": pil_mod,
                "PIL.Image": pil_image_mod,
                "requests": requests_mod,
                "comfy_api": comfy_api_mod,
                "comfy_api.latest": comfy_api_latest_mod,
                "comfy_execution": comfy_exec_mod,
                "comfy_execution.graph": comfy_exec_graph_mod,
                "nodes": nodes_mod,
                "server": server_mod,
                pkg_name: pkg,
                f"{pkg_name}.ideogram_tokens": tokens_stub,
            }
        )

        try:
            # Load __init__.py (real package entry) and its real ideogram_wire/encode.
            init_spec = importlib.util.spec_from_file_location(
                pkg_name, NODE_DIR / "__init__.py"
            )
            assert init_spec is not None and init_spec.loader is not None
            init_mod = importlib.util.module_from_spec(init_spec)
            sys.modules[pkg_name] = init_mod

            # Patch requests.Session.get during module import (available_models()).
            with patch.object(
                _FakeSession,
                "get",
                return_value=_FakeResponse(
                    200, {"data": [{"id": "chat-model-a"}, {"id": "encoder-model-b"}]}
                ),
            ):
                init_spec.loader.exec_module(init_mod)
            chat_requests.clear()

            # Step 1: LlamaCppChat uses only chat-model-a (never encoder-model-b).
            chat_get_seq = iter(
                [
                    _FakeResponse(
                        200,
                        {
                            "data": [
                                {"id": "chat-model-a", "status": {"value": "unloaded"}},
                                {
                                    "id": "encoder-model-b",
                                    "status": {"value": "unloaded"},
                                },
                            ]
                        },
                    ),
                    _FakeResponse(
                        200,
                        {
                            "data": [
                                {"id": "chat-model-a", "status": {"value": "loaded"}},
                                {
                                    "id": "encoder-model-b",
                                    "status": {"value": "unloaded"},
                                },
                            ]
                        },
                    ),
                ]
            )
            with patch.object(
                _FakeSession, "get", side_effect=lambda *a, **kw: next(chat_get_seq)
            ):
                chat_out, _timing = init_mod.LlamaCppChat.execute(
                    model="chat-model-a",
                    prompt="a cat",
                    instructions="refine",
                    max_tokens=64,
                    temperature=0.4,
                )
            self.assertEqual(chat_out, "refined cat prompt")
            chat_load_posts = [
                body
                for m, url, body in chat_requests
                if m == "POST" and url.endswith("/models/load")
            ]
            self.assertEqual(chat_load_posts, [{"model": "chat-model-a"}])

            # Step 2a: LlamaCppIdeogramEncode with load_model_if_needed=False fails on 400 without loading.
            wire_calls_off: list[tuple[str, str, str | None]] = []

            def _make_conn_off(_host, _port, timeout=None):
                conn = MagicMock()

                def _req(method, path, body=None, headers=None):
                    wire_calls_off.append(
                        (method, path, body.decode("utf-8") if body else None)
                    )

                resp = MagicMock(status=400)
                resp.getheader.return_value = None
                resp.read.return_value = json.dumps(
                    {"message": "model is not loaded"}
                ).encode("utf-8")
                conn.request.side_effect = _req
                conn.getresponse.return_value = resp
                return conn

            enc_node = init_mod.LlamaCppIdeogramEncode()
            with (
                patch.object(http.client, "HTTPConnection", side_effect=_make_conn_off),
                self.assertRaises(RuntimeError) as err_ctx,
            ):
                enc_node.encode(
                    text=chat_out,
                    model="encoder-model-b",
                    load_model_if_needed=False,
                )
            self.assertIn("autoload=false", str(err_ctx.exception))
            self.assertEqual(
                [(m, p) for m, p, _ in wire_calls_off], [("POST", "/ideogram/encode")]
            )

            # Step 2b: LlamaCppIdeogramEncode with load_model_if_needed=True loads/encodes only encoder-model-b.
            wire_calls_on: list[tuple[str, str, str | None]] = []
            raw_tensor = (
                torch.zeros((13, 4, 4096), dtype=torch.float32).numpy().tobytes()
            )
            responses_on = iter(
                [
                    (
                        200,
                        json.dumps(
                            {
                                "data": [
                                    {
                                        "id": "chat-model-a",
                                        "status": {"value": "loaded"},
                                    },
                                    {
                                        "id": "encoder-model-b",
                                        "status": {"value": "unloaded"},
                                    },
                                ]
                            }
                        ).encode("utf-8"),
                        "application/json",
                        None,
                    ),
                    (200, b"{}", "application/json", None),
                    (
                        200,
                        json.dumps(
                            {
                                "data": [
                                    {
                                        "id": "chat-model-a",
                                        "status": {"value": "loaded"},
                                    },
                                    {
                                        "id": "encoder-model-b",
                                        "status": {"value": "loaded"},
                                    },
                                ]
                            }
                        ).encode("utf-8"),
                        "application/json",
                        None,
                    ),
                    (
                        200,
                        raw_tensor,
                        "application/octet-stream",
                        str(len(raw_tensor)),
                    ),
                ]
            )

            def _make_conn_on(_host, _port, timeout=None):
                conn = MagicMock()

                def _req(method, path, body=None, headers=None):
                    wire_calls_on.append(
                        (method, path, body.decode("utf-8") if body else None)
                    )

                st, payload_bytes, ct, cl = next(responses_on)
                resp = MagicMock(status=st)
                resp.getheader.side_effect = lambda name, default=None: (
                    ct
                    if name.lower() == "content-type"
                    else (cl if name.lower() == "content-length" else default)
                )
                resp.read.side_effect = lambda n=-1: (
                    payload_bytes[:n] if n >= 0 else payload_bytes
                )
                conn.request.side_effect = _req
                conn.getresponse.return_value = resp
                return conn

            with patch.object(http.client, "HTTPConnection", side_effect=_make_conn_on):
                (cond_out,) = enc_node.encode(
                    text=chat_out,
                    model="encoder-model-b",
                    load_model_if_needed=True,
                )

            self.assertEqual(tuple(cond_out[0][0].shape), (1, 4, 53248))
            self.assertEqual(
                [(m, p) for m, p, _ in wire_calls_on],
                [
                    ("GET", "/v1/models"),
                    ("POST", "/models/load"),
                    ("GET", "/v1/models"),
                    ("POST", "/ideogram/encode"),
                ],
            )
            load_body = json.loads(wire_calls_on[1][2] or "{}")
            encode_body = json.loads(wire_calls_on[3][2] or "{}")
            self.assertEqual(load_body, {"model": "encoder-model-b"})
            self.assertEqual(encode_body["model"], "encoder-model-b")
            self.assertNotIn("/models/unload", [p for _, p, _ in wire_calls_on])
        finally:
            for name, original in saved.items():
                if original is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = original


if __name__ == "__main__":
    unittest.main()
