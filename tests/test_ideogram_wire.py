"""Offline unit tests for node_library/language/llama_cpp_chat/ideogram_wire.py."""

from __future__ import annotations

import http.client
import importlib.util
import json
import math
import struct
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
WIRE_PATH = ROOT / "node_library" / "language" / "llama_cpp_chat" / "ideogram_wire.py"


def _load_wire_module():
    spec = importlib.util.spec_from_file_location("ideogram_wire_under_test", WIRE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ideogram_wire = _load_wire_module()

EXPECTED_LAYERS = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36]
NUM_LAYERS = 13
HIDDEN_SIZE = 4096
BYTES_PER_TOKEN = NUM_LAYERS * HIDDEN_SIZE * 4


def _make_mock_response(
    *,
    status: int = 200,
    body: bytes = b"",
    content_type: str | None = "application/octet-stream",
    content_length: str | None = None,
    read_exc: Exception | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status = status

    def _getheader(name: str, default=None):
        key = name.lower()
        if key == "content-type":
            return content_type
        if key == "content-length":
            return content_length
        return default

    resp.getheader.side_effect = _getheader
    if read_exc is not None:
        resp.read.side_effect = read_exc
    else:
        resp.read.side_effect = lambda n=-1: body[:n] if n >= 0 else body
    return resp


def _make_mock_conn(resp: MagicMock) -> MagicMock:
    conn = MagicMock()
    conn.getresponse.return_value = resp
    return conn


class TestIdeogramWire(unittest.TestCase):
    def test_sentinel_interleaving_and_request_contract(self) -> None:
        tokens = [151644, 872, 198]
        n_tokens = len(tokens)

        # Build [13, T, 4096] little-endian float32 with exact integer sentinels (< 2^24).
        # sentinel(tap, tok, h) = tap * 1_000_000 + tok * 10_000 + h
        tap_idx = torch.arange(NUM_LAYERS, dtype=torch.int32)[:, None, None]
        tok_idx = torch.arange(n_tokens, dtype=torch.int32)[None, :, None]
        hid_idx = torch.arange(HIDDEN_SIZE, dtype=torch.int32)[None, None, :]
        expected_grid = (tap_idx * 1_000_000 + tok_idx * 10_000 + hid_idx).to(
            torch.float32
        )
        raw_payload = expected_grid.contiguous().numpy().tobytes()
        self.assertEqual(len(raw_payload), n_tokens * BYTES_PER_TOKEN)

        resp = _make_mock_response(
            status=200,
            body=raw_payload,
            content_type="application/octet-stream; charset=binary",
            content_length=str(len(raw_payload)),
        )
        conn = _make_mock_conn(resp)

        with patch.object(
            http.client, "HTTPConnection", return_value=conn
        ) as mock_http:
            out = ideogram_wire.fetch(
                "qwen3-vl-8b-abliterated-q4", tokens, timeout=15.0
            )

        mock_http.assert_called_once_with("127.0.0.1", 18200, timeout=15.0)
        conn.request.assert_called_once()
        method, path = conn.request.call_args.args[:2]
        kwargs = conn.request.call_args.kwargs
        self.assertEqual(method, "POST")
        self.assertEqual(path, "/ideogram/encode")
        self.assertEqual(
            kwargs["headers"],
            {
                "Content-Type": "application/json",
                "Accept": "application/octet-stream",
            },
        )
        sent_json = json.loads(kwargs["body"].decode("utf-8"))
        self.assertEqual(
            sent_json,
            {
                "model": "qwen3-vl-8b-abliterated-q4",
                "tokens": tokens,
                "layers": EXPECTED_LAYERS,
            },
        )
        conn.close.assert_called_once()

        self.assertEqual(out.shape, (1, n_tokens, NUM_LAYERS * HIDDEN_SIZE))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out.device.type, "cpu")
        self.assertTrue(out.is_contiguous())
        self.assertTrue(torch.isfinite(out).all())

        # Verify feature index = h * 13 + tap (interleaved, NOT tap-major concatenated).
        expected_interleaved = expected_grid.permute(1, 2, 0).reshape(
            1, n_tokens, NUM_LAYERS * HIDDEN_SIZE
        )
        self.assertTrue(torch.equal(out, expected_interleaved))
        # Spot-check specific indices: token 2, hidden 7, tap 12 -> feature 7*13 + 12 = 103
        self.assertEqual(out[0, 2, 7 * 13 + 12].item(), 12_020_007.0)
        # Token 1, hidden 0, tap 1 -> feature 0*13 + 1 = 1
        self.assertEqual(out[0, 1, 1].item(), 1_010_000.0)

    def test_rejects_non_finite_values(self) -> None:
        tokens = [42]
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            buf = bytearray(BYTES_PER_TOKEN)
            struct.pack_into("<f", buf, 123 * 4, bad_val)
            resp = _make_mock_response(status=200, body=bytes(buf))
            conn = _make_mock_conn(resp)
            with (
                patch.object(http.client, "HTTPConnection", return_value=conn),
                self.assertRaises(ValueError),
            ):
                ideogram_wire.fetch("qwen3-vl-8b-abliterated-q4", tokens)
            conn.close.assert_called_once()

    def test_rejects_truncated_and_oversized_payloads(self) -> None:
        tokens = [10, 20]
        expected_bytes = len(tokens) * BYTES_PER_TOKEN
        for bad_len in (0, expected_bytes - 4, expected_bytes + 4):
            resp = _make_mock_response(status=200, body=b"\x00" * bad_len)
            conn = _make_mock_conn(resp)
            with (
                patch.object(http.client, "HTTPConnection", return_value=conn),
                self.assertRaises(ValueError),
            ):
                ideogram_wire.fetch("qwen3-vl-8b-abliterated-q4", tokens)
            conn.close.assert_called_once()

    def test_rejects_invalid_content_length_header(self) -> None:
        tokens = [10]
        expected_bytes = BYTES_PER_TOKEN
        for bad_hdr in (
            "not-an-int",
            "-1",
            str(expected_bytes - 4),
            str(expected_bytes + 4),
            str(512 * BYTES_PER_TOKEN + 4),
        ):
            resp = _make_mock_response(
                status=200,
                body=b"\x00" * expected_bytes,
                content_length=bad_hdr,
            )
            conn = _make_mock_conn(resp)
            with (
                patch.object(http.client, "HTTPConnection", return_value=conn),
                self.assertRaises(ValueError),
            ):
                ideogram_wire.fetch("qwen3-vl-8b-abliterated-q4", tokens)
            resp.read.assert_not_called()
            conn.close.assert_called_once()

    def test_rejects_http_errors_redirects_and_bad_content_type(self) -> None:
        tokens = [1]
        for status in (301, 302, 307, 400, 404, 500, 503):
            resp = _make_mock_response(status=status, body=b"secret prompt leak")
            conn = _make_mock_conn(resp)
            with (
                patch.object(http.client, "HTTPConnection", return_value=conn),
                self.assertRaises(RuntimeError) as ctx,
            ):
                ideogram_wire.fetch("qwen3-vl-8b-abliterated-q4", tokens)
            err_msg = str(ctx.exception)
            self.assertNotIn("secret prompt leak", err_msg)
            if status == 404:
                self.assertIn("--host", err_msg)
                self.assertIn("127.0.0.1", err_msg)
                self.assertIn("::1", err_msg)
                self.assertIn("[::1]", err_msg)
                self.assertIn("not localhost", err_msg)
            conn.close.assert_called_once()

        resp_ct = _make_mock_response(
            status=200,
            body=b"\x00" * BYTES_PER_TOKEN,
            content_type="application/json",
        )
        conn_ct = _make_mock_conn(resp_ct)
        with (
            patch.object(http.client, "HTTPConnection", return_value=conn_ct),
            self.assertRaises(RuntimeError),
        ):
            ideogram_wire.fetch("qwen3-vl-8b-abliterated-q4", tokens)
        conn_ct.close.assert_called_once()

    def test_handles_transport_timeouts_and_os_errors(self) -> None:
        tokens = [1]
        for exc in (
            TimeoutError("timed out"),
            OSError("connection refused"),
            http.client.RemoteDisconnected("closed"),
        ):
            conn = MagicMock()
            conn.request.side_effect = exc
            with (
                patch.object(http.client, "HTTPConnection", return_value=conn),
                self.assertRaises(RuntimeError),
            ):
                ideogram_wire.fetch("qwen3-vl-8b-abliterated-q4", tokens)
            conn.close.assert_called_once()

        resp_read_err = _make_mock_response(
            status=200, read_exc=TimeoutError("read timeout")
        )
        conn_read_err = _make_mock_conn(resp_read_err)
        with (
            patch.object(http.client, "HTTPConnection", return_value=conn_read_err),
            self.assertRaises(RuntimeError),
        ):
            ideogram_wire.fetch("qwen3-vl-8b-abliterated-q4", tokens)
        conn_read_err.close.assert_called_once()

    def test_surfaces_bounded_sanitized_known_server_errors(self) -> None:
        tokens = [1]
        cases = [
            (
                {"message": "model is not loaded"},
                (
                    "model is not loaded (autoload=false; preload encoder or enable "
                    "load_model_if_needed)"
                ),
            ),
            (
                {"error": {"message": "model 'foo' not found"}},
                "unknown model",
            ),
            (
                {"error": "model '../secret' not found"},
                "unknown model",
            ),
            (
                {"error": "model 'C:\\win\\x' not found"},
                "unknown model",
            ),
            (
                {"error": "model '/home/user/x' not found"},
                "unknown model",
            ),
            (
                {"message": "model mismatch"},
                "model mismatch",
            ),
            (
                {"error": {"message": "context limit"}},
                "context limit",
            ),
            (
                {"message": "unsupported Ideogram model or token sequence"},
                "unsupported Ideogram model or token sequence",
            ),
            (
                {"message": "invalid Ideogram request"},
                "invalid Ideogram request",
            ),
            (
                {"message": "Ideogram encoding failed"},
                "Ideogram encoding failed",
            ),
            (
                {"message": "unexpected encoding result"},
                "unexpected encoding result",
            ),
        ]
        for payload_obj, expected_substr in cases:
            body = json.dumps(payload_obj).encode("utf-8")
            resp = _make_mock_response(status=400, body=body)
            conn = _make_mock_conn(resp)
            with (
                patch.object(http.client, "HTTPConnection", return_value=conn),
                self.assertRaises(RuntimeError) as ctx,
            ):
                ideogram_wire.fetch("qwen3-vl-8b-abliterated-q4", tokens)
            err_msg = str(ctx.exception)
            self.assertIn("HTTP 400", err_msg)
            self.assertIn(expected_substr, err_msg)
            for forbidden in ("'foo'", "../secret", "C:\\win\\x", "/home/user/x"):
                self.assertNotIn(forbidden, err_msg)
            resp.read.assert_called_once_with(ideogram_wire.MAX_ERROR_BODY_BYTES)
            conn.close.assert_called_once()

    def test_never_leaks_arbitrary_paths_prompts_or_oversized_error_bodies(
        self,
    ) -> None:
        tokens = [1]
        for payload in (
            json.dumps(
                {"error": {"message": "failed at /home/user/private/prompt.txt"}}
            ).encode("utf-8"),
            json.dumps({"message": "user prompt: secret cat picture"}).encode("utf-8"),
            b'{"message": "' + (b"A" * 2048) + b'"}',
            b"not-json /home/secret/path",
        ):
            resp = _make_mock_response(status=400, body=payload)
            conn = _make_mock_conn(resp)
            with (
                patch.object(http.client, "HTTPConnection", return_value=conn),
                self.assertRaises(RuntimeError) as ctx,
            ):
                ideogram_wire.fetch("qwen3-vl-8b-abliterated-q4", tokens)
            err_msg = str(ctx.exception)
            self.assertEqual(err_msg, "llama.cpp ideogram encode failed with HTTP 400.")
            resp.read.assert_called_once_with(ideogram_wire.MAX_ERROR_BODY_BYTES)
            conn.close.assert_called_once()

    def test_validates_inputs_before_connecting(self) -> None:
        with patch.object(http.client, "HTTPConnection") as mock_http:
            for bad_model in ("", "   ", "m" * 257, "bad\nmodel", "bad\x00model"):
                with self.assertRaises(ValueError):
                    ideogram_wire.fetch(bad_model, [1])
            with self.assertRaises(TypeError):
                ideogram_wire.fetch(123, [1])  # type: ignore[arg-type]

            for bad_tokens in ([], [1] * 513, [-1], [2**31]):
                with self.assertRaises(ValueError):
                    ideogram_wire.fetch("valid-model", bad_tokens)
            for bad_token_type in ("123", b"123", [True], [1.5]):
                with self.assertRaises(TypeError):
                    ideogram_wire.fetch("valid-model", bad_token_type)  # type: ignore[arg-type]

            for bad_timeout in (0.0, -5.0, math.nan, math.inf):
                with self.assertRaises(ValueError):
                    ideogram_wire.fetch("valid-model", [1], timeout=bad_timeout)
                with self.assertRaises(ValueError):
                    ideogram_wire.fetch("valid-model", [1], load_timeout=bad_timeout)
            with self.assertRaises(TypeError):
                ideogram_wire.fetch("valid-model", [1], timeout=True)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                ideogram_wire.fetch(
                    "valid-model",
                    [1],
                    load_model_if_needed="yes",  # type: ignore[arg-type]
                )
            with self.assertRaises(TypeError):
                ideogram_wire.ensure_model_loaded(
                    "valid-model",
                    poll_interval=True,  # type: ignore[arg-type]
                )
            with self.assertRaises(ValueError):
                ideogram_wire.ensure_model_loaded("valid-model", poll_interval=-0.1)

            mock_http.assert_not_called()

    def test_opt_in_load_model_if_needed_behaviors(self) -> None:
        tokens = [10]
        raw_payload = b"\x00" * BYTES_PER_TOKEN

        # 1. Already loaded -> GET /v1/models + POST /ideogram/encode (no /models/load)
        conns_loaded = [
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=json.dumps(
                        {"data": [{"id": "enc-a", "status": {"value": "loaded"}}]}
                    ).encode("utf-8"),
                    content_type="application/json",
                )
            ),
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=raw_payload,
                    content_length=str(len(raw_payload)),
                )
            ),
        ]
        with patch.object(http.client, "HTTPConnection", side_effect=conns_loaded):
            out = ideogram_wire.fetch("enc-a", tokens, load_model_if_needed=True)
        self.assertEqual(out.shape, (1, 1, NUM_LAYERS * HIDDEN_SIZE))
        self.assertEqual(
            conns_loaded[0].request.call_args.args[:2], ("GET", "/v1/models")
        )
        self.assertEqual(
            conns_loaded[1].request.call_args.args[:2], ("POST", "/ideogram/encode")
        )

        # 2. Single-model direct mode (no status field) -> GET /v1/models + POST /ideogram/encode
        conns_direct = [
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=json.dumps({"data": [{"id": "enc-direct"}]}).encode("utf-8"),
                    content_type="application/json",
                )
            ),
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=raw_payload,
                    content_length=str(len(raw_payload)),
                )
            ),
        ]
        with patch.object(http.client, "HTTPConnection", side_effect=conns_direct):
            ideogram_wire.fetch("enc-direct", tokens, load_model_if_needed=True)
        self.assertEqual(
            conns_direct[0].request.call_args.args[:2], ("GET", "/v1/models")
        )
        self.assertEqual(
            conns_direct[1].request.call_args.args[:2], ("POST", "/ideogram/encode")
        )

        # 3. Unloaded -> loading -> loaded, zero /models/unload calls
        conns_seq = [
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=json.dumps(
                        {"data": [{"id": "enc-b", "status": {"value": "unloaded"}}]}
                    ).encode("utf-8"),
                    content_type="application/json",
                )
            ),
            _make_mock_conn(
                _make_mock_response(
                    status=200, body=b"{}", content_type="application/json"
                )
            ),
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=json.dumps(
                        {"data": [{"id": "enc-b", "status": {"value": "loading"}}]}
                    ).encode("utf-8"),
                    content_type="application/json",
                )
            ),
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=json.dumps(
                        {"data": [{"id": "enc-b", "status": {"value": "loaded"}}]}
                    ).encode("utf-8"),
                    content_type="application/json",
                )
            ),
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=raw_payload,
                    content_length=str(len(raw_payload)),
                )
            ),
        ]
        with patch.object(http.client, "HTTPConnection", side_effect=conns_seq):
            ideogram_wire.fetch("enc-b", tokens, load_model_if_needed=True)
        reqs = [c.request.call_args.args[:2] for c in conns_seq]
        self.assertEqual(
            reqs,
            [
                ("GET", "/v1/models"),
                ("POST", "/models/load"),
                ("GET", "/v1/models"),
                ("GET", "/v1/models"),
                ("POST", "/ideogram/encode"),
            ],
        )
        self.assertNotIn("/models/unload", [path for _, path in reqs])

    def test_ensure_model_loaded_error_and_redirect_cases(self) -> None:
        # Unregistered model: never echoes server list
        conn_unreg = _make_mock_conn(
            _make_mock_response(
                status=200,
                body=json.dumps({"data": [{"id": "secret-other-model"}]}).encode(
                    "utf-8"
                ),
                content_type="application/json",
            )
        )
        with (
            patch.object(http.client, "HTTPConnection", return_value=conn_unreg),
            self.assertRaises(RuntimeError) as ctx,
        ):
            ideogram_wire.ensure_model_loaded("missing-model", poll_interval=0.0)
        self.assertNotIn("secret-other-model", str(ctx.exception))

        # Load error / failed status
        for bad_state in ("error", "failed"):
            conns_err = [
                _make_mock_conn(
                    _make_mock_response(
                        status=200,
                        body=json.dumps(
                            {"data": [{"id": "enc", "status": {"value": "unloaded"}}]}
                        ).encode("utf-8"),
                        content_type="application/json",
                    )
                ),
                _make_mock_conn(
                    _make_mock_response(
                        status=200, body=b"{}", content_type="application/json"
                    )
                ),
                _make_mock_conn(
                    _make_mock_response(
                        status=200,
                        body=json.dumps(
                            {"data": [{"id": "enc", "status": {"value": bad_state}}]}
                        ).encode("utf-8"),
                        content_type="application/json",
                    )
                ),
            ]
            with (
                patch.object(http.client, "HTTPConnection", side_effect=conns_err),
                self.assertRaises(RuntimeError),
            ):
                ideogram_wire.ensure_model_loaded("enc", poll_interval=0.0)

        # Load timeout
        conns_to = [
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=json.dumps(
                        {"data": [{"id": "enc", "status": {"value": "unloaded"}}]}
                    ).encode("utf-8"),
                    content_type="application/json",
                )
            ),
            _make_mock_conn(
                _make_mock_response(
                    status=200, body=b"{}", content_type="application/json"
                )
            ),
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=json.dumps(
                        {"data": [{"id": "enc", "status": {"value": "loading"}}]}
                    ).encode("utf-8"),
                    content_type="application/json",
                )
            ),
        ]
        with (
            patch.object(http.client, "HTTPConnection", side_effect=conns_to),
            patch.object(
                ideogram_wire.time,
                "monotonic",
                side_effect=[0.0, 0.0, 0.1, 10.0],
            ),
            self.assertRaises(RuntimeError),
        ):
            ideogram_wire.ensure_model_loaded("enc", timeout=5.0, poll_interval=0.0)

        # 3xx redirect rejected on /v1/models and /models/load
        conn_redir_models = _make_mock_conn(
            _make_mock_response(status=302, body=b"redirect")
        )
        with (
            patch.object(http.client, "HTTPConnection", return_value=conn_redir_models),
            self.assertRaises(RuntimeError),
        ):
            ideogram_wire.ensure_model_loaded("enc", poll_interval=0.0)

        conns_redir_load = [
            _make_mock_conn(
                _make_mock_response(
                    status=200,
                    body=json.dumps(
                        {"data": [{"id": "enc", "status": {"value": "unloaded"}}]}
                    ).encode("utf-8"),
                    content_type="application/json",
                )
            ),
            _make_mock_conn(_make_mock_response(status=307, body=b"redirect")),
        ]
        with (
            patch.object(http.client, "HTTPConnection", side_effect=conns_redir_load),
            self.assertRaises(RuntimeError),
        ):
            ideogram_wire.ensure_model_loaded("enc", poll_interval=0.0)

        # 404/500 on /models/load without path leaks
        for status in (404, 500):
            conns_fail = [
                _make_mock_conn(
                    _make_mock_response(
                        status=200,
                        body=json.dumps(
                            {"data": [{"id": "enc", "status": {"value": "unloaded"}}]}
                        ).encode("utf-8"),
                        content_type="application/json",
                    )
                ),
                _make_mock_conn(
                    _make_mock_response(
                        status=status,
                        body=b'{"message": "/home/secret/model.gguf"}',
                    )
                ),
            ]
            with (
                patch.object(http.client, "HTTPConnection", side_effect=conns_fail),
                self.assertRaises(RuntimeError) as ctx,
            ):
                ideogram_wire.ensure_model_loaded("enc", poll_interval=0.0)
            self.assertNotIn("/home/secret", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
