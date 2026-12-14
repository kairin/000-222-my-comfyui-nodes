"""Identity and admission tests that need no ComfyUI runtime."""

import hashlib
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

from custom_nodes.spark_text_encoder.service import Encoder, Handler
from custom_nodes.spark_text_encoder.wire import (
    ROUTE,
    decode_result,
    decode_verified_result,
    encode_result,
    pack,
)


class StubEncoder(Encoder):
    """Exercises the verified wrapper without loading ComfyUI or a model."""

    def __init__(self, *args, on_encode=None, **kwargs):
        self.entries = 0
        self.on_encode = on_encode
        super().__init__(*args, **kwargs)

    def _encode(self, options, tensors):
        import torch

        self.entries += 1
        if self.on_encode is not None:
            self.on_encode(options, tensors)
        return encode_result([[torch.ones(1, 1, 53248), {}]], "stub")


class QuietHandler(Handler):
    def log_message(self, *args):
        pass


class TestWorkerIdentity(unittest.TestCase):
    def test_status_is_legacy_without_worker(self):
        encoder = Encoder({"test": {"type": "IDEOGRAM4", "files": []}}, release="test")
        status = encoder.status()
        self.assertNotIn("identities", status)
        self.assertNotIn("busy", status)

    def test_opted_in_status_contains_file_digest(self):
        with tempfile.TemporaryDirectory() as root:
            weight = Path(root) / "weight.bin"
            weight.write_bytes(b"first")
            encoder = Encoder(
                {"test": {"type": "IDEOGRAM4", "files": [str(weight)]}},
                worker="spark-a",
                release="test-release",
            )
            identity = encoder.status()["identities"]["test"]
            self.assertEqual(identity["worker"], "spark-a")
            self.assertEqual(identity["release"], "test-release")
            self.assertEqual(identity["sha256"], [hashlib.sha256(b"first").hexdigest()])
            weight.write_bytes(b"second")
            self.assertNotIn("test", encoder.status()["identities"])
            with self.assertRaises(ValueError):
                encoder.verify(
                    "test",
                    {"request_id": "1" * 32, "profile": "test", "identity": identity},
                )

    def test_verified_request_requires_current_identity_before_run(self):
        encoder = Encoder(
            {"test": {"type": "IDEOGRAM4", "files": []}},
            worker="spark-a",
            release="test",
        )
        verified = {
            "request_id": "1" * 32,
            "profile": "test",
            "identity": encoder.status()["identities"]["test"],
        }
        self.assertTrue(encoder.verify("test", verified))
        verified["identity"] = dict(verified["identity"], worker="wrong")
        with self.assertRaises(ValueError):
            encoder.verify("test", verified)

    def test_verified_run_binds_subclass_result_to_current_worker(self):
        encoder = StubEncoder(
            {"test": {"type": "IDEOGRAM4", "files": []}},
            worker="spark-a",
            release="test",
        )
        verified = {
            "request_id": "1" * 32,
            "profile": "test",
            "identity": encoder.status()["identities"]["test"],
        }
        body = encoder.run(
            {"profile": "test", "magic_prompt": False, "verified": verified}, {}
        )
        rows, caption = decode_verified_result(body, verified)
        self.assertEqual(caption, "stub")
        self.assertEqual(tuple(rows[0][0].shape), (1, 1, 53248))

    def test_status_exposes_busy_while_admission_lock_is_held(self):
        encoder = Encoder(
            {"test": {"type": "IDEOGRAM4", "files": []}},
            worker="spark-a",
            release="test",
        )
        self.assertTrue(encoder.lock.acquire(blocking=False))
        try:
            self.assertTrue(encoder.status()["busy"])
        finally:
            encoder.lock.release()

    def test_magic_lora_digest_and_missing_or_changed_disables_profile(self):
        with tempfile.TemporaryDirectory() as root:
            weight = Path(root) / "weight.bin"
            lora = Path(root) / "magic.safetensors"
            weight.write_bytes(b"weight-1")
            lora.write_bytes(b"lora-1")
            encoder = Encoder(
                {
                    "test": {
                        "type": "IDEOGRAM4",
                        "files": [str(weight)],
                        "magic_lora": str(lora),
                    }
                },
                worker="spark-a",
                release="test-release",
            )
            identity = encoder.status()["identities"]["test"]
            self.assertEqual(
                identity["lora_sha256"], hashlib.sha256(b"lora-1").hexdigest()
            )
            lora.write_bytes(b"lora-2")
            self.assertNotIn("test", encoder.status()["identities"])
            with self.assertRaises(ValueError):
                encoder.verify(
                    "test",
                    {"request_id": "1" * 32, "profile": "test", "identity": identity},
                )

            missing_lora = Path(root) / "missing.safetensors"
            missing_encoder = Encoder(
                {
                    "test": {
                        "type": "IDEOGRAM4",
                        "files": [str(weight)],
                        "magic_lora": str(missing_lora),
                    }
                },
                worker="spark-a",
                release="test-release",
            )
            self.assertNotIn("test", missing_encoder.status()["identities"])
            with self.assertRaises(ValueError):
                missing_encoder.verify(
                    "test",
                    {"request_id": "1" * 32, "profile": "test", "identity": identity},
                )

    def test_deleted_weight_stays_disabled_even_if_recreated(self):
        with tempfile.TemporaryDirectory() as root:
            weight = Path(root) / "weight.bin"
            weight.write_bytes(b"first")
            encoder = Encoder(
                {"test": {"type": "IDEOGRAM4", "files": [str(weight)]}},
                worker="spark-a",
                release="test-release",
            )
            identity = encoder.status()["identities"]["test"]
            weight.unlink()
            self.assertNotIn("test", encoder.status()["identities"])
            weight.write_bytes(b"first")
            self.assertNotIn("test", encoder.status()["identities"])
            with self.assertRaises(ValueError):
                encoder.verify(
                    "test",
                    {"request_id": "1" * 32, "profile": "test", "identity": identity},
                )


class TestLoopbackHandler(unittest.TestCase):
    def _start_server(self, encoder):
        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        server.encoder = encoder
        self.addCleanup(server.server_close)
        thread = threading.Thread(
            target=server.serve_forever, args=(0.02,), daemon=True
        )
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        return server

    def _post(self, port, payload):
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST",
                ROUTE,
                payload,
                {"Content-Type": "application/octet-stream"},
            )
            resp = conn.getresponse()
            body = resp.read()
            return resp.status, dict(resp.getheaders()), body
        finally:
            conn.close()

    def test_concurrent_post_race(self):
        entered = threading.Event()
        hold = threading.Event()
        self.addCleanup(hold.set)

        def block(_options, _tensors):
            entered.set()
            if not hold.wait(5):
                raise TimeoutError

        encoder = StubEncoder(
            {"test": {"type": "IDEOGRAM4", "files": []}},
            worker="spark-a",
            release="test",
            on_encode=block,
        )
        server = self._start_server(encoder)
        identity = encoder.status()["identities"]["test"]
        verified = {"request_id": "1" * 32, "profile": "test", "identity": identity}
        payload = pack(
            {"profile": "test", "magic_prompt": False, "verified": verified}, {}
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self._post, server.server_port, payload)
            self.assertTrue(entered.wait(5))
            second = pool.submit(self._post, server.server_port, payload)
            status2, headers2, _body2 = second.result(timeout=5)
            hold.set()
            status1, _headers1, body1 = first.result(timeout=5)

        self.assertEqual(encoder.entries, 1)
        self.assertEqual(status1, 200)
        rows, caption = decode_verified_result(body1, verified)
        self.assertEqual(caption, "stub")
        self.assertEqual(tuple(rows[0][0].shape), (1, 1, 53248))
        self.assertEqual(status2, 503)
        self.assertEqual(headers2.get("X-Spark-Admission"), "busy")

    def test_identity_mismatch_under_lock_returns_409_with_zero_entries(self):
        encoder = StubEncoder(
            {"test": {"type": "IDEOGRAM4", "files": []}},
            worker="spark-a",
            release="test",
        )
        server = self._start_server(encoder)
        bad_identity = dict(encoder.status()["identities"]["test"], worker="wrong")
        payload = pack(
            {
                "profile": "test",
                "magic_prompt": False,
                "verified": {
                    "request_id": "1" * 32,
                    "profile": "test",
                    "identity": bad_identity,
                },
            },
            {},
        )
        status, headers, body = self._post(server.server_port, payload)
        self.assertEqual(status, 409)
        self.assertEqual(headers.get("X-Spark-Admission"), "identity-rejected")
        self.assertEqual(headers.get("Content-Length"), "0")
        self.assertEqual(body, b"")
        self.assertEqual(encoder.entries, 0)

    def test_weight_changed_mid_encode_returns_409(self):
        with tempfile.TemporaryDirectory() as root:
            weight = Path(root) / "weight.bin"
            weight.write_bytes(b"v1")
            encoder = StubEncoder(
                {"test": {"type": "IDEOGRAM4", "files": [str(weight)]}},
                worker="spark-a",
                release="test",
                on_encode=lambda _opts, _tensors: weight.write_bytes(b"v2"),
            )
            server = self._start_server(encoder)
            identity = encoder.status()["identities"]["test"]
            payload = pack(
                {
                    "profile": "test",
                    "magic_prompt": False,
                    "verified": {
                        "request_id": "1" * 32,
                        "profile": "test",
                        "identity": identity,
                    },
                },
                {},
            )
            status, headers, _body = self._post(server.server_port, payload)
            self.assertEqual(status, 409)
            self.assertNotIn("X-Spark-Admission", headers)
            self.assertEqual(headers.get("Content-Length"), "0")
            self.assertEqual(encoder.entries, 1)

    def test_verified_post_to_legacy_server_returns_409_with_zero_entries(self):
        encoder = StubEncoder(
            {"test": {"type": "IDEOGRAM4", "files": []}},
            release="test",
        )
        server = self._start_server(encoder)
        payload = pack(
            {
                "profile": "test",
                "magic_prompt": False,
                "verified": {
                    "request_id": "1" * 32,
                    "profile": "test",
                    "identity": {
                        "version": 1,
                        "worker": "spark-a",
                        "release": "test",
                        "type": "IDEOGRAM4",
                        "sha256": ["a" * 64],
                        "lora_sha256": None,
                    },
                },
            },
            {},
        )
        status, headers, _body = self._post(server.server_port, payload)
        self.assertEqual(status, 409)
        self.assertEqual(headers.get("X-Spark-Admission"), "identity-rejected")
        self.assertEqual(headers.get("Content-Length"), "0")
        self.assertEqual(encoder.entries, 0)

    def test_legacy_post_to_verified_server_succeeds_without_sha_header(self):
        encoder = StubEncoder(
            {"test": {"type": "IDEOGRAM4", "files": []}},
            worker="spark-a",
            release="test",
        )
        server = self._start_server(encoder)
        payload = pack({"profile": "test", "magic_prompt": False}, {})
        status, headers, body = self._post(server.server_port, payload)
        self.assertEqual(status, 200)
        self.assertNotIn("X-Spark-SHA256", headers)
        rows, caption = decode_result(body)
        self.assertEqual(caption, "stub")
        self.assertEqual(tuple(rows[0][0].shape), (1, 1, 53248))
