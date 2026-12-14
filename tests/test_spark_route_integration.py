"""Real loopback worker handlers with deterministic synthetic conditioning."""

import hashlib
import json
import os
import tempfile
import threading
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import torch

from custom_nodes.spark_text_encoder import remote, routing
from custom_nodes.spark_text_encoder.service import Encoder, Handler
from custom_nodes.spark_text_encoder.wire import encode_result


class Worker(Encoder):
    def __init__(self, name, path):
        super().__init__(
            {"ideogram46": {"type": "IDEOGRAM4", "files": [str(path)]}},
            worker=name,
            release="0.48.2",
        )
        self.calls = Counter()
        self.hold = threading.Event()
        self.entered = threading.Event()
        self.hold.set()
        self.tensor = torch.zeros(1, 1, 53248)

    def _encode(self, options, tensors):
        self.calls[options["text"]] += 1
        self.entered.set()
        if not self.hold.wait(10):
            raise TimeoutError
        return encode_result(
            [[self.tensor, {"attention_mask": torch.ones(1, 1)}]], options["text"]
        )


class Endpoint(Handler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.gets += 1
        super().do_GET()
        if self.path == "/v1/status" and self.server.mutate_after_status:
            Path(self.server.encoder.profiles["ideogram46"]["files"][0]).write_bytes(
                b"mutated-between-probe-and-post"
            )

    def do_POST(self):
        self.server.posts += 1
        if self.server.unmarked_503:
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        super().do_POST()

    def send_header(self, keyword, value):
        if (
            self.command == "POST"
            and keyword == "X-Spark-SHA256"
            and self.server.bad_digest
        ):
            value = "0" * 64
        super().send_header(keyword, value)

    def send_response(self, code, message=None):
        if self.command == "POST" and code == 200 and self.server.lose_reply:
            self.connection.close()
            raise ConnectionAbortedError
        super().send_response(code, message)


class Server(ThreadingHTTPServer):
    request_queue_size = 64
    lose_reply = False
    unmarked_503 = False
    bad_digest = False
    mutate_after_status = False
    gets = 0
    posts = 0

    def handle_error(self, request, client_address):
        if not self.lose_reply:
            super().handle_error(request, client_address)


def submit(key):
    return remote(
        {
            "profile": "ideogram46",
            "text": key,
            "magic_prompt": False,
            "seed": 1,
            "width": 1024,
            "height": 1024,
        },
        None,
    )


class TestRoutes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        records = []
        self.servers = []
        for name in ["first", "second"]:
            path = base / name
            path.write_bytes(b"fixture")
            s = Server(("127.0.0.1", 0), Endpoint)
            s.encoder = Worker(name, path)
            self.servers.append(s)
            self.addCleanup(s.server_close)
            thread = threading.Thread(target=s.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            self.addCleanup(thread.join, 2)
            self.addCleanup(s.shutdown)
            self.addCleanup(s.encoder.hold.set)
            records.append(
                {
                    "port": s.server_port,
                    "identity": {
                        "version": 1,
                        "worker": name,
                        "release": "0.48.2",
                        "type": "IDEOGRAM4",
                        "sha256": [hashlib.sha256(b"fixture").hexdigest()],
                        "lora_sha256": None,
                    },
                }
            )
        config = base / "routes.json"
        config.write_text(json.dumps({"ideogram46": records}))
        self.enterContext(patch.dict(os.environ, SPARK_ENCODER_ROUTES=str(config)))

    def test_sequential_and_concurrent(self):
        for i in range(100):
            self.assertEqual(submit(str(i))[1], str(i))
        first, second = self.servers
        self.assertEqual(first.posts, 100)
        self.assertEqual(second.posts, 0)
        for s in self.servers:
            s.encoder.entered.clear()
            s.encoder.hold.clear()

        def attempt(key):
            try:
                return submit(key)[1]
            except RuntimeError:
                return None

        with ThreadPoolExecutor(max_workers=20) as pool:
            pending = [pool.submit(attempt, str(i)) for i in range(100, 120)]
            try:
                for s in self.servers:
                    self.assertTrue(s.encoder.entered.wait(5))
                # Keep both locks occupied until the other 18 callers terminate.
                from concurrent.futures import wait

                for _ in range(100):
                    if sum(f.done() for f in pending) >= 18:
                        break
                    wait(pending, timeout=0.02)
                self.assertEqual(sum(f.done() for f in pending), 18)
            finally:
                for s in self.servers:
                    s.encoder.hold.set()
            ok = [f.result() for f in pending if f.result() is not None]
        self.assertEqual(len(ok), 2)
        self.assertEqual(
            first.encoder.calls + second.encoder.calls,
            Counter([str(i) for i in range(100)] + ok),
        )

    def test_reply_lost_after_execution_does_not_replay(self):
        first, second = self.servers
        first.lose_reply = True
        with self.assertRaises(RuntimeError) as err:
            submit("private-text")
        self.assertNotIn("private-text", str(err.exception))
        self.assertEqual(first.encoder.calls, {"private-text": 1})
        self.assertEqual(second.posts, 0)

    def test_busy_and_changed_weight(self):
        first, second = self.servers
        with first.encoder.lock:
            self.assertEqual(submit("busy")[1], "busy")
        Path(first.encoder.profiles["ideogram46"]["files"][0]).write_bytes(b"different")
        self.assertEqual(submit("changed")[1], "changed")
        self.assertEqual(first.posts, 0)
        self.assertEqual(second.encoder.calls, {"busy": 1, "changed": 1})

    def test_unmarked_503_on_candidate_1_is_held_without_touching_candidate_2(self):
        first, second = self.servers
        first.unmarked_503 = True
        with self.assertRaises(routing.HeldRequestError):
            submit("unmarked-503")
        self.assertEqual(first.posts, 1)
        self.assertEqual(first.encoder.calls, Counter())
        self.assertEqual(second.gets, 0)
        self.assertEqual(second.posts, 0)

    def test_post_execution_value_error_is_held_without_replay(self):
        first, second = self.servers
        encode = first.encoder._encode

        def fail_after_encode(options, tensors):
            encode(options, tensors)
            raise ValueError("private failure")

        with (
            patch.object(first.encoder, "_encode", fail_after_encode),
            self.assertRaises(routing.HeldRequestError),
        ):
            submit("private-input")
        outcome = routing.client_status()
        self.assertEqual(outcome["state"], "held")
        self.assertEqual(outcome["reason"], "HTTP 409")
        self.assertEqual(outcome["worker"], "first")
        self.assertRegex(outcome["request_id"], r"^[a-f0-9]{32}$")
        self.assertNotIn("private", json.dumps(outcome))
        self.assertEqual(first.encoder.calls, {"private-input": 1})
        self.assertEqual(first.posts, 1)
        self.assertEqual((second.gets, second.posts), (0, 0))

    def test_bad_digest_on_candidate_1_is_held_without_touching_candidate_2(self):
        first, second = self.servers
        first.bad_digest = True
        with self.assertRaises(routing.HeldRequestError):
            submit("bad-digest")
        self.assertEqual(first.posts, 1)
        self.assertEqual(second.gets, 0)
        self.assertEqual(second.posts, 0)

    def test_weight_changed_between_probe_and_post_returns_409_and_stops(self):
        first, second = self.servers
        first.mutate_after_status = True
        with self.assertRaises(routing.RouteError):
            submit("mutated")
        self.assertEqual(first.gets, 1)
        self.assertEqual(first.posts, 1)
        self.assertEqual(first.encoder.calls, Counter())
        self.assertEqual(second.gets, 0)
        self.assertEqual(second.posts, 0)

    def test_legacy_client_against_verified_server_succeeds_with_zero_probes(self):
        first, second = self.servers
        first.gets = 0
        first.posts = 0
        env = dict(os.environ)
        env.pop(routing.ROUTES_ENV, None)
        with (
            patch.dict(os.environ, env, clear=True),
            patch("custom_nodes.spark_text_encoder.PORT", first.server_port),
        ):
            rows, caption = submit("legacy-client")
        self.assertEqual(caption, "legacy-client")
        self.assertEqual(len(rows), 1)
        self.assertEqual(first.gets, 0)
        self.assertEqual(first.posts, 1)
        self.assertEqual(first.encoder.calls, Counter({"legacy-client": 1}))
        self.assertEqual(second.gets, 0)
        self.assertEqual(second.posts, 0)
