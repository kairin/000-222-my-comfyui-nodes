import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from custom_nodes.spark_text_encoder import remote, routing, wire

IDENTITY = {
    "version": 1,
    "worker": "spark",
    "release": "0.48.2",
    "type": "IDEOGRAM4",
    "sha256": ["a" * 64],
    "lora_sha256": None,
}


class Response:
    def __init__(self, status, body=b"", headers=None):
        self.status, self.body, self.headers = status, body, headers or {}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, _limit=None):
        return self.body


class Connection:
    def __init__(self, responses, fail_connect=False, trace=None, label=None):
        self.responses, self.requests = responses, []
        self.fail_connect = fail_connect
        self.trace = trace
        self.label = label

    def connect(self):
        if self.fail_connect:
            raise ConnectionRefusedError("refused")

    def request(self, method, path, body=None, headers=None):
        self.requests.append((method, path, body, headers))
        if self.trace is not None:
            self.trace.append((method, self.label))

    def getresponse(self):
        item = self.responses.pop(0)
        return item(self.requests[-1]) if callable(item) else item

    def close(self):
        pass


class Factory:
    def __init__(self, connections):
        self.connections, self.used = connections, []

    def __call__(self, *_args, **_kwargs):
        c = self.connections.pop(0)
        self.used.append(c)
        return c


def status(identity=IDENTITY, busy=False):
    return Response(
        200,
        json.dumps(
            {
                "busy": busy,
                "identities": {"ideogram46": identity},
                "profiles": {"ideogram46": {"type": "IDEOGRAM4"}},
            }
        ).encode(),
        {"Content-Type": "application/json"},
    )


def verified_reply(request, override_request_id=None):
    _method, _path, raw, _headers = request
    options, _tensors = wire.unpack(raw)
    verified = dict(options["verified"])
    if override_request_id is not None:
        verified["request_id"] = override_request_id
    body = wire.bind_result(
        wire.encode_result([[torch.ones(1, 1, 53248), {}]], "ok"),
        verified,
    )
    return Response(
        200,
        body,
        {
            "Content-Type": "application/octet-stream",
            "X-Spark-SHA256": hashlib.sha256(body).hexdigest(),
        },
    )


class TestRoutes(unittest.TestCase):
    def setUp(self):
        self.routes = {"ideogram46": [{"port": 18246, "identity": IDENTITY}]}
        self.options = {"profile": "ideogram46", "magic_prompt": False, "text": "x"}

    def test_probe_requires_an_integer_protocol_version_before_post(self):
        for version, valid in ((True, False), (1.0, False), (2, False), (1, True)):
            with self.subTest(version=version):
                trace = []
                probe = status({**IDENTITY, "version": version})
                factory = Factory(
                    [
                        Connection([probe], trace=trace, label="primary"),
                        Connection([verified_reply], trace=trace, label="primary"),
                    ]
                )
                if valid:
                    _, caption = routing.verified_remote(
                        self.options, None, self.routes, factory
                    )
                    self.assertEqual(caption, "ok")
                    self.assertEqual(trace, [("GET", "primary"), ("POST", "primary")])
                else:
                    with self.assertRaises(routing.RouteError):
                        routing.verified_remote(
                            self.options, None, self.routes, factory
                        )
                    self.assertEqual(trace, [("GET", "primary")])

    def test_busy_pre_submit_does_not_post(self):
        factory = Factory([Connection([status(busy=True)])])
        with self.assertRaises(routing.RouteError):
            routing.verified_remote(self.options, None, self.routes, factory)
        self.assertEqual(factory.used[0].requests, [("GET", "/v1/status", None, None)])

    def test_lost_reply_is_held_without_second_post(self):
        class Broken(Connection):
            def getresponse(self):
                raise OSError("lost")
                return super().getresponse()

        status_connection = Connection([status()])
        post = Broken([])
        factory = Factory([status_connection, post])
        with self.assertRaises(routing.HeldRequestError):
            routing.verified_remote(self.options, None, self.routes, factory)
        self.assertEqual(len(status_connection.requests), 1)
        self.assertEqual(len(post.requests), 1)

    def test_explicit_busy_advances(self):
        second = {**IDENTITY, "worker": "spark-b"}
        routes = {
            "ideogram46": [
                {"port": 1, "identity": IDENTITY},
                {"port": 2, "identity": second},
            ]
        }
        factory = Factory(
            [
                Connection([status()]),
                Connection([Response(503, headers={"X-Spark-Admission": "busy"})]),
                Connection([status(second)]),
                Connection([Response(500)]),
            ]
        )
        with self.assertRaises(routing.HeldRequestError):
            routing.verified_remote(self.options, None, routes, factory)
        self.assertEqual(factory.used[1].requests[0][0], "POST")
        self.assertEqual(factory.used[2].requests[0][0], "GET")

    def test_unverified_response_never_decodes(self):
        factory = Factory(
            [
                Connection([status()]),
                Connection(
                    [
                        Response(
                            200,
                            b"x",
                            {
                                "Content-Type": "application/octet-stream",
                                "X-Spark-SHA256": hashlib.sha256(b"x").hexdigest(),
                            },
                        )
                    ]
                ),
            ]
        )
        with self.assertRaises(routing.HeldRequestError):
            routing.verified_remote(self.options, None, self.routes, factory)

    def test_missing_profile_never_opens_connection(self):
        factory = Factory([])
        with self.assertRaises(routing.RouteError):
            routing.verified_remote(
                {**self.options, "profile": "missing"}, None, self.routes, factory
            )
        self.assertEqual(factory.used, [])

    def test_stalled_status_is_bounded_before_submit(self):
        class Stalled(Connection):
            def getresponse(self):
                time.sleep(0.1)
                return super().getresponse()

        factory = Factory([Stalled([status()])])
        started = time.monotonic()
        with self.assertRaises(routing.RouteError):
            routing.verified_remote(
                self.options, None, self.routes, factory, timeout=0.01
            )
        self.assertLess(time.monotonic() - started, 0.08)

    def test_pre_submit_refusals_skip_without_post_and_advance_to_candidate_2(self):
        second_id = {**IDENTITY, "worker": "spark-b"}
        routes = {
            "ideogram46": [
                {"port": 1, "identity": IDENTITY},
                {"port": 2, "identity": second_id},
            ]
        }
        bad_statuses = [
            status({**IDENTITY, "version": True}),
            status({**IDENTITY, "version": 1.0}),
            Response(
                200,
                json.dumps(
                    {"busy": False, "profiles": {"ideogram46": {"type": "IDEOGRAM4"}}}
                ).encode(),
                {"Content-Type": "application/json"},
            ),
            status({**IDENTITY, "sha256": ["b" * 64]}),
            status({**IDENTITY, "release": "0.49.0"}),
            status({**IDENTITY, "worker": "wrong-worker"}),
            status({**IDENTITY, "type": "FLUX"}),
            Response(200, b"{malformed", {"Content-Type": "application/json"}),
            Response(200, b"{}", {"Content-Type": "text/plain"}),
            Response(
                200,
                b" " * (1024 * 1024 + 10),
                {"Content-Type": "application/json"},
            ),
            Response(500, b"err", {"Content-Type": "text/plain"}),
        ]
        for bad in bad_statuses:
            trace = []
            factory = Factory(
                [
                    Connection([bad], trace=trace, label="c1"),
                    Connection([status(second_id)], trace=trace, label="c2"),
                    Connection([verified_reply], trace=trace, label="c2"),
                ]
            )
            rows, caption = routing.verified_remote(self.options, None, routes, factory)
            self.assertEqual(caption, "ok")
            self.assertEqual(len(rows), 1)
            self.assertEqual(trace, [("GET", "c1"), ("GET", "c2"), ("POST", "c2")])

        # magic_prompt=True with lora_sha256=None skips candidate 1 without POST
        trace = []
        factory = Factory(
            [
                Connection([status(IDENTITY)], trace=trace, label="c1"),
                Connection([status(second_id)], trace=trace, label="c2"),
            ]
        )
        with self.assertRaises(routing.RouteError):
            routing.verified_remote(
                {**self.options, "magic_prompt": True}, None, routes, factory
            )
        self.assertEqual(trace, [("GET", "c1"), ("GET", "c2")])

        # pre-POST connect() ConnectionRefusedError skips to candidate 2
        trace = []
        factory = Factory(
            [
                Connection([status(IDENTITY)], trace=trace, label="c1"),
                Connection([], fail_connect=True, trace=trace, label="c1"),
                Connection([status(second_id)], trace=trace, label="c2"),
                Connection([verified_reply], trace=trace, label="c2"),
            ]
        )
        _rows, caption = routing.verified_remote(self.options, None, routes, factory)
        self.assertEqual(caption, "ok")
        self.assertEqual(trace, [("GET", "c1"), ("GET", "c2"), ("POST", "c2")])

    def test_post_submit_faults_stop_without_touching_candidate_2(self):
        second_id = {**IDENTITY, "worker": "spark-b"}
        routes = {
            "ideogram46": [
                {"port": 1, "identity": IDENTITY},
                {"port": 2, "identity": second_id},
            ]
        }

        class StalledBodyResponse(Response):
            def read(self, _limit=None):
                time.sleep(0.08)
                return b""

        class OversizedBodyResponse(Response):
            def read(self, _limit=None):
                return b"x" * (wire.LIMIT + 1)

        valid_body = wire.bind_result(
            wire.encode_result([[torch.ones(1, 1, 53248), {}]], "ok"),
            {"request_id": "1" * 32, "profile": "ideogram46", "identity": IDENTITY},
        )
        held_cases = [
            Response(503, b"", {}),
            Response(
                200,
                valid_body,
                {
                    "Content-Type": "application/octet-stream",
                    "X-Spark-SHA256": "0" * 64,
                },
            ),
            Response(200, valid_body, {"Content-Type": "application/octet-stream"}),
            Response(
                200,
                valid_body,
                {
                    "Content-Type": "text/plain",
                    "X-Spark-SHA256": hashlib.sha256(valid_body).hexdigest(),
                },
            ),
            Response(
                200,
                valid_body[:-10],
                {
                    "Content-Type": "application/octet-stream",
                    "X-Spark-SHA256": hashlib.sha256(valid_body[:-10]).hexdigest(),
                },
            ),
            StalledBodyResponse(
                200,
                b"",
                {"Content-Type": "application/octet-stream"},
            ),
            lambda req: verified_reply(req, override_request_id="f" * 32),
            OversizedBodyResponse(
                200,
                b"",
                {"Content-Type": "application/octet-stream"},
            ),
        ]
        for fault in held_cases:
            c2_status = Connection([status(second_id)])
            factory = Factory(
                [
                    Connection([status(IDENTITY)]),
                    Connection([fault]),
                    c2_status,
                ]
            )
            with self.assertRaises(routing.HeldRequestError):
                routing.verified_remote(
                    self.options, None, routes, factory, timeout=0.03
                )
            self.assertEqual(c2_status.requests, [])

        # 409 under lock raises RouteError and stops with 0 requests to candidate 2
        c2_status = Connection([status(second_id)])
        factory = Factory(
            [
                Connection([status(IDENTITY)]),
                Connection(
                    [Response(409, headers={"X-Spark-Admission": "identity-rejected"})]
                ),
                c2_status,
            ]
        )
        with self.assertRaises(routing.RouteError):
            routing.verified_remote(self.options, None, routes, factory)
        self.assertEqual(c2_status.requests, [])

    def test_redaction_of_prompt_and_route_path(self):
        secret_prompt = "TOP_SECRET_PROMPT_9911"
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "secret-routes-path.json"
            bad_path.write_text("{bad")
            with self.assertRaises(routing.RouteError) as err:
                routing.load_routes(str(bad_path))
            self.assertNotIn(str(bad_path), str(err.exception))
            self.assertNotIn("secret-routes-path.json", str(err.exception))

        opts = {**self.options, "text": secret_prompt}
        factory = Factory([Connection([status(busy=True)])])
        with self.assertRaises(routing.RouteError) as err:
            routing.verified_remote(opts, None, self.routes, factory)
        self.assertNotIn(secret_prompt, str(err.exception))
        self.assertNotIn(secret_prompt, json.dumps(routing.client_status()))

        factory = Factory([Connection([status()]), Connection([Response(503)])])
        with self.assertRaises(routing.HeldRequestError) as err:
            routing.verified_remote(opts, None, self.routes, factory)
        self.assertNotIn(secret_prompt, str(err.exception))
        self.assertNotIn(secret_prompt, json.dumps(routing.client_status()))

    def test_legacy_mode_without_routes_env_sends_single_legacy_post(self):
        legacy_body = wire.encode_result([[torch.ones(1, 1, 53248), {}]], "legacy-ok")
        recorded = []

        def fake_http(host, port, timeout=None):
            conn = Connection([Response(200, legacy_body)])
            recorded.append((host, port, conn))
            return conn

        env = dict(os.environ)
        env.pop(routing.ROUTES_ENV, None)
        with (
            patch.dict(os.environ, env, clear=True),
            patch(
                "custom_nodes.spark_text_encoder.HTTPConnection", side_effect=fake_http
            ),
        ):
            rows, caption = remote(self.options, None)
        self.assertEqual(caption, "legacy-ok")
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(recorded), 1)
        host, port, conn = recorded[0]
        self.assertEqual((host, port), ("127.0.0.1", 18246))
        self.assertEqual([req[:2] for req in conn.requests], [("POST", "/v1/encode")])


class ConfigTests(unittest.TestCase):
    def test_empty_config_cannot_bypass_verification(self):
        with tempfile.NamedTemporaryFile() as stream:
            stream.write(b"{}")
            stream.flush()
            for path in ("", stream.name):
                with self.assertRaises(routing.RouteError):
                    routing.load_routes(path)

    def test_load_routes_rejects_invalid_configurations(self):
        second_id = {**IDENTITY, "worker": "spark-b"}
        invalid_payloads = [
            # duplicate worker names on distinct ports
            {
                "ideogram46": [
                    {"port": 18246, "identity": IDENTITY},
                    {"port": 18247, "identity": dict(IDENTITY)},
                ]
            },
            # duplicate ports
            {
                "ideogram46": [
                    {"port": 18246, "identity": IDENTITY},
                    {"port": 18246, "identity": second_id},
                ]
            },
            # mismatched sha256
            {
                "ideogram46": [
                    {"port": 18246, "identity": IDENTITY},
                    {"port": 18247, "identity": {**second_id, "sha256": ["b" * 64]}},
                ]
            },
            # mismatched release
            {
                "ideogram46": [
                    {"port": 18246, "identity": IDENTITY},
                    {"port": 18247, "identity": {**second_id, "release": "0.49.0"}},
                ]
            },
            # mismatched lora_sha256
            {
                "ideogram46": [
                    {"port": 18246, "identity": IDENTITY},
                    {"port": 18247, "identity": {**second_id, "lora_sha256": "c" * 64}},
                ]
            },
            # 0 candidates
            {"ideogram46": []},
            # 3 candidates
            {
                "ideogram46": [
                    {"port": 18246, "identity": IDENTITY},
                    {"port": 18247, "identity": second_id},
                    {"port": 18248, "identity": {**IDENTITY, "worker": "spark-c"}},
                ]
            },
            # extra key like host
            {
                "ideogram46": [
                    {"port": 18246, "host": "127.0.0.1", "identity": IDENTITY},
                ]
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, payload in enumerate(invalid_payloads):
                cfg = Path(tmp) / f"routes-{idx}.json"
                cfg.write_text(json.dumps(payload))
                with self.assertRaises(routing.RouteError):
                    routing.load_routes(str(cfg))

        with self.assertRaises(routing.RouteError):
            routing.load_routes("relative/routes.json")
