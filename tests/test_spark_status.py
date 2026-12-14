import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import custom_nodes.spark_text_encoder as spark_init
from custom_nodes.spark_text_encoder import routing, wire

REPO_ROOT = Path(__file__).resolve().parent.parent
STATUS_JS = REPO_ROOT / "custom_nodes" / "spark_text_encoder" / "web" / "status.js"

IDENTITY = {
    "version": 1,
    "worker": "spark-a",
    "release": "0.48.2",
    "type": "IDEOGRAM4",
    "sha256": ["a1b2c3d4e5f6" + "0" * 52],
    "lora_sha256": "f9e8d7c6b5a4" + "1" * 52,
}


class _Response:
    def __init__(self, status, body=b"", headers=None):
        self.status = status
        self.body = body
        self.headers = headers or {}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, _limit=None):
        return self.body


class _Connection:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def connect(self):
        pass

    def request(self, method, path, body=None, headers=None):
        self.requests.append((method, path, body, headers))

    def getresponse(self):
        return self.responses.pop(0)

    def close(self):
        pass


class _Factory:
    def __init__(self, connections):
        self.connections = list(connections)

    def __call__(self, *_args, **_kwargs):
        return self.connections.pop(0)


def _worker_status(identity=IDENTITY, busy=False):
    return _Response(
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


class ClientStatusTests(unittest.TestCase):
    def setUp(self):
        routing.reset_client_status()

    def tearDown(self):
        routing.reset_client_status()

    def _write_routes(self, tmpdir, data):
        path = Path(tmpdir) / "secret_routes_path.json"
        path.write_text(json.dumps(data))
        return str(path)

    def test_legacy_status_when_env_unset(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(routing.ROUTES_ENV, None)
            status = routing.client_status()
        self.assertEqual(status, {"mode": "legacy", "state": "idle"})

    def test_verified_idle_and_no_path_or_prompt_leak(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            routes_path = self._write_routes(
                tmpdir, {"ideogram46": [{"port": 18251, "identity": IDENTITY}]}
            )
            with mock.patch.dict(os.environ, {routing.ROUTES_ENV: routes_path}):
                status = routing.client_status()
        self.assertEqual(status["mode"], "verified")
        self.assertEqual(status["state"], "idle")
        self.assertEqual(status["routes"]["ideogram46"][0]["worker"], "spark-a")
        self.assertEqual(status["routes"]["ideogram46"][0]["port"], 18251)
        serialized = json.dumps(status)
        self.assertNotIn(routes_path, serialized)
        self.assertNotIn("secret_routes_path", serialized)

    def test_misconfigured_hides_routes_file_path(self):
        bad_path = "/tmp/nonexistent_spark_routes_secret.json"
        with mock.patch.dict(os.environ, {routing.ROUTES_ENV: bad_path}):
            status = routing.client_status()
        self.assertEqual(status["mode"], "verified")
        self.assertEqual(status["state"], "misconfigured")
        self.assertIn("reason", status)
        self.assertNotIn(bad_path, json.dumps(status))

    def test_completed_held_refused_and_unavailable_outcomes(self):
        prompt = "SECRET_PROMPT_DO_NOT_LEAK"
        options = {"profile": "ideogram46", "magic_prompt": False, "text": prompt}
        with tempfile.TemporaryDirectory() as tmpdir:
            routes_path = self._write_routes(
                tmpdir, {"ideogram46": [{"port": 18251, "identity": IDENTITY}]}
            )
            routes = routing.load_routes(routes_path)
            with mock.patch.dict(os.environ, {routing.ROUTES_ENV: routes_path}):
                # Completed
                body = b"verified-wire-bytes"
                digest = hashlib.sha256(body).hexdigest()
                factory = _Factory(
                    [
                        _Connection([_worker_status()]),
                        _Connection(
                            [
                                _Response(
                                    200,
                                    body,
                                    {
                                        "Content-Type": "application/octet-stream",
                                        "X-Spark-SHA256": digest,
                                    },
                                )
                            ]
                        ),
                    ]
                )
                with mock.patch.object(
                    routing.wire, "decode_verified_result", return_value=("cond", "exp")
                ):
                    result = routing.verified_remote(options, None, routes, factory)
                self.assertEqual(result, ("cond", "exp"))
                completed = routing.client_status()
                self.assertEqual(completed["state"], "completed")
                self.assertEqual(completed["worker"], "spark-a")
                self.assertEqual(completed["port"], "18251")
                self.assertEqual(completed["release"], "0.48.2")
                self.assertEqual(completed["sha256"], IDENTITY["sha256"])
                self.assertNotIn(prompt, json.dumps(completed))
                self.assertNotIn(routes_path, json.dumps(completed))

                # Held (disconnect after submit)
                class _Broken(_Connection):
                    def getresponse(self):
                        raise OSError("lost")

                factory = _Factory([_Connection([_worker_status()]), _Broken([])])
                with self.assertRaises(routing.HeldRequestError):
                    routing.verified_remote(options, None, routes, factory)
                held = routing.client_status()
                self.assertEqual(held["state"], "held")
                self.assertEqual(held["worker"], "spark-a")
                self.assertTrue(held["request_id"])
                self.assertEqual(held["reason"], "disconnect after submit")
                self.assertNotIn(prompt, json.dumps(held))

                # Refused (409)
                factory = _Factory(
                    [
                        _Connection([_worker_status()]),
                        _Connection(
                            [
                                _Response(
                                    409,
                                    headers={"X-Spark-Admission": "identity-rejected"},
                                )
                            ]
                        ),
                    ]
                )
                with self.assertRaises(routing.RouteError):
                    routing.verified_remote(options, None, routes, factory)
                refused = routing.client_status()
                self.assertEqual(refused["state"], "refused")
                self.assertEqual(refused["worker"], "spark-a")
                self.assertTrue(refused["request_id"])
                self.assertIn("409", refused["reason"])
                self.assertNotIn(prompt, json.dumps(refused))

                # Unavailable (worker status 503)
                factory = _Factory([_Connection([_Response(503)])])
                with self.assertRaises(routing.RouteError):
                    routing.verified_remote(options, None, routes, factory)
                unavailable = routing.client_status()
                self.assertEqual(unavailable["state"], "unavailable")
                self.assertIn("unavailable", unavailable["reason"])
                self.assertNotIn(prompt, json.dumps(unavailable))


class StatusEndpointTests(unittest.TestCase):
    def setUp(self):
        routing.reset_client_status()

    def tearDown(self):
        routing.reset_client_status()

    def test_resolve_status_port_legacy_and_verified(self):
        self.assertEqual(
            spark_init.resolve_status_port({"mode": "legacy", "state": "idle"}),
            wire.PORT,
        )
        self.assertIsNone(
            spark_init.resolve_status_port(
                {"mode": "verified", "state": "misconfigured"}
            )
        )
        outcome = {
            "mode": "verified",
            "state": "completed",
            "profile": "other",
            "port": "18252",
            "routes": {
                "ideogram46": [{"worker": "spark-a", "port": 18251}],
                "other": [{"worker": "spark-b", "port": 18252}],
            },
        }
        self.assertEqual(
            spark_init.resolve_status_port(outcome, profile="ideogram46"), 18251
        )
        self.assertEqual(
            spark_init.resolve_status_port(outcome, profile="other"), 18252
        )
        self.assertEqual(spark_init.resolve_status_port(outcome), 18252)

    def test_collect_status_payload_legacy_and_verified(self):
        seen_ports = []

        async def fake_fetcher(port):
            seen_ports.append(port)
            return {"device": "GB10", "profiles": {"ideogram46": {"files": ["f"]}}}

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(routing.ROUTES_ENV, None)
            payload, code = asyncio.run(
                spark_init.collect_status_payload(
                    profile="ideogram46", fetcher=fake_fetcher
                )
            )
        self.assertEqual(code, 200)
        self.assertEqual(seen_ports, [wire.PORT])
        self.assertEqual(payload["client"]["mode"], "legacy")

        seen_ports.clear()
        with tempfile.TemporaryDirectory() as tmpdir:
            routes_path = Path(tmpdir) / "routes.json"
            routes_path.write_text(
                json.dumps({"ideogram46": [{"port": 18260, "identity": IDENTITY}]})
            )
            with mock.patch.dict(os.environ, {routing.ROUTES_ENV: str(routes_path)}):
                payload, code = asyncio.run(
                    spark_init.collect_status_payload(
                        profile="ideogram46", fetcher=fake_fetcher
                    )
                )
        self.assertEqual(code, 200)
        self.assertEqual(seen_ports, [18260])
        self.assertEqual(payload["client"]["mode"], "verified")
        self.assertEqual(payload["client"]["state"], "idle")

    def test_collect_status_payload_misconfigured_never_probes_legacy_port(self):
        seen_ports = []

        async def fake_fetcher(port):
            seen_ports.append(port)
            return {}

        with mock.patch.dict(
            os.environ, {routing.ROUTES_ENV: "/tmp/missing_spark_routes.json"}
        ):
            payload, code = asyncio.run(
                spark_init.collect_status_payload(
                    profile="ideogram46", fetcher=fake_fetcher
                )
            )
        self.assertEqual(code, 503)
        self.assertEqual(seen_ports, [])
        self.assertTrue(payload["offline"])
        self.assertEqual(payload["client"]["state"], "misconfigured")

    def test_collect_status_payload_offline_error(self):
        async def failing_fetcher(_port):
            raise OSError("connection refused")

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(routing.ROUTES_ENV, None)
            payload, code = asyncio.run(
                spark_init.collect_status_payload(fetcher=failing_fetcher)
            )
        self.assertEqual(code, 503)
        self.assertTrue(payload["offline"])


class WebStatusJsTests(unittest.TestCase):
    def test_status_js_rendering_via_node(self):
        node_script = r"""
import assert from "node:assert/strict";
import { register } from "node:module";
import { pathToFileURL } from "node:url";

const registered = [];
const apiRequests = [];
let nextResponse = { ok: false, status: 503, async json() { return { offline: true }; } };

globalThis.__SPARK_MOCK__ = {
  app: {
    registerExtension(ext) {
      registered.push(ext);
    },
  },
  api: {
    async fetchApi(url, opts) {
      apiRequests.push({ url, opts });
      return nextResponse;
    },
  },
};

function makeEl(tag) {
  const el = {
    tagName: tag.toUpperCase(),
    children: [],
    style: {},
    className: "",
    disabled: false,
    onclick: null,
    _text: "",
    get textContent() {
      if (this.children.length === 0) return this._text;
      return this.children.map(c => c.textContent).join("");
    },
    set textContent(v) {
      this.children = [];
      this._text = String(v ?? "");
    },
    append(...nodes) {
      this.children.push(...nodes);
    },
    replaceChildren(...nodes) {
      this.children = [...nodes];
      this._text = "";
    },
  };
  return el;
}

globalThis.document = {
  createElement: makeEl,
};

const loaderCode = `
export async function resolve(specifier, context, nextResolve) {
  if (specifier === "../../scripts/app.js") {
    return { shortCircuit: true, url: "mock:app" };
  }
  if (specifier === "../../scripts/api.js") {
    return { shortCircuit: true, url: "mock:api" };
  }
  return nextResolve(specifier, context);
}
export async function load(url, context, nextLoad) {
  if (url === "mock:app") {
    return { shortCircuit: true, format: "module", source: "export const app = globalThis.__SPARK_MOCK__.app;" };
  }
  if (url === "mock:api") {
    return { shortCircuit: true, format: "module", source: "export const api = globalThis.__SPARK_MOCK__.api;" };
  }
  return nextLoad(url, context);
}
`;

register("data:text/javascript;base64," + Buffer.from(loaderCode).toString("base64"));

await import(pathToFileURL(process.env.STATUS_JS_PATH).href);
assert.equal(registered.length, 1);

function FakeNode(profile = "ideogram46", magic = true) {
  this.size = [300, 300];
  this.inputs = [];
  this.widgets = [
    { name: "profile", value: profile },
    { name: "magic_prompt", value: magic },
    { name: "text", value: "SECRET_PROMPT_SHOULD_NEVER_RENDER" },
  ];
  this.panel = null;
  this.addDOMWidget = (_name, _type, panel) => {
    this.panel = panel;
    return {};
  };
  this.setSize = (s) => { this.size = s; };
}
const NodeType = function () {};
registered[0].beforeRegisterNodeDef(NodeType, { name: "SparkTextEncode" });

async function runScenario(profile, payload, statusCode = 200) {
  apiRequests.length = 0;
  nextResponse = {
    ok: statusCode >= 200 && statusCode < 300,
    status: statusCode,
    async json() { return payload; },
  };
  const node = new NodeType();
  FakeNode.call(node, profile, true);
  node.onNodeCreated();
  // Wait for initial refresh() microtasks
  await new Promise(r => setTimeout(r, 10));
  node.onRemoved();
  const header = node.panel.children[0];
  const badge = header.children[0];
  const body = node.panel.children[1];
  const rows = body.children.map(line => [line.children[0].textContent, line.children[1].textContent]);
  const fullText = badge.textContent + "\n" + rows.map(r => r.join(": ")).join("\n");
  assert.ok(!fullText.includes("SECRET_PROMPT_SHOULD_NEVER_RENDER"), "prompt leaked in DOM");
  assert.ok(!fullText.includes("/etc/spark/routes.json"), "file path leaked in DOM");
  return { badge: badge.textContent, badgeColor: badge.style.color, rows, fullText, urls: apiRequests.map(r => r.url) };
}

// 1. Legacy online (ready)
const legacyOnline = await runScenario("ideogram46", {
  device: "GB10",
  active: "ideogram46",
  profiles: { ideogram46: { files: ["ideogram-v4"], lora: "magic-lora" } },
  last: { profile: "ideogram46", seconds: 1.2, timestamp: 1700000000, magic: true, shape: [1, 77, 1024], bytes: 2097152 },
  client: { mode: "legacy", state: "idle" },
});
assert.match(legacyOnline.badge, /Ready/);
assert.ok(!legacyOnline.rows.some(([k]) => k === "Last client route"));
assert.deepEqual(legacyOnline.urls, ["/spark-text-encoder/status?profile=ideogram46"]);

// 2. Legacy encoding
const legacyEncoding = await runScenario("ideogram46", {
  device: "GB10",
  running: { profile: "ideogram46" },
  profiles: { ideogram46: { files: ["ideogram-v4"] } },
});
assert.match(legacyEncoding.badge, /Encoding/);

// 3. Legacy offline
const legacyOffline = await runScenario("ideogram46", { offline: true }, 503);
assert.equal(legacyOffline.badge, "Spark offline");

// 4. Legacy unknown profile + invalid profile query param omitted
const legacyUnknown = await runScenario("bad profile/..", {
  device: "GB10",
  profiles: { ideogram46: { files: ["ideogram-v4"] } },
});
assert.equal(legacyUnknown.badge, "Unknown profile");
assert.deepEqual(legacyUnknown.urls, ["/spark-text-encoder/status"]);

// 5. Verified idle
const verifiedIdle = await runScenario("ideogram46", {
  device: "GB10",
  active: "ideogram46",
  busy: false,
  profiles: { ideogram46: { files: ["ideogram-v4"] } },
  client: {
    mode: "verified",
    state: "idle",
    routes: { ideogram46: [{ worker: "spark-a", port: 18251 }, { worker: "spark-b", port: 18252 }] },
  },
});
assert.ok(verifiedIdle.rows.some(([k, v]) => k === "Last client route" && v.includes("Verified (idle)") && v.includes("spark-a:18251") && v.includes("spark-b:18252")));
assert.ok(verifiedIdle.rows.some(([k, v]) => k === "Worker state" && v === "Idle"));

// 6. Verified busy=true + completed with weight identity
const sha = "a1b2c3d4e5f6" + "0".repeat(52);
const lora = "f9e8d7c6b5a4" + "1".repeat(52);
const verifiedCompleted = await runScenario("ideogram46", {
  device: "GB10",
  active: "ideogram46",
  busy: true,
  identities: { ideogram46: { release: "0.48.2", sha256: [sha], lora_sha256: lora } },
  profiles: { ideogram46: { files: ["ideogram-v4"] } },
  client: {
    mode: "verified",
    state: "completed",
    worker: "spark-a",
    port: "18251",
  },
});
assert.ok(verifiedCompleted.rows.some(([k, v]) => k === "Last client route" && v.includes("Verified") && v.includes("spark-a") && v.includes("18251")));
assert.ok(verifiedCompleted.rows.some(([k, v]) => k === "Worker state" && v === "Busy"));
assert.ok(verifiedCompleted.rows.some(([k, v]) => k === "Weight identity" && v.includes("0.48.2") && v.includes("a1b2c3d4e5f6") && v.includes("f9e8d7c6b5a4")));

// 7. Verified held with request ID + reason
const verifiedHeld = await runScenario("ideogram46", {
  offline: true,
  client: {
    mode: "verified",
    state: "held",
    worker: "spark-a",
    port: "18251",
    request_id: "a".repeat(32),
    reason: "timeout after submit",
  },
}, 503);
assert.ok(verifiedHeld.rows.some(([k, v]) => k === "Last client route" && v.includes("Outcome held — do not retry") && v.includes("spark-a") && v.includes("18251")));
assert.ok(verifiedHeld.rows.some(([k, v]) => k === "Request ID" && v === "a".repeat(32)));
assert.ok(verifiedHeld.rows.some(([k, v]) => k === "Reason" && v === "timeout after submit"));

// 8. Verified refused
const verifiedRefused = await runScenario("ideogram46", {
  offline: true,
  client: {
    mode: "verified",
    state: "refused",
    worker: "spark-b",
    port: "18252",
    request_id: "c".repeat(32),
    reason: "identity mismatch under lock (HTTP 409)",
  },
}, 503);
assert.ok(verifiedRefused.rows.some(([k, v]) => k === "Last client route" && v.includes("Refused") && v.includes("spark-b")));
assert.ok(verifiedRefused.rows.some(([k, v]) => k === "Request ID" && v === "c".repeat(32)));
assert.ok(verifiedRefused.rows.some(([k, v]) => k === "Reason" && v.includes("409")));

// 9. Verified unavailable without fake 'worker' placeholder
const verifiedUnavailable = await runScenario("ideogram46", {
  offline: true,
  client: {
    mode: "verified",
    state: "unavailable",
    reason: "busy, unavailable",
  },
}, 503);
const unavailRow = verifiedUnavailable.rows.find(([k]) => k === "Last client route");
assert.ok(unavailRow && unavailRow[1].includes("Unavailable") && unavailRow[1].includes("busy, unavailable"));
assert.ok(!unavailRow[1].includes("worker"));

// 10. Verified misconfigured
const verifiedMisconfigured = await runScenario("ideogram46", {
  offline: true,
  client: {
    mode: "verified",
    state: "misconfigured",
    reason: "invalid route configuration",
  },
}, 503);
assert.match(verifiedMisconfigured.badge, /Misconfigured/);
assert.equal(verifiedMisconfigured.badgeColor, "#ffc17a");
assert.ok(verifiedMisconfigured.rows.some(([k, v]) => k === "Last client route" && v.includes("Misconfigured") && v.includes("invalid route configuration")));

// A worker may reload between completion and the panel refresh.
const changedWeights = await runScenario("ideogram46", {
  device: "GB10", busy: false,
  profiles: { ideogram46: { files: ["ideogram-v4"] } },
  identities: { ideogram46: { release: "0.48.3", sha256: [lora] } },
  client: { mode: "verified", state: "completed", profile: "ideogram46",
    worker: "spark-b", port: "18252", release: "0.48.2", sha256: [sha] },
});
assert.ok(changedWeights.rows.some(([k, v]) => k === "Last weights" && v.includes(sha.slice(0, 12)) && !v.includes(lora.slice(0, 12))));
assert.ok(changedWeights.rows.some(([k, v]) => k === "Weight identity" && v.includes(lora.slice(0, 12))));

// A global last outcome must not be attributed to a different selected profile.
const otherProfile = await runScenario("ideogram46", {
  offline: true,
  client: { mode: "verified", state: "held", profile: "other", worker: "spark-b",
    port: "18252", request_id: "b".repeat(32), reason: "invalid digest",
    routes: { ideogram46: [{ worker: "spark-a", port: 18251 }] } },
}, 503);
assert.match(otherProfile.fullText, /spark-a:18251/);
assert.doesNotMatch(otherProfile.fullText, /spark-b|Outcome held|invalid digest/);

// A malformed status must not turn raw errors, paths or prompt data into diagnostics.
const secret = "/etc/spark/routes.json";
const malformed = await runScenario("ideogram46", {
  device: "GB10",
  profiles: { ideogram46: { files: [secret], lora: secret } },
  identities: { ideogram46: { release: secret, sha256: [secret], lora_sha256: secret } },
  client: { mode: "verified", state: "held", profile: "ideogram46", worker: secret,
    port: secret, request_id: secret, reason: "SECRET_PROMPT_SHOULD_NEVER_RENDER" },
});
assert.match(malformed.fullText, /Outcome held/);
assert.doesNotMatch(malformed.fullText, /\/etc\/spark|routes\.json/);
"""
        env = {**os.environ, "STATUS_JS_PATH": str(STATUS_JS)}
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"node failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
