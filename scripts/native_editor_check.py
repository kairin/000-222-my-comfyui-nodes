"""Capture editor templates and verify workflows in a loopback ComfyUI editor.

This contributor script connects ONLY to an explicit loopback Chrome DevTools
endpoint (`127.0.0.1`, `localhost`, or `::1`). It evaluates read-only / canvas
inspection JavaScript via `Runtime.evaluate`.

It NEVER clicks Run, NEVER queues prompts, and NEVER sends `POST /prompt`.

Usage:

    uv run --no-project --with websocket-client python scripts/native_editor_check.py \\
        capture --port 9222 --record docs/native-migration-record.json

    uv run --no-project --with websocket-client python scripts/native_editor_check.py \\
        check --cdp-url http://127.0.0.1:9222 --workflow path/to/workflow.json
"""

from __future__ import annotations

import argparse
import copy
import http.client
import importlib
import json
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Protocol

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

native_record = importlib.import_module(
    "custom_nodes.comfygo_model_registry.native_record"
)

try:
    import websocket  # type: ignore[import-not-found]
except ImportError:
    websocket = None

DEFAULT_RECORD_PATH = Path("docs/native-migration-record.json")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class EditorCheckError(RuntimeError):
    """Raised when DevTools communication, capture, or check fails."""


class InvalidCdpUrlError(ValueError):
    """Raised when a CDP URL or port is missing or not a loopback address."""


class DevToolsTransport(Protocol):
    """Protocol for evaluating JavaScript expressions in a browser page."""

    def evaluate(self, expression: str) -> Any:
        """Evaluate JS expression and return its JSON-serializable value."""


def validate_loopback_cdp_url(cdp_url: str) -> str:
    """Validate that cdp_url uses http/https/ws/wss and a loopback host."""
    raw = cdp_url.strip()
    if not raw:
        raise InvalidCdpUrlError("CDP URL must not be empty.")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https", "ws", "wss"):
        raise InvalidCdpUrlError(
            f"CDP URL scheme must be http, https, ws, or wss: {cdp_url!r}"
        )
    hostname = parsed.hostname
    if not hostname or hostname.lower() not in LOOPBACK_HOSTS:
        raise InvalidCdpUrlError(
            f"CDP URL host must be loopback (127.0.0.1, localhost, ::1), got {hostname!r}"
        )
    if not parsed.netloc:
        raise InvalidCdpUrlError(f"CDP URL missing host/port: {cdp_url!r}")
    return raw


def cdp_url_from_args(cdp_url: str | None, port: int | None) -> str:
    """Build and validate a loopback CDP URL from --cdp-url or --port."""
    if cdp_url is not None and port is not None:
        raise InvalidCdpUrlError("Specify only one of --cdp-url or --port.")
    if cdp_url is not None:
        return validate_loopback_cdp_url(cdp_url)
    if port is not None:
        if isinstance(port, bool) or not (1 <= port <= 65535):
            raise InvalidCdpUrlError(f"Port must be between 1 and 65535, got {port!r}")
        return f"http://127.0.0.1:{port}"
    raise InvalidCdpUrlError("An explicit --cdp-url or --port is required.")


class ChromeDevToolsClient:
    """Minimal loopback-only Chrome DevTools Runtime.evaluate client."""

    def __init__(self, cdp_url: str, timeout: float = 15.0) -> None:
        self.cdp_url = validate_loopback_cdp_url(cdp_url)
        self.timeout = timeout
        self._msg_id = 0

    def _resolve_ws_url(self) -> str:
        parsed = urllib.parse.urlparse(self.cdp_url)
        if parsed.scheme in ("ws", "wss"):
            return self.cdp_url

        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        conn_cls = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = conn_cls(host, port, timeout=self.timeout)
        try:
            conn.request("GET", "/json/list")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
        finally:
            conn.close()

        if resp.status != 200:
            raise EditorCheckError(
                f"CDP /json/list returned HTTP {resp.status}: {body[:200]}"
            )
        targets = json.loads(body)
        if not isinstance(targets, list):
            raise EditorCheckError("CDP /json/list did not return a JSON list.")

        for target in targets:
            if not isinstance(target, dict):
                continue
            if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                return validate_loopback_cdp_url(str(target["webSocketDebuggerUrl"]))
        for target in targets:
            if isinstance(target, dict) and target.get("webSocketDebuggerUrl"):
                return validate_loopback_cdp_url(str(target["webSocketDebuggerUrl"]))
        raise EditorCheckError("No debuggable DevTools page target found.")

    def evaluate(self, expression: str) -> Any:
        if websocket is None:
            raise EditorCheckError(
                "websocket-client is required for live DevTools connections "
                "(run with: uv run --no-project --with websocket-client ...)."
            )
        ws_url = self._resolve_ws_url()
        ws = websocket.create_connection(ws_url, timeout=self.timeout)
        try:
            self._msg_id += 1
            req_id = self._msg_id
            payload = {
                "id": req_id,
                "method": "Runtime.evaluate",
                "params": {
                    "expression": expression,
                    "returnByValue": True,
                    "awaitPromise": True,
                },
            }
            ws.send(json.dumps(payload))
            while True:
                raw = ws.recv()
                msg = json.loads(raw)
                if msg.get("id") != req_id:
                    continue
                if "error" in msg:
                    raise EditorCheckError(f"DevTools protocol error: {msg['error']}")
                result = msg.get("result", {})
                if "exceptionDetails" in result:
                    details = result["exceptionDetails"]
                    text = details.get("text", "JS exception")
                    exc = details.get("exception", {})
                    desc = exc.get("description") or exc.get("value") or text
                    raise EditorCheckError(f"Runtime.evaluate failed: {desc}")
                inner = result.get("result", {})
                return inner.get("value")
        finally:
            ws.close()


def _build_capture_js(class_names: list[str]) -> str:
    classes_json = json.dumps(class_names)
    return f"""(async () => {{
  const classes = {classes_json};
  const appObj = globalThis.app;
  const lg = globalThis.LiteGraph;
  if (!appObj || !appObj.graph || !lg || typeof lg.createNode !== "function") {{
    throw new Error("ComfyUI app or LiteGraph is not ready in this page.");
  }}
  const templates = {{}};
  const errors = [];
  for (const cls of classes) {{
    const node = lg.createNode(cls);
    if (!node) {{
      errors.push({{ class_type: cls, error: "LiteGraph.createNode returned null" }});
      continue;
    }}
    appObj.graph.add(node);
    let serialized;
    let widgetNames = [];
    try {{
      serialized = node.serialize();
      const widgets = Array.isArray(node.widgets) ? node.widgets : [];
      widgetNames = widgets
        .filter((w) => w && w.serialize !== false && typeof w.name === "string" && w.name.length > 0)
        .map((w) => w.name);
    }} finally {{
      appObj.graph.remove(node);
    }}
    templates[cls] = {{
      class_type: cls,
      serialized,
      widget_names: widgetNames,
    }};
  }}
  const comfyuiVersion = appObj.comfyuiVersion || appObj.version || null;
  const frontendVersion = appObj.frontendVersion || null;
  return {{
    templates,
    errors,
    versions: {{
      comfyui: comfyuiVersion,
      frontend: frontendVersion,
    }},
  }};
}})()"""


def _build_check_js(workflow: dict[str, Any]) -> str:
    workflow_json = json.dumps(workflow)
    return f"""(async () => {{
  const wf = {workflow_json};
  const appObj = globalThis.app;
  const lg = globalThis.LiteGraph;
  if (!appObj || typeof appObj.loadGraphData !== "function" || typeof appObj.graphToPrompt !== "function") {{
    throw new Error("ComfyUI app.loadGraphData / app.graphToPrompt not ready.");
  }}
  await appObj.loadGraphData(wf);
  const promptResult = await appObj.graphToPrompt();
  const graph = appObj.graph;
  const graphNodes = Array.isArray(graph._nodes) ? graph._nodes : [];
  const registered = (lg && lg.registered_node_types) ? lg.registered_node_types : {{}};
  const subgraphIds = new Set(
    ((wf.definitions && Array.isArray(wf.definitions.subgraphs)) ? wf.definitions.subgraphs : [])
      .map((sg) => sg && sg.id)
      .filter(Boolean)
  );

  const missingNodes = [];
  const nodes = [];
  for (const n of graphNodes) {{
    const isMissing = Boolean(
      (n.flags && n.flags.missing) ||
      (!subgraphIds.has(n.type) && registered && !registered[n.type])
    );
    if (isMissing) {{
      missingNodes.push({{ id: n.id, type: n.type }});
    }}
    const serialized = typeof n.serialize === "function" ? n.serialize() : {{}};
    const widgets = {{}};
    if (serialized.widgets_values_named && typeof serialized.widgets_values_named === "object") {{
      Object.assign(widgets, serialized.widgets_values_named);
    }} else if (Array.isArray(n.widgets)) {{
      for (const w of n.widgets) {{
        if (w && w.serialize !== false && typeof w.name === "string") {{
          widgets[w.name] = w.value;
        }}
      }}
    }}
    nodes.push({{
      id: n.id,
      type: n.type,
      mode: typeof n.mode === "number" ? n.mode : 0,
      widgets,
    }});
  }}

  const links = [];
  const rawLinks = graph.links;
  const linkValues = rawLinks instanceof Map
    ? Array.from(rawLinks.values())
    : (rawLinks && typeof rawLinks === "object" ? Object.values(rawLinks) : []);
  for (const lk of linkValues) {{
    if (!lk) continue;
    links.push({{
      id: lk.id,
      origin_id: lk.origin_id,
      origin_slot: lk.origin_slot,
      target_id: lk.target_id,
      target_slot: lk.target_slot,
      type: lk.type,
    }});
  }}

  return {{
    missing_nodes: missingNodes,
    nodes,
    links,
    api_prompt: (promptResult && promptResult.output) ? promptResult.output : {{}},
  }};
}})()"""


def normalize_editor_template(
    class_type: str,
    raw_node: dict[str, Any],
    widget_names: list[str],
) -> dict[str, Any]:
    """Normalize a serialized LiteGraph node into an EditorTemplate dict."""
    if not isinstance(class_type, str) or not class_type:
        raise EditorCheckError("class_type must be a non-empty string.")
    if not isinstance(raw_node, dict):
        raise EditorCheckError(f"{class_type}: serialized node must be an object.")
    if not isinstance(widget_names, list) or not all(
        isinstance(w, str) and len(w) > 0 for w in widget_names
    ):
        raise EditorCheckError(
            f"{class_type}: widget_names must be a list of non-empty strings."
        )

    node = copy.deepcopy(raw_node)
    for forbidden in ("id", "pos", "order"):
        node.pop(forbidden, None)

    inputs = node.get("inputs")
    if inputs is None:
        inputs = []
        node["inputs"] = inputs
    if not isinstance(inputs, list):
        raise EditorCheckError(f"{class_type}: node.inputs must be a list.")
    for inp in inputs:
        if not isinstance(inp, dict):
            raise EditorCheckError(f"{class_type}: input entry must be an object.")
        inp["link"] = None

    outputs = node.get("outputs")
    if outputs is None:
        outputs = []
        node["outputs"] = outputs
    if not isinstance(outputs, list):
        raise EditorCheckError(f"{class_type}: node.outputs must be a list.")
    for out in outputs:
        if not isinstance(out, dict):
            raise EditorCheckError(f"{class_type}: output entry must be an object.")
        out["links"] = None

    if "widgets_values" in node:
        wvals = node["widgets_values"]
        if not isinstance(wvals, list):
            raise EditorCheckError(f"{class_type}: widgets_values must be a list.")
        if len(widget_names) != len(wvals):
            raise EditorCheckError(
                f"{class_type}: len(widget_names)={len(widget_names)} != "
                f"len(widgets_values)={len(wvals)}"
            )

    if "widgets_values_named" in node:
        wnamed = node["widgets_values_named"]
        if not isinstance(wnamed, dict):
            raise EditorCheckError(
                f"{class_type}: widgets_values_named must be an object."
            )
        if len(wnamed) != len(widget_names) or set(wnamed.keys()) != set(widget_names):
            raise EditorCheckError(
                f"{class_type}: widgets_values_named keys {sorted(wnamed.keys())} "
                f"do not match widget_names {widget_names}"
            )

    template = {
        "class_type": class_type,
        "node": node,
        "widget_names": list(widget_names),
    }

    errors: list[dict[str, str]] = []
    native_record._check_editor_templates({class_type: template}, errors)
    if errors:
        raise EditorCheckError(
            f"{class_type}: normalized template failed validation: {errors}"
        )
    return template


def derive_classes_from_record(record: dict[str, Any]) -> list[str]:
    """Derive replaced own classes and layout built-in class_types from a record."""
    classes: list[str] = []
    seen: set[str] = set()

    def _add(name: Any) -> None:
        if isinstance(name, str) and name and name not in seen:
            seen.add(name)
            classes.append(name)

    entries = record.get("entries", [])
    if not isinstance(entries, list):
        return classes

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        layout = entry.get("layout")
        if isinstance(layout, dict):
            if (
                entry.get("kind") == "own"
                or entry.get("replacement_type") == "builtin_layout"
            ):
                _add(entry.get("class_name"))
            nodes = layout.get("nodes", [])
            if isinstance(nodes, list):
                for layout_node in nodes:
                    if isinstance(layout_node, dict):
                        _add(layout_node.get("class_type"))
    return classes


def capture_templates(
    client: DevToolsTransport,
    record_path: Path,
    classes: list[str] | None = None,
    comfyui_version: str | None = None,
    frontend_version: str | None = None,
) -> dict[str, Any]:
    """Capture fresh EditorTemplates from the browser and update the record."""
    record = native_record.load_record(record_path)
    target_classes = (
        list(dict.fromkeys(classes))
        if classes is not None
        else derive_classes_from_record(record)
    )
    if not target_classes:
        raise EditorCheckError(
            "No target classes to capture (pass --classes or add layouts to record)."
        )

    raw_result = client.evaluate(_build_capture_js(target_classes))
    if not isinstance(raw_result, dict):
        raise EditorCheckError("Unexpected non-object response from capture script.")
    js_errors = raw_result.get("errors") or []
    if js_errors:
        raise EditorCheckError(f"Browser failed to create nodes: {js_errors}")

    raw_templates = raw_result.get("templates")
    if not isinstance(raw_templates, dict):
        raise EditorCheckError("Capture response missing 'templates' object.")

    existing_templates = record.get("editor_templates")
    if not isinstance(existing_templates, dict):
        existing_templates = {}
    else:
        existing_templates = dict(existing_templates)

    captured_names: list[str] = []
    for cls in target_classes:
        item = raw_templates.get(cls)
        if not isinstance(item, dict):
            raise EditorCheckError(f"Capture response missing class {cls!r}.")
        serialized = item.get("serialized")
        widget_names = item.get("widget_names")
        normalized = normalize_editor_template(cls, serialized, widget_names)
        existing_templates[cls] = normalized
        captured_names.append(cls)

    versions = (
        raw_result.get("versions")
        if isinstance(raw_result.get("versions"), dict)
        else {}
    )
    existing_ref = (
        record.get("editor_reference")
        if isinstance(record.get("editor_reference"), dict)
        else {}
    )
    fallback_ref = (
        record.get("reference_versions")
        if isinstance(record.get("reference_versions"), dict)
        else {}
    )
    resolved_comfyui = (
        comfyui_version
        or versions.get("comfyui")
        or existing_ref.get("comfyui")
        or fallback_ref.get("comfyui")
    )
    resolved_frontend = (
        frontend_version
        or versions.get("frontend")
        or existing_ref.get("frontend")
        or fallback_ref.get("frontend")
    )
    if not isinstance(resolved_comfyui, str) or not resolved_comfyui:
        raise EditorCheckError(
            "Unable to determine ComfyUI version; pass --comfyui-version."
        )
    if not isinstance(resolved_frontend, str) or not resolved_frontend:
        raise EditorCheckError(
            "Unable to determine frontend version; pass --frontend-version."
        )

    record["editor_templates"] = existing_templates
    record["editor_reference"] = {
        "comfyui": resolved_comfyui,
        "frontend": resolved_frontend,
    }
    native_record.save_record(record, record_path)
    return {
        "ok": True,
        "record": str(record_path),
        "captured": captured_names,
        "editor_reference": record["editor_reference"],
    }


def _extract_api_prompt_links(api_prompt: dict[str, Any]) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for target_id, node_obj in api_prompt.items():
        if not isinstance(node_obj, dict):
            continue
        inputs = node_obj.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for input_name, val in inputs.items():
            if (
                isinstance(val, list)
                and len(val) == 2
                and isinstance(val[0], (str, int))
                and isinstance(val[1], int)
            ):
                links.append(
                    {
                        "origin_id": str(val[0]),
                        "origin_slot": val[1],
                        "target_id": str(target_id),
                        "input_name": input_name,
                    }
                )
    return links


def analyze_check_payload(
    raw_result: dict[str, Any],
    expected: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze browser graph + graphToPrompt() inspection data and return report."""
    missing_nodes = list(raw_result.get("missing_nodes") or [])
    nodes = list(raw_result.get("nodes") or [])
    links = list(raw_result.get("links") or [])
    api_prompt = raw_result.get("api_prompt")
    if not isinstance(api_prompt, dict):
        api_prompt = {}

    widgets_by_node: dict[str, dict[str, Any]] = {}
    muted_ids: set[str] = set()
    for node in nodes:
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id"))
        widgets_by_node[nid] = dict(node.get("widgets") or {})
        if node.get("mode") == 2:
            muted_ids.add(nid)

    api_prompt_links = _extract_api_prompt_links(api_prompt)

    muted_nodes_checked: list[dict[str, Any]] = []
    mismatches: list[str] = []
    muted_omissions_ok = True

    for muted_id in sorted(muted_ids):
        outgoing_graph_links = [
            lk
            for lk in links
            if isinstance(lk, dict) and str(lk.get("origin_id")) == muted_id
        ]
        present_in_prompt = [
            pl for pl in api_prompt_links if pl["origin_id"] == muted_id
        ]
        node_in_prompt = muted_id in api_prompt
        if present_in_prompt or node_in_prompt:
            muted_omissions_ok = False
            mismatches.append(
                f"Muted node {muted_id} leaked into graphToPrompt() output "
                f"(node_in_prompt={node_in_prompt}, links={present_in_prompt})"
            )
        muted_nodes_checked.append(
            {
                "node_id": muted_id,
                "outgoing_graph_links": len(outgoing_graph_links),
                "present_in_api_prompt": len(present_in_prompt),
                "node_in_api_prompt": node_in_prompt,
            }
        )

    if expected:
        for exp_link in expected.get("links", []):
            matched = any(
                str(lk.get("origin_id")) == str(exp_link.get("origin_id"))
                and lk.get("origin_slot") == exp_link.get("origin_slot")
                and str(lk.get("target_id")) == str(exp_link.get("target_id"))
                and lk.get("target_slot") == exp_link.get("target_slot")
                for lk in links
            )
            if not matched:
                mismatches.append(f"Expected link missing: {exp_link}")

        for nid, exp_widgets in expected.get("widgets", {}).items():
            actual_widgets = widgets_by_node.get(str(nid))
            if actual_widgets is None:
                mismatches.append(f"Expected node {nid} not found for widget check.")
                continue
            for wname, wval in exp_widgets.items():
                if wname not in actual_widgets or actual_widgets[wname] != wval:
                    mismatches.append(
                        f"Node {nid} widget {wname!r}: expected {wval!r}, "
                        f"got {actual_widgets.get(wname)!r}"
                    )

        for exp_api in expected.get("api_prompt_links", []):
            matched = any(
                pl["origin_id"] == str(exp_api.get("origin_id"))
                and pl["origin_slot"] == exp_api.get("origin_slot")
                and pl["target_id"] == str(exp_api.get("target_id"))
                and pl["input_name"] == exp_api.get("input_name")
                for pl in api_prompt_links
            )
            if not matched:
                mismatches.append(f"Expected API prompt link missing: {exp_api}")

        for absent in expected.get("absent_in_prompt", []):
            target_id = str(absent.get("target_id"))
            input_name = absent.get("input_name")
            target_entry = api_prompt.get(target_id)
            if isinstance(target_entry, dict):
                t_inputs = target_entry.get("inputs", {})
                if isinstance(t_inputs, dict) and input_name in t_inputs:
                    mismatches.append(
                        f"Expected input {target_id}.{input_name} absent in API prompt, "
                        f"found {t_inputs[input_name]!r}"
                    )

    if missing_nodes:
        mismatches.append(f"Missing node types: {missing_nodes}")

    ok = not missing_nodes and muted_omissions_ok and not mismatches
    return {
        "ok": ok,
        "missing_nodes": missing_nodes,
        "nodes": nodes,
        "links": links,
        "widgets_by_node": widgets_by_node,
        "api_prompt_links": api_prompt_links,
        "muted_nodes_checked": muted_nodes_checked,
        "muted_omissions_ok": muted_omissions_ok,
        "mismatches": mismatches,
    }


def check_workflow(
    client: DevToolsTransport,
    workflow_path: Path,
    expected_path: Path | None = None,
) -> dict[str, Any]:
    """Load a workflow in the browser editor and verify links, widgets, and prompt."""
    workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
    if not isinstance(workflow, dict):
        raise EditorCheckError("Workflow file root must be a JSON object.")
    expected: dict[str, Any] | None = None
    if expected_path is not None:
        loaded_exp = json.loads(expected_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_exp, dict):
            raise EditorCheckError("Expected file root must be a JSON object.")
        expected = loaded_exp

    raw_result = client.evaluate(_build_check_js(workflow))
    if not isinstance(raw_result, dict):
        raise EditorCheckError("Unexpected non-object response from check script.")
    return analyze_check_payload(raw_result, expected=expected)


def _normalize_argv(argv: list[str]) -> list[str]:
    """Allow --capture / --check convenience flags as subcommand aliases."""
    if not argv:
        return argv
    first = argv[0]
    if first == "--capture":
        return ["capture", *argv[1:]]
    if first == "--check":
        return ["check", *argv[1:]]
    return argv


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture editor templates and verify workflows over loopback CDP."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("capture", "check"):
        sp = sub.add_parser(name)
        cdp_group = sp.add_mutually_exclusive_group(required=True)
        cdp_group.add_argument(
            "--cdp-url",
            help="Explicit loopback Chrome DevTools URL (127.0.0.1, localhost, ::1).",
        )
        cdp_group.add_argument(
            "--port",
            type=int,
            help="Explicit loopback Chrome DevTools port on 127.0.0.1.",
        )
        if name == "capture":
            sp.add_argument(
                "--record",
                type=Path,
                default=DEFAULT_RECORD_PATH,
                help="Path to native-migration-record.json.",
            )
            sp.add_argument(
                "--classes",
                nargs="+",
                default=None,
                help="Explicit node class_type names to capture.",
            )
            sp.add_argument(
                "--comfyui-version",
                default=None,
                help="Override ComfyUI version for editor_reference.",
            )
            sp.add_argument(
                "--frontend-version",
                default=None,
                help="Override frontend version for editor_reference.",
            )
        else:
            sp.add_argument(
                "--workflow",
                type=Path,
                required=True,
                help="Path to workflow JSON to load and inspect.",
            )
            sp.add_argument(
                "--expected",
                type=Path,
                default=None,
                help="Optional JSON file of expected links/widgets/omissions.",
            )
    return parser


def main(
    argv: list[str] | None = None,
    client: DevToolsTransport | None = None,
) -> int:
    """CLI entrypoint."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    args = parser.parse_args(_normalize_argv(raw_argv))

    try:
        cdp_url = cdp_url_from_args(args.cdp_url, args.port)
    except InvalidCdpUrlError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    transport: DevToolsTransport = (
        client if client is not None else ChromeDevToolsClient(cdp_url)
    )

    try:
        if args.command == "capture":
            report = capture_templates(
                client=transport,
                record_path=args.record,
                classes=args.classes,
                comfyui_version=args.comfyui_version,
                frontend_version=args.frontend_version,
            )
            print(json.dumps(report, indent=2))
            return 0

        if not args.workflow.is_file():
            print(f"error: workflow file not found: {args.workflow}", file=sys.stderr)
            return 2
        if args.expected is not None and not args.expected.is_file():
            print(f"error: expected file not found: {args.expected}", file=sys.stderr)
            return 2

        report = check_workflow(
            client=transport,
            workflow_path=args.workflow,
            expected_path=args.expected,
        )
        print(json.dumps(report, indent=2))
        return 0 if report.get("ok") else 1
    except (EditorCheckError, json.JSONDecodeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
