"""Unit tests for scripts/native_equivalence.py using an isolated loopback stub."""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import threading
import types
import urllib.parse
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "native_equivalence.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("native_equivalence", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_behaviours() -> dict:
    return {
        "bypass": {"kept": "yes"},
        "mute": {"kept": "yes"},
        "missing_input": {"kept": "yes"},
        "browser_script": {"kept": "not_applicable"},
    }


def _make_template(
    class_type: str, inputs: list[dict], outputs: list[dict], widget_names: list[str]
) -> dict:
    return {
        "class_type": class_type,
        "node": {
            "inputs": inputs,
            "outputs": outputs,
            "widgets_values": [],
        },
        "widget_names": widget_names,
    }


def _make_synthetic_record(
    *,
    include_behaviours: bool = True,
    include_templates: bool = True,
    paid_node_in_layout: bool = False,
) -> dict:
    templates = {}
    if include_templates:
        templates["SyntheticImageNode"] = _make_template(
            "SyntheticImageNode",
            inputs=[
                {"name": "image", "type": "IMAGE"},
                {"name": "unused_opt", "type": "IMAGE"},
                {"name": "scale_mode", "type": "STRING"},
                {"name": "legacy_flag", "type": "BOOLEAN"},
            ],
            outputs=[{"name": "IMAGE", "type": "IMAGE"}],
            widget_names=["scale_mode", "legacy_flag"],
        )
        templates["SyntheticTextNode"] = _make_template(
            "SyntheticTextNode",
            inputs=[{"name": "text", "type": "STRING"}],
            outputs=[{"name": "text", "type": "STRING"}],
            widget_names=["text"],
        )
        templates["NativeImageA"] = _make_template(
            "NativeImageA",
            inputs=[
                {"name": "img_a", "type": "IMAGE"},
                {"name": "mode", "type": "STRING"},
            ],
            outputs=[{"name": "IMAGE", "type": "IMAGE"}],
            widget_names=["mode"],
        )
        templates["NativeImageB"] = _make_template(
            "NativeImageB",
            inputs=[
                {"name": "in_a", "type": "IMAGE"},
                {"name": "in_b", "type": "IMAGE"},
                {"name": "factor", "type": "INT"},
            ],
            outputs=[{"name": "IMAGE", "type": "IMAGE"}],
            widget_names=["factor"],
        )
        templates["PrimitiveString"] = _make_template(
            "PrimitiveString",
            inputs=[{"name": "value", "type": "STRING"}],
            outputs=[{"name": "STRING", "type": "STRING"}],
            widget_names=["value"],
        )

    image_entry: dict = {
        "class_name": "SyntheticImageNode",
        "kind": "own",
        "pack": "synthetic_pack",
        "map_verdict": "native_subgraph",
        "workflows": 1,
        "instances": 1,
        "replacement_type": "builtin_layout",
        "builtin_nodes": [
            {"name": "NativeImageA", "flag": "none", "inputs": ["img_a", "mode"]},
            {
                "name": "NativeImageB",
                "flag": "none",
                "inputs": ["in_a", "in_b", "factor"],
            },
        ],
        "layout": {
            "nodes": [
                {
                    "key": "a",
                    "class_type": "ByteDanceSeedreamNodeV3"
                    if paid_node_in_layout
                    else "NativeImageA",
                    "values": {},
                },
                {"key": "b", "class_type": "NativeImageB", "values": {"factor": 2}},
            ],
            "links": [{"from": "a.0", "to": "b.in_a"}],
            "inputs": {"image": ["a.img_a", "b.in_b"]},
            "unused_inputs": ["unused_opt"],
            "outputs": {"0": "b.0"},
            "widgets": {"scale_mode": "a.mode"},
            "dropped_widgets": {"legacy_flag": False},
            "bypass": "skip",
        },
        "tests": [],
        "status": "candidate",
        "blocked_by": [],
        "updated": "2026-12-13",
    }
    if include_behaviours:
        image_entry["behaviours"] = _make_behaviours()

    text_entry: dict = {
        "class_name": "SyntheticTextNode",
        "kind": "own",
        "pack": "synthetic_pack",
        "map_verdict": "native_node",
        "workflows": 1,
        "instances": 1,
        "replacement_type": "builtin_layout",
        "builtin_nodes": [
            {"name": "PrimitiveString", "flag": "none", "inputs": ["value"]}
        ],
        "layout": {
            "nodes": [{"key": "p", "class_type": "PrimitiveString", "values": {}}],
            "links": [],
            "inputs": {},
            "unused_inputs": [],
            "outputs": {"0": "p.0"},
            "widgets": {"text": "p.value"},
            "dropped_widgets": {},
            "bypass": "keep_mode",
        },
        "tests": [],
        "status": "candidate",
        "blocked_by": [],
        "updated": "2026-12-13",
    }
    if include_behaviours:
        text_entry["behaviours"] = _make_behaviours()

    return {
        "schema_version": 1,
        "reference_versions": {"comfyui": "0.48.2", "frontend": "1.61.13"},
        "editor_reference": {"comfyui": "0.48.2", "frontend": "1.61.13"},
        "editor_templates": templates,
        "decisions": [],
        "entries": [image_entry, text_entry],
    }


class _StubComfyState:
    def __init__(self) -> None:
        self.posted_graphs: list[dict] = []
        self.object_info: dict = {
            "NativeImageA": {"api_node": False},
            "NativeImageB": {"api_node": False},
            "PrimitiveString": {"api_node": False},
            "CustomApiNode": {"api_node": True},
        }
        self.mode: str = "ok"  # ok | diff_image | error | cached
        self.png_counter = 0
        self.views: dict[str, bytes] = {}
        self.histories: dict[str, dict] = {}


def _start_stub_server(state: _StubComfyState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, code: int, payload: object) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/object_info":
                self._send_json(200, state.object_info)
                return
            if parsed.path.startswith("/history/"):
                pid = parsed.path.split("/history/", 1)[1]
                entry = state.histories.get(pid)
                self._send_json(200, {pid: entry} if entry else {})
                return
            if parsed.path == "/view":
                qs = urllib.parse.parse_qs(parsed.query)
                fname = (qs.get("filename") or [""])[0]
                data = state.views.get(fname, b"")
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/prompt":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            graph = body["prompt"]
            state.posted_graphs.append(graph)
            pid = f"pid-{len(state.posted_graphs)}"

            for node in graph.values():
                cls = node.get("class_type")
                inputs = node.get("inputs") or {}
                if cls == "NonExistentStandinNode":
                    self._send_json(200, {"node_errors": {"bad": "unknown node"}})
                    return
                if (
                    cls == "ComfySwitchNode"
                    and inputs.get("switch") is True
                    and "on_true" not in inputs
                ):
                    self._send_json(200, {"node_errors": {"switch": "missing on_true"}})
                    return

            if state.mode == "error":
                state.histories[pid] = {
                    "status": {
                        "completed": False,
                        "status_str": "error",
                        "messages": [
                            [
                                "execution_error",
                                {
                                    "node_type": "SyntheticImageNode",
                                    "exception_message": "boom exploded",
                                },
                            ]
                        ],
                    },
                    "outputs": {},
                }
                self._send_json(200, {"prompt_id": pid})
                return

            if state.mode == "cached":
                state.histories[pid] = {
                    "status": {
                        "completed": True,
                        "status_str": "success",
                        "messages": [["execution_cached", {"nodes": ["1", "2"]}]],
                    },
                    "outputs": {},
                }
                self._send_json(200, {"prompt_id": pid})
                return

            outputs: dict[str, dict] = {}
            for nid, node in graph.items():
                if node["class_type"] == "PreviewImage":
                    state.png_counter += 1
                    fname = f"img_{state.png_counter}.png"
                    if state.mode == "diff_image" and state.png_counter % 2 == 0:
                        state.views[fname] = b"\x89PNG-DIFF"
                    else:
                        state.views[fname] = b"\x89PNG-MATCH"
                    outputs[nid] = {
                        "images": [{"filename": fname, "subfolder": "", "type": "temp"}]
                    }
                elif node["class_type"] == "PreviewAny":
                    outputs[nid] = {"text": ["synthetic-text-match"]}

            state.histories[pid] = {
                "status": {"completed": True, "status_str": "success", "messages": []},
                "outputs": outputs,
            }
            self._send_json(200, {"prompt_id": pid})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_list_and_missing_url(tmp_path: Path, capsys) -> None:
    mod = _load_module()
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(_make_synthetic_record()), encoding="utf-8")

    rc = mod.main(["--list", "--record", str(rec_path)])
    assert rc == 0
    out = capsys.readouterr().out.splitlines()
    assert "provider-gate" in out
    assert "provider-lazy" in out
    assert "SyntheticImageNode" in out
    assert "SyntheticTextNode" in out

    with pytest.raises(SystemExit) as exc:
        mod.main(["SyntheticImageNode", "--record", str(rec_path)])
    assert exc.value.code == 2


def test_layout_graph_builder_image_and_text_json(tmp_path: Path, capsys) -> None:
    mod = _load_module()
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(_make_synthetic_record()), encoding="utf-8")
    state = _StubComfyState()
    srv, url = _start_stub_server(state)
    try:
        rc = mod.main(
            ["SyntheticImageNode", "--url", url, "--record", str(rec_path), "--json"]
        )
        assert rc == 0
        line = capsys.readouterr().out.strip()
        tr = json.loads(line)
        assert tr["name"] == "SyntheticImageNode"
        assert tr["cases_total"] == 1
        assert tr["cases_passed"] == 1

        # Verify graph structure: fan-out inputs, internal link, values, widgets,
        # unused_inputs & dropped_widgets on custom node ONLY.
        graph = state.posted_graphs[0]
        by_type = {n["class_type"]: n["inputs"] for n in graph.values()}
        assert by_type["NativeImageB"]["factor"] == 2
        assert by_type["NativeImageA"]["img_a"] == by_type["NativeImageB"]["in_b"]
        assert isinstance(by_type["NativeImageB"]["in_a"], list)
        assert "unused_opt" not in by_type["NativeImageA"]
        assert "legacy_flag" not in by_type["NativeImageA"]
        assert by_type["SyntheticImageNode"]["legacy_flag"] is False
        assert "unused_opt" in by_type["SyntheticImageNode"]
        assert (
            by_type["SyntheticImageNode"]["scale_mode"]
            == by_type["NativeImageA"]["mode"]
        )

        # Text node comparison via PreviewAny
        rc2 = mod.main(
            ["SyntheticTextNode", "--url", url, "--record", str(rec_path), "--json"]
        )
        assert rc2 == 0
        tr2 = json.loads(capsys.readouterr().out.strip())
        assert tr2["cases_passed"] == 1
    finally:
        srv.shutdown()


def test_all_and_provider_gate_fresh_inputs(tmp_path: Path, capsys) -> None:
    mod = _load_module()
    rec_path = tmp_path / "record.json"
    rec = _make_synthetic_record()
    # Keep only layout entries + provider-gate test by running SyntheticImageNode & SyntheticTextNode
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    state = _StubComfyState()
    srv, url = _start_stub_server(state)
    try:
        # Run provider-gate twice and verify colors are fresh each run (T085)
        rc1 = mod.main(["provider-gate", "--url", url, "--record", str(rec_path)])
        rc2 = mod.main(["provider-gate", "--url", url, "--record", str(rec_path)])
        assert rc1 == 0 and rc2 == 0
        colors1 = [
            n["inputs"]["color"]
            for n in state.posted_graphs[0].values()
            if n["class_type"] == "EmptyImage"
        ]
        colors2 = [
            n["inputs"]["color"]
            for n in state.posted_graphs[1].values()
            if n["class_type"] == "EmptyImage"
        ]
        assert colors1 != colors2
        masks = [
            [
                n["inputs"]["value"]
                for n in graph.values()
                if n["class_type"] == "SolidMask"
            ]
            for graph in state.posted_graphs
        ]
        assert masks[0] and masks[0] != masks[1]
    finally:
        srv.shutdown()


def test_provider_gate_reports_error_after_cache_event(monkeypatch) -> None:
    mod = _load_module()
    server = mod.Server("http://127.0.0.1")
    status = {
        "completed": False,
        "status_str": "error",
        "messages": [
            ["execution_cached", {"nodes": ["1"]}],
            ["execution_error", {"exception_message": "gate failed"}],
        ],
    }
    replies = {
        "/object_info": {},
        "/prompt": {"prompt_id": "test"},
        "/history/test": {"test": {"status": status}},
    }
    monkeypatch.setattr(
        server, "call", lambda path, *args: json.dumps(replies[path]).encode()
    )
    with pytest.raises(mod.EquivalenceError, match="gate failed"):
        mod.provider_gate(server)


@pytest.mark.parametrize("name", ["SyntheticImageNode", "provider-gate"])
def test_error_and_cached_failures(tmp_path: Path, capsys, name: str) -> None:
    mod = _load_module()
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(_make_synthetic_record()), encoding="utf-8")
    state = _StubComfyState()
    srv, url = _start_stub_server(state)
    try:
        state.mode = "error"
        rc_err = mod.main([name, "--url", url, "--record", str(rec_path)])
        assert rc_err == 1
        err_text = capsys.readouterr().err
        assert "boom exploded" in err_text

        state.mode = "cached"
        rc_cache = mod.main([name, "--url", url, "--record", str(rec_path)])
        assert rc_cache == 1
        cache_err = capsys.readouterr().err
        assert "execution_cached" in cache_err
    finally:
        srv.shutdown()


def test_paid_generator_class_refused_before_prompt(tmp_path: Path, capsys) -> None:
    mod = _load_module()
    state = _StubComfyState()
    srv, url = _start_stub_server(state)
    try:
        # 1. Known paid class in layout
        rec_known = _make_synthetic_record(paid_node_in_layout=True)
        rec_known_path = tmp_path / "record_known.json"
        rec_known_path.write_text(json.dumps(rec_known), encoding="utf-8")
        rc1 = mod.main(
            ["SyntheticImageNode", "--url", url, "--record", str(rec_known_path)]
        )
        assert rc1 == 1
        assert len(state.posted_graphs) == 0
        assert "ByteDanceSeedreamNodeV3" in capsys.readouterr().err

        # 2. /object_info api_node: true
        rec_api = _make_synthetic_record()
        rec_api["entries"][0]["layout"]["nodes"][0]["class_type"] = "CustomApiNode"
        rec_api_path = tmp_path / "record_api.json"
        rec_api_path.write_text(json.dumps(rec_api), encoding="utf-8")
        rc2 = mod.main(
            ["SyntheticImageNode", "--url", url, "--record", str(rec_api_path)]
        )
        assert rc2 == 1
        assert len(state.posted_graphs) == 0
        assert "CustomApiNode" in capsys.readouterr().err
    finally:
        srv.shutdown()


def test_write_record_statuses(tmp_path: Path) -> None:
    mod = _load_module()
    state = _StubComfyState()
    srv, url = _start_stub_server(state)
    try:
        # 1. Verified when pass + behaviours + editor_templates
        rec_path = tmp_path / "rec_verified.json"
        rec_path.write_text(json.dumps(_make_synthetic_record()), encoding="utf-8")
        assert (
            mod.main(
                [
                    "SyntheticImageNode",
                    "--url",
                    url,
                    "--record",
                    str(rec_path),
                    "--write-record",
                ]
            )
            == 0
        )
        saved = json.loads(rec_path.read_text(encoding="utf-8"))
        assert saved["entries"][0]["status"] == "verified"
        assert len(saved["entries"][0]["tests"]) == 1

        # 2. Candidate when behaviours missing
        rec_no_beh = tmp_path / "rec_no_beh.json"
        rec_no_beh.write_text(
            json.dumps(_make_synthetic_record(include_behaviours=False)),
            encoding="utf-8",
        )
        assert (
            mod.main(
                [
                    "SyntheticImageNode",
                    "--url",
                    url,
                    "--record",
                    str(rec_no_beh),
                    "--write-record",
                ]
            )
            == 0
        )
        assert (
            json.loads(rec_no_beh.read_text(encoding="utf-8"))["entries"][0]["status"]
            == "candidate"
        )

        # 3. Candidate when editor_templates missing
        rec_no_tmpl = tmp_path / "rec_no_tmpl.json"
        rec_no_tmpl.write_text(
            json.dumps(_make_synthetic_record(include_templates=False)),
            encoding="utf-8",
        )
        assert (
            mod.main(
                [
                    "SyntheticImageNode",
                    "--url",
                    url,
                    "--record",
                    str(rec_no_tmpl),
                    "--write-record",
                ]
            )
            == 0
        )
        assert (
            json.loads(rec_no_tmpl.read_text(encoding="utf-8"))["entries"][0]["status"]
            == "candidate"
        )

        # 4. Failed when case fails
        state.mode = "diff_image"
        rec_fail = tmp_path / "rec_fail.json"
        rec_fail.write_text(json.dumps(_make_synthetic_record()), encoding="utf-8")
        assert (
            mod.main(
                [
                    "SyntheticImageNode",
                    "--url",
                    url,
                    "--record",
                    str(rec_fail),
                    "--write-record",
                ]
            )
            == 1
        )
        saved_fail = json.loads(rec_fail.read_text(encoding="utf-8"))
        assert saved_fail["entries"][0]["status"] == "failed"
    finally:
        srv.shutdown()


def test_list_includes_core_only_named_tests(tmp_path: Path, capsys) -> None:
    mod = _load_module()
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(_make_synthetic_record()), encoding="utf-8")

    rc = mod.main(["--list", "--record", str(rec_path)])
    assert rc == 0
    out = capsys.readouterr().out.splitlines()
    for name in (
        "lazy-switch-kj",
        "get-image-size-and-count",
        "something-to-string",
        "simple-remove-think",
    ):
        assert name in out


def test_core_only_named_equivalence_tests(tmp_path: Path, capsys) -> None:
    mod = _load_module()
    rec = _make_synthetic_record()
    for cls_name in (
        "LazySwitchKJ",
        "GetImageSizeAndCount",
        "SomethingToString",
        "SimpleRemoveThinkNode",
    ):
        rec["entries"].append(
            {
                "class_name": cls_name,
                "kind": "third_party",
                "pack": "vendored",
                "map_verdict": "core_only",
                "workflows": 1,
                "instances": 1,
                "replacement_type": "builtin_layout",
                "builtin_nodes": [],
                "tests": [],
                "status": "candidate",
                "blocked_by": [],
                "updated": "2026-12-13",
            }
        )
    rec_path = tmp_path / "rec_core_only.json"
    rec_path.write_text(json.dumps(rec), encoding="utf-8")

    state = _StubComfyState()
    srv, url = _start_stub_server(state)
    try:
        # 1. lazy-switch-kj (4 cases: True/False x image/string)
        assert (
            mod.main(
                [
                    "lazy-switch-kj",
                    "--url",
                    url,
                    "--record",
                    str(rec_path),
                    "--json",
                    "--write-record",
                ]
            )
            == 0
        )
        tr_lazy = json.loads(capsys.readouterr().out.strip())
        assert tr_lazy["name"] == "lazy-switch-kj"
        assert tr_lazy["cases_total"] == 4
        assert tr_lazy["cases_passed"] == 4
        lazy_graph = state.posted_graphs[0]
        lazy_types = [n["class_type"] for n in lazy_graph.values()]
        assert lazy_types.count("LazySwitchKJ") == 4
        assert lazy_types.count("ComfySwitchNode") == 4

        # 2. get-image-size-and-count (8 cases: 2 configs x 4 outputs)
        assert (
            mod.main(
                [
                    "get-image-size-and-count",
                    "--url",
                    url,
                    "--record",
                    str(rec_path),
                    "--json",
                    "--write-record",
                ]
            )
            == 0
        )
        tr_size = json.loads(capsys.readouterr().out.strip())
        assert tr_size["name"] == "get-image-size-and-count"
        assert tr_size["cases_total"] == 8
        assert tr_size["cases_passed"] == 8
        size_graph = state.posted_graphs[1]
        size_types = [n["class_type"] for n in size_graph.values()]
        assert size_types.count("GetImageSizeAndCount") == 2
        assert size_types.count("GetImageSize") == 2

        # 3. something-to-string (4 cases: str, int, float, bool)
        assert (
            mod.main(
                [
                    "something-to-string",
                    "--url",
                    url,
                    "--record",
                    str(rec_path),
                    "--json",
                    "--write-record",
                ]
            )
            == 0
        )
        tr_str = json.loads(capsys.readouterr().out.strip())
        assert tr_str["name"] == "something-to-string"
        assert tr_str["cases_total"] == 4
        assert tr_str["cases_passed"] == 4
        str_graph = state.posted_graphs[2]
        str_nodes = [
            n for n in str_graph.values() if n["class_type"] == "SomethingToString"
        ]
        assert len(str_nodes) == 4
        assert all(
            n["inputs"]["prefix"] == "" and n["inputs"]["suffix"] == ""
            for n in str_nodes
        )

        # 4. simple-remove-think (3 cases: with_think, plain, capture_reference, no TextGenerate)
        assert (
            mod.main(
                [
                    "simple-remove-think",
                    "--url",
                    url,
                    "--record",
                    str(rec_path),
                    "--json",
                    "--write-record",
                ]
            )
            == 0
        )
        tr_think = json.loads(capsys.readouterr().out.strip())
        assert tr_think["name"] == "simple-remove-think"
        assert tr_think["cases_total"] == 3
        assert tr_think["cases_passed"] == 3
        think_graph = state.posted_graphs[3]
        think_types = [n["class_type"] for n in think_graph.values()]
        assert "TextGenerate" not in think_types
        assert think_types.count("RegexReplace") == 3
        assert think_types.count("StringReplace") == 3
        regex_nodes = [
            n for n in think_graph.values() if n["class_type"] == "RegexReplace"
        ]
        assert any(n["inputs"].get("replace") == r"\1" for n in regex_nodes)
        assert all(n["inputs"].get("dotall") is True for n in regex_nodes)

        saved = json.loads(rec_path.read_text(encoding="utf-8"))
        by_cls = {e["class_name"]: e for e in saved["entries"]}
        for cls_name in (
            "LazySwitchKJ",
            "GetImageSizeAndCount",
            "SomethingToString",
            "SimpleRemoveThinkNode",
        ):
            assert len(by_cls[cls_name]["tests"]) == 1
    finally:
        srv.shutdown()


def test_downscale_cases_t037_grayscale_and_area_vs_lanczos(
    tmp_path: Path, capsys
) -> None:
    mod = _load_module()

    def _downscale_entry(
        class_name: str, upscale_method: str, has_widget: bool
    ) -> dict:
        return {
            "class_name": class_name,
            "kind": "own",
            "pack": "spark",
            "map_verdict": "native_subgraph",
            "workflows": 1,
            "instances": 1,
            "replacement_type": "builtin_layout",
            "builtin_nodes": [],
            "layout": {
                "nodes": [
                    {"key": "sz", "class_type": "GetImageSize", "values": {}},
                    {
                        "key": "scaled",
                        "class_type": "ImageScale",
                        "values": {
                            "upscale_method": upscale_method,
                            "crop": "disabled",
                        },
                    },
                    {"key": "sw", "class_type": "ComfySwitchNode", "values": {}},
                ],
                "links": [
                    {"from": "sz.0", "to": "scaled.width"},
                    {"from": "sz.1", "to": "scaled.height"},
                    {"from": "scaled.0", "to": "sw.on_true"},
                ],
                "inputs": {"image": ["sz.image", "scaled.image", "sw.on_false"]},
                "unused_inputs": [],
                "outputs": {"0": "sw.0"},
                "widgets": {"max_edge": "scaled.width"} if has_widget else {},
                "dropped_widgets": {},
                "bypass": "skip",
            },
            "tests": [],
            "status": "candidate",
            "blocked_by": [],
            "updated": "2026-12-13",
        }

    rec = _make_synthetic_record()
    rec["entries"].append(_downscale_entry("SparkAnyPaintWorkingImage", "area", True))
    rec["entries"].append(
        _downscale_entry("SparkDownscaleLongestSide1536", "lanczos", False)
    )
    rec_path = tmp_path / "rec_downscale.json"
    rec_path.write_text(json.dumps(rec), encoding="utf-8")

    state = _StubComfyState()
    srv, url = _start_stub_server(state)
    try:
        assert (
            mod.main(
                [
                    "SparkAnyPaintWorkingImage",
                    "--url",
                    url,
                    "--record",
                    str(rec_path),
                    "--json",
                ]
            )
            == 0
        )
        tr_any = json.loads(capsys.readouterr().out.strip())
        assert tr_any["cases_total"] == 4
        assert tr_any["cases_passed"] == 4

        assert (
            mod.main(
                [
                    "SparkDownscaleLongestSide1536",
                    "--url",
                    url,
                    "--record",
                    str(rec_path),
                    "--json",
                ]
            )
            == 0
        )
        tr_1536 = json.loads(capsys.readouterr().out.strip())
        assert tr_1536["cases_total"] == 4
        assert tr_1536["cases_passed"] == 4

        # First 4 graphs: SparkAnyPaintWorkingImage (area), including MaskToImage grayscale
        any_graphs = state.posted_graphs[:4]
        assert any(
            n["class_type"] == "MaskToImage" for g in any_graphs for n in g.values()
        )
        assert all(
            n["inputs"]["upscale_method"] == "area"
            for g in any_graphs
            for n in g.values()
            if n["class_type"] == "ImageScale"
        )

        # Next 4 graphs: SparkDownscaleLongestSide1536 (lanczos), including MaskToImage grayscale
        d1536_graphs = state.posted_graphs[4:8]
        assert any(
            n["class_type"] == "MaskToImage" for g in d1536_graphs for n in g.values()
        )
        assert all(
            n["inputs"]["upscale_method"] == "lanczos"
            for g in d1536_graphs
            for n in g.values()
            if n["class_type"] == "ImageScale"
        )
    finally:
        srv.shutdown()


def test_provider_lazy_fanout_both_polarities_and_r7_checks(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    mod = _load_module()
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(_make_synthetic_record()), encoding="utf-8")

    state = _StubComfyState()
    srv, url = _start_stub_server(state)

    ws_call_idx = {"n": 0}

    class _FakeWS:
        def __init__(self, frames: list[str]) -> None:
            self._frames = list(frames)

        def recv(self) -> str:
            return self._frames.pop(0)

        def close(self) -> None:
            return

    def _fake_create_connection(ws_url: str, sslopt=None, timeout: int = 120):
        idx = ws_call_idx["n"]
        ws_call_idx["n"] += 1
        pid = f"pid-{idx + 1}"
        # In provider_lazy: node 3 is paid_a (choice=True), node 4 is paid_b (choice=False)
        selected_node = "3" if idx == 0 else "4"
        frames = [
            json.dumps(
                {
                    "type": "executing",
                    "data": {"prompt_id": pid, "node": selected_node},
                }
            ),
            json.dumps({"type": "executing", "data": {"prompt_id": pid, "node": None}}),
        ]
        return _FakeWS(frames)

    monkeypatch.setitem(
        sys.modules,
        "websocket",
        types.SimpleNamespace(create_connection=_fake_create_connection),
    )

    try:
        rc = mod.main(
            ["provider-lazy", "--url", url, "--record", str(rec_path), "--json"]
        )
        assert rc == 0
        tr = json.loads(capsys.readouterr().out.strip())
        assert tr["name"] == "provider-lazy"
        assert tr["cases_total"] == 6
        assert tr["cases_passed"] == 6

        # Graphs 2 and 3 are fan-out=7 for switch=True and switch=False
        fan_true = state.posted_graphs[2]
        fan_false = state.posted_graphs[3]
        assert (
            sum(1 for n in fan_true.values() if n["class_type"] == "PreviewImage") == 7
        )
        assert (
            sum(1 for n in fan_false.values() if n["class_type"] == "PreviewImage") == 7
        )
        sw_true = next(
            n for n in fan_true.values() if n["class_type"] == "ComfySwitchNode"
        )
        sw_false = next(
            n for n in fan_false.values() if n["class_type"] == "ComfySwitchNode"
        )
        assert sw_true["inputs"]["switch"] is True
        assert sw_false["inputs"]["switch"] is False
    finally:
        srv.shutdown()
