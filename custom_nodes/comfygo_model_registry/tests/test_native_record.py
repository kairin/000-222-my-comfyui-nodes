"""Failing unit tests for native_record (Feature 009 T015)."""

from __future__ import annotations

import copy
import http.client
import http.server
import json
import pathlib
import threading

import pytest

from custom_nodes.comfygo_model_registry import native_record as nr

FIXTURES_DIR = pathlib.Path(__file__).resolve().parent / "fixtures" / "native_migration"
VALID_RECORD_PATH = FIXTURES_DIR / "record_valid.json"
OBJECT_INFO_PATH = FIXTURES_DIR / "object_info_stub.json"


def _load_valid() -> dict:
    return json.loads(VALID_RECORD_PATH.read_text(encoding="utf-8"))


def _write_marker_docs(
    repo_root: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    docs = repo_root / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    metadata_md = docs / "native-metadata.md"
    metadata_md.write_text(
        """# Native ComfyUI migration map

<!-- native-record:begin own-total -->

## Decisions for 0 node types

<!-- native-record:end own-total -->

<!-- native-record:begin own-native-node -->

### Native node (0)

| Current node | Native option | Behavior to preserve |
|---|---|---|

<!-- native-record:end own-native-node -->

<!-- native-record:begin own-native-subgraph -->

### Native subgraph (0)

| Current node | Native option | Behavior to preserve |
|---|---|---|

<!-- native-record:end own-native-subgraph -->

<!-- native-record:begin own-simplify -->

### Simplify (0)

| Current node | Native option | Behavior to preserve |
|---|---|---|

<!-- native-record:end own-simplify -->

<!-- native-record:begin own-retain -->

### Retain (0)

| Current node | Native option | Behavior to preserve |
|---|---|---|

<!-- native-record:end own-retain -->
""",
        encoding="utf-8",
    )

    survey_md = docs / "native-node-survey.md"
    survey_md.write_text(
        """# Native node survey

<!-- native-record:begin third-party-summary -->

Across 0 third-party node types in 0 packages: 0 core-only, 0 core-partial, 0 need a node of your own, 0 not assessed.

<!-- native-record:end third-party-summary -->

<!-- native-record:begin third-party-verdicts -->

| Node type | Package | Workflows | Instances | Verdict | Type check | Built-in nodes named | Status |
|---|---|---|---|---|---|---|---|

<!-- native-record:end third-party-verdicts -->

<!-- native-record:begin check-provider-gate -->

| Custom node | Built-in layout | Result at the API level |
|---|---|---|
| `DemoSwapNode` | `DemoBuiltinScale` | Verified synthetic |

<!-- native-record:end check-provider-gate -->
""",
        encoding="utf-8",
    )

    migration_md = docs / "native-migration.md"
    migration_md.write_text(
        """# Native migration status

<!-- native-record:begin status-summary -->

Status summary placeholder.

<!-- native-record:end status-summary -->

<!-- native-record:begin first-set-own -->

Own table placeholder.

<!-- native-record:end first-set-own -->

<!-- native-record:begin first-set-third-party -->

Third-party table placeholder.

<!-- native-record:end first-set-third-party -->
""",
        encoding="utf-8",
    )
    return metadata_md, survey_md, migration_md


def test_load_save_and_find_entry(tmp_path: pathlib.Path) -> None:
    record = nr.load_record(VALID_RECORD_PATH)
    assert record["schema_version"] == 1
    assert nr.find_entry(record, "DemoSwapNode") is not None
    assert nr.find_entry(record, "DemoPipe|Node") is not None
    assert nr.find_entry(record, "DemoSwap") is None

    out_path = tmp_path / "saved.json"
    nr.save_record(record, out_path)
    assert nr.load_record(out_path) == record


def test_load_record_missing_and_invalid_json(tmp_path: pathlib.Path) -> None:
    with pytest.raises((FileNotFoundError, OSError, ValueError)):
        nr.load_record(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises((json.JSONDecodeError, ValueError)):
        nr.load_record(bad)


def test_check_record_valid_fixture_passes() -> None:
    record = _load_valid()
    assert nr.check_record(record) == []


def test_check_record_editor_reference_and_templates_required() -> None:
    rec1 = _load_valid()
    del rec1["editor_reference"]
    assert nr.check_record(rec1)

    rec2 = _load_valid()
    rec2["editor_reference"]["comfyui"] = ""
    assert nr.check_record(rec2)

    rec3 = _load_valid()
    del rec3["editor_templates"]
    assert nr.check_record(rec3)


def test_check_record_editor_template_invariants() -> None:
    rec_key = _load_valid()
    rec_key["editor_templates"]["WrongKey"] = copy.deepcopy(
        rec_key["editor_templates"]["DemoSwapNode"]
    )
    assert nr.check_record(rec_key)

    for forbidden in ("id", "pos", "order"):
        rec_field = _load_valid()
        rec_field["editor_templates"]["DemoSwapNode"]["node"][forbidden] = 1
        assert nr.check_record(rec_field)

    rec_link = _load_valid()
    rec_link["editor_templates"]["DemoSwapNode"]["node"]["inputs"][0]["link"] = 99
    assert nr.check_record(rec_link)

    rec_links = _load_valid()
    rec_links["editor_templates"]["DemoSwapNode"]["node"]["outputs"][0]["links"] = [99]
    assert nr.check_record(rec_links)

    rec_wn_len = _load_valid()
    rec_wn_len["editor_templates"]["DemoSwapNode"]["widget_names"] = ["mode"]
    assert nr.check_record(rec_wn_len)

    rec_wn_keys = _load_valid()
    rec_wn_keys["editor_templates"]["DemoSwapNode"]["node"]["widgets_values_named"] = {
        "mode": "fast",
        "other": False,
    }
    assert nr.check_record(rec_wn_keys)


def test_check_record_verified_requires_templates_and_builtin_inputs() -> None:
    rec_missing_tpl = _load_valid()
    del rec_missing_tpl["editor_templates"]["DemoSwapNode"]
    assert nr.check_record(rec_missing_tpl)

    rec_missing_builtin_tpl = _load_valid()
    del rec_missing_builtin_tpl["editor_templates"]["DemoBuiltinScale"]
    assert nr.check_record(rec_missing_builtin_tpl)

    rec_empty_inputs = _load_valid()
    rec_empty_inputs["entries"][0]["builtin_nodes"][0]["inputs"] = []
    assert nr.check_record(rec_empty_inputs)


def test_check_record_candidate_without_templates_allowed() -> None:
    record = _load_valid()
    assert nr.find_entry(record, "DemoSubgraphNode")["status"] == "candidate"
    assert "DemoSubgraphNode" not in record["editor_templates"]
    assert nr.check_record(record) == []


def test_check_record_layout_inputs_fanout_and_coverage() -> None:
    rec_fanout = _load_valid()
    rec_fanout["entries"][0]["builtin_nodes"].append(
        {"name": "DemoBuiltinMirror", "flag": "experimental", "inputs": ["image"]}
    )
    rec_fanout["entries"][0]["layout"]["nodes"].append(
        {"key": "mirror", "class_type": "DemoBuiltinMirror", "values": {}}
    )
    rec_fanout["entries"][0]["layout"]["inputs"]["image"] = [
        "scale.image",
        "mirror.image",
    ]
    rec_fanout["entries"][0]["layout"]["bypass"] = "skip"
    assert nr.check_record(rec_fanout) == []

    rec_dup_fanout = copy.deepcopy(rec_fanout)
    rec_dup_fanout["entries"][0]["layout"]["inputs"]["image"] = [
        "scale.image",
        "scale.image",
    ]
    assert nr.check_record(rec_dup_fanout)

    rec_empty_fanout = copy.deepcopy(rec_fanout)
    rec_empty_fanout["entries"][0]["layout"]["inputs"]["image"] = []
    assert nr.check_record(rec_empty_fanout)

    rec_missing_unused = _load_valid()
    rec_missing_unused["entries"][0]["layout"]["unused_inputs"] = []
    assert nr.check_record(rec_missing_unused)

    rec_missing_dropped = _load_valid()
    rec_missing_dropped["entries"][0]["layout"]["dropped_widgets"] = {}
    assert nr.check_record(rec_missing_dropped)


def test_check_record_layout_outputs_bypass_and_r1() -> None:
    rec_bad_out_key = _load_valid()
    rec_bad_out_key["entries"][0]["layout"]["outputs"] = {"9": "scale.0"}
    assert nr.check_record(rec_bad_out_key)

    rec_keep_multi = _load_valid()
    rec_keep_multi["entries"][0]["layout"]["nodes"].append(
        {"key": "mirror", "class_type": "DemoBuiltinMirror", "values": {}}
    )
    rec_keep_multi["entries"][0]["layout"]["bypass"] = "keep_mode"
    assert nr.check_record(rec_keep_multi)

    rec_bad_target = _load_valid()
    rec_bad_target["entries"][0]["layout"]["inputs"]["image"] = "scale.missing_socket"
    assert nr.check_record(rec_bad_target)

    rec_bad_value = _load_valid()
    rec_bad_value["entries"][0]["layout"]["nodes"][0]["values"]["nope"] = 1
    assert nr.check_record(rec_bad_value)

    rec_r1 = _load_valid()
    rec_r1["entries"][0]["layout"]["nodes"][0]["template"] = {}
    assert nr.check_record(rec_r1)


def test_render_documents_markers_escaping_and_drift(tmp_path: pathlib.Path) -> None:
    record = _load_valid()
    metadata_md, survey_md, _migration_md = _write_marker_docs(tmp_path)

    nr.render_documents(record, tmp_path, check=False)

    meta_text = metadata_md.read_text(encoding="utf-8")
    assert "## Decisions for 4 node types" in meta_text
    assert "### Native node (1)" in meta_text
    assert (
        "| `DemoSwapNode` | DemoBuiltinScale | Scale image with method. |" in meta_text
    )

    survey_text = survey_md.read_text(encoding="utf-8")
    assert (
        "Across 4 third-party node types in 2 packages: 1 core-only, 1 core-partial, 1 need a node of your own, 1 not assessed."
        in survey_text
    )
    assert (
        "| `DemoPipe\\|Node` | Demo-Third-Party | 3 | 5 | CORE-ONLY | pass | `DemoBuiltinScale` | not tested |"
        in survey_text
    )
    assert "| `DemoSwapNode` | `DemoBuiltinScale` | Verified synthetic |" in survey_text

    # No drift right after rendering.
    nr.render_documents(record, tmp_path, check=True)

    # Mutating rendered content causes check=True to fail without rewriting.
    drifted = meta_text.replace(
        "## Decisions for 4 node types", "## Decisions for 99 node types"
    )
    metadata_md.write_text(drifted, encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError)):
        nr.render_documents(record, tmp_path, check=True)
    assert "## Decisions for 99 node types" in metadata_md.read_text(encoding="utf-8")


def test_render_documents_missing_marker_and_unknown_gate_class(
    tmp_path: pathlib.Path,
) -> None:
    record = _load_valid()
    metadata_md, survey_md, _ = _write_marker_docs(tmp_path)

    survey_md.write_text(
        survey_md.read_text(encoding="utf-8").replace(
            "`DemoSwapNode`", "`MissingClass`"
        ),
        encoding="utf-8",
    )
    with pytest.raises((ValueError, RuntimeError)):
        nr.render_documents(record, tmp_path, check=False)

    metadata_md.write_text("# No markers\n", encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError)):
        nr.render_documents(record, tmp_path, check=False)


def test_compare_builtins_and_get_only_stub_server() -> None:
    record = _load_valid()
    object_info = json.loads(OBJECT_INFO_PATH.read_text(encoding="utf-8"))

    requests_seen: list[tuple[str, str]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests_seen.append(("GET", self.path))
            if self.path == "/object_info":
                body = json.dumps(object_info).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            requests_seen.append(("POST", self.path))
            self.send_response(405)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/object_info")
            resp = conn.getresponse()
            assert resp.status == 200
            fetched = json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()
        report = nr.compare_builtins(record, fetched)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert requests_seen == [("GET", "/object_info")]
    assert report["ok"] is True
    assert report["missing"] == []
    assert report["changed"] == []
    assert report["flag_changed"] == []

    bad_info = copy.deepcopy(object_info)
    del bad_info["DemoBuiltinMirror"]
    bad_info["DemoBuiltinScale"]["experimental"] = True
    bad_info["DemoBuiltinScale"]["input"]["required"]["extra"] = ["INT"]
    bad_report = nr.compare_builtins(record, bad_info)
    assert bad_report["ok"] is False
    assert "DemoBuiltinMirror" in bad_report["missing"]
    assert bad_report["changed"]
    assert bad_report["flag_changed"]


def test_repo_record_preserves_open1_and_reconciles_core_only() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    record_path = repo_root / "docs" / "native-migration-record.json"
    record = nr.load_record(record_path)
    assert nr.check_record(record) == []

    decisions = {d["id"]: d for d in record["decisions"]}
    assert decisions["OPEN-1"]["state"] == "open"

    for gate_name in (
        "SeedreamProviderChoice",
        "SeedreamProviderImage",
        "SeedreamProviderImageRGBA",
    ):
        gate_entry = nr.find_entry(record, gate_name)
        assert gate_entry is not None
        assert gate_entry["status"] == "verified"
        assert "OPEN-1" in gate_entry["blocked_by"]

    verified_own = [
        e for e in record["entries"] if e["kind"] == "own" and e["status"] == "verified"
    ]
    assert len(verified_own) == 9

    core_only = [e for e in record["entries"] if e.get("map_verdict") == "core_only"]
    assert len(core_only) == 12
    for entry in core_only:
        assert entry["status"] != "candidate"
        if entry["status"] in {"not_run", "failed"}:
            assert entry.get("reason")

    simple_think = nr.find_entry(record, "SimpleRemoveThinkNode")
    assert simple_think is not None
    assert "TextGenerate" not in {b["name"] for b in simple_think["builtin_nodes"]}
