"""CLI integration tests for `comfygo workflow record` (Feature 009 Leaf 4C)."""

from __future__ import annotations

import copy
import http.server
import json
import os
import pathlib
import subprocess
import threading

import pytest

from custom_nodes.comfygo_model_registry import workflow_cli as cli

REPO_DIR = pathlib.Path(__file__).resolve().parents[3]
COMFY_LOCAL = REPO_DIR / "scripts" / "comfy-local"
FIXTURES_DIR = pathlib.Path(__file__).resolve().parent / "fixtures" / "native_migration"
VALID_RECORD_PATH = FIXTURES_DIR / "record_valid.json"
OBJECT_INFO_PATH = FIXTURES_DIR / "object_info_stub.json"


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


def _start_object_info_stub(
    object_info: dict,
) -> tuple[http.server.HTTPServer, threading.Thread, list[tuple[str, str]]]:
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
    return server, thread, requests_seen


def test_record_check_cli(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_ok = cli.main(["record", "check", "--record", str(VALID_RECORD_PATH)])
    assert rc_ok == 0
    payload_ok = json.loads(capsys.readouterr().out)
    assert payload_ok == {"ok": True, "errors": []}

    broken = json.loads(VALID_RECORD_PATH.read_text(encoding="utf-8"))
    del broken["editor_reference"]
    broken_path = tmp_path / "broken.json"
    broken_path.write_text(json.dumps(broken), encoding="utf-8")

    rc_bad = cli.main(["record", "check", "--record", str(broken_path)])
    assert rc_bad == 1
    payload_bad = json.loads(capsys.readouterr().out)
    assert payload_bad["ok"] is False
    assert payload_bad["errors"]

    rc_missing = cli.main(
        ["record", "check", "--record", str(tmp_path / "missing.json")]
    )
    assert rc_missing == 2
    capsys.readouterr()

    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text("{not valid json", encoding="utf-8")
    rc_invalid = cli.main(["record", "check", "--record", str(invalid_json)])
    assert rc_invalid == 2


def test_record_render_cli(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    metadata_md, _survey_md, _migration_md = _write_marker_docs(tmp_path)

    rc_render = cli.main(
        [
            "record",
            "render",
            "--record",
            str(VALID_RECORD_PATH),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc_render == 0
    payload_render = json.loads(capsys.readouterr().out)
    assert payload_render["ok"] is True
    assert payload_render["check"] is False
    assert "## Decisions for 4 node types" in metadata_md.read_text(encoding="utf-8")

    rc_check_ok = cli.main(
        [
            "record",
            "render",
            "--record",
            str(VALID_RECORD_PATH),
            "--repo-root",
            str(tmp_path),
            "--check",
        ]
    )
    assert rc_check_ok == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    drifted_text = metadata_md.read_text(encoding="utf-8").replace(
        "## Decisions for 4 node types", "## Decisions for 99 node types"
    )
    metadata_md.write_text(drifted_text, encoding="utf-8")

    rc_check_drift = cli.main(
        [
            "record",
            "render",
            "--record",
            str(VALID_RECORD_PATH),
            "--repo-root",
            str(tmp_path),
            "--check",
        ]
    )
    assert rc_check_drift == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert "## Decisions for 99 node types" in metadata_md.read_text(encoding="utf-8")

    metadata_md.write_text("# No markers\n", encoding="utf-8")
    rc_missing_marker = cli.main(
        [
            "record",
            "render",
            "--record",
            str(VALID_RECORD_PATH),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc_missing_marker == 1
    capsys.readouterr()

    broken = json.loads(VALID_RECORD_PATH.read_text(encoding="utf-8"))
    del broken["editor_templates"]
    broken_path = tmp_path / "broken_render.json"
    broken_path.write_text(json.dumps(broken), encoding="utf-8")
    rc_invalid_rec = cli.main(
        [
            "record",
            "render",
            "--record",
            str(broken_path),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc_invalid_rec == 1


def test_record_builtins_cli(capsys: pytest.CaptureFixture[str]) -> None:
    object_info = json.loads(OBJECT_INFO_PATH.read_text(encoding="utf-8"))

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["record", "builtins", "--record", str(VALID_RECORD_PATH)])
    assert exc_info.value.code == 2

    server, thread, requests_seen = _start_object_info_stub(object_info)
    try:
        port = server.server_address[1]
        rc_ok = cli.main(
            [
                "record",
                "builtins",
                "--host",
                f"http://127.0.0.1:{port}",
                "--record",
                str(VALID_RECORD_PATH),
            ]
        )
        assert rc_ok == 0
        report_ok = json.loads(capsys.readouterr().out)
        assert report_ok["ok"] is True
        assert requests_seen == [("GET", "/object_info")]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    bad_info = copy.deepcopy(object_info)
    del bad_info["DemoBuiltinMirror"]
    bad_info["DemoBuiltinScale"]["experimental"] = True
    bad_info["DemoBuiltinScale"]["input"]["required"]["extra"] = ["INT"]

    bad_server, bad_thread, bad_requests = _start_object_info_stub(bad_info)
    try:
        bad_port = bad_server.server_address[1]
        rc_bad = cli.main(
            [
                "record",
                "builtins",
                "--host",
                f"http://127.0.0.1:{bad_port}",
                "--record",
                str(VALID_RECORD_PATH),
            ]
        )
        assert rc_bad == 1
        report_bad = json.loads(capsys.readouterr().out)
        assert report_bad["ok"] is False
        assert "DemoBuiltinMirror" in report_bad["missing"]
        assert report_bad["changed"]
        assert report_bad["flag_changed"]
        assert bad_requests == [("GET", "/object_info")]
    finally:
        bad_server.shutdown()
        bad_server.server_close()
        bad_thread.join(timeout=2)


def test_comfy_local_workflow_record_check_subprocess(tmp_path: pathlib.Path) -> None:
    env = os.environ.copy()
    env["UV_CACHE_DIR"] = "/tmp/uv-cache"

    proc_ok = subprocess.run(
        [
            str(COMFY_LOCAL),
            "workflow",
            "record",
            "check",
            "--record",
            str(VALID_RECORD_PATH),
        ],
        cwd=REPO_DIR,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert json.loads(proc_ok.stdout.strip().splitlines()[-1])["ok"] is True

    broken = json.loads(VALID_RECORD_PATH.read_text(encoding="utf-8"))
    del broken["editor_reference"]
    broken_path = tmp_path / "broken_subproc.json"
    broken_path.write_text(json.dumps(broken), encoding="utf-8")

    proc_bad = subprocess.run(
        [str(COMFY_LOCAL), "workflow", "record", "check", "--record", str(broken_path)],
        cwd=REPO_DIR,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    assert json.loads(proc_bad.stdout.strip().splitlines()[-1])["ok"] is False

    proc_missing = subprocess.run(
        [
            str(COMFY_LOCAL),
            "workflow",
            "record",
            "check",
            "--record",
            str(tmp_path / "missing.json"),
        ],
        cwd=REPO_DIR,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc_missing.returncode == 2
