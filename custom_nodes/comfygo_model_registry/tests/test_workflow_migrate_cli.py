"""CLI integration tests for `comfygo workflow migrate` (Feature 009 Leaf 12C)."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import pathlib
import shutil
import subprocess
import threading

import pytest

from custom_nodes.comfygo_model_registry import workflow_cli as cli

REPO_DIR = pathlib.Path(__file__).resolve().parents[3]
COMFY_LOCAL = REPO_DIR / "scripts" / "comfy-local"
FIXTURES_DIR = pathlib.Path(__file__).resolve().parent / "fixtures" / "native_migration"
RECORD_PATH = FIXTURES_DIR / "migrate_record.json"
MODES_WIDGETS_PATH = FIXTURES_DIR / "migrate_graph_modes_widgets.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_fixture(tmp_path: pathlib.Path, name: str = "wf.json") -> pathlib.Path:
    dst = tmp_path / name
    shutil.copy2(MODES_WIDGETS_PATH, dst)
    return dst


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


def test_migrate_dry_run_cli(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wf_in = _copy_fixture(tmp_path, "dry.json")
    wf_out = tmp_path / "dry.migrated.json"
    before_hash = _sha256(wf_in)

    rc = cli.main(
        [
            "migrate",
            "--workflow",
            str(wf_in),
            "--replace",
            "DemoWidgetSwap",
            "--output",
            str(wf_out),
            "--dry-run",
            "--record",
            str(RECORD_PATH),
        ]
    )

    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is True
    assert report["input_sha256"] == before_hash
    assert not wf_out.exists()
    assert _sha256(wf_in) == before_hash


@pytest.mark.parametrize("flag", ["--replace", "--class"])
def test_migrate_full_apply_replace_and_class_alias(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    wf_in = _copy_fixture(tmp_path, "apply.json")
    wf_out = tmp_path / "apply.migrated.json"
    before_hash = _sha256(wf_in)

    rc = cli.main(
        [
            "migrate",
            "--workflow",
            str(wf_in),
            flag,
            "DemoWidgetSwap",
            "--output",
            str(wf_out),
            "--record",
            str(RECORD_PATH),
        ]
    )

    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is False
    assert report["checkpoint_id"]
    assert wf_out.is_file()
    assert _sha256(wf_in) == before_hash
    assert (tmp_path / ".comfygo_debug").is_dir()


def test_migrate_host_get_object_info_only(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    wf_in = _copy_fixture(tmp_path, "host_ok.json")
    wf_out = tmp_path / "host_ok.migrated.json"
    object_info_ok = {
        "DemoBuiltinText": {
            "input": {"required": {"in_str": ["STRING"], "value": ["STRING"]}},
            "output": ["STRING"],
        }
    }

    server, thread, requests_seen = _start_object_info_stub(object_info_ok)
    try:
        port = server.server_address[1]
        rc_ok = cli.main(
            [
                "migrate",
                "--workflow",
                str(wf_in),
                "--replace",
                "DemoWidgetSwap",
                "--output",
                str(wf_out),
                "--host",
                f"http://127.0.0.1:{port}",
                "--record",
                str(RECORD_PATH),
            ]
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert rc_ok == 0
    report_ok = json.loads(capsys.readouterr().out)
    assert report_ok["check"]["ok"] is True
    assert requests_seen == [("GET", "/object_info")]
    assert not any(method == "POST" for method, _ in requests_seen)

    wf_in_bad = _copy_fixture(tmp_path, "host_bad.json")
    wf_out_bad = tmp_path / "host_bad.migrated.json"
    bad_server, bad_thread, bad_requests = _start_object_info_stub({})
    try:
        bad_port = bad_server.server_address[1]
        rc_bad = cli.main(
            [
                "migrate",
                "--workflow",
                str(wf_in_bad),
                "--replace",
                "DemoWidgetSwap",
                "--output",
                str(wf_out_bad),
                "--host",
                f"http://127.0.0.1:{bad_port}",
                "--record",
                str(RECORD_PATH),
            ]
        )
    finally:
        bad_server.shutdown()
        bad_server.server_close()
        bad_thread.join(timeout=2)

    assert rc_bad == 1
    report_bad = json.loads(capsys.readouterr().out)
    assert report_bad["check"]["ok"] is False
    assert wf_out_bad.is_file()
    assert bad_requests == [("GET", "/object_info")]


def test_migrate_refusals_exit_2_write_nothing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    protected_in_dir = tmp_path / "protected_in"
    protected_in_dir.mkdir()
    wf_prot_in = _copy_fixture(protected_in_dir, "prot_in.json")
    wf_out_1 = tmp_path / "out1.json"

    safe_dir = tmp_path / "safe"
    safe_dir.mkdir()
    wf_safe_in = _copy_fixture(safe_dir, "safe_in.json")
    protected_out_dir = tmp_path / "protected_out"
    protected_out_dir.mkdir()
    wf_prot_out = protected_out_dir / "prot_out.json"

    monkeypatch.setenv(
        "COMFYGO_PROTECTED_ROOTS",
        os.pathsep.join([str(protected_in_dir), str(protected_out_dir)]),
    )

    rc_prot_in = cli.main(
        [
            "migrate",
            "--workflow",
            str(wf_prot_in),
            "--replace",
            "DemoWidgetSwap",
            "--output",
            str(wf_out_1),
            "--record",
            str(RECORD_PATH),
        ]
    )
    assert rc_prot_in == 2
    assert not wf_out_1.exists()
    capsys.readouterr()

    rc_prot_out = cli.main(
        [
            "migrate",
            "--workflow",
            str(wf_safe_in),
            "--replace",
            "DemoWidgetSwap",
            "--output",
            str(wf_prot_out),
            "--record",
            str(RECORD_PATH),
        ]
    )
    assert rc_prot_out == 2
    assert not wf_prot_out.exists()
    capsys.readouterr()

    monkeypatch.delenv("COMFYGO_PROTECTED_ROOTS")

    for bad_class in ("MissingClass", "DemoUnverified", "DemoBlocked"):
        out_p = tmp_path / f"{bad_class}.json"
        rc_cls = cli.main(
            [
                "migrate",
                "--workflow",
                str(wf_safe_in),
                "--replace",
                bad_class,
                "--output",
                str(out_p),
                "--record",
                str(RECORD_PATH),
            ]
        )
        assert rc_cls == 2
        assert not out_p.exists()
        capsys.readouterr()

    before_safe_hash = _sha256(wf_safe_in)
    rc_same = cli.main(
        [
            "migrate",
            "--workflow",
            str(wf_safe_in),
            "--replace",
            "DemoWidgetSwap",
            "--output",
            str(wf_safe_in),
            "--record",
            str(RECORD_PATH),
        ]
    )
    assert rc_same == 2
    assert _sha256(wf_safe_in) == before_safe_hash
    capsys.readouterr()

    rc_missing = cli.main(
        [
            "migrate",
            "--workflow",
            str(tmp_path / "missing.json"),
            "--replace",
            "DemoWidgetSwap",
            "--record",
            str(RECORD_PATH),
        ]
    )
    assert rc_missing == 2
    capsys.readouterr()

    bad_json = tmp_path / "invalid.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    rc_invalid = cli.main(
        [
            "migrate",
            "--workflow",
            str(bad_json),
            "--replace",
            "DemoWidgetSwap",
            "--record",
            str(RECORD_PATH),
        ]
    )
    assert rc_invalid == 2


def test_comfy_local_workflow_migrate_subprocess(tmp_path: pathlib.Path) -> None:
    wf_in = _copy_fixture(tmp_path, "subproc.json")
    wf_out = tmp_path / "subproc.migrated.json"

    env = os.environ.copy()
    env["UV_CACHE_DIR"] = "/tmp/uv-cache"

    proc_dry = subprocess.run(
        [
            str(COMFY_LOCAL),
            "workflow",
            "migrate",
            "--workflow",
            str(wf_in),
            "--replace",
            "DemoWidgetSwap",
            "--output",
            str(wf_out),
            "--dry-run",
            "--record",
            str(RECORD_PATH),
        ],
        cwd=REPO_DIR,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc_dry.returncode == 0, proc_dry.stderr
    report_dry = json.loads(proc_dry.stdout.strip().splitlines()[-1])
    assert report_dry["dry_run"] is True
    assert not wf_out.exists()

    env_prot = env.copy()
    env_prot["COMFYGO_PROTECTED_ROOTS"] = str(tmp_path)
    proc_refuse = subprocess.run(
        [
            str(COMFY_LOCAL),
            "workflow",
            "migrate",
            "--workflow",
            str(wf_in),
            "--replace",
            "DemoWidgetSwap",
            "--output",
            str(wf_out),
            "--record",
            str(RECORD_PATH),
        ],
        cwd=REPO_DIR,
        env=env_prot,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc_refuse.returncode == 2
    assert not wf_out.exists()
