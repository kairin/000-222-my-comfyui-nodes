"""Offline tests for Vision Lab #167 R4 session logging and retrieval."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from scripts import vision_lab_log_reader as reader
from scripts import vision_lab_session_log as session_log


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: int) -> None:
        self.current = self.current + timedelta(seconds=seconds)


BASE_TIME = datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC)


def _make_logger(
    local_dir: Path,
    *,
    run_id: str = "run-001",
    release: str = "release-v-167",
    mode: str = "gpu",
    expected_steps: tuple[str, ...] = ("step0", "step1"),
    secrets: tuple[str, ...] = (),
    now_fn=None,
) -> session_log.SessionLogger:
    return session_log.SessionLogger(
        local_dir=local_dir,
        run_id=run_id,
        launcher_fingerprint="abc123def456",
        release=release,
        commit="deadbeef0000",
        mode=mode,
        expected_steps=expected_steps,
        secrets=secrets,
        now_fn=now_fn or _Clock(BASE_TIME),
    )


def test_pre_mount_failure_and_export_local_preserves_sanitized_error(tmp_path: Path):
    local_dir = tmp_path / "local"
    export_dir = tmp_path / "export"
    drive_dir = tmp_path / "drive"
    clock = _Clock(BASE_TIME)
    sample_canary = "s3cr3tPass!"
    sample_hf_val = "hf_" + "A" * 16

    logger = _make_logger(
        local_dir,
        secrets=(sample_canary, sample_hf_val),
        now_fn=clock,
    )
    logger.step_start("step0")
    logger.step_end(
        "step0",
        status="failed",
        error=f"Mount failed with pw={sample_canary} token={sample_hf_val}",
    )

    assert not logger.sync()
    meta = logger.metadata
    assert meta["sync_status"] == "local_only"
    assert meta["unsynced_bytes"] > 0
    assert meta["first_failure"] is not None
    assert meta["first_failure"]["step"] == "step0"
    assert sample_canary not in meta["first_failure"]["error"]
    assert sample_hf_val not in meta["first_failure"]["error"]
    assert not drive_dir.exists()

    exported = logger.export_local(export_dir)
    assert exported["log"].exists()
    assert exported["metadata"].exists()
    assert not drive_dir.exists()

    log_text = exported["log"].read_text()
    meta_text = exported["metadata"].read_text()
    assert sample_canary not in log_text
    assert sample_hf_val not in log_text
    assert sample_canary not in meta_text
    assert sample_hf_val not in meta_text
    assert "Mount failed" in meta_text

    parsed_meta = json.loads(meta_text)
    assert parsed_meta["first_failure"]["step"] == "step0"
    assert parsed_meta["sync_status"] == "local_only"
    assert (
        parsed_meta["log_sha256"]
        == hashlib.sha256(exported["log"].read_bytes()).hexdigest()
    )


def test_drive_mount_backfill_atomic_write_and_readback_preserves_other_runs(
    tmp_path: Path,
):
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    clock = _Clock(BASE_TIME)

    drive_dir.mkdir(parents=True)
    index_path = drive_dir / "session-index.json"
    index_path.write_text(
        json.dumps(
            {
                "latest_run_id": "run-old",
                "runs": {
                    "run-old": {
                        "run_id": "run-old",
                        "release": "release-v-166",
                        "sync_status": "synced",
                    }
                },
            }
        )
    )

    logger = _make_logger(local_dir, run_id="run-new", now_fn=clock)
    logger.step_start("step0")
    logger.step_end("step0", status="ok")
    logger.attach_drive(drive_dir)

    assert logger.sync() is True
    meta = logger.metadata
    assert meta["sync_status"] == "synced"
    assert meta["unsynced_bytes"] == 0
    assert meta["last_sync_utc"] is not None

    dest_log = drive_dir / logger.log_file
    assert dest_log.read_bytes() == logger.local_log_path.read_bytes()
    assert list(drive_dir.glob("*.tmp")) == []

    index = json.loads(index_path.read_text())
    assert index["latest_run_id"] == "run-new"
    assert "run-old" in index["runs"]
    stored = index["runs"]["run-new"]
    assert stored["sync_status"] == "synced"
    assert stored["unsynced_bytes"] == 0
    assert stored["last_sync_utc"] == meta["last_sync_utc"]
    assert stored["log_sha256"] == meta["log_sha256"]
    assert stored["log_bytes"] == meta["log_bytes"]


def test_drive_outage_keeps_pending_and_recovers_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    clock = _Clock(BASE_TIME)

    logger = _make_logger(local_dir, now_fn=clock)
    logger.step_start("step0")
    logger.step_end("step0", status="ok")
    logger.attach_drive(drive_dir)
    assert logger.sync() is True
    first_size = logger.metadata["log_bytes"]

    clock.advance(10)
    logger.record_event("info", "after mount progress line")
    expected_delta = logger.metadata["log_bytes"] - first_size
    assert expected_delta > 0
    assert logger.metadata["sync_status"] == "pending"
    assert logger.metadata["unsynced_bytes"] == expected_delta

    real_replace = session_log.os.replace
    attempts = {"count": 0}

    def failing_replace(src, dst):
        attempts["count"] += 1
        raise OSError("simulated Drive outage")

    monkeypatch.setattr(session_log.os, "replace", failing_replace)
    assert logger.sync(max_retries=2) is False
    assert attempts["count"] == 3
    assert logger.metadata["sync_status"] == "pending"
    assert logger.metadata["unsynced_bytes"] == expected_delta

    # Simulate transient failure followed by recovery inside a single sync().
    recovery_attempts = {"count": 0}

    def flaky_replace(src, dst):
        recovery_attempts["count"] += 1
        if recovery_attempts["count"] == 1:
            raise OSError("transient glitch")
        return real_replace(src, dst)

    monkeypatch.setattr(session_log.os, "replace", flaky_replace)
    assert logger.sync(max_retries=2) is True
    assert recovery_attempts["count"] >= 2
    assert logger.metadata["sync_status"] == "synced"
    assert logger.metadata["unsynced_bytes"] == 0


def test_sync_fails_on_readback_sha_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    logger = _make_logger(local_dir)
    logger.step_start("step0")
    logger.attach_drive(drive_dir)

    real_read_bytes = Path.read_bytes

    def corrupt_readback(self: Path) -> bytes:
        data = real_read_bytes(self)
        if self.parent == drive_dir and self.name == logger.log_file:
            return b"X" * len(data)
        return data

    monkeypatch.setattr(Path, "read_bytes", corrupt_readback)
    assert logger.sync(max_retries=1) is False
    assert logger.metadata["sync_status"] == "pending"
    assert logger.metadata["unsynced_bytes"] > 0


def test_stale_heartbeat_reports_possibly_interrupted(tmp_path: Path):
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    clock = _Clock(BASE_TIME)

    logger = _make_logger(local_dir, now_fn=clock)
    logger.step_start("step0")
    logger.step_end("step0", status="ok")
    logger.attach_drive(drive_dir)
    assert logger.sync() is True

    later = (BASE_TIME + timedelta(seconds=300)).isoformat().replace("+00:00", "Z")
    summary = reader.retrieve_and_analyze(
        logs_dir=drive_dir,
        expected_release="release-v-167",
        stale_seconds=180,
        now_utc=later,
    )
    assert summary["verdict"] == "possibly_interrupted"
    assert summary["stale_heartbeat"] is True
    assert summary["log_integrity"] is True


def test_step_gap_and_first_failure_detection_in_logs_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    clock = _Clock(BASE_TIME)

    # Gap only (incomplete)
    logger_gap = _make_logger(
        local_dir,
        run_id="run-gap",
        expected_steps=("step0", "step1", "step2"),
        now_fn=clock,
    )
    logger_gap.step_start("step0")
    logger_gap.step_end("step0", status="ok")
    logger_gap.step_start("step1")
    logger_gap.attach_drive(drive_dir)
    logger_gap.shutdown(status="ok")

    exit_code = reader.main(
        [
            "--logs-dir",
            str(drive_dir),
            "--run-id",
            "run-gap",
            "--expected-release",
            "release-v-167",
            "--json",
        ]
    )
    assert exit_code == 2
    gap_report = json.loads(capsys.readouterr().out)
    assert gap_report["verdict"] == "incomplete"
    assert "unended:step1" in gap_report["gaps"]
    assert "missing:step2" in gap_report["gaps"]

    # First failure preserved (second failure does not overwrite first)
    logger_fail = _make_logger(
        local_dir,
        run_id="run-fail",
        expected_steps=("step0", "step1"),
        now_fn=clock,
    )
    logger_fail.step_start("step0")
    logger_fail.step_end("step0", status="failed", error="first boom")
    logger_fail.record_event("error", "second boom")
    logger_fail.attach_drive(drive_dir)
    logger_fail.shutdown(status="failed")

    exit_code = reader.main(
        [
            "--logs-dir",
            str(drive_dir),
            "--run-id",
            "run-fail",
            "--json",
        ]
    )
    assert exit_code == 2
    fail_report = json.loads(capsys.readouterr().out)
    assert fail_report["verdict"] == "failed"
    assert fail_report["first_failure"] == {"step": "step0", "error": "first boom"}


def test_release_mismatch_and_log_integrity_mismatch(tmp_path: Path):
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    clock = _Clock(BASE_TIME)

    logger = _make_logger(local_dir, release="release-v-166", now_fn=clock)
    logger.step_start("step0")
    logger.step_end("step0", status="ok")
    logger.step_start("step1")
    logger.step_end("step1", status="ok")
    logger.attach_drive(drive_dir)
    logger.shutdown(status="ok")

    mismatch = reader.retrieve_and_analyze(
        logs_dir=drive_dir,
        expected_release="release-v-167",
    )
    assert mismatch["verdict"] == "incomplete"
    assert mismatch["release_match"] is False
    assert mismatch["log_integrity"] is True

    # Tamper with Drive log file
    (drive_dir / logger.log_file).write_bytes(b"corrupted log contents")
    tampered = reader.retrieve_and_analyze(
        logs_dir=drive_dir,
        expected_release="release-v-166",
    )
    assert tampered["verdict"] == "incomplete"
    assert tampered["release_match"] is True
    assert tampered["log_integrity"] is False


def test_rclone_remote_mode_validates_inputs_and_parses_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # Invalid alias/ID rejected before calling subprocess.run
    monkeypatch.setattr(
        reader.subprocess, "run", lambda *_a, **_k: pytest.fail("unexpected I/O")
    )
    for bad_alias in ("", "alias:path", "https://example.invalid", "bad alias"):
        with pytest.raises(reader.ReaderError, match="remote alias"):
            reader.retrieve_and_analyze(
                remote_alias=bad_alias,
                logs_folder_id="folder-123",
            )
    for bad_id in ("", "../escape", "id with spaces"):
        with pytest.raises(reader.ReaderError, match="logs folder ID"):
            reader.retrieve_and_analyze(
                remote_alias="private_alias",
                logs_folder_id=bad_id,
            )

    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    clock = _Clock(BASE_TIME)
    logger = _make_logger(local_dir, run_id="run-remote", now_fn=clock)
    logger.step_start("step0")
    logger.step_end("step0", status="ok")
    logger.step_start("step1")
    logger.step_end("step1", status="ok")
    logger.attach_drive(drive_dir)
    logger.shutdown(status="ok")

    index_bytes = (drive_dir / "session-index.json").read_bytes()
    log_bytes = (drive_dir / logger.log_file).read_bytes()
    commands: list[list[str]] = []

    def fake_run(argv, **kwargs):
        commands.append(list(argv))
        assert argv[0] == "rclone"
        assert argv[1] == "cat"
        assert "--max-transfer" in argv
        assert kwargs.get("timeout") == reader.TIMEOUT_SECONDS
        target = argv[2]
        if target.endswith(":session-index.json"):
            return subprocess.CompletedProcess(argv, 0, index_bytes, b"")
        if target.endswith(f":{logger.log_file}"):
            return subprocess.CompletedProcess(argv, 0, log_bytes, b"")
        return subprocess.CompletedProcess(argv, 1, b"", b"not found")

    monkeypatch.setattr(reader.subprocess, "run", fake_run)
    code = reader.main(
        [
            "--remote-alias",
            "private_alias",
            "--logs-folder-id",
            "folder-abc_123",
            "--expected-release",
            "release-v-167",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "pass"
    assert payload["run_id"] == "run-remote"
    assert payload["log_integrity"] is True
    assert len(commands) == 2


def test_redaction_order_regression_and_short_secret_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    one_char = "1"
    sample_canary_long = "MyStrongPass99!"
    sample_hf_val = "hf_" + "B" * 16
    sample_ghp_val = "ghp_" + "C" * 24
    sample_pat_val = "github_pat_" + "D" * 24
    gradio_url = "https://12345abcde.gradio.live/api?k=1"
    userinfo_url = "https://alice:hunter2@example.invalid/repo.git"

    raw = (
        f"counts=1234 vram=15.0 url={gradio_url} git={userinfo_url} "
        f"pw={sample_canary_long} hf={sample_hf_val} ghp={sample_ghp_val} "
        f"pat={sample_pat_val}"
    )

    assert session_log.detect_short_secrets([one_char]) is True
    assert session_log.detect_short_secrets(["", sample_canary_long]) is False

    sanitized = session_log.sanitize_text(raw, secrets=[one_char, sample_canary_long])
    assert "counts=1234" in sanitized
    assert "vram=15.0" in sanitized
    assert "gradio.live" not in sanitized
    assert "12345abcde" not in sanitized
    assert "hunter2" not in sanitized
    assert "alice:" not in sanitized
    assert sample_canary_long not in sanitized
    assert sample_hf_val not in sanitized
    assert sample_ghp_val not in sanitized
    assert sample_pat_val not in sanitized

    # End-to-end check across log, session-index.json, and reader output.
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    logger = _make_logger(
        local_dir,
        run_id="run-redact",
        secrets=(one_char, sample_canary_long),
        now_fn=_Clock(BASE_TIME),
    )
    assert logger.metadata["short_secret_warning"] is True
    logger.step_start("step0")
    logger.record_event("info", raw)
    logger.step_end("step0", status="failed", error=raw)
    logger.attach_drive(drive_dir)
    logger.shutdown(status="failed")

    log_content = (drive_dir / logger.log_file).read_text()
    index_content = (drive_dir / "session-index.json").read_text()
    reader.main(["--logs-dir", str(drive_dir), "--run-id", "run-redact", "--json"])
    reader_out = capsys.readouterr().out

    for artifact in (log_content, index_content, reader_out):
        assert "gradio.live" not in artifact
        assert "hunter2" not in artifact
        assert sample_canary_long not in artifact
        assert sample_hf_val not in artifact
        assert sample_ghp_val not in artifact
        assert sample_pat_val not in artifact
    assert "counts=1234" in log_content
    assert "vram=15.0" in log_content
    assert json.loads(reader_out)["short_secret_warning"] is True


def test_pass_verdict_and_human_readable_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    clock = _Clock(BASE_TIME)

    logger = _make_logger(
        local_dir,
        run_id="run-pass",
        expected_steps=("step0", "step1"),
        now_fn=clock,
    )
    logger.step_start("step0")
    clock.advance(5)
    logger.step_end("step0", status="ok")
    logger.step_start("step1")
    clock.advance(5)
    logger.step_end("step1", status="ok")
    logger.attach_drive(drive_dir)
    logger.shutdown(status="ok")

    code = reader.main(
        [
            "--logs-dir",
            str(drive_dir),
            "--expected-release",
            "release-v-167",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Verdict: pass" in out
    assert "release-v-167 (match)" in out
    assert "Log integrity: verified" in out
    assert "First failure: none" in out
    assert "Gaps: none" in out
    assert len(out.strip().splitlines()) <= 10


def test_validation_rejects_bad_mode_and_status(tmp_path: Path):
    with pytest.raises(session_log.SessionLogError, match="Invalid mode"):
        _make_logger(tmp_path / "local", mode="tpu")

    logger = _make_logger(tmp_path / "local")
    with pytest.raises(session_log.SessionLogError, match="Invalid step status"):
        logger.step_end("step0", status="unknown")
    with pytest.raises(session_log.SessionLogError, match="Invalid shutdown status"):
        logger.shutdown(status="maybe")


def test_local_read_rejects_oversized_file_and_non_file(tmp_path: Path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    big_file = logs_dir / "big.log"
    big_file.write_bytes(b"a" * 32)
    subdir = logs_dir / "subdir"
    subdir.mkdir()

    with pytest.raises(reader.ReaderError, match="maximum allowed size"):
        reader._local_read(logs_dir, "big.log", max_bytes=16)

    with pytest.raises(reader.ReaderError, match="missing or unreadable"):
        reader._local_read(logs_dir, "subdir", max_bytes=1024)


def test_active_session_returns_in_progress_and_exit_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    clock = _Clock(BASE_TIME)

    logger = _make_logger(
        local_dir,
        run_id="run-active",
        expected_steps=("step0", "step1", "step2"),
        now_fn=clock,
    )
    logger.step_start("step0")
    logger.step_end("step0", status="ok")
    logger.step_start("step1")
    logger.attach_drive(drive_dir)
    assert logger.sync() is True

    now_str = (BASE_TIME + timedelta(seconds=30)).isoformat().replace("+00:00", "Z")
    code = reader.main(
        [
            "--logs-dir",
            str(drive_dir),
            "--run-id",
            "run-active",
            "--expected-release",
            "release-v-167",
            "--now-utc",
            now_str,
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "in_progress"
    assert payload["gaps"] == []
    assert payload["stale_heartbeat"] is False

    # Unexpected unended step other than current_step still forces incomplete.
    record = logger.metadata
    record["steps"].append(
        {
            "name": "other_step",
            "status": "running",
            "started_utc": now_str,
            "ended_utc": None,
            "reason": None,
            "error": None,
        }
    )
    other_summary = reader.analyze_session(
        record,
        expected_release="release-v-167",
        now_utc=now_str,
    )
    assert other_summary["verdict"] == "incomplete"
    assert "unended:other_step" in other_summary["gaps"]

    # Finished session (shutdown_status="ok") with unended/missing steps is incomplete.
    logger.shutdown(status="ok")
    done_code = reader.main(
        [
            "--logs-dir",
            str(drive_dir),
            "--run-id",
            "run-active",
            "--expected-release",
            "release-v-167",
            "--now-utc",
            now_str,
            "--json",
        ]
    )
    assert done_code == 2
    done_payload = json.loads(capsys.readouterr().out)
    assert done_payload["verdict"] == "incomplete"
    assert "unended:step1" in done_payload["gaps"]
    assert "missing:step2" in done_payload["gaps"]


def test_record_event_collapses_newlines_and_keeps_digest_in_sync(tmp_path: Path):
    local_dir = tmp_path / "local"
    logger = _make_logger(local_dir, run_id="run-lines")
    logger.record_event("info\nkind", "line1\nline2\rline3\r\nline4")

    raw_bytes = logger.local_log_path.read_bytes()
    lines = raw_bytes.decode().splitlines()
    assert len(lines) == 1
    assert "[info kind]" in lines[0]
    assert "line1 line2 line3 line4" in lines[0]

    meta = logger.metadata
    assert meta["log_bytes"] == len(raw_bytes)
    assert meta["log_sha256"] == hashlib.sha256(raw_bytes).hexdigest()


def test_format_report_renders_short_secret_warning_flag():
    base = {
        "run_id": "run-fmt",
        "verdict": "pass",
        "release": "release-v-167",
        "release_match": True,
        "mode": "gpu",
        "launcher_fingerprint": "abc123",
        "last_sync_utc": "2027-01-01T12:00:00Z",
        "sync_status": "synced",
        "unsynced_bytes": 0,
        "stale_heartbeat": False,
        "gaps": [],
        "first_failure": None,
        "log_integrity": True,
    }
    report_true = reader._format_report({**base, "short_secret_warning": True})
    report_false = reader._format_report({**base, "short_secret_warning": False})
    assert "Short secret warning: True" in report_true
    assert "Short secret warning: False" in report_false


def test_rclone_cat_uses_equals_drive_root_folder_id(monkeypatch: pytest.MonkeyPatch):
    captured: list[list[str]] = []

    def fake_run(argv, **kwargs):
        captured.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, b"{}", b"")

    monkeypatch.setattr(reader.subprocess, "run", fake_run)
    data = reader._rclone_cat("private_alias", "folder-xyz", "session-index.json", 64)
    assert data == b"{}"
    assert "--drive-root-folder-id=folder-xyz" in captured[0]
    assert "--drive-root-folder-id" not in captured[0]
