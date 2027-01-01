"""Read-only separate-client session log retriever for Vision Lab #167 R4.

Reads ``session-index.json`` and the selected session log either from a local
directory (``--logs-dir``) or from a configured ``rclone`` remote alias and
Drive folder ID (``--remote-alias`` + ``--logs-folder-id``). Never writes to
either source and emits redacted diagnostics on failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from scripts.vision_lab_session_log import RUN_ID_RE, sanitize_text
except ImportError:  # pragma: no cover - direct CLI invocation from scripts/
    from vision_lab_session_log import RUN_ID_RE, sanitize_text

ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,200}\Z")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")

INDEX_NAME = "session-index.json"
MAX_INDEX_BYTES = 1024 * 1024
MAX_LOG_BYTES = 16 * 1024 * 1024
TIMEOUT_SECONDS = 20
DEFAULT_STALE_SECONDS = 180


class ReaderError(RuntimeError):
    """A fail-closed, deliberately redacted log retrieval diagnostic."""


def _require_alias(value: str) -> str:
    if not isinstance(value, str) or not ALIAS_RE.fullmatch(value):
        raise ReaderError("Invalid rclone remote alias.")
    return value


def _require_id(value: str, label: str = "logs folder ID") -> str:
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ReaderError(f"Invalid {label}.")
    return value


def _require_name(value: object, label: str = "log filename") -> str:
    if not isinstance(value, str) or not NAME_RE.fullmatch(value):
        raise ReaderError(f"Invalid {label}.")
    return value


def _require_run_id(value: str) -> str:
    if not isinstance(value, str) or not RUN_ID_RE.fullmatch(value):
        raise ReaderError("Invalid run_id.")
    return value


def _parse_utc(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _rclone_cat(alias: str, folder_id: str, filename: str, max_bytes: int) -> bytes:
    """Read a single bounded file from Drive via rclone."""

    command = [
        "rclone",
        "cat",
        f"{alias}:{filename}",
        f"--drive-root-folder-id={folder_id}",
        "--count",
        str(max_bytes + 1),
        "--max-transfer",
        str(max_bytes + 1),
        "--retries",
        "1",
        "--low-level-retries",
        "1",
        "--contimeout",
        "10s",
        "--timeout",
        "15s",
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            timeout=TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReaderError("Remote log retrieval unavailable.") from exc
    if result.returncode:
        raise ReaderError("Remote log retrieval denied or unavailable.")
    if len(result.stdout) > max_bytes:
        raise ReaderError("Remote file exceeded maximum allowed size.")
    return result.stdout


def _local_read(logs_dir: Path, filename: str, max_bytes: int) -> bytes:
    root = logs_dir.resolve()
    target = (root / filename).resolve()
    if target.parent != root:
        raise ReaderError("Invalid log file path.")
    if not target.is_file():
        raise ReaderError("Local log file is missing or unreadable.")
    try:
        with target.open("rb") as fh:
            data = fh.read(max_bytes + 1)
    except OSError as exc:
        raise ReaderError("Local log file is missing or unreadable.") from exc
    if len(data) > max_bytes:
        raise ReaderError("Local file exceeded maximum allowed size.")
    return data


def _parse_index(raw: bytes) -> Mapping[str, Any]:
    try:
        payload = json.loads(raw)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReaderError("Session index is not valid JSON.") from exc
    if not isinstance(payload, Mapping):
        raise ReaderError("Session index schema is invalid.")
    runs = payload.get("runs")
    if not isinstance(runs, Mapping) or not runs:
        raise ReaderError("Session index contains no runs.")
    return payload


def select_run(
    index: Mapping[str, Any], run_id: str | None = None
) -> tuple[str, Mapping[str, Any]]:
    """Select the requested run or fall back to latest_run_id / newest heartbeat."""

    runs = index.get("runs")
    if not isinstance(runs, Mapping) or not runs:
        raise ReaderError("Session index contains no runs.")

    if run_id is not None:
        safe_id = _require_run_id(run_id)
        record = runs.get(safe_id)
        if not isinstance(record, Mapping):
            raise ReaderError("Requested run_id was not found in session index.")
        return safe_id, record

    latest_id = index.get("latest_run_id")
    if isinstance(latest_id, str) and isinstance(runs.get(latest_id), Mapping):
        return latest_id, runs[latest_id]

    best_id: str | None = None
    best_ts: datetime | None = None
    for candidate_id, candidate in runs.items():
        if not isinstance(candidate_id, str) or not isinstance(candidate, Mapping):
            continue
        candidate_ts = _parse_utc(candidate.get("heartbeat_utc"))
        if best_id is None:
            best_id, best_ts = candidate_id, candidate_ts
            continue
        if candidate_ts is not None and (best_ts is None or candidate_ts > best_ts):
            best_id, best_ts = candidate_id, candidate_ts
        elif candidate_ts is None and best_ts is None and candidate_id > best_id:
            best_id = candidate_id

    if best_id is None:
        raise ReaderError("Session index contains no valid run records.")
    return best_id, runs[best_id]


def _sanitize_opt_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return sanitize_text(value)


def _sanitize_failure(raw_failure: object) -> dict[str, str | None] | None:
    if raw_failure is None:
        return None
    if isinstance(raw_failure, Mapping):
        return {
            "step": _sanitize_opt_str(raw_failure.get("step")),
            "error": _sanitize_opt_str(raw_failure.get("error")),
        }
    return {"step": None, "error": sanitize_text(str(raw_failure))}


def analyze_session(
    record: Mapping[str, Any],
    *,
    expected_release: str | None = None,
    stale_seconds: int = DEFAULT_STALE_SECONDS,
    now_utc: datetime | str | None = None,
    log_bytes: bytes | None = None,
    log_sha256: str | None = None,
) -> dict[str, Any]:
    """Evaluate a session record for failure, interruption, gaps, and integrity."""

    run_id = _sanitize_opt_str(record.get("run_id"))
    release = _sanitize_opt_str(record.get("release"))
    release_match: bool | None = (
        None if expected_release is None else (release == expected_release)
    )

    expected_steps_raw = record.get("expected_steps")
    expected_steps = (
        [step for step in expected_steps_raw if isinstance(step, str)]
        if isinstance(expected_steps_raw, list)
        else []
    )
    steps_raw = record.get("steps")
    steps = (
        [step for step in steps_raw if isinstance(step, Mapping)]
        if isinstance(steps_raw, list)
        else []
    )

    shutdown_status = record.get("shutdown_status")
    now_dt = (
        datetime.now(UTC)
        if now_utc is None
        else (
            _parse_utc(now_utc)
            if isinstance(now_utc, str)
            else (
                now_utc.astimezone(UTC)
                if now_utc.tzinfo is not None
                else now_utc.replace(tzinfo=UTC)
            )
        )
    )
    if now_dt is None:
        raise ReaderError("Invalid --now-utc timestamp.")

    heartbeat_dt = _parse_utc(record.get("heartbeat_utc"))
    if shutdown_status is None:
        if heartbeat_dt is None:
            stale_heartbeat = True
        else:
            stale_heartbeat = (now_dt - heartbeat_dt).total_seconds() > stale_seconds
    else:
        stale_heartbeat = False

    is_active = shutdown_status is None and not stale_heartbeat
    current_step = _sanitize_opt_str(record.get("current_step"))

    seen_names: set[str] = set()
    gaps: list[str] = []
    for step in steps:
        step_name = step.get("name")
        if isinstance(step_name, str):
            safe_name = sanitize_text(step_name)
            seen_names.add(step_name)
            if step.get("ended_utc") is None:
                if is_active and current_step is not None and safe_name == current_step:
                    continue
                gaps.append(f"unended:{safe_name}")
    if not is_active:
        for expected in expected_steps:
            if expected not in seen_names:
                gaps.append(f"missing:{sanitize_text(expected)}")

    exp_bytes = record.get("log_bytes")
    exp_sha = record.get("log_sha256")
    log_integrity: bool | None
    if log_bytes is not None:
        actual_sha = hashlib.sha256(log_bytes).hexdigest()
        checks: list[bool] = []
        if isinstance(exp_bytes, int) and not isinstance(exp_bytes, bool):
            checks.append(len(log_bytes) == exp_bytes)
        if isinstance(exp_sha, str):
            checks.append(actual_sha == exp_sha)
        if isinstance(log_sha256, str):
            checks.append(actual_sha == log_sha256)
        log_integrity = all(checks) if checks else None
    elif isinstance(log_sha256, str):
        log_integrity = (
            None if not isinstance(exp_sha, str) else (log_sha256 == exp_sha)
        )
    else:
        log_integrity = None

    first_failure = _sanitize_failure(record.get("first_failure"))
    raw_unsynced = record.get("unsynced_bytes", 0)
    unsynced_bytes = (
        raw_unsynced
        if isinstance(raw_unsynced, int) and not isinstance(raw_unsynced, bool)
        else 0
    )
    sync_status = _sanitize_opt_str(record.get("sync_status")) or "unknown"

    if first_failure is not None or shutdown_status == "failed":
        verdict = "failed"
    elif stale_heartbeat:
        verdict = "possibly_interrupted"
    elif (
        gaps
        or unsynced_bytes > 0
        or sync_status != "synced"
        or log_integrity is False
        or release_match is False
    ):
        verdict = "incomplete"
    elif shutdown_status == "ok":
        verdict = "pass"
    else:
        verdict = "in_progress"

    has_short_term_warning = (
        True if record.get("short_secret_warning") else False  # noqa: SIM210
    )

    return {
        "run_id": run_id,
        "verdict": verdict,
        "release": release,
        "release_match": release_match,
        "mode": _sanitize_opt_str(record.get("mode")),
        "launcher_fingerprint": _sanitize_opt_str(record.get("launcher_fingerprint")),
        "last_sync_utc": _sanitize_opt_str(record.get("last_sync_utc")),
        "sync_status": sync_status,
        "unsynced_bytes": unsynced_bytes,
        "stale_heartbeat": stale_heartbeat,
        "gaps": gaps,
        "first_failure": first_failure,
        "log_integrity": log_integrity,
        "short_secret_warning": has_short_term_warning,
    }


def _format_report(summary: Mapping[str, Any]) -> str:
    release_label = summary["release"] or "unknown"
    if summary["release_match"] is True:
        release_label += " (match)"
    elif summary["release_match"] is False:
        release_label += " (mismatch)"

    failure = summary["first_failure"]
    if isinstance(failure, Mapping):
        failure_label = (
            f"{failure.get('step') or 'unknown'}: {failure.get('error') or ''}".strip()
        )
    else:
        failure_label = "none"

    gaps = summary["gaps"]
    gaps_label = ", ".join(gaps) if gaps else "none"
    integrity = summary["log_integrity"]
    integrity_label = (
        "verified"
        if integrity is True
        else ("mismatch" if integrity is False else "unchecked")
    )
    short_warning_label = "True" if summary.get("short_secret_warning") else "False"

    lines = [
        f"Run: {summary['run_id'] or 'unknown'} | Verdict: {summary['verdict']}",
        (
            f"Release: {release_label} | Mode: {summary['mode'] or 'unknown'} | "
            f"Fingerprint: {summary['launcher_fingerprint'] or 'unknown'}"
        ),
        (
            f"Sync: {summary['sync_status']} | "
            f"Last sync: {summary['last_sync_utc'] or 'never'} | "
            f"Unsynced bytes: {summary['unsynced_bytes']}"
        ),
        (
            f"Heartbeat stale: {summary['stale_heartbeat']} | "
            f"Log integrity: {integrity_label} | "
            f"Short secret warning: {short_warning_label}"
        ),
        f"Gaps: {gaps_label}",
        f"First failure: {failure_label}",
    ]
    return "\n".join(lines)


def retrieve_and_analyze(
    *,
    logs_dir: Path | None = None,
    remote_alias: str | None = None,
    logs_folder_id: str | None = None,
    run_id: str | None = None,
    expected_release: str | None = None,
    stale_seconds: int = DEFAULT_STALE_SECONDS,
    now_utc: str | None = None,
) -> dict[str, Any]:
    """Retrieve index and log from one source and analyze the selected session."""

    if stale_seconds < 0:
        raise ReaderError("Invalid stale_seconds; must be non-negative.")

    using_local = logs_dir is not None
    using_remote = remote_alias is not None or logs_folder_id is not None
    if using_local == using_remote:
        raise ReaderError(
            "Provide either --logs-dir or both --remote-alias and --logs-folder-id."
        )

    if using_remote:
        if remote_alias is None or logs_folder_id is None:
            raise ReaderError(
                "Both --remote-alias and --logs-folder-id are required for remote mode."
            )
        alias = _require_alias(remote_alias)
        folder_id = _require_id(logs_folder_id)
        index_raw = _rclone_cat(alias, folder_id, INDEX_NAME, MAX_INDEX_BYTES)
        index = _parse_index(index_raw)
        selected_id, record = select_run(index, run_id=run_id)
        log_name = _require_name(record.get("log_file"))
        log_bytes = _rclone_cat(alias, folder_id, log_name, MAX_LOG_BYTES)
    else:
        assert logs_dir is not None
        index_raw = _local_read(logs_dir, INDEX_NAME, MAX_INDEX_BYTES)
        index = _parse_index(index_raw)
        selected_id, record = select_run(index, run_id=run_id)
        log_name = _require_name(record.get("log_file"))
        log_bytes = _local_read(logs_dir, log_name, MAX_LOG_BYTES)

    if "run_id" not in record:
        record = {**record, "run_id": selected_id}

    return analyze_session(
        record,
        expected_release=expected_release,
        stale_seconds=stale_seconds,
        now_utc=now_utc,
        log_bytes=log_bytes,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--logs-dir", type=Path, help="local logs directory to read")
    source.add_argument(
        "--remote-alias", help="configured rclone alias only (with --logs-folder-id)"
    )
    parser.add_argument(
        "--logs-folder-id", help="Drive folder ID containing session-index.json"
    )
    parser.add_argument("--run-id", help="specific run_id (defaults to latest)")
    parser.add_argument("--expected-release", help="expected Vision Lab release tag")
    parser.add_argument(
        "--stale-seconds",
        type=int,
        default=DEFAULT_STALE_SECONDS,
        help="seconds before a running heartbeat is treated as stale",
    )
    parser.add_argument(
        "--now-utc", help="override current UTC timestamp (ISO-8601) for checks"
    )
    parser.add_argument(
        "--json", action="store_true", help="emit structured JSON output"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = retrieve_and_analyze(
            logs_dir=args.logs_dir,
            remote_alias=args.remote_alias,
            logs_folder_id=args.logs_folder_id,
            run_id=args.run_id,
            expected_release=args.expected_release,
            stale_seconds=args.stale_seconds,
            now_utc=args.now_utc,
        )
    except ReaderError as exc:
        if args.json:
            print(
                json.dumps(
                    {"status": "blocked", "diagnostic": str(exc)}, sort_keys=True
                )
            )
        else:
            print(f"BLOCKED: {exc}")
        return 2

    if args.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(_format_report(summary))

    return 0 if summary["verdict"] in {"pass", "in_progress"} else 2


if __name__ == "__main__":
    sys.exit(main())
