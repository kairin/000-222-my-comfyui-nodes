"""Local-first sanitized session logger and atomic Drive sync for Vision Lab #167 R4.

This module starts recording session state locally before Google Drive is
mounted, redacts credentials and live Gradio URLs before any write, and only
marks data ``"synced"`` after both the log file and ``session-index.json`` pass
post-write readback verification.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import uuid
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
VALID_MODES = frozenset({"cpu", "gpu"})
VALID_STEP_STATUSES = frozenset({"ok", "failed", "skipped"})
VALID_SHUTDOWN_STATUSES = frozenset({"ok", "failed"})
MIN_LITERAL_SECRET_LEN = 4

_STRUCTURED_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"https?://[^\s/@]+:[^\s/@]+@[^\s]+"), "[REDACTED_URL]"),
    (
        re.compile(r"https?://[A-Za-z0-9.-]+\.gradio\.live\S*"),
        "[REDACTED_GRADIO_URL]",
    ),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"hf_[A-Za-z0-9]{12,}"), "[REDACTED_TOKEN]"),
)

NowFn = Callable[[], datetime | str]


class SessionLogError(RuntimeError):
    """Fail-closed validation or index error for session logging."""


def detect_short_secrets(secrets: Iterable[str]) -> bool:
    """Return True if any non-empty secret is shorter than four characters."""

    for secret in secrets:
        if isinstance(secret, str) and 0 < len(secret) < MIN_LITERAL_SECRET_LEN:
            return True
    return False


def _redact_literal(text: str, needle: str) -> str:
    """Replace all occurrences of needle with [REDACTED] using find/slice."""

    if not needle:
        return text
    parts: list[str] = []
    cursor = 0
    needle_len = len(needle)
    while True:
        idx = text.find(needle, cursor)
        if idx == -1:
            parts.append(text[cursor:])
            break
        parts.append(text[cursor:idx])
        parts.append("[REDACTED]")
        cursor = idx + needle_len
    return "".join(parts)


def sanitize_text(text: str, secrets: Iterable[str] = ()) -> str:
    """Redact structured tokens/URLs first, then literal secrets of length >= 4.

    Structured patterns run before literal replacement so short passwords
    cannot corrupt numeric output or interfere with ``.gradio.live`` URL
    redaction.
    """

    result = text
    for pattern, replacement in _STRUCTURED_REDACTIONS:
        result = pattern.sub(replacement, result)

    literal_terms = sorted(
        {
            secret
            for secret in secrets
            if isinstance(secret, str) and len(secret) >= MIN_LITERAL_SECRET_LEN
        },
        key=len,
        reverse=True,
    )
    for needle in literal_terms:
        result = _redact_literal(result, needle)
    return result


def _sanitize_optional(value: str | None, secrets: Iterable[str]) -> str | None:
    if value is None:
        return None
    return sanitize_text(value, secrets)


def _format_utc(now_fn: NowFn | None) -> str:
    raw = now_fn() if now_fn is not None else datetime.now(UTC)
    if isinstance(raw, str):
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        dt = parsed.astimezone(UTC)
    else:
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
        dt = dt.astimezone(UTC)
    return dt.isoformat().replace("+00:00", "Z")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _require_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise SessionLogError("Invalid run_id.")
    return run_id


def _load_existing_index(index_path: Path) -> dict[str, Any]:
    if not index_path.exists():
        return {}
    raw = index_path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise TypeError("session-index.json must be a JSON object.")
    runs = payload.get("runs")
    if runs is None:
        return {}
    if not isinstance(runs, Mapping):
        raise TypeError("session-index.json 'runs' field must be an object.")
    return dict(runs)


class SessionLogger:
    """Append-only sanitized session logger with verified atomic Drive sync."""

    def __init__(
        self,
        local_dir: Path | str,
        run_id: str,
        launcher_fingerprint: str,
        release: str,
        commit: str,
        mode: str,
        expected_steps: Iterable[str] = (),
        secrets: Iterable[str] = (),
        now_fn: NowFn | None = None,
    ) -> None:
        self.run_id = _require_run_id(run_id)
        if mode not in VALID_MODES:
            raise SessionLogError(f"Invalid mode {mode!r}; expected 'cpu' or 'gpu'.")

        self._redaction_terms: tuple[str, ...] = tuple(
            secret for secret in secrets if isinstance(secret, str) and secret
        )
        self._now_fn = now_fn
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)

        self.log_file = f"run-{self.run_id}.log"
        self.local_log_path = self.local_dir / self.log_file
        if not self.local_log_path.exists():
            self.local_log_path.write_bytes(b"")

        initial_bytes = self.local_log_path.read_bytes()
        self._hasher = hashlib.sha256(initial_bytes)
        self._log_bytes = len(initial_bytes)
        self._drive_logs_dir: Path | None = None
        self._last_synced_bytes = 0

        self._metadata: dict[str, Any] = {
            "run_id": self.run_id,
            "launcher_fingerprint": sanitize_text(
                launcher_fingerprint, self._redaction_terms
            ),
            "release": sanitize_text(release, self._redaction_terms),
            "commit": sanitize_text(commit, self._redaction_terms),
            "mode": mode,
            "expected_steps": [
                sanitize_text(step, self._redaction_terms) for step in expected_steps
            ],
            "current_step": None,
            "steps": [],
            "heartbeat_utc": _format_utc(self._now_fn),
            "sync_status": "local_only",
            "unsynced_bytes": self._log_bytes,
            "last_sync_utc": None,
            "first_failure": None,
            "shutdown_status": None,
            "log_file": self.log_file,
            "log_sha256": self._hasher.hexdigest(),
            "log_bytes": self._log_bytes,
            "short_secret_warning": (
                True if detect_short_secrets(self._redaction_terms) else False  # noqa: SIM210
            ),
        }

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a deep copy of the current session metadata record."""

        return copy.deepcopy(self._metadata)

    def _refresh_local_digest(self) -> bytes:
        data = self.local_log_path.read_bytes()
        self._hasher = hashlib.sha256(data)
        self._log_bytes = len(data)
        self._metadata["log_bytes"] = self._log_bytes
        self._metadata["log_sha256"] = self._hasher.hexdigest()
        return data

    def _append_line(self, kind: str, message: str, *, timestamp: str) -> None:
        safe_kind = (
            sanitize_text(kind, self._redaction_terms)
            .replace("\r\n", " ")
            .replace("\r", " ")
            .replace("\n", " ")
        )
        safe_message = (
            sanitize_text(message, self._redaction_terms)
            .replace("\r\n", " ")
            .replace("\r", " ")
            .replace("\n", " ")
        )
        line = f"{timestamp} [{safe_kind}] {safe_message}\n".encode()
        with open(self.local_log_path, "ab") as handle:
            handle.write(line)
            handle.flush()
        self._hasher.update(line)
        self._log_bytes += len(line)
        self._metadata["log_bytes"] = self._log_bytes
        self._metadata["log_sha256"] = self._hasher.hexdigest()
        self._metadata["heartbeat_utc"] = timestamp
        self._metadata["unsynced_bytes"] = max(
            0, self._log_bytes - self._last_synced_bytes
        )
        if self._drive_logs_dir is not None and self._metadata["unsynced_bytes"] > 0:
            self._metadata["sync_status"] = "pending"

    def step_start(self, name: str) -> None:
        """Record the start of a named step."""

        ts = _format_utc(self._now_fn)
        safe_name = sanitize_text(name, self._redaction_terms)
        self._metadata["current_step"] = safe_name
        self._metadata["steps"].append(
            {
                "name": safe_name,
                "status": "running",
                "started_utc": ts,
                "ended_utc": None,
                "reason": None,
                "error": None,
            }
        )
        self._append_line("STEP_START", safe_name, timestamp=ts)

    def step_end(
        self,
        name: str,
        status: str = "ok",
        reason: str | None = None,
        error: str | None = None,
    ) -> None:
        """Record completion of a named step."""

        if status not in VALID_STEP_STATUSES:
            raise SessionLogError(
                f"Invalid step status {status!r}; expected one of "
                f"{sorted(VALID_STEP_STATUSES)}."
            )
        ts = _format_utc(self._now_fn)
        safe_name = sanitize_text(name, self._redaction_terms)
        safe_reason = _sanitize_optional(reason, self._redaction_terms)
        safe_error = _sanitize_optional(error, self._redaction_terms)

        matched: dict[str, Any] | None = None
        for entry in reversed(self._metadata["steps"]):
            if entry["name"] == safe_name and entry["ended_utc"] is None:
                matched = entry
                break
        if matched is None:
            matched = {
                "name": safe_name,
                "status": status,
                "started_utc": None,
                "ended_utc": ts,
                "reason": safe_reason,
                "error": safe_error,
            }
            self._metadata["steps"].append(matched)
        else:
            matched["status"] = status
            matched["ended_utc"] = ts
            matched["reason"] = safe_reason
            matched["error"] = safe_error

        if self._metadata["current_step"] == safe_name:
            self._metadata["current_step"] = None

        if status == "failed" and self._metadata["first_failure"] is None:
            self._metadata["first_failure"] = {
                "step": safe_name,
                "error": safe_error or safe_reason or "step failed",
            }

        parts = [f"{safe_name} status={status}"]
        if safe_reason is not None:
            parts.append(f"reason={safe_reason}")
        if safe_error is not None:
            parts.append(f"error={safe_error}")
        self._append_line("STEP_END", " ".join(parts), timestamp=ts)

    def record_event(self, kind: str, message: str) -> None:
        """Append a sanitized event line and capture first error if applicable."""

        ts = _format_utc(self._now_fn)
        safe_kind = sanitize_text(kind, self._redaction_terms)
        safe_message = sanitize_text(message, self._redaction_terms)
        if safe_kind.lower() == "error" and self._metadata["first_failure"] is None:
            self._metadata["first_failure"] = {
                "step": self._metadata["current_step"],
                "error": safe_message,
            }
        self._append_line(safe_kind, safe_message, timestamp=ts)

    def heartbeat(self) -> None:
        """Update the session heartbeat timestamp."""

        self._metadata["heartbeat_utc"] = _format_utc(self._now_fn)

    def attach_drive(self, drive_logs_dir: Path | str) -> None:
        """Attach the target Drive logs directory for subsequent sync calls."""

        self._drive_logs_dir = Path(drive_logs_dir)

    def sync(self, max_retries: int = 2) -> bool:
        """Atomically write and readback-verify log and session index on Drive."""

        local_bytes = self._refresh_local_digest()
        local_len = len(local_bytes)
        local_sha = self._metadata["log_sha256"]

        if self._drive_logs_dir is None:
            self._metadata["sync_status"] = "local_only"
            self._metadata["unsynced_bytes"] = local_len
            return False

        drive_dir = self._drive_logs_dir
        dest_log = drive_dir / self.log_file
        index_path = drive_dir / "session-index.json"
        total_attempts = max(1, max_retries + 1)

        for _ in range(total_attempts):
            try:
                drive_dir.mkdir(parents=True, exist_ok=True)
                _atomic_write_bytes(dest_log, local_bytes)

                readback_log = dest_log.read_bytes()
                if (
                    len(readback_log) != local_len
                    or _sha256_bytes(readback_log) != local_sha
                ):
                    continue

                sync_time = _format_utc(self._now_fn)
                candidate = copy.deepcopy(self._metadata)
                candidate["sync_status"] = "synced"
                candidate["unsynced_bytes"] = 0
                candidate["last_sync_utc"] = sync_time
                candidate["log_bytes"] = local_len
                candidate["log_sha256"] = local_sha

                existing_runs = _load_existing_index(index_path)
                existing_runs[self.run_id] = candidate
                index_payload = {
                    "latest_run_id": self.run_id,
                    "runs": existing_runs,
                }
                encoded_index = json.dumps(
                    index_payload, indent=2, sort_keys=True
                ).encode()
                _atomic_write_bytes(index_path, encoded_index)

                parsed_index = json.loads(index_path.read_bytes())
                if not isinstance(parsed_index, dict):
                    continue
                runs = parsed_index.get("runs")
                if not isinstance(runs, Mapping):
                    continue
                stored = runs.get(self.run_id)
                if not isinstance(stored, Mapping):
                    continue
                if (
                    parsed_index.get("latest_run_id") != self.run_id
                    or stored.get("log_sha256") != local_sha
                    or stored.get("log_bytes") != local_len
                    or stored.get("sync_status") != "synced"
                    or stored.get("unsynced_bytes") != 0
                    or stored.get("last_sync_utc") != sync_time
                ):
                    continue

                self._metadata["sync_status"] = "synced"
                self._metadata["unsynced_bytes"] = 0
                self._metadata["last_sync_utc"] = sync_time
                self._last_synced_bytes = local_len
                return True
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue

        self._metadata["sync_status"] = "pending"
        self._metadata["unsynced_bytes"] = max(0, local_len - self._last_synced_bytes)
        return False

    def shutdown(self, status: str = "ok") -> None:
        """Record final shutdown status and sync to Drive if attached."""

        if status not in VALID_SHUTDOWN_STATUSES:
            raise SessionLogError(
                f"Invalid shutdown status {status!r}; expected 'ok' or 'failed'."
            )
        ts = _format_utc(self._now_fn)
        self._metadata["shutdown_status"] = status
        self._metadata["current_step"] = None
        self._append_line("SHUTDOWN", f"status={status}", timestamp=ts)
        if self._drive_logs_dir is not None:
            self.sync()

    def export_local(self, dest_dir: Path | str) -> dict[str, Path]:
        """Copy local log and write session metadata JSON without touching Drive."""

        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        local_bytes = self._refresh_local_digest()

        dest_log = dest / self.log_file
        dest_meta = dest / f"session-{self.run_id}.json"

        _atomic_write_bytes(dest_log, local_bytes)
        meta_bytes = json.dumps(self._metadata, indent=2, sort_keys=True).encode()
        _atomic_write_bytes(dest_meta, meta_bytes)
        return {"log": dest_log, "metadata": dest_meta}
