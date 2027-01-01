"""Read-only Vision Lab #167 R5 Google Drive inventory providers.

Provides strictly read-only folder listing implementations with bounded
pagination, traversal depth/cycle guards, fail-closed error handling, and
redacted correlation identifiers (``id:<sha256[:12]>``).  Never downloads
model weights, never deletes files, and never writes to Drive.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import subprocess
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,200}\Z")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
SHA256_RE = re.compile(r"[0-9a-fA-F]{64}\Z")
MD5_RE = re.compile(r"[0-9a-fA-F]{32}\Z")
ASCII_INT_RE = re.compile(r"[0-9]+\Z")

FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
TIMEOUT_SECONDS = 20
MAX_INVENTORY_BYTES = 16 * 1024 * 1024
LOCAL_HASH_CHUNK_BYTES = 16 * 1024 * 1024
FAIL_CLOSED_ERROR = "Drive listing incomplete or access denied."


class _DuplicateJsonKey(ValueError):
    """Raised while decoding JSON objects with ambiguous duplicate keys."""


@dataclass(frozen=True)
class InventoryEntry:
    """Immutable metadata record for a single non-trashed Drive file."""

    file_id: str
    name: str
    relative_path: str
    size: int | None
    sha256: str | None
    md5: str | None
    version: str | int | None
    mime_type: str
    parent_id: str | None
    trashed: bool = False


@dataclass(frozen=True)
class InventoryResult:
    """Immutable outcome of listing a Drive folder tree."""

    folder_id: str
    entries: tuple[InventoryEntry, ...]
    complete: bool
    pages_fetched: int
    error: str | None = None


class InventoryProvider(Protocol):
    """Read-only folder inventory provider contract."""

    def list_folder(self, folder_id: str) -> InventoryResult: ...


def redact_drive_id(value: str) -> str:
    """Return a stable correlation label without exposing a raw Drive ID."""

    return "id:" + hashlib.sha256(value.encode()).hexdigest()[:12]


def _safe_redacted_id(value: object) -> str:
    if isinstance(value, str) and value:
        return redact_drive_id(value)
    return "id:invalid"


def _fail_result(
    raw_folder_id: object,
    entries: tuple[InventoryEntry, ...] | list[InventoryEntry],
    pages_fetched: int,
) -> InventoryResult:
    return InventoryResult(
        folder_id=_safe_redacted_id(raw_folder_id),
        entries=tuple(entries),
        complete=False,
        pages_fetched=pages_fetched,
        error=FAIL_CLOSED_ERROR,
    )


def _normalize_sha256(raw: object) -> str | None:
    if isinstance(raw, str) and SHA256_RE.fullmatch(raw):
        return raw.lower()
    return None


def _normalize_md5(raw: object) -> str | None:
    if isinstance(raw, str) and MD5_RE.fullmatch(raw):
        return raw.lower()
    return None


def _parse_size(raw: object, *, allow_numeric_str: bool) -> tuple[bool, int | None]:
    if raw is None:
        return True, None
    if isinstance(raw, bool):
        return False, None
    if isinstance(raw, int):
        return (True, raw) if raw >= 0 else (False, None)
    if allow_numeric_str and isinstance(raw, str) and ASCII_INT_RE.fullmatch(raw):
        return True, int(raw)
    return False, None


def _parse_version(raw: object) -> str | int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw:
        return raw
    return None


def _clean_segment(name: object) -> str | None:
    if not isinstance(name, str) or not name:
        return None
    if "/" in name or "\\" in name or "\x00" in name:
        return None
    if name in {".", ".."}:
        return None
    return name


def _clean_relative_path(raw_path: object) -> str | None:
    if not isinstance(raw_path, str) or not raw_path:
        return None
    if raw_path.startswith("/") or "\\" in raw_path or "\x00" in raw_path:
        return None
    parts = raw_path.split("/")
    if any(not part or part in {".", ".."} for part in parts):
        return None
    normalized = posixpath.normpath(raw_path)
    if normalized.startswith("/") or normalized in {"", ".", ".."}:
        return None
    return normalized


def _join_relative_path(prefix: str, name: object) -> str | None:
    segment = _clean_segment(name)
    if segment is None:
        return None
    joined = segment if not prefix else f"{prefix}/{segment}"
    return _clean_relative_path(joined)


def _decode_json_strict(raw: bytes) -> Any:
    def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        parsed: dict[str, Any] = {}
        for key, value in pairs:
            if key in parsed:
                raise _DuplicateJsonKey
            parsed[key] = value
        return parsed

    return json.loads(raw, object_pairs_hook=no_duplicate_keys)


class DriveApiInventoryProvider:
    """Read-only paginated Drive API v3-compatible inventory provider."""

    def __init__(
        self,
        page_fetcher: Callable[[str, str | None, int], Mapping[str, Any]],
        page_size: int = 100,
        max_pages: int = 200,
        max_depth: int = 8,
    ) -> None:
        if isinstance(page_size, bool) or page_size < 1:
            raise ValueError("page_size must be a positive integer.")
        if isinstance(max_pages, bool) or max_pages < 1:
            raise ValueError("max_pages must be a positive integer.")
        if isinstance(max_depth, bool) or max_depth < 0:
            raise ValueError("max_depth must be a non-negative integer.")
        self._page_fetcher = page_fetcher
        self.page_size = page_size
        self.max_pages = max_pages
        self.max_depth = max_depth

    def list_folder(self, folder_id: str) -> InventoryResult:
        if not isinstance(folder_id, str) or not ID_RE.fullmatch(folder_id):
            return _fail_result(folder_id, (), 0)

        redacted_root = redact_drive_id(folder_id)
        entries: list[InventoryEntry] = []
        seen_file_ids: set[str] = set()
        seen_folder_ids: set[str] = {folder_id}
        pending_folders: deque[tuple[str, str, int]] = deque([(folder_id, "", 0)])
        pages_fetched = 0

        while pending_folders:
            current_folder_id, prefix, depth = pending_folders.popleft()
            cursor: str | None = None
            seen_cursors: set[str] = set()

            while True:
                if pages_fetched >= self.max_pages:
                    return _fail_result(folder_id, entries, pages_fetched)
                try:
                    page = self._page_fetcher(current_folder_id, cursor, self.page_size)
                except Exception:  # noqa: BLE001 - fail closed on any provider exception
                    return _fail_result(folder_id, entries, pages_fetched)
                pages_fetched += 1

                if not isinstance(page, Mapping):
                    return _fail_result(folder_id, entries, pages_fetched)
                raw_files = page.get("files")
                if not isinstance(raw_files, (list, tuple)):
                    return _fail_result(folder_id, entries, pages_fetched)

                for item in raw_files:
                    if not isinstance(item, Mapping):
                        return _fail_result(folder_id, entries, pages_fetched)
                    trashed = item.get("trashed", False)
                    if trashed is True:
                        continue
                    if trashed is not False:
                        return _fail_result(folder_id, entries, pages_fetched)

                    item_id = item.get("id")
                    if not isinstance(item_id, str) or not ID_RE.fullmatch(item_id):
                        return _fail_result(folder_id, entries, pages_fetched)

                    rel_path = _join_relative_path(prefix, item.get("name"))
                    if rel_path is None:
                        return _fail_result(folder_id, entries, pages_fetched)

                    mime_type = item.get("mimeType", "")
                    if not isinstance(mime_type, str):
                        return _fail_result(folder_id, entries, pages_fetched)

                    if mime_type == FOLDER_MIME_TYPE:
                        if item_id in seen_folder_ids:
                            return _fail_result(folder_id, entries, pages_fetched)
                        if depth >= self.max_depth:
                            return _fail_result(folder_id, entries, pages_fetched)
                        seen_folder_ids.add(item_id)
                        pending_folders.append((item_id, rel_path, depth + 1))
                        continue

                    if item_id in seen_file_ids:
                        return _fail_result(folder_id, entries, pages_fetched)
                    seen_file_ids.add(item_id)

                    size_ok, parsed_size = _parse_size(
                        item.get("size"), allow_numeric_str=True
                    )
                    if not size_ok:
                        return _fail_result(folder_id, entries, pages_fetched)

                    parents = item.get("parents")
                    parent_id: str | None = current_folder_id
                    if (
                        isinstance(parents, (list, tuple))
                        and parents
                        and isinstance(parents[0], str)
                    ):
                        parent_id = parents[0]

                    entries.append(
                        InventoryEntry(
                            file_id=item_id,
                            name=item["name"],
                            relative_path=rel_path,
                            size=parsed_size,
                            sha256=_normalize_sha256(item.get("sha256Checksum")),
                            md5=_normalize_md5(item.get("md5Checksum")),
                            version=_parse_version(item.get("version")),
                            mime_type=mime_type,
                            parent_id=parent_id,
                            trashed=False,
                        )
                    )

                next_cursor = page.get("nextPageToken")
                if next_cursor is None or next_cursor == "":
                    break
                if not isinstance(next_cursor, str) or next_cursor in seen_cursors:
                    return _fail_result(folder_id, entries, pages_fetched)
                seen_cursors.add(next_cursor)
                cursor = next_cursor

        entries.sort(key=lambda entry: (entry.relative_path, entry.file_id))
        return InventoryResult(
            folder_id=redacted_root,
            entries=tuple(entries),
            complete=True,
            pages_fetched=pages_fetched,
            error=None,
        )


class RcloneInventoryProvider:
    """Read-only rclone ``lsjson`` inventory provider bounded by alias and ID."""

    def __init__(
        self,
        remote_alias: str,
        *,
        timeout_seconds: int = TIMEOUT_SECONDS,
        max_inventory_bytes: int = MAX_INVENTORY_BYTES,
    ) -> None:
        if isinstance(timeout_seconds, bool) or timeout_seconds < 1:
            raise ValueError("timeout_seconds must be a positive integer.")
        if isinstance(max_inventory_bytes, bool) or max_inventory_bytes < 1:
            raise ValueError("max_inventory_bytes must be a positive integer.")
        self.remote_alias = remote_alias
        self.timeout_seconds = timeout_seconds
        self.max_inventory_bytes = max_inventory_bytes

    def list_folder(self, folder_id: str) -> InventoryResult:
        if not isinstance(self.remote_alias, str) or not ALIAS_RE.fullmatch(
            self.remote_alias
        ):
            return _fail_result(folder_id, (), 0)
        if not isinstance(folder_id, str) or not ID_RE.fullmatch(folder_id):
            return _fail_result(folder_id, (), 0)

        command = [
            "rclone",
            "lsjson",
            f"{self.remote_alias}:",
            f"--drive-root-folder-id={folder_id}",
            "--recursive",
            "--files-only",
            "--hash",
            "--hash-type",
            "sha256",
            "--no-modtime",
            "--retries",
            "1",
            "--low-level-retries",
            "1",
        ]
        try:
            result = subprocess.run(
                command,
                shell=False,
                check=False,
                capture_output=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired):
            return _fail_result(folder_id, (), 0)

        if result.returncode != 0:
            return _fail_result(folder_id, (), 0)
        if not isinstance(result.stdout, (bytes, bytearray)):
            return _fail_result(folder_id, (), 0)
        if len(result.stdout) > self.max_inventory_bytes:
            return _fail_result(folder_id, (), 0)

        try:
            payload = _decode_json_strict(bytes(result.stdout))
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError, _DuplicateJsonKey):
            return _fail_result(folder_id, (), 0)

        if not isinstance(payload, list):
            return _fail_result(folder_id, (), 0)

        entries: list[InventoryEntry] = []
        seen_ids: set[str] = set()
        for item in payload:
            if not isinstance(item, Mapping):
                return _fail_result(folder_id, entries, 1)
            if item.get("IsDir") is True:
                continue

            item_id = item.get("ID")
            if not isinstance(item_id, str) or not ID_RE.fullmatch(item_id):
                return _fail_result(folder_id, entries, 1)
            if item_id in seen_ids:
                return _fail_result(folder_id, entries, 1)
            seen_ids.add(item_id)

            rel_path = _clean_relative_path(item.get("Path"))
            name = _clean_segment(item.get("Name"))
            if rel_path is None:
                return _fail_result(folder_id, entries, 1)
            if name is None:
                name = posixpath.basename(rel_path)

            size_ok, parsed_size = _parse_size(
                item.get("Size"), allow_numeric_str=False
            )
            if not size_ok:
                return _fail_result(folder_id, entries, 1)

            hashes = item.get("Hashes")
            sha256_value: str | None = None
            md5_value: str | None = None
            if isinstance(hashes, Mapping):
                sha256_value = _normalize_sha256(
                    hashes.get("sha256", hashes.get("SHA-256"))
                )
                md5_value = _normalize_md5(hashes.get("md5", hashes.get("MD5")))

            mime_type = item.get("MimeType", "")
            if not isinstance(mime_type, str):
                return _fail_result(folder_id, entries, 1)

            parent_raw = item.get("ParentID")
            parent_id = (
                parent_raw
                if isinstance(parent_raw, str) and ID_RE.fullmatch(parent_raw)
                else None
            )

            entries.append(
                InventoryEntry(
                    file_id=item_id,
                    name=name,
                    relative_path=rel_path,
                    size=parsed_size,
                    sha256=sha256_value,
                    md5=md5_value,
                    version=_parse_version(item.get("Version")),
                    mime_type=mime_type,
                    parent_id=parent_id,
                    trashed=False,
                )
            )

        entries.sort(key=lambda entry: (entry.relative_path, entry.file_id))
        return InventoryResult(
            folder_id=redact_drive_id(folder_id),
            entries=tuple(entries),
            complete=True,
            pages_fetched=1,
            error=None,
        )


def inventory_from_mapping(payload: Mapping[str, Any]) -> InventoryResult:
    """Parse a pre-fetched JSON inventory mapping into an :class:`InventoryResult`."""

    if not isinstance(payload, Mapping):
        return _fail_result("invalid", (), 0)
    raw_folder_id = payload.get("folder_id", "unknown")
    complete = payload.get("complete", False)
    if not isinstance(complete, bool):
        return _fail_result(raw_folder_id, (), 0)
    raw_pages = payload.get("pages_fetched", 0)
    pages_fetched = (
        raw_pages
        if isinstance(raw_pages, int)
        and not isinstance(raw_pages, bool)
        and raw_pages >= 0
        else 0
    )
    raw_entries = payload.get("entries", [])
    if not isinstance(raw_entries, list):
        return _fail_result(raw_folder_id, (), pages_fetched)

    entries: list[InventoryEntry] = []
    seen_ids: set[str] = set()
    for item in raw_entries:
        if not isinstance(item, Mapping):
            return _fail_result(raw_folder_id, entries, pages_fetched)
        trashed = item.get("trashed", False)
        if trashed is True:
            continue
        if trashed is not False:
            return _fail_result(raw_folder_id, entries, pages_fetched)
        item_id = item.get("file_id")
        if not isinstance(item_id, str) or not ID_RE.fullmatch(item_id):
            return _fail_result(raw_folder_id, entries, pages_fetched)
        if item_id in seen_ids:
            return _fail_result(raw_folder_id, entries, pages_fetched)
        seen_ids.add(item_id)
        rel_path = _clean_relative_path(item.get("relative_path"))
        name = _clean_segment(item.get("name"))
        if rel_path is None or name is None:
            return _fail_result(raw_folder_id, entries, pages_fetched)
        size_ok, parsed_size = _parse_size(item.get("size"), allow_numeric_str=False)
        if not size_ok:
            return _fail_result(raw_folder_id, entries, pages_fetched)
        mime_type = item.get("mime_type", "")
        if not isinstance(mime_type, str):
            return _fail_result(raw_folder_id, entries, pages_fetched)
        parent_raw = item.get("parent_id")
        parent_id = parent_raw if isinstance(parent_raw, str) else None
        entries.append(
            InventoryEntry(
                file_id=item_id,
                name=name,
                relative_path=rel_path,
                size=parsed_size,
                sha256=_normalize_sha256(item.get("sha256")),
                md5=_normalize_md5(item.get("md5")),
                version=_parse_version(item.get("version")),
                mime_type=mime_type,
                parent_id=parent_id,
                trashed=False,
            )
        )

    redacted = (
        raw_folder_id
        if isinstance(raw_folder_id, str) and raw_folder_id.startswith("id:")
        else _safe_redacted_id(raw_folder_id)
    )
    raw_error = payload.get("error")
    error = FAIL_CLOSED_ERROR if (not complete or raw_error is not None) else None
    return InventoryResult(
        folder_id=redacted,
        entries=tuple(entries),
        complete=complete,
        pages_fetched=pages_fetched,
        error=error,
    )


def hash_local_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a local file using streaming 16 MiB reads."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(LOCAL_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
