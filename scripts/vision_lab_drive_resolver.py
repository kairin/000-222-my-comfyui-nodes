"""Read-only Vision Lab #167 private Drive configuration resolver.

This command deliberately accepts a remote *alias*, rather than an rclone
connection string, plus the stable ID of the private folder containing one
small configuration file.  It lists that parent once, reads that exact file
only after proving its name is unique, and stats the configured folders by ID.
It never lists configured folders or writes to Drive.

Example (replace every placeholder locally; do not put private values in Git)::

    uv run --no-project python scripts/vision_lab_drive_resolver.py \\
      --remote-alias PRIVATE_RCLONE_ALIAS \\
      --config-parent-id PRIVATE_CONFIG_PARENT_ID \\
      --config-name vision-lab.json --dry-run

The JSON file is exactly ``{"folders": {"logs": "...", ...}}`` with the
seven folder keys documented in :data:`FOLDER_KEYS`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Mapping
from typing import Any

FOLDER_KEYS = (
    "logs",
    "models",
    "LoRAs",
    "caches",
    "datasets",
    "exports",
    "outputs",
)
MAX_CONFIG_BYTES = 64 * 1024
TIMEOUT_SECONDS = 20
ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,200}\Z")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


class ResolutionError(RuntimeError):
    """A fail-closed, deliberately redacted resolution diagnostic."""


class _DuplicateJsonKey(ValueError):
    """Raised while decoding a configuration with ambiguous JSON objects."""


def _require_alias(value: str) -> str:
    if not ALIAS_RE.fullmatch(value):
        raise ResolutionError("Invalid rclone remote alias.")
    return value


def _require_id(value: object, label: str) -> str:
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ResolutionError(f"Invalid {label}.")
    return value


def _require_name(value: str) -> str:
    if not NAME_RE.fullmatch(value):
        raise ResolutionError("Invalid configuration filename.")
    return value


def _redact(value: str) -> str:
    """Give an operator a stable correlation token without revealing an ID."""

    return "id:" + hashlib.sha256(value.encode()).hexdigest()[:12]


def _run_json(command: list[str]) -> Any:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            timeout=TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ResolutionError("Drive metadata request unavailable.") from exc
    if result.returncode:
        raise ResolutionError("Drive metadata request denied or unavailable.")
    try:
        return json.loads(result.stdout)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResolutionError("Drive metadata response was invalid.") from exc


def _parent_listing(
    alias: str, parent_id: str, config_name: str
) -> list[Mapping[str, Any]]:
    payload = _run_json(
        [
            "rclone",
            "lsjson",
            f"{alias}:",
            "--max-depth",
            "1",
            "--include",
            f"/{config_name}",
            "--files-only",
            "--drive-root-folder-id",
            parent_id,
            "--no-modtime",
            "--retries",
            "1",
            "--low-level-retries",
            "1",
        ]
    )
    if not isinstance(payload, list) or not all(
        isinstance(item, Mapping) for item in payload
    ):
        raise ResolutionError("Configuration parent metadata response was invalid.")
    return payload


def _configuration_metadata(
    alias: str, parent_id: str, config_name: str
) -> Mapping[str, Any]:
    matches = [
        item
        for item in _parent_listing(alias, parent_id, config_name)
        if item.get("Name") == config_name and item.get("IsDir") is False
    ]
    if not matches:
        raise ResolutionError("Private configuration file is missing.")
    if len(matches) != 1:
        raise ResolutionError("Private configuration filename is ambiguous.")
    metadata = matches[0]
    size = metadata.get("Size")
    if not isinstance(size, int) or not 0 < size <= MAX_CONFIG_BYTES:
        raise ResolutionError("Private configuration file has an invalid size.")
    return metadata


def _read_configuration(
    alias: str, parent_id: str, config_name: str, expected_size: int
) -> bytes:
    """Read a known-small file with rclone's transfer and process bounds."""

    command = [
        "rclone",
        "cat",
        f"{alias}:{config_name}",
        "--drive-root-folder-id",
        parent_id,
        "--count",
        str(expected_size + 1),
        "--max-transfer",
        str(expected_size + 1),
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
        raise ResolutionError("Private configuration read unavailable.") from exc
    if result.returncode or len(result.stdout) != expected_size:
        raise ResolutionError("Private configuration changed or could not be read.")
    return result.stdout


def _parse_configuration(raw: bytes) -> dict[str, str]:
    def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        parsed: dict[str, Any] = {}
        for key, value in pairs:
            if key in parsed:
                raise _DuplicateJsonKey
            parsed[key] = value
        return parsed

    try:
        document = json.loads(raw, object_pairs_hook=no_duplicate_keys)
    except (
        TypeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        _DuplicateJsonKey,
    ) as exc:
        raise ResolutionError("Private configuration is not valid JSON.") from exc
    if not isinstance(document, dict) or set(document) != {"folders"}:
        raise ResolutionError("Private configuration schema is invalid.")
    folders = document["folders"]
    if not isinstance(folders, dict) or set(folders) != set(FOLDER_KEYS):
        raise ResolutionError("Private configuration folder keys are invalid.")
    resolved = {
        key: _require_id(value, f"folder ID for {key}")
        for key, value in folders.items()
    }
    if len(set(resolved.values())) != len(resolved):
        raise ResolutionError("Private configuration folder IDs must be unique.")
    return resolved


def _stat_folder(alias: str, role: str, folder_id: str) -> None:
    try:
        payload = _run_json(
            [
                "rclone",
                "lsjson",
                f"{alias}:",
                "--stat",
                "--drive-root-folder-id",
                folder_id,
                "--no-modtime",
                "--retries",
                "1",
                "--low-level-retries",
                "1",
            ]
        )
    except ResolutionError as exc:
        raise ResolutionError(
            f"Configured folder {role!r} metadata unavailable."
        ) from exc
    if not isinstance(payload, Mapping):
        raise ResolutionError(
            f"Configured folder {role!r} metadata response was invalid."
        )
    if payload.get("ID") != folder_id or payload.get("IsDir") is not True:
        raise ResolutionError(
            f"Configured folder {role!r} is missing, inaccessible, or not a folder."
        )


def resolve(alias: str, config_parent_id: str, config_name: str) -> dict[str, str]:
    """Resolve and prove the seven configured Drive folders without listing them."""

    alias = _require_alias(alias)
    parent_id = _require_id(config_parent_id, "configuration parent ID")
    config_name = _require_name(config_name)
    metadata = _configuration_metadata(alias, parent_id, config_name)
    raw = _read_configuration(alias, parent_id, config_name, metadata["Size"])
    folders = _parse_configuration(raw)
    for role, folder_id in folders.items():
        _stat_folder(alias, role, folder_id)
    return folders


def _plan(folders: Mapping[str, str]) -> dict[str, object]:
    return {
        "status": "ready-for-next-authorized-step",
        "mode": "dry-run",
        "folders": [
            {"key": key, "id": _redact(folders[key]), "operation": "metadata-verified"}
            for key in FOLDER_KEYS
        ],
        "writes": 0,
        "folder_contents_listed": 0,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remote-alias", required=True, help="configured rclone alias only"
    )
    parser.add_argument(
        "--config-parent-id", required=True, help="private config parent ID"
    )
    parser.add_argument(
        "--config-name", required=True, help="one JSON configuration filename"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        required=True,
        help="required: this resolver has no write mode",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        folders = resolve(args.remote_alias, args.config_parent_id, args.config_name)
    except ResolutionError as exc:
        print(json.dumps({"status": "blocked", "diagnostic": str(exc)}))
        return 2
    print(json.dumps(_plan(folders), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
