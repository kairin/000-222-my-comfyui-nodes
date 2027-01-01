"""Read-only Vision Lab #167 R5 inventory reconciler and dashboard summary CLI.

Reconciles a desired asset plan against a read-only Drive inventory snapshot
and optional prior ledger (supporting both #167 rich ledgers and legacy #166
``verified.json`` without mutating either).  Never downloads files, never
deletes files, and never writes to Drive or local ledgers.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from scripts.vision_lab_drive_inventory import (
        ALIAS_RE,
        ID_RE,
        InventoryEntry,
        InventoryResult,
        RcloneInventoryProvider,
        _normalize_sha256,
        hash_local_file,
        inventory_from_mapping,
        redact_drive_id,
    )
except ImportError:  # pragma: no cover - direct CLI invocation from scripts/
    from vision_lab_drive_inventory import (
        ALIAS_RE,
        ID_RE,
        InventoryEntry,
        InventoryResult,
        RcloneInventoryProvider,
        _normalize_sha256,
        hash_local_file,
        inventory_from_mapping,
        redact_drive_id,
    )

DASHBOARD_CATEGORIES = (
    "LoRAs",
    "display_manifest",
    "VAEs",
    "generation",
    "detection",
    "segmentation",
    "classification",
    "packages",
)
STATUS_KEYS = ("verified", "missing", "invalid", "unknown", "pending")
DOWNLOAD_ACTIONS = frozenset(
    {"download_to_colab_disk", "repair_required", "staged_repair", "preload"}
)
REPAIR_ACTIONS = frozenset({"repair_required", "staged_repair"})
RICH_LEDGER_FIELDS = frozenset(
    {
        "logical_key",
        "drive_file_id",
        "observed_digest",
        "digest_provenance",
        "status",
        "planned_action",
        "drive_version",
        "source_revision",
    }
)


class ReconcileError(RuntimeError):
    """A fail-closed, redacted reconciliation input error."""


@dataclass(frozen=True)
class DesiredAsset:
    """Desired asset specification for read-only inventory reconciliation."""

    logical_key: str
    category: str
    required_mode: str
    storage_tier: str
    source_revision: str
    relative_filename: str
    expected_size: int | None
    expected_digest: str | None
    digest_provenance: str
    upstream_latest_revision: str | None = None
    upstream_available: bool = True


@dataclass(frozen=True)
class ReconciledRecord:
    """Single reconciled asset record with redacted Drive identifiers."""

    logical_key: str
    category: str
    required_mode: str
    storage_tier: str
    source_revision: str
    relative_filename: str
    expected_size: int | None
    expected_digest: str | None
    digest_provenance: str
    drive_file_id: str | None
    drive_version: str | int | None
    observed_digest: str | None
    method: str
    timestamp: str
    status: str
    planned_action: str
    advisories: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "logical_key": self.logical_key,
            "category": self.category,
            "required_mode": self.required_mode,
            "storage_tier": self.storage_tier,
            "source_revision": self.source_revision,
            "relative_filename": self.relative_filename,
            "expected_size": self.expected_size,
            "expected_digest": self.expected_digest,
            "digest_provenance": self.digest_provenance,
            "drive_file_id": self.drive_file_id,
            "drive_version": self.drive_version,
            "observed_digest": self.observed_digest,
            "method": self.method,
            "timestamp": self.timestamp,
            "status": self.status,
            "planned_action": self.planned_action,
            "advisories": list(self.advisories),
        }


def _valid_size(raw: object) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return None


def _ensure_redacted_id(raw: object) -> str | None:
    if not isinstance(raw, str) or not raw:
        return None
    if raw.startswith("id:"):
        return raw
    return redact_drive_id(raw)


def _matches_drive_id(prior_id: object, live_id: str) -> bool:
    if not isinstance(prior_id, str) or not prior_id:
        return False
    if prior_id.startswith("id:"):
        return prior_id == redact_drive_id(live_id)
    return prior_id == live_id


def _load_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReconcileError(f"Could not read JSON input: {path.name}") from exc


def _normalize_ledger_entry(key: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    is_rich = any(field in raw for field in RICH_LEDGER_FIELDS)
    if is_rich:
        digest = _normalize_sha256(raw.get("observed_digest") or raw.get("sha256"))
        size = _valid_size(raw.get("expected_size", raw.get("size")))
        return {
            "logical_key": str(raw.get("logical_key", key)),
            "provenance": "ledger_167",
            "drive_file_id": (
                raw.get("drive_file_id")
                if isinstance(raw.get("drive_file_id"), str)
                else None
            ),
            "drive_version": raw.get("drive_version"),
            "observed_digest": digest,
            "sha256": digest,
            "size": size,
            "expected_size": size,
            "source_revision": (
                raw.get("source_revision")
                if isinstance(raw.get("source_revision"), str)
                else None
            ),
            "status": (
                raw.get("status") if isinstance(raw.get("status"), str) else None
            ),
        }

    digest = _normalize_sha256(raw.get("sha256"))
    size = _valid_size(raw.get("size"))
    return {
        "logical_key": key,
        "provenance": "legacy_166",
        "drive_file_id": None,
        "drive_version": None,
        "observed_digest": digest,
        "sha256": digest,
        "size": size,
        "expected_size": size,
        "source_revision": None,
        "status": None,
    }


def load_prior_ledger(
    path_or_mapping: Path | str | Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Read a #167 rich ledger or legacy #166 ``verified.json`` without mutating it."""

    if isinstance(path_or_mapping, (str, Path)):
        payload = _load_json_file(Path(path_or_mapping))
    elif isinstance(path_or_mapping, Mapping):
        payload = path_or_mapping
    else:
        raise ReconcileError("Unsupported prior ledger source.")

    if not isinstance(payload, Mapping):
        raise ReconcileError("Prior ledger root must be a JSON object.")

    normalized: dict[str, dict[str, Any]] = {}
    if "records" in payload and isinstance(payload["records"], list):
        for item in payload["records"]:
            if not isinstance(item, Mapping):
                raise ReconcileError("Prior ledger record must be an object.")
            key = item.get("logical_key")
            if not isinstance(key, str) or not key:
                raise ReconcileError("Prior ledger record missing logical_key.")
            normalized[key] = _normalize_ledger_entry(key, item)
        return normalized

    if "entries" in payload and isinstance(payload["entries"], Mapping):
        source_map = payload["entries"]
    else:
        source_map = payload

    for key, value in source_map.items():
        if not isinstance(key, str) or not key:
            raise ReconcileError("Prior ledger key must be a non-empty string.")
        if not isinstance(value, Mapping):
            raise ReconcileError("Prior ledger entry must be an object.")
        normalized[key] = _normalize_ledger_entry(key, value)
    return normalized


def _resolve_local_copy(local_root: Path | None, relative_filename: str) -> Path | None:
    if local_root is None:
        return None
    if (
        not relative_filename
        or relative_filename.startswith("/")
        or "\\" in relative_filename
        or "\x00" in relative_filename
    ):
        return None
    parts = PurePosixPath(relative_filename).parts
    if any(part in {"", ".", ".."} for part in parts):
        return None
    root_resolved = local_root.resolve()
    candidate = (root_resolved / relative_filename).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def _base_advisories(asset: DesiredAsset) -> list[str]:
    advisories: list[str] = []
    if (
        asset.upstream_latest_revision is not None
        and asset.upstream_latest_revision != asset.source_revision
    ):
        advisories.append("upstream_update_available")
    if asset.upstream_available is False:
        advisories.append("upstream_unavailable")
    return advisories


def _repair_action(asset: DesiredAsset) -> str:
    return "repair_required" if asset.required_mode == "required" else "staged_repair"


def _missing_action(asset: DesiredAsset, *, preload: bool) -> str:
    if asset.required_mode == "required":
        if asset.storage_tier == "colab_disk":
            return "download_to_colab_disk"
        return "repair_required"
    return "preload" if preload else "on_demand"


def _make_record(
    asset: DesiredAsset,
    *,
    expected_digest: str | None,
    drive_file_id: str | None,
    drive_version: str | int | None,
    observed_digest: str | None,
    method: str,
    timestamp: str,
    status: str,
    planned_action: str,
    advisories: list[str],
) -> ReconciledRecord:
    return ReconciledRecord(
        logical_key=asset.logical_key,
        category=asset.category,
        required_mode=asset.required_mode,
        storage_tier=asset.storage_tier,
        source_revision=asset.source_revision,
        relative_filename=asset.relative_filename,
        expected_size=asset.expected_size,
        expected_digest=expected_digest,
        digest_provenance=asset.digest_provenance,
        drive_file_id=drive_file_id,
        drive_version=drive_version,
        observed_digest=observed_digest,
        method=method,
        timestamp=timestamp,
        status=status,
        planned_action=planned_action,
        advisories=tuple(advisories),
    )


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def _evaluate_local_hash(
    asset: DesiredAsset,
    *,
    local_path: Path,
    expected_digest: str | None,
    observed_size: int | None,
    moved_or_renamed: bool,
    advisories: list[str],
) -> tuple[str, str, str, int]:
    local_digest = hash_local_file(local_path)
    bytes_read = local_path.stat().st_size
    if expected_digest is None:
        _append_unique(advisories, "size_only_not_promoted")
        if moved_or_renamed:
            _append_unique(advisories, "moved_or_renamed")
        return local_digest, "unknown", "none", bytes_read
    if local_digest != expected_digest:
        if asset.expected_size is not None and observed_size == asset.expected_size:
            _append_unique(advisories, "same_size_substitution")
        return local_digest, "invalid", _repair_action(asset), bytes_read
    if (
        asset.expected_size is not None
        and observed_size is not None
        and observed_size != asset.expected_size
    ):
        _append_unique(advisories, "size_mismatch")
        return local_digest, "invalid", _repair_action(asset), bytes_read
    if moved_or_renamed:
        _append_unique(advisories, "moved_or_renamed")
        return local_digest, "verified", "update_inventory_path", bytes_read
    return local_digest, "verified", "none", bytes_read


def reconcile_inventory(
    desired_assets: Sequence[DesiredAsset],
    inventory: InventoryResult,
    prior_ledger: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    local_root: Path | None = None,
    preload: bool = False,
    force_reverify: bool = False,
    now_utc: str | None = None,
) -> dict[str, Any]:
    """Reconcile desired assets against a read-only Drive inventory snapshot."""

    timestamp = now_utc or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    by_path: dict[str, list[InventoryEntry]] = {}
    for entry in inventory.entries:
        by_path.setdefault(entry.relative_path, []).append(entry)

    records: list[ReconciledRecord] = []
    bytes_hashed = 0

    for asset in desired_assets:
        expected_digest = _normalize_sha256(asset.expected_digest)
        advisories = _base_advisories(asset)
        prior = prior_ledger.get(asset.logical_key) if prior_ledger else None

        matched_entry: InventoryEntry | None = None
        moved_or_renamed = False
        ambiguous_match = False

        prior_id = prior.get("drive_file_id") if isinstance(prior, Mapping) else None
        if isinstance(prior_id, str) and prior_id:
            id_matches = [
                candidate
                for candidate in inventory.entries
                if _matches_drive_id(prior_id, candidate.file_id)
            ]
            if len(id_matches) == 1:
                matched_entry = id_matches[0]
                moved_or_renamed = (
                    matched_entry.relative_path != asset.relative_filename
                )
            elif len(id_matches) > 1:
                ambiguous_match = True

        if matched_entry is None and not ambiguous_match:
            path_matches = by_path.get(asset.relative_filename, [])
            if len(path_matches) == 1:
                matched_entry = path_matches[0]
            elif len(path_matches) > 1:
                ambiguous_match = True

        if ambiguous_match:
            _append_unique(advisories, "duplicate_relative_path")
            records.append(
                _make_record(
                    asset,
                    expected_digest=expected_digest,
                    drive_file_id=None,
                    drive_version=None,
                    observed_digest=None,
                    method="inventory_ambiguous",
                    timestamp=timestamp,
                    status="invalid",
                    planned_action=_repair_action(asset),
                    advisories=advisories,
                )
            )
            continue

        if matched_entry is None:
            if not inventory.complete:
                records.append(
                    _make_record(
                        asset,
                        expected_digest=expected_digest,
                        drive_file_id=None,
                        drive_version=None,
                        observed_digest=None,
                        method="inventory_incomplete",
                        timestamp=timestamp,
                        status="pending",
                        planned_action="blocked_incomplete_inventory",
                        advisories=advisories,
                    )
                )
                continue

            if force_reverify:
                local_path = _resolve_local_copy(local_root, asset.relative_filename)
                if local_path is not None:
                    local_digest, status, action, read_count = _evaluate_local_hash(
                        asset,
                        local_path=local_path,
                        expected_digest=expected_digest,
                        observed_size=local_path.stat().st_size,
                        moved_or_renamed=False,
                        advisories=advisories,
                    )
                    bytes_hashed += read_count
                    records.append(
                        _make_record(
                            asset,
                            expected_digest=expected_digest,
                            drive_file_id=None,
                            drive_version=None,
                            observed_digest=local_digest,
                            method="local_sha256",
                            timestamp=timestamp,
                            status=status,
                            planned_action=action,
                            advisories=advisories,
                        )
                    )
                    continue

            records.append(
                _make_record(
                    asset,
                    expected_digest=expected_digest,
                    drive_file_id=None,
                    drive_version=None,
                    observed_digest=None,
                    method="inventory_absent",
                    timestamp=timestamp,
                    status="missing",
                    planned_action=_missing_action(asset, preload=preload),
                    advisories=advisories,
                )
            )
            continue

        redacted_id = redact_drive_id(matched_entry.file_id)
        drive_version = matched_entry.version
        live_sha256 = _normalize_sha256(matched_entry.sha256)

        if force_reverify:
            local_path = _resolve_local_copy(local_root, asset.relative_filename)
            if local_path is not None:
                local_digest, status, action, read_count = _evaluate_local_hash(
                    asset,
                    local_path=local_path,
                    expected_digest=expected_digest,
                    observed_size=matched_entry.size,
                    moved_or_renamed=moved_or_renamed,
                    advisories=advisories,
                )
                bytes_hashed += read_count
                records.append(
                    _make_record(
                        asset,
                        expected_digest=expected_digest,
                        drive_file_id=redacted_id,
                        drive_version=drive_version,
                        observed_digest=local_digest,
                        method="local_sha256",
                        timestamp=timestamp,
                        status=status,
                        planned_action=action,
                        advisories=advisories,
                    )
                )
                continue

            if moved_or_renamed:
                _append_unique(advisories, "moved_or_renamed")
            records.append(
                _make_record(
                    asset,
                    expected_digest=expected_digest,
                    drive_file_id=redacted_id,
                    drive_version=drive_version,
                    observed_digest=live_sha256,
                    method="reverify_required",
                    timestamp=timestamp,
                    status="pending",
                    planned_action="reverify_all",
                    advisories=advisories,
                )
            )
            continue

        if expected_digest is None:
            _append_unique(advisories, "size_only_not_promoted")
            if moved_or_renamed:
                _append_unique(advisories, "moved_or_renamed")
            records.append(
                _make_record(
                    asset,
                    expected_digest=None,
                    drive_file_id=redacted_id,
                    drive_version=drive_version,
                    observed_digest=live_sha256,
                    method="size_only",
                    timestamp=timestamp,
                    status="unknown",
                    planned_action="none",
                    advisories=advisories,
                )
            )
            continue

        if live_sha256 is not None:
            prior_version = (
                prior.get("drive_version") if isinstance(prior, Mapping) else None
            )
            prior_digest = (
                _normalize_sha256(prior.get("observed_digest") or prior.get("sha256"))
                if isinstance(prior, Mapping)
                else None
            )
            prior_provenance = (
                prior.get("provenance") if isinstance(prior, Mapping) else None
            )
            if prior_provenance == "legacy_166":
                _append_unique(advisories, "legacy_166_baseline")

            if live_sha256 != expected_digest:
                if (
                    asset.expected_size is not None
                    and matched_entry.size == asset.expected_size
                ):
                    _append_unique(advisories, "same_size_substitution")
                if (
                    prior_version is not None
                    and drive_version is not None
                    and prior_version != drive_version
                ):
                    _append_unique(advisories, "version_changed")
                records.append(
                    _make_record(
                        asset,
                        expected_digest=expected_digest,
                        drive_file_id=redacted_id,
                        drive_version=drive_version,
                        observed_digest=live_sha256,
                        method="drive_sha256",
                        timestamp=timestamp,
                        status="invalid",
                        planned_action=_repair_action(asset),
                        advisories=advisories,
                    )
                )
                continue

            if (
                asset.expected_size is not None
                and matched_entry.size is not None
                and matched_entry.size != asset.expected_size
            ):
                _append_unique(advisories, "size_mismatch")
                records.append(
                    _make_record(
                        asset,
                        expected_digest=expected_digest,
                        drive_file_id=redacted_id,
                        drive_version=drive_version,
                        observed_digest=live_sha256,
                        method="drive_sha256",
                        timestamp=timestamp,
                        status="invalid",
                        planned_action=_repair_action(asset),
                        advisories=advisories,
                    )
                )
                continue

            if prior_digest is not None and prior_digest != expected_digest:
                _append_unique(advisories, "prior_baseline_mismatch")
                records.append(
                    _make_record(
                        asset,
                        expected_digest=expected_digest,
                        drive_file_id=redacted_id,
                        drive_version=drive_version,
                        observed_digest=live_sha256,
                        method="drive_sha256",
                        timestamp=timestamp,
                        status="invalid",
                        planned_action=_repair_action(asset),
                        advisories=advisories,
                    )
                )
                continue

            if moved_or_renamed:
                _append_unique(advisories, "moved_or_renamed")
                action = "update_inventory_path"
            else:
                action = "none"
            records.append(
                _make_record(
                    asset,
                    expected_digest=expected_digest,
                    drive_file_id=redacted_id,
                    drive_version=drive_version,
                    observed_digest=live_sha256,
                    method="drive_sha256",
                    timestamp=timestamp,
                    status="verified",
                    planned_action=action,
                    advisories=advisories,
                )
            )
            continue

        # Drive did not expose sha256Checksum; fall back to read-only local hash if available.
        local_path = _resolve_local_copy(local_root, asset.relative_filename)
        if local_path is not None:
            local_digest, status, action, read_count = _evaluate_local_hash(
                asset,
                local_path=local_path,
                expected_digest=expected_digest,
                observed_size=matched_entry.size,
                moved_or_renamed=moved_or_renamed,
                advisories=advisories,
            )
            bytes_hashed += read_count
            records.append(
                _make_record(
                    asset,
                    expected_digest=expected_digest,
                    drive_file_id=redacted_id,
                    drive_version=drive_version,
                    observed_digest=local_digest,
                    method="local_sha256",
                    timestamp=timestamp,
                    status=status,
                    planned_action=action,
                    advisories=advisories,
                )
            )
            continue

        if moved_or_renamed:
            _append_unique(advisories, "moved_or_renamed")
        records.append(
            _make_record(
                asset,
                expected_digest=expected_digest,
                drive_file_id=redacted_id,
                drive_version=drive_version,
                observed_digest=None,
                method="missing_drive_sha256",
                timestamp=timestamp,
                status="pending",
                planned_action="needs_local_hash",
                advisories=advisories,
            )
        )

    record_dicts = [record.to_dict() for record in records]
    return {
        "records": record_dicts,
        "records_by_key": {item["logical_key"]: item for item in record_dicts},
        "inventory_complete": bool(inventory.complete),
        "inventory_folder_id": inventory.folder_id,
        "pages_fetched": inventory.pages_fetched,
        "error": inventory.error,
        "bytes_downloaded": 0,
        "bytes_hashed": bytes_hashed,
    }


def reconcile_display_manifest(
    manifest_entries: Iterable[Mapping[str, Any]],
    records_by_key: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Reconcile UI visibility in ``lora_manifest.json`` separately from file inventory."""

    visible_count = 0
    hidden_count = 0
    hidden_verified_keys: list[str] = []
    display_issues: list[dict[str, str]] = []

    for row in manifest_entries:
        if not isinstance(row, Mapping):
            display_issues.append(
                {
                    "logical_key": "",
                    "issue": "malformed_manifest_entry",
                    "status": "invalid",
                }
            )
            continue
        key = row.get("logical_key")
        if not isinstance(key, str) or not key:
            alt_key = row.get("key")
            key = alt_key if isinstance(alt_key, str) and alt_key else ""
        if not key:
            display_issues.append(
                {
                    "logical_key": "",
                    "issue": "manifest_entry_missing_key",
                    "status": "invalid",
                }
            )
            continue

        if "visible" in row:
            visible = bool(row["visible"])
        elif "hidden" in row:
            visible = not bool(row["hidden"])
        else:
            visible = True

        if visible:
            visible_count += 1
        else:
            hidden_count += 1

        record = records_by_key.get(key)
        if record is None:
            display_issues.append(
                {
                    "logical_key": key,
                    "issue": "manifest_references_unknown_asset",
                    "status": "missing",
                }
            )
            continue

        status = str(record.get("status", "unknown"))
        if status != "verified":
            display_issues.append(
                {
                    "logical_key": key,
                    "issue": f"manifest_references_{status}_asset",
                    "status": status,
                }
            )
        elif not visible:
            hidden_verified_keys.append(key)

    return {
        "visible_count": visible_count,
        "hidden_count": hidden_count,
        "hidden_verified_keys": hidden_verified_keys,
        "display_issues": display_issues,
    }


def build_dashboard_summary(
    records: Sequence[Mapping[str, Any]],
    inventory_complete: bool,
    display_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate read-only per-category counts and planned transfer totals."""

    categories: dict[str, dict[str, int]] = {
        category: {status: 0 for status in STATUS_KEYS}
        for category in DASHBOARD_CATEGORIES
    }
    totals: dict[str, int] = {status: 0 for status in STATUS_KEYS}
    expected_download_bytes = 0
    planned_repairs: list[dict[str, Any]] = []

    for record in records:
        category = str(record.get("category", ""))
        status = str(record.get("status", "unknown"))
        if status not in STATUS_KEYS:
            status = "unknown"
        if category in categories:
            categories[category][status] += 1
        totals[status] += 1

        action = str(record.get("planned_action", "none"))
        size = _valid_size(record.get("expected_size"))
        if action in DOWNLOAD_ACTIONS and size is not None:
            expected_download_bytes += size

        if action in REPAIR_ACTIONS:
            planned_repairs.append(
                {
                    "logical_key": str(record.get("logical_key", "")),
                    "category": category,
                    "status": status,
                    "planned_action": action,
                    "required_mode": str(record.get("required_mode", "")),
                    "storage_tier": str(record.get("storage_tier", "")),
                    "expected_size": size,
                    "drive_file_id": _ensure_redacted_id(record.get("drive_file_id")),
                    "advisories": list(record.get("advisories", [])),
                }
            )

    return {
        "inventory_complete": bool(inventory_complete),
        "categories": categories,
        "totals": totals,
        "expected_download_bytes": expected_download_bytes,
        "planned_repairs": planned_repairs,
        "display_report": dict(display_report) if display_report is not None else None,
    }


def _load_plan(path: Path) -> list[DesiredAsset]:
    payload = _load_json_file(path)
    if isinstance(payload, Mapping) and isinstance(payload.get("assets"), list):
        raw_items = payload["assets"]
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raise ReconcileError("Plan JSON must be a list or an object with 'assets'.")

    assets: list[DesiredAsset] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            raise ReconcileError("Each plan asset must be a JSON object.")
        try:
            assets.append(
                DesiredAsset(
                    logical_key=str(item["logical_key"]),
                    category=str(item["category"]),
                    required_mode=str(item["required_mode"]),
                    storage_tier=str(item["storage_tier"]),
                    source_revision=str(item["source_revision"]),
                    relative_filename=str(item["relative_filename"]),
                    expected_size=_valid_size(item.get("expected_size")),
                    expected_digest=(
                        str(item["expected_digest"])
                        if item.get("expected_digest") is not None
                        else None
                    ),
                    digest_provenance=str(item["digest_provenance"]),
                    upstream_latest_revision=(
                        str(item["upstream_latest_revision"])
                        if item.get("upstream_latest_revision") is not None
                        else None
                    ),
                    upstream_available=bool(item.get("upstream_available", True)),
                )
            )
        except KeyError as exc:
            raise ReconcileError(f"Plan asset missing required field: {exc}") from exc
    return assets


def _load_manifest(path: Path) -> list[Mapping[str, Any]]:
    payload = _load_json_file(path)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for field in ("entries", "loras", "items"):
            if isinstance(payload.get(field), list):
                return payload[field]
    raise ReconcileError("Manifest JSON must be a list of entries.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-json", type=Path, help="read-only inventory JSON")
    parser.add_argument("--remote-alias", help="configured rclone alias only")
    parser.add_argument("--folder-id", help="Drive folder ID for rclone lsjson")
    parser.add_argument("--plan-json", type=Path, required=True, help="desired plan")
    parser.add_argument("--ledger-json", type=Path, help="optional prior ledger JSON")
    parser.add_argument(
        "--manifest-json", type=Path, help="optional lora_manifest.json"
    )
    parser.add_argument("--local-root", type=Path, help="optional local read-only root")
    parser.add_argument("--preload", action="store_true", help="plan optional preload")
    parser.add_argument(
        "--force-reverify",
        action="store_true",
        help="bypass cached ledger shortcut",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON output")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    use_json_source = args.inventory_json is not None
    use_rclone_source = args.remote_alias is not None or args.folder_id is not None
    if use_json_source == use_rclone_source:
        print(
            json.dumps(
                {
                    "status": "blocked",
                    "diagnostic": "Provide either --inventory-json or both --remote-alias and --folder-id.",
                }
            )
        )
        return 2
    if use_rclone_source and (
        not args.remote_alias
        or not args.folder_id
        or not ALIAS_RE.fullmatch(args.remote_alias)
        or not ID_RE.fullmatch(args.folder_id)
    ):
        print(
            json.dumps(
                {
                    "status": "blocked",
                    "diagnostic": "Invalid rclone remote alias or folder ID.",
                }
            )
        )
        return 2

    try:
        assets = _load_plan(args.plan_json)
        prior_ledger = load_prior_ledger(args.ledger_json) if args.ledger_json else None
        manifest_entries = (
            _load_manifest(args.manifest_json) if args.manifest_json else None
        )
        if use_json_source:
            inventory_payload = _load_json_file(args.inventory_json)
            inventory = inventory_from_mapping(inventory_payload)
        else:
            provider = RcloneInventoryProvider(args.remote_alias)
            inventory = provider.list_folder(args.folder_id)
    except ReconcileError as exc:
        print(json.dumps({"status": "blocked", "diagnostic": str(exc)}))
        return 2

    result = reconcile_inventory(
        assets,
        inventory,
        prior_ledger,
        local_root=args.local_root,
        preload=args.preload,
        force_reverify=args.force_reverify,
    )
    display_report = (
        reconcile_display_manifest(manifest_entries, result["records_by_key"])
        if manifest_entries is not None
        else None
    )
    summary = build_dashboard_summary(
        result["records"],
        result["inventory_complete"],
        display_report=display_report,
    )
    output = {
        "inventory_complete": result["inventory_complete"],
        "inventory_folder_id": result["inventory_folder_id"],
        "pages_fetched": result["pages_fetched"],
        "error": result["error"],
        "bytes_downloaded": 0,
        "bytes_hashed": result["bytes_hashed"],
        "summary": summary,
        "records": result["records"],
    }

    if args.json:
        print(json.dumps(output, sort_keys=True))
    else:
        totals = summary["totals"]
        print(
            f"inventory_complete={summary['inventory_complete']} "
            f"verified={totals['verified']} missing={totals['missing']} "
            f"invalid={totals['invalid']} unknown={totals['unknown']} "
            f"pending={totals['pending']} "
            f"expected_download_bytes={summary['expected_download_bytes']}"
        )
    return 0 if inventory.complete else 2


if __name__ == "__main__":
    sys.exit(main())
