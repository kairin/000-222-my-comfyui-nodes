"""Offline unit and CLI tests for Vision Lab #167 R5 inventory and reconciler."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts import vision_lab_drive_inventory as inv
from scripts import vision_lab_reconciler as rec

DIGEST_A = hashlib.sha256(b"payload-alpha").hexdigest()
DIGEST_B = hashlib.sha256(b"payload-bravo").hexdigest()
DIGEST_C = hashlib.sha256(b"payload-charlie").hexdigest()
SYNTHETIC_ROOT_ID = "root-folder-synthetic-001"
SYNTHETIC_FILE_ID_1 = "drive-file-synthetic-001"
SYNTHETIC_FILE_ID_2 = "drive-file-synthetic-002"
SYNTHETIC_SUB_ID_1 = "drive-sub-synthetic-001"
SYNTHETIC_SUB_ID_2 = "drive-sub-synthetic-002"


def _asset(
    logical_key: str = "lora_alpha",
    *,
    category: str = "LoRAs",
    required_mode: str = "required",
    storage_tier: str = "drive",
    source_revision: str = "rev-1",
    relative_filename: str = "loras/alpha.safetensors",
    expected_size: int | None = 13,
    expected_digest: str | None = DIGEST_A,
    digest_provenance: str = "hf_lfs_sha256",
    upstream_latest_revision: str | None = None,
    upstream_available: bool = True,
) -> rec.DesiredAsset:
    return rec.DesiredAsset(
        logical_key=logical_key,
        category=category,
        required_mode=required_mode,
        storage_tier=storage_tier,
        source_revision=source_revision,
        relative_filename=relative_filename,
        expected_size=expected_size,
        expected_digest=expected_digest,
        digest_provenance=digest_provenance,
        upstream_latest_revision=upstream_latest_revision,
        upstream_available=upstream_available,
    )


def _entry(
    file_id: str = SYNTHETIC_FILE_ID_1,
    *,
    relative_path: str = "loras/alpha.safetensors",
    size: int | None = 13,
    sha256: str | None = DIGEST_A,
    version: str | int | None = "1",
    mime_type: str = "application/octet-stream",
    parent_id: str | None = SYNTHETIC_ROOT_ID,
) -> inv.InventoryEntry:
    name = relative_path.rsplit("/", 1)[-1]
    return inv.InventoryEntry(
        file_id=file_id,
        name=name,
        relative_path=relative_path,
        size=size,
        sha256=sha256,
        md5=None,
        version=version,
        mime_type=mime_type,
        parent_id=parent_id,
        trashed=False,
    )


def _inventory(
    entries: tuple[inv.InventoryEntry, ...] | list[inv.InventoryEntry],
    *,
    complete: bool = True,
    pages_fetched: int = 1,
    error: str | None = None,
) -> inv.InventoryResult:
    return inv.InventoryResult(
        folder_id=inv.redact_drive_id(SYNTHETIC_ROOT_ID),
        entries=tuple(entries),
        complete=complete,
        pages_fetched=pages_fetched,
        error=error,
    )


# 1. Paginated Drive API listing >100 files + cursor cycle + depth/cycle guards


def test_drive_api_paginates_over_100_files_and_skips_trashed():
    all_files = [
        {
            "id": f"file-{index:04d}",
            "name": f"model-{index:04d}.safetensors",
            "mimeType": "application/octet-stream",
            "size": str(100 + index),
            "sha256Checksum": DIGEST_A.upper() if index % 2 == 0 else DIGEST_B,
            "version": index + 1,
            "parents": [SYNTHETIC_ROOT_ID],
            "trashed": False,
        }
        for index in range(235)
    ]
    all_files.append(
        {
            "id": "file-trashed",
            "name": "old.safetensors",
            "mimeType": "application/octet-stream",
            "size": 10,
            "trashed": True,
        }
    )

    calls: list[tuple[str, str | None, int]] = []

    def fetcher(folder_id: str, cursor: str | None, page_size: int) -> dict:
        calls.append((folder_id, cursor, page_size))
        start = 0 if cursor is None else int(cursor)
        batch = all_files[start : start + page_size]
        next_start = start + page_size
        page: dict = {"files": batch}
        if next_start < len(all_files):
            page["nextPageToken"] = str(next_start)
        return page

    provider = inv.DriveApiInventoryProvider(fetcher, page_size=100)
    result = provider.list_folder(SYNTHETIC_ROOT_ID)

    assert result.complete is True
    assert result.error is None
    assert result.pages_fetched == 3
    assert len(result.entries) == 235
    assert result.folder_id == inv.redact_drive_id(SYNTHETIC_ROOT_ID)
    assert SYNTHETIC_ROOT_ID not in result.folder_id
    assert all(entry.file_id != "file-trashed" for entry in result.entries)
    assert result.entries[0].sha256 == DIGEST_A
    assert result.entries[0].size == 100
    assert calls == [
        (SYNTHETIC_ROOT_ID, None, 100),
        (SYNTHETIC_ROOT_ID, "100", 100),
        (SYNTHETIC_ROOT_ID, "200", 100),
    ]


def test_drive_api_cursor_cycle_fails_closed():
    def cyclic_fetcher(folder_id: str, cursor: str | None, page_size: int) -> dict:
        return {
            "files": [],
            "nextPageToken": "loop-cursor",
        }

    provider = inv.DriveApiInventoryProvider(cyclic_fetcher)
    result = provider.list_folder(SYNTHETIC_ROOT_ID)

    assert result.complete is False
    assert result.pages_fetched == 2
    assert result.error == inv.FAIL_CLOSED_ERROR
    assert SYNTHETIC_ROOT_ID not in (result.error or "")


def test_drive_api_recursive_paths_and_folder_cycle_and_depth_guards():
    def nested_fetcher(folder_id: str, cursor: str | None, page_size: int) -> dict:
        if folder_id == SYNTHETIC_ROOT_ID:
            return {
                "files": [
                    {
                        "id": SYNTHETIC_SUB_ID_1,
                        "name": "loras",
                        "mimeType": inv.FOLDER_MIME_TYPE,
                    }
                ]
            }
        if folder_id == SYNTHETIC_SUB_ID_1:
            return {
                "files": [
                    {
                        "id": SYNTHETIC_FILE_ID_1,
                        "name": "alpha.safetensors",
                        "mimeType": "application/octet-stream",
                        "size": 13,
                        "sha256Checksum": DIGEST_A,
                    }
                ]
            }
        return {"files": []}

    ok_result = inv.DriveApiInventoryProvider(nested_fetcher, max_depth=1).list_folder(
        SYNTHETIC_ROOT_ID
    )
    assert ok_result.complete is True
    assert [e.relative_path for e in ok_result.entries] == ["loras/alpha.safetensors"]

    depth_fail = inv.DriveApiInventoryProvider(nested_fetcher, max_depth=0).list_folder(
        SYNTHETIC_ROOT_ID
    )
    assert depth_fail.complete is False
    assert depth_fail.error == inv.FAIL_CLOSED_ERROR

    def folder_cycle_fetcher(
        folder_id: str, cursor: str | None, page_size: int
    ) -> dict:
        if folder_id == SYNTHETIC_ROOT_ID:
            return {
                "files": [
                    {
                        "id": SYNTHETIC_SUB_ID_2,
                        "name": "sub",
                        "mimeType": inv.FOLDER_MIME_TYPE,
                    }
                ]
            }
        return {
            "files": [
                {
                    "id": SYNTHETIC_ROOT_ID,
                    "name": "back",
                    "mimeType": inv.FOLDER_MIME_TYPE,
                }
            ]
        }

    cycle_fail = inv.DriveApiInventoryProvider(
        folder_cycle_fetcher, max_depth=8
    ).list_folder(SYNTHETIC_ROOT_ID)
    assert cycle_fail.complete is False
    assert cycle_fail.error == inv.FAIL_CLOSED_ERROR


@pytest.mark.parametrize("bad_size", [True, False, -5, "not-a-number", 1.5])
def test_drive_api_malformed_size_and_duplicate_id_and_exception_fail_closed(bad_size):
    def bad_size_fetcher(folder_id: str, cursor: str | None, page_size: int) -> dict:
        return {
            "files": [
                {
                    "id": SYNTHETIC_FILE_ID_1,
                    "name": "alpha.safetensors",
                    "size": bad_size,
                    "mimeType": "application/octet-stream",
                }
            ]
        }

    result = inv.DriveApiInventoryProvider(bad_size_fetcher).list_folder(
        SYNTHETIC_ROOT_ID
    )
    assert result.complete is False

    def dup_fetcher(folder_id: str, cursor: str | None, page_size: int) -> dict:
        item = {
            "id": SYNTHETIC_FILE_ID_1,
            "name": "alpha.safetensors",
            "size": 10,
            "mimeType": "application/octet-stream",
        }
        return {"files": [item, item]}

    assert (
        inv.DriveApiInventoryProvider(dup_fetcher)
        .list_folder(SYNTHETIC_ROOT_ID)
        .complete
        is False
    )

    def boom_fetcher(folder_id: str, cursor: str | None, page_size: int) -> dict:
        raise PermissionError(f"denied on {SYNTHETIC_ROOT_ID}")

    boom = inv.DriveApiInventoryProvider(boom_fetcher).list_folder(SYNTHETIC_ROOT_ID)
    assert boom.complete is False
    assert SYNTHETIC_ROOT_ID not in (boom.error or "")


# 2. Quick check (unchanged -> verified, planned_action="none", 0 downloads)


def test_quick_check_verifies_without_download_or_local_hash():
    asset = _asset()
    entry = _entry()
    prior = {
        "lora_alpha": {
            "logical_key": "lora_alpha",
            "drive_file_id": inv.redact_drive_id(SYNTHETIC_FILE_ID_1),
            "drive_version": "1",
            "observed_digest": DIGEST_A,
            "expected_size": 13,
            "source_revision": "rev-1",
            "status": "verified",
        }
    }
    outcome = rec.reconcile_inventory(
        [asset], _inventory([entry]), prior, now_utc="2027-01-01T00:00:00Z"
    )
    record = outcome["records_by_key"]["lora_alpha"]

    assert outcome["bytes_downloaded"] == 0
    assert outcome["bytes_hashed"] == 0
    assert record["status"] == "verified"
    assert record["planned_action"] == "none"
    assert record["method"] == "drive_sha256"
    assert record["drive_file_id"] == inv.redact_drive_id(SYNTHETIC_FILE_ID_1)
    assert SYNTHETIC_FILE_ID_1 not in json.dumps(outcome)


# 3. Rename/move by stable Drive file ID


def test_rename_or_move_matches_by_stable_drive_file_id():
    asset = _asset(relative_filename="loras/alpha.safetensors")
    moved_entry = _entry(
        file_id=SYNTHETIC_FILE_ID_1,
        relative_path="loras/renamed/alpha-v2.safetensors",
    )
    prior = {
        "lora_alpha": {
            "logical_key": "lora_alpha",
            "drive_file_id": SYNTHETIC_FILE_ID_1,
            "drive_version": "1",
            "observed_digest": DIGEST_A,
            "status": "verified",
        }
    }
    outcome = rec.reconcile_inventory([asset], _inventory([moved_entry]), prior)
    record = outcome["records_by_key"]["lora_alpha"]

    assert record["status"] == "verified"
    assert record["planned_action"] == "update_inventory_path"
    assert "moved_or_renamed" in record["advisories"]
    assert SYNTHETIC_FILE_ID_1 not in json.dumps(record)


# 4. Missing ledger / missing Drive digest + missing expected_digest


def test_missing_drive_digest_uses_local_copy_or_marks_pending(tmp_path: Path):
    asset = _asset()
    entry = _entry(sha256=None)

    pending = rec.reconcile_inventory([asset], _inventory([entry]))
    pending_record = pending["records_by_key"]["lora_alpha"]
    assert pending_record["status"] == "pending"
    assert pending_record["planned_action"] == "needs_local_hash"
    assert pending["bytes_hashed"] == 0

    local_file = tmp_path / "loras" / "alpha.safetensors"
    local_file.parent.mkdir(parents=True)
    local_file.write_bytes(b"payload-alpha")

    verified = rec.reconcile_inventory(
        [asset], _inventory([entry]), local_root=tmp_path
    )
    verified_record = verified["records_by_key"]["lora_alpha"]
    assert verified_record["status"] == "verified"
    assert verified_record["method"] == "local_sha256"
    assert verified_record["observed_digest"] == DIGEST_A
    assert verified["bytes_hashed"] == 13
    assert verified["bytes_downloaded"] == 0


def test_local_root_rejects_path_traversal(tmp_path: Path):
    outside = tmp_path.parent / "outside-alpha.safetensors"
    outside.write_bytes(b"payload-alpha")
    asset = _asset(relative_filename="../outside-alpha.safetensors")
    entry = _entry(relative_path="../outside-alpha.safetensors", sha256=None)

    outcome = rec.reconcile_inventory([asset], _inventory([entry]), local_root=tmp_path)
    record = outcome["records_by_key"]["lora_alpha"]
    assert record["status"] == "pending"
    assert record["planned_action"] == "needs_local_hash"
    assert outcome["bytes_hashed"] == 0


def test_missing_expected_digest_never_promotes_size_only():
    asset = _asset(expected_digest=None, expected_size=13)
    entry = _entry(size=13, sha256=None)

    outcome = rec.reconcile_inventory([asset], _inventory([entry]))
    record = outcome["records_by_key"]["lora_alpha"]
    assert record["status"] == "unknown"
    assert record["planned_action"] == "none"
    assert "size_only_not_promoted" in record["advisories"]


# 5. Same-size substitution


def test_same_size_substitution_marks_invalid_for_required_and_optional():
    req_asset = _asset(
        logical_key="req_model",
        required_mode="required",
        relative_filename="models/req.safetensors",
        expected_size=13,
        expected_digest=DIGEST_A,
    )
    opt_asset = _asset(
        logical_key="opt_lora",
        required_mode="optional",
        relative_filename="loras/opt.safetensors",
        expected_size=13,
        expected_digest=DIGEST_A,
    )
    entries = [
        _entry(
            SYNTHETIC_FILE_ID_1,
            relative_path="models/req.safetensors",
            size=13,
            sha256=DIGEST_B,
            version="2",
        ),
        _entry(
            SYNTHETIC_FILE_ID_2,
            relative_path="loras/opt.safetensors",
            size=13,
            sha256=DIGEST_C,
            version="2",
        ),
    ]
    prior = {
        "req_model": {
            "logical_key": "req_model",
            "drive_file_id": SYNTHETIC_FILE_ID_1,
            "drive_version": "1",
            "observed_digest": DIGEST_A,
        }
    }
    outcome = rec.reconcile_inventory(
        [req_asset, opt_asset], _inventory(entries), prior
    )
    req_rec = outcome["records_by_key"]["req_model"]
    opt_rec = outcome["records_by_key"]["opt_lora"]

    assert req_rec["status"] == "invalid"
    assert req_rec["planned_action"] == "repair_required"
    assert "same_size_substitution" in req_rec["advisories"]
    assert "version_changed" in req_rec["advisories"]

    assert opt_rec["status"] == "invalid"
    assert opt_rec["planned_action"] == "staged_repair"
    assert "same_size_substitution" in opt_rec["advisories"]


# 6. Pinned revision with newer upstream


def test_pinned_revision_keeps_verified_with_upstream_update_advisory():
    asset = _asset(
        source_revision="commit-pinned-1",
        upstream_latest_revision="commit-newer-2",
    )
    outcome = rec.reconcile_inventory([asset], _inventory([_entry()]))
    record = outcome["records_by_key"]["lora_alpha"]

    assert record["status"] == "verified"
    assert record["planned_action"] == "none"
    assert "upstream_update_available" in record["advisories"]


# 7. Missing routing + upstream unavailable


def test_missing_routing_and_upstream_unavailable():
    colab_req = _asset(
        logical_key="colab_gen",
        category="generation",
        required_mode="required",
        storage_tier="colab_disk",
        relative_filename="gen/base.safetensors",
        expected_size=500,
    )
    drive_req = _asset(
        logical_key="drive_vae",
        category="VAEs",
        required_mode="required",
        storage_tier="drive",
        relative_filename="vae/main.safetensors",
        expected_size=200,
        upstream_available=False,
    )
    opt_asset = _asset(
        logical_key="opt_lora",
        category="LoRAs",
        required_mode="optional",
        storage_tier="drive",
        relative_filename="loras/opt.safetensors",
        expected_size=100,
    )

    no_preload = rec.reconcile_inventory(
        [colab_req, drive_req, opt_asset], _inventory([]), preload=False
    )
    assert (
        no_preload["records_by_key"]["colab_gen"]["planned_action"]
        == "download_to_colab_disk"
    )
    assert (
        no_preload["records_by_key"]["drive_vae"]["planned_action"] == "repair_required"
    )
    assert (
        "upstream_unavailable"
        in no_preload["records_by_key"]["drive_vae"]["advisories"]
    )
    assert no_preload["records_by_key"]["opt_lora"]["planned_action"] == "on_demand"

    summary_no_preload = rec.build_dashboard_summary(no_preload["records"], True)
    assert summary_no_preload["expected_download_bytes"] == 700

    with_preload = rec.reconcile_inventory(
        [colab_req, drive_req, opt_asset], _inventory([]), preload=True
    )
    assert with_preload["records_by_key"]["opt_lora"]["planned_action"] == "preload"
    summary_preload = rec.build_dashboard_summary(with_preload["records"], True)
    assert summary_preload["expected_download_bytes"] == 800


# 8. Legacy #166 verified.json read-only compatibility


def test_legacy_166_verified_json_read_only_compatibility(tmp_path: Path):
    legacy_path = tmp_path / "verified.json"
    raw_content = json.dumps(
        {"lora_alpha": {"sha256": DIGEST_A, "size": 13}}, sort_keys=True
    ).encode("utf-8")
    legacy_path.write_bytes(raw_content)

    loaded = rec.load_prior_ledger(legacy_path)
    assert loaded["lora_alpha"]["provenance"] == "legacy_166"

    asset = _asset()
    ok_outcome = rec.reconcile_inventory([asset], _inventory([_entry()]), loaded)
    ok_rec = ok_outcome["records_by_key"]["lora_alpha"]
    assert ok_rec["status"] == "verified"
    assert "legacy_166_baseline" in ok_rec["advisories"]

    mismatch_outcome = rec.reconcile_inventory(
        [asset], _inventory([_entry(sha256=DIGEST_B)]), loaded
    )
    assert mismatch_outcome["records_by_key"]["lora_alpha"]["status"] == "invalid"

    missing_hash_outcome = rec.reconcile_inventory(
        [asset], _inventory([_entry(sha256=None)]), loaded
    )
    assert missing_hash_outcome["records_by_key"]["lora_alpha"]["status"] == "pending"

    assert legacy_path.read_bytes() == raw_content


# 9. Separate lora_manifest.json UI visibility


def test_display_manifest_keeps_hidden_valid_lora_verified_and_flags_broken():
    assets = [
        _asset(logical_key="lora_hidden", relative_filename="loras/hidden.safetensors"),
        _asset(
            logical_key="lora_missing", relative_filename="loras/missing.safetensors"
        ),
    ]
    entries = [
        _entry(SYNTHETIC_FILE_ID_1, relative_path="loras/hidden.safetensors"),
    ]
    outcome = rec.reconcile_inventory(assets, _inventory(entries))
    records_by_key = outcome["records_by_key"]

    display_report = rec.reconcile_display_manifest(
        [
            {"logical_key": "lora_hidden", "visible": False},
            {"logical_key": "lora_missing", "visible": True},
            {"logical_key": "lora_unknown", "visible": True},
        ],
        records_by_key,
    )

    assert records_by_key["lora_hidden"]["status"] == "verified"
    assert display_report["hidden_count"] == 1
    assert display_report["visible_count"] == 2
    assert display_report["hidden_verified_keys"] == ["lora_hidden"]
    issue_keys = {item["logical_key"] for item in display_report["display_issues"]}
    assert issue_keys == {"lora_missing", "lora_unknown"}

    summary = rec.build_dashboard_summary(
        outcome["records"], True, display_report=display_report
    )
    assert set(summary["categories"]) == set(rec.DASHBOARD_CATEGORIES)
    assert summary["display_report"] == display_report


# 10. FORCE_REVERIFY, incomplete inventory, rclone safety, redaction, and CLI


def test_force_reverify_bypasses_ledger_shortcut(tmp_path: Path):
    asset = _asset()
    entry = _entry()
    prior = {
        "lora_alpha": {
            "logical_key": "lora_alpha",
            "drive_file_id": SYNTHETIC_FILE_ID_1,
            "observed_digest": DIGEST_A,
            "status": "verified",
        }
    }

    without_local = rec.reconcile_inventory(
        [asset], _inventory([entry]), prior, force_reverify=True
    )
    assert without_local["records_by_key"]["lora_alpha"]["status"] == "pending"
    assert (
        without_local["records_by_key"]["lora_alpha"]["planned_action"]
        == "reverify_all"
    )

    local_file = tmp_path / "loras" / "alpha.safetensors"
    local_file.parent.mkdir(parents=True)
    local_file.write_bytes(b"payload-alpha")

    with_local = rec.reconcile_inventory(
        [asset],
        _inventory([entry]),
        prior,
        local_root=tmp_path,
        force_reverify=True,
    )
    assert with_local["records_by_key"]["lora_alpha"]["status"] == "verified"
    assert with_local["records_by_key"]["lora_alpha"]["method"] == "local_sha256"
    assert with_local["bytes_hashed"] == 13


def test_incomplete_inventory_blocks_missing_classification():
    asset = _asset()
    incomplete = _inventory([], complete=False, error=inv.FAIL_CLOSED_ERROR)

    outcome = rec.reconcile_inventory([asset], incomplete)
    record = outcome["records_by_key"]["lora_alpha"]
    assert outcome["inventory_complete"] is False
    assert record["status"] == "pending"
    assert record["planned_action"] == "blocked_incomplete_inventory"

    summary = rec.build_dashboard_summary(outcome["records"], False)
    assert summary["inventory_complete"] is False
    assert summary["expected_download_bytes"] == 0
    assert summary["planned_repairs"] == []


def test_rclone_provider_command_safety_and_fail_closed(monkeypatch):
    seen_commands: list[tuple[list[str], dict]] = []
    payload = [
        {
            "ID": SYNTHETIC_FILE_ID_1,
            "Name": "alpha.safetensors",
            "Path": "loras/alpha.safetensors",
            "IsDir": False,
            "Size": 13,
            "MimeType": "application/octet-stream",
            "Hashes": {"sha256": DIGEST_A.upper()},
            "Version": 3,
        }
    ]

    def fake_run(argv, **kwargs):
        seen_commands.append((list(argv), dict(kwargs)))
        return subprocess.CompletedProcess(
            argv, 0, json.dumps(payload).encode("utf-8"), b""
        )

    monkeypatch.setattr(inv.subprocess, "run", fake_run)

    provider = inv.RcloneInventoryProvider("demo_alias")
    result = provider.list_folder(SYNTHETIC_ROOT_ID)

    assert result.complete is True
    assert len(seen_commands) == 1
    cmd, kwargs = seen_commands[0]
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == inv.TIMEOUT_SECONDS
    assert cmd[0] == "rclone"
    assert cmd[1] == "lsjson"
    assert cmd[2] == "demo_alias:"
    assert f"--drive-root-folder-id={SYNTHETIC_ROOT_ID}" in cmd
    assert "--recursive" in cmd
    assert "--files-only" in cmd
    assert "--hash" in cmd
    assert SYNTHETIC_ROOT_ID not in result.folder_id
    assert result.entries[0].sha256 == DIGEST_A

    # Invalid alias fails closed before calling subprocess.
    seen_commands.clear()
    bad_alias = inv.RcloneInventoryProvider("bad:alias").list_folder(SYNTHETIC_ROOT_ID)
    assert bad_alias.complete is False
    assert seen_commands == []

    # Oversized output fails closed.
    monkeypatch.setattr(
        inv.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 0, b"[" + b" " * 100 + b"]", b""
        ),
    )
    oversized = inv.RcloneInventoryProvider(
        "demo_alias", max_inventory_bytes=16
    ).list_folder(SYNTHETIC_ROOT_ID)
    assert oversized.complete is False

    # Non-zero exit fails closed without leaking stderr or raw IDs.
    monkeypatch.setattr(
        inv.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 1, b"", f"error {SYNTHETIC_ROOT_ID}".encode()
        ),
    )
    denied = inv.RcloneInventoryProvider("demo_alias").list_folder(SYNTHETIC_ROOT_ID)
    assert denied.complete is False
    assert SYNTHETIC_ROOT_ID not in (denied.error or "")


def test_cli_round_trip_and_zero_raw_drive_ids(tmp_path: Path, capsys):
    plan_path = tmp_path / "plan.json"
    inv_path = tmp_path / "inventory.json"
    manifest_path = tmp_path / "manifest.json"
    ledger_path = tmp_path / "verified.json"

    plan_path.write_text(
        json.dumps(
            [
                {
                    "logical_key": "lora_alpha",
                    "category": "LoRAs",
                    "required_mode": "required",
                    "storage_tier": "drive",
                    "source_revision": "rev-1",
                    "relative_filename": "loras/alpha.safetensors",
                    "expected_size": 13,
                    "expected_digest": DIGEST_A,
                    "digest_provenance": "hf_lfs_sha256",
                }
            ]
        ),
        encoding="utf-8",
    )
    inv_path.write_text(
        json.dumps(
            {
                "folder_id": SYNTHETIC_ROOT_ID,
                "complete": True,
                "pages_fetched": 1,
                "entries": [
                    {
                        "file_id": SYNTHETIC_FILE_ID_1,
                        "name": "alpha.safetensors",
                        "relative_path": "loras/alpha.safetensors",
                        "size": 13,
                        "sha256": DIGEST_A,
                        "version": "1",
                        "mime_type": "application/octet-stream",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps([{"logical_key": "lora_alpha", "visible": False}]),
        encoding="utf-8",
    )
    ledger_path.write_text(
        json.dumps({"lora_alpha": {"sha256": DIGEST_A, "size": 13}}),
        encoding="utf-8",
    )

    rc = rec.main(
        [
            "--inventory-json",
            str(inv_path),
            "--plan-json",
            str(plan_path),
            "--ledger-json",
            str(ledger_path),
            "--manifest-json",
            str(manifest_path),
            "--json",
        ]
    )
    captured = capsys.readouterr().out
    assert rc == 0
    assert SYNTHETIC_ROOT_ID not in captured
    assert SYNTHETIC_FILE_ID_1 not in captured

    parsed = json.loads(captured)
    assert parsed["inventory_complete"] is True
    assert parsed["bytes_downloaded"] == 0
    assert parsed["summary"]["categories"]["LoRAs"]["verified"] == 1
    assert parsed["summary"]["display_report"]["hidden_verified_keys"] == ["lora_alpha"]
    assert parsed["records"][0]["drive_file_id"] == inv.redact_drive_id(
        SYNTHETIC_FILE_ID_1
    )
