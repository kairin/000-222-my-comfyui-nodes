"""Check mounted results against server-side Drive metadata, outside the FUSE cache."""

import hashlib
import os
import re
import time
from pathlib import Path

DRIVE = Path("/content/drive")
RESULTS = DRIVE / "MyDrive/ComfyUI/Ideogram/Results"
LEGACY_RESULTS = DRIVE / "MyDrive/Ideogram/Results"


def guard(run):
    parent = run.parent
    if (
        not os.path.ismount(DRIVE)
        or parent not in (RESULTS, LEGACY_RESULTS)
        or not parent.is_dir()
        or parent.resolve() != parent
        or run.is_symlink()
    ):
        raise RuntimeError(
            "BLOCKED use a mounted ComfyUI/Ideogram/Results batch directory"
        )
    if not re.fullmatch("[A-Za-z0-9_-]+", run.name):
        raise ValueError("Invalid batch name")


def children(session, parent):
    if not re.fullmatch("[A-Za-z0-9_-]+", parent):
        raise ValueError("Invalid Drive folder ID")
    items = {}
    params = {
        "q": f"'{parent}' in parents and trashed = false",
        "fields": "nextPageToken,incompleteSearch,files(id,name,sha256Checksum,mimeType,size)",
        "pageSize": 1000,
    }
    while True:
        response = session.get(
            "https://www.googleapis.com/drive/v3/files", params=params, timeout=30
        )
        response.raise_for_status()
        data = response.json()
        if data.get("incompleteSearch"):
            raise RuntimeError("BLOCKED incomplete Drive response")
        for item in data["files"]:
            if item["name"] in items:
                raise RuntimeError("BLOCKED duplicate Drive name")
            items[item["name"]] = item
        if not data.get("nextPageToken"):
            return items
        params["pageToken"] = data["nextPageToken"]


def compare(local, parent, session):
    remote = children(session, parent)
    count = 0
    for path in local.iterdir():
        item = remote.get(path.name)
        if not item or path.is_symlink():
            raise RuntimeError("BLOCKED missing or linked output")
        if path.is_dir():
            if item.get("mimeType") != "application/vnd.google-apps.folder":
                raise RuntimeError("BLOCKED wrong Drive object")
            count += compare(path, item["id"], session)
        else:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if str(path.stat().st_size) != item.get("size") or digest != item.get(
                "sha256Checksum"
            ):
                raise RuntimeError("BLOCKED Drive bytes unverified")
            count += 1
    return count


def verify(run, results_id):
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    guard(run)
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/drive.metadata.readonly"]
    )
    with AuthorizedSession(credentials) as session:
        for attempt in range(6):
            try:
                return _verify_once(run, results_id, session)
            except RuntimeError:
                if attempt == 5:
                    raise
                time.sleep(3)


def _verify_once(run, results_id, session):
    folder = children(session, results_id).get(run.name)
    if not folder:
        raise RuntimeError("BLOCKED batch not synced")
    count = compare(run, folder["id"], session)
    if not count:
        raise RuntimeError("BLOCKED no files verified")
    print("PASS Drive verified files", count, flush=True)


def _api_session():
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/drive.metadata.readonly"]
    )
    return AuthorizedSession(credentials)


def has_sync_receipts(results_id, run_name, session=None):
    """Check server-side Drive folder for prior ledger/sync receipt files for run_name (outside FUSE cache)."""
    own = session is None
    sess = _api_session() if own else session
    try:
        parent = children(sess, results_id)
        run_item = parent.get(run_name)
        if not run_item:
            return False
        run_items = children(sess, run_item["id"])
        rx = re.compile(r"(?:ledger|sync)-[0-9a-f]{64}\.json")
        for name, item in run_items.items():
            if item.get(
                "mimeType"
            ) != "application/vnd.google-apps.folder" and rx.fullmatch(name):
                return True
        hex_dirs = sorted(
            (
                item
                for name, item in run_items.items()
                if item.get("mimeType") == "application/vnd.google-apps.folder"
                and re.fullmatch(r"[0-9a-f]{64}", name)
            ),
            key=lambda it: it.get("id", ""),
        )
        sub_rx = re.compile(r"submission-\d{4}\.json")
        for sub in hex_dirs:
            sub_items = children(sess, sub["id"])
            if any(
                sub_rx.fullmatch(n)
                and it.get("mimeType") != "application/vnd.google-apps.folder"
                for n, it in sub_items.items()
            ):
                return True
        return False
    finally:
        if own:
            sess.close()
