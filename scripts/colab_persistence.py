"""Check mounted results against server-side Drive metadata, outside the FUSE cache."""

import hashlib
import os
import re
import time
from pathlib import Path

DRIVE = Path("/content/drive")
RESULTS = DRIVE / "MyDrive/Ideogram/Results"


def guard(run):
    if (
        not os.path.ismount(DRIVE)
        or not RESULTS.is_dir()
        or run.resolve().parent != RESULTS.resolve()
        or run.is_symlink()
    ):
        raise RuntimeError("BLOCKED use a mounted Ideogram/Results batch directory")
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
