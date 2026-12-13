"""Publish completed catalog uploads and retire earlier managed copies."""
import asyncio
import json
import os
import re
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from threading import Lock

from urllib.parse import unquote

BATCH = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
LOCK = Lock()
ACTIVE_STAGES = set()


@contextmanager
def incoming_stage(root):
    with LOCK:
        tmp = tempfile.TemporaryDirectory(dir=root, prefix=".incoming-")
        stage = Path(tmp.name)
        ACTIVE_STAGES.add(stage)
    try:
        yield stage
    finally:
        with LOCK:
            ACTIVE_STAGES.discard(stage)
            tmp.cleanup()


def remove_retired(root, name):
    if not BATCH.fullmatch(name):
        raise ValueError("Invalid managed batch identifier.")
    path = root / name
    if path.is_symlink():
        raise ValueError("Unexpected link in managed uploads.")
    if path.exists():
        shutil.rmtree(path)


def write_state(root, current, retired):
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as handle:
        json.dump({"current": current, "retired": retired}, handle)
    os.replace(handle.name, root / ".batch-state.json")


def publish(root, staging, files):
    with LOCK:
        retired = []
        abandoned = []
        for path in root.iterdir():
            if path.is_symlink() or not path.is_dir():
                continue
            if BATCH.fullmatch(path.name):
                retired.append(path.name)
            elif re.fullmatch(r"\.incoming-[a-z0-9_]{8}", path.name) and path not in ACTIVE_STAGES and path != staging:
                abandoned.append(path)
        current = str(uuid.uuid4())
        target = root / current
        staging.rename(target)
        try:
            write_state(root, current, retired)
        except Exception:
            target.rename(staging)
            raise
        for name in retired:
            remove_retired(root, name)
        for path in abandoned:
            shutil.rmtree(path)
        write_state(root, current, [])
        return {"folder": f"seedream-catalog-imports/{current}", "files": files}


async def receive(request, root, extensions):
    if root.is_symlink():
        raise ValueError("Unexpected managed upload location.")
    root.mkdir(exist_ok=True)
    expected = int(request.headers.get("X-Catalog-File-Count", "0"))
    if expected < 1:
        raise ValueError("Missing upload file count.")
    parts = await request.multipart()
    files = []
    with incoming_stage(root) as stage:
        async for field in parts:
            # The client percent-encodes each relative path in the field name.
            name = unquote(field.name or "")
            path = PurePosixPath(name)
            if not field.filename or not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or path.suffix.lower() not in extensions:
                raise ValueError("Unsupported image or relative path in upload.")
            out = stage / path
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as handle:
                while chunk := await field.read_chunk(256 * 1024):
                    await asyncio.to_thread(handle.write, chunk)
            if not out.stat().st_size:
                raise ValueError(f"Empty upload: {name}")
            files.append(path.as_posix())
        if len(files) != expected:
            raise ValueError("The upload ended before all images arrived.")
        return await asyncio.to_thread(publish, root, stage, files)
