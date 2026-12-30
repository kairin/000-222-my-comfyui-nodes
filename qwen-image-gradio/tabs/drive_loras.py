"""Read-only rclone access. Only the manifest is fetched during discovery."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from . import live_console

REMOTE = os.getenv("QWEN_DRIVE_LORAS_REMOTE", "gdrive:ComfyUI/colab-data/loras")
CACHE = Path.home() / ".cache" / "vision-lab" / "qwen-loras"
MANIFEST = "lora_manifest.json"


def enabled():
    if os.getenv("QWEN_LORA_GLOBS") or os.getenv("QWEN_LORA_MANIFEST"):
        return False
    return (
        os.getenv("QWEN_DRIVE_LORAS", "1" if (CACHE / MANIFEST).is_file() else "0")
        == "1"
    )


def _command(path):
    return [
        "rclone",
        "cat",
        f"{REMOTE}/{path}",
        "--retries",
        "1",
        "--low-level-retries",
        "5",
        "--contimeout",
        "10s",
        "--timeout",
        "45s",
    ]


def _catalog(data):
    import qwen_lora

    entries = json.loads(data)
    if not isinstance(entries, list):
        raise TypeError
    files = {}
    for entry in entries:
        name = entry["repo"].rstrip("/").split("/")[-1]
        path = f"{name}/{entry['path_in_repo']}"
        digest = entry["sha256"].lower()
        if (
            not path.endswith(".safetensors")
            or any(p in ("", ".", "..") for p in path.split("/"))
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or not isinstance(entry["size"], int)
            or entry["size"] <= 0
            or path in files
        ):
            raise ValueError
        files[path] = (digest, entry["size"])
    rows = qwen_lora._match_manifest(sorted(files), entries)
    if len(rows) != len(files):
        raise ValueError
    return {
        key: qwen_lora.LoraInfo(
            key,
            str(CACHE / (files[row.path][0] + ".safetensors")),
            row.repo,
            row.path,
            files[row.path][1],
        )
        for key, row in rows.items()
    }


def failure_reason(exc):
    if isinstance(exc, subprocess.CalledProcessError):
        error = (exc.stderr or b"").lower()
        if any(term in error for term in (b"rate limit", b"ratelimitexceeded", b"429")):
            return "Drive rate limit reached. Wait a minute before rescanning."
        if b"invalid_grant" in error or b"401" in error:
            return "Drive authorization failed."
        return "Drive request failed."
    if isinstance(exc, subprocess.TimeoutExpired):
        return "Drive request timed out."
    if isinstance(exc, OSError):
        return "Check rclone and local cache access."
    return "Invalid Drive manifest."


def discover():
    manifest = CACHE / MANIFEST
    try:
        data = subprocess.run(
            _command(MANIFEST),
            check=True,
            capture_output=True,
            timeout=20,
        ).stdout
        rows = _catalog(data)
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, manifest)
        return rows, "Google Drive"
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        AttributeError,
        TypeError,
    ) as exc:
        reason = failure_reason(exc)
        try:
            return _catalog(manifest.read_bytes()), f"Saved Drive catalog · {reason}"
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            return {}, f"Drive catalog unavailable · {reason}"


def cached(info):
    path = Path(info.path)
    return path.is_file() and path.stat().st_size == info.size


def _fetch(info, tmp):
    written = 0
    next_report = 0
    with subprocess.Popen(
        _command(info.remote), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    ) as proc:
        try:
            for chunk in iter(lambda: proc.stdout.read(1024 * 1024), b""):
                written += len(chunk)
                if written > info.size:
                    raise ValueError
                tmp.write(chunk)
                percent = written * 100 // info.size
                if percent >= next_report:
                    live_console.log(f"Drive · {info.name} · {percent}%")
                    next_report = percent + 10
            if proc.wait(timeout=30):
                raise ValueError
        finally:
            if proc.poll() is None:
                proc.kill()


def _valid(path, info):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == Path(info.path).stem


def local_path(info):
    if not info.remote:
        return info.path
    path = Path(info.path)
    try:
        if cached(info) and _valid(path, info):
            live_console.log(f"LoRA · {info.name} · verified local cache")
            return info.path
        live_console.log(
            f"Downloading LoRA · {info.name} · {info.size / 2**20:.1f} MiB"
        )
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            partial = Path(folder) / "download"
            with partial.open("wb") as tmp:
                _fetch(info, tmp)
            if partial.stat().st_size != info.size or not _valid(partial, info):
                raise ValueError
            partial.replace(path)
        live_console.log(f"LoRA · {info.name} · verified and cached")
        return info.path
    except (OSError, subprocess.SubprocessError, ValueError):
        import gradio as gr

        raise gr.Error(
            "Could not download or verify the selected LoRA. Check Drive access, rescan and retry."
        ) from None
