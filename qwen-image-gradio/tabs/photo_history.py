"""Immutable photo history for the mounted Colab Drive. Standalone apps opt in explicitly."""

import hashlib
import io
import json
import os
import re
import tempfile
import threading
from pathlib import Path

import gradio as gr
from gradio.utils import get_upload_folder
from PIL import Image

from tabs.common import path_of

_write_lock = threading.Lock()
_SHA = re.compile("[0-9a-f]{64}")
_NAME = re.compile("[a-z0-9][a-z0-9_.-]*")


def enabled():
    return bool(os.getenv("LAB_PHOTO_DIR"))


def _folder():
    base = Path(os.environ["LAB_PHOTO_DIR"])
    if not base.is_absolute() or base.resolve() != base:
        raise ValueError("Use an absolute, unlinked Photos folder")
    if base.is_relative_to("/content/drive") and not os.path.ismount("/content/drive"):
        raise OSError("Drive disconnected")
    return base


def json_bytes(data):
    return (
        json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        + "\n"
    ).encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _check(path):
    if path.is_symlink() or path.resolve() != path:
        raise ValueError("Linked history path")


def _write(path, data):
    """Publish a closed, checked file. A retry may reuse identical bytes, never replace different ones."""
    with _write_lock:
        _check(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError("History conflict")
            return
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            try:
                out.write(data)
                out.close()
                if tmp.read_bytes() != data:
                    raise OSError("Incomplete write")
                tmp.rename(path)
            finally:
                tmp.unlink(missing_ok=True)


def _bytes(value, roots):
    if isinstance(value, bytes):
        return value
    if isinstance(value, Image.Image):
        with io.BytesIO() as buf:
            value.save(buf, "PNG")
            return buf.getvalue()
    value_path = path_of(value)
    if not isinstance(value_path, (str, os.PathLike)):
        raise ValueError("Invalid photo path")
    path = Path(value_path).resolve(strict=True)
    for root in roots:
        root = root.resolve()
        if path.is_relative_to(root) and path.is_file():
            return path.read_bytes()
    raise ValueError("Photo path is outside the permitted folders")


def _original(base, source, roots=()):
    data = _bytes(source, roots)
    key = _digest(data)
    with Image.open(io.BytesIO(data)) as image:
        suffix = image.format.lower()
        image.verify()
    if not _NAME.fullmatch(suffix):
        raise ValueError("Invalid image type")
    _write(base / key / f"original.{suffix}", data)
    return key


def upload(value):
    """Use Gradio's validated file inputs, including each item of galleries and multi-file uploads."""
    if not enabled() or not value:
        return []
    try:
        base = _folder()
        keys = []
        upload_roots = (
            Path(get_upload_folder()),
            Path(tempfile.gettempdir()) / "vision_lab_workbench",
        )
        for item in value if isinstance(value, list) else [value]:
            if str(path_of(item)).lower().endswith(".zip"):
                continue  # dataset archives have their own importer
            keys.append(_original(base, item, upload_roots))
        return keys
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise gr.Error(
            "Photo not saved. Check the image, Drive mount, space and Photos folder before continuing."
        ) from exc


def _owner(base, key):
    """Keep an edit of a known result with its source. Don't guess between unrelated producers."""
    folder = base / "_sources" / key
    _check(folder)
    owners = set()
    for link in folder.glob("*.json"):
        _check(link)
        pointer = json.loads(link.read_bytes())
        owner, tool = pointer["photo"], pointer["tool"]
        if not (
            _SHA.fullmatch(owner)
            and _SHA.fullmatch(link.stem)
            and _NAME.fullmatch(tool)
        ):
            raise ValueError("Invalid photo reference")
        receipt = base / owner / "stages" / tool / link.stem / "stage.json"
        _check(receipt)
        if not receipt.is_file():
            continue  # a failed write may have left a link before the receipt
        raw = receipt.read_bytes()
        if _digest(raw) != link.stem or not any(
            info["sha256"] == key for info in json.loads(raw)["files"].values()
        ):
            raise ValueError("Invalid stage receipt")
        owners.add(owner)
    return owners.pop() if len(owners) == 1 else key


def record(tool, inputs, files, settings):
    """Save a completed stage under the first input's photo. Write stage.json last as its receipt."""
    if not enabled():
        return None
    try:
        if (
            not _NAME.fullmatch(tool)
            or not files
            or "stage.json" in files
            or not all(_NAME.fullmatch(n) for n in files)
        ):
            raise ValueError("Invalid tool or file")
        base = _folder()
        keys = upload(list(inputs))
        # Result paths originate in server callbacks, which can return saved files
        # from Outputs or temporary artifacts from the image and report helpers.
        result_roots = (
            Path(os.environ.get("QWEN_OUTPUT_DIR") or Path(__file__).parents[1] / "outputs"),
            Path(tempfile.gettempdir()),
            Path(get_upload_folder()),
        )
        data = {
            name: _bytes(value, result_roots)
            for name, value in files.items()
            if value is not None
        }
        if not data:
            raise ValueError("No results")
        # Text-to-image starts a new photo. The rendered image is its immutable baseline.
        photo = (
            _owner(base, keys[0])
            if keys
            else _original(base, next(iter(data.values())))
        )
        manifest = json_bytes(
            {
                "version": 1,
                "photo": photo,
                "tool": tool,
                "inputs": keys,
                "settings": settings,
                "files": {
                    name: {"sha256": _digest(blob), "bytes": len(blob)}
                    for name, blob in data.items()
                },
            }
        )
        revision = _digest(manifest)
        destination = base / photo / "stages" / tool / revision
        link = json_bytes({"photo": photo, "tool": tool, "revision": revision})
        for name, blob in data.items():
            _write(destination / name, blob)
        for key in set(keys[1:]) - {photo}:
            _write(base / key / "related" / f"{revision}.json", link)
        for name, blob in data.items():
            key = _digest(blob)
            if (
                key in keys
                or key == photo
                or not name.endswith((".png", ".jpg", ".jpeg"))
            ):
                continue
            sources = base / "_sources" / key
            # A later render (e.g. a blank mask) must not take over a pre-existing upload.
            if not sources.exists() and (base / key).is_dir():
                continue
            _write(sources / f"{revision}.json", link)
        _write(destination / "stage.json", manifest)
        return destination.relative_to(base)
    except (OSError, ValueError, TypeError, KeyError, SyntaxError) as exc:
        raise gr.Error(
            "Stage history incomplete. Check Drive space, connection and existing files. "
            "Keep this runtime open until you have saved the result."
        ) from exc
