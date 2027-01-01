"""Session-scoped photo tray: upload once and reuse upright staged images across tabs.

The tray keeps an in-memory, thread-safe OrderedDict of up to MAX_SESSIONS browser
sessions (max MAX_ASSETS items per session) with a monotonic revision counter.
Uploaded files are transposed according to EXIF orientation and saved as PNG copies
inside ``staging_dir()`` so every downstream tool receives upright, uniquely named
files compatible with ``photo_history``.

Not a tab: it has no TAB_ID, so app.py mounts it once above the tab bar via
``build_tray(send_targets)``.
"""

from __future__ import annotations

import hashlib
import io
import re
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path

import gradio as gr
import ui_style as ui
from PIL import Image, ImageOps

from tabs.common import path_of

MAX_SESSIONS = 64
MAX_ASSETS = 60

_store_lock = threading.Lock()
_sessions: OrderedDict[str, dict] = OrderedDict()
_SAFE_STEM = re.compile(r"[^a-zA-Z0-9._-]+")


def staging_dir() -> Path:
    """Return the staging directory for workbench and tray PNG files, creating it lazily."""
    path = Path(tempfile.gettempdir()) / "vision_lab_workbench"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_session(session_id: str | None = None) -> str:
    if session_id is not None and str(session_id).strip():
        return str(session_id)
    try:
        from gradio.context import LocalContext

        request = LocalContext.request.get(None)
        session_hash = getattr(request, "session_hash", None)
        if session_hash:
            return str(session_hash)
    except (ImportError, LookupError, AttributeError, RuntimeError):
        return "default"
    return "default"


def _get_session_locked(sid: str) -> dict:
    entry = _sessions.get(sid)
    if entry is None:
        entry = {"assets": [], "selected": None, "revision": 0}
        _sessions[sid] = entry
    _sessions.move_to_end(sid)
    while len(_sessions) > MAX_SESSIONS:
        _sessions.popitem(last=False)
    return entry


def _clean_prefix(prefix: str) -> str:
    cleaned = _SAFE_STEM.sub("_", str(prefix or "asset")).strip("._-")
    return cleaned[:24] or "asset"


def _write_png_bytes(
    image: Image.Image, kind: str
) -> tuple[Path, str, tuple[int, int]]:
    mode = "L" if kind == "mask" else "RGB"
    converted = image.convert(mode)
    buf = io.BytesIO()
    converted.save(buf, format="PNG")
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()[:12]
    filename = f"{_clean_prefix(kind)}_{digest}_{uuid.uuid4().hex[:8]}.png"
    target = staging_dir() / filename
    target.write_bytes(raw)
    return target, digest, converted.size


def save_staged_png(image: Image.Image, prefix: str = "wb") -> str:
    """Save a PIL image as a uniquely named PNG inside ``staging_dir()`` and return its path."""
    path, _, _ = _write_png_bytes(
        image, "mask" if prefix.startswith("mask") else prefix
    )
    return str(path)


def _append_asset_locked(entry: dict, asset: dict) -> None:
    assets: list[dict] = entry["assets"]
    assets.append(asset)
    if len(assets) > MAX_ASSETS:
        drop = len(assets) - MAX_ASSETS
        del assets[:drop]
        if entry["selected"] is not None:
            shifted = entry["selected"] - drop
            entry["selected"] = max(shifted, 0)
    entry["selected"] = len(assets) - 1
    entry["revision"] += 1


def _asset_copy(asset: dict | None) -> dict | None:
    return dict(asset) if asset is not None else None


_IMAGE_SUFFIXES = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
        ".gif",
        ".tif",
        ".tiff",
        ".heic",
        ".heif",
    }
)


def _looks_like_image_path(value: str) -> bool:
    stripped = value.strip()
    if not stripped or "\n" in stripped:
        return False
    return Path(stripped).suffix.lower() in _IMAGE_SUFFIXES


def _normalize_items(filepaths) -> list:
    if not filepaths:
        return []
    if isinstance(filepaths, (str, Path, dict)):
        return [filepaths]
    if isinstance(filepaths, tuple) and len(filepaths) == 2:
        first, second = filepaths
        if isinstance(first, (str, Path)) and (
            second is None
            or (isinstance(second, str) and not _looks_like_image_path(second))
        ):
            return [filepaths]
    if isinstance(filepaths, Iterable):
        return [item for item in filepaths if item is not None]
    return [filepaths]


def ingest_files(
    session_id: str | None,
    filepaths,
    kind: str = "photo",
) -> dict:
    """Open image files upright (EXIF-transposed), stage PNG copies, and append them to the tray.

    Args:
        session_id: Explicit session identifier, or None to resolve from Gradio's request context.
        filepaths: One filepath/Gradio item or an iterable of them.
        kind: Asset kind tag (e.g. ``"photo"``, ``"crop"``, ``"mask"``). ``"mask"`` keeps mode ``"L"``.

    Returns:
        Dict with keys ``added`` (list of asset dicts), ``count`` (total in tray),
        ``selected`` (selected asset dict or None), ``revision`` (int), and ``skipped`` (list[str]).
    """
    sid = _resolve_session(session_id)
    added: list[dict] = []
    skipped: list[str] = []
    mode = "L" if kind == "mask" else "RGB"
    for item in _normalize_items(filepaths):
        raw_path = path_of(item)
        if not raw_path:
            continue
        name = Path(str(raw_path)).name
        try:
            with Image.open(raw_path) as opened:
                upright = ImageOps.exif_transpose(opened).convert(mode)
            target, digest, size = _write_png_bytes(upright, kind)
        except Exception as exc:  # noqa: BLE001 - report unreadable item without dropping batch
            skipped.append(f"{name}: {type(exc).__name__}")
            continue
        asset = {
            "id": uuid.uuid4().hex[:12],
            "path": str(target),
            "name": name,
            "kind": kind,
            "size": size,
            "sha256": digest,
        }
        with _store_lock:
            entry = _get_session_locked(sid)
            _append_asset_locked(entry, asset)
        added.append(_asset_copy(asset))
    with _store_lock:
        entry = _get_session_locked(sid)
        sel_idx = entry["selected"]
        selected = (
            _asset_copy(entry["assets"][sel_idx])
            if sel_idx is not None and 0 <= sel_idx < len(entry["assets"])
            else None
        )
        return {
            "added": added,
            "count": len(entry["assets"]),
            "selected": selected,
            "revision": entry["revision"],
            "skipped": skipped,
        }


def add_pil_asset(
    session_id: str | None,
    image: Image.Image,
    name: str,
    kind: str = "crop",
) -> dict:
    """Save a PIL image as PNG in ``staging_dir()`` and append it to the session tray."""
    sid = _resolve_session(session_id)
    if image is None:
        raise gr.Error("Provide an image to save to the photo tray.")
    clean_name = Path(str(name or f"{kind}.png")).name or f"{kind}.png"
    target, digest, size = _write_png_bytes(image, kind)
    asset = {
        "id": uuid.uuid4().hex[:12],
        "path": str(target),
        "name": clean_name,
        "kind": kind,
        "size": size,
        "sha256": digest,
    }
    with _store_lock:
        entry = _get_session_locked(sid)
        _append_asset_locked(entry, asset)
    return _asset_copy(asset)


def select_asset(session_id: str | None, index: int | None) -> dict | None:
    """Select the asset at ``index`` for the given session and return a copy, or None if invalid."""
    sid = _resolve_session(session_id)
    if index is None:
        return None
    try:
        idx = int(index)
    except (TypeError, ValueError):
        return None
    with _store_lock:
        entry = _get_session_locked(sid)
        assets = entry["assets"]
        if not 0 <= idx < len(assets):
            return None
        entry["selected"] = idx
        entry["revision"] += 1
        return _asset_copy(assets[idx])


def remove_selected(session_id: str | None) -> dict | None:
    """Remove the currently selected asset from the session tray and return it, or None."""
    sid = _resolve_session(session_id)
    with _store_lock:
        entry = _get_session_locked(sid)
        assets = entry["assets"]
        idx = entry["selected"]
        if idx is None or not 0 <= idx < len(assets):
            return None
        removed = assets.pop(idx)
        entry["selected"] = min(idx, len(assets) - 1) if assets else None
        entry["revision"] += 1
        return _asset_copy(removed)


def clear_tray(session_id: str | None) -> int:
    """Remove all assets from the session tray and return how many were cleared."""
    sid = _resolve_session(session_id)
    with _store_lock:
        entry = _get_session_locked(sid)
        count = len(entry["assets"])
        entry["assets"].clear()
        entry["selected"] = None
        entry["revision"] += 1
        return count


def selected_asset(session_id: str | None) -> dict | None:
    """Return a copy of the currently selected asset dict for the session, or None."""
    sid = _resolve_session(session_id)
    with _store_lock:
        entry = _get_session_locked(sid)
        assets = entry["assets"]
        idx = entry["selected"]
        if idx is None or not 0 <= idx < len(assets):
            return None
        return _asset_copy(assets[idx])


def session_revision(session_id: str | None = None) -> int:
    """Return the monotonic revision counter for the session tray."""
    sid = _resolve_session(session_id)
    with _store_lock:
        entry = _get_session_locked(sid)
        return int(entry["revision"])


def gallery_items(session_id: str | None) -> list[tuple[str, str]]:
    """Return ``[(path, caption), ...]`` formatted for ``gr.Gallery``."""
    sid = _resolve_session(session_id)
    with _store_lock:
        entry = _get_session_locked(sid)
        return [
            (
                asset["path"],
                f"{asset['name']} · {asset['size'][0]}×{asset['size'][1]} · {asset['kind']}",
            )
            for asset in entry["assets"]
        ]


def status_text(session_id: str | None = None, *, extra: str = "") -> str:
    """Format a compact status note describing the session tray state."""
    sid = _resolve_session(session_id)
    with _store_lock:
        entry = _get_session_locked(sid)
        count = len(entry["assets"])
        idx = entry["selected"]
        selected = (
            entry["assets"][idx] if idx is not None and 0 <= idx < count else None
        )
    if count == 0:
        base = "Tray empty. Upload photos once to reuse them across tools."
    elif selected is None:
        base = f"{count} item{'s' if count != 1 else ''} in tray. Click a thumbnail to select."
    else:
        w, h = selected["size"]
        base = (
            f"{count} item{'s' if count != 1 else ''} · Selected: "
            f"{selected['name']} ({w}×{h}, {selected['kind']})"
        )
    return f"{base} · {extra}" if extra else base


def snapshot(session_id: str | None = None) -> tuple[list[tuple[str, str]], str]:
    """Return ``(gallery_items, status_text)`` for refreshing the tray UI."""
    return gallery_items(session_id), status_text(session_id)


def _handle_upload(files) -> tuple[list[tuple[str, str]], str]:
    result = ingest_files(None, files, kind="photo")
    extra = ""
    if result["skipped"]:
        extra = f"Skipped {len(result['skipped'])} unreadable file(s)"
    elif result["added"]:
        extra = f"Added {len(result['added'])}"
    return gallery_items(None), status_text(None, extra=extra)


def _handle_select(evt: gr.SelectData) -> str:
    selected = select_asset(None, getattr(evt, "index", None))
    if selected is None:
        return status_text(None, extra="Selection unchanged")
    return status_text(None)


def _handle_remove() -> tuple[list[tuple[str, str]], str]:
    removed = remove_selected(None)
    extra = f"Removed {removed['name']}" if removed else "Nothing selected"
    return gallery_items(None), status_text(None, extra=extra)


def _handle_clear() -> tuple[list[tuple[str, str]], str]:
    count = clear_tray(None)
    extra = (
        f"Cleared {count} item{'s' if count != 1 else ''}" if count else "Already empty"
    )
    return gallery_items(None), status_text(None, extra=extra)


def build_tray(send_targets: list[tuple[str, str]]) -> dict:
    """Build the collapsible global Photo Tray bar and wire its internal session actions.

    Args:
        send_targets: ``[(tab_id, label), ...]`` destinations for the generic target dropdown.

    Returns:
        Dict of Gradio components and refresh callback so ``app.py`` can wire cross-tab routing.
    """
    choices = [(label, tid) for tid, label in (send_targets or [])]
    default_target = choices[0][1] if choices else None

    with gr.Accordion(
        "Photo tray · upload once, use anywhere",
        open=False,
        elem_id="lab-photo-tray",
    ):
        ui.note(
            "Upload once → click a thumbnail → choose **Open in Prep & Mask** (crop/mask first), "
            "**Set Qwen Scene**, **Set Qwen Ref #2**, or **Set Ideogram Base**."
        )
        upload_in = gr.File(
            label="Upload photos",
            file_count="multiple",
            file_types=["image"],
            type="filepath",
            height=84,
        )
        gallery = gr.Gallery(
            label="Session tray",
            columns=8,
            height=130,
            object_fit="contain",
            allow_preview=False,
            interactive=False,
        )
        status = ui.note(status_text(None))
        with gr.Row():
            open_wb_btn = gr.Button(
                "Open in Prep & Mask", size="sm", variant="secondary"
            )
            send_qwen_scene_btn = gr.Button(
                "Set Qwen Scene", size="sm", variant="secondary"
            )
            send_qwen_second_btn = gr.Button(
                "Set Qwen Ref #2", size="sm", variant="secondary"
            )
            send_ideogram_btn = gr.Button(
                "Set Ideogram Base", size="sm", variant="secondary"
            )
            target_dd = gr.Dropdown(
                choices=choices,
                value=default_target,
                label=None,
                container=False,
                scale=2,
            )
            send_target_btn = gr.Button("Send to tool", size="sm", variant="secondary")
            remove_btn = gr.Button("Remove", size="sm", variant="secondary")
            clear_btn = gr.Button("Clear tray", size="sm", variant="secondary")

    upload_in.upload(
        _handle_upload,
        inputs=upload_in,
        outputs=[gallery, status],
        queue=False,
        api_visibility="private",
    )
    gallery.select(
        _handle_select,
        outputs=status,
        queue=False,
        api_visibility="private",
    )
    remove_btn.click(
        _handle_remove,
        outputs=[gallery, status],
        queue=False,
        api_visibility="private",
    )
    clear_btn.click(
        _handle_clear,
        outputs=[gallery, status],
        queue=False,
        api_visibility="private",
    )

    return {
        "upload_in": upload_in,
        "gallery": gallery,
        "status": status,
        "open_wb_btn": open_wb_btn,
        "send_qwen_scene_btn": send_qwen_scene_btn,
        "send_qwen_second_btn": send_qwen_second_btn,
        "send_ideogram_btn": send_ideogram_btn,
        "target_dd": target_dd,
        "send_target_btn": send_target_btn,
        "remove_btn": remove_btn,
        "clear_btn": clear_btn,
        "tray_refresh": snapshot,
    }
