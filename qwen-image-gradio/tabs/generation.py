"""Shared controls for image generation, output folders and sequential batches."""

import hashlib
import io
import math
import os
import random
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import gradio as gr
from gradio.context import LocalContext

from tabs.common import local_folders_allowed

RATIOS = [
    "1:1",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "16:9",
    "9:16",
    "5:4",
    "4:5",
    "21:9",
    "9:21",
]
SIZES = {"1K": 1024, "1.5K": 1536, "2K": 2048, "4K": 4096}
MAX_BATCH = 16


def dimensions(ratio, size):
    x, y = map(int, ratio.split(":"))
    edge = SIZES[size]
    return tuple(round(edge * n / max(x, y) / 32) * 32 for n in (x, y))


def number(label, value, minimum, maximum, step=1, info=None):
    reset = gr.Button("↺ Reset", size="sm", render=False)
    field = gr.Number(
        value=value,
        minimum=minimum,
        maximum=maximum,
        step=step,
        precision=0 if step >= 1 else 2,
        label=label,
        info=info,
        buttons=[reset],
        interactive=True,
        elem_classes=["gen-number"],
    )

    def reset_number():
        return value

    reset.click(
        reset_number,
        outputs=field,
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    return field


def frame_preview(width, height):
    if width == height == 0:
        return "<div class='frame-preview'>Frame follows the reference image</div>"
    if not width or not height:
        return "<div class='frame-preview'>Enter both dimensions for a preview</div>"
    w, h = int(width), int(height)
    divisor = math.gcd(w, h)
    orientation = "Square" if w == h else "Portrait" if h > w else "Landscape"
    scale = 112 / max(w, h)
    return (
        f'<div class="frame-preview"><div class="frame-stage" aria-hidden="true">'
        f'<div class="frame-outline" style="width:{w * scale:.2f}px;height:{h * scale:.2f}px"></div></div>'
        f"<div><strong>{w // divisor}:{h // divisor} · {orientation}</strong>"
        f"<div>{w} × {h} px</div><small>{w * h / 1e6:.2f} MP</small></div></div>"
    )


def size_controls(maximum, reference=False):
    with gr.Row():
        ratio = gr.Dropdown(RATIOS, value="1:1", label="Aspect ratio", interactive=True)
        size = gr.Radio(
            [k for k, v in SIZES.items() if v <= maximum],
            value="1K",
            label="Long edge",
            interactive=True,
        )
    with gr.Row():
        width = number("Width", 1024, 0 if reference else 256, maximum, 32)
        height = number("Height", 1024, 0 if reference else 256, maximum, 32)
    if reference:
        match_ref = gr.Button(
            "Match Image 1 size (0×0)", size="sm", variant="secondary"
        )
        match_ref.click(
            lambda: (0, 0),
            outputs=[width, height],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
    preview = gr.HTML(frame_preview(1024, 1024))
    apply = gr.Button("Custom dimensions · restore preset", visible=False, size="sm")

    def custom(w, h, aspect, edge):
        return gr.update(visible=(w, h) != dimensions(aspect, edge)), frame_preview(
            w, h
        )

    gr.on(
        [width.change, height.change],
        custom,
        [width, height, ratio, size],
        [apply, preview],
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    gr.on(
        [ratio.input, size.input, apply.click],
        dimensions,
        [ratio, size],
        [width, height],
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    hint = (
        "Set both to 0 to follow the reference. Outpaint follows the padded image."
        if reference
        else (
            "For edits the first input sets the shape. Large images need more memory."
        )
    )
    gr.Markdown("Use multiples of 32. " + hint)
    return width, height


def output_root():
    return Path(
        os.environ.get("QWEN_OUTPUT_DIR") or Path(__file__).parents[1] / "outputs"
    )


def home_enabled():
    return local_folders_allowed() and not os.getenv("COLAB_RELEASE_TAG") and not os.getenv("LAB_PHOTO_DIR")


def allowed_folder(root, folder):
    root = Path(root).expanduser().resolve()
    sub = Path((folder or "").strip()).expanduser()
    if ".." in sub.parts:
        raise gr.Error("Use the folder picker to navigate up.")
    path = (root / sub).resolve()
    if path.is_relative_to(root):
        return path
    home = Path.home().resolve()
    if (
        sub.is_absolute()
        and home_enabled()
        and path.is_relative_to(home)
        and not any(part.startswith(".") for part in path.relative_to(home).parts)
    ):
        return path
    raise gr.Error("Choose a visible location in Home or Outputs.")


def folder_choices(root):
    """Only immediate directories. Never scan the entire home tree."""
    try:
        return sorted(
            (
                item.name
                for item in root.iterdir()
                if not item.name.startswith(".")
                and not item.is_symlink()
                and item.is_dir()
            ),
            key=str.casefold,
        )
    except OSError as exc:
        raise gr.Error("This folder cannot be opened.") from exc


def destination():
    with gr.Row(elem_classes=["save-destination"]):
        folder = gr.Textbox(
            label="Save folder",
            placeholder="Optional subfolder in outputs",
            min_width=100,
            scale=1,
        )
        browse = gr.Button(
            "💾", scale=0, min_width=46, elem_classes=["save-picker"]
        )
    with gr.Group(visible=False) as panel:
        location = gr.Textbox(label="Current folder on the server", interactive=False)
        with gr.Row():
            home = gr.Button("⌂ Home", visible=home_enabled(), size="sm")
            outputs = gr.Button("Outputs", size="sm")
            up = gr.Button("↑ Up", size="sm")
        folders = gr.Radio(
            choices=[],
            label="Open a folder",
            interactive=True,
            elem_classes=["folder-list"],
        )
        with gr.Row():
            new_name = gr.Textbox(
                label="New folder name", placeholder="Optional", scale=3
            )
            create = gr.Button("Create folder", size="sm")
        with gr.Row():
            use = gr.Button("Use this folder", variant="primary", size="sm")
            cancel = gr.Button("Cancel", size="sm")

    def show(path):
        current = allowed_folder(output_root(), str(path))
        names = folder_choices(current)
        choices = [(f"📁 {name}", name) for name in names]
        boundary = (
            Path.home().resolve()
            if home_enabled() and current.is_relative_to(Path.home().resolve())
            else output_root().resolve()
        )
        return (
            gr.update(visible=True),
            str(current),
            gr.update(
                choices=choices,
                value=None,
                label="Open a folder" if choices else "No subfolders here",
            ),
            gr.update(interactive=current != boundary),
            "",
        )

    def browse_folders(current):
        try:
            path = allowed_folder(output_root(), current)
        except (gr.Error, OSError, RuntimeError):
            path = output_root()
        return show(path if path.is_dir() else output_root())

    def navigate(current, name):
        if not name or name.startswith(".") or Path(name).name != name:
            raise gr.Error("Select a folder from the list.")
        return show(Path(current) / name)

    def create_folder(current, name):
        name = (name or "").strip()
        if not name or name.startswith(".") or Path(name).name != name:
            raise gr.Error("Enter a single visible folder name.")
        return show(output_dir(output_root(), str(Path(current) / name)))

    def choose_folder(selected):
        return str(allowed_folder(output_root(), selected)), gr.update(visible=False)

    view = [panel, location, folders, up, new_name]
    opts = {"queue": False, "show_progress": "hidden", "api_visibility": "private"}
    browse.click(browse_folders, folder, view, **opts)
    home.click(lambda: show(Path.home()), None, view, **opts)
    outputs.click(lambda: show(output_root()), None, view, **opts)
    up.click(lambda path: show(Path(path).parent), location, view, **opts)
    folders.input(navigate, [location, folders], view, **opts)
    create.click(create_folder, [location, new_name], view, **opts)
    use.click(choose_folder, location, [folder, panel], **opts)
    cancel.click(lambda: gr.update(visible=False), outputs=panel, **opts)
    return folder


def output_dir(root, folder):
    try:
        target = allowed_folder(root, folder)
        target.mkdir(exist_ok=True, parents=True)
        if not os.access(target, os.W_OK):
            raise PermissionError
    except (OSError, ValueError, RuntimeError) as exc:
        raise gr.Error(
            "Cannot use this output folder. Check its name and permissions."
        ) from exc
    return target


def seeds(count, seed, randomize, maximum):
    if count is None or not 1 <= count <= MAX_BATCH or int(count) != count:
        raise gr.Error(f"Choose a batch size between 1 and {MAX_BATCH}.")
    start = random.randint(0, maximum) if randomize else int(seed)
    return [(start + index) % (maximum + 1) for index in range(int(count))]


def gallery():
    return gr.Gallery(
        label="Batch results · select an image to download",
        columns=4,
        height=260,
        object_fit="contain",
        interactive=False,
        format="png",
        buttons=["download", "download_all", "fullscreen"],
        visible=False,
    )


_SESSION_LOCK = Lock()
_SESSION_SELECTIONS: OrderedDict[object, dict] = OrderedDict()


def new_selection_state() -> dict:
    return {
        "items": [],
        "active_index": None,
        "locked": False,
        "downstream_approved": False,
        "cleared": False,
        "revision": 0,
    }


def _copy_selection_state(state) -> dict:
    if not isinstance(state, dict):
        return new_selection_state()
    raw_rev = state.get("revision", 0)
    revision = raw_rev if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) else 0
    return {
        "items": [
            dict(entry) if isinstance(entry, dict) else entry
            for entry in (state.get("items") or [])
        ],
        "active_index": state.get("active_index"),
        "locked": bool(state.get("locked", False)),
        "downstream_approved": bool(state.get("downstream_approved", False)),
        "cleared": bool(state.get("cleared", False)),
        "revision": revision,
    }


def sha256_of_item(item) -> str:
    if isinstance(item, (str, Path)):
        try:
            path = Path(item)
            if path.is_file():
                digest = hashlib.sha256()
                with path.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(65536), b""):
                        digest.update(chunk)
                return digest.hexdigest()
        except (OSError, ValueError):
            pass
    if hasattr(item, "save"):
        buf = io.BytesIO()
        item.save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()
    return hashlib.sha256(str(item).encode("utf-8")).hexdigest()


def selection_summary(state) -> str:
    if not isinstance(state, dict):
        return "No active selection"
    items = state.get("items") or []
    total = len(items)
    if total == 0:
        return "No active selection"
    active_index = state.get("active_index")
    if (
        not state.get("cleared", False)
        and isinstance(active_index, int)
        and not isinstance(active_index, bool)
        and 0 <= active_index < total
    ):
        item = items[active_index]
        seed = item.get("seed")
        seed_label = "unknown" if seed is None else seed
        digest = str(item.get("source_sha256") or "")
        storage_status = item.get("storage_status") or "saved"
        return (
            f"Active item {active_index + 1}/{total} · seed {seed_label} "
            f"· sha256 {digest[:12]} · storage: {storage_status}"
        )
    return (
        f"Selection cleared · downstream approval invalidated · "
        f"{total} item(s) kept in history"
    )


def record_stream_item(
    state, image, seed, *, storage_status="saved", source_sha256: str | None = None
) -> tuple[dict, object, str]:
    updated = _copy_selection_state(state)
    items = updated["items"]
    items.append(
        {
            "index": len(items),
            "image": image,
            "seed": seed,
            "source_sha256": (
                source_sha256 if source_sha256 is not None else sha256_of_item(image)
            ),
            "storage_status": storage_status,
        }
    )
    active_index = updated["active_index"]
    valid_locked = (
        updated["locked"]
        and not updated["cleared"]
        and isinstance(active_index, int)
        and not isinstance(active_index, bool)
        and 0 <= active_index < len(items) - 1
    )
    if valid_locked:
        active_image = items[active_index]["image"]
    elif updated["cleared"]:
        updated["active_index"] = None
        updated["locked"] = False
        updated["downstream_approved"] = False
        active_image = None
    else:
        updated["active_index"] = len(items) - 1
        updated["locked"] = False
        updated["downstream_approved"] = True
        updated["cleared"] = False
        active_image = image
    updated["revision"] += 1
    return updated, active_image, selection_summary(updated)


def select_item(state, index) -> tuple[dict, object, str]:
    updated = _copy_selection_state(state)
    items = updated["items"]
    if (
        isinstance(index, bool)
        or not isinstance(index, int)
        or not 0 <= index < len(items)
    ):
        raise gr.Error("Select a valid image from the batch.")
    updated["active_index"] = index
    updated["locked"] = True
    updated["downstream_approved"] = True
    updated["cleared"] = False
    updated["revision"] += 1
    return updated, items[index]["image"], selection_summary(updated)


def clear_selection(state) -> tuple[dict, None, str]:
    updated = _copy_selection_state(state)
    updated["active_index"] = None
    updated["locked"] = False
    updated["downstream_approved"] = False
    updated["cleared"] = True
    updated["revision"] += 1
    return updated, None, selection_summary(updated)


def resolve_selected_image(state, fallback=None):
    if isinstance(state, dict):
        items = state.get("items") or []
        active_index = state.get("active_index")
        if state.get("cleared", False) and items:
            raise gr.Error("Select an image first.")
        if (
            isinstance(active_index, int)
            and not isinstance(active_index, bool)
            and 0 <= active_index < len(items)
        ):
            if state.get("downstream_approved", True) is False:
                raise gr.Error("Select an image first.")
            return items[active_index]["image"]
        if items and active_index is None:
            raise gr.Error("Select an image first.")
    if fallback is None or fallback == []:
        raise gr.Error("Make an image first.")
    return fallback


def gallery_items(state) -> list[tuple[object, str]]:
    if not isinstance(state, dict):
        return []
    rows = []
    for item in state.get("items") or []:
        seed = item.get("seed")
        caption = (
            f"Seed {seed}"
            if seed is not None
            else f"Item {item.get('index', len(rows)) + 1}"
        )
        rows.append((item["image"], caption))
    return rows


def seed_from_caption(caption, fallback=None):
    if isinstance(caption, str) and caption.startswith("Seed "):
        raw = caption.removeprefix("Seed ").strip()
        try:
            return int(raw)
        except ValueError:
            pass
    return fallback


def session_key(scope: str) -> tuple[str, str] | None:
    request = LocalContext.request.get(None)
    session_hash = getattr(request, "session_hash", None)
    return (session_hash, scope) if session_hash else None


def _store_session_locked(key, state: dict) -> None:
    _SESSION_SELECTIONS[key] = _copy_selection_state(state)
    _SESSION_SELECTIONS.move_to_end(key)
    if len(_SESSION_SELECTIONS) > 256:
        _SESSION_SELECTIONS.popitem(last=False)


def _lookup_session_locked(key_or_scope) -> dict | None:
    live = _SESSION_SELECTIONS.get(key_or_scope)
    if live is None and isinstance(key_or_scope, str):
        scoped = session_key(key_or_scope)
        if scoped is not None:
            live = _SESSION_SELECTIONS.get(scoped)
    return live


def atomic_session_update(session_key_val, fallback_state, updater_fn):
    fallback = _copy_selection_state(fallback_state)
    if session_key_val is None:
        result = updater_fn(fallback)
        next_state = _copy_selection_state(result[0])
        next_state["revision"] = fallback["revision"] + 1
        return (next_state, *result[1:])

    with _SESSION_LOCK:
        latest = _SESSION_SELECTIONS.get(session_key_val)
        if latest is not None and latest["revision"] >= fallback["revision"]:
            current = _copy_selection_state(latest)
        else:
            current = fallback
        result = updater_fn(current)
        next_state = _copy_selection_state(result[0])
        next_state["revision"] = current["revision"] + 1
        _store_session_locked(session_key_val, next_state)
        return (next_state, *result[1:])


def atomic_record_stream_item(
    session_key_val, fallback_state, image, seed, *, storage_status="saved"
) -> tuple[dict, object, str]:
    digest = sha256_of_item(image)
    return atomic_session_update(
        session_key_val,
        fallback_state,
        lambda current: record_stream_item(
            current,
            image,
            seed,
            storage_status=storage_status,
            source_sha256=digest,
        ),
    )


def atomic_select_item(session_key_val, fallback_state, index) -> tuple[dict, object, str]:
    return atomic_session_update(
        session_key_val,
        fallback_state,
        lambda current: select_item(current, index),
    )


def atomic_clear_selection(session_key_val, fallback_state) -> tuple[dict, None, str]:
    return atomic_session_update(
        session_key_val,
        fallback_state,
        clear_selection,
    )


def atomic_reset_batch(session_key_val, fallback_state) -> dict:
    fallback = _copy_selection_state(fallback_state)
    fresh_empty = (
        fallback["revision"] == 0
        and not fallback["items"]
        and not fallback["cleared"]
    )
    if session_key_val is None:
        next_state = _copy_selection_state(fallback)
        next_state["cleared"] = False
        next_state["revision"] = fallback["revision"] + 1
        return next_state

    with _SESSION_LOCK:
        latest = _SESSION_SELECTIONS.get(session_key_val)
        if fresh_empty:
            base_rev = latest["revision"] if latest is not None else 0
            next_state = new_selection_state()
            next_state["revision"] = base_rev + 1
        else:
            if latest is not None and latest["revision"] >= fallback["revision"]:
                current = _copy_selection_state(latest)
            else:
                current = fallback
            next_state = _copy_selection_state(current)
            next_state["cleared"] = False
            next_state["revision"] = current["revision"] + 1
        _store_session_locked(session_key_val, next_state)
        return next_state


def publish_session_selection(key_or_scope, state) -> dict:
    copied = _copy_selection_state(state)
    key = session_key(key_or_scope) if isinstance(key_or_scope, str) else key_or_scope
    if key is None:
        return copied
    with _SESSION_LOCK:
        latest = _SESSION_SELECTIONS.get(key)
        if latest is not None and latest["revision"] > copied["revision"]:
            return _copy_selection_state(latest)
        _store_session_locked(key, copied)
    return copied


def latest_session_selection(key_or_scope, fallback_state) -> dict:
    base = _copy_selection_state(fallback_state)
    if key_or_scope is None:
        return base
    with _SESSION_LOCK:
        live = _lookup_session_locked(key_or_scope)
        if live is not None and live["revision"] >= base["revision"]:
            return _copy_selection_state(live)
    return base


def _items_prefix_match(prefix: list, full: list) -> bool:
    if not prefix or len(prefix) > len(full):
        return False
    return all(
        a.get("source_sha256") == b.get("source_sha256") and a.get("seed") == b.get("seed")
        for a, b in zip(prefix, full, strict=False)
    )


def merge_session_selection(key_or_scope, state) -> dict:
    base = _copy_selection_state(state)
    if key_or_scope is None:
        return base
    with _SESSION_LOCK:
        live = _lookup_session_locked(key_or_scope)
        if live is not None and live["revision"] >= base["revision"] and (
            base["revision"] > 0
            or (
                len(live["items"]) > len(base["items"])
                and _items_prefix_match(base["items"], live["items"])
            )
        ):
            return _copy_selection_state(live)
    return base
