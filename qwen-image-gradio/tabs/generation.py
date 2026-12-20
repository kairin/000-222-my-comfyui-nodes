"""Shared controls for image generation, output folders and sequential batches."""

import math
import os
import random
from pathlib import Path

import gradio as gr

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
    return (
        os.getenv("QWEN_SHARE", "0") != "1"
        and os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
        in ("127.0.0.1", "localhost", "::1")
        and not os.getenv("COLAB_RELEASE_TAG")
    )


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
