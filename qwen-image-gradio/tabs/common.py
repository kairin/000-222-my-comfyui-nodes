"""Small helpers that every tab shares: file paths from Gradio values, images, and where model files are kept.

Model files: a tab asks `model_repo(repo_id)` (Hugging Face) or `small_model_path(folder, name)` (any other small
file) for a local path. If LAB_SMALL_MODELS_DIR is set (the Colab notebook sets it to a Google Drive folder), files
are kept there and found again in the next session, so they are downloaded once. Otherwise Hugging Face's own cache
is used. Downloads happen here, in the main process, never inside a GPU call.
"""
import os
import tempfile
import threading
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

_lock = threading.Lock()


def path_of(item) -> str | None:
    """A Gradio value (a path, a (path, caption) pair or a file dict) as a file path."""
    if isinstance(item, (tuple, list)):
        item = item[0] if item else None
    if isinstance(item, dict):
        item = item.get("path") or item.get("name")
    return item


def open_rgb(item, what: str = "an image") -> Image.Image:
    """An input image, upright (EXIF rotation applied) and RGB. Raises a clear error if there is none."""
    path = path_of(item)
    if not path:
        raise gr.Error(f"Add {what} first.")
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def save_png(image: Image.Image, prefix: str = "lab_") -> str:
    """Save to a new temporary PNG (one file per call: no clashes between users) and return its path."""
    fd, path = tempfile.mkstemp(suffix=".png", prefix=prefix)
    os.close(fd)
    image.save(path)
    return path


def small_models_dir() -> Path | None:
    """LAB_SMALL_MODELS_DIR (for example a Drive folder), created if needed; None if it is not set."""
    value = os.environ.get("LAB_SMALL_MODELS_DIR")
    if not value:
        return None
    path = Path(value).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def small_model_path(folder: str, name: str) -> Path:
    """Where a small model file belongs: LAB_SMALL_MODELS_DIR/<folder>/<name>, else ./lab-models/<folder>/<name>."""
    base = small_models_dir() or Path.cwd() / "lab-models"
    (base / folder).mkdir(parents=True, exist_ok=True)
    return base / folder / name


def model_repo(repo_id: str, allow_patterns: list[str] | None = None) -> str:
    """A local folder with the repo's files (downloaded once; gated repos read HF_TOKEN by themselves).

    With LAB_SMALL_MODELS_DIR: <dir>/hf/<owner>--<name> (hf checks the files there and fetches only what is missing).
    Without it: the Hugging Face cache.
    """
    from huggingface_hub import snapshot_download

    base = small_models_dir()
    with _lock:
        if base is None:
            return snapshot_download(repo_id, allow_patterns=allow_patterns)
        return snapshot_download(repo_id, allow_patterns=allow_patterns,
                                 local_dir=base / "hf" / repo_id.replace("/", "--"))
