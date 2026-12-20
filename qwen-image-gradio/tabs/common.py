"""Small helpers that every tab shares: file paths from Gradio values, images, and where model files are kept.

Model files: a tab asks `model_repo(repo_id)` (Hugging Face) or `small_model_path(folder, name)` (any other small
file) for a local path. If LAB_SMALL_MODELS_DIR is set (the Colab notebook sets it to a Google Drive folder), files
are kept there and found again in the next session, so they are downloaded once, but only up to LAB_DRIVE_MAX_GB
(default 1) per repo: bigger models go to Hugging Face's own cache (on Colab, the runtime's local disk), so the Drive
folder holds the small files only. Without LAB_SMALL_MODELS_DIR the Hugging Face cache is used for everything.
Downloads happen here, in the main process, never inside a GPU call.
"""
import os
import tempfile
import threading
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

_locks: dict[str, threading.Lock] = {}   # one per repo: a big download does not hold up another repo's
_locks_guard = threading.Lock()


def local_folders_allowed() -> bool:
    """Only a private loopback server may offer access to arbitrary local folders."""
    return (
        not os.getenv("SPACE_ID")
        and os.getenv("HOSTED") != "1"
        and os.getenv("QWEN_SHARE") != "1"
        and os.getenv("GRADIO_SERVER_NAME", "127.0.0.1") in ("127.0.0.1", "localhost", "::1")
    )


def _repo_lock(repo_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(repo_id, threading.Lock())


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


def drive_max_bytes() -> float:
    """The largest download (per repo, in bytes) kept in LAB_SMALL_MODELS_DIR: LAB_DRIVE_MAX_GB, default 1 GB."""
    try:
        return float(os.environ.get("LAB_DRIVE_MAX_GB", "1")) * 1e9
    except ValueError:
        return 1e9


def _fits_folder(folder: Path, repo_id: str, allow_patterns: list[str] | None, revision: str | None) -> bool:
    """Whether a repo's files go to the small-models folder: yes if they are already there, else only if the files
    asked for add up to at most drive_max_bytes() (read from the Hub's file list). If that cannot be read: no."""
    if folder.is_dir() and any(p.is_file() and not p.name.startswith(".") for p in folder.iterdir()):
        return True
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import filter_repo_objects

        info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
        sizes = {s.rfilename: s.size or 0 for s in info.siblings or []}
        total = sum(sizes[name] for name in filter_repo_objects(list(sizes), allow_patterns=allow_patterns))
    except Exception as e:   # noqa: BLE001 - offline, gated without a token, ...: keep it off the Drive folder
        print(f"[models] {repo_id}: size unknown ({type(e).__name__}), using the Hugging Face cache", flush=True)
        return False
    if total > drive_max_bytes():
        print(f"[models] {repo_id}: {total / 1e9:.1f} GB is over LAB_DRIVE_MAX_GB, using the Hugging Face cache",
              flush=True)
        return False
    return True


def model_repo(repo_id: str, allow_patterns: list[str] | None = None, keep_on_drive: bool = True,
               revision: str | None = None) -> str:
    """A local folder with the repo's files (downloaded once; gated repos read HF_TOKEN by themselves).

    With LAB_SMALL_MODELS_DIR: <dir>/hf/<owner>--<name> (hf checks the files there and fetches only what is missing),
    if the files fit LAB_DRIVE_MAX_GB. Without it, for bigger files, or with keep_on_drive=False: the Hugging Face
    cache, which on Colab is the runtime's local disk. revision: a commit to pin (for a third-party repo,
    so a later upload there cannot change what the lab loads).
    """
    from huggingface_hub import snapshot_download
    from tabs import live_console

    live_console.log(f"Model repository · {repo_id}")

    base = small_models_dir() if keep_on_drive else None
    with _repo_lock(repo_id):
        folder = base / "hf" / repo_id.replace("/", "--") if base is not None else None
        if folder is None or not _fits_folder(folder, repo_id, allow_patterns, revision):
            return snapshot_download(repo_id, allow_patterns=allow_patterns, revision=revision)
        return snapshot_download(repo_id, allow_patterns=allow_patterns, revision=revision, local_dir=folder)
