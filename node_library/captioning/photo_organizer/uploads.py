import asyncio
import hashlib
import os
from pathlib import Path
import re
from secrets import compare_digest, token_hex
import shutil

from aiohttp import web
import folder_paths
from server import PromptServer

from .dinov3 import DinoTensorRT, LARGEST_ENGINE

UPLOADS = "photo-organizer-uploads"
UPLOAD_ID = re.compile(r"[a-f0-9]{32}")
CLEANUP_TOKEN = re.compile(r"[a-f0-9]{64}")
MARKER = ".cleanup-digest"
TOKEN_HEADER = "X-Photo-Organizer-Cleanup"


@PromptServer.instance.routes.get("/photo-organizer/engine-availability")
async def engine_availability(request):
    engine = request.query.get("engine")
    try:
        loader = DinoTensorRT(engine)
        if engine == LARGEST_ENGINE:
            available = loader.has_largest_candidate()
        else:
            path = loader.engine_path()
            available = path.is_file() and path.stat().st_size > 0
    except (OSError, RuntimeError, ValueError):
        available = False
    return web.json_response({"available": available})


def upload_root():
    root = Path(folder_paths.get_input_directory()).resolve() / UPLOADS
    if root.is_symlink():
        raise ValueError("The photo organizer upload folder cannot be a symbolic link.")
    return root


def resolve_source(value):
    source = Path(value).expanduser()
    if not source.is_absolute():
        source = Path(folder_paths.get_input_directory()) / source
    source = source.resolve()
    uploads = upload_root()
    if source.is_relative_to(uploads):
        parts = source.relative_to(uploads).parts
        if len(parts) == 2 and UPLOAD_ID.fullmatch(parts[0]) and parts[1] == "photos":
            batch = uploads / parts[0]
            if source.is_dir() and (batch / MARKER).is_file():
                return source, parts[0]
        raise ValueError("This upload is unavailable. Choose the local folder again.")

    allowed = [Path(folder_paths.get_input_directory()).resolve()]
    allowed.extend(
        Path(entry).expanduser().resolve()
        for entry in os.environ.get("PHOTO_ORGANIZER_ROOTS", "").split(os.pathsep)
        if entry.strip()
    )
    if not any(source.is_relative_to(root) for root in allowed):
        raise ValueError("Choose a folder inside the ComfyUI input directory or an allowed server root.")
    if not source.is_dir():
        raise ValueError("The selected server folder does not exist.")
    return source, None


@PromptServer.instance.routes.post("/photo-organizer/uploads")
async def create_upload(request):
    if request.headers.get("X-Photo-Organizer-Client") != "browser":
        return web.json_response({"error": "Use the browser's local folder picker."}, status=400)
    upload_id = token_hex(16)
    cleanup_token = token_hex(32)
    try:
        root = upload_root()
        root.mkdir(mode=0o700, exist_ok=True)
        path = root / upload_id
        path.mkdir(mode=0o700)
        (path / "photos").mkdir(mode=0o700)
        (path / MARKER).write_text(hashlib.sha256(cleanup_token.encode()).hexdigest(), encoding="ascii")
    except (OSError, ValueError):
        return web.json_response({"error": "Could not start a temporary upload."}, status=500)
    return web.json_response({"id": upload_id, "folder": f"{UPLOADS}/{upload_id}/photos", "cleanup_token": cleanup_token})


def upload_in_use(path, tasks):
    for task in tasks:
        for node in task[2].values():
            kind = node.get("class_type")
            inputs = node.get("inputs", {})
            if kind == "PhotoFolderOrganizer":
                folder = inputs.get("folder")
                if not isinstance(folder, str):
                    return True
                try:
                    source, _ = resolve_source(folder)
                except (OSError, ValueError):
                    continue
                if source.is_relative_to(path):
                    return True
            elif kind == "LoadImage":
                image = inputs.get("image")
                if isinstance(image, str) and image.startswith(f"{UPLOADS}/"):
                    source = (Path(folder_paths.get_input_directory()).resolve() / image).resolve()
                    if source.is_relative_to(path):
                        return True
    return False


@PromptServer.instance.routes.delete("/photo-organizer/uploads/{upload_id}")
async def delete_upload(request):
    upload_id = request.match_info["upload_id"]
    token = request.headers.get(TOKEN_HEADER, "")
    if not UPLOAD_ID.fullmatch(upload_id) or not CLEANUP_TOKEN.fullmatch(token):
        return web.json_response({"error": "Invalid upload or cleanup token."}, status=400)
    try:
        root = upload_root()
        path = root / upload_id
        queue = PromptServer.instance.prompt_queue
        with queue.mutex:
            if not path.exists() and not path.is_symlink():
                return web.Response(status=204)
            marker = path / MARKER
            photos = path / "photos"
            if (
                path.is_symlink()
                or not path.is_dir()
                or path.stat().st_dev != root.stat().st_dev
                or marker.is_symlink()
                or not marker.is_file()
                or photos.is_symlink()
                or not photos.is_dir()
                or {entry.name for entry in path.iterdir()} != {MARKER, "photos"}
            ):
                return web.json_response({"error": "This folder is outside the organizer's cleanup scope."}, status=403)
            if not compare_digest(marker.read_bytes(), hashlib.sha256(token.encode()).hexdigest().encode()):
                return web.json_response({"error": "This upload belongs to another selection."}, status=403)
            running, pending = queue.get_current_queue_volatile()
            if upload_in_use(path, running + pending):
                return web.json_response({"error": "A job is still using this upload."}, status=409)
            staged = root / (".delete-" + upload_id + "-" + token_hex(8))
            path.rename(staged)
        try:
            await asyncio.to_thread(shutil.rmtree, staged)
        except OSError:
            with queue.mutex:
                if staged.is_dir() and not path.exists() and not path.is_symlink():
                    staged.rename(path)
            raise
        return web.Response(status=204)
    except (OSError, ValueError):
        return web.json_response({"error": "The temporary upload could not be deleted."}, status=500)
