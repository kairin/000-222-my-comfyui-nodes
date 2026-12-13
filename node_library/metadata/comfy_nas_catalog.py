"""Label Local and Synology roots in LoRA Manager's folder chooser."""
import json
import os
import folder_paths
from pathlib import Path

from aiohttp import web
from server import PromptServer

NAS_VIEW_ROOT = Path(os.environ.get("COMFY_NAS_VIEWS", str(Path(folder_paths.models_dir).parent / "nas-model-views")))
LOCAL_MODEL_ROOT = Path(folder_paths.models_dir)


@web.middleware
async def model_root_labels(request, handler):
    response = await handler(request)
    path = request.path.removeprefix("/api")
    if (request.method != "GET" or response.status != 200
            or not path.startswith("/lm/") or not path.endswith("/roots")):
        return response

    data = json.loads(response.body)
    for detail in data.get("root_details", []):
        root = Path(detail["path"])
        if root.is_relative_to(NAS_VIEW_ROOT):
            detail["label"] = "Synology NAS · " + str(root.relative_to(NAS_VIEW_ROOT))
        elif root.resolve().is_relative_to(LOCAL_MODEL_ROOT):
            detail["label"] = "Local · " + root.name
    return web.json_response(data)


PromptServer.instance.app.middlewares.append(model_root_labels)
NODE_CLASS_MAPPINGS = {}


def local_lora_folder(relative_path):
    """Use the names already present in Local's LoRA library."""
    replacements = {"Illustrious": "illustrious", "Pony": "pony", "SDXL 1.0": "sdxl"}
    family, separator, remainder = relative_path.partition("/")
    return replacements.get(family, family) + separator + remainder


async def configure_model_paths(app):
    """Apply the existing storage layout to LoRA Manager's path calculations."""
    import logging
    import sys
    from functools import wraps

    suffix = "ComfyUI-Lora-Manager.py.services.model_file_service"
    services = [
        module.ModelFileService
        for name, module in tuple(sys.modules.items())
        if name.endswith(suffix) and hasattr(module, "ModelFileService")
    ]
    if len(services) != 1:
        logging.warning("Synology NAS Auto-Organize integration could not find LoRA Manager.")
        return

    service = services[0]
    calculate_target = service._calculate_target_directory

    @wraps(calculate_target)
    async def target_in_storage_root(self, model, current_root, is_flat_structure):
        root = Path(current_root)
        source = Path(model["file_path"])
        nas_root = root / "NAS"
        if root.is_relative_to(NAS_VIEW_ROOT) and source.is_relative_to(nas_root):
            current_root = str(nas_root)
        target = await calculate_target(self, model, current_root, is_flat_structure)
        if target and self.model_type == "lora" and root.resolve() == LOCAL_MODEL_ROOT / "loras":
            relative = Path(target).relative_to(root).as_posix()
            if relative != ".":
                return str(root / local_lora_folder(relative))
        return target

    service._calculate_target_directory = target_in_storage_root
    logging.info("LoRA Manager Auto-Organize uses the Synology NAS root for NAS models.")


    download_module = sys.modules.get(service.__module__.rsplit(".", 1)[0] + ".download_manager")
    if download_module is None or not hasattr(download_module, "DownloadManager"):
        logging.warning("Local LoRA download folder integration could not find LoRA Manager's downloader.")
        return

    downloader = download_module.DownloadManager
    calculate_relative_path = downloader._calculate_relative_path

    @wraps(calculate_relative_path)
    def use_local_lora_folders(self, version_info, model_type="lora"):
        relative = calculate_relative_path(self, version_info, model_type)
        return local_lora_folder(relative) if model_type == "lora" else relative

    downloader._calculate_relative_path = use_local_lora_folders
    logging.info("LoRA Manager downloads reuse Local's existing LoRA family folders.")


PromptServer.instance.app.on_startup.append(configure_model_paths)
