"""Storage-first navigation over the LoRA Manager catalog."""

import logging
import re
import sys
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
import os
import folder_paths
from pathlib import Path

from aiohttp import web
from server import PromptServer

PAGES = {
    "loras": ("lora", "LoRA"),
    "checkpoints": ("checkpoint", "Checkpoint"),
    "embeddings": ("embedding", "Embedding"),
    "other": ("other", "Other Model"),
    "recipes": ("recipe", "Recipe"),
    "workflows": ("workflow", "Workflow"),
    "wildcards": ("wildcard", "Wildcard"),
}
ROOTS = ("Local", "NAS")
TYPE_NAMES = {
    "vae": "VAE", "text_encoder": "Text Encoder", "text_encoders": "Text Encoder",
    "upscale_model": "Upscaler", "upscale_models": "Upscaler",
    "controlnet": "ControlNet", "clip_vision": "CLIP Vision",
}
storage_selection = ContextVar("lm_storage_selection", default=None)
manager_package = None


def segment(value, fallback):
    return str(value or fallback).strip().replace("/", "∕").replace("\\", "∖") or fallback


def catalog_path(item, page):
    path = Path(item.get("file_path") or "")
    nas = (path.is_relative_to(os.environ.get("COMFY_NAS_VIEWS", str(Path(folder_paths.models_dir).parent / "nas-model-views")))
           or path.resolve().is_relative_to(os.environ.get("COMFY_NAS_ROOT", str(Path.home() / "NAS"))))
    _, kind = PAGES[page]
    if page == "checkpoints" and any(part in {"unet", "diffusion_models"} for part in path.parts):
        kind = "Diffusion Model"
    elif page == "other" and item.get("sub_type"):
        sub_type = str(item["sub_type"])
        kind = TYPE_NAMES.get(sub_type, sub_type.replace("_", " ").title())

    family = segment(item.get("base_model"), "Unknown family")
    folder_parts = [part for part in str(item.get("folder") or "").split("/") if part and part != "NAS"]
    aliases = {"SDXL 1.0": "sdxl", "Qwen 2.1": "qwen image 2.1"}
    family_aliases = {family.casefold(), aliases.get(family, family.casefold())}
    characteristic = next(
        (part for part in folder_parts if part.casefold() in family_aliases), None
    )
    # The established layout puts the characteristic immediately after the family.
    if characteristic is not None:
        after_family = folder_parts[folder_parts.index(characteristic) + 1:]
        characteristic = " / ".join(after_family) if after_family else None
    elif folder_parts and family.casefold().startswith("unknown"):
        characteristic = folder_parts[-1]
    if page == "other" and folder_parts[:1] == ["By Use"] and len(folder_parts) >= 3:
        characteristic = folder_parts[1]
        family = segment(folder_parts[2], family)
    tags = item.get("tags") or []
    if not characteristic and tags and manager_package is not None:
        settings = sys.modules[manager_package + ".services.settings_manager"].get_settings_manager()
        model_type = PAGES[page][0]
        if model_type in {"lora", "checkpoint", "embedding"}:
            characteristic = settings.resolve_priority_tag_for_model(tags, model_type)
    characteristic = segment(characteristic, "Uncategorized")
    characteristic = "Uncategorized" if characteristic.casefold() == "no tags" else characteristic
    characteristic = characteristic[:1].upper() + characteristic[1:]
    name = segment(item.get("model_name") or item.get("title") or item.get("name") or path.stem, "Unnamed")
    return ("NAS" if nas else "Local", kind, characteristic, family, name)


def filtered(items):
    selection = storage_selection.get()
    if selection is None:
        return items
    page, parts = selection
    return [item for item in items if catalog_path(item, page)[:len(parts)] == parts]


async def storage_tree(page):
    registry = sys.modules[manager_package + ".services.service_registry"].ServiceRegistry
    scanner = await getattr(registry, "get_" + PAGES[page][0] + "_scanner")()
    settings = sys.modules[manager_package + ".services.settings_manager"].get_settings_manager()
    items = (await scanner.get_cached_data()).raw_data if scanner else []
    if settings.get("show_only_sfw", False):
        levels = sys.modules[manager_package + ".utils.constants"].NSFW_LEVELS
        items = [item for item in items if (item.get("preview_nsfw_level") or 0) < levels.get("R", 4)]
    tree = {location: {} for location in ROOTS}
    paths = sorted((catalog_path(item, page) for item in items), key=lambda parts: tuple(p.casefold() for p in parts))
    for parts in paths:
        node = tree
        for part in parts:
            node = node.setdefault(part, {})
    return tree


@web.middleware
async def storage_catalog(request, handler):
    if request.method != "GET" or manager_package is None:
        return await handler(request)
    path = request.path.rstrip("/")
    if path == "/lm-storage-sidebar.js":
        return web.FileResponse(Path(__file__).with_suffix(".js"))
    match = re.fullmatch(r"/api/lm/([^/]+)(?:/([^/]+))?", path)
    if match and (page := match[1]) in PAGES:
        if match[2] == "unified-folder-tree" and request.query.get("storage_catalog") == "1":
            return web.json_response({"success": True, "tree": await storage_tree(page)})
        if match[2] == "list" or (page == "recipes" and match[2] is None):
            parts = tuple(request.query.get("folder", "").split("/"))
            if parts[0] == "Local" or (parts[0] == "NAS" and request.query.get("storage_catalog") == "1"):
                query = request.rel_url.query.copy()
                query.popall("folder", None)
                token = storage_selection.set((page, parts))
                try:
                    return await handler(request.clone(rel_url=request.rel_url.with_query(query)))
                finally:
                    storage_selection.reset(token)
    response = await handler(request)
    if (path.lstrip("/") in PAGES or path == "/loras/recipes") and response.status == 200 and response.content_type == "text/html":
        body = response.text
        if 'id="sidebarFolderTree"' in body:
            script = '<script type="module" src="/lm-storage-sidebar.js?v=1"></script>'
            return web.Response(text=body.replace("</title>", "</title>" + script, 1), content_type="text/html")
    return response


async def install_catalog(app):
    global manager_package
    matches = [name for name in sys.modules if name.endswith("ComfyUI-Lora-Manager.py.services.model_query")]
    if len(matches) != 1:
        logging.warning("Storage sidebar could not find LoRA Manager.")
        return
    manager_package = matches[0].rsplit(".", 2)[0]
    repo = sys.modules[matches[0]].ModelCacheRepository
    base = sys.modules[manager_package + ".services.base_model_service"].BaseModelService
    recipe = sys.modules[manager_package + ".services.recipe_scanner"].RecipeScanner

    def filter_results(method):
        @wraps(method)
        async def wrapped(self, *args, **kwargs):
            return filtered(await method(self, *args, **kwargs))
        return wrapped

    repo.fetch_sorted = filter_results(repo.fetch_sorted)
    base._fetch_with_usage_sort = filter_results(base._fetch_with_usage_sort)
    recipe_cache = recipe.get_cached_data

    @wraps(recipe_cache)
    async def filter_recipes(self, *args, **kwargs):
        cache = await recipe_cache(self, *args, **kwargs)
        if storage_selection.get() is None:
            return cache
        return replace(cache, raw_data=filtered(cache.raw_data), sorted_by_name=filtered(cache.sorted_by_name),
                       sorted_by_date=filtered(cache.sorted_by_date))

    recipe.get_cached_data = filter_recipes


PromptServer.instance.app.middlewares.append(storage_catalog)
PromptServer.instance.app.on_startup.append(install_catalog)
NODE_CLASS_MAPPINGS = {}
