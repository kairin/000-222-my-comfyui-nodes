import asyncio
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path

import folder_paths
import numpy as np
import torch
from aiohttp import web
from nodes import SaveImage
from PIL import Image, ImageOps
from server import PromptServer

from .import_batches import receive


@PromptServer.instance.routes.post("/seedream-catalog/import")
async def replace_upload(request):
    try:
        result = await receive(request, INPUT / "seedream-catalog-imports", EXTENSIONS)
        return web.json_response(result)
    except (ValueError, FileExistsError, AssertionError) as error:
        return web.json_response({"error": str(error) or "Incomplete upload."}, status=400)


WEB_DIRECTORY = "./web"
INPUT = Path(folder_paths.get_input_directory()).resolve()
OUTPUT = Path(folder_paths.get_output_directory()).resolve()
ROOTS = [INPUT, OUTPUT, Path(os.environ.get("COMFY_NAS_ROOT", str(Path.home() / "NAS"))), Path.home() / "Pictures", Path.home() / "Downloads"]
Image.init()
EXTENSIONS = {ext for ext, fmt in Image.registered_extensions().items() if fmt in Image.OPEN}


def folder_path(value):
    if not value.strip():
        raise ValueError("Choose an image folder.")
    folder = (INPUT / value).resolve(strict=True)
    if not any(folder.is_relative_to(root) for root in ROOTS) or not folder.is_dir():
        raise ValueError("Choose a folder under one of the listed locations.")
    return folder


def photo_path(folder, name):
    path = (folder / name).resolve(strict=True)
    if not path.is_relative_to(folder) or not path.is_file() or path.suffix.lower() not in EXTENSIONS:
        raise ValueError("Invalid image path.")
    return path


def raise_error(error):
    raise error


def listing(folder):
    files = []
    for base, dirs, names in os.walk(folder, onerror=raise_error):
        dirs[:] = [d for d in dirs if not (Path(base) / d).is_symlink()]
        for name in names:
            path = Path(base) / name
            if path.suffix.lower() in EXTENSIONS and not path.is_symlink() and path.is_file():
                files.append(path.relative_to(folder).as_posix())
    return sorted(files, key=lambda name: (name.casefold(), name))


def thumbnail(path, size=(240, 180)):
    with Image.open(path) as image:
        image.thumbnail(size)
        stream = io.BytesIO()
        ImageOps.exif_transpose(image).convert("RGB").save(stream, "JPEG", quality=82)
        return stream.getvalue()


@PromptServer.instance.routes.get("/seedream-catalog/{action}")
async def catalog_request(request):
    try:
        action = request.match_info["action"]
        if action == "roots":
            return web.json_response([str(p) for p in ROOTS if p.is_dir()])
        folder = folder_path(request.query["folder"])
        if action == "folders":
            children = await asyncio.to_thread(lambda: sorted(p.name for p in folder.iterdir() if not p.is_symlink() and p.is_dir()))
            return web.json_response(children)
        if action == "images":
            return web.json_response(await asyncio.to_thread(listing, folder))
        if action in {"thumbnail", "crop-preview"}:
            data = await asyncio.to_thread(thumbnail, photo_path(folder, request.query["name"]), (1200, 1200) if action == "crop-preview" else (240, 180))
            return web.Response(body=data, content_type="image/jpeg")
        raise web.HTTPNotFound()
    except (OSError, ValueError, KeyError) as error:
        return web.json_response({"error": str(error)}, status=400)


class Catalog:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"folder": ("STRING", {"default": ""}), "selection": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("SEEDREAM_PATHS", "INT", "SEEDREAM_ROLES")
    RETURN_NAMES = ("selected_files", "count", "reference_roles")
    CATEGORY = "Seedream"
    FUNCTION = "selected"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def selected(self, folder, selection):
        root = folder_path(folder)
        saved = json.loads(selection or "{}")
        if saved.get("folder") != folder or not saved.get("files"):
            raise ValueError("Open the catalog and apply a selection before running.")
        files = [str(photo_path(root, name)) for name in dict.fromkeys(saved["files"])]
        fixed = [(str(photo_path(root, name)), role.strip()) for name, role in saved.get("roles", {}).items() if role.strip()]
        if len(fixed) > 9:
            raise ValueError("Choose at most nine shared reference images plus the current photo.")
        return files, len(files), (saved.get("sourceRole", "").strip(), fixed)


def load_rgb(path):
    with Image.open(path) as image:
        pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(pixels)[None, ...]


class ReferenceRoles:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"description": ("STRING", {"forceInput": True}),
                             "current_photo": ("IMAGE",), "current_path": ("STRING", {"forceInput": True}),
                             "assignments": ("SEEDREAM_ROLES",)}}

    RETURN_TYPES = ("STRING",) + ("IMAGE",) * 10
    RETURN_NAMES = ("prompt",) + tuple(f"image_{i}" for i in range(1, 11))
    CATEGORY = "Seedream"
    FUNCTION = "prepare"

    def prepare(self, description, current_photo, current_path, assignments):
        source_role, fixed = assignments
        roles = {current_path: [source_role] if source_role else []}
        images = [current_photo]
        for path, role in fixed:
            if path not in roles:
                images.append(load_rgb(path))
                roles[path] = []
            roles[path].append(role)
        if source_role or fixed:
            instructions = []
            for number, traits in enumerate(roles.values(), 1):
                purpose = ", ".join(dict.fromkeys(traits)) or "base photograph and composition"
                instructions.append(f"Image {number}: use for {purpose}.")
            description += "\n\nReference instructions (in attachment order):\n" + "\n".join(instructions)
            description += "\nWhen the description conflicts with a reference, follow the designated reference for its assigned features."
        return (description, *images, *([None] * (10 - len(images))))




class CatalogImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"files": ("SEEDREAM_PATHS",), "index": ("INT", {"forceInput": True})}}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "filename_prefix", "source_path")
    CATEGORY = "Seedream"
    FUNCTION = "load"

    def load(self, files, index):
        path = Path(files[index])
        stem = re.sub(r"[^\w.-]+", "_", path.stem)[:70]
        suffix = hashlib.sha256(os.fsencode(path)).hexdigest()[:10]
        return (load_rgb(path), f"Seedream/Folder Catalog/{stem}-{suffix}", str(path))


class CatalogSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"photo": ("IMAGE",), "filename_prefix": ("STRING", {"forceInput": True})},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    CATEGORY = "Seedream"
    FUNCTION = "save"

    def save(self, photo, filename_prefix, prompt=None, extra_pnginfo=None):
        result = SaveImage().save_images(photo, filename_prefix, prompt, extra_pnginfo)
        record = result["ui"]["images"][0]
        return (str(Path(record["subfolder"]) / record["filename"]),)


NODE_CLASS_MAPPINGS = {"SeedreamReferenceRoles": ReferenceRoles, "SeedreamFolderCatalog": Catalog, "SeedreamCatalogImage": CatalogImage, "SeedreamCatalogSave": CatalogSave}

from comfy_api.latest import io as comfy_io
from nodes import NODE_CLASS_MAPPINGS as installed_nodes


class SeedreamLlamaChat(comfy_io.ComfyNode):
    @classmethod
    def define_schema(cls):
        router_schema = installed_nodes["LlamaCppChat"].define_schema()
        model_input = next(field for field in router_schema.inputs if field.id == "model")
        return comfy_io.Schema(
            node_id="SeedreamLlamaChat", display_name="Seedream llama.cpp Chat",
            category="Seedream", not_idempotent=True,
            inputs=[
                model_input,
                comfy_io.Image.Input("image", optional=True),
                comfy_io.String.Input("reference_role", force_input=True, optional=True),
                comfy_io.String.Input("prompt", multiline=True, default="Write one photographic generation prompt for this reference. Describe the visible subject, setting, composition, lighting, and colors. Return only the prompt."),
                comfy_io.String.Input("instructions", multiline=True, default="Describe visible details accurately. Write a concise prompt for Seedream to generate a photograph."),
                comfy_io.Int.Input("max_tokens", default=512, min=1, max=8192),
                comfy_io.Float.Input("temperature", default=0.4, min=0, max=2, step=0.05),
            ],
            outputs=[comfy_io.String.Output("response"), comfy_io.String.Output("timing")],
        )

    @classmethod
    def execute(cls, model, prompt, instructions, max_tokens, temperature, image=None, reference_role=None):
        if reference_role:
            prompt += "\nFocus on the following reference features: " + reference_role
        return installed_nodes["LlamaCppChat"].execute(
            model=model, prompt=prompt, instructions=instructions, max_tokens=max_tokens,
            temperature=temperature, image=image,
        )


NODE_CLASS_MAPPINGS["SeedreamLlamaChat"] = SeedreamLlamaChat


def cropped_reference(path, box):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original)
        if box is not None:
            if not isinstance(box, list) or len(box) != 4 or not all(
                isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in box
            ):
                raise ValueError(f"Invalid crop for {path.name}.")
            w, h = image.size
            left, top, right, bottom = box
            if left >= right or top >= bottom:
                raise ValueError(f"Empty crop for {path.name}.")
            image = image.crop((math.floor(left*w), math.floor(top*h), math.ceil(right*w), math.ceil(bottom*h)))
        w, h = image.size
        if min(w, h) <= 14 or w*h > 36_000_000 or max(w, h) > 16*min(w, h):
            raise ValueError(f"{path.name}: choose a crop with sides over 14 px, at most 36 MP and aspect ratio within 16:1.")
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        return torch.from_numpy(pixels)[None, ...]


class CroppedCatalog(Catalog):
    RETURN_TYPES = ("IMAGE", "STRING", "SEEDREAM_REFERENCE_PLAN", "INT")
    RETURN_NAMES = ("cropped_images", "caption_focus", "reference_plan", "generation_count")
    OUTPUT_IS_LIST = (True, True, False, False)

    def selected(self, folder, selection):
        saved = json.loads(selection or "{}")
        root = folder_path(folder)
        names = list(dict.fromkeys(saved.get("files", [])))
        if saved.get("folder") != folder or not 1 <= len(names) <= 10:
            raise ValueError("Open the catalog and select one to ten reference photos.")
        roles = saved.get("roles", {})
        crops = saved.get("crops", {})
        separate = saved.get("mode") == "per_photo"
        records, images, focus = [], [], []
        for name in names:
            path = photo_path(root, name)
            role = roles.get(name, "").strip()
            records.append((str(path), role))
            images.append(cropped_reference(path, crops.get(name)))
            focus.append(role or "visible details and composition")
        sources = [i for i, (_, role) in enumerate(records) if not role] if separate else [0]
        if separate and not sources:
            raise ValueError("For per-photo generation, leave at least one selected photo without a shared role.")
        return images, focus, (records, sources, separate), len(sources)


class ApplyCaptionedReferences:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "descriptions": ("STRING", {"forceInput": True}),
                             "plan": ("SEEDREAM_REFERENCE_PLAN",), "index": ("INT", {"forceInput": True}),
                             "instruction": ("STRING", {"default": "Generate a photograph using the assigned references.", "multiline": True})}}

    INPUT_IS_LIST = True
    RETURN_TYPES = ("STRING",) + ("IMAGE",)*10 + ("STRING",)
    RETURN_NAMES = ("prompt",) + tuple(f"image_{n}" for n in range(1,11)) + ("filename_prefix",)
    CATEGORY = "Seedream"
    FUNCTION = "prepare"

    def prepare(self, images, descriptions, plan, index, instruction):
        records, sources, separate = plan[0]
        if not 1 <= len(records) <= 10 or len(images) != len(records) or len(descriptions) != len(records):
            raise ValueError("Each selected reference needs one cropped image and one Llama description.")
        first = sources[index[0]]
        order = [first] + [i for i, (_, role) in enumerate(records) if i != first and (not separate or role)]
        lines = [instruction[0], "Use the following references in attachment order."]
        for number, i in enumerate(order, 1):
            role = records[i][1] or "base photograph and composition"
            if not descriptions[i].strip():
                raise ValueError(f"Missing Llama caption for {Path(records[i][0]).name}.")
            lines.append(f"Image {number} — {role}. Description of the supplied crop: {descriptions[i].strip()}")
        lines.append("Use each reference for its assigned features; prioritize that reference when descriptions conflict.")
        path = Path(records[first][0])
        stem = re.sub(r"[^\w.-]+", "_", path.stem)[:70]
        suffix = hashlib.sha256(os.fsencode(path)).hexdigest()[:10]
        return ("\n".join(lines), *(images[i] for i in order), *([None]*(10-len(order))), f"Seedream/Folder Catalog/{stem}-{suffix}")


NODE_CLASS_MAPPINGS.update({"SeedreamCroppedCatalog": CroppedCatalog, "SeedreamApplyCaptionedReferences": ApplyCaptionedReferences})


class ConfirmedCatalog(Catalog):
    RETURN_TYPES = ("SEEDREAM_SELECTION",)
    RETURN_NAMES = ("selected_images",)

    def selected(self, folder, selection):
        data = json.loads(selection or "{}")
        files = data.get("files", [])
        if data.get("folder") != folder or not 1 <= len(files) <= 10 or len(set(files)) != len(files):
            raise ValueError("Choose one to ten photos and click Use selected images.")
        return (data,)


class ThumbnailRoles(CroppedCatalog):
    RETURN_TYPES = CroppedCatalog.RETURN_TYPES + ("SEEDREAM_CONFIRMED_BOXES", "SEEDREAM_ROLE_DATA")
    RETURN_NAMES = CroppedCatalog.RETURN_NAMES + ("confirmed_boxes", "role_data")
    OUTPUT_IS_LIST = CroppedCatalog.OUTPUT_IS_LIST + (False, False)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"selected_images": ("SEEDREAM_SELECTION",),
                             "assignments": ("STRING", {"default": "{}"})}}

    def selected(self, selected_images, assignments):
        settings = json.loads(assignments or "{}")
        if settings.get("folder") != selected_images["folder"]:
            settings = {}
        confirmed = {}
        role_data = []
        photo_roles = character_roles(selected_images, settings, confirmed, role_data)
        plan = dict(selected_images, files=list(photo_roles), roles=photo_roles, mode=settings.get("mode", "combined"))
        return (*super().selected(plan["folder"], json.dumps(plan)), [confirmed.get(name, []) for name in photo_roles], role_data)


NODE_CLASS_MAPPINGS.update({"SeedreamConfirmedCatalog": ConfirmedCatalog, "SeedreamThumbnailRoles": ThumbnailRoles})

from .character_review import CaptionReview, ReviewedCaptions, character_roles
NODE_CLASS_MAPPINGS.update({"SeedreamCaptionReview": CaptionReview, "SeedreamReviewedCaptions": ReviewedCaptions})

from .person_detectors import DETECTOR_NODES
NODE_CLASS_MAPPINGS.update(DETECTOR_NODES)

from .body_pose import BodyPoseReferences
NODE_CLASS_MAPPINGS["SeedreamBodyPoseReferences"] = BodyPoseReferences

from .consolidation import Consolidate, FinalRequest, Approved
NODE_CLASS_MAPPINGS.update({"SeedreamConsolidate": Consolidate, "SeedreamFinalRequest": FinalRequest, "SeedreamApprovedRequests": Approved})

from .role_captions import CaptionSlots, RoleChat, CollectCaptions
NODE_CLASS_MAPPINGS.update({"SeedreamCaptionSlots":CaptionSlots,"SeedreamRoleChat":RoleChat,"SeedreamCollectCaptions":CollectCaptions})

from .studies_photos import StudiesPhotos
NODE_CLASS_MAPPINGS["SeedreamStudiesPhotos"] = StudiesPhotos

from .studies_caption import StudiesCaption
NODE_CLASS_MAPPINGS["SeedreamStudiesCaption"] = StudiesCaption

from .studies_stages import StudiesStageControls
NODE_CLASS_MAPPINGS["SeedreamStudiesStageControls"] = StudiesStageControls

from .studies_models import StudiesModels, StudiesRefiner
NODE_CLASS_MAPPINGS.update({"SeedreamStudiesModels": StudiesModels, "SeedreamStudiesRefiner": StudiesRefiner})

from .studies_auto import StudiesAssemble, StudiesRunControls
NODE_CLASS_MAPPINGS.update({"SeedreamStudiesAssemble": StudiesAssemble, "SeedreamStudiesRunControls": StudiesRunControls})

from .edit_tracks import SeedreamCompositeEditTracks, SeedreamEditTracks
NODE_CLASS_MAPPINGS.update({
    "SeedreamEditTracks": SeedreamEditTracks,
    "SeedreamCompositeEditTracks": SeedreamCompositeEditTracks,
})

from .provider import NODE_CLASS_MAPPINGS as PROVIDER_NODES
from .provider import NODE_DISPLAY_NAME_MAPPINGS as PROVIDER_NAMES

NODE_CLASS_MAPPINGS.update(PROVIDER_NODES)
NODE_DISPLAY_NAME_MAPPINGS = PROVIDER_NAMES
