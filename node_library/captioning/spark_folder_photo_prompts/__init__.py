"""Create image-generation prompt sidecars from a folder of photos."""

from collections import Counter
import asyncio
import base64
from io import BytesIO
import json
import os
import sys
from pathlib import Path
import re
from secrets import randbits, token_hex
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from aiohttp import web

import numpy as np
from PIL import Image, ImageOps
import torch

import comfy.model_management
import comfy.utils
import folder_paths
from server import PromptServer

from .caption_evidence import CaptionEvidenceSession, SparkCaptionEvidence
from .caption_models import (
    CaptionVisionSessions,
    FlorenceCaptionModel,
    SparkCaptionVisionLoader,
    SparkFirstCaptionVisionLoader,
    SparkPromptEnhancerLoader,
    SparkWriteEditPrompt,
)
from .caption_presets import (
    PRESETS, RESERVED_PLACEHOLDERS, add_caption_context, make_instruction, photo_placeholder_names,
    read_placeholder_values, select_template, template_placeholders,
)
from .caption_review import (
    CAPTION_WRITE_LOCK, RUN_ID, StaleCaptionError, apply_review_edit, read_review,
    replacement_text, selected_parts, write_review,
)

from .theme_organizer import organize_images

LOCAL_UPLOADS = "spark-caption-local"
LOCAL_UPLOAD_ID = re.compile(r"[a-f0-9]{32}")
CAPTION_RESULTS = "spark-caption-results"
NAS_CLIENT = Path(os.environ.get("COMFY_NAS_CLIENT", str(Path.home() / "NAS-client")))
NAS_SPARK = Path(os.environ.get("COMFY_NAS_ROOT", str(Path.home() / "NAS")))
PHOTO_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif",
}
DEFAULT_INSTRUCTION = (
    "Write one concise image-generation prompt based on this photo. Describe the visible "
    "subject, pose or arrangement, clothing if relevant, setting, composition, "
    "lighting, colors, and textures. Return only the prompt as one natural-language paragraph."
)


def resolve_folder(value):
    if not value.strip():
        raise ValueError("Enter a folder path on the Spark or NAS.")
    path = Path(value.strip()).expanduser()
    if path.is_relative_to(NAS_CLIENT) and not NAS_CLIENT.exists():
        path = NAS_SPARK / path.relative_to(NAS_CLIENT)
    elif not path.is_absolute():
        path = Path(folder_paths.get_input_directory()) / path
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise NotADirectoryError(path)
    return path


def find_photos(folder, recursive):
    errors = []
    paths = []
    for directory, subdirs, filenames in os.walk(folder, onerror=errors.append):
        if not recursive:
            subdirs.clear()
        current = Path(directory)
        paths.extend(current / name for name in filenames if Path(name).suffix.lower() in PHOTO_EXTENSIONS)
    return sorted(paths, key=lambda path: (str(path).casefold(), str(path))), errors


def caption_paths(paths, extension):
    key = lambda path: (path.parent, path.stem.casefold())
    count = Counter(map(key, paths))
    targets = {path: path.with_suffix(extension) for path in paths if count[key(path)] == 1}
    used = {(path.parent, path.name.casefold()) for path in targets.values()}
    for path in paths:
        if path in targets:
            continue
        target = path.with_name(path.name + extension)
        index = 2
        while (target.parent, target.name.casefold()) in used:
            target = path.with_name(f"{path.name}.{index}{extension}")
            index += 1
        targets[path] = target
        used.add((target.parent, target.name.casefold()))
    return targets


def read_image(path):
    opener = Image.open
    ultralytics = sys.modules.get("ultralytics.utils.patches")
    if opener is getattr(ultralytics, "image_open", None):
        # Its fallback tries installing a HEIF decoder on any image error.
        opener = ultralytics._image_open
    with opener(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((768, 768), Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).unsqueeze(0)


def save_caption(path, caption, overwrite):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", prefix=".caption-", dir=path.parent, delete=False
    ) as output:
        temp = Path(output.name)
        try:
            output.write(caption + "\n")
            output.close()
            if overwrite:
                if path.is_symlink():
                    return False
                os.replace(temp, path)
            else:
                try:
                    os.link(temp, path)
                except FileExistsError:
                    return False
            return True
        finally:
            temp.unlink(missing_ok=True)


def contains_trigger(text, trigger):
    return re.search(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", text) is not None


def parse_vision_json(text):
    caption = text.strip()
    if caption.startswith("```") and caption.endswith("```") and "\n" in caption:
        caption = caption.split("\n", 1)[1][:-3].strip()
    return json.loads(caption)


REPEATED_CAPTION_PHRASE = re.compile(
    r"\b(?P<phrase>[\w'-]+(?: +[\w'-]+){0,7}?)(?:[ ,;]+(?P=phrase)){2,}\b",
    re.IGNORECASE,
)


def format_caption(text, structured, trigger_word, *, tag_list=False):
    caption = text.strip()
    if not caption:
        raise ValueError("The vision model returned an empty prompt.")
    trigger = trigger_word.strip()
    if not structured:
        caption = REPEATED_CAPTION_PHRASE.sub(r"\g<phrase>", " ".join(caption.split()))
        if tag_list:
            tags = {}
            for item in caption.split(","):
                tag = item.strip()
                if tag:
                    tags.setdefault(tag.casefold(), tag)
            caption = ", ".join(tags.values())
        if not caption:
            raise ValueError("The vision model returned no usable caption.")
        if trigger and not contains_trigger(caption, trigger):
            caption = f"{trigger}, {caption}"
        return caption
    data = parse_vision_json(caption)
    if not isinstance(data, dict):
        raise ValueError("Ideogram caption must be a JSON object.")
    composition = data.get("compositional_deconstruction", data)
    if not isinstance(composition, dict) or not isinstance(composition.get("elements"), list):
        raise ValueError("Ideogram caption must include an elements array.")
    description = data.get("high_level_description")
    if not isinstance(description, str):
        raise ValueError("Ideogram caption must include a high-level description.")
    descriptions = [description]
    for element in composition["elements"]:
        box = element.get("bbox") if isinstance(element, dict) else None
        if (
            not isinstance(box, list) or len(box) != 4
            or any(type(value) not in (int, float) for value in box)
            or not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000)
        ):
            raise ValueError("Ideogram caption contains an invalid 0–1000 bounding box.")
        descriptions.append(str(element.get("desc", "")))
    if trigger and not any(contains_trigger(description, trigger) for description in descriptions):
        data["high_level_description"] = f"{trigger}, {description}"
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)


def make_thumbnail(image):
    pixels = (image[0].numpy() * 255).round().astype(np.uint8)
    thumbnail = Image.fromarray(pixels)
    thumbnail.thumbnail((400, 400), Image.Resampling.LANCZOS)
    with BytesIO() as buffer:
        thumbnail.save(buffer, format="JPEG", quality=80)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def is_local_upload(root):
    upload_dir = Path(folder_paths.get_input_directory()).resolve() / LOCAL_UPLOADS
    return root.parent == upload_dir and LOCAL_UPLOAD_ID.fullmatch(root.name) is not None


def local_upload_root():
    root = Path(folder_paths.get_input_directory()).resolve() / LOCAL_UPLOADS
    if root.is_symlink():
        raise ValueError("The local upload location is unavailable.")
    return root


@PromptServer.instance.routes.get("/spark/caption-uploads")
async def list_caption_uploads(_request):
    def list_uploads():
        root = local_upload_root()
        folders = []
        for item in root.iterdir() if root.is_dir() else ():
            if not LOCAL_UPLOAD_ID.fullmatch(item.name) or item.is_symlink() or not item.is_dir():
                continue
            photos, _ = find_photos(item, True)
            folders.append({
                "id": item.name, "path": str(item), "photos": len(photos),
                "sample": photos[0].name if photos else "", "modified": item.stat().st_mtime,
            })
        return sorted(folders, key=lambda folder: -folder["modified"])

    try:
        return web.json_response({"folders": await asyncio.to_thread(list_uploads)})
    except (OSError, ValueError):
        return web.json_response({"error": "The local upload location could not be read."}, status=500)


def upload_in_use(path, tasks):
    for task in tasks:
        for node in task[2].values():
            inputs = node.get("inputs", {})
            if node.get("class_type") in {"SparkFolderPhotoPrompts", "SparkFolderThemeOrganizer"}:
                folder = inputs.get("folder")
                if not isinstance(folder, str):
                    return True
                try:
                    used = resolve_folder(folder)
                except (OSError, ValueError):
                    continue
                if used.is_relative_to(path) or path.is_relative_to(used):
                    return True
            elif node.get("class_type") == "SparkCaptionPartRewrite":
                run_id = inputs.get("run_id")
                if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
                    return True
                try:
                    request = json.loads(inputs["request_json"])
                    result = Path(folder_paths.get_temp_directory()) / CAPTION_RESULTS / run_id
                    *_, used = read_review(result, request["revision"])
                except (OSError, ValueError, TypeError, KeyError):
                    return True
                if used.is_relative_to(path) or path.is_relative_to(used):
                    return True
            elif node.get("class_type") == "LoadImage":
                image = inputs.get("image")
                if isinstance(image, str) and (LOCAL_UPLOADS + "/") in image:
                    used = (Path(folder_paths.get_input_directory()).resolve() / image).resolve()
                    if used.is_relative_to(path):
                        return True
    return False


@PromptServer.instance.routes.delete("/spark/caption-uploads/{upload_id}")
async def delete_caption_upload(request):
    upload_id = request.match_info["upload_id"]
    if not LOCAL_UPLOAD_ID.fullmatch(upload_id):
        return web.json_response({"error": "Invalid uploaded folder."}, status=400)
    theme_only = request.query.get("scope") == "local-theme"
    try:
        root = local_upload_root()
        path = root / upload_id
        queue = PromptServer.instance.prompt_queue
        with queue.mutex:
            if theme_only and not path.exists() and not path.is_symlink():
                return web.json_response({"deleted": upload_id})
            if path.is_symlink() or not path.is_dir() or path.stat().st_dev != root.stat().st_dev:
                return web.json_response({"error": "Uploaded folder was not found."}, status=404)
            if theme_only:
                theme = path / "local-theme"
                if theme.is_symlink() or not theme.is_dir() or any(item != theme for item in path.iterdir()):
                    return web.json_response({"error": "The upload contains files outside the temporary theme folder."}, status=400)
            running, pending = queue.get_current_queue_volatile()
            if upload_in_use(path, running + pending):
                return web.json_response({"error": "This folder is in use by a queued or running job."}, status=409)
            staged = root / (".delete-" + upload_id + "-" + token_hex(8))
            path.rename(staged)
        try:
            await asyncio.to_thread(shutil.rmtree, staged)
        except OSError:
            with queue.mutex:
                if staged.is_dir() and not path.exists() and not path.is_symlink():
                    staged.rename(path)
            raise
        return web.json_response({"deleted": upload_id})
    except (OSError, ValueError):
        return web.json_response({"error": "The uploaded folder could not be deleted."}, status=500)


def save_caption_archive(root, captions):
    archive_name = root / "captions.zip"
    with tempfile.NamedTemporaryFile(prefix=".captions-", dir=root, delete=False) as staging:
        staged = Path(staging.name)
        try:
            with ZipFile(staging, "w", compression=ZIP_DEFLATED) as archive:
                for caption in captions:
                    archive.write(caption, arcname=caption.relative_to(root).as_posix())
            staging.close()
            os.replace(staged, archive_name)
        finally:
            staged.unlink(missing_ok=True)


@PromptServer.instance.routes.post("/spark/caption-runs/{run_id}/remove-parts")
@PromptServer.instance.routes.post("/spark/caption-runs/{run_id}/apply-rephrasing")
async def edit_caption_parts(request):
    run_id = request.match_info["run_id"]
    if not RUN_ID.fullmatch(run_id):
        return web.json_response({"error": "Invalid caption run."}, status=400)
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("Invalid caption selection.")
        result_dir = Path(folder_paths.get_temp_directory()) / CAPTION_RESULTS / run_id
        report = await asyncio.to_thread(
            apply_review_edit, result_dir, payload, save_caption, save_caption_archive,
            rephrase=request.path.endswith("/apply-rephrasing"),
        )
        return web.json_response(report)
    except FileNotFoundError:
        return web.json_response({"error": "This caption run is no longer available for editing."}, status=404)
    except StaleCaptionError as error:
        return web.json_response({"error": str(error)}, status=409)
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    except OSError:
        return web.json_response({"error": "The selected captions could not be updated."}, status=500)


@PromptServer.instance.routes.post("/spark/caption-instruction")
async def preview_caption_instruction(request):
    try:
        data = await request.json()
        preset = data["caption_preset"]
        instruction = data["instruction"]
        lora_type = data["lora_type"]
        trigger_word = data["trigger_word"]
        trigger_subject = data.get("trigger_subject", "")
        description_sentence = data.get("description_sentence", "")
        visibility_rules = data.get("visibility_rules", "")
        ideogram_json = data["ideogram_json"]
        overrides = data.get("preset_templates", "{}")
        placeholder_values = data.get("placeholder_values", "{}")
        auto_placeholders = data.get("auto_placeholders", False)
        if not (
            all(isinstance(value, str) for value in (
                preset, instruction, lora_type, trigger_word, trigger_subject,
                description_sentence, visibility_rules, overrides, placeholder_values,
            ))
            and preset in PRESETS and lora_type in ("None", "Character", "Style")
            and isinstance(ideogram_json, bool) and isinstance(auto_placeholders, bool)
        ):
            raise ValueError("Invalid caption prompt settings.")
        key, template, default = select_template(
            preset, instruction, DEFAULT_INSTRUCTION, preset == "Ideogram 4" and ideogram_json, overrides,
        )
        combined = add_caption_context(template, description_sentence, visibility_rules)
    except (AttributeError, TypeError, KeyError, ValueError) as error:
        message = str(error) if isinstance(error, ValueError) else "Invalid caption prompt settings."
        return web.json_response({"error": message}, status=400)
    result = {
        "key": key,
        "template": template,
        "default_template": default,
        "placeholders": template_placeholders(combined),
        "photo_specific": auto_placeholders,
    }
    try:
        result["instruction"] = make_instruction(
            combined, lora_type, trigger_word, placeholder_values, draft=auto_placeholders,
            trigger_subject=trigger_subject,
        )
    except ValueError as error:
        result["error"] = str(error)
    return web.json_response(result)


def compile_caption_settings(
    caption_preset, instruction, lora_type, trigger_word, ideogram_json,
    preset_templates, placeholder_values, auto_placeholders=False,
    trigger_subject="", description_sentence="", visibility_rules="",
):
    structured = caption_preset == "Ideogram 4" and ideogram_json
    subject = trigger_subject.strip() if lora_type == "Character" and trigger_word.strip() else ""
    _, template, _ = select_template(
        caption_preset, instruction, DEFAULT_INSTRUCTION, structured, preset_templates,
    )
    template = add_caption_context(template, description_sentence, visibility_rules)
    settings = {
        "instruction": make_instruction(
            template, lora_type, trigger_word, placeholder_values, draft=auto_placeholders,
            trigger_subject=subject,
        ),
        "preset": caption_preset,
        "trigger_word": trigger_word,
        "trigger_subject": subject,
        "has_reference_context": bool(description_sentence.strip() or visibility_rules.strip()),
        "structured": structured,
    }
    if auto_placeholders:
        manual_values = read_placeholder_values(placeholder_values)
        settings["photo_placeholders"] = {
            "template": template,
            "lora_type": lora_type,
            "stored_values": placeholder_values,
            "manual_names": set(manual_values),
            "missing_names": photo_placeholder_names(
                template, lora_type, trigger_word, manual_values, trigger_subject=subject,
            ),
        }
    return settings


DETAIL_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
UNAVAILABLE_DETAIL = "[not visible in this photo]"


def observe_placeholders(sessions, clip, image, manual_names, missing_names):
    prompt = (
        "Analyze this photo for an image-captioning workflow. Return only one valid JSON object "
        'with keys "values" and "discovered", both JSON objects. In "values", use exactly these '
        "field names: " + json.dumps(missing_names) + ". Fill each from visible evidence using "
        'a concise string, or null when it is unclear. In "discovered", choose up to five other '
        "useful categories that are visually supported. Use uppercase field names such as "
        "LIGHTING, MATERIAL, or CAMERA_ANGLE, with concise descriptive strings. Do not repeat "
        "requested or manually supplied fields. Manually supplied field names: "
        + json.dumps(sorted(manual_names)) + ". Omit guesses about identity or any attributes "
        "that cannot be determined from the photo. Avoid writing prompt instructions. "
        "Return JSON only and preserve the requested field names."
    )
    generated = sessions.generate(clip, prompt, 512, {"sampling_mode": "off"}, image)
    try:
        data = parse_vision_json(generated)
        requested = data["values"]
        discovered = data["discovered"]
        if not isinstance(requested, dict) or not isinstance(discovered, dict):
            raise ValueError
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError("The vision model did not return valid placeholder observations.") from error

    def clean_value(value):
        return " ".join(value.split())[:240] if isinstance(value, str) else ""

    requested = {name.upper(): clean_value(value) for name, value in requested.items()}
    values = {name: requested.get(name) or UNAVAILABLE_DETAIL for name in missing_names}
    excluded = RESERVED_PLACEHOLDERS | manual_names | set(missing_names)
    extra = {}
    for raw_name, value in discovered.items():
        name = re.sub(r"[ -]+", "_", raw_name.strip().upper())
        cleaned = clean_value(value)
        if cleaned and DETAIL_NAME.fullmatch(name) and name not in excluded:
            extra[name] = cleaned
            if len(extra) == 5:
                break
    return values, extra


class SparkCaptionTemplateEditor:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"instruction": ("STRING", {"default": DEFAULT_INSTRUCTION, "multiline": True})},
            "optional": {"preset_templates": ("STRING", {"default": "{}"})},
        }

    RETURN_TYPES = ("SPARK_CAPTION_TEMPLATES",)
    RETURN_NAMES = ("templates",)
    FUNCTION = "get_templates"
    CATEGORY = "Spark/Dataset"

    def get_templates(self, instruction, preset_templates="{}"):
        return ({"instruction": instruction, "preset_templates": preset_templates},)


class SparkCaptionWordingRules:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"visibility_rules": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("rules",)
    FUNCTION = "get_rules"
    CATEGORY = "Spark/Dataset"

    def get_rules(self, visibility_rules):
        return (visibility_rules,)


class SparkCaptionPlaceholderValues:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"placeholder_values": ("STRING", {"default": "{}"})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("values",)
    FUNCTION = "get_values"
    CATEGORY = "Spark/Dataset"

    def get_values(self, placeholder_values):
        return (placeholder_values,)


class SparkCaptionTemplateStudio:
    @classmethod
    def INPUT_TYPES(cls):
        fields = SparkFolderPhotoPrompts.INPUT_TYPES()
        required = {"instruction": fields["required"]["instruction"]}
        for name in ("caption_preset", "lora_type", "trigger_word", "ideogram_json"):
            required[name] = fields["optional"][name]
        return {
            "required": required,
            "optional": {
                **{
                    name: fields["optional"][name]
                    for name in (
                        "preset_templates", "placeholder_values", "auto_placeholders",
                        "trigger_subject", "description_sentence", "visibility_rules",
                    )
                },
                "template_source": ("SPARK_CAPTION_TEMPLATES", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING", "SPARK_CAPTION_SETTINGS")
    RETURN_NAMES = ("prompt", "caption_settings")
    FUNCTION = "compile_template"
    CATEGORY = "Spark/Dataset"

    def compile_template(
        self, instruction, caption_preset, lora_type, trigger_word, ideogram_json,
        preset_templates="{}", placeholder_values="{}", auto_placeholders=False,
        trigger_subject="", description_sentence="", visibility_rules="", template_source=None,
    ):
        if template_source is not None:
            instruction = template_source["instruction"]
            preset_templates = template_source["preset_templates"]
        settings = compile_caption_settings(
            caption_preset, instruction, lora_type, trigger_word, ideogram_json,
            preset_templates, placeholder_values, auto_placeholders,
            trigger_subject, description_sentence, visibility_rules,
        )
        return settings["instruction"], settings


class SparkCaptionEffectivePrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "show_prompt"
    OUTPUT_NODE = True
    CATEGORY = "Spark/Dataset"

    def show_prompt(self, prompt):
        return {"ui": {"text": [prompt]}}


REFINEMENT_DETAIL = {
    "Concise": (
        "Keep the main subject, action, and setting. Use one short prose sentence or a compact list of key tags. "
        "Include a secondary detail only when it helps identify the subject or action."
    ),
    "Detailed": (
        "Keep the core description and add distinct visible specifics about pose, expression, clothing, object placement, "
        "framing, and light. Use a few sentences for prose or a separate, short tag for each useful detail."
    ),
    "Exhaustive": (
        "Check the scene category by category. Describe the visible subjects and their positions, actions, relationships, "
        "expressions, clothing, relevant objects, materials, background, framing, and lighting where supported. "
        "Include distinct smaller visible details. In prose, group related details into readable sentences. "
        "In tag format, use a separate tag for each detail. Leave unsupported or repetitive categories out."
    ),
}
REFINEMENT_WORDING = {
    "Neutral": "Use neutral, descriptive vocabulary.",
    "Direct": "Replace vague or euphemistic wording with plain, precise descriptions of clearly visible anatomy or actions.",
    "Explicit / slang": (
        "For clearly visible adult details, actively replace euphemisms in the draft with blunt wording or familiar slang. "
        "Prefer the specific terms supplied in visible-only rules. Apply the chosen terms consistently. "
        "Keep the factual meaning and intensity of the visible scene."
    ),
}


def make_refinement_prompt(instruction, draft, detail, wording, structured):
    output_format = (
        "Keep the requested JSON structure and normalized bounding-box format. Apply detail and wording to descriptive fields. "
        "Repair only regions or details that the photo supports. Return valid JSON only."
        if structured else
        "Keep the requested prose or tag-list format. Return only the finished caption."
    )
    return "\n\n".join((
        instruction,
        "Check every object, person, action, and attribute in the draft against the original photo. "
        "Remove any tag or claim you cannot verify visually. Omit ambiguous details and add only "
        "clearly visible details. Follow the caption template’s trigger rule and respect the chosen "
        "Character or Style guidance. State each detail once and finish when the visible details are covered.",
        "First caption to review:\n" + draft,
        "Use the selected detail level and wording when revising this draft.",
        f"Detail level ({detail}). " + REFINEMENT_DETAIL[detail],
        f"Wording ({wording}). " + REFINEMENT_WORDING[wording],
        output_format,
    ))


class SparkFolderPhotoPrompts:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP,SPARK_CAPTION_MODEL",),
                "folder": ("STRING", {"default": "", "tooltip": "Spark or NAS path. Relative paths use ComfyUI's input folder."}),
                "instruction": ("STRING", {"default": DEFAULT_INSTRUCTION, "multiline": True,
                                           "tooltip": "Editable caption instructions for the Custom preset."}),
                "include_subfolders": ("BOOLEAN", {"default": False}),
                "overwrite_existing": ("BOOLEAN", {"default": False}),
                "max_tokens": ("INT", {"default": 256, "min": 16, "max": 2048}),
            },
            "optional": {
                "caption_preset": (list(PRESETS), {"default": "Custom"}),
                "lora_type": (["None", "Character", "Style"], {"default": "None"}),
                "trigger_word": ("STRING", {"default": ""}),
                "start_from": ("INT", {"default": 1, "min": 1, "max": 1000000}),
                "batch_size": ("INT", {"default": 0, "min": 0, "max": 1000000,
                                       "tooltip": "0 processes every image from the starting position."}),
                "ideogram_json": ("BOOLEAN", {"default": False,
                                               "tooltip": "Save structured .json for the Ideogram 4 preset."}),
                "preset_templates": ("STRING", {"default": "{}", "advanced": True,
                                                   "tooltip": "Saved per-preset template edits."}),
                "placeholder_values": ("STRING", {"default": "{}", "advanced": True,
                                                      "tooltip": "Values for named template placeholders."}),
                "auto_placeholders": ("BOOLEAN", {"default": False,
                                      "tooltip": "Use the connected vision model to fill blank placeholders and discover extra details for each photo."}),
                "caption_settings": ("SPARK_CAPTION_SETTINGS", {"forceInput": True}),
                "refine_caption": ("BOOLEAN", {"default": False,
                                   "tooltip": "Use the original photo and first caption to write a refined caption."}),
                "refine_detail": (list(REFINEMENT_DETAIL), {"default": "Detailed"}),
                "refine_wording": (list(REFINEMENT_WORDING), {"default": "Direct"}),
                "refine_max_tokens": ("INT", {"default": 512, "min": 16, "max": 2048}),
                "refine_clip": ("CLIP,SPARK_CAPTION_MODEL", {"forceInput": True, "lazy": True}),
                "caption_evidence": ("SPARK_CAPTION_EVIDENCE", {"forceInput": True, "lazy": True}),
                "preview_only": ("BOOLEAN", {"default": False,
                                 "tooltip": "Compare draft and refined captions without writing training files."}),
                "observation_clip": ("CLIP,SPARK_CAPTION_MODEL", {"forceInput": True, "lazy": True}),
                "trigger_subject": ("STRING", {"default": "", "tooltip": (
                    "In Character mode, describe the specific person the trigger refers to using visible cues."
                )}),
                "description_sentence": ("STRING", {"default": "", "tooltip": (
                    "Use placeholders in a sentence, for example {{SUBJECT_A}} is holding {{OBJECT_B}}."
                )}),
                "visibility_rules": ("STRING", {"default": "", "multiline": True, "tooltip": (
                    "One rule per line. For example, if the left forearm is visible, call it {{PREFERRED_TERM}}."
                )}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "SPARK_CAPTION_RUN")
    RETURN_NAMES = ("report", "caption_run")
    FUNCTION = "caption_folder"
    OUTPUT_NODE = True
    CATEGORY = "Spark/Dataset"
    DESCRIPTION = "Describe each photo with a local vision model and save the prompt beside the image."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # A folder and its caption files can change between otherwise identical runs.
        return float("nan")

    def check_lazy_status(self, refine_caption=False, auto_placeholders=False, caption_settings=None, **inputs):
        observe = (
            caption_settings.get("photo_placeholders") is not None
            if caption_settings is not None else auto_placeholders
        )
        enabled = {"refine_clip": refine_caption, "caption_evidence": refine_caption, "observation_clip": observe}
        return [name for name, used in enabled.items() if used and name in inputs and inputs[name] is None]

    def caption_folder(
        self, clip, folder, instruction, include_subfolders, overwrite_existing, max_tokens,
        caption_preset="Custom", lora_type="None", trigger_word="", start_from=1,
        batch_size=0, ideogram_json=False, preset_templates="{}", placeholder_values="{}",
        caption_settings=None, unique_id=None, auto_placeholders=False,
        refine_caption=False, refine_detail="Detailed", refine_wording="Direct", refine_max_tokens=512,
        refine_clip=None, observation_clip=None, trigger_subject="", description_sentence="", visibility_rules="",
        caption_evidence=None, preview_only=False,
    ):
        root = resolve_folder(folder)
        if caption_settings is None:
            caption_settings = compile_caption_settings(
                caption_preset, instruction, lora_type, trigger_word, ideogram_json,
                preset_templates, placeholder_values, auto_placeholders,
                trigger_subject, description_sentence, visibility_rules,
            )
        caption_instruction = caption_settings["instruction"]
        photo_placeholders = caption_settings.get("photo_placeholders")
        caption_preset = caption_settings["preset"]
        structured = caption_settings["structured"]
        trigger_word = caption_settings["trigger_word"]
        trigger_subject = caption_settings.get("trigger_subject", "")
        uses_reference_context = caption_settings.get("has_reference_context", False)
        automatic_trigger = "" if trigger_subject else trigger_word
        florence_instruction = clip.instruction if isinstance(clip, FlorenceCaptionModel) else None
        tagged_preset = caption_preset in {"Pony", "Illustrious"}
        florence_tags = florence_instruction == "<GENERATE_TAGS>"
        if florence_instruction:
            if trigger_subject and not refine_caption:
                raise ValueError("Enable Refine caption to bind the character trigger when Florence-2 generates the tags.")
            if uses_reference_context and not refine_caption:
                raise ValueError("Enable Refine caption to apply reference descriptions or visible-only wording rules after Florence-2 tags.")
            if structured and not refine_caption:
                raise ValueError("Enable refinement with a vision model to produce Ideogram JSON from a Florence-2 draft.")
            if refine_caption and refine_clip is None:
                raise ValueError("Connect a vision model to Refinement model when Florence-2 is the first pass.")
            if photo_placeholders is not None and observation_clip is None:
                raise ValueError("Connect a vision model to Auto placeholders model when Florence-2 is the first pass.")
        seed = randbits(53)
        sampling = {
            "sampling_mode": "on",
            "seed": seed,
            "temperature": 0.3 if structured else 0.55,
            "top_k": 40,
            "top_p": 1.0,
        }
        refine_sampling = {**sampling, "repetition_penalty": 1.12}
        if structured:
            max_tokens = max(max_tokens, 1024)
            refine_max_tokens = max(refine_max_tokens, 1024)
        paths, scan_errors = find_photos(root, include_subfolders)
        destinations = caption_paths(paths, ".json" if structured else ".txt")
        start = start_from - 1
        batch = paths[start:start + batch_size] if batch_size else paths[start:]
        server = PromptServer.instance
        client_id = server.client_id
        send_preview = bool(client_id and unique_id is not None)
        if send_preview:
            server.send_sync(
                "spark.caption_preview", {"node": unique_id, "reset": True}, sid=client_id,
            )
        errors = [f"{err.filename}: {err.strerror}" for err in scan_errors]
        written = skipped = refined = 0
        refinement_errors = []
        local_upload = is_local_upload(root)
        archive_captions = []
        run_id = token_hex(16)
        results_dir = Path(folder_paths.get_temp_directory()) / CAPTION_RESULTS / run_id
        results_dir.mkdir(parents=True)
        records = []
        progress = comfy.utils.ProgressBar(len(batch))
        evidence = CaptionEvidenceSession(caption_evidence) if refine_caption and caption_evidence else None
        with CaptionVisionSessions() as sessions:
            for position, path in enumerate(batch, start=start_from):
                comfy.model_management.throw_exception_if_processing_interrupted()
                out = destinations[path]
                try:
                    if not preview_only and (out.is_symlink() or not overwrite_existing and os.path.lexists(out)):
                        skipped += 1
                        if local_upload and not out.is_symlink() and out.is_file():
                            archive_captions.append(out)
                        continue
                    image = read_image(path)
                    thumbnail = make_thumbnail(image)
                    photo_name = path.relative_to(root).as_posix()
                    if send_preview:
                        server.send_sync("spark.caption_source", {
                            "node": unique_id,
                            "position": position,
                            "photo": photo_name,
                            "thumbnail": thumbnail,
                        }, sid=client_id)
                    photo_instruction = caption_instruction
                    observed = {}
                    detected = None
                    if photo_placeholders is not None:
                        values, extra = observe_placeholders(
                            sessions, observation_clip or clip, image, photo_placeholders["manual_names"],
                            photo_placeholders["missing_names"],
                        )
                        photo_instruction = make_instruction(
                            photo_placeholders["template"], photo_placeholders["lora_type"], trigger_word,
                            photo_placeholders["stored_values"], photo_values=values, extra_details=extra,
                            trigger_subject=trigger_subject,
                        )
                        if UNAVAILABLE_DETAIL in values.values():
                            photo_instruction += "\n\nOmit any attribute marked " + UNAVAILABLE_DETAIL + "."
                        observed = values | extra
                        detected = {"filled": values, "created": extra}
                        if send_preview:
                            server.send_sync("spark.caption_prompt", {
                                "node": unique_id,
                                "photo": str(path.relative_to(root)),
                                "instruction": florence_instruction or photo_instruction,
                                "stage": "First caption",
                                "placeholder_sources": {
                                    "template_key": "Ideogram 4 JSON" if structured else caption_preset,
                                    "filled": values,
                                    "created": extra,
                                },
                            }, sid=client_id)
                    elif send_preview and florence_instruction:
                        server.send_sync("spark.caption_prompt", {
                            "node": unique_id,
                            "photo": str(path.relative_to(root)),
                            "instruction": florence_instruction,
                            "stage": "First caption",
                        }, sid=client_id)
                    generated = sessions.generate(clip, photo_instruction, max_tokens, sampling, image)
                    caption = format_caption(
                        generated, structured and not florence_instruction, automatic_trigger,
                        tag_list=florence_tags or tagged_preset,
                    )
                    draft = None
                    revision = None
                    refinement_error = None
                    if refine_caption:
                        draft = caption
                        revision_instruction = make_refinement_prompt(
                            photo_instruction, draft, refine_detail, refine_wording, structured,
                        )
                        if evidence is not None:
                            visual_cues = evidence.observe(image)
                            if visual_cues:
                                observed.update(visual_cues)
                                detected = {**(detected or {}), "visual_evidence": visual_cues}
                                revision_instruction += (
                                    "\n\nThe following detector and phrase rankings are uncertain review cues. "
                                    "Only include a cue if the original image visibly supports it and it belongs "
                                    "to the correct subject. Omit detector labels, scores and guesses from the caption.\n"
                                    + "\n".join(f"{key}: {value}" for key, value in visual_cues.items())
                                )
                        if send_preview:
                            server.send_sync("spark.caption_prompt", {
                                "node": unique_id,
                                "photo": str(path.relative_to(root)),
                                "instruction": revision_instruction,
                                "stage": "Refinement",
                            }, sid=client_id)
                        try:
                            revision = sessions.generate(
                                refine_clip or clip, revision_instruction, refine_max_tokens, refine_sampling, image,
                            )
                            caption = format_caption(revision, structured, automatic_trigger, tag_list=tagged_preset)
                        except ValueError as error:
                            if florence_instruction and (structured or trigger_subject or uses_reference_context):
                                raise
                            refinement_error = str(error)
                            refinement_errors.append(f"{path.relative_to(root)}: {refinement_error}")
                    if not preview_only:
                        with CAPTION_WRITE_LOCK:
                            saved = save_caption(out, caption, overwrite_existing)
                        if not saved:
                            skipped += 1
                            continue
                        written += 1
                    if refine_caption and refinement_error is None:
                        refined += 1
                    if local_upload and not preview_only:
                        archive_captions.append(out)
                    thumb_name = f"{position}.jpg"
                    (results_dir / thumb_name).write_bytes(base64.b64decode(thumbnail))
                    records.append({
                        "photo": photo_name,
                        "file": out.relative_to(root).as_posix(),
                        "thumbnail": thumb_name,
                        "observations": detected,
                        "first": generated.strip(),
                        "refined": revision.strip() if revision is not None else None,
                        "refinement_error": refinement_error,
                        "final": caption,
                    })
                    if send_preview:
                        server.send_sync("spark.caption_preview", {
                            "node": unique_id,
                            "position": position,
                            "photo": str(path.relative_to(root)),
                            "file": out.name,
                            "caption": caption,
                            "draft_caption": draft,
                            "refinement_error": refinement_error,
                            "observed": observed,
                            "thumbnail": thumbnail,
                        }, sid=client_id)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    errors.append(f"{path.relative_to(root)}: {error}")
                finally:
                    progress.update(1)
        archive_report = []
        if local_upload and not preview_only:
            try:
                with CAPTION_WRITE_LOCK:
                    save_caption_archive(root, archive_captions)
                archive_report.append(f"Captions in ZIP: {len(archive_captions)}. Use Download captions ZIP.")
            except OSError as error:
                errors.append(f"Could not save captions.zip: {error}")

        lines = [
            str(root),
            f"Preset: {caption_preset}",
            f"Run seed: {seed}",
            f"Auto placeholders: {'on' if photo_placeholders is not None else 'off'}",
            f"Photos found: {len(paths)}",
            f"Photos selected for this run: {len(batch)}",
            f"Captions previewed: {len(records)}" if preview_only else f"Prompts written: {written}",
            f"Existing files skipped: {skipped}",
            f"Errors: {len(errors)}",
        ]
        if refine_caption:
            lines.append(f"Refinement detail: {refine_detail}")
            lines.append(f"Refinement wording: {refine_wording}")
            label = "Refined captions previewed" if preview_only else "Refined captions saved"
            lines.append(f"{label}: {refined}")
            lines.append(f"Refinement failures: {len(refinement_errors)}")
            lines += [f"Refinement: {error}" for error in refinement_errors[:10]]
            if len(refinement_errors) > 10:
                lines.append(f"{len(refinement_errors) - 10} additional refinement failures")
        lines += archive_report
        lines += errors[:20]
        if len(errors) > 20:
            lines.append(f"{len(errors) - 20} additional errors")
        report = "\n".join(lines)
        write_review(
            results_dir, root, {"entries": records, "report": report, "skipped": skipped, "preview_only": preview_only},
            tagged_preset or florence_tags and not refine_caption,
            archive_captions if local_upload else (),
        )
        return report, run_id


def publish_upscaled_file(path, write, replace_source=None):
    with tempfile.NamedTemporaryFile(prefix=".kandinsky-", dir=path.parent, delete=False) as staged:
        temp = Path(staged.name)
        try:
            write(staged)
            staged.close()
            if replace_source is not None:
                comfy.model_management.throw_exception_if_processing_interrupted()
                current = path.stat(follow_symlinks=False)
                if (current.st_ino, current.st_size, current.st_mtime_ns) != (
                    replace_source.st_ino, replace_source.st_size, replace_source.st_mtime_ns,
                ):
                    raise OSError(f"Source changed during processing: {path.name}")
                temp.chmod(replace_source.st_mode & 0o777)
                temp.replace(path)
                return True
            try:
                os.link(temp, path)
                return True
            except FileExistsError:
                if path.is_symlink() or not path.is_file():
                    raise OSError(f"Output is not a regular file: {path.name}") from None
                return False
        finally:
            temp.unlink(missing_ok=True)


class SparkFolderThemeOrganizer:
    FOLDER_REQUIRED = "Click Choose local folder… for this computer, or Browse folders… for the Spark or NAS. Then queue Preview."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "folder": ("STRING", {"default": "", "tooltip": cls.FOLDER_REQUIRED}),
            "similarity": ("FLOAT", {
                "default": 0.80, "min": 0.50, "max": 0.98, "step": 0.01,
                "tooltip": "Higher values make tighter groups. Lower values collect broader visual themes.",
            }),
            "action": (["Preview", "Move into theme folders"], {"default": "Preview"}),
        }, "optional": {
            "clip_vision": ("CLIP_VISION", {"lazy": True}),
            "vision_backend": (["CLIP ViT-H/14", "DINOv3 TensorRT"], {"default": "CLIP ViT-H/14"}),
            "dinov3_vision": ("SPARK_IMAGE_EMBEDDER", {"lazy": True}),
        }}

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("groups", "contact_sheet")
    FUNCTION = "organize"
    CATEGORY = "Spark/Dataset"
    DESCRIPTION = "Group images recursively using CLIP Vision or DINOv3 TensorRT. Preview groups or move images into By Theme."

    @classmethod
    def VALIDATE_INPUTS(cls, folder):
        if isinstance(folder, str) and not folder.strip():
            return cls.FOLDER_REQUIRED
        return True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def check_lazy_status(self, clip_vision=None, vision_backend="CLIP ViT-H/14", dinov3_vision=None, **kwargs):
        if vision_backend == "DINOv3 TensorRT":
            return ["dinov3_vision"] if dinov3_vision is None else []
        return ["clip_vision"] if clip_vision is None else []

    def organize(self, folder, similarity, action, clip_vision=None, vision_backend="CLIP ViT-H/14", dinov3_vision=None):
        if not folder or not folder.strip():
            raise ValueError(self.FOLDER_REQUIRED)
        encoder = dinov3_vision if vision_backend == "DINOv3 TensorRT" else clip_vision
        if encoder is None:
            raise ValueError(f"Connect the {vision_backend} loader to the organizer.")
        root = resolve_folder(folder)
        local_upload = root.parent.name if root.name == "local-theme" and is_local_upload(root.parent) else None
        return organize_images(root, encoder, similarity, action, PHOTO_EXTENSIONS | {".gif"}, local_upload)


class SparkFolderKandinskyUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "vae": ("VAE",),
            "folder": ("STRING", {"default": "", "tooltip": "Choose an uploaded folder, or browse the Spark and NAS."}),
            "scale": (["2", "4"], {"default": "2", "tooltip": "Multiply both dimensions by this amount."}),
            "creativity": ("INT", {"default": 2, "min": 0, "max": 8, "tooltip": "Lower values preserve source details more closely."}),
            "save_mode": (["Save to folder", "Replace source images"], {"default": "Save to folder"}),
            "output_folder": ("STRING", {"default": "", "tooltip": "Choose a folder or type the path to a new subfolder. Relative paths start in ComfyUI output. Blank uses the default batch folder."}),
            "include_subfolders": ("BOOLEAN", {"default": False}),
            "start_from": ("INT", {"default": 1, "min": 1, "max": 1000000}),
            "batch_size": ("INT", {"default": 0, "min": 0, "max": 1000000, "tooltip": "0 processes all remaining photos."}),
            "copy_captions": ("BOOLEAN", {"default": True, "tooltip": "Copy matching .txt captions beside the PNGs in Save to folder mode."}),
        }}

    RETURN_TYPES = ("SPARK_KANDINSKY_BATCH",)
    RETURN_NAMES = ("batch_results",)
    FUNCTION = "upscale_folder"
    OUTPUT_NODE = True
    CATEGORY = "Spark/Dataset"
    DESCRIPTION = "Upscale photos one at a time at their original aspect ratio. Save PNG copies or replace the selected source files."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def upscale_folder(self, model, vae, folder, scale, creativity, save_mode, output_folder,
                       include_subfolders, start_from, batch_size, copy_captions):
        from nodes import NODE_CLASS_MAPPINGS
        from PIL.PngImagePlugin import PngInfo

        upscale = NODE_CLASS_MAPPINGS.get("KandinskyImageSR2Upscale")
        if upscale is None:
            raise ValueError("Install ComfyUI-Kandinsky-ImageSR2 to use this node.")
        root = resolve_folder(folder)
        replace = save_mode == "Replace source images"
        input_root = Path(folder_paths.get_input_directory()).resolve()
        output_root = Path(folder_paths.get_output_directory()).resolve()
        output = root
        if not replace:
            selected = Path(output_folder.strip()).expanduser() if output_folder.strip() else (
                Path("Kandinsky Batch") / root.name / f"{scale}x"
            )
            if selected.is_relative_to(NAS_CLIENT) and not NAS_CLIENT.exists():
                selected = NAS_SPARK / selected.relative_to(NAS_CLIENT)
            output = (output_root / selected).resolve()
            if root.is_relative_to(output):
                raise ValueError("Choose a separate folder or a new subfolder inside the source folder.")

        paths, scan_errors = find_photos(root, include_subfolders)
        if not replace:
            paths = [path for path in paths if not path.is_relative_to(output)]
        png_paths = {} if replace else caption_paths(paths, ".png")
        txt_paths = caption_paths(paths, ".txt") if copy_captions and not replace else {}
        batch = paths[start_from - 1:]
        if batch_size:
            batch = batch[:batch_size]
        if not batch:
            raise ValueError("No photos found from the selected starting position.")
        errors = [str(error) for error in scan_errors]
        saved = skipped = copied = 0
        run = token_hex(16)
        gallery = Path(folder_paths.get_temp_directory()) / "spark-kandinsky-results" / run
        gallery.mkdir(parents=True)
        entries = []
        progress = comfy.utils.ProgressBar(len(batch))

        def render(path, handle):
            with Image.open(path) as raw:
                if replace and getattr(raw, "n_frames", 1) > 1:
                    raise OSError("Source replacement supports single-frame photos.")
                fmt = raw.format if replace else "PNG"
                source = ImageOps.exif_transpose(raw)
                pixels = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
                alpha = source.convert("RGBA").getchannel("A") if (
                    "A" in source.getbands() or "transparency" in source.info
                ) else None
                options = {k: source.info[k] for k in ("icc_profile", "exif") if source.info.get(k)}
                if fmt == "PNG":
                    tags = PngInfo()
                    for key, value in getattr(raw, "text", {}).items():
                        tags.add_itxt(key, str(value))
                    options.update(pnginfo=tags, compress_level=4)
                elif fmt == "JPEG":
                    options.update(quality=95, subsampling=0)
                elif fmt == "WEBP":
                    options["lossless"] = True
            result = upscale.execute(
                model=model, vae=vae, image=torch.from_numpy(pixels).unsqueeze(0),
                upscale_factor=scale, creativity=creativity,
            )[0]
            data = result[0].clamp(0, 1).mul(255).round().to(device="cpu", dtype=torch.uint8).numpy()
            image = Image.fromarray(data)
            if alpha is not None and fmt in {"PNG", "WEBP", "TIFF", "AVIF"}:
                image.putalpha(alpha.resize(image.size, Image.Resampling.LANCZOS))
            try:
                image.save(handle, format=fmt, **options)
            except (KeyError, ValueError) as error:
                raise OSError(f"Could not encode {fmt}: {error}") from error

        for index, path in enumerate(batch, 1):
            comfy.model_management.throw_exception_if_processing_interrupted()
            target = path if replace else output / png_paths[path].relative_to(root)
            try:
                if not target.parent.resolve().is_relative_to(output):
                    raise OSError("Output subfolder points outside the batch folder.")
                if target.is_symlink() or (target.exists() and not target.is_file()):
                    raise OSError(f"Output is not a regular file: {target.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source_stat = target.stat(follow_symlinks=False) if replace else None
                wrote = (replace or not target.is_file()) and publish_upscaled_file(
                    target, lambda handle: render(path, handle), replace_source=source_stat,
                )
                if wrote:
                    saved += 1
                else:
                    skipped += 1

                with Image.open(target) as image:
                    width, height = image.size
                    image.thumbnail((384, 384), Image.Resampling.LANCZOS)
                    thumb = f"{index}.jpg"
                    image.convert("RGB").save(gallery / thumb, quality=87)
                entry = {"name": target.relative_to(output).as_posix(), "thumbnail": thumb,
                         "width": width, "height": height, "saved": wrote}
                for directory, kind in ((output_root, "output"), (input_root, "input")):
                    if target.is_relative_to(directory):
                        entry["view"] = {"type": kind, "filename": target.name,
                                         "subfolder": target.parent.relative_to(directory).as_posix()}
                        break
                entries.append(entry)
                caption = txt_paths.get(path)
                target_caption = target.with_suffix(".txt")
                if caption and caption.is_file() and not target_caption.exists():
                    if publish_upscaled_file(target_caption, lambda handle: handle.write(caption.read_bytes())):
                        copied += 1

            except (OSError, Image.DecompressionBombError) as error:
                errors.append(f"{path.relative_to(root)} — {error}")
            progress.update_absolute(index, len(batch))

        lines = [
            f"{'Source folder' if replace else 'Output folder'}: {output}",
            f"Source photos: {len(paths)}", f"Selected for this run: {len(batch)}",
            f"{'Replaced' if replace else 'Upscaled'}: {saved}", f"Already upscaled: {skipped}",
            f"Caption files copied: {copied}", f"Errors: {len(errors)}",
        ]
        lines.extend(errors[:15])
        if len(errors) > 15:
            lines.append(f"{len(errors) - 15} additional errors")
        report = "\n".join(lines)
        (gallery / "results.json").write_text(json.dumps({"report": report, "entries": entries}))
        print(f"[Kandinsky Batch]\n{report}", flush=True)
        return (run,)


class SparkKandinskyBatchResults:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"batch_results": ("SPARK_KANDINSKY_BATCH", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "show_results"
    OUTPUT_NODE = True
    CATEGORY = "Spark/Dataset"

    def show_results(self, batch_results):
        return {"ui": {"kandinsky_batch": [batch_results]}}


class SparkAnyPaintWorkingImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "max_edge": ("INT", {"default": 2048, "min": 256, "max": 4096, "step": 32,
                                 "tooltip": "Resize larger images proportionally before editing. Smaller images retain their size."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "resize"
    CATEGORY = "Spark/Image"

    def resize(self, image, max_edge):
        height, width = image.shape[1:3]
        if max(width, height) <= max_edge:
            return (image,)
        scale = max_edge / max(width, height)
        resized = comfy.utils.common_upscale(
            image.movedim(-1, 1), max(1, round(width * scale)), max(1, round(height * scale)),
            "area", "disabled",
        )
        return (resized.movedim(1, -1),)


class SparkSAMCoordinates:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "positive": ("STRING", {"forceInput": True}),
            "negative": ("STRING", {"forceInput": True}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("positive_coords", "negative_coords")
    FUNCTION = "to_pixels"
    CATEGORY = "Spark/Image"

    def to_pixels(self, image, positive, negative):
        height, width = image.shape[1:3]

        def pixels(payload):
            return json.dumps([
                {"x": min(width - 1, max(0, round(point["x"] * width))),
                 "y": min(height - 1, max(0, round(point["y"] * height)))}
                for point in json.loads(payload)
            ])

        return pixels(positive), pixels(negative)


class SparkAnyPaintGrowMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK",),
            "expand": ("INT", {"default": 4, "min": -16384, "max": 16384}),
            "tapered_corners": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("MASK",)
    FUNCTION = "grow"
    CATEGORY = "Spark/Image"
    DESCRIPTION = "Combine detections for a single source image. Zero detections produce a black mask."

    def grow(self, mask, expand, tapered_corners):
        from comfy_extras.nodes_mask import GrowMask

        shape = mask.shape[-2:]
        if not mask.numel():
            return (mask.new_zeros((1, *shape)),)
        combined = mask.reshape(-1, *shape).amax(dim=0, keepdim=True)
        if expand == 0 or not bool(combined.any()):
            return (combined,)
        return (GrowMask.execute(combined.detach().cpu(), expand, tapered_corners)[0],)


class SparkCheckedAnyPaintPrepare:
    @classmethod
    def INPUT_TYPES(cls):
        from nodes import NODE_CLASS_MAPPINGS

        spec = NODE_CLASS_MAPPINGS["MOSSAnyPaintPrepare"].INPUT_TYPES()
        spec["required"]["preview_only"] = ("BOOLEAN", {
            "default": False,
            "tooltip": "Show the mask and keep the image editor and sampler idle.",
        })
        return spec

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "MASK", "INT", "INT", "STRING")
    RETURN_NAMES = ("semantic_reference", "known_image", "generated_mask", "keep_mask",
                    "canvas_width", "canvas_height", "mask_status")
    FUNCTION = "prepare"
    CATEGORY = "Spark/Image"
    DESCRIPTION = "Prepare a MOSS edit and show the mask even when there is no selected region."

    def prepare(self, source, preview_only, **settings):
        from comfy_execution.graph_utils import ExecutionBlocker
        from nodes import NODE_CLASS_MAPPINGS

        stop = ExecutionBlocker(None)
        prepare = NODE_CLASS_MAPPINGS["MOSSAnyPaintPrepare"]().prepare
        try:
            result = prepare(source=source, **settings)
        except ValueError as error:
            if str(error) != "the generated mask has no white pixels":
                raise
            blank = source.new_zeros(source.shape[:3])
            status = (
                "No edit region selected. Enter a visible object in SAM Object Label and try a lower "
                "threshold, or switch to points and Shift-click inside the area to edit. "
                "For outpainting, set the canvas padding."
            )
            return (stop, stop, blank, stop, stop, stop, status)
        if preview_only:
            return (stop, stop, result[2], stop, result[4], result[5],
                    "Mask preview ready. Turn Preview only off to generate the edit.")
        return (*result, "Mask ready. White pixels in Mask Preview show the edit region.")


class SparkCaptionCanvasPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "show_report"
    OUTPUT_NODE = True
    CATEGORY = "Spark/Dataset"

    def show_report(self, source):
        return {"ui": {"text": [source]}}


class SparkCaptionRunResults:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"caption_run": ("SPARK_CAPTION_RUN", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "show_results"
    OUTPUT_NODE = True
    CATEGORY = "Spark/Dataset"

    def show_results(self, caption_run):
        return {"ui": {"caption_run": [caption_run]}}


class SparkCaptionWordReview(SparkCaptionRunResults):
    pass


class SparkCaptionPartRewrite:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP,SPARK_CAPTION_MODEL",),
            "run_id": ("STRING",),
            "request_json": ("STRING", {"multiline": True}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "preview_rewrite"
    OUTPUT_NODE = True
    CATEGORY = "Spark/Dataset"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def preview_rewrite(self, clip, run_id, request_json):
        if isinstance(clip, FlorenceCaptionModel):
            raise ValueError("Select a prompt-following vision model for refinement.")
        payload = json.loads(request_json)
        if not isinstance(payload, dict):
            raise ValueError("Invalid rephrasing request.")
        instruction = payload.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 2000:
            raise ValueError("Enter a rephrasing instruction of up to 2,000 characters.")
        if not RUN_ID.fullmatch(run_id):
            raise ValueError("Invalid caption run.")
        result_dir = Path(folder_paths.get_temp_directory()) / CAPTION_RESULTS / run_id
        with CAPTION_WRITE_LOCK:
            *_, report, root = read_review(result_dir, payload.get("revision"))
            targets = list(selected_parts(root, report, payload))
        suggestions = []
        progress = comfy.utils.ProgressBar(sum(len(target[4]) for target in targets))
        sampling = {"sampling_mode": "off"}
        with CaptionVisionSessions() as sessions:
            for index, entry, _, segments, selected, _ in targets:
                path = root / entry["photo"]
                image = None
                try:
                    if path.resolve() != path or not path.is_relative_to(root) or not path.is_file():
                        raise OSError("The original photo is no longer in the caption folder.")
                    image = read_image(path)
                except (OSError, ValueError, Image.DecompressionBombError):
                    image = None
                for part in sorted(selected):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    result = {"entry": index, "part": part, "original": segments[part], "photo": entry["photo"]}
                    try:
                        if image is None:
                            raise ValueError("The original photo could not be read.")
                        context = json.dumps({
                            "full_caption": entry["final"],
                            "selected_text": segments[part],
                            "rewrite_instruction": instruction.strip(),
                        }, ensure_ascii=False)
                        prompt = (
                            "Rewrite only the selected text according to the rewrite instruction. "
                            "Use the attached photo as evidence and preserve visible facts from the selection. "
                            "The rest of the caption is supplied for context. Return only the replacement text. "
                            "Omit headings, quotation marks, and explanations.\n\n" + context
                        )
                        generated = sessions.generate(clip, prompt, 256, sampling, image)
                        clean = format_caption(generated, False, "", tag_list=report["tag_list"])
                        result["replacement"] = replacement_text(segments[part], clean, report["tag_list"])
                    except (OSError, ValueError) as error:
                        result["error"] = str(error)
                    suggestions.append(result)
                    progress.update(1)
        return {"ui": {"rewrites": suggestions}}


NODE_CLASS_MAPPINGS = {
    "SparkFolderThemeOrganizer": SparkFolderThemeOrganizer,
    "SparkFolderPhotoPrompts": SparkFolderPhotoPrompts,
    "SparkFolderKandinskyUpscale": SparkFolderKandinskyUpscale,
    "SparkAnyPaintWorkingImage": SparkAnyPaintWorkingImage,
    "SparkSAMCoordinates": SparkSAMCoordinates,
    "SparkAnyPaintGrowMask": SparkAnyPaintGrowMask,
    "SparkCheckedAnyPaintPrepare": SparkCheckedAnyPaintPrepare,
    "SparkKandinskyBatchResults": SparkKandinskyBatchResults,
    "SparkCaptionCanvasPreview": SparkCaptionCanvasPreview,
    "SparkCaptionRunResults": SparkCaptionRunResults,
    "SparkCaptionWordReview": SparkCaptionWordReview,
    "SparkCaptionPartRewrite": SparkCaptionPartRewrite,
    "SparkCaptionTemplateStudio": SparkCaptionTemplateStudio,
    "SparkCaptionTemplateEditor": SparkCaptionTemplateEditor,
    "SparkCaptionWordingRules": SparkCaptionWordingRules,
    "SparkCaptionPlaceholderValues": SparkCaptionPlaceholderValues,
    "SparkCaptionEffectivePrompt": SparkCaptionEffectivePrompt,
    "SparkCaptionEvidence": SparkCaptionEvidence,
    "SparkCaptionVisionLoader": SparkCaptionVisionLoader,
    "SparkFirstCaptionVisionLoader": SparkFirstCaptionVisionLoader,
    "SparkPromptEnhancerLoader": SparkPromptEnhancerLoader,
    "SparkWriteEditPrompt": SparkWriteEditPrompt,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SparkFolderThemeOrganizer": "Organize Photos by Visual Similarity",
    "SparkFolderPhotoPrompts": "Folder Photos to Prompts (Spark)",
    "SparkFolderKandinskyUpscale": "Kandinsky Folder Upscale (Spark)",
    "SparkAnyPaintWorkingImage": "AnyPaint Working Image",
    "SparkSAMCoordinates": "Map SAM Points to Working Image",
    "SparkAnyPaintGrowMask": "Grow Combined SAM Mask",
    "SparkCheckedAnyPaintPrepare": "Prepare and Check AnyPaint Mask",
    "SparkKandinskyBatchResults": "Kandinsky Batch Results",
    "SparkCaptionCanvasPreview": "Dataset Preview",
    "SparkCaptionRunResults": "Caption Run Results",
    "SparkCaptionWordReview": "Caption Word Review",
    "SparkCaptionPartRewrite": "Caption Part Rephrase",
    "SparkCaptionTemplateStudio": "Caption Template",
    "SparkCaptionTemplateEditor": "Caption Template Editor",
    "SparkCaptionWordingRules": "Visible-only wording rules",
    "SparkCaptionPlaceholderValues": "Placeholders",
    "SparkCaptionEffectivePrompt": "Effective Caption Prompt",
    "SparkCaptionEvidence": "Caption Evidence (YOLO26, NudeNet, SigLIP 2)",
    "SparkCaptionVisionLoader": "Caption Vision Model",
    "SparkFirstCaptionVisionLoader": "First Caption Vision Model",
    "SparkPromptEnhancerLoader": "Prompt Enhancer Model (Native or GGUF)",
    "SparkWriteEditPrompt": "Write or Enhance Edit Prompt",
}

WEB_DIRECTORY = "./web"
