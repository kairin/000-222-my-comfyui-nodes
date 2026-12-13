"""Create a single reference sheet with independent, repeatable image roles."""

import sys

ROLES = (
    "General reference", "Base image", "Character identity", "Face", "Hair",
    "Pose and action", "Clothing and accessories", "Object or product",
    "Background and setting", "Composition and framing", "Camera angle",
    "Lighting", "Color palette", "Visual style", "Material and texture",
    "Text or typography", "Custom", "Skip",
)
SLOTS = range(1, 11)
FOLDERS = ("folder_a", "folder_b", "folder_c")


def plan(inputs):
    refs = []
    for i in SLOTS:
        image = inputs.get(f"image_{i}")
        role = inputs.get(f"role_{i}", ROLES[0])
        if image is None or role == "Skip":
            continue
        if role not in ROLES:
            raise ValueError(f"Unknown reference role in slot {i}")
        if len(image) != 1:
            raise ValueError(f"Choose one image for slot {i}.")
        refs.append((i, role, image))
    if not refs:
        raise ValueError("Choose at least one reference and assign a role other than Skip.")
    return refs


GUIDES = {
    "General reference": "Use details relevant to the brief.",
    "Base image": "Keep the original scene and framing except for requested changes.",
    "Character identity": "Preserve distinctive facial proportions and identifying features.",
    "Face": "Match the facial features and expression.",
    "Hair": "Match the cut, texture and hair color.",
    "Pose and action": "Follow the body position, gesture and movement.",
    "Clothing and accessories": "Match the garments, fit, patterns and accessories.",
    "Object or product": "Preserve object shape, proportions and surface details.",
    "Background and setting": "Use the environment and scenery only.",
    "Composition and framing": "Match subject placement, crop and negative space.",
    "Camera angle": "Match viewpoint, camera height and perspective.",
    "Lighting": "Match light direction, softness, contrast and shadows.",
    "Color palette": "Use the dominant colors and their relative balance.",
    "Visual style": "Follow the medium, rendering technique and finish.",
    "Material and texture": "Match surface texture, reflectivity and finish.",
    "Text or typography": "Use the lettering style and layout. Follow the brief for wording.",
}


def directions(refs, labels, brief, character_groups=""):
    lines = [f"Create one continuous image from {len(refs)} labeled references. "
             "Use each panel only for its assigned purpose. Ignore unrelated details. "
             "Do not reproduce the grid, borders or cell labels."]
    if brief:
        lines.append(brief)
    identities = {}
    for (slot, role, _), label in zip(refs, labels, strict=True):
        if role == "Custom":
            if not brief:
                raise ValueError(f"Describe the role of slot {slot} in the edit brief.")
            guide = f"Follow the brief for slot {slot}."
        else:
            guide = GUIDES[role]
        if role == "Character identity":
            identities[str(slot)] = f"A{slot:02}"
        lines.append(f"{label} (slot {slot}) — {role}. {guide}")
    if character_groups.strip():
        seen = set()
        for number, group in enumerate(character_groups.split(";"), 1):
            ids = []
            for key in group.split(","):
                key = key.strip().lstrip("0")
                if key not in identities or key in seen:
                    raise ValueError("Group only active Character identity slots. Use each slot once.")
                seen.add(key)
                ids.append(identities[key])
            lines.append(f"Character {number}: use {', '.join(ids)} for the same person.")
        lines.append("Keep different characters distinct.")
    elif len(identities) > 1:
        lines.append(f"Use {', '.join(identities.values())} as views of the same person "
                     "unless the brief specifies separate characters.")
    return "\n".join(lines)


def replacement_target(refs, value, groups):
    roles = [role for _, role, _ in refs]
    if roles.count("Base image") != 1 or "Character identity" not in roles:
        raise ValueError("Replace character needs one Base image and at least one Character identity.")
    if ";" in groups:
        raise ValueError("Use references for a single replacement identity.")
    if not value.strip():
        return None
    try:
        left, top, right, bottom = map(int, value.replace(",", " ").split())
    except ValueError as exc:
        raise ValueError("Enter four coordinates: left top right bottom.") from exc
    if not (0 <= left < right <= 999 and 0 <= top < bottom <= 999):
        raise ValueError("Use ordered coordinates from 0 to 999 within the base image.")
    return left, top, right, bottom


def replace_prompt(refs, labels, brief, target):
    pairs = list(zip(refs, labels, strict=True))
    base = next(label for (_, role, _), label in pairs if role == "Base image")
    sources = [label for (_, role, _), label in pairs if role == "Character identity"]
    subject = f"the person inside {target}" if target else "the person specified in the brief or the main person"
    lines = [
        f"Use only the base photograph at {base} as the output scene. "
        f"Replace {subject} in that photograph with the identity shown in "
        + " and ".join(sources) + ".",
        "Use all identity references as views of one person. Match their facial features. "
        "Preserve the base pose, expression, clothing, framing, lighting, background and other people "
        "unless explicitly changed below. Return a single photograph without the reference grid.",
    ]
    if brief:
        lines.append(brief)
    for (slot, role, _), label in pairs:
        if role in ("Base image", "Character identity"):
            continue
        if role == "Custom" and not brief:
            raise ValueError(f"Describe slot {slot} in the brief.")
        lines.append(f"{label} (slot {slot}) — {role}. "
                     + GUIDES.get(role, f"Follow the brief for slot {slot}."))
    return "\n".join(lines)


class ReferenceSheet:
    CATEGORY = "image/references"
    FUNCTION = "assemble"
    RETURN_TYPES = ("STRING", "IMAGE", "IMAGE")
    RETURN_NAMES = ("prompt", "composite", "preview")
    DESCRIPTION = ("Assign any role to any slot. Repeat roles freely. "
                   "Folder selections replace individual inputs in A, B, C order. "
                   "For Custom, describe the slot number in the brief.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "edit_brief": ("STRING", {"multiline": True, "default": ""}),
                **{f"role_{i}": (list(ROLES),) for i in SLOTS},
            },
            "optional": {
                **{f"image_{i}": ("IMAGE", {"lazy": True}) for i in SLOTS},
                **{key: ("SEEDREAM_SELECTION", {"lazy": True}) for key in FOLDERS},
                "rewritten_brief": ("STRING", {"forceInput": True}),
                "experimental_coordinates": ("BOOLEAN", {"default": False,
                    "tooltip": "Include normalized photo bounds. Seedream 5.5 support is unverified."}),
                "character_groups": ("STRING", {"default": "",
                    "tooltip": "Character identity slots only. Example 1,2;4,5 groups two people. "
                               "Leave blank for one person unless the brief specifies otherwise."}),
                "edit_mode": (["General", "Replace character"], {
                    "tooltip": "Replace character always uses a clean sheet and bounding boxes. "
                               "Use one Base image and one or more Character identity photos."}),
                "target_bbox": ("STRING", {"default": "",
                    "tooltip": "Optional person box inside the base photo, from 0 to 999. "
                               "Enter left top right bottom, for example 100 50 450 950."}),
            },
        }

    def check_lazy_status(self, **inputs):
        pending = [key for key in FOLDERS if key in inputs and inputs[key] is None]
        if pending or any(inputs.get(key) is not None for key in FOLDERS):
            return pending
        return [f"image_{i}" for i in SLOTS if f"image_{i}" in inputs
                and inputs[f"image_{i}"] is None and inputs.get(f"role_{i}") != "Skip"]

    def assemble(self, edit_brief, rewritten_brief=None, **inputs):
        from .composite import make_composite

        folders = [inputs[key] for key in FOLDERS if inputs.get(key) is not None]
        if folders:
            from nodes import NODE_CLASS_MAPPINGS as registry

            if sum(len(folder["files"]) for folder in folders) > 10:
                raise ValueError("Choose at most ten photos across all folders.")
            loader = registry["SeedreamStudiesPhotos"]()
            images = [photo for folder in folders for photo in loader.load(folder, resize=False)
                      if photo is not None]
            for i in SLOTS:
                inputs[f"image_{i}"] = images[i-1] if i <= len(images) else None
        refs = plan(inputs)
        brief = (rewritten_brief or "").strip() or edit_brief.strip()
        groups = inputs.get("character_groups", "")
        box = inputs.get("target_bbox", "")
        if inputs.get("edit_mode") == "Replace character":
            target = replacement_target(refs, box, groups)
            sheet, preview, labels, region = make_composite(refs, True, clean=True, target=target)
            return replace_prompt(refs, labels, brief, region), sheet, preview
        if box.strip():
            raise ValueError("Choose Replace character to use target_bbox.")
        sheet, preview, labels = make_composite(refs, inputs.get("experimental_coordinates", False))
        return directions(refs, labels, brief, groups), sheet, preview


NODE_CLASS_MAPPINGS = {"SparkReferenceSheet": ReferenceSheet}
NODE_DISPLAY_NAME_MAPPINGS = {"SparkReferenceSheet": "Reference Sheet · Assign Roles"}

WEB_DIRECTORY = "./web"

_server = getattr(sys.modules.get("server"), "PromptServer", None)
if getattr(_server, "instance", None):
    from .estimate import register

    register(_server.instance.routes)
