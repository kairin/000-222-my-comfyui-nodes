"""Prepare explicitly ordered reference edits for the Seedream generator."""

from .studies_photos import StudiesPhotos

TRACKS = (
    ("base", 3, "base image and composition"),
    ("character", 3, "character identity and facial features"),
    ("clothing", 4, "clothing and accessories"),
)
SLOTS = tuple(f"{track}_{index}" for track, count, _ in TRACKS for index in range(1, count + 1))

PRESETS = {
    "Clothing only": ("Replace clothing and associated accessories using the clothing track. Preserve the base setting, pose, framing and lighting.", ("clothing",)),
    "Character only": ("Replace character identity using the character track. Preserve the base outfit, pose, setting, framing and lighting.", ("character",)),
    "Character and clothing": ("Replace character identity and clothing using their respective tracks. Preserve the base pose, setting, framing and lighting.", ("character", "clothing")),
    "Custom edit": ("Apply the edit brief while preserving other visible details from the base image.", ()),
}


class SeedreamEditTracks:
    CATEGORY = "Seedream"
    FUNCTION = "assemble"
    RETURN_TYPES = ("STRING",) + ("IMAGE",) * 10
    RETURN_NAMES = ("prompt",) + tuple(f"image_{index}" for index in range(1, 11))
    DESCRIPTION = "Orders references by Base, Character and Clothing, and numbers prompt roles from the actual attachments."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "change": (list(PRESETS), {"default": "Character and clothing"}),
                "edit_brief": ("STRING", {"default": "", "multiline": True, "forceInput": False}),
            },
            "optional": {
                **{name: ("IMAGE", {"lazy": True}) for name in SLOTS},
                **{f"{track}_folder": ("SEEDREAM_SELECTION", {"lazy": True}) for track, _, _ in TRACKS},
                "rewritten_brief": ("STRING", {"forceInput": True}),
            },
        }

    def check_lazy_status(self, change, edit_brief, rewritten_brief=None, **inputs):
        _, needed = PRESETS[change]
        allowed = {"base", "character", "clothing"} if change == "Custom edit" else {"base", *needed}
        folders = [f"{track}_folder" for track in allowed]
        # Resolve connected folder pickers before requesting individual photo slots.
        pending = [name for name in folders if name in inputs and inputs[name] is None]
        if pending:
            return pending
        return [
            name for name in SLOTS
            if (track := name.rsplit("_", 1)[0]) in allowed
            and inputs.get(f"{track}_folder") is None and name in inputs and inputs[name] is None
        ]

    def _prepare(self, change, edit_brief, rewritten_brief, images, *, composite=False):
        _, needed = PRESETS[change]
        allowed = {"base", "character", "clothing"} if change == "Custom edit" else {"base", *needed}
        for track, capacity, _ in TRACKS:
            selection = images.get(f"{track}_folder")
            if track not in allowed or selection is None:
                continue
            if not 1 <= len(selection["files"]) <= capacity:
                raise ValueError(f"Select one to {capacity} photos in the {track} folder picker.")
            photos = StudiesPhotos().load(selection, resize=not composite)
            for slot, image in enumerate(photos[:capacity], 1):
                images[f"{track}_{slot}"] = image
        if images.get("base_1") is None:
            raise ValueError("Choose a primary base image or enable the Base folder picker.")
        instruction = PRESETS[change][0]
        brief = (rewritten_brief or "").strip() or edit_brief.strip()
        if change == "Custom edit" and not brief:
            raise ValueError("Enter an edit brief for Custom edit.")
        for track in needed:
            if not any(images.get(name) is not None for name in SLOTS if name.startswith(track + "_")):
                raise ValueError(f"The {change} preset needs an enabled {track} reference.")

        references = []
        for track, count, role in TRACKS:
            if track not in allowed:
                continue
            for slot in range(1, count + 1):
                image = images.get(f"{track}_{slot}")
                if image is None:
                    continue
                if len(image) != 1:
                    raise ValueError(f"{track.title()} slot {slot} needs one image.")
                references.append((track, slot, role, image))
        return instruction, brief, references

    def assemble(self, change, edit_brief, rewritten_brief=None, **images):
        instruction, brief, references = self._prepare(change, edit_brief, rewritten_brief, images)
        directions = []
        for index, (track, slot, role, _) in enumerate(references, 1):
            if track == "base" and slot == 1:
                directions.append(f"Edit Image {index}, the primary base image.")
            else:
                directions.append(f"Use Image {index} for {role} only.")
        prompt = "\n".join(item for item in (instruction, brief, *directions) if item)
        return (prompt, *(image for _, _, _, image in references), *([None] * (10 - len(references))))


class SeedreamCompositeEditTracks(SeedreamEditTracks):
    RETURN_TYPES = ("STRING", "IMAGE", "IMAGE")
    RETURN_NAMES = ("prompt", "composite", "preview")
    DESCRIPTION = "Combines the active Base, Character and Clothing references into one labeled sheet and maps each cell in the prompt."

    def assemble(self, change, edit_brief, rewritten_brief=None, **images):
        from .composite import make_composite

        instruction, brief, references = self._prepare(change, edit_brief, rewritten_brief, images, composite=True)
        composite, preview, labels = make_composite([image for _, _, _, image in references])
        directions = []
        for label, (track, slot, role, _) in zip(labels, references):
            if track == "base" and slot == 1:
                directions.append(f"Edit cell {label} (Base 1), the primary base photograph and composition.")
            else:
                directions.append(f"Use cell {label} ({track.title()} {slot}) for {role} only.")
        output = (
            "Generate exactly one continuous, edge-to-edge photograph with a single coherent scene and framing. "
            "The attached labeled grid is a reference sheet. Use its cells only according to the map below. "
            "Never reproduce the grid, collage, contact sheet, panels, tiles, seams, split screen, borders, "
            "gutters, padding, or cell labels in the output."
        )
        prompt = "\n".join(item for item in (output, instruction, brief, *directions) if item)
        return prompt, composite, preview
