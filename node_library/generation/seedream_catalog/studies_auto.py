import json
import re

from .studies_models import describe_with_model


def build_reference_plan(selection, scene_instruction, reference_plan, captions):
    """Render planned roles using the original image numbers, in model-selected order."""
    try:
        plan = json.loads(reference_plan)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("The reference planner did not return valid JSON. Build the final prompt again.") from exc
    if not isinstance(plan, list) or not scene_instruction.strip():
        raise ValueError("The reference planner must return a scene brief and a list of reference assignments.")
    count = len(selection["files"])
    used = set()
    lines = [scene_instruction.strip()]
    for item in plan:
        if not isinstance(item, dict):
            raise ValueError("Each planned reference assignment must be an object.")
        index = item.get("image")
        wording = item.get("wording")
        detail = item.get("details", "")
        if type(index) is not int or not 1 <= index <= count or index in used:
            raise ValueError("Each planned reference must refer to a different selected image.")
        if not captions[f"caption_{index}"].strip():
            raise ValueError(f"Describe Image {index} before assigning it a role.")
        if (not isinstance(wording, str) or not wording.strip() or "{image}" not in wording or
                not isinstance(detail, str) or re.search(r"\b(?:image|photo|reference)\s*#?\d+", wording + " " + detail, re.I)):
            raise ValueError(f"Invalid role or detail for Image {index}. Build the final prompt again.")
        used.add(index)
        tag = f"Image {index}"
        lines.append(wording.strip().replace("{image}", tag))
        if detail.strip():
            lines.append(f"{tag} details: {detail.strip()}")
    unused = [f"Image {i}" for i in range(1, count + 1) if i not in used]
    if unused:
        lines.append("Do not use these attachments as references: " + ", ".join(unused) + ".")
    return "\n".join(lines)


class StudiesAssemble:
    CATEGORY = "Seedream"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("final_prompt",)

    @classmethod
    def INPUT_TYPES(cls):
        required = {"selection": ("SEEDREAM_SELECTION",), "model": ("STUDIES_MODEL",)}
        required.update({f"caption_{i}": ("STRING", {"forceInput": True}) for i in range(1, 11)})
        required.update(scene_instruction=("STRING", {"default": "", "multiline": True}),
                        instructions=("STRING", {"default": "", "multiline": True}),
                        max_tokens=("INT", {"default": 256, "min": 32, "max": 2048}))
        return {"required": required, "optional": {"reference_plan": ("STRING", {"forceInput": True})}}

    def build(self, selection, model, scene_instruction, instructions, max_tokens, reference_plan=None, **captions):
        if reference_plan is not None:
            return (build_reference_plan(selection, scene_instruction, reference_plan, captions),)
        lines = [scene_instruction] if scene_instruction.strip() else []
        scenes = set()
        for i, name in enumerate(selection["files"], 1):
            tag = f"Image {i}"
            note = selection.get("photoNotes", {}).get(name, {})
            scene = str(note.get("scene") or "")
            if scene:
                if scene in scenes:
                    raise ValueError(f"Scene {scene} is assigned more than once.")
                scenes.add(scene)
                title = selection.get("sceneTitles", {}).get(scene, "").strip()
                lines.append(f"{tag} · Scene {scene}" + (f" — {title}" if title else ""))
            rule = note.get("rule", {})
            wording = rule.get("wording", "Use {image} as a visual reference.")
            if not wording.strip():
                raise ValueError(f"Enter a reference instruction for {tag}.")
            instruction = wording.replace("{image}", tag) if "{image}" in wording else f"{tag} — {wording}"
            lines.append(instruction)
            mode = rule.get("contribution", "caption")
            if mode == "none":
                continue
            detail = captions[f"caption_{i}"]
            if not detail.strip():
                raise ValueError(f"Missing caption for {tag}.")
            if mode == "refine":
                detail = describe_with_model(model, f"Reference instruction: {instruction}\nCaption of this image: {detail}",
                    instructions + "\nReturn only a short description of details relevant to this reference instruction. Do not assign reference images or introduce details from other photos.", max_tokens)
            lines.append(f"{tag} details: {detail}")
        return ("\n".join(lines),)


class StudiesRunControls:
    CATEGORY = "Seedream"
    FUNCTION = "send"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("send_prompt",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"draft": ("STRING", {"forceInput": True})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Each queued batch item requests its own generated image.
        return float("nan")

    def send(self, draft):
        if not draft.strip():
            raise ValueError("The final prompt is empty.")
        return (draft,)
