"""Editable caption templates and prompt resolution."""

import json
import re
from textwrap import dedent


MODE_BLOCKS = """[[CHARACTER]]
Describe what changes between photographs: pose, expression, clothes, action, camera angle,
framing, surroundings, and light. Leave fixed identity traits out unless they are needed
to distinguish the training subject from another person.
[[/CHARACTER]]

[[STYLE]]
Describe the subject, action, composition, and scene content. Leave the shared rendering
style and recurring aesthetic out of the caption so the style trigger can represent them.
[[/STYLE]]

[[TRIGGER]]
Use the exact trigger "{trigger}" once in the caption. In Character mode, use it to refer
to the training subject. In Style mode, place it near the start and describe the scene normally.
[[/TRIGGER]]
"""


def prose_template(model, guidance, output):
    return (
        f"Write a dataset caption for {model}. Use only details supported by the image.\n\n"
        f"{dedent(guidance).strip()}\n\n"
        f"{MODE_BLOCKS}\n"
        f"Output: {output} Return only the caption, with no labels or explanations."
    )


PRESETS = {
    "Custom": "",
    "Krea 2": prose_template("Krea 2", """
        Start with the main subject, what they are doing, and how they occupy the frame.
        Describe nearby objects and then the setting, using spatial references when useful.
        Identify the viewpoint and framing, then the direction, quality, and color of light.
        Use concrete details of fabric, surfaces, expressions, and other visible textures.
        Describe the apparent medium accurately. Avoid invented camera settings, identity,
        and generic quality adjectives.
        """, "One natural-language paragraph with short, specific sentences."),
    "Qwen Image": prose_template("Qwen Image", """
        State the image's overall composition and the number and position of major subjects.
        Describe subjects, relationships, movements, and relative positions from foreground to
        background. Include relevant colors, materials, perspective, and lighting.
        For each legible sign or text area, quote the wording in its original script and
        describe its position, typography, and relationship to nearby elements.
        Keep spatial references consistent and avoid guessing obscured or unreadable text.
        """, "Coherent natural-language prose in visual order."),
    "FLUX": prose_template("FLUX", """
        Start with an explicit sentence about the subject and action. In the following sentences,
        relate the foreground, midground, and background to each other. Describe scale, framing,
        camera perspective, lighting and color in everyday language.
        Include visible material, texture and medium where they are useful. Quote readable text
        and locate it in the scene. Avoid keyword piles, quality scores and invented details.
        """, "One flowing paragraph in complete sentences."),
    "SDXL": prose_template("SDXL", """
        Lead with the primary subject, a few defining visible details, pose or action, and the
        visual medium. Follow with framing and perspective, scene, lighting, colors and important
        supporting details. Put salient attributes before minor details.
        Use compact visual phrases, keeping related words together. Remove redundant adjectives,
        unsupported artist names, camera settings, weights, and generic quality tags.
        """, "One comma-separated line of compact caption phrases."),
    "Ideogram 4": prose_template("Ideogram 4", """
        Start with the overall layout, then describe the image from left to right. Call out
        the focal point, major objects and characters, visual hierarchy, and background.
        For each text area, quote only legible words exactly in the original language and
        describe where the text sits, its scale, lettering and color.
        Describe the lighting, framing, apparent medium, and a few visibly dominant colors.
        """, "One plain-text paragraph, written as a generation prompt."),
    "ERNIE Image": prose_template("ERNIE Image", """
        Describe the main subject and frame, then build the picture in the order a viewer sees it.
        Be explicit about relationships, relative placement, layers, materials, lighting, and
        color. In design-heavy images, describe grids, margins, hierarchy, panels and alignment.
        Preserve exact legible text. Say which region contains it and describe its typography,
        relative scale, and placement. Leave out text that cannot be read.
        """, "Specific natural-language sentences in scene order."),
    "Boogu Image": prose_template("Boogu Image", """
        Identify the type of image and primary subjects. Describe actions, where important
        objects appear, framing, camera angle, setting, colors, depth, textures and visible medium.
        Preserve legible Chinese or English text in its original writing and specify where
        it appears. Use clear positional language for changes in scale and placement.
        Describe the photo as it appears today, without adding image-edit instructions.
        """, "One concise descriptive paragraph."),
    "Pony": prose_template("Pony", """
        Use a Danbooru-like vocabulary for visible features, with subject count and key subject
        tags first. Follow with pose, action, visible clothing, expression, framing, viewpoint,
        setting, background, and medium. Use conventional tag names when you are sure of them,
        and short plain phrases otherwise. Keep tags distinct, describe each visible subject,
        and omit unsupported source, rating, and score tags.
        """, "A single comma-separated line of visual tags."),
    "Illustrious": prose_template("Illustrious", """
        Use recognizable Danbooru-style tags. Begin with subject count and prominent visual
        attributes, then describe clothing, pose, expression, interaction and notable objects.
        Add composition, viewpoint, background, colors, lighting and visible illustration medium.
        Use short natural phrases when a traditional tag would be ambiguous. Avoid unsupported
        identities, artist names, and quality scores.
        """, "A single comma-separated line of concise tags or phrases."),
    "MOSS Image": prose_template("MOSS Image", """
        Introduce the overall scene and describe its layout in spatial order. Relate key
        elements by location, size, interaction, perspective and distance, then describe
        the lighting, background and material qualities.
        When the image contains legible text, quote it precisely and describe how it is
        laid out, aligned and styled. Keep the caption about the source image and avoid
        invented content or unsupported technical details.
        """, "A detailed, coherent plain-text caption."),
    "Z-Image": prose_template("Z-Image", """
        Begin with the subject and action. Describe the framing and viewpoint, the subject's
        relationship to nearby objects, and the shape and depth of the environment.
        Use concrete color, light, texture, and material details. When visible, include the
        apparent medium and photographic or illustration characteristics. Quote legible text
        only and identify its position if it is important to the scene.
        """, "One clear natural-language paragraph."),
}

IDEOGRAM_JSON_KEY = "Ideogram 4 JSON"
IDEOGRAM_JSON = """Write a structured caption for an Ideogram 4 training image. Use only visible information.
Return a single valid JSON object. Use the actual image aspect ratio as a width:height string.
Include a scene-level description, a breakdown of visible elements, and a global style description.

Describe the composition from left to right. Give each character, key object or legible text
region its own element, ordered by left edge. Give each element a rectangle in this order:
[left, top, right, bottom]. Normalize each coordinate to the full image on a 0 to 1000 scale.
The top-left of the image is [0, 0]. Use four ordered numbers and keep boxes on the image.

For a text region, set "type" to "text", give the exact readable wording in "text", and use
"desc" to describe typography and placement. Omit the text region if its wording is unreadable.
For an object or character, set "type" to "obj", describe that element alone in "desc", and
give up to five relevant colors as #RRGGBB strings in "color_palette". Keep information
about interactions and overall lighting in the scene-level description.

Use this structure. The example values only show the format.
{
  "aspect_ratio": "4:3",
  "high_level_description": "Describe the whole scene and the lighting.",
  "compositional_deconstruction": {
    "background": "Describe the background in spatial order.",
    "elements": [
      {"type": "text", "bbox": [110, 120, 290, 210], "desc": "White lettering on a small label", "text": "Example"},
      {"type": "obj", "bbox": [330, 160, 790, 920], "desc": "The main object and how it is lit", "color_palette": ["#C99962"]}
    ]
  },
  "style_description": {
    "medium": "Visible medium",
    "aesthetics": "Visible aesthetic",
    "lighting": "Light direction, quality, and colors",
    "photo": "Framing and viewpoint, where relevant",
    "color_palette": ["#C99962", "#F4F3EE"]
  }
}

Use an empty elements list if no regions are useful. Return valid JSON only, with no surrounding markup.
""" + "\n" + MODE_BLOCKS

BLOCK = re.compile(r"\[\[(CHARACTER|STYLE|TRIGGER)\]\](.*?)\[\[/\1\]\]", re.DOTALL)
BLOCK_MARKER = re.compile(r"\[\[/?(?:CHARACTER|STYLE|TRIGGER)\]\]")
PLACEHOLDER = re.compile(r"\{\{([A-Za-z][A-Za-z0-9_]{0,63})\}\}|\{trigger\}", re.IGNORECASE)

MODE_GUIDANCE = {
    "Character": "For this character LoRA, focus on variable pose, clothing, framing, scene, and lighting.",
    "Style": "For this style LoRA, describe the subjects and scene and leave out the shared style.",
}


def select_template(preset, custom, default_custom, structured, stored_templates):
    if preset == "Custom":
        return preset, custom, default_custom
    overrides = json.loads(stored_templates)
    if not isinstance(overrides, dict) or any(
        not isinstance(value, str) for value in overrides.values()
    ):
        raise ValueError("Invalid caption template overrides.")
    key = IDEOGRAM_JSON_KEY if structured else preset
    default = IDEOGRAM_JSON if structured else PRESETS[preset]
    return key, overrides.get(key, default), default


def add_caption_context(template, sentence, visibility_rules):
    sections = [template]
    sentence = sentence.strip()
    if sentence:
        sections.append("Use this reference description to identify details you can verify in the photo.\n" + sentence)
    visibility_rules = visibility_rules.strip()
    if visibility_rules:
        sections.append(
            "Apply these wording rules only when the named feature is clearly visible in the photo. "
            "The rules describe preferred terms for features that may be present. "
            "Omit obscured, absent, or ambiguous features.\n" + visibility_rules
        )
    return "\n\n".join(sections)


AUTO_DETAILS = "AUTO_DETAILS"
RESERVED_PLACEHOLDERS = {"PROJECT_TRIGGER", AUTO_DETAILS}


def template_placeholders(template):
    return list(dict.fromkeys(
        name.upper() for name in PLACEHOLDER.findall(template)
        if name and name.upper() not in RESERVED_PLACEHOLDERS
    ))


def read_placeholder_values(stored_values):
    values = json.loads(stored_values)
    if not isinstance(values, dict) or any(not isinstance(value, str) for value in values.values()):
        raise ValueError("Invalid placeholder values.")
    return {name.upper(): value.strip() for name, value in values.items() if value.strip()}


def select_mode_blocks(template, lora_type, trigger):
    mode = lora_type.upper()
    seen = set()

    def keep_block(match):
        section, body = match.groups()
        seen.add(section)
        return body.strip() if section == mode or section == "TRIGGER" and trigger else ""

    instruction = BLOCK.sub(keep_block, template)
    if BLOCK_MARKER.search(instruction):
        raise ValueError("Close each template block with the matching closing marker.")
    return instruction, seen


def photo_placeholder_names(template, lora_type, trigger_word, manual_values, *, trigger_subject=""):
    active, _ = select_mode_blocks(template, lora_type, "" if trigger_subject else trigger_word.strip())
    return [name for name in template_placeholders(active) if name not in manual_values]


def make_instruction(
    template, lora_type, trigger_word, stored_values="{}", *,
    draft=False, photo_values=None, extra_details=None, trigger_subject="",
):
    trigger = trigger_word.strip()
    subject = trigger_subject.strip() if lora_type == "Character" and trigger else ""
    mode = lora_type.upper()
    instruction, seen = select_mode_blocks(template, lora_type, "" if subject else trigger)
    values = (photo_values or {}) | read_placeholder_values(stored_values)
    missing = [name for name in template_placeholders(instruction) if not values.get(name)]
    if missing and not draft:
        raise ValueError("Fill in the placeholder inputs: " + ", ".join(missing) + ".")
    names = [name.upper() for name in PLACEHOLDER.findall(instruction)]
    has_trigger = any(not name or name == "PROJECT_TRIGGER" for name in names)
    inline_details = AUTO_DETAILS in names
    if inline_details and extra_details is None and not draft:
        raise ValueError("Turn on Auto placeholders to use {{AUTO_DETAILS}}.")
    details_text = "\n".join(f"- {name.replace('_', ' ').title()}: {value}" for name, value in (extra_details or {}).items())

    def replace_placeholder(match):
        name = (match[1] or "PROJECT_TRIGGER").upper()
        if name == "PROJECT_TRIGGER":
            return trigger
        if name == AUTO_DETAILS:
            if extra_details is None:
                return match[0]
            return details_text or "No additional visible details."
        return values.get(name, match[0])

    instruction = PLACEHOLDER.sub(replace_placeholder, instruction)
    instruction = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", instruction).strip()
    if not instruction:
        raise ValueError("Enter instructions for the selected caption template.")
    if lora_type in MODE_GUIDANCE and mode not in seen:
        instruction += "\n\n" + MODE_GUIDANCE[lora_type]
    if subject:
        instruction += (
            f'\n\nThe exact trigger "{trigger}" names only this character: {subject}. '
            "Identify that person from the visible scene. Use the trigger once, in the same phrase "
            "that identifies that character. Describe other people in separate phrases. "
            "If the intended character is absent or unclear, leave the trigger out. "
            "Follow this assignment wherever the template mentions the trigger."
        )
    elif trigger and not has_trigger:
        instruction += f'\n\nInclude the exact trigger "{trigger}" in the caption.'
    if details_text and not inline_details:
        instruction += "\n\nOptional visible observations for the caption:\n" + details_text
    return instruction
