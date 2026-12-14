"""Graph definition for Auto Remove-Replace (v1 structure with profile inputs)."""

from __future__ import annotations

import pathlib
from typing import Any

PROMPTS_DIR = pathlib.Path(__file__).resolve().parent / "prompts"
SUBGRAPH_ID = "d23c2f3a-7a49-4234-b809-fc42b330a826"
WORKFLOW_ID = "7f4c8e2a-91d3-4b6e-a5c1-0a07e2d1c002"
EXPECTED_COUNTS = (4, 3)

NOTE = """# Ideogram 4.6 · Auto Remove / Replace / Anatomy

**What you type:** boxes 2 and 3 (and 4 for an anatomy reference). Nothing else.

- **REMOVE** — one item per line. Loose words are fine ("the thing on the table").
- **REPLACE** — `old > new`. Without `>` the model picks a fitting replacement.
- **Anatomy** — turn on step 4, load a reference and an optional label. llama.cpp describes the reference and finds the body area in your photo that should receive it. The mask is that area, grown for room.

**What happens:** llama.cpp reads the photo and your lists, rewrites vague words into concrete nouns, decides which items are small enough for a fast fill and which need a generative edit, and writes the edit instruction. SAM 3.1 finds each item. Small removals use LaMa. Everything else is done in one Ideogram 4.6 pass, then Snapback restores every pixel outside the mask.

**Before you trust a run:** read *Planner notes*, then look at the two *Check* previews. If an item was missed, reword it in the box or raise the mask grow.

**Empty lists are skipped.** Nothing runs for a lane you leave blank.
"""

SUBGRAPH_DEFINITIONS = [
    {
        "config": {},
        "extra": {},
        "groups": [],
        "id": "d23c2f3a-7a49-4234-b809-fc42b330a826",
        "inputNode": {"bounding": [-260, 200, 300, 88], "id": -10},
        "inputs": [
            {
                "id": "2f2739d3-1b68-486e-a8fd-07875b56f454",
                "linkIds": [61],
                "name": "saved_images",
                "pos": [0, 0],
                "type": "IMAGE",
            }
        ],
        "links": [
            {
                "id": 61,
                "origin_id": -10,
                "origin_slot": 0,
                "target_id": 30,
                "target_slot": 0,
                "type": "IMAGE",
            },
            {
                "id": 60,
                "origin_id": 30,
                "origin_slot": 1,
                "target_id": 31,
                "target_slot": 0,
                "type": "STRING",
            },
            {
                "id": 62,
                "origin_id": 30,
                "origin_slot": 0,
                "target_id": 34,
                "target_slot": 0,
                "type": "STRING",
            },
            {
                "id": 63,
                "origin_id": 30,
                "origin_slot": 2,
                "target_id": 35,
                "target_slot": 0,
                "type": "STRING",
            },
            {
                "id": 90,
                "origin_id": 30,
                "origin_slot": 0,
                "target_id": -20,
                "target_slot": 0,
                "type": "STRING",
            },
            {
                "id": 91,
                "origin_id": 30,
                "origin_slot": 1,
                "target_id": -20,
                "target_slot": 1,
                "type": "STRING",
            },
            {
                "id": 92,
                "origin_id": 30,
                "origin_slot": 2,
                "target_id": -20,
                "target_slot": 2,
                "type": "STRING",
            },
        ],
        "name": "Civitai · Format saved PNG",
        "nodes": [
            {
                "flags": {},
                "id": 30,
                "inputs": [
                    {"link": 61, "name": "images", "type": "IMAGE"},
                    {
                        "link": None,
                        "name": "positive_prompt",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {
                        "link": None,
                        "name": "negative_prompt",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {
                        "link": None,
                        "name": "prompt_enhancer",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {
                        "link": None,
                        "name": "first_prompt",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {"link": None, "name": "model", "shape": 7, "type": "STRING"},
                    {
                        "link": None,
                        "name": "generated_text",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {
                        "link": None,
                        "name": "generation_prompt",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {
                        "link": None,
                        "name": "base_positive",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {
                        "link": None,
                        "name": "base_negative",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {
                        "link": None,
                        "name": "refiner_positive",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {
                        "link": None,
                        "name": "refiner_negative",
                        "shape": 7,
                        "type": "STRING",
                    },
                    {
                        "link": None,
                        "name": "caption_report",
                        "shape": 7,
                        "type": "STRING",
                    },
                ],
                "mode": 0,
                "order": 9,
                "outputs": [
                    {"links": [62, 90], "name": "details", "type": "STRING"},
                    {"links": [60, 91], "name": "report", "type": "STRING"},
                    {"links": [63, 92], "name": "civitai_parameters", "type": "STRING"},
                ],
                "pos": [150, 160],
                "properties": {"Node name for S&R": "SparkCivitaiExport"},
                "shape": 1,
                "size": [440, 520],
                "type": "SparkCivitaiExport",
            },
            {
                "flags": {},
                "id": 31,
                "inputs": [{"link": 60, "name": "source", "type": "*"}],
                "mode": 0,
                "order": 10,
                "outputs": [{"links": None, "name": "STRING", "type": "STRING"}],
                "pos": [700, 250],
                "properties": {"Node name for S&R": "PreviewAny"},
                "shape": 1,
                "size": [630, 1040],
                "title": "01 · What the Civitai copy includes",
                "type": "PreviewAny",
                "widgets_values": [],
                "widgets_values_named": {},
            },
            {
                "bgcolor": "#152f43",
                "color": "#194461",
                "flags": {},
                "id": 32,
                "inputs": [],
                "mode": 0,
                "order": 2,
                "outputs": [],
                "pos": [150, -1041],
                "properties": {},
                "size": [1258, 1066],
                "title": "Process map · Save PNG then format a Civitai copy",
                "type": "MarkdownNote",
                "widgets_values": [
                    (
                        "[Open full "
                        "diagram](/extensions/spark_node_details/maps/civitai-export.svg?v=3) "
                        "· Connect native Save Image directly. The formatter creates local "
                        "copies only.\n"
                        "\n"
                        "![How the Civitai copy is "
                        "made](/extensions/spark_node_details/maps/civitai-export.svg?v=3)"
                    )
                ],
                "widgets_values_named": {
                    "text": "[Open full "
                    "diagram](/extensions/spark_node_details/maps/civitai-export.svg?v=3) "
                    "· Connect native Save Image directly. The formatter "
                    "creates local copies only.\n"
                    "\n"
                    "![How the Civitai copy is "
                    "made](/extensions/spark_node_details/maps/civitai-export.svg?v=3)"
                },
            },
            {
                "flags": {},
                "id": 34,
                "inputs": [{"link": 62, "name": "source", "type": "*"}],
                "mode": 0,
                "order": 11,
                "outputs": [{"links": None, "name": "STRING", "type": "STRING"}],
                "pos": [1410, 145],
                "properties": {"Node name for S&R": "PreviewAny"},
                "shape": 1,
                "size": [605, 440],
                "title": "03 · File details (JSON)",
                "type": "PreviewAny",
                "widgets_values": [],
                "widgets_values_named": {},
            },
            {
                "flags": {},
                "id": 35,
                "inputs": [{"link": 63, "name": "source", "type": "*"}],
                "mode": 0,
                "order": 12,
                "outputs": [{"links": None, "name": "STRING", "type": "STRING"}],
                "pos": [1410, 695],
                "properties": {"Node name for S&R": "PreviewAny"},
                "shape": 1,
                "size": [690, 595],
                "title": "02 · Civitai parameters · exact PNG text",
                "type": "PreviewAny",
                "widgets_values": [],
                "widgets_values_named": {},
            },
        ],
        "outputNode": {"bounding": [2270, 180, 230, 156], "id": -20},
        "outputs": [
            {
                "id": "3c16b64d-2cbe-474c-8cf4-4dd021ea0f5e",
                "linkIds": [90],
                "name": "details",
                "pos": [0, 0],
                "type": "STRING",
            },
            {
                "id": "e7fe1d68-f8b4-4a86-9898-a8f4af530bdc",
                "linkIds": [91],
                "name": "report",
                "pos": [0, 0],
                "type": "STRING",
            },
            {
                "id": "e41baaab-1b1e-40c9-93e2-45681e039847",
                "linkIds": [92],
                "name": "parameters",
                "pos": [0, 0],
                "type": "STRING",
            },
        ],
        "revision": 0,
        "state": {
            "lastGroupId": 0,
            "lastLinkId": 92,
            "lastNodeId": 35,
            "lastRerouteId": 0,
        },
        "version": 1,
        "widgets": [],
    }
]


def build_graph(builder: Any, profile: dict[str, Any]) -> None:
    off_txt = (PROMPTS_DIR / "planner_off.txt").read_text(encoding="utf-8")
    on_txt = (PROMPTS_DIR / "planner_on.txt").read_text(encoding="utf-8")
    sys_desc = (PROMPTS_DIR / "describe.txt").read_text(encoding="utf-8").strip()

    for sg in SUBGRAPH_DEFINITIONS:
        builder.add_subgraph_definition(sg)

    # Expand COMFY_AUTOGROW_V3 slots for ReferenceMultiLatent in memory
    ref_cat = builder.catalogue.get("ReferenceMultiLatent")
    if ref_cat is not None:
        existing_names = {inp["name"] for inp in ref_cat.get("inputs", [])}
        for slot_name in ("images.image0", "images.image1"):
            if slot_name not in existing_names:
                ref_cat["inputs"].append(
                    {
                        "name": slot_name,
                        "type": "IMAGE",
                        "widget": False,
                        "required": False,
                    }
                )

    n = builder.n
    group = builder.group

    model = profile["planner_model"]
    photo = profile["photo"]
    anat = profile["anatomy_reference"]

    # ---------------- Models ----------------
    n(
        "unet",
        "UNETLoader",
        "Ideogram 4.6 diffusion model",
        (0, 100),
        (360, 90),
        {"unet_name": profile["unet"], "weight_dtype": "default"},
    )
    n(
        "clip",
        "CLIPLoader",
        "Qwen3-VL encoder (NAS)",
        (0, 250),
        (360, 110),
        {
            "clip_name": profile["text_encoder"],
            "type": "ideogram4",
            "device": "default",
        },
    )
    n(
        "vae",
        "VAELoader",
        "FLUX.2 VAE",
        (0, 420),
        (360, 80),
        {"vae_name": profile["vae"]},
    )
    n(
        "sam",
        "CheckpointLoaderSimple",
        "SAM 3.1 detector",
        (0, 560),
        (360, 100),
        {"ckpt_name": profile["detector_checkpoint"]},
    )
    group("Models", ["unet", "clip", "vae", "sam"])

    # ---------------- User inputs ----------------
    x = 500
    n("photo", "LoadImage", "1 · Photo to edit", (x, 100), (380, 420), {"image": photo})
    n(
        "remove_txt",
        "PrimitiveStringMultiline",
        "2 · REMOVE  (one item per line, loose words are fine)",
        (x, 560),
        (380, 170),
        {"value": profile["remove_example"]},
    )
    n(
        "replace_txt",
        "PrimitiveStringMultiline",
        "3 · REPLACE  (old > new, or just the old item)",
        (x, 770),
        (380, 170),
        {"value": profile["replace_example"]},
    )
    n(
        "use_anat",
        "PrimitiveBoolean",
        "Anatomy from reference",
        (x, 980),
        (380, 60),
        {"value": False},
    )
    n(
        "anat_img",
        "LoadImage",
        "Anatomy reference",
        (x, 1080),
        (380, 420),
        {"image": anat},
    )
    n(
        "anat_label",
        "PrimitiveStringMultiline",
        "Anatomy note (optional)",
        (x, 1540),
        (380, 110),
        {"value": ""},
    )
    n(
        "note",
        "MarkdownNote",
        "How this works",
        (500, -520),
        (600, 520),
        {"text": NOTE},
        color=("#222", "#000"),
    )
    n(
        "fill_clutter",
        "PrimitiveBoolean",
        "Use fast fill for background clutter",
        (0, 0),
        (380, 60),
        {"value": False},
    )
    n(
        "use_painted",
        "PrimitiveBoolean",
        "Use painted area for anatomy",
        (0, 0),
        (380, 60),
        {"value": False},
    )
    group(
        "Your inputs  -  only these need typing",
        [
            "photo",
            "remove_txt",
            "replace_txt",
            "fill_clutter",
            "use_anat",
            "anat_img",
            "anat_label",
            "use_painted",
            "note",
        ],
        "#3f9e5e",
    )

    # ---------------- Working images ----------------
    x = 1000
    n(
        "work",
        "ImageScaleToTotalPixels",
        "Working size (megapixels)",
        (x, 100),
        (330, 130),
        {"upscale_method": "lanczos", "megapixels": 2.0, "resolution_steps": 1},
        {"image": ("photo", 0)},
    )
    n(
        "plan_img",
        "ImageScaleToTotalPixels",
        "Small copy for the language model",
        (x, 270),
        (330, 130),
        {"upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 1},
        {"image": ("photo", 0)},
    )
    n(
        "anat_small",
        "ImageScaleToTotalPixels",
        "Anatomy reference, working size",
        (x, 1080),
        (330, 130),
        {"upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 1},
        {"image": ("anat_img", 0)},
    )

    # ---------------- Planner (llama.cpp) ----------------
    x = 1400
    n(
        "anat_desc",
        "LlamaCppChat",
        "llama.cpp · describe the anatomy reference",
        (x, 1080),
        (380, 420),
        {
            "model": model,
            "prompt": "",
            "instructions": sys_desc,
            "max_tokens": 600,
            "temperature": 0.1,
            "max_continuations": 0,
        },
        {"image": ("anat_small", 0), "prompt": ("anat_label", 0)},
    )
    n(
        "none_txt",
        "PrimitiveStringMultiline",
        "Placeholder when no reference",
        (x, 1540),
        (380, 90),
        {"value": "none"},
    )
    n(
        "anat_sw",
        "ComfySwitchNode",
        "Reference description, or none",
        (x, 1670),
        (380, 80),
        {"switch": False},
        {
            "switch": ("use_anat", 0),
            "on_true": ("anat_desc", 0),
            "on_false": ("none_txt", 0),
        },
        mt="STRING",
    )
    n(
        "pv_anat_desc",
        "PreviewAny",
        "Anatomy description",
        (0, 0),
        (380, 130),
        {},
        {"source": ("anat_sw", 0)},
    )

    n(
        "p1",
        "StringConcatenate",
        "Build planner request 1",
        (x, 100),
        (330, 130),
        {"string_a": "REMOVE:\n", "string_b": "", "delimiter": ""},
        {"string_b": ("remove_txt", 0)},
    )
    n(
        "p2",
        "StringConcatenate",
        "Build planner request 2",
        (x, 260),
        (330, 130),
        {"string_a": "", "string_b": "\n\nREPLACE (old > new):\n", "delimiter": ""},
        {"string_a": ("p1", 0)},
    )
    n(
        "p3",
        "StringConcatenate",
        "Build planner request 3",
        (x, 420),
        (330, 130),
        {"string_a": "", "string_b": "", "delimiter": ""},
        {"string_a": ("p2", 0), "string_b": ("replace_txt", 0)},
    )
    n(
        "p4",
        "StringConcatenate",
        "Build planner request 4",
        (x, 580),
        (330, 130),
        {
            "string_a": "",
            "string_b": "\n\nANATOMY NOTE FROM USER (what it is / where it goes; may be empty; ignore if ANATOMY REFERENCE is none):\n",
            "delimiter": "",
        },
        {"string_a": ("p3", 0)},
    )
    n(
        "p4b",
        "StringConcatenate",
        "Build planner request 5",
        (x, 740),
        (330, 130),
        {"string_a": "", "string_b": "", "delimiter": ""},
        {"string_a": ("p4", 0), "string_b": ("anat_label", 0)},
    )
    n(
        "p4c",
        "StringConcatenate",
        "Build planner request 6",
        (x, 900),
        (330, 130),
        {"string_a": "", "string_b": "\n\nANATOMY REFERENCE:\n", "delimiter": ""},
        {"string_a": ("p4b", 0)},
    )
    n(
        "p5",
        "StringConcatenate",
        "Build planner request 7",
        (x, 1060),
        (330, 130),
        {"string_a": "", "string_b": "", "delimiter": ""},
        {"string_a": ("p4c", 0), "string_b": ("anat_sw", 0)},
    )

    x = 1800
    n(
        "plan_off_txt",
        "PrimitiveStringMultiline",
        "Planner prompt (fast fill off)",
        (0, 0),
        (330, 120),
        {"value": off_txt},
    )
    n(
        "plan_on_txt",
        "PrimitiveStringMultiline",
        "Planner prompt (fast fill on)",
        (0, 0),
        (330, 120),
        {"value": on_txt},
    )
    n(
        "plan_prompt_sw",
        "ComfySwitchNode",
        "Planner prompt selector",
        (0, 0),
        (330, 80),
        {"switch": False},
        {
            "switch": ("fill_clutter", 0),
            "on_false": ("plan_off_txt", 0),
            "on_true": ("plan_on_txt", 0),
        },
        mt="STRING",
    )
    n(
        "remove_asked",
        "RegexMatch",
        "Remove list has content?",
        (0, 0),
        (300, 130),
        {
            "string": "",
            "regex_pattern": r"[^\s,]",
            "case_insensitive": True,
            "multiline": False,
            "dotall": False,
        },
        {"string": ("remove_txt", 0)},
    )
    n(
        "replace_asked",
        "RegexMatch",
        "Replace list has content?",
        (0, 0),
        (300, 130),
        {
            "string": "",
            "regex_pattern": r"[^\s,]",
            "case_insensitive": True,
            "multiline": False,
            "dotall": False,
        },
        {"string": ("replace_txt", 0)},
    )
    n(
        "asked",
        "ComfyOrNode",
        "Anything asked?",
        (0, 0),
        (260, 90),
        {},
        {
            "values.value0": ("remove_asked", 0),
            "values.value1": ("replace_asked", 0),
            "values.value2": ("use_anat", 0),
        },
    )
    n(
        "empty_str",
        "PrimitiveString",
        "Empty target",
        (0, 0),
        (300, 80),
        {"value": ""},
    )
    n(
        "plan",
        "LlamaCppChat",
        "llama.cpp · PLAN the edit (reads photo + your lists)",
        (x, 100),
        (420, 520),
        {
            "model": model,
            "prompt": "",
            "max_tokens": 1500,
            "temperature": 0.1,
            "max_continuations": 0,
        },
        {
            "image": ("plan_img", 0),
            "prompt": ("p5", 0),
            "instructions": ("plan_prompt_sw", 0),
        },
    )
    n(
        "raw_sw",
        "ComfySwitchNode",
        "Planner raw answer (lazy)",
        (0, 0),
        (330, 80),
        {"switch": False},
        {
            "switch": ("asked", 0),
            "on_false": ("empty_str", 0),
            "on_true": ("plan", 0),
        },
        mt="STRING",
    )
    n(
        "pv_raw",
        "PreviewAny",
        "Planner: raw answer",
        (0, 0),
        (380, 130),
        {},
        {"source": ("raw_sw", 0)},
    )
    n(
        "j_lama",
        "JsonExtractString",
        "small removals (fast fill)",
        (x, 680),
        (330, 80),
        {"key": "lama_targets"},
        {"json_string": ("raw_sw", 0)},
    )
    n(
        "j_edit",
        "JsonExtractString",
        "generative edits",
        (x, 800),
        (330, 80),
        {"key": "edit_targets"},
        {"json_string": ("raw_sw", 0)},
    )
    n(
        "j_cap",
        "JsonExtractString",
        "edit instruction",
        (x, 920),
        (330, 80),
        {"key": "edit_caption"},
        {"json_string": ("raw_sw", 0)},
    )
    n(
        "j_notes",
        "JsonExtractString",
        "planner notes",
        (x, 1040),
        (330, 80),
        {"key": "notes"},
        {"json_string": ("raw_sw", 0)},
    )
    n(
        "j_anat",
        "JsonExtractString",
        "anatomy target",
        (0, 0),
        (330, 80),
        {"key": "anatomy_target"},
        {"json_string": ("raw_sw", 0)},
    )
    n(
        "fill_target",
        "ComfySwitchNode",
        "Fast fill targets",
        (0, 0),
        (330, 80),
        {"switch": False},
        {
            "switch": ("fill_clutter", 0),
            "on_false": ("empty_str", 0),
            "on_true": ("j_lama", 0),
        },
        mt="STRING",
    )
    n(
        "edit_joined",
        "StringConcatenate",
        "Join edit + fill targets",
        (0, 0),
        (330, 130),
        {"string_a": "", "string_b": "", "delimiter": ", "},
        {"string_a": ("j_edit", 0), "string_b": ("j_lama", 0)},
    )
    n(
        "edit_target",
        "ComfySwitchNode",
        "Edit targets",
        (0, 0),
        (330, 80),
        {"switch": False},
        {
            "switch": ("fill_clutter", 0),
            "on_false": ("edit_joined", 0),
            "on_true": ("j_edit", 0),
        },
        mt="STRING",
    )
    n(
        "pv_notes",
        "PreviewAny",
        "Planner: notes",
        (2260, 100),
        (380, 130),
        {},
        {"source": ("j_notes", 0)},
    )
    n(
        "pv_lama",
        "PreviewAny",
        "Detect · small removals",
        (2260, 270),
        (380, 130),
        {},
        {"source": ("fill_target", 0)},
    )
    n(
        "pv_edit",
        "PreviewAny",
        "Detect · generative edits",
        (2260, 440),
        (380, 130),
        {},
        {"source": ("edit_target", 0)},
    )
    n(
        "pv_cap",
        "PreviewAny",
        "Edit instruction sent to Ideogram",
        (2260, 610),
        (380, 260),
        {},
        {"source": ("j_cap", 0)},
    )
    group(
        "Planner (llama.cpp)",
        [
            "anat_desc",
            "none_txt",
            "anat_sw",
            "pv_anat_desc",
            "p1",
            "p2",
            "p3",
            "p4",
            "p4b",
            "p4c",
            "p5",
            "plan_off_txt",
            "plan_on_txt",
            "plan_prompt_sw",
            "remove_asked",
            "replace_asked",
            "asked",
            "empty_str",
            "plan",
            "raw_sw",
            "pv_raw",
            "j_lama",
            "j_edit",
            "j_cap",
            "j_notes",
            "j_anat",
            "fill_target",
            "edit_joined",
            "edit_target",
            "pv_notes",
            "pv_lama",
            "pv_edit",
            "pv_cap",
            "work",
            "plan_img",
            "anat_small",
        ],
        "#a1309b",
    )

    # ---------------- Detect masks ----------------
    x = 2800
    n(
        "size",
        "GetImageSize",
        "Working size",
        (x, 100),
        (300, 90),
        {},
        {"image": ("work", 0)},
    )
    n(
        "zero",
        "SolidMask",
        "Empty mask",
        (x, 230),
        (300, 110),
        {"value": 0.0},
        {"width": ("size", 0), "height": ("size", 1)},
    )
    n(
        "fill_has_content",
        "RegexMatch",
        "Fast fill has content?",
        (x, 380),
        (300, 130),
        {
            "string": "",
            "regex_pattern": r"[^\s,]",
            "case_insensitive": True,
            "multiline": False,
            "dotall": False,
        },
        {"string": ("fill_target", 0)},
    )
    n(
        "edit_has_content",
        "RegexMatch",
        "Edit has content?",
        (x, 550),
        (300, 130),
        {
            "string": "",
            "regex_pattern": r"[^\s,]",
            "case_insensitive": True,
            "multiline": False,
            "dotall": False,
        },
        {"string": ("edit_target", 0)},
    )
    n(
        "lama_empty",
        "StringCompare",
        "Fast fill target empty string?",
        (0, 0),
        (300, 130),
        {"string_b": "", "mode": "Equal", "case_sensitive": True},
        {"string_a": ("fill_target", 0)},
    )
    n(
        "edit_empty",
        "StringCompare",
        "Edit target empty string?",
        (0, 0),
        (300, 130),
        {"string_b": "", "mode": "Equal", "case_sensitive": True},
        {"string_a": ("edit_target", 0)},
    )
    n(
        "not_fill_content",
        "ComfyNotNode",
        "No fast fill targets?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("fill_has_content", 0)},
    )
    n(
        "not_edit_content",
        "ComfyNotNode",
        "No edit targets?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("edit_has_content", 0)},
    )
    n(
        "lama_cond",
        "CLIPTextEncode",
        "SAM text: small removals",
        (x, 720),
        (300, 130),
        {"text": ""},
        {"clip": ("sam", 1), "text": ("fill_target", 0)},
    )
    n(
        "edit_cond",
        "CLIPTextEncode",
        "SAM text: generative edits",
        (x, 890),
        (300, 130),
        {"text": ""},
        {"clip": ("sam", 1), "text": ("edit_target", 0)},
    )
    x = 3200
    n(
        "lama_raw",
        "SAM3_Detect",
        "SAM 3.1 · find small removals",
        (x, 100),
        (330, 220),
        {"threshold": 0.5, "refine_iterations": 2, "individual_masks": False},
        {"model": ("sam", 0), "image": ("work", 0), "conditioning": ("lama_cond", 0)},
    )
    n(
        "edit_raw",
        "SAM3_Detect",
        "SAM 3.1 · find generative edits",
        (x, 380),
        (330, 220),
        {"threshold": 0.5, "refine_iterations": 2, "individual_masks": False},
        {"model": ("sam", 0), "image": ("work", 0), "conditioning": ("edit_cond", 0)},
    )
    n(
        "empty_bbox",
        "PrimitiveBoundingBox",
        "Empty bounding box",
        (0, 0),
        (260, 120),
        {"x": 0, "y": 0, "width": 1, "height": 1},
    )
    n(
        "edit_boxes_sw",
        "ComfySwitchNode",
        "Edit boxes (lazy)",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("edit_has_content", 0),
            "on_false": ("empty_bbox", 0),
            "on_true": ("edit_raw", 1),
        },
        mt="BOUNDING_BOX",
    )
    n(
        "found_edit",
        "PreviewAny",
        "Found: edit",
        (0, 0),
        (340, 130),
        {},
        {"source": ("edit_boxes_sw", 0)},
    )
    n(
        "edit_found",
        "StringContains",
        "Edit found?",
        (0, 0),
        (300, 110),
        {"string": "", "substring": "score", "case_sensitive": True},
        {"string": ("found_edit", 0)},
    )
    n(
        "edit_active",
        "ComfyAndNode",
        "Lane active: edit",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("edit_has_content", 0),
            "values.value1": ("edit_found", 0),
        },
    )
    n(
        "fill_boxes_sw",
        "ComfySwitchNode",
        "Fast fill boxes (lazy)",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("fill_has_content", 0),
            "on_false": ("empty_bbox", 0),
            "on_true": ("lama_raw", 1),
        },
        mt="BOUNDING_BOX",
    )
    n(
        "found_fill",
        "PreviewAny",
        "Found: fast fill",
        (0, 0),
        (340, 130),
        {},
        {"source": ("fill_boxes_sw", 0)},
    )
    n(
        "fill_found",
        "StringContains",
        "Fast fill found?",
        (0, 0),
        (300, 110),
        {"string": "", "substring": "score", "case_sensitive": True},
        {"string": ("found_fill", 0)},
    )
    n(
        "lane_fill",
        "ComfyAndNode",
        "Lane active: fast fill",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("fill_has_content", 0),
            "values.value1": ("fill_found", 0),
        },
    )
    n(
        "painted_resized",
        "ResizeImageMaskNode",
        "Resize painted area to working size",
        (0, 0),
        (330, 110),
        {"resize_type": "match size", "scale_method": "area"},
        {"input": ("photo", 1), "resize_type.reference": ("work", 0)},
        mt="MASK",
    )
    n(
        "painted_1x1",
        "ResizeImageMaskNode",
        "Painted area 1x1 test",
        (0, 0),
        (330, 110),
        {
            "resize_type": "scale dimensions",
            "resize_type.width": 1,
            "resize_type.height": 1,
            "resize_type.crop": "disabled",
            "scale_method": "area",
        },
        {"input": ("painted_resized", 0)},
        mt="MASK",
    )
    n(
        "painted_empty",
        "ComfyNotNode",
        "Painted area empty?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("painted_1x1", 0)},
    )
    n(
        "painted_has_content",
        "ComfyNotNode",
        "Painted area has content?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("painted_empty", 0)},
    )
    n(
        "anat_painted_active",
        "ComfyAndNode",
        "Anatomy painted active?",
        (0, 0),
        (260, 90),
        {},
        {
            "values.value0": ("use_anat", 0),
            "values.value1": ("use_painted", 0),
            "values.value2": ("painted_has_content", 0),
        },
    )
    n(
        "not_use_painted",
        "ComfyNotNode",
        "Not using painted anatomy?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("use_painted", 0)},
    )
    n(
        "anat_has_content",
        "RegexMatch",
        "Anatomy has content?",
        (0, 0),
        (300, 130),
        {
            "string": "",
            "regex_pattern": r"[^\s,]",
            "case_insensitive": True,
            "multiline": False,
            "dotall": False,
        },
        {"string": ("j_anat", 0)},
    )
    n(
        "anat_target_active",
        "ComfyAndNode",
        "Anatomy target requested?",
        (0, 0),
        (260, 90),
        {},
        {
            "values.value0": ("use_anat", 0),
            "values.value1": ("not_use_painted", 0),
            "values.value2": ("anat_has_content", 0),
        },
    )
    n(
        "anat_cond",
        "CLIPTextEncode",
        "SAM text: anatomy",
        (0, 0),
        (300, 130),
        {"text": ""},
        {"clip": ("sam", 1), "text": ("j_anat", 0)},
    )
    n(
        "anat_raw",
        "SAM3_Detect",
        "SAM 3.1 · find anatomy",
        (0, 0),
        (330, 220),
        {"threshold": 0.5, "refine_iterations": 2, "individual_masks": False},
        {"model": ("sam", 0), "image": ("work", 0), "conditioning": ("anat_cond", 0)},
    )
    n(
        "anat_boxes_sw",
        "ComfySwitchNode",
        "Anatomy boxes (lazy)",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("anat_target_active", 0),
            "on_false": ("empty_bbox", 0),
            "on_true": ("anat_raw", 1),
        },
        mt="BOUNDING_BOX",
    )
    n(
        "found_anat",
        "PreviewAny",
        "Found: anatomy",
        (0, 0),
        (340, 130),
        {},
        {"source": ("anat_boxes_sw", 0)},
    )
    n(
        "anat_found",
        "StringContains",
        "Anatomy found?",
        (0, 0),
        (300, 110),
        {"string": "", "substring": "score", "case_sensitive": True},
        {"string": ("found_anat", 0)},
    )
    n(
        "anat_auto_active",
        "ComfyAndNode",
        "Anatomy auto active?",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("anat_target_active", 0),
            "values.value1": ("anat_found", 0),
        },
    )
    n(
        "anat_active",
        "ComfyOrNode",
        "Lane active: anatomy",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("anat_auto_active", 0),
            "values.value1": ("anat_painted_active", 0),
        },
    )
    n(
        "stage2_active",
        "ComfyOrNode",
        "Stage 2 active?",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("edit_active", 0),
            "values.value1": ("anat_active", 0),
        },
    )
    n(
        "edited",
        "ComfyOrNode",
        "Lanes active?",
        (0, 0),
        (260, 90),
        {},
        {
            "values.value0": ("lane_fill", 0),
            "values.value1": ("edit_active", 0),
            "values.value2": ("anat_active", 0),
        },
    )
    n(
        "not_edit_active",
        "ComfyNotNode",
        "Edit lane inactive?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("edit_active", 0)},
    )
    n(
        "lama_m",
        "ComfySwitchNode",
        "Mask, or empty if none",
        (x, 660),
        (330, 80),
        {"switch": False},
        {
            "switch": ("not_fill_content", 0),
            "on_true": ("zero", 0),
            "on_false": ("lama_raw", 0),
        },
        mt="MASK",
    )
    n(
        "edit_m",
        "ComfySwitchNode",
        "Mask, or empty if none",
        (x, 780),
        (330, 80),
        {"switch": False},
        {
            "switch": ("not_edit_content", 0),
            "on_true": ("zero", 0),
            "on_false": ("edit_raw", 0),
        },
        mt="MASK",
    )
    n(
        "lama_g",
        "GrowMask",
        "Grow small-removal mask (px)",
        (x, 900),
        (330, 100),
        {"expand": 8, "tapered_corners": True},
        {"mask": ("lama_m", 0)},
    )
    n(
        "edit_g",
        "GrowMask",
        "Grow edit mask (px) · more room for bigger replacements",
        (x, 1040),
        (330, 100),
        {"expand": 24, "tapered_corners": True},
        {"mask": ("edit_m", 0)},
    )
    n(
        "anat_m",
        "ComfySwitchNode",
        "Anatomy mask (lazy)",
        (0, 0),
        (330, 80),
        {"switch": False},
        {
            "switch": ("anat_target_active", 0),
            "on_true": ("anat_raw", 0),
            "on_false": ("zero", 0),
        },
        mt="MASK",
    )
    n(
        "anat_g",
        "GrowMask",
        "Grow anatomy mask (px)",
        (0, 0),
        (330, 100),
        {"expand": 48, "tapered_corners": True},
        {"mask": ("anat_m", 0)},
    )
    n(
        "anat_painted_m",
        "ComfySwitchNode",
        "Painted anatomy mask (lazy)",
        (0, 0),
        (330, 80),
        {"switch": False},
        {
            "switch": ("anat_painted_active", 0),
            "on_false": ("zero", 0),
            "on_true": ("painted_resized", 0),
        },
        mt="MASK",
    )
    n(
        "anat_area",
        "ComfySwitchNode",
        "Anatomy area (auto or painted)",
        (0, 0),
        (330, 80),
        {"switch": False},
        {
            "switch": ("use_painted", 0),
            "on_false": ("anat_g", 0),
            "on_true": ("anat_painted_m", 0),
        },
        mt="MASK",
    )
    n(
        "edit_area",
        "MaskComposite",
        "Edit + anatomy area",
        (0, 0),
        (330, 130),
        {"x": 0, "y": 0, "operation": "or"},
        {"destination": ("edit_g", 0), "source": ("anat_area", 0)},
    )
    n(
        "guard_text",
        "PrimitiveString",
        "Guard targets",
        (0, 0),
        (300, 80),
        {"value": "person:8, animal:8"},
    )
    n(
        "guard_cond",
        "CLIPTextEncode",
        "SAM text: fill guard",
        (0, 0),
        (300, 130),
        {"text": ""},
        {"clip": ("sam", 1), "text": ("guard_text", 0)},
    )
    n(
        "guard_raw",
        "SAM3_Detect",
        "SAM 3.1 · find guard (person/animal)",
        (0, 0),
        (330, 220),
        {"threshold": 0.5, "refine_iterations": 2, "individual_masks": False},
        {"model": ("sam", 0), "image": ("work", 0), "conditioning": ("guard_cond", 0)},
    )
    n(
        "guard_m",
        "ComfySwitchNode",
        "Guard mask (lazy)",
        (0, 0),
        (330, 80),
        {"switch": False},
        {
            "switch": ("lane_fill", 0),
            "on_false": ("zero", 0),
            "on_true": ("guard_raw", 0),
        },
        mt="MASK",
    )
    n(
        "guard_g",
        "GrowMask",
        "Grow guard mask (px)",
        (0, 0),
        (330, 100),
        {"expand": 16, "tapered_corners": True},
        {"mask": ("guard_m", 0)},
    )
    n(
        "lama_guarded",
        "MaskComposite",
        "Fill area minus guard",
        (0, 0),
        (330, 130),
        {"x": 0, "y": 0, "operation": "subtract"},
        {"destination": ("lama_g", 0), "source": ("guard_g", 0)},
    )
    n(
        "guard_overlap",
        "MaskComposite",
        "Fill & guard overlap",
        (0, 0),
        (330, 130),
        {"x": 0, "y": 0, "operation": "and"},
        {"destination": ("lama_g", 0), "source": ("guard_g", 0)},
    )
    n(
        "guard_overlap_1x1",
        "ResizeImageMaskNode",
        "Guard overlap 1x1 test",
        (0, 0),
        (330, 110),
        {
            "resize_type": "scale dimensions",
            "resize_type.width": 1,
            "resize_type.height": 1,
            "resize_type.crop": "disabled",
            "scale_method": "area",
        },
        {"input": ("guard_overlap", 0)},
        mt="MASK",
    )
    n(
        "guard_overlap_empty",
        "ComfyNotNode",
        "Guard overlap empty?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("guard_overlap_1x1", 0)},
    )
    n(
        "guard_overlap_nonempty",
        "ComfyNotNode",
        "Guard overlap non-empty?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("guard_overlap_empty", 0)},
    )
    n(
        "guard_cut",
        "ComfyAndNode",
        "Guard cut fill area?",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("lane_fill", 0),
            "values.value1": ("guard_overlap_nonempty", 0),
        },
    )
    x = 3600
    n(
        "lama_mi",
        "MaskToImage",
        None,
        (x, 100),
        (200, 50),
        {},
        {"mask": ("lama_guarded", 0)},
    )
    n(
        "lama_ov",
        "ImageBlend",
        None,
        (x, 190),
        (300, 120),
        {"blend_factor": 0.6, "blend_mode": "normal"},
        {"image1": ("work", 0), "image2": ("lama_mi", 0)},
    )
    n(
        "lama_pv",
        "PreviewImage",
        "Check · small removals (white = fill)",
        (x, 340),
        (420, 330),
        {},
        {"images": ("lama_ov", 0)},
    )
    n(
        "edit_mi",
        "MaskToImage",
        None,
        (x, 720),
        (200, 50),
        {},
        {"mask": ("edit_area", 0)},
    )
    n(
        "edit_ov",
        "ImageBlend",
        None,
        (x, 810),
        (300, 120),
        {"blend_factor": 0.6, "blend_mode": "normal"},
        {"image1": ("work", 0), "image2": ("edit_mi", 0)},
    )
    n(
        "edit_pv",
        "PreviewImage",
        "Check · generative edits (white = change)",
        (x, 960),
        (420, 330),
        {},
        {"images": ("edit_ov", 0)},
    )
    group(
        "Find the items (SAM 3.1)",
        [
            "size",
            "zero",
            "fill_has_content",
            "edit_has_content",
            "lama_empty",
            "edit_empty",
            "not_fill_content",
            "not_edit_content",
            "lama_cond",
            "edit_cond",
            "lama_raw",
            "edit_raw",
            "empty_bbox",
            "edit_boxes_sw",
            "found_edit",
            "edit_found",
            "edit_active",
            "fill_boxes_sw",
            "found_fill",
            "fill_found",
            "lane_fill",
            "painted_resized",
            "painted_1x1",
            "painted_empty",
            "painted_has_content",
            "anat_painted_active",
            "not_use_painted",
            "anat_has_content",
            "anat_target_active",
            "anat_cond",
            "anat_raw",
            "anat_boxes_sw",
            "found_anat",
            "anat_found",
            "anat_auto_active",
            "anat_active",
            "stage2_active",
            "edited",
            "not_edit_active",
            "lama_m",
            "edit_m",
            "lama_g",
            "edit_g",
            "anat_m",
            "anat_g",
            "anat_painted_m",
            "anat_area",
            "edit_area",
            "guard_text",
            "guard_cond",
            "guard_raw",
            "guard_m",
            "guard_g",
            "lama_guarded",
            "guard_overlap",
            "guard_overlap_1x1",
            "guard_overlap_empty",
            "guard_overlap_nonempty",
            "guard_cut",
            "lama_mi",
            "lama_ov",
            "lama_pv",
            "edit_mi",
            "edit_ov",
            "edit_pv",
        ],
        "#3f789e",
    )

    # ---------------- Stage 1: fast fill ----------------
    x = 4300
    n(
        "lama",
        "AILab_LamaRemover",
        "Fast fill (LaMa) for small removals",
        (x, 100),
        (330, 150),
        {"removal_strength": 230, "edge_smoothness": 8, "unload_model": False},
        {"images": ("work", 0), "masks": ("lama_guarded", 0)},
    )
    n(
        "lama_paste",
        "ImageCompositeMasked",
        "Paste fast fill through mask",
        (0, 0),
        (330, 150),
        {"x": 0, "y": 0, "resize_source": False},
        {
            "destination": ("work", 0),
            "source": ("lama", 0),
            "mask": ("lama_guarded", 0),
        },
    )
    n(
        "stage1",
        "ComfySwitchNode",
        "Photo after small removals",
        (x, 290),
        (330, 80),
        {"switch": False},
        {
            "switch": ("lane_fill", 0),
            "on_false": ("work", 0),
            "on_true": ("lama_paste", 0),
        },
        mt="IMAGE",
    )
    group("Stage 1 · small removals", ["lama", "lama_paste", "stage1"], "#8e6b1f")

    # ---------------- Stage 2: Ideogram edit ----------------
    x = 4300
    n(
        "crop",
        "ImageCropByMaskAndResize",
        "Zoom in on the edit area (padding in px)",
        (x, 400),
        (330, 170),
        {
            "base_resolution": 1280,
            "padding": 96,
            "min_crop_resolution": 512,
            "max_crop_resolution": 2048,
        },
        {"image": ("stage1", 0), "mask": ("edit_area", 0)},
    )
    n(
        "rs1",
        "ResizeImageMaskNode",
        "Round to multiples of 32",
        (x, 600),
        (330, 110),
        {
            "resize_type": "stretch to multiple",
            "resize_type.multiple": 32,
            "scale_method": "lanczos",
        },
        {"input": ("crop", 0)},
        mt="IMAGE",
    )
    n(
        "rs2",
        "ResizeImageMaskNode",
        "Reference: round to multiples of 32",
        (x, 750),
        (330, 110),
        {
            "resize_type": "stretch to multiple",
            "resize_type.multiple": 32,
            "scale_method": "lanczos",
        },
        {"input": ("anat_small", 0)},
        mt="IMAGE",
    )
    n("sz2", "GetImageSize", None, (x, 900), (300, 90), {}, {"image": ("rs1", 0)})
    n(
        "txt",
        "CLIPTextEncode",
        "Encode the planner instruction (no LoRA)",
        (x, 1030),
        (330, 130),
        {"text": ""},
        {"clip": ("clip", 0), "text": ("j_cap", 0)},
    )
    n(
        "ref1",
        "ReferenceMultiLatent",
        "Reference: photo only",
        (x, 1200),
        (330, 160),
        {"resolution": "keep resolution"},
        {"positive": ("txt", 0), "vae": ("vae", 0), "images.image0": ("rs1", 0)},
    )
    n(
        "ref2",
        "ReferenceMultiLatent",
        "Reference: photo + anatomy reference",
        (x, 1400),
        (330, 180),
        {"resolution": "keep resolution"},
        {
            "positive": ("txt", 0),
            "vae": ("vae", 0),
            "images.image0": ("rs1", 0),
            "images.image1": ("rs2", 0),
        },
    )
    n(
        "pos_sw",
        "ComfySwitchNode",
        "Conditioning (reference or not)",
        (x, 1620),
        (330, 80),
        {"switch": False},
        {"switch": ("use_anat", 0), "on_true": ("ref2", 0), "on_false": ("ref1", 0)},
        mt="CONDITIONING",
    )
    n(
        "lat_sw",
        "ComfySwitchNode",
        "Latent (reference or not)",
        (x, 1730),
        (330, 80),
        {"switch": False},
        {"switch": ("use_anat", 0), "on_true": ("ref2", 2), "on_false": ("ref1", 2)},
        mt="LATENT",
    )
    x = 4750
    n(
        "guider",
        "BasicGuider",
        None,
        (x, 100),
        (250, 70),
        {},
        {"model": ("unet", 0), "conditioning": ("pos_sw", 0)},
    )
    n(
        "sched",
        "Ideogram4Scheduler",
        "Ideogram 4.6 schedule",
        (x, 210),
        (300, 190),
        {"steps": 12, "mu": 1.25, "std": 2.25, "alpha": 0.25},
        {"width": ("sz2", 0), "height": ("sz2", 1)},
    )
    n("ksel", "KSamplerSelect", None, (x, 440), (250, 80), {"sampler_name": "euler"})
    n(
        "noise",
        "RandomNoise",
        None,
        (x, 560),
        (250, 110),
        {"noise_seed": 539463522881171},
    )
    n(
        "samp",
        "SamplerCustomAdvanced",
        None,
        (x, 710),
        (300, 200),
        {},
        {
            "noise": ("noise", 0),
            "guider": ("guider", 0),
            "sampler": ("ksel", 0),
            "sigmas": ("sched", 0),
            "latent_image": ("lat_sw", 0),
        },
    )
    n(
        "dec",
        "VAEDecode",
        None,
        (x, 950),
        (250, 70),
        {},
        {"samples": ("samp", 0), "vae": ("vae", 0)},
    )
    n(
        "snap",
        "Ideogram46Snapback",
        "Keep unchanged pixels as in the original",
        (x, 1060),
        (300, 190),
        {"change_threshold": 15, "blur": 8, "feather": 60, "shade_match": True},
        {"image": ("dec", 0), "reference": ("crop", 0), "mask": ("crop", 1)},
    )
    n(
        "cmask",
        "GrowMaskWithBlur",
        "Soften the paste-back edge",
        (x, 1300),
        (300, 220),
        {
            "expand": 0,
            "incremental_expandrate": 0.0,
            "tapered_corners": True,
            "flip_input": False,
            "blur_radius": 8.0,
            "lerp_alpha": 1.0,
            "decay_factor": 1.0,
            "fill_holes": False,
        },
        {"mask": ("crop", 1)},
    )
    n(
        "uncrop",
        "ImageUncropByMask",
        "Paste the edit back into the full photo",
        (x, 1560),
        (300, 130),
        {},
        {
            "destination": ("stage1", 0),
            "source": ("snap", 0),
            "mask": ("cmask", 0),
            "bbox": ("crop", 2),
        },
    )
    group(
        "Stage 2 · Ideogram 4.6 edit",
        [
            "crop",
            "rs1",
            "rs2",
            "sz2",
            "txt",
            "ref1",
            "ref2",
            "pos_sw",
            "lat_sw",
            "guider",
            "sched",
            "ksel",
            "noise",
            "samp",
            "dec",
            "snap",
            "cmask",
            "uncrop",
        ],
        "#3f789e",
    )

    # ---------------- Output ----------------
    x = 5200
    n(
        "final",
        "ComfySwitchNode",
        "Result (skips Ideogram when nothing needs a generative edit)",
        (x, 100),
        (330, 90),
        {"switch": False},
        {
            "switch": ("stage2_active", 0),
            "on_false": ("stage1", 0),
            "on_true": ("uncrop", 0),
        },
        mt="IMAGE",
    )
    n(
        "prefix_ed",
        "PrimitiveString",
        "Prefix: edited",
        (0, 0),
        (300, 80),
        {"value": "Ideogram 4.6/Auto Edit"},
    )
    n(
        "prefix_not",
        "PrimitiveString",
        "Prefix: not edited",
        (0, 0),
        (300, 80),
        {"value": "Ideogram 4.6/AutoEdit_NOT_EDITED"},
    )
    n(
        "prefix_sw",
        "ComfySwitchNode",
        "Saved file prefix",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("edited", 0),
            "on_false": ("prefix_not", 0),
            "on_true": ("prefix_ed", 0),
        },
        mt="STRING",
    )
    n(
        "save",
        "SaveImage",
        "Result",
        (x, 240),
        (860, 760),
        {},
        {"images": ("final", 0), "filename_prefix": ("prefix_sw", 0)},
    )
    n(
        "photo_sz",
        "GetImageSize",
        "Photo size",
        (0, 0),
        (260, 90),
        {},
        {"image": ("photo", 0)},
    )
    n(
        "reduced",
        "ComfyMathExpression",
        "Photo wider than result?",
        (0, 0),
        (300, 120),
        {"expression": "a > b"},
        {"values.a": ("photo_sz", 0), "values.b": ("size", 0)},
    )
    n(
        "size_fmt",
        "StringFormat",
        "Format reduced size line",
        (0, 0),
        (340, 130),
        {"f_string": "Result {a} x {b} is smaller than the photo {c} x {d}."},
        {
            "values.a": ("size", 0),
            "values.b": ("size", 1),
            "values.c": ("photo_sz", 0),
            "values.d": ("photo_sz", 1),
        },
    )
    n(
        "size_line_sw",
        "ComfySwitchNode",
        "Size line (when reduced)",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("reduced", 2),
            "on_false": ("empty_str", 0),
            "on_true": ("size_fmt", 0),
        },
        mt="STRING",
    )
    n(
        "plan_usable",
        "ComfyOrNode",
        "Plan has usable targets?",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("fill_has_content", 0),
            "values.value1": ("edit_has_content", 0),
            "values.value2": ("anat_has_content", 0),
        },
    )
    n(
        "msg_no_targets",
        "PrimitiveString",
        "Status: no target found",
        (0, 0),
        (340, 80),
        {"value": "NOT_EDITED: no target was found."},
    )
    n(
        "msg_no_usable",
        "PrimitiveString",
        "Status: no usable targets",
        (0, 0),
        (340, 80),
        {
            "value": "NOT_EDITED: the planner's answer had no usable targets. See the raw answer."
        },
    )
    n(
        "msg_nothing_asked",
        "PrimitiveString",
        "Status: nothing asked",
        (0, 0),
        (340, 80),
        {
            "value": "NOT_EDITED: nothing was asked. Both lists are empty and anatomy is off."
        },
    )
    n(
        "not_edited_found_sw",
        "ComfySwitchNode",
        "NOT_EDITED: usable vs found",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("plan_usable", 0),
            "on_false": ("msg_no_usable", 0),
            "on_true": ("msg_no_targets", 0),
        },
        mt="STRING",
    )
    n(
        "not_edited_asked_sw",
        "ComfySwitchNode",
        "NOT_EDITED: asked vs not",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("asked", 0),
            "on_false": ("msg_nothing_asked", 0),
            "on_true": ("not_edited_found_sw", 0),
        },
        mt="STRING",
    )
    n(
        "str_lane_fill",
        "PrimitiveString",
        "Lane name: fast fill",
        (0, 0),
        (260, 80),
        {"value": "fast fill"},
    )
    n(
        "str_lane_edit",
        "PrimitiveString",
        "Lane name: edit",
        (0, 0),
        (260, 80),
        {"value": "edit"},
    )
    n(
        "str_lane_anat",
        "PrimitiveString",
        "Lane name: anatomy",
        (0, 0),
        (260, 80),
        {"value": "anatomy"},
    )
    n(
        "lane_fill_tag",
        "ComfySwitchNode",
        "Active lane tag: fast fill",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("lane_fill", 0),
            "on_false": ("empty_str", 0),
            "on_true": ("str_lane_fill", 0),
        },
        mt="STRING",
    )
    n(
        "lane_edit_tag",
        "ComfySwitchNode",
        "Active lane tag: edit",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("edit_active", 0),
            "on_false": ("empty_str", 0),
            "on_true": ("str_lane_edit", 0),
        },
        mt="STRING",
    )
    n(
        "lane_anat_tag",
        "ComfySwitchNode",
        "Active lane tag: anatomy",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("anat_active", 0),
            "on_false": ("empty_str", 0),
            "on_true": ("str_lane_anat", 0),
        },
        mt="STRING",
    )
    n(
        "lanes_join_1",
        "StringConcatenate",
        "Join active lanes 1",
        (0, 0),
        (300, 130),
        {"string_a": "", "string_b": "", "delimiter": " "},
        {"string_a": ("lane_fill_tag", 0), "string_b": ("lane_edit_tag", 0)},
    )
    n(
        "lanes_join_2",
        "StringConcatenate",
        "Join active lanes 2",
        (0, 0),
        (300, 130),
        {"string_a": "", "string_b": "", "delimiter": " "},
        {"string_a": ("lanes_join_1", 0), "string_b": ("lane_anat_tag", 0)},
    )
    n(
        "edited_lanes_str",
        "StringConcatenate",
        "Status: edited lanes",
        (0, 0),
        (300, 130),
        {"string_a": "EDITED. Lanes: ", "string_b": "", "delimiter": ""},
        {"string_b": ("lanes_join_2", 0)},
    )
    n(
        "base_status_sw",
        "ComfySwitchNode",
        "Base status line",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("edited", 0),
            "on_false": ("not_edited_asked_sw", 0),
            "on_true": ("edited_lanes_str", 0),
        },
        mt="STRING",
    )
    n(
        "not_edit_found",
        "ComfyNotNode",
        "Edit not found?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("edit_found", 0)},
    )
    n(
        "edit_missed",
        "ComfyAndNode",
        "Edit target missed?",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("edit_has_content", 0),
            "values.value1": ("not_edit_found", 0),
        },
    )
    n(
        "edit_missed_msg",
        "StringConcatenate",
        "Edit missed message",
        (0, 0),
        (320, 130),
        {
            "string_a": "Edit found none of these targets: ",
            "string_b": "",
            "delimiter": "",
        },
        {"string_b": ("edit_target", 0)},
    )
    n(
        "edit_missed_sw",
        "ComfySwitchNode",
        "Edit missed line",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("edit_missed", 0),
            "on_false": ("empty_str", 0),
            "on_true": ("edit_missed_msg", 0),
        },
        mt="STRING",
    )
    n(
        "status_join_1",
        "StringConcatenate",
        "Status join 1",
        (0, 0),
        (300, 130),
        {"string_a": "", "string_b": "", "delimiter": "\n"},
        {"string_a": ("base_status_sw", 0), "string_b": ("edit_missed_sw", 0)},
    )
    n(
        "status_join_2",
        "StringConcatenate",
        "Status join 2",
        (0, 0),
        (300, 130),
        {"string_a": "", "string_b": "", "delimiter": "\n"},
        {"string_a": ("status_join_1", 0), "string_b": ("size_line_sw", 0)},
    )
    n(
        "not_anat_active",
        "ComfyNotNode",
        "Anatomy not active?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("anat_active", 0)},
    )
    n(
        "anat_missed",
        "ComfyAndNode",
        "Anatomy requested but missed?",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("use_anat", 0),
            "values.value1": ("not_anat_active", 0),
        },
    )
    n(
        "not_fill_found",
        "ComfyNotNode",
        "Fast fill not found?",
        (0, 0),
        (260, 70),
        {},
        {"value": ("fill_found", 0)},
    )
    n(
        "fill_missed",
        "ComfyAndNode",
        "Fast fill target missed?",
        (0, 0),
        (260, 80),
        {},
        {
            "values.value0": ("fill_has_content", 0),
            "values.value1": ("not_fill_found", 0),
        },
    )
    n(
        "fill_missed_msg_pre",
        "StringConcatenate",
        "Fast fill missed message prefix",
        (0, 0),
        (320, 130),
        {
            "string_a": "Fast fill found none of these targets: ",
            "string_b": "",
            "delimiter": "",
        },
        {"string_b": ("fill_target", 0)},
    )
    n(
        "fill_missed_msg",
        "StringConcatenate",
        "Fast fill missed message",
        (0, 0),
        (320, 130),
        {"string_a": "", "string_b": ".", "delimiter": ""},
        {"string_a": ("fill_missed_msg_pre", 0)},
    )
    n(
        "fill_missed_sw",
        "ComfySwitchNode",
        "Fast fill missed line",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("fill_missed", 0),
            "on_false": ("empty_str", 0),
            "on_true": ("fill_missed_msg", 0),
        },
        mt="STRING",
    )
    n(
        "msg_anat_missed",
        "PrimitiveString",
        "Anatomy missed message",
        (0, 0),
        (340, 80),
        {"value": "Anatomy did not run: no target found."},
    )
    n(
        "msg_anat_painted_missed",
        "PrimitiveString",
        "Anatomy painted missed message",
        (0, 0),
        (340, 80),
        {"value": "Anatomy did not run: nothing is painted on the photo."},
    )
    n(
        "anat_missed_kind_sw",
        "ComfySwitchNode",
        "Anatomy missed reason",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("use_painted", 0),
            "on_false": ("msg_anat_missed", 0),
            "on_true": ("msg_anat_painted_missed", 0),
        },
        mt="STRING",
    )
    n(
        "anat_missed_sw",
        "ComfySwitchNode",
        "Anatomy missed line",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("anat_missed", 0),
            "on_false": ("empty_str", 0),
            "on_true": ("anat_missed_kind_sw", 0),
        },
        mt="STRING",
    )
    n(
        "msg_guard_cut",
        "PrimitiveString",
        "Guard cut message",
        (0, 0),
        (340, 80),
        {
            "value": "A fast-fill target touches a person or an animal and was left unchanged there."
        },
    )
    n(
        "guard_cut_sw",
        "ComfySwitchNode",
        "Guard cut line",
        (0, 0),
        (300, 80),
        {"switch": False},
        {
            "switch": ("guard_cut", 0),
            "on_false": ("empty_str", 0),
            "on_true": ("msg_guard_cut", 0),
        },
        mt="STRING",
    )
    n(
        "status_join_3",
        "StringConcatenate",
        "Status join 3",
        (0, 0),
        (300, 130),
        {"string_a": "", "string_b": "", "delimiter": "\n"},
        {"string_a": ("status_join_2", 0), "string_b": ("anat_missed_sw", 0)},
    )
    n(
        "status_join_4",
        "StringConcatenate",
        "Status join 4",
        (0, 0),
        (300, 130),
        {"string_a": "", "string_b": "", "delimiter": "\n"},
        {"string_a": ("status_join_3", 0), "string_b": ("fill_missed_sw", 0)},
    )
    n(
        "status_join_5",
        "StringConcatenate",
        "Status join 5",
        (0, 0),
        (300, 130),
        {"string_a": "", "string_b": "", "delimiter": "\n"},
        {"string_a": ("status_join_4", 0), "string_b": ("guard_cut_sw", 0)},
    )
    n(
        "status_pv",
        "PreviewAny",
        "STATUS",
        (0, 0),
        (420, 200),
        {},
        {"source": ("status_join_5", 0)},
    )
    n(
        "cmp",
        "ImageCompare",
        "Before / after",
        (x, 1040),
        (860, 700),
        {},
        {"image_a": ("work", 0), "image_b": ("save", 0)},
    )
    n(
        "civ",
        SUBGRAPH_ID,
        "Civitai · Format saved PNG",
        (x + 900, 240),
        (360, 140),
        {},
        {"saved_images": ("save", 0)},
        color=("#206954", "#206954"),
    )
    group(
        "Output",
        [
            "final",
            "prefix_ed",
            "prefix_not",
            "prefix_sw",
            "save",
            "photo_sz",
            "reduced",
            "size_fmt",
            "size_line_sw",
            "plan_usable",
            "msg_no_targets",
            "msg_no_usable",
            "msg_nothing_asked",
            "not_edited_found_sw",
            "not_edited_asked_sw",
            "edited_lanes_str",
            "str_lane_fill",
            "str_lane_edit",
            "str_lane_anat",
            "lane_fill_tag",
            "lane_edit_tag",
            "lane_anat_tag",
            "lanes_join_1",
            "lanes_join_2",
            "base_status_sw",
            "not_edit_found",
            "edit_missed",
            "edit_missed_msg",
            "edit_missed_sw",
            "not_fill_found",
            "fill_missed",
            "fill_missed_msg_pre",
            "fill_missed_msg",
            "fill_missed_sw",
            "status_join_1",
            "status_join_2",
            "not_anat_active",
            "anat_missed",
            "msg_anat_missed",
            "msg_anat_painted_missed",
            "anat_missed_kind_sw",
            "anat_missed_sw",
            "msg_guard_cut",
            "guard_cut_sw",
            "status_join_3",
            "status_join_4",
            "status_join_5",
            "status_pv",
            "cmp",
            "civ",
        ],
        "#3f9e5e",
    )
