"""Concept segmentation tab: type what to find ("dog, red car") and SAM 3 outlines every match in the image. Up to six
phrases share one pass over the image. Meta's SAM 3 weights are gated and under the SAM License.

Built to the tab contract in tabs/README.md; the model and the drawing helpers are in tabs/sam3_model.py.
"""
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

import ui_style as ui
from tabs import sam3_model as sam3
from tabs.common import open_rgb, save_png

TAB_ID = "sam3_concept"
TAB_LABEL = "SAM 3 concepts"
TAKES_IMAGE = True   # a sent image goes to its image input

MAX_PHRASES = 6


def _draw_boxes(image: Image.Image, found: sam3.Found, phrases: list[str], colors: np.ndarray) -> None:
    """A box in each match's colour, with its phrase and score on a label above it (the most confident on top)."""
    draw = ImageDraw.Draw(image)
    side = max(image.size)
    size = max(12, round(side / 70))
    font = sam3.font(size)
    line, pad = max(2, round(side / 500)), max(2, size // 5)
    for i in np.argsort(found.scores, kind="stable"):
        x1, y1, x2, y2 = (float(v) for v in found.boxes[i])
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        color = tuple(int(c) for c in colors[i])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        text = f"{phrases[found.phrase[i]]} {found.scores[i]:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left + 2 * pad, bottom - top + 2 * pad
        tx = min(x1, max(0.0, image.width - tw))
        ty = y1 - th if y1 >= th else y1   # above the box, or inside its top edge if there is no room
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=color)
        draw.text((tx + pad - left, ty + pad - top), text, fill=sam3.ink_on(color), font=font)


def _status(found: sam3.Found, phrases: list[str], note: str) -> str:
    counts = found.counts(len(phrases))
    total = sum(counts)
    found_text = ", ".join(f"{p} x{k}" for p, k in zip(phrases, counts, strict=True))
    parts = [sam3.NAME, f"{total} match{'' if total == 1 else 'es'}: {found_text}", f"{found.seconds:.1f}s"]
    if total == 0:
        parts.append("nothing above the detection threshold: lower it, or try a shorter phrase")
    capped = [p for p, c in zip(phrases, found.capped, strict=True) if c]
    if capped:
        parts.append(f"only the {sam3.MAX_PER_PHRASE} most confident kept for " + ", ".join(capped))
    if note:
        parts.append(note)
    return " | ".join(parts)


def sam3_concept(image: str | None, prompts: str, threshold: float, mask_threshold: float,
                 show_boxes: bool) -> tuple[str, str, str]:
    """Find and outline every object in an image that matches one or more short phrases, with Meta's SAM 3.

    Args:
        image: the image file.
        prompts: what to find: up to 6 short noun phrases separated by commas, for example "dog, red car".
        threshold: the detection threshold (0 to 1). Matches that score lower are dropped; 0.5 is a good start.
        mask_threshold: the mask threshold (0 to 1). Higher gives tighter outlines; 0.5 is a good start.
        show_boxes: draw a box on each match, with its phrase and its score.

    Returns:
        The image with each match tinted and outlined in its own colour, a mask image (all matches white on black)
        and a line that says what was found ("sam3 | N matches: phrase xk, ... | seconds").
    """
    phrases = sam3.parse_phrases(prompts, MAX_PHRASES)
    threshold = sam3.check_threshold(threshold, "detection threshold")
    mask_threshold = sam3.check_threshold(mask_threshold, "mask threshold")
    img, note = sam3.fit(open_rgb(image, "an image (or send one from another tab)"))
    sam3.load()
    sam3.check_lengths(phrases)
    found = sam3.segment(img, phrases, threshold, mask_threshold)
    colors = sam3.instance_colors(len(found.scores))
    overlay = sam3.blend(img, found.labels, colors)
    if show_boxes:
        _draw_boxes(overlay, found, phrases, colors)
    return (save_png(overlay, "sam3_concept_"), save_png(sam3.mask_image(found.labels), "sam3_mask_"),
            _status(found, phrases, note))


DETAILS = f"""
[SAM 3](https://huggingface.co/facebook/sam3) (Meta, *Segment Anything with Concepts*) finds every object that matches
a short noun phrase and outlines each one: no clicks, no boxes. Type up to {MAX_PHRASES} phrases separated by commas
("dog, red car, person with umbrella"); they share one pass over the image, so each extra phrase costs little.
**Detection threshold**: how sure the model must be (lower finds more, and more mistakes). **Mask threshold**: higher
gives tighter outlines. Short, concrete phrases work best. Where matches overlap, the most confident one is shown; at
most {sam3.MAX_PER_PHRASE} matches are kept per phrase. The model works at 1008 x 1008 pixels, so crop a large image
to find very small objects; results are drawn at most {sam3.MAX_SIDE} pixels on the longer side. The weights (3.4 GB,
downloaded on first use) are gated, under the [SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE).
"""


def build() -> dict:
    """The concept segmentation tab (called inside its gr.Tab). Returns {"image_in": ...} for "Send to"."""
    ui.tool_header("Concept segmentation", "Type what to find: SAM 3 outlines every match in the image.",
                   chips=["Meta SAM 3", "text prompts", ("SAM License", "warn")], details=DETAILS)
    with gr.Row(equal_height=False):
        with gr.Column():
            image_in = gr.Image(type="filepath", label="Image")
            prompts = gr.Textbox(label=f"What to find (up to {MAX_PHRASES} phrases, separated by commas)",
                                 placeholder="dog, red car, person with umbrella")
            ui.note("Short noun phrases work best. All phrases share one pass over the image.")
            with gr.Accordion("Settings", open=False):
                with gr.Row():
                    threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Detection threshold")
                    mask_threshold = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Mask threshold")
                show_boxes = gr.Checkbox(value=True, label="Draw boxes with the phrase and the score")
            run = ui.run_button("Find and outline")
        with gr.Column():
            with gr.Tabs():
                with gr.Tab("Overlay"):
                    overlay_out = gr.Image(type="filepath", label="Matches", interactive=False)
                with gr.Tab("Masks"):
                    mask_out = gr.Image(type="filepath", label="Masks (white on black)", interactive=False)
            status = ui.status()

    inputs = [image_in, prompts, threshold, mask_threshold, show_boxes]
    outputs = [overlay_out, mask_out, status]
    run.click(sam3_concept, inputs, outputs)
    prompts.submit(sam3_concept, inputs, outputs, api_visibility="private")
    return {"image_in": image_in}
