"""Concept segmentation tab: type what to find ("dog, red car") and SAM 3 outlines every match in the image. Up to six
phrases share one pass over the image, or "One result per phrase" segments each phrase on its own; a panorama (a
very wide or tall image) is cut into overlapping tiles and merged back. Example prompts fill the prompt box, and the
last results stay in a "Recent results" gallery (this browser session only). Meta's SAM 3 weights are gated and
under the SAM License.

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
HISTORY = 12   # the most results kept in "Recent results"
# The example prompts menu: each fills the prompt box (several phrases share one pass over the image).
EXAMPLE_PROMPTS = ["person", "dog, cat", "car, bus, bicycle", "red car", "person with umbrella", "horse, saddle",
                   "cup, bottle, laptop", "window, door", "tree, flower"]


def _draw_boxes(image: Image.Image, found: sam3.Found, phrases: list[str], colors: np.ndarray) -> None:
    """A box in each match's colour, with its phrase and score on a label above it (the most confident on top)."""
    draw = ImageDraw.Draw(image)
    side = sam3.draw_side(image.size)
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
                 show_boxes: bool, panorama: bool = True) -> tuple[str, str, str]:
    """Find and outline every object in an image that matches one or more short phrases, with Meta's SAM 3.

    Args:
        image: the image file.
        prompts: what to find: up to 6 short noun phrases separated by commas, for example "dog, red car".
        threshold: the detection threshold (0 to 1). Matches that score lower are dropped; 0.5 is a good start.
        mask_threshold: the mask threshold (0 to 1). Higher gives tighter outlines; 0.5 is a good start.
        show_boxes: draw a box on each match, with its phrase and its score.
        panorama: cut a panorama (at least 2.5 times wider than tall, or taller than wide) into overlapping square
            tiles, segment each and merge the results, so the model does not see it squashed. Default True.

    Returns:
        The image with each match tinted and outlined in its own colour, a mask image (all matches white on black)
        and a line that says what was found ("sam3 | N matches: phrase xk, ... | seconds").
    """
    phrases = sam3.parse_phrases(prompts, MAX_PHRASES)
    threshold = sam3.check_threshold(threshold, "detection threshold")
    mask_threshold = sam3.check_threshold(mask_threshold, "mask threshold")
    original = open_rgb(image, "an image (or send one from another tab)")
    sam3.load()
    sam3.check_lengths(phrases)
    img, found, note = sam3.segment_image(original, phrases, threshold, mask_threshold, bool(panorama))
    colors = sam3.instance_colors(len(found.scores))
    overlay = sam3.blend(img, found.labels, colors)
    if show_boxes:
        _draw_boxes(overlay, found, phrases, colors)
    return (save_png(overlay, "sam3_concept_"), save_png(sam3.mask_image(found.labels), "sam3_mask_"),
            _status(found, phrases, note))


def sam3_concept_each(image: str | None, prompts: str, threshold: float, mask_threshold: float, show_boxes: bool,
                      panorama: bool = True, history: list | None = None) -> tuple[str, str, str, list, list]:
    """Like sam3_concept, but each phrase is segmented on its own and gets its own result, so matches of different
    phrases never hide each other ("person" and "person with umbrella" both show in full).

    Args:
        image: the image file.
        prompts: up to 6 short noun phrases separated by commas, for example "dog, red car".
        threshold: the detection threshold (0 to 1); 0.5 is a good start.
        mask_threshold: the mask threshold (0 to 1); 0.5 is a good start.
        show_boxes: draw a box on each match, with its phrase and its score.
        panorama: cut a panorama into overlapping tiles (as in sam3_concept). Default True.
        history: (set by the app) the recent results of this browser session.

    Returns:
        The first phrase's overlay and mask image, a line that says what each phrase found, and the recent results
        with one overlay per phrase first (captioned "phrase · matches").
    """
    phrases = sam3.parse_phrases(prompts, MAX_PHRASES)
    threshold = sam3.check_threshold(threshold, "detection threshold")
    mask_threshold = sam3.check_threshold(mask_threshold, "mask threshold")
    original = open_rgb(image, "an image (or send one from another tab)")
    sam3.load()
    sam3.check_lengths(phrases)
    results, notes, seconds = [], [], 0.0
    first_mask = None
    for phrase in phrases:
        img, found, note = sam3.segment_image(original, [phrase], threshold, mask_threshold, bool(panorama))
        colors = sam3.instance_colors(len(found.scores))
        overlay = sam3.blend(img, found.labels, colors)
        if show_boxes:
            _draw_boxes(overlay, found, [phrase], colors)
        count = len(found.scores)
        results.append((save_png(overlay, "sam3_concept_"), f"{phrase} · {count}"))
        if first_mask is None:
            first_mask = save_png(sam3.mask_image(found.labels), "sam3_mask_")
        seconds += found.seconds
        if note and note not in notes:
            notes.append(note)
    total = sum(int(caption.rsplit(" · ", 1)[1]) for _, caption in results)
    status = " | ".join([sam3.NAME, f"{len(phrases)} phrase{'' if len(phrases) == 1 else 's'}, one result each: "
                         + ", ".join(caption.replace(" · ", " x") for _, caption in results),
                         f"{total} match{'' if total == 1 else 'es'}", f"{seconds:.1f}s", *notes])
    history = (results + list(history or []))[:HISTORY]
    return results[0][0], first_mask, status, history, history


def _fill_prompt(choice: str | None):
    """An example prompt from the menu into the prompt box."""
    return choice if choice else gr.update()


def _remember(overlay: str | None, prompts: str, status: str, history: list | None) -> tuple[list, list]:
    """The new result first in "Recent results" (at most HISTORY), captioned with what was found."""
    history = list(history or [])
    if overlay:
        parts = (status or "").split(" | ")
        caption = parts[1] if len(parts) > 1 else (prompts or "")
        history = [(overlay, caption)] + history[:HISTORY - 1]
    return history, history


def _forget() -> tuple[list, list]:
    return [], []


def _reset():
    """Empty the image, the prompt, the example menu and the results (the recent results stay)."""
    return None, "", None, None, None, "Ready."


DETAILS = f"""
[SAM 3](https://huggingface.co/facebook/sam3) (Meta, *Segment Anything with Concepts*) finds every object that matches
a short noun phrase and outlines each one: no clicks, no boxes. Type up to {MAX_PHRASES} phrases separated by commas
("dog, red car, person with umbrella"); they share one pass over the image, so each extra phrase costs little.
**Detection threshold**: how sure the model must be (lower finds more, and more mistakes). **Mask threshold**: higher
gives tighter outlines. Short, concrete phrases work best. Where matches overlap, the most confident one is shown; at
most {sam3.MAX_PER_PHRASE} matches are kept per phrase. The model works at 1008 x 1008 pixels, so crop a large image
to find very small objects; results are drawn at most {sam3.MAX_SIDE} pixels on the longer side. **Panoramas:** an
image at least {sam3.PANORAMA_RATIO} times wider than tall (or taller than wide) is cut into overlapping square tiles
(at most {sam3.MAX_TILES}), so the model does not see it squashed; an object seen by two tiles is merged into one, and
the result is drawn up to {sam3.PANORAMA_MAX_PIXELS / 1e6:.1f} megapixels and {sam3.PANORAMA_MAX_SIDE} pixels long
(turn tiling off under **Settings**). **Example prompts** fill the prompt box; **Recent results** keeps your last
{HISTORY} results in this browser session; **One result per phrase** segments each phrase on its own (one pass each,
so matches of different phrases never hide each other) and puts one result per phrase there; **Reset** empties the
inputs and results. The weights (3.4 GB, downloaded on
first use) are gated, under the [SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE).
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
            examples = gr.Dropdown(EXAMPLE_PROMPTS, value=None, label="Example prompts")
            ui.note("Short noun phrases work best. All phrases share one pass over the image.")
            with gr.Accordion("Settings", open=False):
                with gr.Row():
                    threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Detection threshold")
                    mask_threshold = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Mask threshold")
                show_boxes = gr.Checkbox(value=True, label="Draw boxes with the phrase and the score")
                panorama = gr.Checkbox(value=True, label="Panoramas: cut very wide or tall images into tiles")
            run = ui.run_button("Find and outline")
            with gr.Row():
                each = gr.Button("One result per phrase", variant="secondary", size="sm")
                reset = gr.Button("Reset", variant="secondary", size="sm")
        with gr.Column():
            with gr.Tabs():
                with gr.Tab("Overlay"):
                    overlay_out = gr.Image(type="filepath", label="Matches", interactive=False)
                with gr.Tab("Masks"):
                    mask_out = gr.Image(type="filepath", label="Masks (white on black)", interactive=False)
            status = ui.status()
            with gr.Accordion(f"Recent results (the last {HISTORY})", open=False) as recent:
                history_out = gr.Gallery(label="Recent results", columns=4, height=260, object_fit="contain",
                                         preview=False, interactive=False)
                forget = gr.Button("Clear the recent results", variant="secondary", size="sm")
    history = gr.State([])

    inputs = [image_in, prompts, threshold, mask_threshold, show_boxes, panorama]
    outputs = [overlay_out, mask_out, status]
    remember = dict(fn=_remember, inputs=[overlay_out, prompts, status, history], outputs=[history_out, history],
                    api_visibility="private")
    run.click(sam3_concept, inputs, outputs).success(**remember)
    prompts.submit(sam3_concept, inputs, outputs, api_visibility="private").success(**remember)
    each.click(sam3_concept_each, [*inputs, history], [overlay_out, mask_out, status, history_out, history]).success(
        lambda: gr.Accordion(open=True), None, recent, api_visibility="private")
    examples.input(_fill_prompt, examples, prompts, api_visibility="private")
    reset.click(_reset, None, [image_in, prompts, examples, overlay_out, mask_out, status], api_visibility="private")
    forget.click(_forget, None, [history_out, history], api_visibility="private")
    return {"image_in": image_in}
