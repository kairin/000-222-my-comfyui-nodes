"""Multiclass segmentation tab: name up to eight classes ("person, dog, bicycle") and SAM 3 outlines every instance of
each, one colour per class, with a legend and a summary per class. One pass over the image, one text pass per class;
a panorama (a very wide or tall image) is cut into overlapping tiles and merged back. Images only. Meta's SAM 3 weights
are gated and under the SAM License.

Built to the tab contract in tabs/README.md; the model and the drawing helpers are in tabs/sam3_model.py.
"""
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

import ui_style as ui
from tabs import sam3_model as sam3
from tabs.common import open_rgb, save_png

TAB_ID = "sam3_multiclass"
TAB_LABEL = "SAM 3 classes"
TAKES_IMAGE = True   # a sent image goes to its image input

MAX_CLASSES = 8
MASK_THRESHOLD = 0.5
# One colour per class, in the order the classes are typed (Tableau 10: distinct on photos and for most colour vision).
CLASS_COLORS = np.array([(78, 121, 167), (242, 142, 43), (225, 87, 89), (118, 183, 178), (89, 161, 79),
                         (237, 201, 72), (176, 122, 161), (255, 157, 167)], dtype=np.uint8)
LEGEND_BACK, LEGEND_TEXT = (20, 18, 16), (250, 248, 244)   # inside the result image only


def _with_legend(image: Image.Image, items: list[tuple[str, tuple]]) -> Image.Image:
    """The image with a legend band under it: a colour swatch and "class xk" for each class, wrapped into rows."""
    w, h = image.size
    size = max(13, round(sam3.draw_side(image.size) / 60))
    font = sam3.font(size)
    pad, gap = max(6, size // 2), size
    measure = ImageDraw.Draw(image)
    row = max(size, measure.textbbox((0, 0), "Ag", font=font)[3]) + pad // 2
    placed, x, y = [], pad, pad
    for text, color in items:
        left, top, right, bottom = measure.textbbox((0, 0), text, font=font)
        width = size + pad // 2 + (right - left)
        if x > pad and x + width > w - pad:
            x, y = pad, y + row + pad // 2
        placed.append((x, y, text, color, left, top, bottom - top))
        x += width + gap
    out = Image.new("RGB", (w, h + y + row + pad), LEGEND_BACK)
    out.paste(image, (0, 0))
    draw = ImageDraw.Draw(out)
    for x, y, text, color, left, top, height in placed:
        y0 = h + y
        sy = y0 + (row - size) // 2
        draw.rectangle([x, sy, x + size, sy + size], fill=color, outline=LEGEND_TEXT)
        draw.text((x + size + pad // 2 - left, y0 + (row - height) // 2 - top), text, fill=LEGEND_TEXT, font=font)
    return out


def _summary(found: sam3.Found, classes: list[str], threshold: float, pixels: int) -> dict:
    """Per class: instances, the share of the image its masks cover (overlaps counted once) and the mean score."""
    per_class = {}
    for i, name in enumerate(classes):
        scores = found.scores[found.phrase == i]
        r, g, b = (int(c) for c in CLASS_COLORS[i])
        per_class[name] = {
            "color": f"#{r:02x}{g:02x}{b:02x}",
            "instances": int(len(scores)),
            "area_percent": round(100.0 * int(found.areas[i]) / pixels, 2),
            "mean_score": round(float(scores.mean()), 3) if len(scores) else None,
        }
    return {"model": sam3.REPO, "threshold": threshold, "instances": int(len(found.scores)),
            "panorama_tiles": found.tiles, "classes": per_class}


def _status(found: sam3.Found, classes: list[str], note: str) -> str:
    counts = found.counts(len(classes))
    total = sum(counts)
    found_text = ", ".join(f"{c} x{k}" for c, k in zip(classes, counts, strict=True))
    parts = [sam3.NAME, f"{total} match{'' if total == 1 else 'es'}: {found_text}", f"{found.seconds:.1f}s"]
    if total == 0:
        parts.append("nothing above the detection threshold: lower it, or try other class names")
    capped = [c for c, cap in zip(classes, found.capped, strict=True) if cap]
    if capped:
        parts.append(f"only the {sam3.MAX_PER_PHRASE} most confident kept for " + ", ".join(capped))
    if note:
        parts.append(note)
    return " | ".join(parts)


def sam3_multiclass(image: str | None, classes: str, threshold: float,
                    panorama: bool = True) -> tuple[str, dict, str]:
    """Outline every instance of up to 8 classes of objects in an image, one colour per class, with Meta's SAM 3.

    Args:
        image: the image file.
        classes: the classes to find, separated by commas, at most 8, for example "person, dog, bicycle".
        threshold: the detection threshold (0 to 1). Matches that score lower are dropped; 0.5 is a good start.
        panorama: cut a panorama (at least 2.5 times wider than tall, or taller than wide) into overlapping square
            tiles, segment each and merge the results, so the model does not see it squashed. Default True.

    Returns:
        The image with each class tinted in its own colour and a legend under it; a summary with, per class, its
        colour, the number of instances, the share of the image its masks cover (area_percent) and the mean
        detection score, and the number of panorama tiles (0 if the image was segmented whole); and a line that
        says what was found.
    """
    names = sam3.parse_phrases(classes, MAX_CLASSES, "class name")
    threshold = sam3.check_threshold(threshold, "detection threshold")
    original = open_rgb(image, "an image (or send one from another tab)")
    sam3.load()
    sam3.check_lengths(names)
    img, found, note = sam3.segment_image(original, names, threshold, MASK_THRESHOLD, bool(panorama))
    overlay = sam3.blend(img, found.labels, CLASS_COLORS[found.phrase.astype(np.int64)], alpha=0.55)
    counts = found.counts(len(names))
    legend = [(f"{n} x{k}", tuple(int(c) for c in CLASS_COLORS[i]))
              for i, (n, k) in enumerate(zip(names, counts, strict=True))]
    overlay = _with_legend(overlay, legend)
    summary = _summary(found, names, threshold, img.width * img.height)
    return save_png(overlay, "sam3_multiclass_"), summary, _status(found, names, note)


DETAILS = f"""
Outline several classes at once with [SAM 3](https://huggingface.co/facebook/sam3) (Meta, *Segment Anything with
Concepts*): it looks at the image once, then finds every instance of each class name (up to {MAX_CLASSES}, separated
by commas) and tints each class in its own colour, with a legend under the image. The **summary** gives, per class, the
number of instances, the share of the image its masks cover (overlaps counted once) and the mean detection score. Where
classes overlap, the most confident match is shown. Short, concrete class names work best; lower the **detection
threshold** to find more. **Panoramas:** the model always looks at a square, so an image at least
{sam3.PANORAMA_RATIO} times wider than tall (or taller than wide) is cut into overlapping square tiles (at most
{sam3.MAX_TILES}); each tile is segmented and an object seen by two tiles is merged into one (turn this off under
**Settings**). Results are drawn at most {sam3.MAX_SIDE} pixels on the longer side (a tiled panorama: up to
{sam3.PANORAMA_MAX_PIXELS / 1e6:.1f} megapixels and {sam3.PANORAMA_MAX_SIDE} pixels long). Images only. The weights
(3.4 GB, downloaded on first use) are gated, under the
[SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE).
"""


def build() -> dict:
    """The multiclass segmentation tab (called inside its gr.Tab). Returns {"image_in": ...} for "Send to"."""
    ui.tool_header("Multiclass segmentation", "Name several classes: SAM 3 outlines each in its own colour.",
                   chips=["Meta SAM 3", "images only", ("SAM License", "warn")], details=DETAILS)
    with gr.Row(equal_height=False):
        with gr.Column():
            image_in = gr.Image(type="filepath", label="Image")
            classes = gr.Textbox(label=f"Classes to find (up to {MAX_CLASSES}, separated by commas)",
                                 placeholder="person, dog, bicycle")
            ui.note("One pass over the image, then one short text pass per class.")
            with gr.Accordion("Settings", open=False):
                threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Detection threshold")
                panorama = gr.Checkbox(value=True, label="Panoramas: cut very wide or tall images into tiles")
            run = ui.run_button("Outline the classes")
        with gr.Column():
            overlay_out = gr.Image(type="filepath", label="Classes", interactive=False)
            status = ui.status()
            summary_out = gr.JSON(label="Summary per class")

    inputs = [image_in, classes, threshold, panorama]
    outputs = [overlay_out, summary_out, status]
    run.click(sam3_multiclass, inputs, outputs)
    classes.submit(sam3_multiclass, inputs, outputs, api_visibility="private")
    return {"image_in": image_in}
