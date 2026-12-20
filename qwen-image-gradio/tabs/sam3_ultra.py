"""SAM 3 · Ultralytics tab: outline objects with Meta's SAM 3 or SAM 3.1, run through Ultralytics, and save the
outlines as YOLO labels (to train YOLO26 models). Four modes: Concepts (phrases), Exemplars (example boxes: every
similar object), Click (points and a box: one object) and Boxes from YOLO26 (a detector's boxes, then a mask each).

Built to the tab contract in tabs/README.md. Loading, inference and the labeling functions that the Dataset tab calls
(label_images, label_with_boxes) are in tabs/sam3_ultra_model.py. Ultralytics code is AGPL-3.0; the SAM 3 weights
are gated, under the SAM License.
"""
import os
from collections import Counter

import gradio as gr
from PIL import Image, ImageDraw

import ui_style as ui
from tabs import sam3_ultra_model as m
from tabs.common import open_rgb, path_of, save_png

TAB_ID = "sam3_ultra"
TAB_LABEL = "SAM 3 · Ultra"
TAKES_IMAGE = True

MODEL_CHOICES = [(name, key) for key, (_, _, name) in m.VERSIONS.items()]
LABEL_FORMATS = [("Outlines (YOLO segment)", "segment"), ("Boxes (YOLO detect)", "detect")]
YOLO_SIZES = {"n": "n: nano, fastest", "s": "s: small", "m": "m: medium", "l": "l: large", "x": "x: extra large"}
MAX_PHRASES = 16
VIEW_SIDE = 1280     # the clickable views are drawn at most this large; prompts are kept in the image's own pixels
POS, NEG = (46, 204, 113), (231, 76, 60)


def model_note(version: str) -> str:
    """The line under the model choice."""
    if version not in m.VERSIONS:
        return ""
    repo, name, _ = m.VERSIONS[version]
    size = {"sam3": "3.45 GB", "sam3.1": "3.50 GB"}.get(version, "")
    extra = (" Ultralytics loads it into the same image predictors as SAM 3 (its multiplex video tracker is not "
             "used here)." if version == "sam3.1" else "")
    return (f"`{name}` from `{repo}` ({size}, gated), downloaded on first use. One model is kept in memory: "
            f"switching loads the other.{extra}")


# ---- shared steps ----

def _status(version: str, what: str, found: m.Found, notes: list[str]) -> str:
    return " | ".join([m.display_name(version), what, f"{found.seconds:.1f}s", *[n for n in notes if n]])


def _outputs(image_path, small: Image.Image, factor: float, found: m.Found, version: str, what: str,
             label_format: str, notes: list[str], marks=None):
    """The overlay, the object gallery, the YOLO label file and the result line."""
    colors = m.instance_colors(len(found.objects))
    overlay = m.blend(small, found.labels, colors) if found.labels is not None else small.copy()
    m.draw_boxes(overlay, found.objects, colors, 1.0 / factor)
    if marks:
        marks(overlay, 1.0 / factor)
    stem = os.path.splitext(os.path.basename(path_of(image_path) or "image"))[0]
    label_path, skipped = m.save_labels(found.as_dict(str(path_of(image_path))), label_format, stem)
    if skipped:
        notes.append(f"{skipped} without an outline left out of the labels")
    if factor != 1.0:
        notes.append(f"worked at {small.width}x{small.height} (input {found.width}x{found.height}); labels in input "
                     "pixels")
    gallery = m.crops(small, found, colors, 1.0 / factor)
    if len(found.objects) > len(gallery):
        notes.append(f"gallery shows the first {len(gallery)}")
    return save_png(overlay, "sam3u_"), gallery, label_path, _status(version, what, found, notes)


def _prepare(image, model: str, conf: float, imgsz: float, label_format: str):
    version = m.check_version(model)
    conf = m.check_conf(conf)
    imgsz = m.check_imgsz(imgsz)
    if label_format not in {v for _, v in LABEL_FORMATS}:
        raise gr.Error("Pick a label format: segment or detect.")
    img = open_rgb(image, "an image (or send one from another tab)")
    small, factor = m.fit(img)
    return version, conf, imgsz, img, small, factor


# ---- the four modes (public API) ----

def sam3u_concepts(image: str | None, phrases: str, model: str = "sam3", conf: float = 0.25, imgsz: float = 1008,
                   label_format: str = "segment"):
    """Find and outline every object that matches one or more short phrases, with SAM 3 or SAM 3.1 (Ultralytics).

    Args:
        image: the image file.
        phrases: what to find: up to 16 short noun phrases, separated by commas or one per line ("person, bus").
            Their order gives the class index in the labels.
        model: "sam3" (SAM 3) or "sam3.1" (SAM 3.1).
        conf: the confidence threshold (0 to 1); 0.25 is a good start.
        imgsz: the image size the model works at: 644, 1008 (SAM 3's own) or 1288.
        label_format: "segment" (YOLO outlines) or "detect" (YOLO boxes) for the label file.

    Returns:
        The image with each object tinted, outlined and boxed; the objects (crops with name and confidence); a YOLO
        label file (.txt, class = phrase index, coordinates 0 to 1); and a line with the count per phrase.
    """
    words = m.parse_phrases(phrases, MAX_PHRASES)
    version, conf, imgsz, img, small, factor = _prepare(image, model, conf, imgsz, label_format)
    m.load(version)
    found = m.segment_semantic(small, factor, img.size, version, words, names=words, conf=conf, imgsz=imgsz)
    counts = Counter(o["cls"] for o in found.objects)
    n = len(found.objects)
    what = f"{n} found: " + ", ".join(f"{p} x{counts.get(i, 0)}" for i, p in enumerate(words))
    notes = ["nothing above the threshold: lower it, or try a shorter phrase"] if n == 0 else []
    return _outputs(image, small, factor, found, version, what, label_format, notes)


def sam3u_exemplars(image: str | None, boxes: str, model: str = "sam3", conf: float = 0.25, imgsz: float = 1008,
                    label_format: str = "segment", phrase: str = "", class_name: str = "object"):
    """Find every object that looks like the example boxes (SAM 3 image exemplars), with SAM 3 or SAM 3.1.

    Args:
        image: the image file.
        boxes: example boxes in image pixels, one per line: "x1, y1, x2, y2"; add "-" at the end of a line for a
            negative example (something that must not match). At least one positive box.
        model: "sam3" (SAM 3) or "sam3.1" (SAM 3.1).
        conf: the confidence threshold (0 to 1).
        imgsz: the image size the model works at: 644, 1008 or 1288.
        label_format: "segment" (YOLO outlines) or "detect" (YOLO boxes) for the label file.
        phrase: optional short phrase that the matches must also fit (for example "apple").
        class_name: the class name of the matches in the labels (class index 0).

    Returns:
        The image with each match outlined; the matches (crops); a YOLO label file (.txt, class 0); and a line with
        the number of matches.
    """
    prompts = m.parse_boxes(boxes)
    if not any(label == 1 for _, label in prompts):
        raise gr.Error("Mark at least one positive example box: click two opposite corners on the image.")
    version, conf, imgsz, img, small, factor = _prepare(image, model, conf, imgsz, label_format)
    w, h = img.size
    clipped = []
    for (x1, y1, x2, y2), label in prompts:
        x1, x2 = min(max(x1, 0), w), min(max(x2, 0), w)
        y1, y2 = min(max(y1, 0), h), min(max(y2, 0), h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            raise gr.Error(f"The box {x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f} is outside the image ({w}x{h}).")
        clipped.append(([x1 / factor, y1 / factor, x2 / factor, y2 / factor], label))
    phrase = " ".join((phrase or "").split())
    name = " ".join((class_name or "").split()) or phrase or "object"
    m.load(version)
    found = m.segment_semantic(small, factor, img.size, version, [phrase] if phrase else None,
                               bboxes=[b for b, _ in clipped], box_labels=[lab for _, lab in clipped], names=[name],
                               conf=conf, imgsz=imgsz)
    n = len(found.objects)
    pos = sum(1 for _, lab in prompts if lab == 1)
    what = (f"{n} match{'' if n == 1 else 'es'} for {pos} positive"
            f"{f' and {len(prompts) - pos} negative' if len(prompts) > pos else ''} example{'s' * (len(prompts) > 1)}"
            f"{f' and {phrase!r}' if phrase else ''}")
    notes = ["nothing above the threshold: lower it, or mark another example"] if n == 0 else []

    def marks(im, s):
        _draw_box_prompts(im, s, prompts)

    return _outputs(image, small, factor, found, version, what, label_format, notes, marks)


def sam3u_click(image: str | None, prompts: str, model: str = "sam3", imgsz: float = 1008,
                label_format: str = "segment", class_name: str = "object"):
    """Outline one object from clicks: points on it, points not on it, and at most one box (SAM interactive).

    Args:
        image: the image file.
        prompts: one prompt per line, in image pixels: "+ x, y" (a point on the object), "- x, y" (a point not on
            it), "box x1, y1, x2, y2" (at most one). At least one + point or the box.
        model: "sam3" (SAM 3) or "sam3.1" (SAM 3.1).
        imgsz: the image size the model works at: 644, 1008 or 1288.
        label_format: "segment" (YOLO outline) or "detect" (YOLO box) for the label file.
        class_name: the class name of the object in the labels (class index 0).

    Returns:
        The image with the object outlined and the prompts drawn; the object (crop); a YOLO label file (.txt,
        class 0); and a line with the mask's score.
    """
    points, labels, box = m.parse_clicks(prompts)
    if box is None and 1 not in labels:
        raise gr.Error("Click at least one point on the object (positive), or draw a box around it.")
    version, _, imgsz, img, small, factor = _prepare(image, model, 0.25, imgsz, label_format)
    w, h = img.size
    if any(not (0 <= x <= w and 0 <= y <= h) for x, y in points):
        raise gr.Error(f"A point is outside the image ({w}x{h}).")
    name = " ".join((class_name or "").split()) or "object"
    m.load(version, interactive=True)
    found = m.segment_clicks(small, factor, img.size, version, [[x / factor, y / factor] for x, y in points], labels,
                             None if box is None else [v / factor for v in box], name=name, imgsz=imgsz)
    what = (f"1 object, mask score {found.objects[0]['conf']:.2f}" if found.objects else "no mask: add points")
    what += f" ({sum(labels)} + / {len(labels) - sum(labels)} - points{', 1 box' if box else ''})"

    def marks(im, s):
        _draw_click_prompts(im, s, points, labels, box, None)

    return _outputs(image, small, factor, found, version, what, label_format, [], marks)


def _coco_ids(text: str | None) -> list[int] | None:
    """COCO class ids for names separated by commas (all YOLO26 detect models use the 80 COCO classes)."""
    if not (text or "").strip():
        return None
    from ultralytics.utils import ROOT, YAML

    names = {str(v).lower(): int(k) for k, v in YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"].items()}
    ids, unknown = [], []
    for part in text.replace("\n", ",").split(","):
        part = " ".join(part.split()).lower()
        if part in names:
            ids.append(names[part])
        elif part:
            unknown.append(part)
    if unknown:
        raise gr.Error(f"Not a COCO class: {', '.join(unknown)}. YOLO26 detect knows the 80 COCO classes (person, "
                       "car, dog, cup ...).")
    return sorted(set(ids))


def sam3u_yolo_boxes(image: str | None, size: str = "s", only_classes: str = "", model: str = "sam3",
                     conf: float = 0.25, imgsz: float = 1008, label_format: str = "segment"):
    """Detect objects with a YOLO26 model, then outline each box with SAM 3 or SAM 3.1 (Ultralytics' auto-annotate).

    Args:
        image: the image file.
        size: the YOLO26 detect model size: n, s, m, l or x (small and fast to large and accurate).
        only_classes: optional COCO class names separated by commas ("person, car"); empty keeps all 80 classes.
        model: "sam3" (SAM 3) or "sam3.1" (SAM 3.1).
        conf: the detector's confidence threshold (0 to 1).
        imgsz: the image size SAM works at: 644, 1008 or 1288 (the detector works at 640).
        label_format: "segment" (YOLO outlines) or "detect" (YOLO boxes) for the label file.

    Returns:
        The image with each detection outlined; the objects (crops); a YOLO label file (.txt, class = COCO class id,
        as the detector numbers them); and a line with the count per class.
    """
    from tabs import yolo26

    if size not in YOLO_SIZES:
        raise gr.Error(f"Pick a YOLO26 size: {', '.join(YOLO_SIZES)}.")
    classes = _coco_ids(only_classes)
    version, conf, imgsz, img, small, factor = _prepare(image, model, conf, imgsz, label_format)
    weights = yolo26.weights(yolo26.model_name("detect", size))
    m.load(version, interactive=True)
    found = m.segment_yolo_boxes(small, factor, img.size, version, weights, conf=conf, classes=classes, imgsz=imgsz)
    counts = Counter(o["name"] for o in found.objects)
    n = len(found.objects)
    what = (f"yolo26{size} + SAM: {n} found" + (": " + ", ".join(f"{k} x{v}" for k, v in counts.most_common())
                                                 if n else ""))
    notes = ["no detections above the threshold"] if n == 0 else []
    return _outputs(image, small, factor, found, version, what, label_format, notes)


# ---- clickable views (UI only) ----

def _marker(draw: ImageDraw.ImageDraw, x: float, y: float, r: float, color, cross: bool = False) -> None:
    if cross:
        draw.line([x - r, y, x + r, y], fill=color, width=max(2, int(r / 3)))
        draw.line([x, y - r, x, y + r], fill=color, width=max(2, int(r / 3)))
    else:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(255, 255, 255), width=max(1, int(r / 4)))


def _draw_box_prompts(im: Image.Image, s: float, prompts, pending=None) -> None:
    draw = ImageDraw.Draw(im)
    width = max(2, round(max(im.size) / 400))
    for (x1, y1, x2, y2), label in prompts:
        draw.rectangle([x1 * s, y1 * s, x2 * s, y2 * s], outline=POS if label else NEG, width=width)
    if pending:
        _marker(draw, pending[0] * s, pending[1] * s, max(6, max(im.size) / 90), POS, cross=True)


def _draw_click_prompts(im: Image.Image, s: float, points, labels, box, pending) -> None:
    draw = ImageDraw.Draw(im)
    r = max(5, max(im.size) / 150)
    if box:
        draw.rectangle([v * s for v in box], outline=POS, width=max(2, round(max(im.size) / 400)))
    for (x, y), label in zip(points, labels, strict=True):
        _marker(draw, x * s, y * s, r, POS if label else NEG)
    if pending:
        _marker(draw, pending[0] * s, pending[1] * s, max(6, max(im.size) / 90), POS, cross=True)


def _view(image, draw_fn) -> str | None:
    """The image at most VIEW_SIDE pixels, with prompts drawn by draw_fn(view, scale)."""
    if not path_of(image):
        return None
    view, factor = m.fit(open_rgb(image), VIEW_SIDE)
    view = view.copy()
    draw_fn(view, 1.0 / factor)
    return save_png(view, "sam3u_view_")


def _safe(parse, text, empty):
    try:
        return parse(text)
    except gr.Error:
        return empty


def _ex_view(image, text, pending):
    return _view(image, lambda im, s: _draw_box_prompts(im, s, _safe(m.parse_boxes, text, []), pending))


def _ck_view(image, text, pending):
    def draw(im, s):
        points, labels, box = _safe(m.parse_clicks, text, ([], [], None))
        _draw_click_prompts(im, s, points, labels, box, pending)
    return _view(image, draw)


def _click_xy(image, evt: gr.SelectData) -> tuple[int, int]:
    """The clicked point in the image's own pixels."""
    if not path_of(image):
        raise gr.Error("Add an image first.")
    img = open_rgb(image)
    _, factor = m.fit(img, VIEW_SIDE)
    x, y = evt.index[0], evt.index[1]
    return (int(round(min(max(x * factor, 0), img.width - 1))), int(round(min(max(y * factor, 0), img.height - 1))))


def on_image(image):
    """A new image: clear the prompts and show it in both clickable views."""
    view = _view(image, lambda im, s: None)
    return view, "", None, view, "", None


def ex_click(image, text, pending, sign, evt: gr.SelectData):
    """Exemplars: the first click is a corner, the second closes the box."""
    x, y = _click_xy(image, evt)
    if pending is None:
        pending = [x, y]
    else:
        x1, x2 = sorted((pending[0], x))
        y1, y2 = sorted((pending[1], y))
        pending = None
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            line = f"{x1}, {y1}, {x2}, {y2}" + (" -" if sign == "neg" else "")
            text = ((text or "").rstrip("\n") + "\n" + line).lstrip("\n")
    return text, pending, _ex_view(image, text, pending)


def ck_click(image, text, pending, kind, evt: gr.SelectData):
    """Click: add a point (+ or -), or a box corner (a new box replaces the old one)."""
    x, y = _click_xy(image, evt)
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if kind == "box":
        if pending is None:
            pending = [x, y]
        else:
            x1, x2 = sorted((pending[0], x))
            y1, y2 = sorted((pending[1], y))
            pending = None
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                lines = [ln for ln in lines if not ln.strip().lower().startswith("box")]
                lines.append(f"box {x1}, {y1}, {x2}, {y2}")
    else:
        pending = None
        lines.append(f"{'-' if kind == 'neg' else '+'} {x}, {y}")
    text = "\n".join(lines)
    return text, pending, _ck_view(image, text, pending)


def _undo(text, pending):
    if pending is not None:
        return text, None
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    return "\n".join(lines[:-1]), None


def ex_undo(image, text, pending):
    text, pending = _undo(text, pending)
    return text, pending, _ex_view(image, text, pending)


def ck_undo(image, text, pending):
    text, pending = _undo(text, pending)
    return text, pending, _ck_view(image, text, pending)


def clear_prompts(image):
    return "", None, _view(image, lambda im, s: None)


DETAILS = f"""
Meta's [SAM 3](https://huggingface.co/facebook/sam3) and [SAM 3.1](https://huggingface.co/facebook/sam3.1), run
through [Ultralytics](https://docs.ultralytics.com/models/sam-3/), to make labels for training YOLO26 models.

- **Concepts**: type phrases ("person, bus"); every match is outlined. Class index = the phrase's position.
- **Exemplars**: click two opposite corners of an example object; SAM 3 finds every object that looks like it. Mark a
  box as negative to exclude look-alikes. An optional phrase narrows the matches.
- **Click**: + points on one object, - points off it, and at most one box: one mask (SAM interactive).
- **Boxes from YOLO26**: a YOLO26 detect model (n to x, the 80 COCO classes) finds boxes, then SAM 3 outlines each one
  (Ultralytics' auto-annotate idea). Class index = the COCO id.

**Labels**: a `.txt` file per run in YOLO format (outlines for *segment*, boxes for *detect*), coordinates 0 to 1,
named after the image: put it in `labels/` next to the image in `images/`, with the class names in `data.yaml` in the
same order. Objects without an outline are left out of segment labels. **Confidence threshold**: matches that score
lower are dropped (also the detector's threshold). **Image size**: the side the model works at (1008 is SAM 3's own;
larger finds smaller objects, slower). Images larger than {m.MAX_SIDE} pixels are reduced first; the labels are in the
input's pixels.

The weights (3.5 GB each, downloaded on first use) are gated: accept the
[SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE) on each model page and set `HF_TOKEN`. One model
is kept in memory. SAM 3.1 is used for images only. Ultralytics code is
[AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
"""


def build() -> dict:
    """The SAM 3 · Ultralytics tab (called inside its gr.Tab). Returns {"image_in": ...} for "Send to"."""
    ui.tool_header("SAM 3 · Ultralytics", "Outline objects by phrase, example box, click or YOLO26 box, and save "
                   "YOLO labels.", chips=["Ultralytics", ("AGPL-3.0", "warn"), "Meta SAM 3 / 3.1",
                                          ("SAM License (gated)", "warn")], details=DETAILS)
    with gr.Row(equal_height=False):
        with gr.Column():
            with gr.Group():
                model = gr.Dropdown(MODEL_CHOICES, value="sam3", label="Model")
            note = ui.note(model_note("sam3"))
            with gr.Accordion("Settings", open=False):
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold",
                                 info="Concepts, Exemplars and the YOLO26 detector.")
                imgsz = gr.Radio(m.IMG_SIZES, value=m.IMGSZ, label="Image size the model works at")
                label_format = gr.Radio(LABEL_FORMATS, value="segment", label="Label format")
            image_in = gr.Image(type="filepath", label="Image", height=320)
            with gr.Tabs():
                with gr.Tab("Concepts"):
                    phrases = gr.Textbox(label=f"What to find (up to {MAX_PHRASES} phrases, commas or one per line)",
                                         placeholder="person, bus, glasses", lines=2)
                    ui.note("Short noun phrases work best. Their order gives the class index in the labels.")
                    run_concepts = ui.run_button("Find and outline")
                with gr.Tab("Exemplars"):
                    ex_view = gr.Image(type="filepath", label="Click two opposite corners of each example",
                                       interactive=False)
                    with gr.Group():
                        ex_sign = gr.Radio([("Positive example", "pos"), ("Negative example", "neg")], value="pos",
                                           label="Next box")
                    ex_boxes = gr.Textbox(label='Example boxes (x1, y1, x2, y2 in pixels; "-" at the end = negative)',
                                          lines=3, placeholder="480, 290, 590, 650")
                    with gr.Row():
                        ex_undo_btn = gr.Button("Undo", size="sm", variant="secondary")
                        ex_clear_btn = gr.Button("Clear boxes", size="sm", variant="secondary")
                    with gr.Row():
                        ex_phrase = gr.Textbox(label="Phrase (optional)", placeholder="apple")
                        ex_name = gr.Textbox(value="object", label="Class name in the labels")
                    run_exemplars = ui.run_button("Find similar objects")
                with gr.Tab("Click"):
                    ck_view = gr.Image(type="filepath", label="Click on the object", interactive=False)
                    with gr.Group():
                        ck_kind = gr.Radio([("Point on it (+)", "pos"), ("Point not on it (-)", "neg"),
                                            ("Box (two corners)", "box")], value="pos", label="Next click")
                    ck_prompts = gr.Textbox(label='Prompts ("+ x, y", "- x, y", "box x1, y1, x2, y2"; pixels)',
                                            lines=3, placeholder="+ 520, 410")
                    with gr.Row():
                        ck_undo_btn = gr.Button("Undo", size="sm", variant="secondary")
                        ck_clear_btn = gr.Button("Clear prompts", size="sm", variant="secondary")
                    ck_name = gr.Textbox(value="object", label="Class name in the labels")
                    run_click = ui.run_button("Outline this object")
                with gr.Tab("Boxes from YOLO26"):
                    with gr.Group():
                        yolo_size = gr.Radio([(label, key) for key, label in YOLO_SIZES.items()], value="s",
                                             label="YOLO26 detect model")
                    only = gr.Textbox(label="Only these COCO classes (optional, commas)", placeholder="person, car")
                    ui.note("The detector's boxes and COCO class ids are kept; SAM adds the outline of each box.")
                    run_yolo = ui.run_button("Detect, then outline each box")
        with gr.Column():
            overlay_out = gr.Image(type="filepath", label="Result", interactive=False)
            gallery_out = gr.Gallery(label="Objects", columns=4, height=300, object_fit="contain")
            labels_out = gr.File(label="YOLO labels (.txt)", interactive=False)
            status = ui.status()

    ex_pending, ck_pending = gr.State(None), gr.State(None)
    outputs = [overlay_out, gallery_out, labels_out, status]
    model.change(model_note, model, note, api_visibility="private")
    image_in.change(on_image, image_in, [ex_view, ex_boxes, ex_pending, ck_view, ck_prompts, ck_pending],
                    api_visibility="private")

    ex_view.select(ex_click, [image_in, ex_boxes, ex_pending, ex_sign], [ex_boxes, ex_pending, ex_view],
                   api_visibility="private")
    ex_undo_btn.click(ex_undo, [image_in, ex_boxes, ex_pending], [ex_boxes, ex_pending, ex_view],
                      api_visibility="private")
    ex_clear_btn.click(clear_prompts, image_in, [ex_boxes, ex_pending, ex_view], api_visibility="private")
    ex_boxes.input(_ex_view, [image_in, ex_boxes, ex_pending], ex_view, api_visibility="private",
                   trigger_mode="always_last")
    ck_view.select(ck_click, [image_in, ck_prompts, ck_pending, ck_kind], [ck_prompts, ck_pending, ck_view],
                   api_visibility="private")
    ck_undo_btn.click(ck_undo, [image_in, ck_prompts, ck_pending], [ck_prompts, ck_pending, ck_view],
                      api_visibility="private")
    ck_clear_btn.click(clear_prompts, image_in, [ck_prompts, ck_pending, ck_view], api_visibility="private")
    ck_prompts.input(_ck_view, [image_in, ck_prompts, ck_pending], ck_view, api_visibility="private",
                     trigger_mode="always_last")

    common = [model, conf, imgsz, label_format]
    run_concepts.click(sam3u_concepts, [image_in, phrases, *common], outputs)
    phrases.submit(sam3u_concepts, [image_in, phrases, *common], outputs, api_visibility="private")
    run_exemplars.click(sam3u_exemplars, [image_in, ex_boxes, *common, ex_phrase, ex_name], outputs)
    run_click.click(sam3u_click, [image_in, ck_prompts, model, imgsz, label_format, ck_name], outputs)
    run_yolo.click(sam3u_yolo_boxes, [image_in, yolo_size, only, *common], outputs)
    return {"image_in": image_in}
