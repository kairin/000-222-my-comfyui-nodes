"""Relations tab: an open-vocabulary scene graph. Grounding DINO finds the objects named in a list, then RelateAnything
ranks the relations between them (subject, predicate, object) over a list of predicates. Both lists are plain text.

In the style of the Space hugging-apps/relateanything-demo. The relation model, maelic/relsgg-vits16plus (53 M
parameters), is a DINOv3 derivative under the DINOv3 License; its code (vendored in tabs/relsgg, see SOURCE.md there)
and Grounding DINO tiny are Apache-2.0. Built to the tab contract in tabs/README.md.
"""
import colorsys
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import ui_style as ui
from tabs.common import model_repo, open_rgb, save_png
from tabs.gpu import GPU, on_gpu
from tabs.relsgg.vocabulary import DEFAULT_PREDICATES

TAB_ID = "relate_anything"
TAB_LABEL = "Relations"
TAKES_IMAGE = True   # a sent image goes to its image input

REL_REPO = "maelic/relsgg-vits16plus"
REL_REVISION = "2db90096be5217bdc7a9003c042950f45723d105"   # pinned: a third-party upload
# The EMA weights (model.pth, 257 MB), the predicate text encoder and its CLIP tokenizer (45 + 3.6 MB) and the score
# calibration. Not the ONNX export, the predicate bank or the encoded training vocabulary (predicate_embeddings.npz).
REL_FILES = ["model.pth", "text_student.pt", "tokenizer.json", "tokenizer_config.json", "calibration.json"]
DET_REPO = "IDEA-Research/grounding-dino-tiny"
DET_FILES = ["model.safetensors", "*.json", "vocab.txt"]   # not pytorch_model.bin: the same weights again
NAME = "relsgg"           # the model's name at the start of the result line
MAX_SIDE = 2048           # images are drawn (and searched) at most this large
MAX_CLASSES = 80
MAX_PREDICATES = 200
MAX_TERM = 48             # characters in one object class or predicate
DET_MAX_TOKENS = 256      # Grounding DINO reads at most 256 text tokens
NMS_IOU = 0.65            # boxes that overlap more than this are one object (whatever their names)

DEFAULT_OBJECTS = (
    "person, hand, head, hat, shirt, bag, bicycle, motorcycle, car, bus, dog, cat, horse, bird, ball, frisbee, "
    "skateboard, surfboard, racket, bottle, cup, laptop, keyboard, phone, book, chair, table, couch, bed, plant, "
    "tree, building, road, sign, umbrella, helmet")
DEFAULT_PREDICATE_TEXT = ", ".join(DEFAULT_PREDICATES)
HEADERS = ["subject", "predicate", "object", "score", "graph"]
DECODES = [("One merged graph (calibrated scores)", "merged"),
           ("Two graphs: spatial and semantic", "split")]

_state = {"ra": None, "det": None, "proc": None}
_load_lock = threading.Lock()
_run_lock = threading.Lock()     # one call at a time installs a vocabulary and moves the shared models to the GPU
_emb_lock = threading.Lock()
_embeddings_cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()   # predicate list -> its embeddings (CPU)


# ---- models ----

def _build():
    """Download (once) and load both models, in fp32 on the CPU.

    RelateAnything stays fp32: its box and patch positions are Fourier features of up to 128 cycles per image, which
    bf16 weights and activations (8-bit mantissa) would blur. It was trained with fp32 weights under bf16 autocast, and
    runs that way on a GPU. Grounding DINO tiny (172 M parameters) stays fp32 for box precision.
    """
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    from tabs.relsgg.api import RelateAnything

    rel_dir = model_repo(REL_REPO, allow_patterns=REL_FILES, revision=REL_REVISION)
    det_dir = model_repo(DET_REPO, allow_patterns=DET_FILES)
    ra = RelateAnything.from_checkpoint(os.path.join(rel_dir, "model.pth"), device="cpu")
    proc = AutoProcessor.from_pretrained(det_dir)
    det = AutoModelForZeroShotObjectDetection.from_pretrained(det_dir, dtype=torch.float32).eval()
    return ra, det, proc


def load():
    """Both models and the detector's processor, loaded the first time (under a lock), in the main process."""
    if _state["ra"] is None:
        with _load_lock:
            if _state["ra"] is None:
                ra, det, proc = _build()
                _state["det"], _state["proc"] = det, proc
                _state["ra"] = ra
    return _state["ra"], _state["det"], _state["proc"]


def _embeddings(names: list[str]) -> np.ndarray:
    """The text embeddings of a predicate list (on the CPU, in milliseconds), kept for the last 16 lists."""
    key = tuple(names)
    with _emb_lock:
        if key in _embeddings_cache:
            _embeddings_cache.move_to_end(key)
            return _embeddings_cache[key]
    emb = _state["ra"].encode(names).numpy()
    with _emb_lock:
        _embeddings_cache[key] = emb
        while len(_embeddings_cache) > 16:
            _embeddings_cache.popitem(last=False)
    return emb


# ---- inputs ----

def _terms(text: str | None, what: str, most: int, example: str) -> list[str]:
    """Terms separated by commas (or new lines, semicolons, or periods as in Grounding DINO's "a. b." prompts),
    lowercase, trimmed, each one once. A gr.Error if there are none or too many."""
    terms = []
    for part in re.split(r"[,;.\n]", str(text or "")):
        part = " ".join(part.split()).lower()
        if part and part not in terms:
            terms.append(part)
    if not terms:
        raise gr.Error(f'Type one or more {what}s separated by commas, for example "{example}".')
    if len(terms) > most:
        raise gr.Error(f"Use at most {most} {what}s (you gave {len(terms)}).")
    long = [t for t in terms if len(t) > MAX_TERM]
    if long:
        raise gr.Error(f'"{long[0][:40]}..." is too long for a {what}: use a few words.')
    return terms


def _unit(value, what: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise gr.Error(f"The {what} must be between 0 and 1 (got {value}).")
    return value


def _count(value, low: int, high: int, what: str) -> int:
    value = int(round(float(value)))
    if not low <= value <= high:
        raise gr.Error(f"The {what} must be from {low} to {high} (got {value}).")
    return value


def _check_decode(value: str | None) -> str:
    value = (value or "merged").strip().lower()
    if value not in ("merged", "split"):
        raise gr.Error('The decode must be "merged" (one graph) or "split" (spatial and semantic graphs).')
    return value


def _check_classes_fit(classes: list[str]) -> None:
    """A gr.Error if the object list is longer than Grounding DINO reads (call after load())."""
    n = len(_state["proc"].tokenizer(". ".join(classes) + ".", verbose=False)["input_ids"])
    if n > DET_MAX_TOKENS:
        raise gr.Error(f"The object list is too long for Grounding DINO ({n} tokens, at most {DET_MAX_TOKENS}): "
                       "keep the objects that can be in this image.")


def _fit(image: Image.Image) -> tuple[Image.Image, str]:
    """The image at most MAX_SIDE pixels on its longer side, and a note for the result line if it was made smaller."""
    w, h = image.size
    if max(w, h) <= MAX_SIDE:
        return image, ""
    scale = MAX_SIDE / max(w, h)
    small = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    return small, f"drawn at {small.width}x{small.height} (input {w}x{h})"


# ---- inference ----

@dataclass
class Graph:
    """What one call found. Numpy and plain Python only, so it can leave a ZeroGPU worker."""
    boxes: np.ndarray                 # (N, 4) float32: x1 y1 x2 y2 in pixels of the image searched
    scores: np.ndarray                # (N,) float32: detection scores
    labels: list                      # (N,) the detected names (display only: the relation model never sees them)
    found: int = 0                    # objects found before keeping the most confident max_regions
    relations: list = field(default_factory=list)   # (subject, object, predicate, score, graph), best first
    seconds: float = 0.0


def _class_tokens(input_ids: list[int], tokenizer, n_classes: int) -> list[list[int]]:
    """For each class of the prompt "a. b. c.", the positions of its tokens (classes are separated by "." tokens)."""
    dot = tokenizer.convert_tokens_to_ids(".")
    special = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id}
    spans: list[list[int]] = [[] for _ in range(n_classes)]
    c = 0
    for pos, tid in enumerate(input_ids):
        if tid in special:
            continue
        if tid == dot:
            c += 1
        elif c < n_classes:
            spans[c].append(pos)
    return spans


def _detect(det, proc, dev: str, image: Image.Image, classes: list[str], threshold: float,
            max_regions: int) -> Graph:
    """Grounding DINO: boxes for the classes, one per object (class-agnostic NMS), the most confident first.

    Boxes and scores are those of GroundingDinoProcessor.post_process_grounded_object_detection (score: the query's
    best token). Each box is named after the listed class whose tokens score highest for it, rather than the words
    above a text threshold (which can be a fragment, or run several classes together)."""
    from torchvision.ops import nms

    inputs = proc(images=image, text=[classes], return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = det(**inputs)
    probs = out.logits[0].float().sigmoid().cpu()           # (queries, 256): each query against each text token
    cx, cy, bw, bh = out.pred_boxes[0].float().cpu().unbind(-1)
    scores = probs.max(-1).values
    picked = (scores > threshold).nonzero().flatten()
    if len(picked) == 0:
        return Graph(boxes=np.zeros((0, 4), np.float32), scores=np.zeros(0, np.float32), labels=[])
    w, h = image.width, image.height
    boxes = torch.stack([(cx - 0.5 * bw) * w, (cy - 0.5 * bh) * h, (cx + 0.5 * bw) * w, (cy + 0.5 * bh) * h], -1)
    boxes, scores, probs = boxes[picked], scores[picked], probs[picked]
    spans = _class_tokens(inputs["input_ids"][0].tolist(), proc.tokenizer, len(classes))
    per_class = torch.stack([probs[:, s].max(-1).values if s else torch.zeros(len(probs)) for s in spans], -1)
    names = [classes[i] for i in per_class.argmax(-1).tolist()]
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
    keep = nms(boxes, scores, iou_threshold=NMS_IOU)        # sorted by score
    found = len(keep)
    keep = keep[:max_regions].tolist()
    return Graph(boxes=boxes[keep].numpy().astype(np.float32), scores=scores[keep].numpy().astype(np.float32),
                 labels=[names[i] for i in keep], found=found)


def _duration(*args, **kwargs) -> int:
    """GPU seconds to reserve: both models' move to the GPU (0.9 GB) and two short passes (measured ~1.5 s in the
    reference Space), with room for a cold worker."""
    return 20


@GPU(duration=_duration)
def _scene_graph(image: Image.Image, classes: list[str], threshold: float, max_regions: int, names: list[str],
                 embeddings: np.ndarray, top_k: int, split: bool) -> Graph:
    """On the GPU: find the objects, then rank the relations between them over the predicates `names`."""
    t = time.perf_counter()
    ra, det, proc = load()   # already loaded by the caller in the main process; a no-op then
    with _run_lock, on_gpu(det, ra.model) as dev:
        graph = _detect(det, proc, dev, image, classes, threshold, max_regions)
        if len(graph.boxes) >= 2:
            ra.set_vocabulary(names, embeddings=embeddings)   # installed on the model's device, for this call
            with torch.inference_mode(), torch.autocast(device_type=dev, dtype=torch.bfloat16,
                                                         enabled=dev == "cuda"):
                out = ra.predict(image, graph.boxes, box_labels=graph.labels, topk=top_k,
                                 max_boxes=max_regions, decompose=split)
            streams = out.items() if split else [("merged", out)]
            graph.relations = [(int(r.subject_idx), int(r.object_idx), str(r.predicate), float(r.score), tag)
                               for tag, triplets in streams for r in triplets]
    graph.seconds = time.perf_counter() - t
    return graph


# ---- drawing ----

def _colors(n: int) -> list[tuple]:
    """n vivid, well-separated colours (golden-ratio hue steps)."""
    out = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb((0.08 + i * 0.618034) % 1.0, 0.75, 1.0)
        out.append((round(r * 255), round(g * 255), round(b * 255)))
    return out


def _font(size: int):
    """A sans-serif font of about `size` pixels: DejaVu if installed, else Pillow's own."""
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:   # Pillow < 10.1
        return ImageFont.load_default()


def _ink_on(color) -> tuple:
    """Black or white text, whichever reads better on `color`."""
    r, g, b = (int(c) for c in color[:3])
    return (20, 18, 16) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (250, 248, 244)


def _arrow(draw: ImageDraw.ImageDraw, p1, p2, color, width: int, dashed: bool) -> None:
    """A line from p1 to p2 (dashed for the spatial graph) with a filled head at p2."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    n = math.hypot(dx, dy)
    if n < 1:
        return
    ux, uy = dx / n, dy / n
    head = max(10.0, 4.5 * width)
    end = (p2[0] - ux * head * 0.8, p2[1] - uy * head * 0.8)
    if dashed:
        dash = max(8.0, 4.0 * width)
        length = max(0.0, n - head * 0.8)
        s = 0.0
        while s < length:
            e = min(length, s + dash)
            draw.line([(p1[0] + ux * s, p1[1] + uy * s), (p1[0] + ux * e, p1[1] + uy * e)], fill=color, width=width)
            s += 2 * dash
    else:
        draw.line([p1, end], fill=color, width=width)
    base = (p2[0] - ux * head, p2[1] - uy * head)
    draw.polygon([p2, (base[0] - uy * head * 0.45, base[1] + ux * head * 0.45),
                  (base[0] + uy * head * 0.45, base[1] - ux * head * 0.45)], fill=color)


def _place(rects: list, x: float, y: float, w: float, h: float, width: int, height: int) -> tuple[float, float]:
    """A spot for a w x h label near (x, y) that overlaps no label placed before (tries below, then above)."""
    def clear(px, py):
        return all(px + w <= a or px >= c or py + h <= b or py >= d for a, b, c, d in rects)

    x = min(max(0.0, x), max(0.0, width - w))
    for k in range(12):
        for py in (y + k * (h + 2), y - k * (h + 2)):
            py = min(max(0.0, py), max(0.0, height - h))
            if clear(x, py):
                rects.append((x, py, x + w, py + h))
                return x, py
    rects.append((x, y, x + w, y + h))
    return x, y


def _draw(image: Image.Image, graph: Graph, show_labels: bool = True) -> Image.Image:
    """Boxes, and an arrow from subject to object for each relation, with the predicate and its score; with
    show_labels, each box also carries its number and class name."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    side = max(out.size)
    size = max(12, round(side / 70))
    font = _font(size)
    line, pad = max(2, round(side / 500)), max(2, size // 5)
    colors = _colors(len(graph.boxes))
    centres = []
    for i, (x1, y1, x2, y2) in enumerate(graph.boxes.tolist()):
        draw.rectangle([x1, y1, x2, y2], outline=colors[i], width=line)
        centres.append(((x1 + x2) / 2, (y1 + y2) / 2))

    rel_labels = []   # (text, colour, x, y) at each arrow's middle, drawn after every arrow
    seen: dict = {}
    for s, o, predicate, score, tag in graph.relations:
        pair = (min(s, o), max(s, o))
        k = seen.get(pair, 0)   # several relations between the same two objects: side by side (0, +d, -d, +2d ...)
        seen[pair] = k + 1
        shift = ((k + 1) // 2) * max(8, 4 * line) * (1 if k % 2 else -1)
        (ax, ay), (bx, by) = centres[s], centres[o]
        n = math.hypot(bx - ax, by - ay) or 1.0
        ox, oy = -(by - ay) / n * shift, (bx - ax) / n * shift
        p1, p2 = (ax + ox, ay + oy), (bx + ox, by + oy)
        _arrow(draw, p1, p2, colors[s], line, dashed=(tag == "spatial"))
        rel_labels.append((f"{predicate} {score:.2f}", colors[s], (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2))

    rects: list = []

    def put(text, color, x, y, centred):
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left + 2 * pad, bottom - top + 2 * pad
        if centred:          # a relation label: centred on its arrow
            x, y = x - tw / 2, y - th / 2
        else:                # a box label: above the box, or inside its top edge if there is no room
            y = y - th if y >= th else y
        tx, ty = _place(rects, x, y, tw, th, out.width, out.height)
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=color)
        draw.text((tx + pad - left, ty + pad - top), text, fill=_ink_on(color), font=font)

    if show_labels:
        for i, (x1, y1, _x2, _y2) in enumerate(graph.boxes.tolist()):
            put(_name(graph, i), colors[i], x1, y1, centred=False)
    for text, color, x, y in rel_labels:
        put(text, color, x, y, centred=True)
    return out


# ---- outputs ----

def _name(graph: Graph, i: int) -> str:
    return f"#{i} {graph.labels[i]}"


def _json(graph: Graph, scale: float, size: tuple[int, int], decode: str, names: list[str]) -> dict:
    """The scene graph as plain data. Boxes in pixels of the input image (x1, y1, x2, y2)."""
    return {
        "image": {"width": size[0], "height": size[1]},
        "objects": [{"id": i, "label": graph.labels[i], "score": round(float(graph.scores[i]), 4),
                     "box": [round(float(v) * scale, 1) for v in graph.boxes[i]]} for i in range(len(graph.boxes))],
        "relations": [{"subject": s, "predicate": p, "object": o, "score": round(sc, 4), "graph": tag}
                      for s, o, p, sc, tag in graph.relations],
        "decode": decode,
        "scores": ("calibrated: about the chance that a person would call the relation true" if decode == "merged"
                   else "ranks within each graph (uncalibrated), not probabilities"),
        "predicates": names,
        "models": {"regions": DET_REPO, "relations": REL_REPO},
    }


def _status(graph: Graph, seconds: float, notes: list[str]) -> str:
    n, m = len(graph.boxes), len(graph.relations)
    parts = [NAME, f"{n} region{'' if n == 1 else 's'}, {m} relation{'' if m == 1 else 's'}", f"{seconds:.1f}s"]
    return " | ".join(parts + [x for x in notes if x])


def relate_anything(image: str | None, objects: str = DEFAULT_OBJECTS, predicates: str = DEFAULT_PREDICATE_TEXT,
                    threshold: float = 0.35, top_k: int = 10, decode: str = "merged", max_regions: int = 8,
                    min_score: float = 0.25, show_labels: bool = True) -> tuple[str, list[list], dict, str]:
    """Find objects in an image and rank the relations between them: an open-vocabulary scene graph (RelateAnything).

    Grounding DINO finds the objects named in `objects`; the RelateAnything relation model (maelic/relsgg-vits16plus)
    then scores ordered pairs of them against the predicates in `predicates`. The relation model sees the image and
    the boxes only, never the object names, so both lists can be any words.

    Args:
        image: the image file.
        objects: the objects to find, separated by commas, for example "person, horse, hat, road".
        predicates: the relations to choose from, separated by commas, for example "riding, holding, wearing, on".
        threshold: the detection threshold (0 to 1). Objects that score lower are dropped; 0.35 is a good start.
        top_k: the most relations to return (1 to 50); per graph when decode is "split".
        decode: "merged" for one graph with calibrated scores (about the chance that a person would call the relation
            true), or "split" for two graphs from the same pass, spatial (where things are) and semantic (what they
            do), whose scores are ranks, not probabilities.
        max_regions: the most objects kept, the most confident first (2 to 20).
        min_score: with decode "merged", relations that score lower are dropped (0 to 1). Not used with "split".
        show_labels: write each object's number and class name on its box (default True).

    Returns:
        The image with numbered boxes and an arrow from subject to object for each relation; a table of triplets
        (subject, predicate, object, score, graph); the scene graph as JSON (objects with their boxes in pixels of the
        input image, relations by object id); and a line "relsgg | N regions, M relations | seconds".
    """
    t = time.perf_counter()
    classes = _terms(objects, "object", MAX_CLASSES, "person, horse, hat")
    names = _terms(predicates, "predicate", MAX_PREDICATES, "riding, holding, next to")
    threshold = _unit(threshold, "detection threshold")
    min_score = _unit(min_score, "lowest relation score")
    top_k = _count(top_k, 1, 50, "number of relations (top-k)")
    max_regions = _count(max_regions, 2, 20, "most objects")
    decode = _check_decode(decode)
    source = open_rgb(image, "an image (or send one from another tab)")
    img, note = _fit(source)
    load()
    _check_classes_fit(classes)
    graph = _scene_graph(img, classes, threshold, max_regions, names, _embeddings(names), top_k, decode == "split")

    notes = [note]
    if len(graph.boxes) < 2:
        notes.append(f"relations need at least two objects ({len(graph.boxes)} found): lower the detection "
                     "threshold, or name objects that are in the image")
    elif decode == "merged":
        before = len(graph.relations)
        graph.relations = [r for r in graph.relations if r[3] >= min_score]
        if before and not graph.relations:
            notes.append(f"no relation scored {min_score:.2f} or more: lower the lowest relation score")
    if graph.found > len(graph.boxes):
        notes.append(f"kept the {len(graph.boxes)} most confident of {graph.found} objects")
    rows = [[_name(graph, s), p, _name(graph, o), round(sc, 3), tag] for s, o, p, sc, tag in graph.relations]
    scale = source.width / img.width
    return (save_png(_draw(img, graph, bool(show_labels)), "relate_anything_"), rows,
            _json(graph, scale, source.size, decode, names), _status(graph, time.perf_counter() - t, notes))


# ---- UI ----

def _decode_note(decode: str) -> str:
    if decode == "split":
        return ("Two graphs from the same pass: **spatial** (where things are, dashed arrows) and **semantic** (what "
                "they do). Each keeps the top-k; scores are ranks, not probabilities.")
    return ("One graph, the best predicate for each pair. Scores are calibrated: about the chance that a person would "
            "call the relation true.")


DETAILS = f"""
[RelateAnything](https://github.com/Maelic/RelateAnything) ([paper](https://arxiv.org/abs/2609.12552)) predicts
relations between regions of an image: it takes the image and boxes from any source and ranks *(subject, predicate,
object)* triplets over a predicate list given at run time. Here
[Grounding DINO tiny](https://huggingface.co/{DET_REPO}) finds the boxes from the **objects** list, and the relation
model [{REL_REPO}](https://huggingface.co/{REL_REPO}) (53 M parameters, a DINOv3 ViT-S+ tower) scores the pairs
against the **relations** list. Both lists are plain text: any words, no training. The relation model never sees the
object names (they are shown for reading only), and synonyms compete (*on*, *resting on*, *on top of*).

**Detection threshold**: how sure Grounding DINO must be (lower finds more, and more mistakes). **Most objects**: only
the most confident are kept (relations grow with the square of their number). **Top-k** and **lowest relation score**
limit the relations shown. **Graph decode**: one merged graph with calibrated scores, or two graphs from the same pass,
spatial (dashed arrows) and semantic. Arrows go from the subject to the object, in the subject's colour. The JSON gives
every object's box in pixels of the input image. Images are searched and drawn at most {MAX_SIDE} pixels on the longer
side; the relation model looks at a 448 x 448 copy, so small objects in a large photo are hard for it.

Downloads on first use: the relation model (306 MB: weights, text encoder, calibration) and Grounding DINO tiny (690
MB). The relation weights are under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) (not gated); the relsgg code (in
`tabs/relsgg`) and Grounding DINO tiny are Apache-2.0. The model's training annotations were generated with Gemma and
carry the Gemma Terms of Use notice (see the model card).
"""


def build() -> dict:
    """The Relations tab (called inside its gr.Tab). Returns {"image_in": ...} for "Send to"."""
    ui.tool_header("Relations", "Find objects, then rank the relations between them: an open-vocabulary scene graph.",
                   chips=["RelateAnything", "Grounding DINO", "open vocabulary", ("DINOv3 License", "warn"),
                          "Apache-2.0 code"], details=DETAILS)
    with gr.Row(equal_height=False):
        with gr.Column():
            image_in = gr.Image(type="filepath", label="Image")
            objects = gr.Textbox(value=DEFAULT_OBJECTS, lines=3, max_lines=8,
                                 label="Objects to find (separated by commas)")
            predicates = gr.Textbox(value=DEFAULT_PREDICATE_TEXT, lines=3, max_lines=8,
                                    label="Relations to choose from (separated by commas)")
            ui.note("Both lists are plain text: any words, no training. The relation model sees the boxes, not the "
                    "object names.")
            with gr.Accordion("Settings", open=False):
                with gr.Row():
                    threshold = gr.Slider(0.05, 0.9, value=0.35, step=0.05, label="Detection threshold")
                    max_regions = gr.Slider(2, 20, value=8, step=1, label="Most objects")
                with gr.Row():
                    top_k = gr.Slider(1, 50, value=10, step=1, label="Top-k relations")
                    min_score = gr.Slider(0.0, 0.95, value=0.25, step=0.05,
                                          label="Lowest relation score (merged graph)")
                show_labels = gr.Checkbox(value=True, label="Show region labels (number and class on each box)")
                with gr.Group():
                    decode = gr.Radio(DECODES, value="merged", label="Graph decode")
                decode_note = ui.note(_decode_note("merged"))
            run = ui.run_button("Find relations")
        with gr.Column():
            graph_out = gr.Image(type="filepath", label="Scene graph", interactive=False)
            with gr.Tabs():
                with gr.Tab("Triplets"):
                    table = gr.Dataframe(headers=HEADERS, datatype=["str", "str", "str", "number", "str"],
                                         interactive=False, label="Relations, best first", max_height=420)
                with gr.Tab("JSON"):
                    graph_json = gr.JSON(label="Scene graph (JSON)")
            status = ui.status()

    inputs = [image_in, objects, predicates, threshold, top_k, decode, max_regions, min_score, show_labels]
    outputs = [graph_out, table, graph_json, status]
    run.click(relate_anything, inputs, outputs)
    decode.change(_decode_note, decode, decode_note, api_visibility="private")
    return {"image_in": image_in}
