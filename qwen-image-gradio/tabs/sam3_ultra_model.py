"""SAM 3 and SAM 3.1 through Ultralytics: loading, inference and labeling (for the "SAM 3 · Ultra" tab and the
Dataset tab).

Ultralytics 8.4 runs Meta's SAM 3 checkpoints with its own code: `SAM3SemanticPredictor` (text phrases and example
boxes: every match in the image) and `SAM3Predictor` (points and boxes: one object per prompt). SAM 3.1
(`sam3.1_multiplex.pt`) loads into the same image predictors. Both checkpoints are gated (SAM License).

Loading: the checkpoint goes only through Ultralytics' `build_sam3_image_model` and `build_interactive_sam3`, whose
`_load_checkpoint` reads it with `torch_load(f, weights_only=True)`. The interactive (point and box) model is built
without its own vision backbone and reuses the semantic model's one: the checkpoint has one vision backbone (under
`detector.`), and both builders copy those same tensors, so sharing it saves 462 M parameters. One variant (SAM 3 or
SAM 3.1) is kept at a time, in CPU memory in fp16 (about 1.7 GB), and moved to the GPU only inside @GPU functions.

Not a tab: no TAB_ID, so app.py does not list it.
"""
import contextlib
import gc
import math
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from tabs.common import model_repo
from tabs.gpu import GPU, on_gpu

# version key: (repo, file, display name)
VERSIONS = {
    "sam3": ("facebook/sam3", "sam3.pt", "SAM 3"),
    "sam3.1": ("facebook/sam3.1", "sam3.1_multiplex.pt", "SAM 3.1"),
}
# The commits the lab loads (a later upload to these third-party repos cannot change it). sam3.pt: 3,450,062,241
# bytes; sam3.1_multiplex.pt: 3,502,755,717 bytes.
REVISIONS = {"sam3": "3c879f39826c281e95690f02c7821c4de09afae7", "sam3.1": "daa63191845a41281374e725f4c9e51c7a824460"}
IMG_SIZES = [644, 1008, 1288]   # the side the model works at (a multiple of its 14-pixel patch); 1008 is SAM 3's own
IMGSZ = 1008
MAX_SIDE = 2048                 # images are cut to this side before inference; coordinates are mapped back
BATCH = 32                      # the most images per GPU call when labeling
YOLO_IMGSZ = 640
YOLO_MAX_DET = 100
_BOX_CHUNK = 32                 # box prompts per mask-decoder pass (bounds the full-size masks in VRAM)

_state = {"version": None, "semantic": None, "interactive": None, "path": None}
_load_lock = threading.Lock()   # loading happens in the main process, outside GPU time
_run_lock = threading.Lock()    # one call at a time moves the shared model to the GPU and back


# ---- loading ----

def check_version(version: str) -> str:
    """The version key ("sam3" or "sam3.1"), or a gr.Error."""
    if version not in VERSIONS:
        raise gr.Error(f"Pick a model: {', '.join(VERSIONS)} (got {version!r}).")
    return version


def display_name(version: str) -> str:
    return VERSIONS.get(version, ("", "", version))[2]


def checkpoint(version: str) -> str:
    """The local path of the version's checkpoint (3.5 GB, downloaded once; the repos are gated)."""
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    repo, name, _ = VERSIONS[check_version(version)]
    try:
        folder = model_repo(repo, allow_patterns=[name], revision=REVISIONS[version])
    except (GatedRepoError, RepositoryNotFoundError) as err:
        raise gr.Error(f"{repo} is gated: accept its license on huggingface.co/{repo}, then set HF_TOKEN to a token "
                       "of that account.") from err
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        raise gr.Error(f"{name} was not found in {repo}.")
    return path


def _build_semantic(path: str):
    """The text and example-box model (vision backbone, text encoder, detector), fp16 on the CPU."""
    from ultralytics.models.sam.build_sam3 import build_sam3_image_model

    return build_sam3_image_model(path).half().eval()   # _load_checkpoint: torch_load(f, weights_only=True)


def _build_interactive(path: str, semantic):
    """The point and box model (SAM heads, 12 M parameters) on the semantic model's vision backbone."""
    from ultralytics.models.sam.build_sam3 import build_interactive_sam3
    from ultralytics.models.sam.sam3.vl_combiner import SAM3VLBackbone

    model = build_interactive_sam3(path, with_backbone=False)   # _load_checkpoint: torch_load(f, weights_only=True)
    # What build_interactive_sam3(with_backbone=True) builds, around the same (shared) vision backbone module.
    model.image_encoder = SAM3VLBackbone(scalp=1, visual=semantic.backbone.vision_backbone, text=None)
    return model.half().eval()


def _free() -> None:
    _state.update(version=None, semantic=None, interactive=None, path=None)
    gc.collect()


def load(version: str, interactive: bool = False):
    """The (semantic, interactive) models of a version, loaded the first time, in the main process. Loading another
    version frees the one in memory first. The interactive model is built only when `interactive` is True."""
    check_version(version)
    s = _state
    if s["version"] == version and s["semantic"] is not None and (not interactive or s["interactive"] is not None):
        return s["semantic"], s["interactive"]
    with _load_lock:
        if _state["version"] != version or _state["semantic"] is None:
            path = checkpoint(version)   # download (once) before the old model is freed
            _free()
            _state["semantic"] = _build_semantic(path)
            _state.update(version=version, path=path)
        if interactive and _state["interactive"] is None:
            _state["interactive"] = _build_interactive(_state["path"], _state["semantic"])
        return _state["semantic"], _state["interactive"]


def loaded() -> str | None:
    """The version in memory now, or None."""
    return _state["version"]


def _predictor(kind: str, model, dev: str, conf: float, imgsz: int):
    """A new Ultralytics predictor around a model already in memory (no checkpoint is read here)."""
    from ultralytics.models.sam import SAM3Predictor, SAM3SemanticPredictor

    cls = SAM3SemanticPredictor if kind == "semantic" else SAM3Predictor
    p = cls(overrides=dict(conf=float(conf), task="segment", mode="predict", imgsz=int(imgsz), quantize=16,
                           save=False, verbose=False, device=dev))
    p.setup_model(model=model, verbose=False)   # .to(dev); fp16 on a GPU, fp32 on the CPU
    return p


# ---- images and prompts ----

def open_upright(path: str) -> Image.Image:
    """An image file, EXIF rotation applied, RGB (width and height in labels are of this upright image)."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def fit(image: Image.Image, side: int = MAX_SIDE) -> tuple[Image.Image, float]:
    """The image at most `side` pixels on its longer side, and the factor from its pixels to the input's."""
    w, h = image.size
    if max(w, h) <= side:
        return image, 1.0
    s = side / max(w, h)
    small = image.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
    return small, w / small.width


def _bgr(image: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])


def check_conf(value) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise gr.Error(f"The confidence threshold must be between 0 and 1 (got {value}).")
    return value


def check_imgsz(value) -> int:
    value = int(value)
    if value not in IMG_SIZES:
        raise gr.Error(f"The image size must be one of {IMG_SIZES} (got {value}).")
    return value


def parse_phrases(text: str | None, most: int = 16) -> list[str]:
    """Phrases separated by commas or new lines, trimmed, each one once. A gr.Error if there are none or too many."""
    phrases = {}
    for part in re.split(r"[,\n;]", text or ""):
        part = " ".join(part.split())
        if part and part.lower() not in phrases:
            phrases[part.lower()] = part
    if not phrases:
        raise gr.Error('Type what to find: one or more short phrases, separated by commas, for example "dog, red car".')
    if len(phrases) > most:
        raise gr.Error(f"Use at most {most} phrases (you gave {len(phrases)}).")
    return list(phrases.values())


def check_classes(classes) -> list[str]:
    """Class names for labeling: each one a non-empty phrase, no duplicates (their order gives the class index)."""
    names = [" ".join(str(c).split()) for c in (classes or [])]
    if not names or any(not n for n in names):
        raise gr.Error("Give one or more class names (none may be empty).")
    seen = {}
    for i, n in enumerate(names):
        if n.lower() in seen:
            raise gr.Error(f'Class "{n}" is listed twice (at {seen[n.lower()]} and {i}).')
        seen[n.lower()] = i
    return names


def _numbers(line: str) -> list[float]:
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", line)]


def parse_boxes(text: str | None) -> list[tuple[list[float], int]]:
    """Example boxes, one per line: "x1, y1, x2, y2" (pixels), with "-" at the end for a negative example.
    Returns [(box, label)], label 1 (positive) or 0 (negative)."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        negative = line.endswith("-") or line.lower().endswith("neg")
        nums = _numbers(line.rstrip("+-").rstrip())
        if len(nums) != 4:
            raise gr.Error(f'"{line}" is not a box: write x1, y1, x2, y2 (pixels), and "-" at the end for a negative '
                           "example.")
        x1, y1, x2, y2 = nums
        box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
            raise gr.Error(f'The box "{line}" has no area.')
        out.append((box, 0 if negative else 1))
    return out


def parse_clicks(text: str | None) -> tuple[list[list[float]], list[int], list[float] | None]:
    """Prompts for one object, one per line: "+ x, y" (a point on it), "- x, y" (a point not on it) and at most one
    "box x1, y1, x2, y2". Returns (points, labels, box)."""
    points, labels, box = [], [], None
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        nums = _numbers(line.lstrip("+-"))
        if line.lower().startswith("box"):
            if len(nums) != 4:
                raise gr.Error(f'"{line}" is not a box: write box x1, y1, x2, y2.')
            if box is not None:
                raise gr.Error("Click makes one object at a time: use at most one box.")
            x1, y1, x2, y2 = nums
            box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        elif line[0] in "+-":
            if len(nums) != 2:
                raise gr.Error(f'"{line}" is not a point: write + x, y (on the object) or - x, y (not on it).')
            points.append(nums)
            labels.append(0 if line[0] == "-" else 1)
        else:
            raise gr.Error(f'"{line}": start a line with + (a point on the object), - (a point not on it) or box.')
    return points, labels, box


# ---- results ----

@dataclass
class Found:
    """What SAM 3 found in one image: the labeling dict's objects, plus a label map for drawing. Numpy and plain
    Python only, so it can leave a ZeroGPU worker."""
    width: int                      # the input image (upright), pixels
    height: int
    objects: list = field(default_factory=list)   # [{"cls", "name", "conf", "box", "polygon"}], input pixels
    labels: np.ndarray | None = None   # (h, w) int16 at the drawn size: 0 = nothing, k = objects[k - 1]
    seconds: float = 0.0

    def as_dict(self, path: str) -> dict:
        return {"path": path, "width": self.width, "height": self.height, "objects": self.objects}


def polygon(mask: np.ndarray, factor: float = 1.0, size: tuple[int, int] | None = None) -> list | None:
    """The largest outer contour of a mask, simplified (Douglas-Peucker, 0.1 % of its length), in input pixels, or
    None if it has fewer than 3 points. factor maps mask pixels to input pixels; size (w, h) clips them."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, max(0.5, 0.001 * cv2.arcLength(c, True)), True).reshape(-1, 2).astype(np.float64)
    if len(c) < 3:
        return None
    if factor != 1.0:
        c = (c + 0.5) * factor - 0.5   # pixel centres
    if size:
        c[:, 0] = c[:, 0].clip(0, size[0] - 1)
        c[:, 1] = c[:, 1].clip(0, size[1] - 1)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in c]


def _clip_box(box, size) -> list[float]:
    w, h = float(size[0]), float(size[1])
    x1, y1, x2, y2 = (float(v) for v in box)
    return [round(min(max(x1, 0.0), w), 2), round(min(max(y1, 0.0), h), 2),
            round(min(max(x2, 0.0), w), 2), round(min(max(y2, 0.0), h), 2)]


def _objects(masks, boxes, scores, cls, names, factor, size, want_map, mask_shape):
    """Objects (most confident first) and a label map (if want_map) from per-object masks.

    masks: (h, w) bool masks (torch on any device, or numpy), or None (no mask: polygon None), one at a time moved
    to the CPU. boxes: (N, 4) in mask pixels; scores, cls: per object; names: class index -> name (list or dict)."""
    order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
    labels = np.zeros(mask_shape, np.int16) if want_map else None
    objects = []
    for k, i in enumerate(order):
        m, poly = masks[i], None
        if m is not None:
            m = (m.cpu().numpy() if torch.is_tensor(m) else np.asarray(m)).astype(bool)
            poly = polygon(m, factor, size)
            if labels is not None:
                labels[m & (labels == 0)] = k + 1   # the most confident object wins where masks overlap
        objects.append({"cls": int(cls[i]), "name": str(names[int(cls[i])]), "conf": round(float(scores[i]), 4),
                        "box": _clip_box([float(v) * factor for v in boxes[i]], size), "polygon": poly})
    return objects, labels


def _from_semantic(r, names, factor, size, want_map) -> tuple[list, np.ndarray | None]:
    h, w = r.orig_shape
    if r.boxes is None or len(r.boxes) == 0 or r.masks is None:
        return [], (np.zeros((h, w), np.int16) if want_map else None)
    data = r.boxes.data.float()
    return _objects(list(r.masks.data), data[:, :4].tolist(), data[:, 4].tolist(), data[:, 5].int().tolist(), names,
                    factor, size, want_map, (h, w))


def _box_masks(p, bgr: np.ndarray, boxes: list) -> tuple[list, list]:
    """SAM masks for box prompts (one object per box), a chunk at a time: (masks or None, scores), in box order."""
    p.set_image(bgr)
    h, w = bgr.shape[:2]
    masks, scores = [None] * len(boxes), [0.0] * len(boxes)
    for start in range(0, len(boxes), _BOX_CHUNK):
        chunk = boxes[start:start + _BOX_CHUNK]
        m, b = p.inference_features(p.features, src_shape=(h, w), bboxes=np.asarray(chunk, dtype=np.float32))
        if m is None:
            continue
        for j in range(len(chunk)):
            if bool(m[j].any()):
                masks[start + j] = m[j].cpu().numpy()
            scores[start + j] = float(b[j, 4])
    return masks, scores


def _clear(model) -> None:
    """Empty what the model caches as plain tensors on the device it last ran on: the position encodings
    (PositionEmbeddingSine.cache, keyed by shape only, not by device) and the semantic model's text embeddings."""
    for mod in model.modules():
        if isinstance(getattr(mod, "cache", None), dict):
            mod.cache.clear()
    if hasattr(model, "text_embeddings"):
        model.text_embeddings, model.names = {}, []


@contextlib.contextmanager
def _on_gpu(model):
    """tabs.gpu.on_gpu (to the GPU for the block, then back to the CPU), with the model's caches emptied before and
    after, so no tensor of another device (or of a ZeroGPU worker) is ever reused."""
    with on_gpu(model) as dev:
        _clear(model)
        try:
            yield dev
        finally:
            _clear(model)


def _duration(*args, **kwargs) -> int:
    """GPU seconds for one image: the model's move to the GPU, the vision pass and the masks (imgsz as keyword)."""
    return 30 if int(kwargs.get("imgsz", IMGSZ)) <= IMGSZ else 45


@GPU(duration=_duration)
def segment_semantic(image: Image.Image, factor: float, size: tuple[int, int], version: str, text: list[str] | None,
                     bboxes: list | None = None, box_labels: list[int] | None = None, names: list[str] | None = None,
                     conf: float = 0.25, imgsz: int = IMGSZ) -> Found:
    """On the GPU: every match of the phrases (text) and/or the example boxes (bboxes, in image pixels; labels 1
    positive, 0 negative). With boxes, all matches are class 0. names: the class names (defaults to text)."""
    t = time.perf_counter()
    with _run_lock:
        semantic, _ = load(version)   # loaded by the caller in the main process: a no-op then
        with _on_gpu(semantic) as dev:
            p = _predictor("semantic", semantic, dev, conf, imgsz)
            r = p(source=_bgr(image), text=text, bboxes=bboxes, labels=box_labels)[0]
            objects, labels = _from_semantic(r, names or text, factor, size, True)
    return Found(size[0], size[1], objects, labels, time.perf_counter() - t)


@GPU(duration=_duration)
def segment_clicks(image: Image.Image, factor: float, size: tuple[int, int], version: str, points: list,
                   point_labels: list[int], box: list[float] | None, name: str = "object",
                   imgsz: int = IMGSZ) -> Found:
    """On the GPU: one object from points (labels 1 on it, 0 not on it) and at most one box, in image pixels."""
    t = time.perf_counter()
    with _run_lock:
        _, interactive = load(version, interactive=True)
        with _on_gpu(interactive) as dev:
            p = _predictor("interactive", interactive, dev, 0.0, imgsz)
            kwargs = {}
            if points:
                kwargs.update(points=[points], labels=[point_labels])
            if box is not None:
                kwargs["bboxes"] = [box]
            multimask = len(points) == 1 and box is None   # one click is ambiguous: keep the best of three masks
            r = p(source=_bgr(image), multimask_output=multimask, **kwargs)[0]
            h, w = r.orig_shape
            if r.masks is None or len(r.boxes) == 0:
                objects, labels = [], np.zeros((h, w), np.int16)
            else:
                best = int(r.boxes.conf.argmax())
                objects, labels = _objects([r.masks.data[best]], [r.boxes.xyxy[best].tolist()],
                                           [float(r.boxes.conf[best])], [0], [name], factor, size, True, (h, w))
    return Found(size[0], size[1], objects, labels, time.perf_counter() - t)


def _yolo_duration(*args, **kwargs) -> int:
    return 40 if int(kwargs.get("imgsz", IMGSZ)) <= IMGSZ else 55


@GPU(duration=_yolo_duration)
def segment_yolo_boxes(image: Image.Image, factor: float, size: tuple[int, int], version: str, yolo_weights: str,
                       conf: float = 0.25, classes: list[int] | None = None, imgsz: int = IMGSZ) -> Found:
    """On the GPU: YOLO26 boxes (class ids and names of the detector), then a SAM 3 mask for each box."""
    from ultralytics import YOLO

    t = time.perf_counter()
    with _run_lock:
        det = YOLO(yolo_weights).predict(source=_bgr(image), conf=conf, imgsz=YOLO_IMGSZ, max_det=YOLO_MAX_DET,
                                         classes=classes, verbose=False)[0]
        boxes = det.boxes.xyxy.float().cpu().tolist()
        scores = det.boxes.conf.float().cpu().tolist()
        cls = det.boxes.cls.int().cpu().tolist()
        h, w = det.orig_shape
        masks = [None] * len(boxes)
        if boxes:
            _, interactive = load(version, interactive=True)
            with _on_gpu(interactive) as dev:
                masks, _ = _box_masks(_predictor("interactive", interactive, dev, 0.0, imgsz), _bgr(image), boxes)
        objects, labels = _objects(masks, boxes, scores, cls, det.names, factor, size, True, (h, w))
    return Found(size[0], size[1], objects, labels, time.perf_counter() - t)


# ---- labeling (the Dataset tab calls these) ----

def _per_image(n_classes: int) -> float:
    return 2.0 + 1.0 * (math.ceil(max(1, n_classes) / 16) - 1)


def _batch_duration(paths, version, classes, conf, imgsz=IMGSZ, *args, **kwargs) -> int:
    return int(min(120, 15 + len(paths) * _per_image(len(classes)) * (1.5 if int(imgsz) > IMGSZ else 1.0)))


@GPU(duration=_batch_duration)
def _label_batch(paths: list[str], version: str, classes: list[str], conf: float, imgsz: int = IMGSZ) -> list[dict]:
    """On the GPU: text-prompted labels for a few images (the phrases' text pass is shared by all of them)."""
    out = []
    with _run_lock:
        semantic, _ = load(version)
        with _on_gpu(semantic) as dev:
            p = _predictor("semantic", semantic, dev, conf, imgsz)
            for path in paths:
                try:
                    image = open_upright(path)
                except Exception as err:   # noqa: BLE001 - an unreadable file is reported, the others go on
                    out.append({"path": path, "width": 0, "height": 0, "objects": [],
                                "error": f"{type(err).__name__}: {err}"})
                    continue
                small, factor = fit(image)
                r = p(source=_bgr(small), text=classes)[0]
                objects, _ = _from_semantic(r, classes, factor, image.size, False)
                out.append({"path": path, "width": image.width, "height": image.height, "objects": objects})
    return out


def label_images(paths: list[str], classes: list[str], version: str = "sam3", conf: float = 0.25,
                 progress=None) -> list[dict]:
    """Text-prompted labels for many images, for building YOLO datasets. Runs SAM 3 (or SAM 3.1) on each image,
    in GPU-sized batches inside @GPU functions. Returns one dict per image, in order:
    {"path": str, "width": int, "height": int,
     "objects": [{"cls": int (index into classes), "name": str, "conf": float,
                  "box": [x1, y1, x2, y2] (pixels, float),
                  "polygon": [[x, y], ...] (pixels; the largest outer contour of the mask, simplified) or None}]}

    Args:
        paths: image files. Width, height and coordinates are of the upright image (EXIF rotation applied), as
            Ultralytics reads it for training. An unreadable file gives width 0, height 0, no objects and an
            "error" key.
        classes: class names (short noun phrases); their order gives the class index. No duplicates.
        version: "sam3" or "sam3.1".
        conf: the confidence threshold (0 to 1).
        progress: optional callable(fraction, desc=str), for example a gr.Progress.

    Returns:
        One dict per image, in the order of paths. Objects are sorted by confidence, highest first.
    """
    classes = check_classes(classes)
    conf = check_conf(conf)
    paths = [str(p) for p in (paths or [])]
    if not paths:
        return []
    load(check_version(version))
    per_call = max(1, min(BATCH, int((120 - 15) / _per_image(len(classes)))))
    out = []
    for start in range(0, len(paths), per_call):
        if progress is not None:
            progress(start / len(paths), desc=f"{display_name(version)}: images {start + 1} to "
                                              f"{min(len(paths), start + per_call)} of {len(paths)}")
        out.extend(_label_batch(paths[start:start + per_call], version, classes, conf, IMGSZ))
    if progress is not None:
        progress(1.0, desc=f"{display_name(version)}: {len(paths)} images labeled")
    return out


@GPU(duration=_duration)
def _boxes_gpu(image: Image.Image, factor: float, size: tuple[int, int], boxes: list, version: str,
               imgsz: int = IMGSZ) -> tuple[list, list]:
    """On the GPU: SAM masks for box prompts (image pixels). Returns (polygons in input pixels or None, scores)."""
    with _run_lock:
        _, interactive = load(version, interactive=True)
        with _on_gpu(interactive) as dev:
            masks, scores = _box_masks(_predictor("interactive", interactive, dev, 0.0, imgsz), _bgr(image), boxes)
    return [None if m is None else polygon(m, factor, size) for m in masks], scores


def label_with_boxes(path: str, boxes: list, classes_for_boxes: list, version: str = "sam3",
                     classes: list[str] | None = None) -> dict:
    """SAM 3 masks for boxes that the user or a detector gave: the same per-image dict as label_images.

    Args:
        path: the image file (upright pixels, EXIF rotation applied).
        boxes: [[x1, y1, x2, y2], ...] in pixels.
        classes_for_boxes: one class per box: an int (the class index) or a str (the class name).
        version: "sam3" or "sam3.1".
        classes: optional class names. With it, a str class is looked up in it (cls = its index; an unknown name
            is a gr.Error) and an int class gets its name from it. Without it, an int class is named str(cls) and str
            classes are numbered in the order they first appear here.

    Returns:
        {"path", "width", "height", "objects"}: one object per box, in box order, with the box as given (clipped to
        the image), the SAM mask score as conf, and the mask's outline as polygon (None if the mask is empty). A box
        with no area inside the image gets conf 0 and polygon None.
    """
    boxes = [[float(v) for v in b] for b in (boxes or [])]
    if any(len(b) != 4 for b in boxes):
        raise gr.Error("Each box must be [x1, y1, x2, y2].")
    if len(classes_for_boxes or []) != len(boxes):
        raise gr.Error(f"Give one class per box ({len(boxes)} boxes, {len(classes_for_boxes or [])} classes).")
    known = check_classes(classes) if classes else None
    order: dict[str, int] = {}
    cls_names = []
    for c in classes_for_boxes:
        if isinstance(c, (int, np.integer)):
            cls_names.append((int(c), known[int(c)] if known and 0 <= int(c) < len(known) else str(int(c))))
        else:
            name = " ".join(str(c).split())
            if known is not None:
                lower = [k.lower() for k in known]
                if name.lower() not in lower:
                    raise gr.Error(f'Class "{name}" is not in classes.')
                cls_names.append((lower.index(name.lower()), known[lower.index(name.lower())]))
            else:
                cls_names.append((order.setdefault(name, len(order)), name))
    image = open_upright(path)
    if not boxes:
        return {"path": path, "width": image.width, "height": image.height, "objects": []}
    boxes = [_clip_box([min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])], image.size)
             for b in boxes]
    valid = [i for i, b in enumerate(boxes) if b[2] - b[0] >= 1 and b[3] - b[1] >= 1]   # inside the image
    polygons, scores = [None] * len(boxes), [0.0] * len(boxes)
    if valid:
        load(check_version(version), interactive=True)
        small, factor = fit(image)
        polys, confs = _boxes_gpu(small, factor, image.size, [[v / factor for v in boxes[i]] for i in valid], version,
                                  imgsz=IMGSZ)
        for i, poly, s in zip(valid, polys, confs, strict=True):
            polygons[i], scores[i] = poly, s
    objects = [{"cls": c, "name": n, "conf": round(float(s), 4), "box": b, "polygon": poly}
               for (c, n), b, poly, s in zip(cls_names, boxes, polygons, scores, strict=True)]
    return {"path": path, "width": image.width, "height": image.height, "objects": objects}


def yolo_label_text(result: dict, fmt: str = "segment") -> tuple[str, int]:
    """One image's labels in YOLO format: "cls x1 y1 x2 y2 ..." (segment: the polygon) or "cls xc yc w h" (detect),
    normalized to 0..1. Returns (the text, how many objects were left out: in segment format, those with no polygon)."""
    w, h = result["width"], result["height"]
    lines, skipped = [], 0
    for o in result["objects"]:
        if fmt == "segment":
            if not o.get("polygon"):
                skipped += 1
                continue
            xy = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in o["polygon"])
            lines.append(f"{o['cls']} {xy}")
        else:
            x1, y1, x2, y2 = o["box"]
            lines.append(f"{o['cls']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} "
                         f"{(y2 - y1) / h:.6f}")
    return "\n".join(lines) + ("\n" if lines else ""), skipped


def save_labels(result: dict, fmt: str, stem: str) -> tuple[str, int]:
    """Write the YOLO label file <stem>.txt in a new temporary folder. Returns (its path, objects left out)."""
    text, skipped = yolo_label_text(result, fmt)
    folder = tempfile.mkdtemp(prefix="sam3u_labels_")
    path = os.path.join(folder, f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', stem) or 'image'}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path, skipped


# ---- drawing ----

def instance_colors(n: int) -> np.ndarray:
    """n vivid, well-separated colours (golden-ratio hue steps), as an (n, 3) uint8 array."""
    import colorsys

    rgb = [colorsys.hsv_to_rgb((0.08 + i * 0.618034) % 1.0, 0.75, 1.0) for i in range(n)]
    return (np.array(rgb, dtype=np.float32).reshape(-1, 3) * 255).round().astype(np.uint8)


def _edges(labels: np.ndarray, width: int) -> np.ndarray:
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:-1] |= labels[:-1] != labels[1:]
    edge[1:] |= labels[1:] != labels[:-1]
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    if width > 1:
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((width, width), np.uint8)).astype(bool)
    return edge & (labels > 0)


def blend(image: Image.Image, labels: np.ndarray, colors: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """The image with each object tinted and outlined in its colour (labels: 0 = nothing, k = object k - 1)."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    lut = np.zeros((len(colors) + 1, 3), dtype=np.float32)
    lut[1:] = colors
    tint = lut[labels]
    out = base.copy()
    inside = labels > 0
    out[inside] = base[inside] * (1.0 - alpha) + tint[inside] * alpha
    edge = _edges(labels, max(2, round(max(labels.shape) / 600)))
    out[edge] = tint[edge]
    return Image.fromarray(out.round().clip(0, 255).astype(np.uint8))


def font(size: int):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:   # Pillow < 10.1
        return ImageFont.load_default()


def ink_on(color) -> tuple:
    r, g, b = (int(c) for c in color[:3])
    return (20, 18, 16) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (250, 248, 244)


def draw_boxes(image: Image.Image, objects: list, colors: np.ndarray, scale: float) -> None:
    """A box per object in its colour, with its name and confidence above it (the most confident drawn last)."""
    draw = ImageDraw.Draw(image)
    side = max(image.size)
    size = max(12, round(side / 70))
    fnt = font(size)
    line, pad = max(2, round(side / 500)), max(2, size // 5)
    for k in range(len(objects) - 1, -1, -1):
        o = objects[k]
        x1, y1, x2, y2 = (v * scale for v in o["box"])
        color = tuple(int(c) for c in colors[k])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        text = f"{o['name']} {o['conf']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=fnt)
        tw, th = right - left + 2 * pad, bottom - top + 2 * pad
        tx = min(x1, max(0.0, image.width - tw))
        ty = y1 - th if y1 >= th else y1
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=color)
        draw.text((tx + pad - left, ty + pad - top), text, fill=ink_on(color), font=fnt)


def crops(image: Image.Image, found: Found, colors: np.ndarray, scale: float, most: int = 48) -> list:
    """Per object: the image around its box, the object in full colour and the rest dimmed, with its caption."""
    base = np.asarray(image.convert("RGB"))
    dim = (base.astype(np.float32) * 0.35).astype(np.uint8)
    out = []
    for k, o in enumerate(found.objects[:most]):
        x1, y1, x2, y2 = (v * scale for v in o["box"])
        mx, my = 0.1 * (x2 - x1) + 4, 0.1 * (y2 - y1) + 4
        l, t = max(0, int(x1 - mx)), max(0, int(y1 - my))
        r, b = min(image.width, int(math.ceil(x2 + mx))), min(image.height, int(math.ceil(y2 + my)))
        if r - l < 2 or b - t < 2:
            continue
        inside = found.labels[t:b, l:r] == k + 1 if found.labels is not None else np.ones((b - t, r - l), bool)
        crop = np.where(inside[..., None], base[t:b, l:r], dim[t:b, l:r])
        tile = Image.fromarray(crop)
        ImageDraw.Draw(tile).rectangle([0, 0, tile.width - 1, tile.height - 1],
                                       outline=tuple(int(c) for c in colors[k]), width=2)
        out.append((tile, f"{o['name']} {o['conf']:.2f}"))
    return out
