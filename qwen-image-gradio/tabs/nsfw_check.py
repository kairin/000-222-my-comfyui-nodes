"""NSFW check tab: is an image safe for work, and which body regions show? Made for curating photo sets (label, sort,
review): one image, or up to 200 at once with a table, a CSV and a gallery sorted by score.

- Whole image: Falconsai/nsfw_image_detection (ViT-base, Apache-2.0) gives normal / nsfw scores, on the GPU.
- Regions: NudeNet v3.4 (YOLOv8 exported to ONNX by notAI-tech; AGPL-3.0) finds 18 classes of body parts with boxes,
  on the CPU with onnxruntime. The regions you choose can be blurred in a censored copy.

It replaces the Space LearningnRunning/adult_image_detector, whose YOLOv9 is loaded from a pickle. Nothing here
unpickles: the classifier is read from safetensors, the detector from ONNX. Tab contract: tabs/README.md.
"""
import csv
import json
import hashlib
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from collections import Counter

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from transformers import AutoImageProcessor, AutoModelForImageClassification

import ui_style as ui
from tabs.common import model_repo, open_rgb, save_png, small_model_path
from tabs.dinov3_model import open_images
from tabs.gpu import GPU, on_gpu

TAB_ID = "nsfw_check"
TAB_LABEL = "Content & region check"
TAKES_IMAGE = True   # a sent image goes to the single-image input

CLASSIFIER = "Falconsai/nsfw_image_detection"
CLASSIFIER_REVISION = "96cb0d0342c7afb80cab76ecc58b265fa44da256"   # pinned: a third-party upload
CLASSIFIER_FILES = ["model.safetensors", "config.json", "preprocessor_config.json"]   # not its .bin / .pt pickles
CLASSIFIER_SIDE = 224   # its preprocessor resizes to 224 x 224
BATCH = 32              # classifier images per forward pass
# The v3.4 release's ONNX files. GitHub now sends anonymous downloads of the release page link to its login page, so
# the file comes through GitHub's API (anonymous, but rate-limited per IP), else from a Hugging Face mirror. Either way
# it must have this size and SHA-256 (the hash the Hugging Face mirrors agree on; checked against the GitHub download).
DETECTOR_API = "https://api.github.com/repos/notAI-tech/NudeNet/releases/assets/{}"
DETECTOR_MIRROR = ("SimonJoz/nudenet", "2b20805bd4ab2a9edbbb99fa862f68411c00286a")
DETECTORS = {   # key: (menu label, input side, size in bytes, SHA-256, GitHub asset id)
    "640m": ("NudeNet 640m: more accurate (YOLOv8m, 104 MB)", 640, 103_538_690,
             "04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb", 176832019),
    "320n": ("NudeNet 320n: faster (YOLOv8n, 12 MB)", 320, 12_150_158,
             "c15d8273adad2d0a92f014cc69ab2d6c311a06777a55545f2c4eb46f51911f0f", 176831997),
    "off": ("Off: the whole-image score only", 0, 0, "", 0),
}
DEFAULT_DETECTOR = "640m"
# NudeNet v3 classes, in the order of the model's outputs
LABELS = ["FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED",
          "FEMALE_GENITALIA_EXPOSED", "MALE_BREAST_EXPOSED", "ANUS_EXPOSED", "FEET_EXPOSED", "BELLY_COVERED",
          "FEET_COVERED", "ARMPITS_COVERED", "ARMPITS_EXPOSED", "FACE_MALE", "BELLY_EXPOSED", "MALE_GENITALIA_EXPOSED",
          "ANUS_COVERED", "FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED"]
EXPLICIT = ["FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "FEMALE_BREAST_EXPOSED", "BUTTOCKS_EXPOSED",
            "ANUS_EXPOSED"]   # counted as explicit, drawn in the accent colour and blurred by default
NMS_IOU = 0.45          # NudeNet's overlap limit (one box per region, whatever its class); the default
BOX_LABELS = {"box": "Box only", "label": "Box and class", "confidence": "Box, class and score"}
MAX_IMAGES = 200
BATCH_EDGE = 640        # batch images are opened at this long edge (the 640m detector's input; the thumbnails)
MAX_SIDE = 2048         # a single image is checked and drawn at most this large

_clf = {"model": None, "processor": None, "nsfw": 1}
_clf_lock = threading.Lock()
_run_lock = threading.Lock()    # one forward pass at a time on the shared classifier
_sessions: dict = {}
_det_lock = threading.Lock()


def pretty(name: str) -> str:
    """FEMALE_BREAST_EXPOSED -> female breast exposed."""
    return name.lower().replace("_", " ")


# ---- the whole-image classifier (GPU) ----

def load_classifier():
    """The classifier and its processor: downloaded and loaded on first use (CPU, bf16, safetensors only)."""
    if _clf["model"] is None:
        with _clf_lock:
            if _clf["model"] is None:
                folder = model_repo(CLASSIFIER, CLASSIFIER_FILES, revision=CLASSIFIER_REVISION)
                processor = AutoImageProcessor.from_pretrained(folder)
                model = AutoModelForImageClassification.from_pretrained(
                    folder, dtype=torch.bfloat16, use_safetensors=True).eval()
                labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
                _clf["nsfw"] = next((i for i, v in labels.items() if v == "nsfw"), 1)
                _clf["processor"] = processor
                _clf["model"] = model
    return _clf["model"], _clf["processor"]


def _classify_seconds(images, *_args, **_kwargs) -> int:
    """GPU seconds to reserve: 10 s and a little per image (a ViT-base at 224 px), at most 60 s."""
    return int(min(60, 10 + 0.05 * len(images or ())))


@GPU(duration=_classify_seconds)
def _classify_gpu(images: list[Image.Image]) -> np.ndarray:
    """On the GPU: the nsfw probability of each image, float32 [N]."""
    model, processor = load_classifier()   # already loaded by the caller; a ZeroGPU worker forked earlier reloads
    dtype = next(model.parameters()).dtype
    scores = []
    with _run_lock, on_gpu(model) as dev, torch.inference_mode():
        for start in range(0, len(images), BATCH):
            pixels = processor(images=images[start:start + BATCH], return_tensors="pt")["pixel_values"]
            logits = model(pixel_values=pixels.to(dev, dtype)).logits.float()
            scores.append(logits.softmax(-1)[:, _clf["nsfw"]].cpu().numpy())
    return np.concatenate(scores).astype(np.float32)


def classify(images: list[Image.Image]) -> np.ndarray:
    """The nsfw probability (0 to 1) of each image. Loads the model here, in the main process, outside GPU time."""
    load_classifier()
    side = (CLASSIFIER_SIDE, CLASSIFIER_SIDE)
    return _classify_gpu([im.resize(side, Image.Resampling.BILINEAR) for im in images])


# ---- the region detector (CPU, ONNX) ----

def detector_note(key: str) -> str:
    """The line under the detector choice."""
    if key == "off":
        return "No boxes and no censored copy: only the whole-image content score."
    if key not in DETECTORS:
        return ""
    return (f"`{key}.onnx` from the NudeNet v3.4 release ({DETECTORS[key][2] / 1e6:.0f} MB, downloaded on first use), "
            f"run on the CPU at {DETECTORS[key][1]} px: 18 classes of body parts, exposed or covered, and faces.")


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fetch_github(key: str, part) -> None:
    request = urllib.request.Request(DETECTOR_API.format(DETECTORS[key][4]),
                                     headers={"Accept": "application/octet-stream", "User-Agent": "vision-lab"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as f:
        shutil.copyfileobj(response, f, 1 << 20)


def _fetch_mirror(key: str, part) -> None:
    from huggingface_hub import hf_hub_download

    repo, revision = DETECTOR_MIRROR
    shutil.copyfile(hf_hub_download(repo, f"{key}.onnx", revision=revision), part)


def detector_file(key: str) -> str:
    """The NudeNet ONNX file, downloaded once (to LAB_SMALL_MODELS_DIR/nudenet/ if set): from GitHub's API, else from a
    pinned Hugging Face mirror. It must have the release's size and SHA-256, else it is not kept."""
    _, _, size, sha, _ = DETECTORS[key]
    path = small_model_path("nudenet", f"{key}.onnx")
    if path.exists() and path.stat().st_size == size:
        return str(path)
    part = path.with_name(path.name + ".part")
    problems = []
    try:
        for source, fetch in (("GitHub", _fetch_github), ("Hugging Face mirror", _fetch_mirror)):
            try:
                fetch(key, part)
            except Exception as e:   # noqa: BLE001 - offline, rate-limited, ...: try the next source
                problems.append(f"{source}: {type(e).__name__}: {e}")
                continue
            got_size, got_sha = part.stat().st_size, _sha256(part)
            if got_size == size and got_sha == sha:
                os.replace(part, path)
                return str(path)
            problems.append(f"{source}: {got_size:,} bytes, sha256 {got_sha} (want {size:,}, {sha})")
            print(f"[nsfw] NudeNet {key} from {source} does not match: {problems[-1]}", flush=True)
    finally:
        part.unlink(missing_ok=True)
    raise gr.Error(f"Could not get NudeNet {key} ({'; '.join(problems)[:600]}). Try again later, or pick another "
                   "detector.")


def _session(key: str):
    """The onnxruntime session of a detector (CPU), created on first use."""
    with _det_lock:
        if key not in _sessions:
            try:
                import onnxruntime as ort
            except ImportError as e:
                raise gr.Error("onnxruntime is not installed: add it to the requirements.") from e
            _sessions[key] = ort.InferenceSession(detector_file(key), providers=["CPUExecutionProvider"])
        return _sessions[key]


def _model_input(image: Image.Image, side: int) -> tuple[np.ndarray, float]:
    """NudeNet's input: the image scaled to fit side x side, black padding right and below, RGB 0..1, [1, 3, s, s]."""
    w, h = image.size
    scale = side / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = np.zeros((side, side, 3), dtype=np.float32)
    canvas[:nh, :nw] = cv2.resize(np.asarray(image), (nw, nh), interpolation=cv2.INTER_LINEAR) / 255.0
    return canvas.transpose(2, 0, 1)[None], scale


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Indices of the boxes kept by non-maximum suppression (all classes together, as NudeNet does)."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(int(i))
        iw = np.clip(np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]), 0, None)
        ih = np.clip(np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]), 0, None)
        inter = iw * ih
        order = rest[inter / np.maximum(area[i] + area[rest] - inter, 1e-9) <= iou]
    return keep


def detect(image: Image.Image, key: str, threshold: float, overlap: float = NMS_IOU) -> list[dict]:
    """NudeNet regions in the image: [{"class", "score", "box": [x1, y1, x2, y2]}], the most confident first. Of two
    boxes that overlap more than `overlap` (IoU), only the more confident is kept."""
    if key == "off":
        return []
    session = _session(key)
    spec = session.get_inputs()[0]
    side = spec.shape[2] if isinstance(spec.shape[2], int) else DETECTORS[key][1]
    pixels, scale = _model_input(image, side)
    out = np.asarray(session.run(None, {spec.name: pixels})[0])[0]
    n = 4 + len(LABELS)
    if out.ndim == 2 and out.shape[0] == n and out.shape[1] != n:
        out = out.T   # YOLOv8 export: [4 + classes, anchors] -> [anchors, 4 + classes]
    if out.ndim != 2 or out.shape[1] != n:
        raise gr.Error(f"Unexpected NudeNet output shape {out.shape}.")
    cls, score = out[:, 4:].argmax(1), out[:, 4:].max(1)
    keep = score >= threshold
    cx, cy, bw, bh = (out[keep, :4] / scale).T
    w, h = image.size
    boxes = np.stack([np.clip(cx - bw / 2, 0, w), np.clip(cy - bh / 2, 0, h),
                      np.clip(cx + bw / 2, 0, w), np.clip(cy + bh / 2, 0, h)], axis=1)
    cls, score = cls[keep], score[keep]
    found = []
    for i in _nms(boxes, score, overlap):
        x1, y1, x2, y2 = (int(round(float(v))) for v in boxes[i])
        if x2 > x1 and y2 > y1:
            found.append({"class": LABELS[int(cls[i])], "score": round(float(score[i]), 3), "box": [x1, y1, x2, y2]})
    return found


# ---- drawing ----

def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:   # Pillow < 10.1: one small bitmap font
        return ImageFont.load_default()


def draw_regions(image: Image.Image, regions: list[dict], labels: str = "confidence") -> Image.Image:
    """The image with a box on each region and, by `labels`, nothing ("box"), the class ("label") or the class and
    score ("confidence") on it: explicit regions in the accent colour, others dark."""
    out = image.copy()
    d = ImageDraw.Draw(out)
    side = max(out.size)
    line, font = max(2, round(side / 400)), _font(max(12, round(side / 60)))
    pad = max(2, line)
    for r in sorted(regions, key=lambda r: r["score"]):   # the most confident drawn last, on top
        color = ui.SAFELIGHT.c600 if r["class"] in EXPLICIT else ui.PAPER.c700
        x1, y1, x2, y2 = r["box"]
        d.rectangle([x1, y1, x2, y2], outline=color, width=line)
        if labels == "box":
            continue
        text = pretty(r["class"]) + (f" {r['score']:.2f}" if labels == "confidence" else "")
        left, top, right, bottom = d.textbbox((0, 0), text, font=font)
        tw, th = right - left + 2 * pad, bottom - top + 2 * pad
        tx = min(x1, max(0, out.width - tw))
        ty = y1 - th if y1 >= th else y1   # above the box, or inside its top edge if there is no room
        d.rectangle([tx, ty, tx + tw, ty + th], fill=color)
        d.text((tx + pad - left, ty + pad - top), text, fill="white", font=font)
    return out


def blur_regions(image: Image.Image, regions: list[dict], classes) -> Image.Image:
    """A copy with the regions of the given classes pixelated and blurred (no detail survives)."""
    out = image.copy()
    for r in regions:
        x1, y1, x2, y2 = r["box"]
        if r["class"] not in classes or x2 - x1 < 2 or y2 - y1 < 2:
            continue
        crop = out.crop((x1, y1, x2, y2))
        block = max(4, max(crop.size) // 12)
        small = crop.resize((max(1, crop.width // block), max(1, crop.height // block)), Image.Resampling.BILINEAR)
        out.paste(small.resize(crop.size, Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(block / 2)),
                  (x1, y1))
    return out


# ---- inputs ----

def _check(threshold, detector: str, region_threshold, blur, overlap=NMS_IOU) -> tuple[float, float, list[str], float]:
    threshold, region_threshold, overlap = float(threshold), float(region_threshold), float(overlap)
    if not 0.05 <= overlap <= 1.0:
        raise gr.Error("The overlap threshold must be between 0.05 and 1.")
    if not 0.0 <= threshold <= 1.0:
        raise gr.Error("The content score threshold must be between 0 and 1.")
    if not 0.01 <= region_threshold <= 1.0:
        raise gr.Error("The region threshold must be between 0.01 and 1.")
    if detector not in DETECTORS:
        raise gr.Error(f"Pick a region detector: {', '.join(DETECTORS)}.")
    blur = list(EXPLICIT) if blur is None else list(blur)
    unknown = [c for c in blur if c not in LABELS]
    if unknown:
        raise gr.Error(f"Unknown region class {unknown[0]!r}: use NudeNet names such as FEMALE_BREAST_EXPOSED.")
    return threshold, region_threshold, blur, overlap


def _models(detector: str) -> str:
    return "Falconsai ViT" + ("" if detector == "off" else f" + NudeNet {detector}")


def _regions_text(regions: list[dict]) -> str:
    if not regions:
        return "no regions"
    explicit = sum(r["class"] in EXPLICIT for r in regions)
    counts = Counter(pretty(r["class"]) for r in regions)
    return (f"{len(regions)} region{'s' if len(regions) > 1 else ''}, {explicit} explicit: "
            + ", ".join(f"{c} x{k}" for c, k in counts.most_common()))


def nsfw_check(image: str | None, threshold: float = 0.5, detector: str = DEFAULT_DETECTOR,
               region_threshold: float = 0.25, blur: list[str] | None = None, overlap: float = NMS_IOU,
               labels: str = "confidence") -> tuple[str, str | None, dict, str]:
    """Check one image: is it safe for work (a whole-image score), and which body regions show (boxes).

    Args:
        image: the image file.
        threshold: the nsfw score (0 to 1) from which the image is labelled "nsfw"; 0.5 by default.
        detector: the region detector: "640m" (NudeNet 640m, more accurate), "320n" (NudeNet 320n, faster) or "off"
            (the whole-image score only).
        region_threshold: the lowest score (0.01 to 1) for a region to be kept; 0.25 by default, as in NudeNet.
        blur: the region classes to blur in the censored copy, as NudeNet names (for example FEMALE_BREAST_EXPOSED,
            FACE_FEMALE); by default the five explicit classes (genitalia, female breast, buttocks, anus exposed).
        overlap: the overlap threshold (IoU, 0.05 to 1): of two boxes that overlap more, only the more confident
            is kept; 0.45 by default, as in NudeNet.
        labels: what is written on each box: "box" (nothing), "label" (the class) or "confidence" (the class and
            the score, the default).

    Returns:
        The image with a labelled box on each region; a censored copy with the chosen regions blurred (None when
        the detector is off); the result as JSON (label, nsfw_score, regions with class, score and box
        [x1, y1, x2, y2] in pixels, region_counts, explicit_regions); and a status line.
    """
    threshold, region_threshold, blur, overlap = _check(threshold, detector, region_threshold, blur, overlap)
    if labels not in BOX_LABELS:
        raise gr.Error(f"labels must be one of {', '.join(BOX_LABELS)}.")
    img = open_rgb(image, "an image (or send one from another tab)")
    note = ""
    if max(img.size) > MAX_SIDE:
        w, h = img.size
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        note = f" | checked at {img.width}x{img.height} (input {w}x{h})"
    t = time.perf_counter()
    score = float(classify([img])[0])
    regions = detect(img, detector, region_threshold, overlap)
    label = "nsfw" if score >= threshold else "normal"
    result = {"label": label, "nsfw_score": round(score, 3), "threshold": threshold, "classifier": CLASSIFIER,
              "detector": None if detector == "off" else f"NudeNet {detector}", "regions": regions,
              "region_counts": dict(Counter(r["class"] for r in regions)),
              "explicit_regions": sum(r["class"] in EXPLICIT for r in regions)}
    found = f"{label} (score {score:.2f})" + ("" if detector == "off" else f" · {_regions_text(regions)}")
    status = f"{_models(detector)} | {found} | {time.perf_counter() - t:.1f}s{note}"
    censored = None if detector == "off" else save_png(blur_regions(img, regions, blur), "nsfw_censored_")
    return save_png(draw_regions(img, regions, labels), "nsfw_regions_"), censored, result, status


def nsfw_batch(files: list[str] | None, threshold: float = 0.5, detector: str = DEFAULT_DETECTOR,
               region_threshold: float = 0.25, blur_gallery: bool = False, blur: list[str] | None = None,
               overlap: float = NMS_IOU, progress=gr.Progress()) -> tuple[list, pd.DataFrame, str, str]:
    """Check up to 200 images for dataset curation: a label and an nsfw score each, and the regions found.

    Args:
        files: up to 200 images (JPEG, PNG, WebP ...). Files that cannot be read are skipped and named.
        threshold: the nsfw score (0 to 1) from which an image is labelled "nsfw"; 0.5 by default.
        detector: the region detector: "640m", "320n" or "off" (as for nsfw_check).
        region_threshold: the lowest score (0.01 to 1) for a region to be kept; 0.25 by default.
        blur_gallery: blur the chosen region classes in the gallery thumbnails.
        blur: the region classes to blur (NudeNet names); by default the five explicit classes.
        overlap: the overlap threshold (IoU, 0.05 to 1) between region boxes; 0.45 by default.
        progress: (set by Gradio) a progress bar.

    Returns:
        A gallery sorted by nsfw score, highest first (captioned "score label · file"); a table (rank, file, label,
        nsfw_score, regions, explicit, classes); the same as a CSV file, with each region's class, score and box;
        and a status line.
    """
    threshold, region_threshold, blur, overlap = _check(threshold, detector, region_threshold, blur, overlap)
    t = time.perf_counter()
    progress(0, desc="Opening the images")
    images, names, skipped = open_images(files, MAX_IMAGES, long_edge=BATCH_EDGE, what="images")
    progress(0.2, desc=f"Scoring {len(images)} images (Falconsai ViT)")
    scores = classify(images)
    regions = []
    for i, img in enumerate(images):
        if detector != "off":
            progress(0.3 + 0.6 * i / len(images), desc=f"Finding regions (NudeNet {detector}): {i + 1}/{len(images)}")
        regions.append(detect(img, detector, region_threshold, overlap))
    order = sorted(range(len(images)), key=lambda i: (-float(scores[i]),
                                                      -sum(r["class"] in EXPLICIT for r in regions[i]), names[i]))
    folder = tempfile.mkdtemp(prefix="nsfw_batch_")
    gallery, rows = [], []
    for rank, i in enumerate(order, start=1):
        label = "nsfw" if scores[i] >= threshold else "normal"
        thumb = blur_regions(images[i], regions[i], blur) if blur_gallery else images[i]
        path = os.path.join(folder, f"{rank:03d}_{os.path.splitext(names[i])[0][:60]}.jpg")
        thumb.save(path, quality=85)
        gallery.append((path, f"{scores[i]:.2f} {label} · {names[i]}"))
        counts = Counter(pretty(r["class"]) for r in regions[i])
        rows.append({"rank": rank, "file": names[i], "label": label, "nsfw_score": round(float(scores[i]), 3),
                     "regions": len(regions[i]), "explicit": sum(r["class"] in EXPLICIT for r in regions[i]),
                     "classes": ", ".join(f"{c} x{k}" for c, k in counts.most_common()),
                     "region_details": json.dumps(regions[i])})
    csv_path = os.path.join(folder, "nsfw_check.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = pd.DataFrame(rows).drop(columns=["region_details"])
    flagged = sum(r["label"] == "nsfw" for r in rows)
    found = f"{len(rows)} images: {flagged} nsfw, {len(rows) - flagged} normal at {threshold:.2f}"
    if detector != "off":
        with_regions, explicit = sum(1 for r in rows if r["regions"]), sum(1 for r in rows if r["explicit"])
        found += f" · regions in {with_regions}, explicit in {explicit}"
    status = f"{_models(detector)} | {found} | {time.perf_counter() - t:.1f}s"
    if skipped:
        status += f" | could not read {len(skipped)}: {', '.join(skipped[:3])}"
    return gallery, table, csv_path, status


DETAILS = f"""
For curating photo sets: label, sort and review. **Whole image:**
[Falconsai/nsfw_image_detection](https://huggingface.co/{CLASSIFIER}), a ViT-base fine-tuned to tell *normal* from
*nsfw* (343 MB, safetensors, Apache-2.0), gives each image a content score from 0 to 1; at or above the **Content score threshold (whole image)**
the image is labelled nsfw. **Regions:** [NudeNet](https://github.com/notAI-tech/NudeNet) v3.4 by notAI-tech (YOLOv8
models exported to ONNX; code and weights under the AGPL-3.0, like Ultralytics YOLOv8 that trained them) draws a box on
each body part it finds: 18 classes, exposed or covered, and male and female faces. The five explicit classes
(genitalia, female breast, buttocks and anus, exposed) are drawn in the accent colour and blurred in the **censored
copy** by default; pick other classes in Settings (faces, for example, to anonymise a set). 640m is more accurate, 320n
faster; both run on the CPU and are downloaded on first use (from the NudeNet GitHub release, or a pinned Hugging
Face copy of it, checked by SHA-256). The **overlap threshold** decides when two boxes are one region (only the more
confident is kept); **On the boxes** chooses what is written on them.

**Batch:** up to {MAX_IMAGES} images, opened at {BATCH_EDGE} px on the long edge (JPEGs are decoded at reduced size).
The gallery is sorted by content score, highest first; the table and the CSV give each file's label, score and regions (the
CSV also each region's class, score and box). Nothing is moved or deleted: act on the CSV. Files Pillow cannot read
(HEIC, RAW) are skipped and named in the result line. Scores are a model's guess and can be wrong both ways (art,
swimwear, medical images): review what matters by eye. This tab replaces the Space
LearningnRunning/adult_image_detector, whose YOLOv9 detector loads from a pickle; nothing here loads a pickle.
"""


def build() -> dict:
    """The Content & region check tab (called inside its gr.Tab). Returns {"image_in": ...} so other tabs can send images here."""
    ui.tool_header("Content & region check", "Review whole-image content scores and body-region boxes. One image, or a batch to sort.",
                   chips=["Falconsai ViT · Apache-2.0", ("NudeNet · AGPL-3.0", "warn"), "ONNX · CPU"],
                   details=DETAILS)
    detector = gr.Dropdown([(label, key) for key, (label, *_) in DETECTORS.items()], value=DEFAULT_DETECTOR,
                           label="Region detector")
    note = ui.note(detector_note(DEFAULT_DETECTOR))
    with gr.Accordion("Settings", open=False):
        with gr.Row():
            threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Content score threshold (whole image)")
            region_threshold = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Region threshold")
            overlap = gr.Slider(0.05, 0.95, value=NMS_IOU, step=0.05, label="Overlap threshold (IoU)")
        labels = gr.Radio([(text, key) for key, text in BOX_LABELS.items()], value="confidence",
                          label="On the boxes")
        blur = gr.CheckboxGroup([(pretty(c), c) for c in LABELS], value=list(EXPLICIT),
                                label="Regions to blur (censored copy and, if asked, the batch gallery)")
    with gr.Tabs():
        with gr.Tab("One image"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    image_in = gr.Image(type="filepath", label="Image")
                    run_one = ui.run_button("Check the image")
                with gr.Column():
                    with gr.Tabs():
                        with gr.Tab("Regions"):
                            regions_out = gr.Image(type="filepath", label="Regions", interactive=False)
                        with gr.Tab("Censored"):
                            censored_out = gr.Image(type="filepath", label="Censored copy", interactive=False)
                    status_one = ui.status()
                    result = gr.JSON(label="Result")
        with gr.Tab(f"Batch (up to {MAX_IMAGES})"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    files = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                                    label=f"Images (up to {MAX_IMAGES})")
                    blur_gallery = gr.Checkbox(value=False, label="Blur the chosen regions in the gallery")
                    run_batch = ui.run_button("Check the batch")
                with gr.Column():
                    gallery = gr.Gallery(label="Sorted by content score, highest first", columns=5, height=460,
                                         object_fit="contain", interactive=False)
                    status_batch = ui.status()
                    table = gr.Dataframe(label="Results", interactive=False, max_height=360)
                    csv_out = gr.File(label="Results (CSV)", interactive=False)

    detector.change(detector_note, detector, note, api_visibility="private")
    run_one.click(nsfw_check, [image_in, threshold, detector, region_threshold, blur, overlap, labels],
                  [regions_out, censored_out, result, status_one])
    run_batch.click(nsfw_batch, [files, threshold, detector, region_threshold, blur_gallery, blur, overlap],
                    [gallery, table, csv_out, status_batch])
    return {"image_in": image_in}
