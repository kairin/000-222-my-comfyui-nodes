"""Face age tab: how old each face in a photo looks, in years. OpenCV's Haar cascade finds the faces; GlucoseDAO's
face-age-dinov3 (DINOv3 ConvNeXt-tiny with an age head, one 111 MB ONNX file) reads each one, on the CPU with
onnxruntime (no GPU time). A curiosity reading, not a health measure.

The template for a tool module: see tabs/README.md and tabs/yolo26.py.
"""
import os
import threading
import time

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import ui_style as ui
from tabs.common import model_repo, open_rgb, save_png

TAB_ID = "face_age"
TAB_LABEL = "Face age"
TAKES_IMAGE = True   # a sent image goes to its image input

REPO = "GlucoseDao/face-age-dinov3"
REVISION = "2293c65702b5f2948e6c230979831aef15e9ae4e"   # pinned: a third-party upload
ONNX_FILE = "faceage_dinov3.onnx"
ALLOW_PATTERNS = ["*.onnx", "*.json"]   # the model and its small json files (anymodel, reference, scores)
INPUT, OUTPUT = "pixels", "age_years"   # float32 [N, 3, 224, 224] RGB 0..1 -> float32 [N, 1]
RESIZE_SHORT, CROP = 345, 224           # the model card's preparation: short side to 345 (bilinear), centre 224
HAAR_FILE = "haarcascade_frontalface_default.xml"
DETECT_EDGE = 1280                      # faces are searched on a copy with this long edge at most
MAX_FACES = 30                          # the largest faces are kept

_session = None
_session_lock = threading.Lock()
_cascade = None                         # None: not tried yet; False: this OpenCV has no Haar cascade
_cascade_lock = threading.Lock()


def _haar():
    """OpenCV's frontal-face Haar cascade, or None if this OpenCV build has none (opencv-python 5 dropped it)."""
    global _cascade
    with _cascade_lock:
        if _cascade is None:
            _cascade = False
            folder = getattr(getattr(cv2, "data", None), "haarcascades", "")
            path = os.path.join(folder, HAAR_FILE)
            if hasattr(cv2, "CascadeClassifier") and os.path.exists(path):
                clf = cv2.CascadeClassifier(path)
                _cascade = clf if not clf.empty() else False
        return _cascade or None


def onnx_path() -> str:
    """The ONNX file (111 MB), downloaded once (LAB_SMALL_MODELS_DIR if set, else the Hugging Face cache)."""
    return os.path.join(model_repo(REPO, ALLOW_PATTERNS, revision=REVISION), ONNX_FILE)


def _onnx():
    """The onnxruntime session (CPU), created on first use."""
    global _session
    with _session_lock:
        if _session is None:
            try:
                import onnxruntime as ort
            except ImportError as e:
                raise gr.Error("onnxruntime is not installed: add it to the requirements.") from e
            _session = ort.InferenceSession(onnx_path(), providers=["CPUExecutionProvider"])
        return _session


def detect_faces(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Faces as (x, y, w, h) boxes in image pixels, left to right (the largest MAX_FACES)."""
    clf = _haar()
    if clf is None:
        raise gr.Error(f"This OpenCV build ({cv2.__version__}) has no Haar face detector (opencv-python 5 dropped "
                       "it). Tick 'Whole image is one face' in Settings for a close selfie, or install "
                       "opencv-python<5 (or opencv-contrib-python).")
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    scale = min(1.0, DETECT_EDGE / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    side = max(24, int(min(gray.shape) * 0.04))
    with _cascade_lock:
        found = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(side, side))
    boxes = [tuple(int(round(v / scale)) for v in box) for box in (found if len(found) else [])]
    boxes = sorted(boxes, key=lambda b: -b[2] * b[3])[:MAX_FACES]
    return sorted(boxes, key=lambda b: (b[0], b[1]))


def crop_face(image: Image.Image, box, margin: float) -> Image.Image:
    """A square around the face box, `margin` of the face size added on each side (clipped to the image)."""
    x, y, w, h = box
    cx, cy, half = x + w / 2, y + h / 2, max(w, h) * (1 + 2 * margin) / 2
    x0, y0 = max(0, int(round(cx - half))), max(0, int(round(cy - half)))
    x1, y1 = min(image.width, int(round(cx + half))), min(image.height, int(round(cy + half)))
    return image.crop((x0, y0, x1, y1))


def model_input(face: Image.Image) -> np.ndarray:
    """One face as the model expects it: short side 345 (bilinear), centre 224 x 224, RGB 0..1, [3, 224, 224]."""
    w, h = face.size
    s = RESIZE_SHORT / min(w, h)
    face = face.resize((max(CROP, round(w * s)), max(CROP, round(h * s))), Image.Resampling.BILINEAR)
    left, top = (face.width - CROP) // 2, (face.height - CROP) // 2
    face = face.crop((left, top, left + CROP, top + CROP))
    return (np.asarray(face, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def predict(faces: list[Image.Image]) -> list[float]:
    """Apparent age in years for each face crop."""
    session = _onnx()
    pixels = np.stack([model_input(f) for f in faces]).astype(np.float32)
    batch = session.get_inputs()[0].shape[0]
    if isinstance(batch, int) and batch != len(faces):   # a fixed batch size: one face at a time
        out = np.concatenate([session.run([OUTPUT], {INPUT: pixels[i:i + 1]})[0] for i in range(len(faces))])
    else:
        out = session.run([OUTPUT], {INPUT: pixels})[0]
    return [float(v) for v in np.asarray(out).reshape(-1)]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:   # Pillow < 10.1: one small bitmap font
        return ImageFont.load_default()


def draw(image: Image.Image, boxes, ages) -> Image.Image:
    """The image with a box and "<n>: <age>" on each face (the safelight accent)."""
    out = image.copy()
    d = ImageDraw.Draw(out)
    line = max(2, round(min(out.size) / 250))
    font = _font(max(14, round(min(out.size) / 28)))
    pad = max(2, line)
    for n, ((x, y, w, h), age) in enumerate(zip(boxes, ages, strict=True), start=1):
        d.rectangle([x, y, x + w - 1, y + h - 1], outline=ui.SAFELIGHT.c500, width=line)
        text = f"{n}: {age:.0f}"
        left, top, right, bottom = d.textbbox((0, 0), text, font=font)
        tw, th = right - left, bottom - top
        ty = y - th - 2 * pad if y - th - 2 * pad >= 0 else y   # above the box, or inside it at the top
        d.rectangle([x, ty, x + tw + 2 * pad, ty + th + 2 * pad], fill=ui.SAFELIGHT.c600)
        d.text((x + pad - left, ty + pad - top), text, fill="white", font=font)
    return out


def face_age(image: str | None, margin: float = 0.4, whole_image: bool = False):
    """Estimate how old each face in an image looks, in years.

    Args:
        image: the image file.
        margin: how much of the face size to add around each detected face before reading it (0 to 1; 0.4 frames
            the face as in a selfie, which is what the model was made for).
        whole_image: skip face detection and read the whole image as one face (for a close selfie).

    Returns:
        The image with a numbered box and an age on each face, the faces as JSON ({"faces": [{"face", "box"
        [x, y, w, h], "age_years"}], ...}; an empty list if no face was found), and a status line.
    """
    img = open_rgb(image, "an image with a face (or send one from another tab)")
    if not 0.0 <= float(margin) <= 1.0:
        raise gr.Error("The margin must be between 0 and 1.")
    t = time.perf_counter()
    detector = "whole image" if whole_image else "Haar cascade (OpenCV)"
    boxes = [(0, 0, img.width, img.height)] if whole_image else detect_faces(img)
    result = {"model": REPO, "detector": detector, "faces": []}
    if not boxes:
        return save_png(img, "face_age_"), result, (
            f"face-age-dinov3 | no face found (the Haar cascade finds upright, frontal faces); for a close selfie, "
            f"tick 'Whole image is one face' in Settings | {time.perf_counter() - t:.1f}s")
    crops = [img] if whole_image else [crop_face(img, b, float(margin)) for b in boxes]
    ages = predict(crops)
    result["faces"] = [{"face": n, "box": list(b), "age_years": round(a, 1)}
                       for n, (b, a) in enumerate(zip(boxes, ages, strict=True), start=1)]
    found = f"{len(ages)} face{'s' if len(ages) > 1 else ''}: " + ", ".join(f"{a:.0f}" for a in ages) + " years"
    return save_png(draw(img, boxes, ages), "face_age_"), result, (
        f"face-age-dinov3 (ONNX, CPU) | {found} ({detector}) | {time.perf_counter() - t:.1f}s")


DETAILS = f"""
[face-age-dinov3](https://huggingface.co/{REPO}) by GlucoseDAO: [DINOv3 ConvNeXt-tiny](https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m)
with an age head, distilled from a face-age fine-tune of DINOv3 ViT-L/16, one ONNX file (111 MB, downloaded on first
use), run on the CPU. It says how old a face **looks**: on APPA-REAL it is 4.5 years off on average (two out of three
within 5 years), as good as people guessing; like people, it calls faces over 60 younger than they are (7 years off
there). Not measured: phone selfies, poor light, glasses, skin tones. A curiosity reading, not a health measure.

**Faces:** OpenCV's Haar cascade finds upright, frontal faces (at most {MAX_FACES}); each is cut out with a margin
(Settings) and prepared as the model card says (short side 345, centre 224 x 224). Turned or small faces may be
missed; for a close selfie, **Whole image is one face** skips detection. The weights are under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license); several of the face sets it was
trained on are for research or non-commercial use only.
"""


def build() -> dict:
    """The Face age tab (called inside its gr.Tab). Returns {"image_in": ...} so other tabs can send images here."""
    ui.tool_header("Face age", "How old each face looks, in years: face detection, then a DINOv3 age model.",
                   chips=["GlucoseDAO", "ONNX · CPU", ("DINOv3 License", "warn")], details=DETAILS)
    with gr.Row(equal_height=False):
        with gr.Column():
            image_in = gr.Image(type="filepath", label="Image")
            with gr.Accordion("Settings", open=False):
                margin = gr.Slider(0.0, 1.0, value=0.4, step=0.05, label="Margin around each face",
                                   info="Part of the face size added on each side; 0.4 frames it like a selfie.")
                whole = gr.Checkbox(value=False, label="Whole image is one face (no detection; for a close selfie)")
            run = ui.run_button("Estimate the ages")
        with gr.Column():
            image_out = gr.Image(type="filepath", label="Result", interactive=False)
            status = ui.status()
            ages = gr.JSON(label="Faces and ages")

    run.click(face_age, [image_in, margin, whole], [image_out, ages, status])
    return {"image_in": image_in}
