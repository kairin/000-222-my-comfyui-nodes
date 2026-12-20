"""YOLO26 tab: Ultralytics YOLO26 on an image or a video. Pick what to find (detect, outline, pose, rotated boxes,
classify), then a model size (n to x), or weights trained in the Train tab. Ultralytics code and weights are AGPL-3.0.

The template for a tool module: see tabs/README.md.
"""
import os
import tempfile
import threading
import time
from collections import Counter

import cv2
import gradio as gr
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils import SETTINGS
from ultralytics.utils.downloads import attempt_download_asset

import ui_style as ui
from tabs import lab_data
from tabs.common import open_rgb, save_png, small_model_path
from tabs.gpu import GPU

# Ultralytics sends anonymous usage events by default; the lab turns them off (for the whole process).
SETTINGS.update(sync=False)

TAB_ID = "yolo"
TAB_LABEL = "YOLO26"
TAKES_IMAGE = True

# task key: (menu label, file suffix, what it finds)
TASKS = {
    "detect": ("Detect objects (boxes)", "", "a box and a name for each object, 80 everyday classes (COCO)"),
    "segment": ("Outline objects (masks)", "-seg", "the exact outline (mask) of each object, the same 80 classes"),
    "pose": ("Body keypoints (pose)", "-pose", "17 body keypoints (eyes, shoulders, knees ...) for each person"),
    "obb": ("Rotated boxes (aerial images)", "-obb",
            "rotated boxes for planes, ships, vehicles, storage tanks and other objects seen from above (DOTA, 15 "
            "classes)"),
    "classify": ("Classify the whole image", "-cls", "the 5 most likely names for the whole image (1,000 ImageNet "
                 "classes), no boxes"),
}
SIZES = {"n": "n: nano, fastest", "s": "s: small", "m": "m: medium", "l": "l: large", "x": "x: extra large, most accurate"}
MODELS = [f"yolo26{size}{t[1]}.pt" for t in TASKS.values() for size in SIZES]
IMG_SIZES = [320, 480, 640, 960, 1280]
MAX_FRAMES = 900   # a video is cut after this many frames (30 s at 30 fps)
_files: dict[str, str] = {}
_lock = threading.Lock()


def model_name(task: str, size: str) -> str:
    if task not in TASKS or size not in SIZES:
        raise gr.Error(f"Pick a task ({', '.join(TASKS)}) and a size ({', '.join(SIZES)}).")
    return f"yolo26{size}{TASKS[task][1]}.pt"


def model_note(task: str, size: str) -> str:
    """The line under the task and size choices: the model file and what it finds."""
    if task not in TASKS or size not in SIZES:
        return ""
    return f"Model `{model_name(task, size)}`: finds {TASKS[task][2]}."


def weights(name: str) -> str:
    """The model's weights file (about 5 to 120 MB), downloaded once from Ultralytics, outside GPU time.

    Kept in LAB_SMALL_MODELS_DIR/yolo26/ (on Colab: Google Drive), so the next session finds it there."""
    if name not in MODELS:
        raise gr.Error(f"Unknown YOLO26 model {name!r}.")
    with _lock:
        if name not in _files:
            _files[name] = str(attempt_download_asset(str(small_model_path("yolo26", name))))
    return _files[name]


PRETRAINED = ("Pretrained (pick what to find and a size)", "")


def weights_choices() -> list[tuple[str, str]]:
    """The Weights menu: the pretrained models, then every best.pt trained in the Train tab (run, task, date)."""
    return [PRETRAINED] + lab_data.trained_weights()


def _trained(weights_path: str) -> tuple[str, str]:
    """(weights file, name for the result line) of trained weights. Only best.pt / last.pt files of runs in the
    data folder are accepted."""
    info = lab_data.weights_info(weights_path)
    return info["weights"], f"{info['name']}/{os.path.basename(info['weights'])}"


def weights_note(task: str, size: str, weights_path: str = "") -> str:
    """The line under the choices: the pretrained model and what it finds, or the trained model's task and classes."""
    if not weights_path:
        return model_note(task, size)
    try:
        info = lab_data.weights_info(weights_path)
    except gr.Error as err:
        return str(err)
    classes = info.get("classes") or []
    shown = ", ".join(classes[:12]) + (" ..." if len(classes) > 12 else "")
    return (f"Trained `{info['name']}/weights/{os.path.basename(info['weights'])}`: a **{info.get('task') or '?'}** "
            f"model, {len(classes) or '?'} classes{f' ({shown})' if shown else ''}, {info['date']:%Y-%m-%d %H:%M}. "
            "What to find and Size do not apply.")


def _weights_picked(weights_path: str, task: str, size: str):
    """Trained weights chosen: the task and size choices are locked (they do not apply), the note follows."""
    free = not weights_path
    return gr.Radio(interactive=free), gr.Radio(interactive=free), weights_note(task, size, weights_path)


def _summary(r) -> str:
    """What one YOLO result found, in one line."""
    names = r.names
    if r.probs is not None:   # a classification model
        return "top 5: " + ", ".join(f"{names[i]} {c:.2f}"
                                     for i, c in zip(r.probs.top5, r.probs.top5conf.tolist(), strict=True))
    boxes = r.obb if r.obb is not None else r.boxes
    if boxes is None or len(boxes) == 0:
        return "nothing found above the confidence threshold"
    counts = Counter(names[int(c)] for c in boxes.cls.tolist())
    return f"{len(boxes)} found: " + ", ".join(f"{n} x{k}" for n, k in counts.most_common())


def _nms_args(iou: float, nms_free: bool) -> dict:
    """Ultralytics 8.4: nms=None (the default) uses the one-to-many head and NMS at this IoU; nms=False uses YOLO26's
    end-to-end head, which needs no NMS (the IoU is then not used)."""
    return {"nms": False} if nms_free else {"iou": float(iou)}


@GPU(duration=30)
def _image_gpu(image: Image.Image, weights_file: str, conf: float, max_det: int, imgsz: int,
               iou: float = 0.5, nms_free: bool = False):
    """On the GPU: one YOLO26 prediction. Returns (the annotated image, a summary, seconds)."""
    t = time.perf_counter()
    r = YOLO(weights_file).predict(source=image, conf=conf, imgsz=imgsz, max_det=max_det, verbose=False,
                                   **_nms_args(iou, nms_free))[0]
    return Image.fromarray(r.plot()[..., ::-1]), _summary(r), time.perf_counter() - t


def _video_frames(path: str) -> int:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return n


def _video_estimate(path, weights_file, conf, max_det, imgsz, *args, **kwargs) -> int:
    """GPU seconds to reserve for a video: per frame, by model size and image size (a first guess)."""
    frames = min(_video_frames(path) or MAX_FRAMES, MAX_FRAMES)
    per_frame = {"n": 0.02, "s": 0.025, "m": 0.035, "l": 0.045, "x": 0.07}.get(os.path.basename(weights_file)[6:7],
                                                                                 0.07)
    return int(min(180, 15 + frames * per_frame * max(1.0, (imgsz / 640) ** 2)))


@GPU(duration=_video_estimate)
def _video_gpu(path: str, weights_file: str, conf: float, max_det: int, imgsz: int, iou: float = 0.5,
               nms_free: bool = False):
    """On the GPU: YOLO26 on each frame, written to a new MP4. Returns (its path, frames done, what was found, seconds)."""
    t, model = time.perf_counter(), YOLO(weights_file)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fd, out_path = tempfile.mkstemp(suffix=".mp4", prefix="yolo26_")
    os.close(fd)
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    frames, seen = 0, Counter()
    while frames < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(source=frame, conf=conf, imgsz=imgsz, max_det=max_det, verbose=False,
                          **_nms_args(iou, nms_free))[0]
        out.write(r.plot())
        boxes = r.obb if r.obb is not None else r.boxes
        if boxes is not None:
            seen.update(r.names[int(c)] for c in boxes.cls.tolist())
        frames += 1
    cap.release()
    out.release()
    found = ", ".join(f"{n} ({k} frame-detections)" for n, k in seen.most_common(8)) or "nothing above the threshold"
    return out_path, frames, found, time.perf_counter() - t


def _model_file(task: str, size: str, weights_path: str) -> tuple[str, str]:
    """(weights file, name): trained weights if given, else the pretrained model for the task and size."""
    if weights_path:
        return _trained(weights_path)
    name = model_name(task, size)
    return weights(name), name


def yolo_image(image: str | None, task: str, size: str, conf: float, max_det: float, imgsz: float,
               iou: float = 0.5, nms_free: bool = False, weights_path: str = ""):
    """Run a YOLO26 model on an image.

    Args:
        image: the image file.
        task: what to find: detect (boxes), segment (outlines), pose (body keypoints), obb (rotated boxes, aerial
            images) or classify (names for the whole image).
        size: the model size: n, s, m, l or x (small and fast to large and accurate).
        conf: the confidence threshold (0 to 1).
        max_det: the most objects to keep.
        imgsz: the image size the model works at.
        iou: the NMS IoU threshold (0 to 1): boxes that overlap more than this count as one object.
        nms_free: use YOLO26's end-to-end head instead (no NMS; iou is then not used).
        weights_path: optional trained weights (a best.pt from the Train tab, in the data folder's runs/); task and
            size are then not used.

    Returns:
        The annotated image file and a line that says what was found.
    """
    wfile, name = _model_file(task, size, weights_path)
    img = open_rgb(image, "an image (or send one from another tab)")
    annotated, summary, secs = _image_gpu(img, wfile, float(conf), int(max_det), int(imgsz), float(iou),
                                          bool(nms_free))
    return save_png(annotated, "yolo26_"), f"{name} | {summary} | {secs:.1f}s"


def yolo_video(video: str | None, task: str, size: str, conf: float, max_det: float, imgsz: float,
               iou: float = 0.5, nms_free: bool = False, weights_path: str = ""):
    """Run a YOLO26 model on each frame of a video (at most the first 900 frames).

    Args:
        video: the video file.
        task: detect, segment, pose, obb or classify (as for yolo_image).
        size: the model size: n, s, m, l or x.
        conf: the confidence threshold (0 to 1).
        max_det: the most objects to keep per frame.
        imgsz: the image size the model works at.
        iou: the NMS IoU threshold (as for yolo_image).
        nms_free: use the end-to-end head (as for yolo_image).
        weights_path: optional trained weights (as for yolo_image).

    Returns:
        The annotated video file and a line that says what was found.
    """
    if not video:
        raise gr.Error("Add a video first.")
    wfile, name = _model_file(task, size, weights_path)
    total = _video_frames(video)
    path, frames, found, secs = _video_gpu(video, wfile, float(conf), int(max_det), int(imgsz), float(iou),
                                           bool(nms_free))
    note = f"{name} | {frames} frames in {secs:.1f}s | {found}"
    if total > MAX_FRAMES:
        note += f" | only the first {MAX_FRAMES} of {total} frames"
    return path, note


DETAILS = f"""
[Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) in five tasks and five sizes (25 models, 5 to 120
MB each, downloaded from Ultralytics on first use). n is the smallest and fastest, x the largest and most accurate.
**Image size** is the side the model works at: larger finds small objects better and takes longer. **IoU threshold**:
by default the model removes duplicate boxes with NMS at this overlap; the **end-to-end head** is YOLO26's NMS-free
alternative. A video is cut after
its first {MAX_FRAMES} frames. **Weights**: the pretrained models, or a best.pt trained in the Train tab (listed by run,
task and date; refreshed when this tab is opened). Ultralytics code and weights are under the
[AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
"""


def build() -> dict:
    """The YOLO26 tab (called inside its gr.Tab). Returns {"image_in": ...} so other tabs can send images here."""
    ui.tool_header("YOLO26", "Detect, outline, pose or classify what is in an image or a video.",
                   chips=["Ultralytics", ("AGPL-3.0", "warn")], details=DETAILS)
    with gr.Row(equal_height=True):
        weights_dd = gr.Dropdown(choices=weights_choices(), value="", label="Weights", scale=4,
                                 allow_custom_value=True)   # API callers may pass a best.pt trained later
        refresh = gr.Button("Refresh", variant="secondary", scale=1, min_width=90)
    with gr.Group():
        task = gr.Radio([(label, key) for key, (label, _, _) in TASKS.items()], value="detect", label="What to find")
        size = gr.Radio([(label, key) for key, label in SIZES.items()], value="s", label="Size")
    note = ui.note(model_note("detect", "s"))
    with gr.Accordion("Settings", open=False):
        imgsz = gr.Radio(IMG_SIZES, value=640, label="Image size the model works at")
        with gr.Row():
            conf = gr.Slider(0.05, 1.0, value=0.25, step=0.05, label="Confidence threshold")
            max_det = gr.Slider(1, 300, value=300, step=1, label="Most objects to keep")
        with gr.Row():
            iou = gr.Slider(0.05, 1.0, value=0.5, step=0.05, label="IoU threshold (NMS)",
                            info="Boxes that overlap more than this count as one object.")
            nms_free = gr.Checkbox(value=False, label="End-to-end head (no NMS)",
                                   info="YOLO26's NMS-free head. The IoU threshold is then not used.")
    with gr.Tabs():
        with gr.Tab("Image"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    image_in = gr.Image(type="filepath", label="Image")
                    run_img = ui.run_button("Run YOLO26 on the image")
                with gr.Column():
                    image_out = gr.Image(type="filepath", label="Result", interactive=False)
                    image_status = ui.status()
        with gr.Tab("Video"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    video_in = gr.Video(label=f"Video (at most the first {MAX_FRAMES} frames are used)")
                    run_vid = ui.run_button("Run YOLO26 on the video")
                with gr.Column():
                    video_out = gr.Video(label="Result", interactive=False)
                    video_status = ui.status()

    gr.on([task.change, size.change], weights_note, [task, size, weights_dd], note, api_visibility="private")
    weights_dd.change(_weights_picked, [weights_dd, task, size], [task, size, note], api_visibility="private")

    def refresh_weights(current):
        values = [v for _, v in weights_choices()]
        return gr.Dropdown(choices=weights_choices(), value=current if current in values else "")

    refresh.click(refresh_weights, weights_dd, weights_dd, api_visibility="private")
    parent = lab_data.parent_tab()
    if parent is not None:   # new trained runs appear when the tab is opened
        parent.select(refresh_weights, weights_dd, weights_dd, api_visibility="private")
    args = [task, size, conf, max_det, imgsz, iou, nms_free, weights_dd]
    run_img.click(yolo_image, [image_in, *args], [image_out, image_status])
    run_vid.click(yolo_video, [video_in, *args], [video_out, video_status])
    return {"image_in": image_in}
