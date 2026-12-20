"""Photo culling, step 3: the pixel measures of one photo (CPU only; no GPU time).

Not a tab (no TAB_ID). Used by tabs/photo_cull.py. A port of the reference's score.measure() (Jayasurya23/photo-culling)
with its MediaPipe FaceMesh replaced:

- whole-frame sharpness: variance of the Laplacian of the 512 px proxy;
- subject sharpness: the same on the face (if one is confirmed) or the centre half, always resampled to 112 x 112 first
  (Laplacian variance depends on scale: without this the frame with the smallest face would win);
- faces: OpenCV's Haar cascade proposes boxes (largest first, at most 5); a face-landmark model confirms each one
  (its face-presence score) and gives 478 landmarks. Haar alone fires on patterned fabric; the check moves "is this a
  face" to a model that only fires on faces;
- eyes open: the Eye Aspect Ratio (lid gap over eye width, from the landmarks; scale-free), mapped to 0..1 between
  0.12 (closed) and 0.30 (open). No confirmed face: 1.0 (neutral) with has_landmarks False, so a landscape is never
  punished, and the review shows "not measured" instead of a confident 10/10;
- exposure: 1 - the share of clipped pixels (below 5 or above 250); contrast: the standard deviation of the grey levels.

The landmark model is Google's MediaPipe Face Mesh V2 landmark detector (Apache-2.0), as the ONNX conversion
fernandotonon/QtMeshEditor-facemesh-onnx (one 4.9 MB file, run on the CPU with onnxruntime). If it cannot be loaded,
faces are not confirmed (subject = centre half, eyes neutral) and `landmark_status()` says why.
"""
import os
import threading

import cv2
import numpy as np
from PIL import Image

from tabs.common import model_repo

LANDMARK_REPO = "fernandotonon/QtMeshEditor-facemesh-onnx"
LANDMARK_REVISION = "32714088ed9830a98df6ee653ad406a3b83ef014"   # pinned: a third-party upload (Apache-2.0)
LANDMARK_FILE = "face_landmarks.onnx"
LANDMARK_MB = 4.9
MESH_SIDE = 256          # the landmark model's input: a 256 x 256 RGB crop of the face, 0..1
ROI_SCALE = 1.5          # the crop is a square of 1.5 x the face box (MediaPipe's own face-to-ROI scale)
PRESENCE_MIN = 0.5       # face-presence probability that confirms a face
EAR_CLOSED, EAR_OPEN = 0.12, 0.30
EAR_IDS = {"left": (33, 133, 159, 145, 158, 153), "right": (362, 263, 386, 374, 385, 380)}  # outer, inner, 2 lid pairs
HAAR_FILE = "haarcascade_frontalface_default.xml"
MAX_FACE_CANDIDATES = 5
SUBJECT_SIZE = 112
DARK, BRIGHT = 5, 250

_local = threading.local()     # one Haar cascade per thread (photos are measured in a thread pool)
_session = None
_session_error = None          # why the landmark model is not available (None: not tried yet, or ready)
_session_lock = threading.Lock()


def _haar():
    """This thread's Haar face cascade, or None if this OpenCV build has none (opencv-python 5 dropped it)."""
    clf = getattr(_local, "haar", None)
    if clf is None:
        folder = getattr(getattr(cv2, "data", None), "haarcascades", "")
        path = os.path.join(folder, HAAR_FILE)
        clf = cv2.CascadeClassifier(path) if hasattr(cv2, "CascadeClassifier") and os.path.exists(path) else False
        if clf is not False and clf.empty():
            clf = False
        _local.haar = clf
    return clf or None


def landmark_path() -> str:
    """The landmark model file (4.9 MB), downloaded once (LAB_SMALL_MODELS_DIR if set, else the Hugging Face cache)."""
    return os.path.join(model_repo(LANDMARK_REPO, [LANDMARK_FILE], revision=LANDMARK_REVISION), LANDMARK_FILE)


def prepare():
    """Load the landmark model (call it in the main process, before measuring). Returns the session or None."""
    global _session, _session_error
    with _session_lock:
        if _session is not None:
            return _session
        try:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1     # photos run in parallel threads; one thread each
            _session = ort.InferenceSession(landmark_path(), options, providers=["CPUExecutionProvider"])
            _session_error = None
        except Exception as e:  # noqa: BLE001 - no onnxruntime, no network, a bad file: measure without eyes
            _session_error = f"{type(e).__name__}: {e}"[:200]
        return _session


def landmark_status() -> str | None:
    """None if the eye check is ready (or not tried yet), else why faces cannot be confirmed."""
    if _haar() is None:
        return f"this OpenCV build ({cv2.__version__}) has no Haar face cascade (needs opencv-python<5)"
    return _session_error


def _io(session):
    """(input name, NHWC?) of the landmark model."""
    inp = session.get_inputs()[0]
    shape = inp.shape
    return inp.name, not (len(shape) == 4 and shape[1] == 3)


def _landmarks(session, rgb: np.ndarray, box) -> tuple[float, np.ndarray] | None:
    """(face-presence probability, landmarks [478, 3] in crop pixels) for a face box (x, y, w, h) in `rgb` pixels."""
    x, y, w, h = box
    side = ROI_SCALE * max(w, h)
    s = MESH_SIDE / side
    cx, cy = x + w / 2, y + h / 2
    m = np.float32([[s, 0, MESH_SIDE / 2 - s * cx], [0, s, MESH_SIDE / 2 - s * cy]])
    crop = cv2.warpAffine(rgb, m, (MESH_SIDE, MESH_SIDE), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    tensor = crop.astype(np.float32)[None] / 255.0
    name, nhwc = _io(session)
    if not nhwc:
        tensor = tensor.transpose(0, 3, 1, 2)
    outs = session.run(None, {name: np.ascontiguousarray(tensor)})
    points = presence = None
    for out in outs:
        arr = np.asarray(out, dtype=np.float32).reshape(-1)
        if arr.size >= 1404 and arr.size % 3 == 0 and points is None:
            points = arr.reshape(-1, 3)
        elif arr.size == 1 and presence is None:
            presence = float(1.0 / (1.0 + np.exp(-arr[0])))
    if points is None or presence is None or len(points) < 468:
        return None
    return presence, points


def _ear(points: np.ndarray, ids) -> float:
    """Eye Aspect Ratio: the mean of the two lid gaps over the eye width (scale-free)."""
    o, i, u1, l1, u2, l2 = (points[k, :2] for k in ids)
    width = float(np.linalg.norm(o - i))
    if width < 1e-6:
        return 0.0
    return float((np.linalg.norm(u1 - l1) + np.linalg.norm(u2 - l2)) / (2.0 * width))


def openness(ear: float) -> float:
    """EAR mapped to 0 (closed, EAR 0.12 or less) .. 1 (open, 0.30 or more)."""
    return float(min(max((ear - EAR_CLOSED) / (EAR_OPEN - EAR_CLOSED), 0.0), 1.0))


def _candidates(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Haar face boxes on the 512 px proxy, largest first, at most MAX_FACE_CANDIDATES."""
    clf = _haar()
    if clf is None:
        return []
    try:
        found = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28))
    except cv2.error:
        return []
    boxes = [tuple(int(v) for v in b) for b in (found if len(found) else [])]
    return sorted(boxes, key=lambda b: -b[2] * b[3])[:MAX_FACE_CANDIDATES]


def _sharp112(region: np.ndarray) -> float:
    """Laplacian variance of a region resampled to SUBJECT_SIZE x SUBJECT_SIZE (a fixed scale)."""
    if region.size == 0:
        return 0.0
    interp = cv2.INTER_AREA if region.shape[0] > SUBJECT_SIZE else cv2.INTER_CUBIC
    norm = cv2.resize(region, (SUBJECT_SIZE, SUBJECT_SIZE), interpolation=interp)
    return float(cv2.Laplacian(norm, cv2.CV_64F).var())


def measure(work: Image.Image, proxy: Image.Image) -> dict:
    """The pixel measures of one photo (its working copy and proxy from cull_ingest.open_photo).

    Returns:
        sharpness, subject, exposure, contrast (floats); has_face (a confirmed face is the subject), eyes (0..1,
        1.0 if not measured), has_landmarks; faces: the confirmed faces as [x0, y0, x1, y1] fractions of the frame,
        largest first, each with its eyes value; candidates: Haar boxes tried.
    """
    pgray = cv2.cvtColor(np.asarray(proxy), cv2.COLOR_RGB2GRAY)
    wrgb = np.asarray(work)
    wgray = cv2.cvtColor(wrgb, cv2.COLOR_RGB2GRAY)
    ph, pw = pgray.shape
    wh, ww = wgray.shape
    scale = ww / pw
    out = {"sharpness": float(cv2.Laplacian(pgray, cv2.CV_64F).var()),
           "exposure": 1.0 - float(np.mean((pgray < DARK) | (pgray > BRIGHT))),
           "contrast": float(pgray.std())}

    candidates = _candidates(pgray)
    faces = []
    session = _session
    for (x, y, w, h) in candidates if session is not None else ():
        res = _landmarks(session, wrgb, (x * scale, y * scale, w * scale, h * scale))
        if res is None or res[0] < PRESENCE_MIN:
            continue
        ear = (_ear(res[1], EAR_IDS["left"]) + _ear(res[1], EAR_IDS["right"])) / 2.0
        faces.append({"box": [x / pw, y / ph, (x + w) / pw, (y + h) / ph], "eyes": openness(ear),
                      "ear": round(ear, 4), "presence": round(res[0], 3)})

    if faces:
        x0, y0, x1, y1 = faces[0]["box"]
        fx, fy, fw, fh = x0 * ww, y0 * wh, (x1 - x0) * ww, (y1 - y0) * wh
        pad = 0.35 * max(fw, fh)                                  # include hair and shoulders
        region = wgray[max(int(fy - pad), 0):min(int(fy + fh + pad), wh),
                       max(int(fx - pad), 0):min(int(fx + fw + pad), ww)]
    else:
        ch, cw = wh // 2, ww // 2
        region = wgray[(wh - ch) // 2:(wh - ch) // 2 + ch, (ww - cw) // 2:(ww - cw) // 2 + cw]
    out["subject"] = _sharp112(region) if region.size else out["sharpness"]
    out["has_face"] = bool(faces)
    out["eyes"] = faces[0]["eyes"] if faces else 1.0
    out["has_landmarks"] = bool(faces)
    out["faces"] = faces
    out["candidates"] = len(candidates)
    return out
