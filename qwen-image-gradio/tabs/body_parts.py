"""Body-part isolation helpers for local refinement passes in Vision Lab.

Not a tab (no TAB_ID). Provides pure-geometry helpers for Face Mesh V2
inverse-affine mapping and contour masks, COCO-17 pose-to-part boxes, NudeNet
v3.4 detection mapping, and a lazy coarse-to-fine ``isolate_body_part``
orchestrator with optional SAM 3 crop refinement.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import gradio as gr
from PIL import Image, ImageDraw, ImageFilter

BODY_PART_CHOICES: list[tuple[str, str]] = [
    ("Face", "face"),
    ("Eyes", "eyes"),
    ("Left eye", "left_eye"),
    ("Right eye", "right_eye"),
    ("Mouth", "mouth"),
    ("Left hand", "left_hand"),
    ("Right hand", "right_hand"),
    ("Left foot", "left_foot"),
    ("Right foot", "right_foot"),
    ("Head", "head"),
]
_VALID_PARTS = frozenset(key for _, key in BODY_PART_CHOICES)

# Canonical MediaPipe Face Mesh (468/478-landmark) closed contour indices.
# LEFT_EYE_IDX / RIGHT_EYE_IDX follow tabs/cull_measure.py EAR_IDS (image-left / image-right).
FACE_OVAL_IDX: tuple[int, ...] = (
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
)
LEFT_EYE_IDX: tuple[int, ...] = (
    33,
    7,
    163,
    144,
    145,
    153,
    154,
    155,
    133,
    173,
    157,
    158,
    159,
    160,
    161,
    246,
)
RIGHT_EYE_IDX: tuple[int, ...] = (
    362,
    382,
    381,
    380,
    374,
    373,
    390,
    249,
    263,
    466,
    388,
    387,
    386,
    385,
    384,
    398,
)
LIPS_OUTER_IDX: tuple[int, ...] = (
    61,
    146,
    91,
    181,
    84,
    17,
    314,
    405,
    321,
    375,
    291,
    409,
    270,
    269,
    267,
    0,
    37,
    39,
    40,
    185,
)

_FACEMESH_PARTS = {
    "face": (FACE_OVAL_IDX,),
    "left_eye": (LEFT_EYE_IDX,),
    "right_eye": (RIGHT_EYE_IDX,),
    "eyes": (LEFT_EYE_IDX, RIGHT_EYE_IDX),
    "mouth": (LIPS_OUTER_IDX,),
}

_NUDENET_FACE_CLASSES = frozenset({"FACE_FEMALE", "FACE_MALE"})
_NUDENET_FEET_CLASSES = frozenset({"FEET_EXPOSED", "FEET_COVERED"})


def inverse_affine_facemesh(
    landmarks_256: Sequence[Sequence[float]],
    crop_box_xywh: tuple[float, float, float, float],
    *,
    mesh_side: int = 256,
    roi_scale: float = 1.55,
) -> list[tuple[float, float]]:
    """Map Face Mesh landmarks from crop pixels back to original image pixels.

    Exact inverse of the square similarity transform in ``tabs/cull_measure.py``.
    Accepts ``(x, y)`` or ``(x, y, z)`` landmark coordinates.
    """
    x, y, w, h = (float(v) for v in crop_box_xywh)
    side = float(roi_scale) * max(w, h)
    if side <= 0.0 or mesh_side <= 0:
        raise ValueError(
            f"Invalid transform parameters: crop_box={crop_box_xywh}, mesh_side={mesh_side}."
        )
    s = float(mesh_side) / side
    cx = x + w / 2.0
    cy = y + h / 2.0
    half = float(mesh_side) / 2.0
    return [
        ((float(pt[0]) - half) / s + cx, (float(pt[1]) - half) / s + cy)
        for pt in landmarks_256
    ]


def facemesh_part_mask(
    landmarks_img: Sequence[Sequence[float]],
    image_size: tuple[int, int],
    part: str,
    *,
    expand_px: int = 6,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Build a binary ``"L"`` contour mask and tight bbox for a Face Mesh part."""
    if part not in _FACEMESH_PARTS:
        raise ValueError(
            f"Unsupported Face Mesh part {part!r}: expected one of {tuple(_FACEMESH_PARTS)}."
        )
    w, h = int(image_size[0]), int(image_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"image_size must be positive (got {image_size!r}).")
    if len(landmarks_img) < 468:
        raise ValueError(
            f"Expected at least 468 Face Mesh landmarks (got {len(landmarks_img)})."
        )

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for contour in _FACEMESH_PARTS[part]:
        pts = [
            (float(landmarks_img[idx][0]), float(landmarks_img[idx][1]))
            for idx in contour
        ]
        draw.polygon(pts, fill=255)

    expand = int(expand_px)
    if expand > 0:
        mask = mask.filter(ImageFilter.MaxFilter(2 * expand + 1))

    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError(f"Generated Face Mesh mask for {part!r} is empty.")
    return mask, bbox


def _clamp_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    image_size: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    w, h = int(image_size[0]), int(image_size[1])
    ix0 = max(0, min(w, round(x0)))
    iy0 = max(0, min(h, round(y0)))
    ix1 = max(0, min(w, round(x1)))
    iy1 = max(0, min(h, round(y1)))
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    return (ix0, iy0, ix1, iy1)


def _valid_kp(
    keypoints_17: Sequence[Sequence[float]], idx: int, min_conf: float
) -> tuple[float, float] | None:
    pt = keypoints_17[idx]
    x, y = float(pt[0]), float(pt[1])
    conf = float(pt[2]) if len(pt) >= 3 else 1.0
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(conf)):
        return None
    if conf < min_conf:
        return None
    return (x, y)


def yolo_pose_part_box(
    keypoints_17: Sequence[Sequence[float]],
    image_size: tuple[int, int],
    part: str,
    *,
    min_conf: float = 0.25,
) -> tuple[int, int, int, int] | None:
    """Derive a clamped ``(x0, y0, x1, y1)`` part box from COCO-17 ``(x, y, conf)`` keypoints."""
    if len(keypoints_17) < 17:
        return None

    if part in ("head", "face"):
        pts = [
            p
            for idx in (0, 1, 2, 3, 4)
            if (p := _valid_kp(keypoints_17, idx, min_conf)) is not None
        ]
        if len(pts) < 2:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span = max(max_x - min_x, max_y - min_y)
        ls = _valid_kp(keypoints_17, 5, min_conf)
        rs = _valid_kp(keypoints_17, 6, min_conf)
        if ls is not None and rs is not None:
            span = max(span, 0.35 * math.hypot(ls[0] - rs[0], ls[1] - rs[1]))
        if span < 1.0:
            return None
        if part == "head":
            return _clamp_box(
                min_x - 0.65 * span,
                min_y - 0.95 * span,
                max_x + 0.65 * span,
                max_y + 0.65 * span,
                image_size,
            )
        return _clamp_box(
            min_x - 0.45 * span,
            min_y - 0.55 * span,
            max_x + 0.45 * span,
            max_y + 0.55 * span,
            image_size,
        )

    limb_specs = {
        "left_hand": (7, 9, 0.35, 0.45, 12.0),
        "right_hand": (8, 10, 0.35, 0.45, 12.0),
        "left_foot": (13, 15, 0.18, 0.38, 14.0),
        "right_foot": (14, 16, 0.18, 0.38, 14.0),
    }
    spec = limb_specs.get(part)
    if spec is None:
        return None
    prox_idx, dist_idx, ext_ratio, size_ratio, min_half = spec
    prox = _valid_kp(keypoints_17, prox_idx, min_conf)
    dist = _valid_kp(keypoints_17, dist_idx, min_conf)
    if prox is None or dist is None:
        return None
    dx = dist[0] - prox[0]
    dy = dist[1] - prox[1]
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-3:
        return None
    cx = dist[0] + ext_ratio * dx
    cy = dist[1] + ext_ratio * dy
    half = max(min_half, size_ratio * seg_len)
    return _clamp_box(cx - half, cy - half, cx + half, cy + half, image_size)


def nudenet_part_boxes(
    detections: list[dict],
    image_size: tuple[int, int],
    part: str,
    *,
    box_format: str = "xywh",
) -> list[tuple[int, int, int, int]]:
    """Map NudeNet v3.4 detection dicts to clamped ``(x0, y0, x1, y1)`` boxes.

    Default ``box_format="xywh"`` expects ``[x, y, w, h]``; pass ``"xyxy"`` for
    ``tabs.nsfw_check.detect()`` outputs which use ``[x1, y1, x2, y2]``.
    """
    if part == "face":
        target_classes = _NUDENET_FACE_CLASSES
    elif part in ("left_foot", "right_foot"):
        target_classes = _NUDENET_FEET_CLASSES
    else:
        return []

    if box_format not in ("xywh", "xyxy"):
        raise ValueError(
            f"Unsupported box_format {box_format!r}: expected 'xywh' or 'xyxy'."
        )

    matched: list[tuple[float, tuple[int, int, int, int]]] = []
    for det in detections:
        if not isinstance(det, dict) or det.get("class") not in target_classes:
            continue
        raw_box = det.get("box")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        a, b, c, d = (float(v) for v in raw_box)
        if box_format == "xywh":
            x0, y0, x1, y1 = a, b, a + c, b + d
        else:
            x0, y0, x1, y1 = a, b, c, d
        clamped = _clamp_box(x0, y0, x1, y1, image_size)
        if clamped is None:
            continue
        matched.append((float(det.get("score", 0.0)), clamped))

    if not matched:
        return []

    if part in ("left_foot", "right_foot") and len(matched) > 1:
        by_x = sorted((box for _, box in matched), key=lambda b: (b[0] + b[2]) / 2.0)
        mid = len(by_x) // 2
        return by_x[:mid] if part == "left_foot" else by_x[mid:]

    matched.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in matched]


def _box_to_mask(
    box: tuple[int, int, int, int], image_size: tuple[int, int]
) -> Image.Image:
    mask = Image.new("L", image_size, 0)
    ImageDraw.Draw(mask).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=255)
    return mask


def _try_facemesh(
    rgb: Image.Image, part: str
) -> tuple[Image.Image, tuple[int, int, int, int], str] | None:
    if part not in _FACEMESH_PARTS:
        return None
    try:
        import cv2
        import numpy as np

        from tabs import cull_measure
    except ImportError:
        return None

    session = cull_measure.prepare()
    if session is None:
        return None
    arr = np.asarray(rgb, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    candidates = cull_measure._candidates(gray)
    for box in candidates:
        res = cull_measure._landmarks(session, arr, box)
        if res is None or res[0] < cull_measure.PRESENCE_MIN:
            continue
        pts_img = inverse_affine_facemesh(
            res[1],
            box,
            mesh_side=cull_measure.MESH_SIDE,
            roi_scale=cull_measure.ROI_SCALE,
        )
        mask, bbox = facemesh_part_mask(pts_img, rgb.size, part)
        return mask, bbox, "facemesh_v2"
    return None


def _try_yolo_pose(
    rgb: Image.Image,
    part: str,
    threshold: float,
) -> tuple[Image.Image, tuple[int, int, int, int], str] | None:
    if part not in (
        "head",
        "face",
        "left_hand",
        "right_hand",
        "left_foot",
        "right_foot",
    ):
        return None

    # Prefer a lightweight helper module if present, else reuse tabs.yolo26 weights.
    keypoints_list = None
    try:
        from tabs import yolo26_model  # type: ignore[import-not-found]

        if hasattr(yolo26_model, "detect_pose"):
            keypoints_list = yolo26_model.detect_pose(rgb, conf=float(threshold))
    except ImportError:
        pass

    if keypoints_list is None:
        try:
            from ultralytics import YOLO

            from tabs import yolo26

            wfile = yolo26.weights("yolo26n-pose.pt")
            result = YOLO(wfile).predict(
                source=rgb, conf=float(threshold), verbose=False
            )[0]
            if result.keypoints is not None and len(result.keypoints.data) > 0:
                keypoints_list = result.keypoints.data.cpu().tolist()
        except Exception:  # noqa: BLE001 - optional detector fallback
            return None

    for kps in keypoints_list or ():
        box = yolo_pose_part_box(
            kps, rgb.size, part, min_conf=min(0.25, float(threshold))
        )
        if box is not None:
            return _box_to_mask(box, rgb.size), box, "yolo26_pose"
    return None


def _try_nudenet(
    rgb: Image.Image,
    part: str,
    threshold: float,
) -> tuple[Image.Image, tuple[int, int, int, int], str] | None:
    if part not in ("face", "left_foot", "right_foot"):
        return None
    try:
        from tabs import nsfw_check

        detections = nsfw_check.detect(rgb, "320n", float(threshold))
    except Exception:  # noqa: BLE001 - optional detector fallback
        return None
    boxes = nudenet_part_boxes(detections, rgb.size, part, box_format="xyxy")
    if not boxes:
        return None
    box = boxes[0]
    return _box_to_mask(box, rgb.size), box, "nudenet_v3.4"


def _refine_with_sam3(
    rgb: Image.Image,
    mask: Image.Image,
    box: tuple[int, int, int, int],
    part: str,
    source_label: str,
    threshold: float,
) -> tuple[Image.Image, tuple[int, int, int, int], str]:
    try:
        import numpy as np

        from tabs import crop_stitch, sam3_model
    except ImportError:
        return mask, box, f"{source_label} (sam3 unavailable)"

    try:
        crop_img, _, rec = crop_stitch.crop_for_refinement(
            rgb,
            box=box,
            margin_ratio=0.35,
            part_label=part,
        )
        sam3_model.load()
        phrase = part.replace("_", " ")
        found = sam3_model.segment(crop_img, [phrase], float(threshold), 0.5)
        if found.scores.size == 0:
            return mask, box, f"{source_label} (sam3 empty)"
        best_idx = int(np.argmax(found.scores)) + 1
        local_bin = (found.labels == best_idx).astype(np.uint8) * 255
        local_mask = Image.fromarray(local_bin, mode="L")
        unpadded = crop_stitch._unpad_proportional(local_mask, rec)
        x0, y0, x1, y1 = rec.crop_box
        resized = unpadded.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
        full_mask = Image.new("L", rgb.size, 0)
        full_mask.paste(resized.point(lambda v: 255 if v > 127 else 0), (x0, y0))
        tight = full_mask.getbbox()
        if tight is None:
            return mask, box, f"{source_label} (sam3 empty)"
        return full_mask, tight, f"{source_label}+sam3"
    except Exception:  # noqa: BLE001 - keep coarse mask if SAM 3 cannot run
        return mask, box, f"{source_label} (sam3 unavailable)"


def isolate_body_part(
    image: Image.Image,
    part: str,
    *,
    refine_with_sam3: bool = False,
    threshold: float = 0.4,
) -> tuple[Image.Image, tuple[int, int, int, int], str]:
    """Locate a body part with coarse-to-fine detectors and return ``(mask, box, source)``."""
    if image is None or not isinstance(image, Image.Image):
        raise gr.Error("Add an image before isolating a body part.")
    if part not in _VALID_PARTS:
        raise gr.Error(
            f"Unknown body part {part!r}: choose one of {sorted(_VALID_PARTS)}."
        )

    rgb = image.convert("RGB")
    result: tuple[Image.Image, tuple[int, int, int, int], str] | None = None
    tried: list[str] = []

    if part in _FACEMESH_PARTS:
        tried.append("Face Mesh V2")
        result = _try_facemesh(rgb, part)
        if result is None and part == "face":
            tried.append("NudeNet v3.4")
            result = _try_nudenet(rgb, part, threshold)
    else:
        tried.append("YOLO26 pose")
        result = _try_yolo_pose(rgb, part, threshold)
        if result is None and part in ("left_foot", "right_foot"):
            tried.append("NudeNet v3.4")
            result = _try_nudenet(rgb, part, threshold)

    if result is None:
        detectors = ", ".join(tried)
        raise gr.Error(
            f"Could not isolate {part.replace('_', ' ')} using {detectors}. "
            "Check that the detector is available and the part is clearly visible."
        )

    mask, box, source = result
    if refine_with_sam3:
        mask, box, source = _refine_with_sam3(rgb, mask, box, part, source, threshold)
    return mask, box, source
