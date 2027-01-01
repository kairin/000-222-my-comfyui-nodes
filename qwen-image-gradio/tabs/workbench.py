"""Prep & Mask Workbench tab: crop, auto-frame faces, pad aspect ratios, paint or auto-mask
with SAM 3, preview exact model input, and check Qwen / Ideogram compatibility before generating.

Built to the tab contract in tabs/README.md. All PIL helpers are CPU-only and unit-testable
without GPU or Gradio request state.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable

import gradio as gr
import ui_style as ui
from PIL import Image, ImageChops, ImageFilter, ImageOps

from tabs import lora_inputs, photo_tray
from tabs.common import path_of

TAB_ID = "workbench"
TAB_LABEL = "Prep & Mask"
TAKES_IMAGE = True
LIST_INPUT = False

RATIOS = ("Original", "1:1", "3:4", "4:3", "2:3", "3:2", "9:16", "16:9")
PREVIEW_MODES = ("magenta_overlay", "red_outline", "mask_only")
HAAR_FILE = "haarcascade_frontalface_default.xml"
DETECT_EDGE = 1280
IDEOG_MIN_SIDE = 256
IDEOG_MAX_SIDE = 4096
IDEOG_MAX_RATIO = 6.0


def load_upright(item) -> Image.Image:
    """Load an image from a Gradio value or path, apply EXIF orientation, and convert to RGB."""
    if isinstance(item, Image.Image):
        return ImageOps.exif_transpose(item).convert("RGB")
    path = path_of(item)
    if not path:
        raise gr.Error("Load a source image first.")
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def crop_normalized(
    img: Image.Image,
    left_pct: float,
    top_pct: float,
    right_pct: float,
    bottom_pct: float,
) -> Image.Image:
    """Crop ``img`` using percentage coordinates in ``[0, 100]``, ensuring at least 1×1 px."""
    left_p = float(left_pct)
    top_p = float(top_pct)
    right_p = float(right_pct)
    bottom_p = float(bottom_pct)
    if not (0.0 <= left_p < right_p <= 100.0):
        raise gr.Error("Horizontal crop bounds must satisfy 0 <= Left < Right <= 100.")
    if not (0.0 <= top_p < bottom_p <= 100.0):
        raise gr.Error("Vertical crop bounds must satisfy 0 <= Top < Bottom <= 100.")
    rgb = img.convert("RGB")
    w, h = rgb.size
    x0 = round(w * left_p / 100.0)
    y0 = round(h * top_p / 100.0)
    x1 = round(w * right_p / 100.0)
    y1 = round(h * bottom_p / 100.0)
    x0 = max(0, min(x0, w - 1))
    y0 = max(0, min(y0, h - 1))
    x1 = max(x0 + 1, min(x1, w))
    y1 = max(y0 + 1, min(y1, h))
    return rgb.crop((x0, y0, x1, y1))


def _detect_faces_cv2(img: Image.Image) -> list[tuple[int, int, int, int]]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise gr.Error(
            "OpenCV (opencv-python<5) is required for automatic face detection."
        ) from exc
    folder = getattr(getattr(cv2, "data", None), "haarcascades", "")
    cascade_path = os.path.join(folder, HAAR_FILE)
    if not hasattr(cv2, "CascadeClassifier") or not os.path.exists(cascade_path):
        raise gr.Error(
            f"This OpenCV build ({getattr(cv2, '__version__', 'unknown')}) does not include "
            f"{HAAR_FILE}. Install opencv-python<5 or crop manually."
        )
    clf = cv2.CascadeClassifier(cascade_path)
    if clf.empty():
        raise gr.Error("Could not load OpenCV's frontal face Haar cascade.")
    gray = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    scale = min(1.0, DETECT_EDGE / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    min_dim = max(24, int(min(gray.shape) * 0.04))
    found = clf.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_dim, min_dim)
    )
    if len(found) == 0:
        return []
    return [tuple(round(v / scale) for v in box) for box in found]


def auto_crop_face(
    img: Image.Image,
    *,
    margin: float = 0.45,
    min_side: int = 256,
    detector: Callable[[Image.Image], list[tuple[int, int, int, int]]] | None = None,
) -> tuple[Image.Image, str]:
    """Crop tightly around the largest detected face with padding and upscale to ``min_side``.

    Args:
        img: Source PIL image.
        margin: Fractional margin added on each side of the square face box.
        min_side: Minimum output width/height in pixels (default 256 for Ideogram).
        detector: Optional callable returning ``[(x, y, w, h), ...]`` boxes.

    Returns:
        ``(cropped_rgb_image, summary_text)``.
    """
    if margin < 0:
        raise gr.Error("Face crop margin must be 0 or larger.")
    rgb = img.convert("RGB")
    boxes = list(detector(rgb)) if detector is not None else _detect_faces_cv2(rgb)
    if not boxes:
        raise gr.Error(
            "No face detected. Try cropping manually or lowering framing distance."
        )
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    cx = x + w / 2.0
    cy = y + h / 2.0
    half = max(w, h) * (1.0 + 2.0 * margin) / 2.0
    x0 = max(0, round(cx - half))
    y0 = max(0, round(cy - half))
    x1 = min(rgb.width, round(cx + half))
    y1 = min(rgb.height, round(cy + half))
    if x1 <= x0 or y1 <= y0:
        raise gr.Error("Detected face box is outside the image bounds.")
    crop = rgb.crop((x0, y0, x1, y1))
    orig_cw, orig_ch = crop.size
    upscaled = False
    if min_side > 0 and min(crop.size) < min_side:
        scale = min_side / min(crop.size)
        new_w = max(min_side, math.ceil(crop.width * scale))
        new_h = max(min_side, math.ceil(crop.height * scale))
        crop = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
        upscaled = True
    note = f"Face cropped from {len(boxes)} detected · {orig_cw}×{orig_ch}" + (
        f" → upscaled to {crop.width}×{crop.height}" if upscaled else ""
    )
    return crop, note


def _parse_ratio(ratio_label: str, size: tuple[int, int]) -> tuple[float, float]:
    if not ratio_label or ratio_label == "Original":
        return float(size[0]), float(size[1])
    if ratio_label not in RATIOS or ":" not in ratio_label:
        raise gr.Error(
            f"Unsupported aspect ratio {ratio_label!r}. Choose one of: {', '.join(RATIOS)}."
        )
    num_s, den_s = ratio_label.split(":", 1)
    return float(num_s), float(den_s)


def _snap_dim(value: float, multiple_of: int, floor: int) -> int:
    if multiple_of > 1:
        snapped = round(value / multiple_of) * multiple_of
        if snapped < floor:
            snapped = math.ceil(floor / multiple_of) * multiple_of
        return max(multiple_of, snapped)
    return max(floor, round(value))


def aspect_pad_or_fit(
    img: Image.Image,
    ratio_label: str,
    *,
    mode: str = "pad",
    fill: str = "#808080",
    min_side: int = 256,
    multiple_of: int = 32,
) -> Image.Image:
    """Pad or center-crop ``img`` to ``ratio_label``, enforce ``min_side``, and snap dims."""
    if mode not in ("pad", "crop"):
        raise gr.Error("Aspect mode must be 'pad' or 'crop'.")
    rgb = img.convert("RGB")
    rw, rh = _parse_ratio(ratio_label, rgb.size)
    target_ratio = rw / rh
    w, h = rgb.size
    cur_ratio = w / h

    if mode == "pad":
        if cur_ratio < target_ratio:
            canvas_w = max(w, round(h * target_ratio))
            canvas_h = h
        else:
            canvas_w = w
            canvas_h = max(h, round(w / target_ratio))
        canvas = Image.new("RGB", (canvas_w, canvas_h), fill)
        canvas.paste(rgb, ((canvas_w - w) // 2, (canvas_h - h) // 2))
        out = canvas
    else:
        if cur_ratio > target_ratio:
            crop_w = max(1, min(w, round(h * target_ratio)))
            left = (w - crop_w) // 2
            out = rgb.crop((left, 0, left + crop_w, h))
        elif cur_ratio < target_ratio:
            crop_h = max(1, min(h, round(w / target_ratio)))
            top = (h - crop_h) // 2
            out = rgb.crop((0, top, w, top + crop_h))
        else:
            out = rgb.copy()

    ow, oh = out.size
    if min_side > 0 and min(ow, oh) < min_side:
        scale = min_side / min(ow, oh)
        ow_f = max(float(min_side), ow * scale)
        oh_f = max(float(min_side), oh * scale)
        target_w = _snap_dim(ow_f, multiple_of, min_side)
        target_h = _snap_dim(oh_f, multiple_of, min_side)
        if mode == "pad":
            # Resize up first, then pad any tiny rounding delta without losing pixels.
            scaled_w = max(1, round(ow * scale))
            scaled_h = max(1, round(oh * scale))
            resized = out.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
            final_w = max(target_w, scaled_w)
            final_h = max(target_h, scaled_h)
            if multiple_of > 1:
                final_w = math.ceil(final_w / multiple_of) * multiple_of
                final_h = math.ceil(final_h / multiple_of) * multiple_of
            padded = Image.new("RGB", (final_w, final_h), fill)
            padded.paste(
                resized, ((final_w - scaled_w) // 2, (final_h - scaled_h) // 2)
            )
            return padded
        return out.resize((target_w, target_h), Image.Resampling.LANCZOS)

    if multiple_of > 1:
        if mode == "pad":
            final_w = max(
                math.ceil(ow / multiple_of) * multiple_of,
                math.ceil(min_side / multiple_of) * multiple_of
                if min_side > 0
                else multiple_of,
            )
            final_h = max(
                math.ceil(oh / multiple_of) * multiple_of,
                math.ceil(min_side / multiple_of) * multiple_of
                if min_side > 0
                else multiple_of,
            )
            if (final_w, final_h) != out.size:
                padded = Image.new("RGB", (final_w, final_h), fill)
                padded.paste(out, ((final_w - ow) // 2, (final_h - oh) // 2))
                return padded
        else:
            target_w = _snap_dim(float(ow), multiple_of, max(1, min_side))
            target_h = _snap_dim(float(oh), multiple_of, max(1, min_side))
            if (target_w, target_h) != out.size:
                return out.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return out


def pad_borders(
    img: Image.Image,
    left: int,
    top: int,
    right: int,
    bottom: int,
    *,
    fill: str = "#808080",
) -> Image.Image:
    """Expand an image with solid borders after validating each side is in ``0..2048`` px."""
    sides = []
    for name, raw in (
        ("Left", left),
        ("Top", top),
        ("Right", right),
        ("Bottom", bottom),
    ):
        try:
            val = int(raw if raw is not None else 0)
        except (TypeError, ValueError) as exc:
            raise gr.Error(
                f"{name} border must be a whole number between 0 and 2048."
            ) from exc
        if not 0 <= val <= 2048:
            raise gr.Error(
                f"{name} border must be between 0 and 2048 pixels (got {val})."
            )
        sides.append(val)
    return ImageOps.expand(img.convert("RGB"), tuple(sides), fill=fill)


def process_mask(
    mask_img: Image.Image,
    *,
    invert: bool = False,
    dilate_px: int = 0,
    target_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Normalize a mask to binary mode ``"L"`` with optional resize, dilate/erode, and invert."""
    if mask_img is None:
        raise gr.Error("Provide a mask image first.")
    out = mask_img.convert("L")
    if target_size is not None and out.size != tuple(target_size):
        out = out.resize(tuple(target_size), Image.Resampling.NEAREST)
    out = out.point(lambda p: 255 if p > 127 else 0)
    delta = int(dilate_px or 0)
    if delta != 0:
        kernel = 2 * abs(delta) + 1
        flt = (
            ImageFilter.MaxFilter(kernel)
            if delta > 0
            else ImageFilter.MinFilter(kernel)
        )
        out = out.filter(flt)
    if invert:
        out = ImageOps.invert(out)
    return out


def preview_model_input(
    base_img: Image.Image,
    mask_img: Image.Image | None,
    preview_mode: str = "magenta_overlay",
) -> Image.Image:
    """Render the exact image Qwen/edit pipelines see for the active mask."""
    if preview_mode not in PREVIEW_MODES:
        raise gr.Error(
            f"Unknown preview mode {preview_mode!r}. Choose one of: {', '.join(PREVIEW_MODES)}."
        )
    base = base_img.convert("RGB")
    if mask_img is None:
        if preview_mode == "mask_only":
            return Image.new("RGB", base.size, "black")
        return base.copy()
    area = process_mask(mask_img, target_size=base.size)
    if preview_mode == "mask_only":
        return area.convert("RGB")
    if preview_mode == "magenta_overlay":
        tinted = Image.blend(base, Image.new("RGB", base.size, "#ff00ff"), 0.3)
        return Image.composite(tinted, base, area)
    outline = ImageChops.subtract(area, area.filter(ImageFilter.MinFilter(7)))
    return Image.composite(Image.new("RGB", base.size, "red"), base, outline)


def compatibility_status(
    img: Image.Image | None,
    mask_img: Image.Image | None = None,
) -> str:
    """Report dimensions, aspect ratio, Qwen ``% 32`` check, Ideogram checks, and mask coverage."""
    if img is None:
        return "Load an image to check Qwen & Ideogram compatibility."
    w, h = img.size
    ratio = max(w, h) / max(1, min(w, h))
    ratio_str = f"{w / h:.2f}:1" if w >= h else f"1:{h / w:.2f}"
    parts = [f"{w}×{h} ({ratio_str})"]

    if w % 32 == 0 and h % 32 == 0:
        parts.append("Qwen: OK (×32)")
    else:
        parts.append("Qwen: not ×32 (pad aspect or set size to 0×0 Auto)")

    ideo_issues = []
    if min(w, h) < IDEOG_MIN_SIDE:
        ideo_issues.append(f"< {IDEOG_MIN_SIDE} px")
    if max(w, h) > IDEOG_MAX_SIDE:
        ideo_issues.append(f"> {IDEOG_MAX_SIDE} px")
    if ratio > IDEOG_MAX_RATIO:
        ideo_issues.append("> 6:1 ratio")
    if ideo_issues:
        parts.append(f"Ideogram: warn ({', '.join(ideo_issues)})")
    else:
        parts.append("Ideogram: OK")

    if mask_img is not None:
        area = process_mask(mask_img, target_size=(w, h))
        hist = area.histogram()
        white = hist[255] if len(hist) > 255 else 0
        total = max(1, w * h)
        pct = 100.0 * white / total
        parts.append(f"Mask: {pct:.1f}% selected")
    return " | ".join(parts)


def run_sam3_automask(
    img: Image.Image,
    prompt_text: str,
    threshold: float = 0.5,
) -> tuple[Image.Image, str]:
    """Generate a binary ``"L"`` mask from a text prompt using ``tabs.sam3_model``."""
    if img is None:
        raise gr.Error("Load an image before running SAM 3 auto-mask.")
    cleaned = " ".join((prompt_text or "").split())
    if not cleaned:
        raise gr.Error(
            'Enter what to mask (for example "person", "face", or "red jacket").'
        )
    try:
        from tabs import sam3_model as sam3
    except ImportError as exc:
        raise gr.Error(
            "SAM 3 is not available in this environment (missing sam3_model dependencies)."
        ) from exc
    phrases = sam3.parse_phrases(cleaned, 6)
    checked_threshold = sam3.check_threshold(threshold, "detection threshold")
    rgb = img.convert("RGB")
    try:
        sam3.load()
        sam3.check_lengths(phrases)
        _, found, note = sam3.segment_image(rgb, phrases, checked_threshold, 0.5, True)
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"SAM 3 auto-mask failed: {exc}") from exc
    raw_mask = sam3.mask_image(found.labels)
    mask = process_mask(raw_mask, target_size=rgb.size)
    matches = len(found.scores)
    summary = f"SAM 3 | {matches} match{'es' if matches != 1 else ''} for {cleaned} | {found.seconds:.1f}s"
    if note:
        summary = f"{summary} | {note}"
    return mask, summary


def _state_dict(
    source=None,
    prepared=None,
    mask=None,
    crop_record=None,
    crop_source=None,
) -> dict:
    return {
        "source": source,
        "prepared": prepared,
        "mask": mask,
        "crop_record": crop_record,
        "crop_source": crop_source,
    }


def _active_base_path(state: dict | None) -> str | None:
    st = state or {}
    return st.get("prepared") or st.get("source")


def _active_mask_path(state: dict | None) -> str | None:
    return (state or {}).get("mask")


def _load_image_from_path(path: str | None) -> Image.Image | None:
    if not path:
        return None
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def _load_mask_from_path(path: str | None) -> Image.Image | None:
    if not path:
        return None
    with Image.open(path) as opened:
        return opened.convert("L")


def _commit_prepared(
    prepared_img: Image.Image,
    state: dict | None,
    *,
    mask_img: Image.Image | None = None,
    keep_mask: bool = True,
    note: str = "",
):
    st = dict(state or _state_dict())
    prep_path = photo_tray.save_staged_png(prepared_img, prefix="wb_prep")
    st["prepared"] = prep_path
    active_mask = None
    if mask_img is not None:
        mask_bin = process_mask(mask_img, target_size=prepared_img.size)
        mask_path = photo_tray.save_staged_png(mask_bin, prefix="mask_wb")
        st["mask"] = mask_path
        active_mask = mask_bin
    elif keep_mask and st.get("mask"):
        existing = _load_mask_from_path(st["mask"])
        if existing is not None:
            active_mask = process_mask(existing, target_size=prepared_img.size)
            st["mask"] = photo_tray.save_staged_png(active_mask, prefix="mask_wb")
    else:
        st["mask"] = None
    compat = compatibility_status(prepared_img, active_mask)
    if note:
        compat = f"{note} | {compat}"
    return prep_path, st["mask"], compat, st


def _on_source_change(source_item, state: dict | None):
    if not source_item:
        return None, None, compatibility_status(None), _state_dict()
    rgb = load_upright(source_item)
    src_path = photo_tray.save_staged_png(rgb, prefix="wb_src")
    st = _state_dict(source=src_path, prepared=src_path, mask=None)
    return src_path, None, compatibility_status(rgb, None), st


def _on_apply_crop(left_p, top_p, right_p, bottom_p, state):
    base = load_upright(_active_base_path(state))
    cropped = crop_normalized(base, left_p, top_p, right_p, bottom_p)
    return _commit_prepared(cropped, state, keep_mask=False, note="Cropped")


def _on_auto_face(state):
    base = load_upright(_active_base_path(state))
    cropped, note = auto_crop_face(base)
    return _commit_prepared(cropped, state, keep_mask=False, note=note)


def _on_apply_aspect(ratio_label, mode, state):
    base = load_upright(_active_base_path(state))
    fitted = aspect_pad_or_fit(base, ratio_label, mode=mode)
    return _commit_prepared(
        fitted, state, keep_mask=False, note=f"Aspect {ratio_label} ({mode})"
    )


def _on_apply_borders(left, top, right, bottom, state):
    base = load_upright(_active_base_path(state))
    padded = pad_borders(base, left, top, right, bottom)
    return _commit_prepared(padded, state, keep_mask=False, note="Gray borders added")


def _on_load_editor(state):
    base = load_upright(_active_base_path(state))
    return base.convert("RGBA")


def _on_apply_paint(editor, state):
    base = load_upright(_active_base_path(state))
    painted = lora_inputs.painted_mask(editor)
    if painted is None:
        raise gr.Error("Brush over the target area on the mask canvas first.")
    mask_bin = process_mask(painted, target_size=base.size)
    return _commit_prepared(
        base, state, mask_img=mask_bin, keep_mask=True, note="Painted mask applied"
    )


def _on_invert_mask(state):
    base = load_upright(_active_base_path(state))
    mask_path = _active_mask_path(state)
    if not mask_path:
        raise gr.Error("Create or paint a mask before inverting.")
    inverted = process_mask(
        _load_mask_from_path(mask_path), invert=True, target_size=base.size
    )
    return _commit_prepared(
        base, state, mask_img=inverted, keep_mask=True, note="Mask inverted"
    )


def _on_refine_mask(dilate_px, state):
    base = load_upright(_active_base_path(state))
    mask_path = _active_mask_path(state)
    if not mask_path:
        raise gr.Error("Create or paint a mask before refining.")
    refined = process_mask(
        _load_mask_from_path(mask_path),
        dilate_px=int(dilate_px or 0),
        target_size=base.size,
    )
    return _commit_prepared(
        base,
        state,
        mask_img=refined,
        keep_mask=True,
        note=f"Mask refined ({int(dilate_px or 0):+d} px)",
    )


def _on_clear_mask(state):
    st = dict(state or _state_dict())
    st["mask"] = None
    base = _load_image_from_path(_active_base_path(st))
    return None, compatibility_status(base, None), st


def _on_update_preview(preview_mode, state):
    base = load_upright(_active_base_path(state))
    mask_path = _active_mask_path(state)
    mask_img = _load_mask_from_path(mask_path) if mask_path else None
    preview = preview_model_input(base, mask_img, preview_mode=preview_mode)
    base_path = _active_base_path(state)
    preview_path = photo_tray.save_staged_png(preview, prefix="wb_prev")
    return base_path, preview_path


def workbench_sam3_mask(
    source_image: str | None,
    prompt_text: str,
    threshold: float = 0.5,
    state: dict | None = None,
) -> tuple[str, str, str, dict]:
    """Generate a white-on-black mask for the active workbench image with Meta's SAM 3.

    Args:
        source_image: Source image filepath (used when no prepared image is active yet).
        prompt_text: Short noun phrase describing what to mask (for example "person").
        threshold: Detection threshold between 0 and 1 (default 0.5).
        state: Workbench state dict maintained by the UI.

    Returns:
        ``(prepared_image_path, mask_image_path, status_line, updated_state)``.
    """
    base_ref = _active_base_path(state) or source_image
    base = load_upright(base_ref)
    mask_img, summary = run_sam3_automask(base, prompt_text, threshold=threshold)
    st = dict(state or _state_dict())
    if not st.get("source"):
        st["source"] = photo_tray.save_staged_png(base, prefix="wb_src")
    return _commit_prepared(base, st, mask_img=mask_img, keep_mask=True, note=summary)


_FALLBACK_BODY_PART_CHOICES = [
    ("Left hand", "left_hand"),
    ("Right hand", "right_hand"),
    ("Face", "face"),
]
_FALLBACK_GNM_REGIONS = (
    "face_oval",
    "eyes",
    "eyebrows",
    "nose",
    "lips_mouth",
    "teeth_intraoral",
)


def _body_part_choices() -> list[tuple[str, str]]:
    try:
        from tabs import body_parts

        return list(body_parts.BODY_PART_CHOICES)
    except ImportError:
        return list(_FALLBACK_BODY_PART_CHOICES)


def _gnm_region_choices() -> tuple[str, ...]:
    try:
        from tabs import gnm_adapter

        return tuple(gnm_adapter.GNM_REGIONS)
    except ImportError:
        return _FALLBACK_GNM_REGIONS


def _on_isolate_body_part(part, use_sam3, state):
    base = load_upright(_active_base_path(state))
    try:
        from tabs import body_parts
    except ImportError as exc:
        raise gr.Error(
            "Body parts module (tabs.body_parts) is not available in this environment."
        ) from exc
    mask_img, box, summary = body_parts.isolate_body_part(
        base, part, refine_with_sam3=bool(use_sam3)
    )
    note = summary or f"Body part isolated: {part} {box}"
    return _commit_prepared(base, state, mask_img=mask_img, keep_mask=True, note=note)


def _on_gnm_region_mask(region, state):
    base = load_upright(_active_base_path(state))
    try:
        from tabs import gnm_adapter
    except ImportError as exc:
        raise gr.Error(
            "GNM 729-pt region mask module (tabs.gnm_adapter) is not available in this environment."
        ) from exc
    mask_img, box, summary = gnm_adapter.run_gnm_region_mask(base, region=region)
    note = summary or f"GNM region mask: {region} {box}"
    return _commit_prepared(base, state, mask_img=mask_img, keep_mask=True, note=note)


def _on_crop_for_refine(margin_ratio, part_label, state):
    base_path = _active_base_path(state)
    base = load_upright(base_path)
    mask_path = _active_mask_path(state)
    if not mask_path:
        raise gr.Error("Create or paint a mask before cropping for refinement.")
    mask_img = _load_mask_from_path(mask_path)
    if mask_img is None:
        raise gr.Error("Create or paint a mask before cropping for refinement.")
    try:
        from tabs import crop_stitch
    except ImportError as exc:
        raise gr.Error(
            "Crop & Stitch module (tabs.crop_stitch) is not available in this environment."
        ) from exc
    margin = float(margin_ratio if margin_ratio is not None else 0.25)
    label = str(part_label or "").strip()
    crop_img, crop_mask, record = crop_stitch.crop_for_refinement(
        base,
        mask=mask_img,
        margin_ratio=margin,
        part_label=label,
    )
    st = dict(state or _state_dict())
    st["crop_source"] = base_path
    rec_dict = record.to_dict() if hasattr(record, "to_dict") else dict(record)
    st["crop_record"] = rec_dict
    box_info = rec_dict.get("box") or rec_dict.get("crop_box") or ""
    if not box_info and all(k in rec_dict for k in ("x0", "y0", "x1", "y1")):
        box_info = (rec_dict["x0"], rec_dict["y0"], rec_dict["x1"], rec_dict["y1"])
    model_size = f"{crop_img.width}×{crop_img.height}"
    note = (
        f"Cropped for refine ({box_info} → {model_size})"
        if box_info
        else f"Cropped for refine ({model_size})"
    )
    if label:
        note = f"{label}: {note}"
    return _commit_prepared(
        crop_img,
        st,
        mask_img=crop_mask,
        keep_mask=False,
        note=note,
    )


def _on_stitch_refined(refined_item, feather_px, color_match, blend_mode, state):
    st = dict(state or _state_dict())
    crop_source = st.get("crop_source")
    crop_record = st.get("crop_record")
    if not crop_source or not crop_record:
        raise gr.Error(
            "Run 'Crop for refinement' first so stitch geometry is recorded."
        )
    if not refined_item:
        raise gr.Error("Load a refined patch image to stitch back.")
    try:
        from tabs import crop_stitch
    except ImportError as exc:
        raise gr.Error(
            "Crop & Stitch module (tabs.crop_stitch) is not available in this environment."
        ) from exc
    original = load_upright(crop_source)
    refined = load_upright(refined_item)
    mask_path = _active_mask_path(st)
    mask_img = _load_mask_from_path(mask_path) if mask_path else None
    record_arg = (
        crop_stitch.CropRecord.from_dict(crop_record)
        if isinstance(crop_record, dict)
        and hasattr(crop_stitch, "CropRecord")
        and hasattr(crop_stitch.CropRecord, "from_dict")
        else crop_record
    )
    feather = int(feather_px if feather_px is not None else 12)
    mode = blend_mode or "feather"
    stitched = crop_stitch.stitch_refined(
        original,
        refined,
        record_arg,
        mask=mask_img,
        feather_px=feather,
        color_match=bool(color_match),
        blend_mode=mode,
    )
    prep_path = photo_tray.save_staged_png(stitched, prefix="wb_prep")
    st["prepared"] = prep_path
    # Preserve crop_source, crop_record, and crop-sized mask so multiple refined candidates can be tested.
    st["crop_source"] = crop_source
    st["crop_record"] = crop_record
    note = (
        f"Stitched refined patch ({mode}, feather {feather} px"
        f"{', color-match' if color_match else ''})"
    )
    compat = f"{note} | {compatibility_status(stitched, None)}"
    return prep_path, st.get("mask"), compat, st


def _load_reconstruction():
    from tabs import reconstruction

    return reconstruction


def _on_upscale_crop(scale_val, backend_val, creativity_val, state):
    recon = _load_reconstruction()
    st = dict(state or _state_dict())
    base = load_upright(_active_base_path(st))
    upscaled, meta = recon.upscale_crop(
        base,
        scale=int(scale_val or 4),
        backend=str(backend_val or "lanczos_cpu"),
        creativity=int(creativity_val if creativity_val is not None else 1),
    )
    note = (
        f"Upscaled {meta['scale']}× via {meta['backend']} "
        f"({meta['orig_size'][0]}×{meta['orig_size'][1]} → "
        f"{meta['out_size'][0]}×{meta['out_size'][1]}) · non-passport only"
    )
    return _commit_prepared(upscaled, st, keep_mask=False, note=note)


def _on_export_kandinsky_json(scale_val, creativity_val, state):
    import json

    recon = _load_reconstruction()
    st = dict(state or _state_dict())
    active = _active_base_path(st)
    filename = os.path.basename(active) if active else "resident_crop.png"
    prompt = recon.build_kandinsky_upscale_prompt(
        filename,
        scale=int(scale_val or 4),
        creativity=int(creativity_val if creativity_val is not None else 1),
    )
    return json.dumps(prompt, indent=2)


def _on_donor_patch(
    donor_item,
    scale_val,
    off_x,
    off_y,
    rot_deg,
    flip_h,
    color_match,
    feather_px,
    state,
):
    recon = _load_reconstruction()
    st = dict(state or _state_dict())
    base = load_upright(_active_base_path(st))
    if not donor_item:
        raise gr.Error("Upload a donor photo patch first.")
    donor = load_upright(donor_item)
    mask_path = _active_mask_path(st)
    if not mask_path:
        raise gr.Error("Create or paint a replacement mask first.")
    mask_img = _load_mask_from_path(mask_path)
    patched, meta = recon.apply_donor_patch(
        base,
        donor,
        mask_img,
        scale=float(scale_val if scale_val is not None else 1.0),
        offset_x_pct=float(off_x or 0.0),
        offset_y_pct=float(off_y or 0.0),
        rotate_deg=float(rot_deg or 0.0),
        flip_horizontal=bool(flip_h),
        feather_px=int(feather_px if feather_px is not None else 12),
        color_match=bool(color_match),
    )
    note = (
        f"Donor patch applied ({meta['mask_coverage_pct']:.1f}% mask) · "
        "non-passport only"
    )
    return _commit_prepared(patched, st, keep_mask=True, note=note)


def _on_symmetry_mirror(
    source_side, midline_pct, tilt_deg, feather_px, color_match, state
):
    recon = _load_reconstruction()
    st = dict(state or _state_dict())
    base = load_upright(_active_base_path(st))
    mask_path = _active_mask_path(st)
    if not mask_path:
        raise gr.Error("Create or paint a mask over the damaged/obstructed side first.")
    mask_img = _load_mask_from_path(mask_path)
    mirrored, meta = recon.apply_symmetry_mirror(
        base,
        mask_img,
        source_side=str(source_side or "left"),
        midline_x_pct=float(midline_pct if midline_pct is not None else 50.0),
        tilt_deg=float(tilt_deg or 0.0),
        feather_px=int(feather_px if feather_px is not None else 12),
        color_match=bool(color_match),
    )
    note = (
        f"Symmetry mirror {meta['source_side']} → opposite "
        f"({meta['mask_coverage_pct']:.1f}% mask) · non-passport only"
    )
    return _commit_prepared(mirrored, st, keep_mask=True, note=note)


def _on_mesh_guide(source_side, blend_val, state):
    from tabs import gnm_adapter

    st = dict(state or _state_dict())
    base = load_upright(_active_base_path(st))
    mask_path = _active_mask_path(st)
    mask_img = _load_mask_from_path(mask_path) if mask_path else None
    face_box = None
    try:
        boxes = _detect_faces_cv2(base)
        if boxes:
            face_box = max(boxes, key=lambda b: b[2] * b[3])
    except gr.Error:
        face_box = None
    normal_img, depth_img, meta = gnm_adapter.build_reconstruction_scaffold(
        base,
        mask=mask_img,
        face_box_xywh=face_box,
        source_side=str(source_side or "left"),
        blend=float(blend_val if blend_val is not None else 1.0),
    )
    normal_path = photo_tray.save_staged_png(normal_img, prefix="wb_mesh_norm")
    depth_path = photo_tray.save_staged_png(depth_img, prefix="wb_mesh_depth")
    status = (
        f"3D mesh guide ready ({meta['mode']}, {meta['vertex_count']} verts, "
        f"{meta['face_count']} faces, source={meta['source_side']}, "
        f"gnm_installed={meta['gnm_installed']}) · non-passport structural guide only"
    )
    return normal_path, depth_path, status


DETAILS = """
Prepare an image once before sending it to **Qwen** or **Ideogram**:

- **Crop & Face Frame**: drag normalized percentage bounds, auto-frame the largest detected face (padded and upscaled to at least 256 px for Ideogram), fit or pad common aspect ratios snapped to multiples of 32, or add solid gray outpaint borders (0–2048 px).
- **Paint Mask**: click *Load prepared image into mask canvas* explicitly so edits never wipe your strokes. Only brush opacity defines the mask.
- **SAM 3 Auto-Mask**: runs on GPU when `tabs.sam3_model` weights are installed.
- **Model Preview**: inspect the exact magenta overlay (Qwen selective swap), red inner outline (Qwen object removal), or raw binary mask before running a generator.
- **Body Parts & Crop-Stitch**: isolate hands/body regions (optionally refined with SAM 3), generate optional **GNM 729-pt** face-region masks (lips/mouth, eyes, nose, teeth), crop masked patches for focused refinement, and stitch refined candidates back at full resolution with feather or Poisson blending and color matching.
- **Reconstruct & Patch (non-passport only)**: 2×/4× upscale tiny background crops (CPU Lanczos or Kandinsky ImageSR 2.0 via ComfyUI + JSON export), patch obstructions from a donor photo strictly inside the mask, mirror the healthy side for unilateral trauma, or build a symmetrized 3D graph-mesh normal/depth structural guide (`google/GNM` or canonical fallback).
"""


def build(send_to=None) -> dict:
    """Build the Prep & Mask Workbench tab and return handles for cross-tab wiring."""
    ui.tool_header(
        "Prep & Mask",
        "Crop, auto-frame faces, pad aspect ratios, paint or auto-mask with SAM 3, and preview before generating.",
        chips=["EXIF-safe", "Ideogram & Qwen checks"],
        details=DETAILS,
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=7):
            source_in = gr.Image(
                label="Source image",
                type="filepath",
                height=200,
                image_mode="RGB",
            )
            with gr.Tabs():
                with gr.Tab("Crop & Face Frame"):
                    with gr.Row():
                        left_pct = gr.Slider(0, 99, value=0, step=1, label="Left %")
                        top_pct = gr.Slider(0, 99, value=0, step=1, label="Top %")
                        right_pct = gr.Slider(
                            1, 100, value=100, step=1, label="Right %"
                        )
                        bottom_pct = gr.Slider(
                            1, 100, value=100, step=1, label="Bottom %"
                        )
                    with gr.Row():
                        apply_crop_btn = gr.Button("Apply crop", variant="secondary")
                        auto_face_btn = gr.Button(
                            "Auto-crop face (min 256 px)", variant="secondary"
                        )
                    ui.note(
                        "Grabs the largest face — for family selfies with a foreground visitor, "
                        "crop the resident manually with Left/Top/Right/Bottom % first, then 4× upscale in Reconstruct & Patch."
                    )
                    ui.label("Aspect ratio (×32 aligned, min 256 px)")
                    with gr.Row(equal_height=True):
                        ratio_dd = gr.Dropdown(
                            choices=list(RATIOS),
                            value="Original",
                            label="Target ratio",
                            scale=2,
                        )
                        aspect_mode = gr.Radio(
                            choices=[("Pad", "pad"), ("Crop", "crop")],
                            value="pad",
                            label="Fit mode",
                            scale=2,
                        )
                        apply_aspect_btn = gr.Button(
                            "Apply aspect", variant="secondary", scale=1
                        )
                    ui.label("Outpaint borders (gray #808080, 0–2048 px)")
                    with gr.Row():
                        b_left = gr.Number(
                            value=0, label="Left", minimum=0, maximum=2048, precision=0
                        )
                        b_top = gr.Number(
                            value=0, label="Top", minimum=0, maximum=2048, precision=0
                        )
                        b_right = gr.Number(
                            value=0, label="Right", minimum=0, maximum=2048, precision=0
                        )
                        b_bottom = gr.Number(
                            value=0,
                            label="Bottom",
                            minimum=0,
                            maximum=2048,
                            precision=0,
                        )
                    apply_border_btn = gr.Button(
                        "Apply gray borders", variant="secondary"
                    )

                with gr.Tab("Paint Mask"):
                    load_editor_btn = gr.Button(
                        "Load prepared image into mask canvas", variant="secondary"
                    )
                    editor = gr.ImageEditor(
                        label="Paint over the target region",
                        type="pil",
                        image_mode="RGBA",
                        format="png",
                        height=480,
                        sources=[],
                        transforms=(),
                        layers=False,
                        brush=gr.Brush(colors=["#ff00ff"], color_mode="fixed"),
                    )
                    with gr.Row():
                        apply_paint_btn = gr.Button(
                            "Apply painted mask", variant="secondary"
                        )
                        invert_mask_btn = gr.Button("Invert mask", variant="secondary")
                        clear_mask_btn = gr.Button("Clear mask", variant="secondary")
                    with gr.Row(equal_height=True):
                        dilate_px = gr.Slider(
                            -32, 32, value=0, step=1, label="Expand/Shrink px", scale=3
                        )
                        refine_mask_btn = gr.Button(
                            "Refine mask", variant="secondary", scale=1
                        )

                with gr.Tab("SAM 3 Auto-Mask"):
                    sam_prompt = gr.Textbox(
                        label="What to mask",
                        placeholder="person, face, red jacket",
                    )
                    with gr.Accordion("Settings", open=False):
                        sam_threshold = gr.Slider(
                            0.05,
                            0.95,
                            value=0.5,
                            step=0.05,
                            label="Detection threshold",
                        )
                    sam_run_btn = ui.run_button("Generate SAM 3 mask")
                    ui.note("Runs on GPU when SAM 3 weights are available.")

                with gr.Tab("Model Preview"):
                    preview_mode = gr.Radio(
                        choices=[
                            ("Magenta overlay", "magenta_overlay"),
                            ("Red outline", "red_outline"),
                            ("Mask only", "mask_only"),
                        ],
                        value="magenta_overlay",
                        label="Preview mode",
                    )
                    preview_btn = gr.Button("Update preview", variant="secondary")
                    with gr.Row():
                        prev_original = gr.Image(
                            label="Original / prepared",
                            type="filepath",
                            height=240,
                            interactive=False,
                        )
                        prev_model = gr.Image(
                            label="Model input",
                            type="filepath",
                            height=240,
                            interactive=False,
                        )

                with gr.Tab("Body Parts & Crop-Stitch"):
                    bp_choices = _body_part_choices()
                    bp_values = [val for _, val in bp_choices]
                    bp_default = (
                        "left_hand"
                        if "left_hand" in bp_values
                        else (bp_values[0] if bp_values else None)
                    )
                    ui.label("Body part isolation")
                    with gr.Row():
                        bp_part = gr.Dropdown(
                            choices=bp_choices,
                            value=bp_default,
                            label="Body part",
                            scale=2,
                        )
                        bp_use_sam3 = gr.Checkbox(
                            value=False,
                            label="Refine with SAM 3 (GPU)",
                            scale=2,
                        )
                    bp_run_btn = gr.Button("Isolate body part", variant="secondary")

                    gnm_regions = _gnm_region_choices()
                    gnm_default = (
                        "lips_mouth"
                        if "lips_mouth" in gnm_regions
                        else (gnm_regions[0] if gnm_regions else None)
                    )
                    ui.label("GNM 729-pt face region mask")
                    with gr.Row():
                        gnm_region = gr.Dropdown(
                            choices=list(gnm_regions),
                            value=gnm_default,
                            label="Face region",
                            scale=2,
                        )
                        gnm_run_btn = gr.Button(
                            "Generate GNM region mask", variant="secondary", scale=1
                        )

                    ui.label("Crop masked patch for refinement")
                    with gr.Row():
                        cs_margin = gr.Slider(
                            0.05,
                            0.60,
                            value=0.25,
                            step=0.05,
                            label="Crop margin ratio",
                        )
                        cs_part_label = gr.Textbox(
                            label="Part label (optional)",
                            placeholder="left hand, lips, eye",
                        )
                    cs_crop_btn = gr.Button("Crop for refinement", variant="secondary")

                    ui.label("Stitch refined patch back")
                    refined_in = gr.Image(
                        label="Refined patch",
                        type="filepath",
                        height=180,
                        image_mode="RGB",
                    )
                    with gr.Row():
                        cs_feather = gr.Slider(
                            0, 48, value=12, step=1, label="Feather px"
                        )
                        cs_color_match = gr.Checkbox(
                            value=True, label="Color-match patch"
                        )
                    cs_blend_mode = gr.Radio(
                        choices=[
                            ("Feather", "feather"),
                            ("Poisson (OpenCV)", "poisson"),
                        ],
                        value="feather",
                        label="Blend mode",
                    )
                    cs_stitch_btn = gr.Button(
                        "Stitch refined back", variant="secondary"
                    )

                with gr.Tab("Reconstruct & Patch"):
                    ui.note(
                        "Non-passport portraits only (will / estate / care records). "
                        "Never use upscaled, patched, mirrored, or mesh-reconstructed faces "
                        "for official Singapore ICA passport photos."
                    )

                    ui.label("A · Enlarge tiny crop (2× / 4× Upscale — Kandinsky / CPU)")
                    with gr.Row():
                        rc_scale = gr.Radio(
                            choices=[("2×", 2), ("4×", 4)],
                            value=4,
                            label="Scale factor",
                            scale=1,
                        )
                        rc_backend = gr.Radio(
                            choices=[
                                ("CPU Lanczos (immediate)", "lanczos_cpu"),
                                ("Kandinsky ImageSR 2.0 (ComfyUI)", "kandinsky_comfy"),
                            ],
                            value="lanczos_cpu",
                            label="Upscale backend",
                            scale=2,
                        )
                    rc_creativity = gr.Slider(
                        0,
                        8,
                        value=1,
                        step=1,
                        label="Kandinsky creativity (0 = faithful)",
                    )
                    rc_upscale_btn = gr.Button(
                        "Upscale prepared crop", variant="secondary"
                    )
                    with gr.Accordion("Export Kandinsky 4× ComfyUI JSON", open=False):
                        rc_export_btn = gr.Button(
                            "Generate Kandinsky JSON", size="sm", variant="secondary"
                        )
                        rc_json_out = gr.Textbox(
                            label="Kandinsky ImageSR 2.0 ComfyUI API prompt (JSON)",
                            lines=10,
                            interactive=False,
                        )

                    ui.label("B · Patch obstruction with donor photo")
                    rc_donor_in = gr.Image(
                        label="Donor patch image",
                        type="filepath",
                        height=160,
                        image_mode="RGB",
                    )
                    with gr.Row():
                        rc_donor_scale = gr.Slider(
                            0.3, 2.5, value=1.0, step=0.05, label="Donor scale"
                        )
                        rc_donor_rot = gr.Slider(
                            -45, 45, value=0, step=1, label="Rotate deg"
                        )
                    with gr.Row():
                        rc_donor_off_x = gr.Slider(
                            -50, 50, value=0, step=1, label="Offset X %"
                        )
                        rc_donor_off_y = gr.Slider(
                            -50, 50, value=0, step=1, label="Offset Y %"
                        )
                    with gr.Row():
                        rc_donor_flip = gr.Checkbox(
                            value=False, label="Flip horizontally"
                        )
                        rc_donor_cm = gr.Checkbox(
                            value=True, label="Color-match border"
                        )
                        rc_donor_feather = gr.Slider(
                            0, 48, value=12, step=1, label="Feather px"
                        )
                    rc_donor_btn = gr.Button(
                        "Apply donor patch inside mask", variant="secondary"
                    )

                    ui.label("C · Mirror healthy side (unilateral trauma / deformation)")
                    with gr.Row():
                        rc_sym_side = gr.Radio(
                            choices=[
                                ("Left → Right", "left"),
                                ("Right → Left", "right"),
                            ],
                            value="left",
                            label="Healthy side",
                        )
                        rc_sym_mid = gr.Slider(
                            20, 80, value=50, step=1, label="Midline X %"
                        )
                    with gr.Row():
                        rc_sym_tilt = gr.Slider(
                            -25, 25, value=0, step=1, label="Head tilt deg"
                        )
                        rc_sym_feather = gr.Slider(
                            0, 48, value=12, step=1, label="Feather px"
                        )
                        rc_sym_cm = gr.Checkbox(value=True, label="Color-match border")
                    rc_sym_btn = gr.Button(
                        "Mirror healthy side inside mask", variant="secondary"
                    )

                    ui.label("D · 3D Graph-Mesh Structural Guide (google/GNM / Canonical Fallback)")
                    with gr.Row():
                        rc_mesh_side = gr.Radio(
                            choices=[
                                ("Left → Right", "left"),
                                ("Right → Left", "right"),
                            ],
                            value="left",
                            label="Intact mesh side",
                        )
                        rc_mesh_blend = gr.Slider(
                            0.0, 1.0, value=1.0, step=0.05, label="Symmetry blend"
                        )
                    rc_mesh_btn = gr.Button(
                        "Generate 3D mesh guide (Normal + Depth)", variant="secondary"
                    )
                    with gr.Row():
                        rc_mesh_normal = gr.Image(
                            label="Normal map guide",
                            type="filepath",
                            height=200,
                            interactive=False,
                        )
                        rc_mesh_depth = gr.Image(
                            label="Depth map guide",
                            type="filepath",
                            height=200,
                            interactive=False,
                        )
                    rc_mesh_status = ui.note(
                        "Uses live google/GNM mesh vertices when available, otherwise a canonical 3D face mesh fallback."
                    )

        with gr.Column(scale=5):
            prepared_out = gr.Image(
                label="Prepared image",
                type="filepath",
                height=260,
                interactive=False,
            )
            mask_out = gr.Image(
                label="Active mask (white selects)",
                type="filepath",
                height=180,
                image_mode="L",
                interactive=False,
            )
            compat = ui.status("Load an image to check Qwen & Ideogram compatibility.")
            wb_state = gr.State(_state_dict())
            ui.label("Send prepared output")
            auto_match_size = gr.Checkbox(
                value=True,
                label="Set Qwen output to 0×0 (match image size)",
            )
            with gr.Row():
                send_qwen_scene_mask_btn = gr.Button(
                    "Send to Qwen (Scene + Mask)", size="sm", variant="secondary"
                )
                send_qwen_second_btn = gr.Button(
                    "Send to Qwen (Ref #2)", size="sm", variant="secondary"
                )
            with gr.Row():
                send_ideogram_base_btn = gr.Button(
                    "Send to Ideogram (Base Image 1)", size="sm", variant="secondary"
                )
                add_ideogram_ref_btn = gr.Button(
                    "Add to Ideogram Refs", size="sm", variant="secondary"
                )
                save_tray_btn = gr.Button(
                    "Save to Photo Tray", size="sm", variant="secondary"
                )
            wb_send = ui.send_row(send_to) if send_to else {}

    std_out = [prepared_out, mask_out, compat, wb_state]

    source_in.change(
        _on_source_change,
        inputs=[source_in, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    apply_crop_btn.click(
        _on_apply_crop,
        inputs=[left_pct, top_pct, right_pct, bottom_pct, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    auto_face_btn.click(
        _on_auto_face,
        inputs=[wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    apply_aspect_btn.click(
        _on_apply_aspect,
        inputs=[ratio_dd, aspect_mode, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    apply_border_btn.click(
        _on_apply_borders,
        inputs=[b_left, b_top, b_right, b_bottom, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    load_editor_btn.click(
        _on_load_editor,
        inputs=[wb_state],
        outputs=editor,
        api_visibility="private",
    )
    apply_paint_btn.click(
        _on_apply_paint,
        inputs=[editor, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    invert_mask_btn.click(
        _on_invert_mask,
        inputs=[wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    refine_mask_btn.click(
        _on_refine_mask,
        inputs=[dilate_px, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    clear_mask_btn.click(
        _on_clear_mask,
        inputs=[wb_state],
        outputs=[mask_out, compat, wb_state],
        api_visibility="private",
    )
    sam_run_btn.click(
        workbench_sam3_mask,
        inputs=[source_in, sam_prompt, sam_threshold, wb_state],
        outputs=std_out,
    )
    preview_btn.click(
        _on_update_preview,
        inputs=[preview_mode, wb_state],
        outputs=[prev_original, prev_model],
        api_visibility="private",
    )
    bp_run_btn.click(
        _on_isolate_body_part,
        inputs=[bp_part, bp_use_sam3, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    gnm_run_btn.click(
        _on_gnm_region_mask,
        inputs=[gnm_region, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    cs_crop_btn.click(
        _on_crop_for_refine,
        inputs=[cs_margin, cs_part_label, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    cs_stitch_btn.click(
        _on_stitch_refined,
        inputs=[refined_in, cs_feather, cs_color_match, cs_blend_mode, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    rc_upscale_btn.click(
        _on_upscale_crop,
        inputs=[rc_scale, rc_backend, rc_creativity, wb_state],
        outputs=std_out,
        api_visibility="private",
    )
    rc_export_btn.click(
        _on_export_kandinsky_json,
        inputs=[rc_scale, rc_creativity, wb_state],
        outputs=rc_json_out,
        api_visibility="private",
    )
    rc_donor_btn.click(
        _on_donor_patch,
        inputs=[
            rc_donor_in,
            rc_donor_scale,
            rc_donor_off_x,
            rc_donor_off_y,
            rc_donor_rot,
            rc_donor_flip,
            rc_donor_cm,
            rc_donor_feather,
            wb_state,
        ],
        outputs=std_out,
        api_visibility="private",
    )
    rc_sym_btn.click(
        _on_symmetry_mirror,
        inputs=[
            rc_sym_side,
            rc_sym_mid,
            rc_sym_tilt,
            rc_sym_feather,
            rc_sym_cm,
            wb_state,
        ],
        outputs=std_out,
        api_visibility="private",
    )
    rc_mesh_btn.click(
        _on_mesh_guide,
        inputs=[rc_mesh_side, rc_mesh_blend, wb_state],
        outputs=[rc_mesh_normal, rc_mesh_depth, rc_mesh_status],
        api_visibility="private",
    )

    return {
        "image_in": source_in,
        "image_out": prepared_out,
        "mask_out": mask_out,
        "send": wb_send,
        "wb_state": wb_state,
        "wb_actions": {
            "send_qwen_scene_mask": send_qwen_scene_mask_btn,
            "send_qwen_second": send_qwen_second_btn,
            "send_ideogram_base": send_ideogram_base_btn,
            "add_ideogram_ref": add_ideogram_ref_btn,
            "save_tray": save_tray_btn,
            "auto_match_qwen_size": auto_match_size,
        },
    }
