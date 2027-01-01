"""Crop-and-stitch helpers for local refinement passes in Vision Lab.

Not a tab (no TAB_ID). Cuts a padded, aspect-preserving, multiple-of-32 region
around a mask or bounding box, records the exact inverse mapping in a
JSON-serializable ``CropRecord``, and composites a refined patch back into the
original image with zero pixel drift outside ``crop_box``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import gradio as gr
from PIL import Image, ImageDraw, ImageFilter

try:
    import numpy as np
except ImportError:  # pragma: no cover - pure-PIL fallback still supported
    np = None  # type: ignore[assignment]


_PAD_RGB = (128, 128, 128)
_VALID_BLEND_MODES = ("feather", "poisson")


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer (got {value!r}).")
    return value


def _as_int_tuple(value: object, length: int, name: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must be a sequence of {length} integers.")
    return tuple(_as_int(v, f"{name}[{i}]") for i, v in enumerate(value))


def _round_up_multiple(value: int, multiple: int) -> int:
    if multiple <= 1:
        return value
    return ((value + multiple - 1) // multiple) * multiple


@dataclass
class CropRecord:
    """Exact geometry needed to unpad and stitch a refined crop back."""

    orig_size: tuple[int, int]
    crop_box: tuple[int, int, int, int]
    pad_ltrb: tuple[int, int, int, int]
    model_size: tuple[int, int]
    part_label: str = ""
    margin_ratio: float = 0.25

    def to_dict(self) -> dict:
        """Serialize to a JSON/Gradio-state-safe dictionary."""
        return {
            "orig_size": list(self.orig_size),
            "crop_box": list(self.crop_box),
            "pad_ltrb": list(self.pad_ltrb),
            "model_size": list(self.model_size),
            "part_label": str(self.part_label),
            "margin_ratio": float(self.margin_ratio),
        }

    @classmethod
    def from_dict(cls, data: dict) -> CropRecord:
        """Deserialize and validate a dictionary created by ``to_dict``."""
        if not isinstance(data, dict):
            raise TypeError("CropRecord data must be a dict.")
        required = ("orig_size", "crop_box", "pad_ltrb", "model_size")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(
                f"CropRecord missing required field(s): {', '.join(missing)}."
            )

        orig_w, orig_h = _as_int_tuple(data["orig_size"], 2, "orig_size")
        x0, y0, x1, y1 = _as_int_tuple(data["crop_box"], 4, "crop_box")
        pl, pt, pr, pb = _as_int_tuple(data["pad_ltrb"], 4, "pad_ltrb")
        model_w, model_h = _as_int_tuple(data["model_size"], 2, "model_size")

        if orig_w <= 0 or orig_h <= 0:
            raise ValueError(f"orig_size must be positive (got {(orig_w, orig_h)}).")
        if not (0 <= x0 < x1 <= orig_w and 0 <= y0 < y1 <= orig_h):
            raise ValueError(
                f"crop_box {(x0, y0, x1, y1)} out of bounds for orig_size {(orig_w, orig_h)}."
            )
        if model_w <= 0 or model_h <= 0:
            raise ValueError(f"model_size must be positive (got {(model_w, model_h)}).")
        if min(pl, pt, pr, pb) < 0:
            raise ValueError(
                f"pad_ltrb values must be non-negative (got {(pl, pt, pr, pb)})."
            )
        if pl + pr >= model_w or pt + pb >= model_h:
            raise ValueError(
                f"pad_ltrb {(pl, pt, pr, pb)} leaves no unpadded region in model_size {(model_w, model_h)}."
            )

        part_label = data.get("part_label", "")
        if not isinstance(part_label, str):
            raise TypeError(f"part_label must be a string (got {part_label!r}).")

        raw_margin = data.get("margin_ratio", 0.25)
        if isinstance(raw_margin, bool) or not isinstance(raw_margin, (int, float)):
            raise TypeError(f"margin_ratio must be a number (got {raw_margin!r}).")
        margin_ratio = float(raw_margin)
        if not math.isfinite(margin_ratio) or margin_ratio < 0.0:
            raise ValueError(
                f"margin_ratio must be finite and >= 0 (got {raw_margin!r})."
            )

        return cls(
            orig_size=(orig_w, orig_h),
            crop_box=(x0, y0, x1, y1),
            pad_ltrb=(pl, pt, pr, pb),
            model_size=(model_w, model_h),
            part_label=part_label,
            margin_ratio=margin_ratio,
        )


def _binarize_mask(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    gray = mask.convert("L")
    if gray.size != size:
        gray = gray.resize(size, Image.Resampling.NEAREST)
    return gray.point(lambda v: 255 if v > 127 else 0)


def _extract_tight_box(
    image_size: tuple[int, int],
    mask: Image.Image | None,
    box: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int]:
    w, h = image_size
    if box is not None:
        if len(box) != 4:
            raise gr.Error(f"Crop box must have 4 coordinates (got {box!r}).")
        x0, y0, x1, y1 = (round(float(v)) for v in box)
        x0 = max(0, min(w, x0))
        y0 = max(0, min(h, y0))
        x1 = max(0, min(w, x1))
        y1 = max(0, min(h, y1))
        if x1 <= x0 or y1 <= y0:
            raise gr.Error(
                f"Crop box {(x0, y0, x1, y1)} is empty or outside the {w}x{h} image."
            )
        return (x0, y0, x1, y1)

    if mask is not None:
        binary = _binarize_mask(mask, image_size)
        bbox = binary.getbbox()
        if bbox is None:
            raise gr.Error(
                "The mask is empty: paint or detect a region before cropping."
            )
        return bbox

    raise gr.Error("Provide either a mask or a crop box.")


def crop_for_refinement(
    image: Image.Image,
    mask: Image.Image | None = None,
    *,
    box: tuple[int, int, int, int] | None = None,
    margin_ratio: float = 0.25,
    min_side: int = 256,
    max_side: int = 1024,
    multiple_of: int = 32,
    part_label: str = "",
) -> tuple[Image.Image, Image.Image | None, CropRecord]:
    """Crop a region with context margin, preserve aspect ratio, and pad to a model grid.

    Returns ``(cropped_rgb, cropped_mask_or_none, crop_record)``.
    """
    if image is None or not isinstance(image, Image.Image):
        raise gr.Error("Add an image before cropping.")
    if not math.isfinite(float(margin_ratio)) or float(margin_ratio) < 0.0:
        raise gr.Error(f"margin_ratio must be finite and >= 0 (got {margin_ratio!r}).")
    min_side = int(min_side)
    max_side = int(max_side)
    multiple_of = int(multiple_of)
    if min_side < 1 or max_side < min_side:
        raise gr.Error(
            f"Invalid size bounds: min_side={min_side}, max_side={max_side}."
        )
    if multiple_of < 1:
        raise gr.Error(f"multiple_of must be >= 1 (got {multiple_of}).")

    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    binary_mask = _binarize_mask(mask, rgb.size) if mask is not None else None
    bx0, by0, bx1, by1 = _extract_tight_box(rgb.size, binary_mask, box)

    bw, bh = bx1 - bx0, by1 - by0
    pad = round(float(margin_ratio) * max(bw, bh))
    cx0 = max(0, bx0 - pad)
    cy0 = max(0, by0 - pad)
    cx1 = min(orig_w, bx1 + pad)
    cy1 = min(orig_h, by1 + pad)

    crop_img = rgb.crop((cx0, cy0, cx1, cy1))
    crop_mask = (
        binary_mask.crop((cx0, cy0, cx1, cy1)) if binary_mask is not None else None
    )
    cw, ch = crop_img.size

    if max(cw, ch) > max_side:
        scale = max_side / max(cw, ch)
    elif min(cw, ch) < min_side:
        scale = min(min_side / min(cw, ch), max_side / max(cw, ch))
    else:
        scale = 1.0

    scaled_w = max(1, min(max_side, round(cw * scale)))
    scaled_h = max(1, min(max_side, round(ch * scale)))
    if (scaled_w, scaled_h) != (cw, ch):
        crop_img = crop_img.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
        if crop_mask is not None:
            crop_mask = crop_mask.resize((scaled_w, scaled_h), Image.Resampling.NEAREST)

    model_w = _round_up_multiple(max(scaled_w, min_side), multiple_of)
    model_h = _round_up_multiple(max(scaled_h, min_side), multiple_of)

    pl = (model_w - scaled_w) // 2
    pr = model_w - scaled_w - pl
    pt = (model_h - scaled_h) // 2
    pb = model_h - scaled_h - pt

    canvas = Image.new("RGB", (model_w, model_h), _PAD_RGB)
    canvas.paste(crop_img, (pl, pt))

    mask_canvas: Image.Image | None = None
    if crop_mask is not None:
        mask_canvas = Image.new("L", (model_w, model_h), 0)
        mask_canvas.paste(crop_mask, (pl, pt))

    record = CropRecord(
        orig_size=(orig_w, orig_h),
        crop_box=(cx0, cy0, cx1, cy1),
        pad_ltrb=(pl, pt, pr, pb),
        model_size=(model_w, model_h),
        part_label=part_label,
        margin_ratio=float(margin_ratio),
    )
    return canvas, mask_canvas, record


def feather_mask(mask: Image.Image, radius_px: int = 12) -> Image.Image:
    """Normalize a mask to ``"L"`` and feather it with a zeroed 1-px outer border."""
    out = mask.convert("L").copy()
    radius = int(radius_px)
    if radius <= 0:
        return out
    w, h = out.size
    if w >= 3 and h >= 3:
        ImageDraw.Draw(out).rectangle((0, 0, w - 1, h - 1), outline=0, width=1)
    out = out.filter(ImageFilter.GaussianBlur(radius=float(radius)))
    if w >= 3 and h >= 3:
        ImageDraw.Draw(out).rectangle((0, 0, w - 1, h - 1), outline=0, width=1)
    return out


def _color_match_pil(
    orig_rgb: Image.Image, ref_rgb: Image.Image, mask_l: Image.Image, ring_px: int
) -> Image.Image:
    w, h = orig_rgb.size
    orig_px = list(orig_rgb.getdata())
    ref_px = list(ref_rgb.getdata())
    mask_px = list(mask_l.getdata())

    blur_r = max(1.0, float(ring_px) / 2.0)
    dilated_px = list(mask_l.filter(ImageFilter.GaussianBlur(radius=blur_r)).getdata())
    ring_idx = [i for i in range(w * h) if dilated_px[i] > 0 and mask_px[i] <= 127]
    if len(ring_idx) < 8:
        ring_idx = [i for i in range(w * h) if mask_px[i] <= 127]
    if not ring_idx:
        return ref_rgb.copy()

    n = float(len(ring_idx))
    o_mean = [0.0, 0.0, 0.0]
    r_mean = [0.0, 0.0, 0.0]
    for i in ring_idx:
        op = orig_px[i]
        rp = ref_px[i]
        o_mean[0] += op[0]
        o_mean[1] += op[1]
        o_mean[2] += op[2]
        r_mean[0] += rp[0]
        r_mean[1] += rp[1]
        r_mean[2] += rp[2]
    o_mean = [m / n for m in o_mean]
    r_mean = [m / n for m in r_mean]

    o_var = [0.0, 0.0, 0.0]
    r_var = [0.0, 0.0, 0.0]
    for i in ring_idx:
        op = orig_px[i]
        rp = ref_px[i]
        for c in range(3):
            od = op[c] - o_mean[c]
            rd = rp[c] - r_mean[c]
            o_var[c] += od * od
            r_var[c] += rd * rd

    scales = []
    for c in range(3):
        o_std = math.sqrt(o_var[c] / n)
        r_std = math.sqrt(r_var[c] / n)
        if r_std < 1e-4:
            scales.append(1.0)
        else:
            scales.append(max(0.5, min(2.0, o_std / r_std)))

    out_px = []
    for rp in ref_px:
        out_px.append(
            tuple(
                max(0, min(255, round((rp[c] - r_mean[c]) * scales[c] + o_mean[c])))
                for c in range(3)
            )
        )
    out = Image.new("RGB", (w, h))
    out.putdata(out_px)
    return out


def color_match_border(
    original_crop: Image.Image,
    refined_crop: Image.Image,
    mask: Image.Image,
    ring_px: int = 16,
) -> Image.Image:
    """Match per-channel RGB mean and std of ``refined_crop`` to ``original_crop`` on the unmasked ring."""
    orig_rgb = original_crop.convert("RGB")
    ref_rgb = refined_crop.convert("RGB")
    if ref_rgb.size != orig_rgb.size:
        ref_rgb = ref_rgb.resize(orig_rgb.size, Image.Resampling.LANCZOS)
    mask_l = mask.convert("L")
    if mask_l.size != orig_rgb.size:
        mask_l = mask_l.resize(orig_rgb.size, Image.Resampling.NEAREST)

    if np is None:
        return _color_match_pil(orig_rgb, ref_rgb, mask_l, ring_px)

    orig_arr = np.asarray(orig_rgb, dtype=np.float32)
    ref_arr = np.asarray(ref_rgb, dtype=np.float32)
    mask_bin = np.asarray(mask_l, dtype=np.uint8) > 127
    unmasked = ~mask_bin

    if ring_px > 0:
        blur_r = max(1.0, float(ring_px) / 2.0)
        dilated = (
            np.asarray(
                mask_l.filter(ImageFilter.GaussianBlur(radius=blur_r)), dtype=np.uint8
            )
            > 0
        )
        ring = dilated & unmasked
    else:
        ring = unmasked

    if int(ring.sum()) < 8:
        ring = unmasked
    if int(ring.sum()) == 0:
        return ref_rgb.copy()

    matched = ref_arr.copy()
    for ch in range(3):
        o_vals = orig_arr[:, :, ch][ring]
        r_vals = ref_arr[:, :, ch][ring]
        o_mean = float(o_vals.mean())
        r_mean = float(r_vals.mean())
        o_std = float(o_vals.std())
        r_std = float(r_vals.std())
        scale = 1.0 if r_std < 1e-4 else float(np.clip(o_std / r_std, 0.5, 2.0))
        matched[:, :, ch] = (ref_arr[:, :, ch] - r_mean) * scale + o_mean

    matched_u8 = np.clip(np.rint(matched), 0, 255).astype(np.uint8)
    return Image.fromarray(matched_u8, mode="RGB")


def _unpad_proportional(img: Image.Image, record: CropRecord) -> Image.Image:
    mw, mh = record.model_size
    iw, ih = img.size
    pl, pt, pr, pb = record.pad_ltrb
    sx = iw / mw
    sy = ih / mh
    ul = max(0, min(iw - 1, round(pl * sx)))
    ut = max(0, min(ih - 1, round(pt * sy)))
    ur = max(0, round(pr * sx))
    ub = max(0, round(pb * sy))
    ux1 = max(ul + 1, min(iw, iw - ur))
    uy1 = max(ut + 1, min(ih, ih - ub))
    return img.crop((ul, ut, ux1, uy1))


def _try_poisson_blend(
    orig_crop: Image.Image,
    patch: Image.Image,
    raw_mask: Image.Image,
) -> Image.Image | None:
    if np is None:
        return None
    try:
        import cv2
    except ImportError:
        return None

    w, h = orig_crop.size
    if w < 5 or h < 5:
        return None
    mask_u8 = (np.asarray(raw_mask.convert("L"), dtype=np.uint8) > 127).astype(
        np.uint8
    ) * 255
    mask_u8[0, :] = 0
    mask_u8[-1, :] = 0
    mask_u8[:, 0] = 0
    mask_u8[:, -1] = 0

    ys, xs = np.nonzero(mask_u8)
    if xs.size == 0 or ys.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    center = (max(1, min(w - 2, (x0 + x1) // 2)), max(1, min(h - 2, (y0 + y1) // 2)))

    src_bgr = np.asarray(patch.convert("RGB"), dtype=np.uint8)[:, :, ::-1]
    dst_bgr = np.asarray(orig_crop.convert("RGB"), dtype=np.uint8)[:, :, ::-1]
    try:
        cloned_bgr = cv2.seamlessClone(
            src_bgr, dst_bgr, mask_u8, center, cv2.NORMAL_CLONE
        )
    except Exception:  # noqa: BLE001 - fall back cleanly to feather blend
        return None
    return Image.fromarray(cloned_bgr[:, :, ::-1].copy(), mode="RGB")


def stitch_refined(
    original: Image.Image,
    refined: Image.Image,
    record: CropRecord | dict,
    *,
    mask: Image.Image | None = None,
    feather_px: int = 12,
    color_match: bool = True,
    blend_mode: str = "feather",
) -> Image.Image:
    """Composite a refined crop back into ``original`` strictly within ``record.crop_box``."""
    if original is None or not isinstance(original, Image.Image):
        raise gr.Error("Original image is required to stitch a refined crop.")
    if refined is None or not isinstance(refined, Image.Image):
        raise gr.Error("Refined crop image is required to stitch back.")
    if blend_mode not in _VALID_BLEND_MODES:
        raise gr.Error(
            f"Unsupported blend_mode {blend_mode!r}: choose one of {_VALID_BLEND_MODES}."
        )

    if isinstance(record, dict):
        try:
            rec = CropRecord.from_dict(record)
        except (ValueError, TypeError) as err:
            raise gr.Error(str(err)) from err
    elif isinstance(record, CropRecord):
        rec = record
    else:
        raise gr.Error("Crop record must be a CropRecord or dict.")

    orig_mode = original.mode
    orig_alpha = original.getchannel("A") if orig_mode == "RGBA" else None
    orig_rgb = original.convert("RGB")
    if orig_rgb.size != rec.orig_size:
        raise gr.Error(
            f"Original image size {orig_rgb.size} does not match CropRecord.orig_size {rec.orig_size}."
        )

    x0, y0, x1, y1 = rec.crop_box
    crop_w, crop_h = x1 - x0, y1 - y0
    orig_crop = orig_rgb.crop(rec.crop_box)

    unpadded = _unpad_proportional(refined.convert("RGB"), rec)
    patch = unpadded.resize((crop_w, crop_h), Image.Resampling.LANCZOS)

    if mask is not None:
        mask_l = mask.convert("L")
        if mask_l.size == (crop_w, crop_h):
            raw_mask = mask_l
        elif mask_l.size == rec.orig_size:
            raw_mask = mask_l.crop(rec.crop_box)
        else:
            raw_mask = _unpad_proportional(mask_l, rec).resize(
                (crop_w, crop_h), Image.Resampling.BILINEAR
            )
    else:
        inset = min(max(0, int(feather_px)), max(0, min(crop_w, crop_h) // 4))
        raw_mask = Image.new("L", (crop_w, crop_h), 0)
        ImageDraw.Draw(raw_mask).rectangle(
            (
                inset,
                inset,
                max(inset, crop_w - 1 - inset),
                max(inset, crop_h - 1 - inset),
            ),
            fill=255,
        )

    if color_match:
        patch = color_match_border(orig_crop, patch, raw_mask)

    blended: Image.Image | None = None
    if blend_mode == "poisson":
        blended = _try_poisson_blend(orig_crop, patch, raw_mask)
    if blended is None:
        soft_mask = feather_mask(raw_mask, feather_px)
        blended = Image.composite(patch, orig_crop, soft_mask)

    out = orig_rgb.copy()
    out.paste(blended, (x0, y0))
    if orig_alpha is not None:
        out_rgba = out.convert("RGBA")
        out_rgba.putalpha(orig_alpha)
        return out_rgba
    return out
