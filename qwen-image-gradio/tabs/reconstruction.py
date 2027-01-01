"""Reconstruction, obstruction patching, symmetry mirroring, and 4x upscale helpers.

Helper module only (no ``TAB_ID``), so ``app.py`` does not register it as a tab.
All operations except optional ``kandinsky_comfy`` run strictly on CPU with PIL/NumPy
and produce non-passport administrative/will/care-record edits only.
"""

from __future__ import annotations

import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image, ImageFilter

from tabs import crop_stitch

KANDINSKY_PINNED_REV = "9babb2e8287bc2fefd7b975825925318fba1414f"
KANDINSKY_DEFAULT_MODEL = "kandinsky_imagesr2_bf16.safetensors"
KANDINSKY_DEFAULT_VAE = "ae.safetensors"
MAX_UPSCALE_OUTPUT_EDGE = 4096
UPSCALE_BACKENDS: tuple[str, ...] = ("lanczos_cpu", "kandinsky_comfy")
_ALLOWED_HTTP_SCHEMES = frozenset({"http", "https"})
_COMFY_POLL_MAX_ATTEMPTS = 90
_COMFY_POLL_INTERVAL_S = 1.0


def _safe_basename(raw: str, label: str = "input_filename") -> str:
    name = str(raw or "").strip()
    if (
        not name
        or "\x00" in name
        or "/" in name
        or "\\" in name
        or ".." in name
        or Path(name).name != name
    ):
        raise ValueError(f"{label} must be a safe single filename (got {raw!r}).")
    return name


def _validate_finite_range(value: float, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number (got {value!r}).")
    val = float(value)
    if not math.isfinite(val) or not (lo <= val <= hi):
        raise ValueError(f"{name} must be finite and in [{lo}, {hi}] (got {value!r}).")
    return val


def _validate_comfy_url(raw_url: str) -> str:
    url = str(raw_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in _ALLOWED_HTTP_SCHEMES or not parsed.netloc:
        raise gr.Error(
            "COMFY_URL must start with http:// or https:// and include a hostname."
        )
    if parsed.username or parsed.password:
        raise gr.Error("COMFY_URL must not embed credentials.")
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")


def _binarize_mask(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    gray = mask.convert("L")
    if gray.size != size:
        gray = gray.resize(size, Image.Resampling.NEAREST)
    binary = gray.point(lambda v: 255 if v > 127 else 0)
    if binary.getbbox() is None:
        raise gr.Error("Mask is empty: paint or generate a mask first.")
    return binary


def _clipped_feather_alpha(binary_mask: Image.Image, feather_px: int) -> np.ndarray:
    """Feather strictly inward inside ``binary_mask`` so outside pixels stay 0.0."""
    bin_arr = np.asarray(binary_mask, dtype=np.uint8) > 127
    if feather_px <= 0:
        return bin_arr.astype(np.float32)
    radius = max(0.5, float(feather_px) / 2.0)
    soft = (
        np.asarray(
            binary_mask.filter(ImageFilter.GaussianBlur(radius=radius)),
            dtype=np.float32,
        )
        / 255.0
    )
    # Strict hard gate: pixels outside binary_mask MUST have alpha == 0.0
    return np.where(bin_arr, np.clip(soft, 0.0, 1.0), 0.0).astype(np.float32)


def _composite_strict(
    base_rgb: Image.Image,
    patch_rgb: Image.Image,
    binary_mask: Image.Image,
    *,
    feather_px: int = 12,
    color_match: bool = True,
) -> tuple[Image.Image, float]:
    """Composite ``patch_rgb`` onto ``base_rgb`` strictly inside white ``binary_mask``."""
    bbox = binary_mask.getbbox()
    if bbox is None:
        raise gr.Error("Mask is empty: paint or generate a mask first.")

    effective_patch = patch_rgb
    if color_match:
        x0, y0, x1, y1 = bbox
        pad = max(16, feather_px + 8)
        rx0 = max(0, x0 - pad)
        ry0 = max(0, y0 - pad)
        rx1 = min(base_rgb.width, x1 + pad)
        ry1 = min(base_rgb.height, y1 + pad)
        sub_base = base_rgb.crop((rx0, ry0, rx1, ry1))
        sub_patch = patch_rgb.crop((rx0, ry0, rx1, ry1))
        sub_mask = binary_mask.crop((rx0, ry0, rx1, ry1))
        matched_sub = crop_stitch.color_match_border(
            sub_base, sub_patch, sub_mask, ring_px=max(8, feather_px)
        )
        effective_patch = base_rgb.copy()
        effective_patch.paste(matched_sub, (rx0, ry0))

    base_arr = np.asarray(base_rgb, dtype=np.float32)
    patch_arr = np.asarray(effective_patch, dtype=np.float32)
    alpha = _clipped_feather_alpha(binary_mask, feather_px)[..., None]
    out_arr = np.where(
        alpha > 0.0,
        np.rint(patch_arr * alpha + base_arr * (1.0 - alpha)),
        base_arr,
    )
    out_u8 = np.clip(out_arr, 0, 255).astype(np.uint8)
    bin_arr = np.asarray(binary_mask, dtype=np.uint8) > 127
    coverage = round(float(bin_arr.mean()) * 100.0, 2)
    return Image.fromarray(out_u8, mode="RGB"), coverage


def build_kandinsky_upscale_prompt(
    input_filename: str,
    *,
    model_name: str = KANDINSKY_DEFAULT_MODEL,
    vae_name: str = KANDINSKY_DEFAULT_VAE,
    scale: int = 4,
    creativity: int = 1,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI API prompt for Kandinsky ImageSR 2.0 matching ``scripts/kandinsky_graph.py``."""
    safe_file = _safe_basename(input_filename, "input_filename")
    if isinstance(scale, bool) or scale not in (1, 2, 4):
        raise ValueError(f"scale must be 1, 2, or 4 (got {scale!r}).")
    if (
        isinstance(creativity, bool)
        or not isinstance(creativity, int)
        or not (0 <= creativity <= 8)
    ):
        raise ValueError(f"creativity must be an int in 0..8 (got {creativity!r}).")
    if not str(model_name or "").strip() or not str(vae_name or "").strip():
        raise ValueError("model_name and vae_name must be non-empty runtime aliases.")

    return {
        "1": {
            "class_type": "LoadImage",
            "inputs": {"image": safe_file},
        },
        "2": {
            "class_type": "KandinskyImageSR2Loader",
            "inputs": {
                "model_name": str(model_name).strip(),
                "compute_dtype": "auto",
                "fast_gelu_fusion": False,
                "exact_mode": False,
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": str(vae_name).strip()},
        },
        "4": {
            "class_type": "KandinskyImageSR2Upscale",
            "inputs": {
                "model": ["2", 0],
                "vae": ["3", 0],
                "image": ["1", 0],
                "upscale_factor": str(scale),
                "creativity": creativity,
                "overlap": 0.25,
                "tile_batch_size": 1,
                "one_step_t_override": "auto",
                "vae_decode_mode": "fast_pixel_blend",
            },
        },
        "5": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "vision_lab_kandinsky_sr2",
                "images": ["4", 0],
            },
        },
    }


def _multipart_png(
    field_name: str, filename: str, png_bytes: bytes
) -> tuple[bytes, str]:
    boundary = f"----VisionLabBoundary{uuid.uuid4().hex}"
    body = b"".join(
        [
            f"--{boundary}\r\n".encode("ascii"),
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode(
                "ascii"
            ),
            b"Content-Type: image/png\r\n\r\n",
            png_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode("ascii"),
        ]
    )
    return body, f"multipart/form-data; boundary={boundary}"


def _default_urlopen(req: urllib.request.Request, timeout: float = 60.0):
    return urllib.request.urlopen(req, timeout=timeout)


def _clamp_max_edge(img: Image.Image, max_edge: int) -> tuple[Image.Image, bool]:
    w, h = img.size
    if max(w, h) <= max_edge:
        return img, False
    ratio = max_edge / float(max(w, h))
    nw = max(1, round(w * ratio))
    nh = max(1, round(h * ratio))
    return img.resize((nw, nh), Image.Resampling.LANCZOS), True


def _run_kandinsky_comfy(
    rgb: Image.Image,
    *,
    base_url: str,
    scale: int,
    creativity: int,
    max_edge: int,
    model_name: str,
    vae_name: str,
    http_opener: Callable[..., Any] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    opener = http_opener or _default_urlopen
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    upload_name = f"vl_sr_{uuid.uuid4().hex[:10]}.png"
    body, content_type = _multipart_png("image", upload_name, buf.getvalue())

    upload_req = urllib.request.Request(
        f"{base_url}/upload/image",
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    with opener(upload_req, timeout=60.0) as resp:
        uploaded = json.loads(resp.read().decode("utf-8"))
    remote_name = _safe_basename(uploaded.get("name") or upload_name, "uploaded.name")

    prompt_graph = build_kandinsky_upscale_prompt(
        remote_name,
        model_name=model_name,
        vae_name=vae_name,
        scale=scale,
        creativity=creativity,
    )
    queue_req = urllib.request.Request(
        f"{base_url}/prompt",
        data=json.dumps({"prompt": prompt_graph}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener(queue_req, timeout=30.0) as resp:
        queued = json.loads(resp.read().decode("utf-8"))
    prompt_id = str(queued.get("prompt_id") or "").strip()
    if not prompt_id or "/" in prompt_id or ".." in prompt_id:
        raise gr.Error(
            "ComfyUI did not return a valid prompt_id for Kandinsky upscale."
        )

    out_image_meta: dict[str, Any] | None = None
    for _ in range(_COMFY_POLL_MAX_ATTEMPTS):
        hist_req = urllib.request.Request(
            f"{base_url}/history/{urllib.parse.quote(prompt_id, safe='')}"
        )
        with opener(hist_req, timeout=30.0) as resp:
            hist = json.loads(resp.read().decode("utf-8"))
        entry = hist.get(prompt_id) if isinstance(hist, dict) else None
        if isinstance(entry, dict):
            outputs = entry.get("outputs") or {}
            save_node = outputs.get("5") or next(iter(outputs.values()), None)
            images = save_node.get("images") if isinstance(save_node, dict) else None
            if images:
                out_image_meta = images[0]
                break
        if http_opener is None:
            time.sleep(_COMFY_POLL_INTERVAL_S)

    if not out_image_meta:
        raise gr.Error(
            "Timed out waiting for Kandinsky ImageSR 2.0 output from ComfyUI."
        )

    query = urllib.parse.urlencode(
        {
            "filename": str(out_image_meta.get("filename") or ""),
            "subfolder": str(out_image_meta.get("subfolder") or ""),
            "type": str(out_image_meta.get("type") or "output"),
        }
    )
    view_req = urllib.request.Request(f"{base_url}/view?{query}")
    with opener(view_req, timeout=60.0) as resp:
        raw_out = resp.read()
    with Image.open(io.BytesIO(raw_out)) as opened:
        out_rgb = opened.convert("RGB")
    out_rgb, clamped = _clamp_max_edge(out_rgb, max_edge)
    return out_rgb, {
        "backend": "kandinsky_comfy",
        "node_revision": KANDINSKY_PINNED_REV,
        "model_name": model_name,
        "vae_name": vae_name,
        "scale": scale,
        "creativity": creativity,
        "orig_size": list(rgb.size),
        "out_size": list(out_rgb.size),
        "clamped": clamped,
        "non_passport_only": True,
    }


def upscale_crop(
    image: Image.Image,
    *,
    scale: int = 4,
    backend: str = "lanczos_cpu",
    creativity: int = 1,
    max_edge: int = MAX_UPSCALE_OUTPUT_EDGE,
    comfy_url: str | None = None,
    model_name: str = KANDINSKY_DEFAULT_MODEL,
    vae_name: str = KANDINSKY_DEFAULT_VAE,
    http_opener: Callable[..., Any] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Upscale a cropped portrait region 2x or 4x via CPU Lanczos or Kandinsky ComfyUI."""
    if image is None or not isinstance(image, Image.Image):
        raise gr.Error("Load and crop an image before upscaling.")
    if isinstance(scale, bool) or scale not in (2, 4):
        raise gr.Error(f"Upscale factor must be 2 or 4 (got {scale!r}).")
    if backend not in UPSCALE_BACKENDS:
        raise gr.Error(
            f"Unsupported upscale backend {backend!r}; choose one of {', '.join(UPSCALE_BACKENDS)}."
        )
    if (
        isinstance(creativity, bool)
        or not isinstance(creativity, int)
        or not (0 <= creativity <= 8)
    ):
        raise gr.Error("Kandinsky creativity must be an integer from 0 to 8.")
    max_edge_i = max(256, int(max_edge))
    rgb = image.convert("RGB")

    if backend == "lanczos_cpu":
        target_w = rgb.width * scale
        target_h = rgb.height * scale
        clamped = False
        if max(target_w, target_h) > max_edge_i:
            ratio = max_edge_i / float(max(target_w, target_h))
            target_w = max(1, round(target_w * ratio))
            target_h = max(1, round(target_h * ratio))
            clamped = True
        scaled = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
        sharpened = scaled.filter(
            ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=3)
        )
        return sharpened, {
            "backend": "lanczos_cpu",
            "scale": scale,
            "creativity": 0,
            "orig_size": list(rgb.size),
            "out_size": list(sharpened.size),
            "clamped": clamped,
            "non_passport_only": True,
        }

    raw_url = (
        comfy_url if comfy_url is not None else os.environ.get("COMFY_URL", "")
    ).strip()
    if not raw_url:
        raise gr.Error(
            "COMFY_URL is not configured for Kandinsky ImageSR 2.0 "
            f"(ComfyUI-Kandinsky-ImageSR2@{KANDINSKY_PINNED_REV}, {KANDINSKY_DEFAULT_MODEL}). "
            "Set COMFY_URL to a running ComfyUI server, use 'CPU Lanczos (immediate)', "
            "or open 'Export Kandinsky 4× ComfyUI JSON' to queue it manually."
        )
    safe_url = _validate_comfy_url(raw_url)
    try:
        return _run_kandinsky_comfy(
            rgb,
            base_url=safe_url,
            scale=scale,
            creativity=creativity,
            max_edge=max_edge_i,
            model_name=model_name,
            vae_name=vae_name,
            http_opener=http_opener,
        )
    except urllib.error.URLError as exc:
        raise gr.Error(
            f"Could not reach ComfyUI for Kandinsky ImageSR 2.0 upscale: {exc.reason}"
        ) from exc


def apply_donor_patch(
    base_image: Image.Image,
    donor_image: Image.Image,
    mask: Image.Image,
    *,
    scale: float = 1.0,
    offset_x_pct: float = 0.0,
    offset_y_pct: float = 0.0,
    rotate_deg: float = 0.0,
    flip_horizontal: bool = False,
    feather_px: int = 12,
    color_match: bool = True,
) -> tuple[Image.Image, dict[str, Any]]:
    """Paste a transformed donor photo patch strictly inside white ``mask`` pixels."""
    if base_image is None or not isinstance(base_image, Image.Image):
        raise gr.Error("Load a base image first.")
    if donor_image is None or not isinstance(donor_image, Image.Image):
        raise gr.Error("Upload a donor patch image first.")
    if mask is None or not isinstance(mask, Image.Image):
        raise gr.Error("Create or paint a replacement mask first.")

    sc = _validate_finite_range(scale, "scale", 0.2, 3.0)
    ox_pct = _validate_finite_range(offset_x_pct, "offset_x_pct", -100.0, 100.0)
    oy_pct = _validate_finite_range(offset_y_pct, "offset_y_pct", -100.0, 100.0)
    rot = _validate_finite_range(rotate_deg, "rotate_deg", -180.0, 180.0)
    feather = int(_validate_finite_range(feather_px, "feather_px", 0, 64))

    base_rgb = base_image.convert("RGB")
    bin_mask = _binarize_mask(mask, base_rgb.size)
    bx0, by0, bx1, by1 = bin_mask.getbbox()
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)

    donor_rgb = donor_image.convert("RGB")
    if flip_horizontal:
        donor_rgb = donor_rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    cover_scale = max(bw / float(donor_rgb.width), bh / float(donor_rgb.height)) * sc
    dw = max(1, round(donor_rgb.width * cover_scale))
    dh = max(1, round(donor_rgb.height * cover_scale))
    resized = donor_rgb.resize((dw, dh), Image.Resampling.LANCZOS).convert("RGBA")
    if abs(rot) > 1e-4:
        resized = resized.rotate(rot, resample=Image.Resampling.BICUBIC, expand=True)

    cx = (bx0 + bx1) / 2.0 + (ox_pct / 100.0) * bw
    cy = (by0 + by1) / 2.0 + (oy_pct / 100.0) * bh
    px = round(cx - resized.width / 2.0)
    py = round(cy - resized.height / 2.0)

    canvas = base_rgb.copy().convert("RGBA")
    canvas.alpha_composite(resized, dest=(px, py))
    patch_rgb = canvas.convert("RGB")

    out_rgb, coverage = _composite_strict(
        base_rgb,
        patch_rgb,
        bin_mask,
        feather_px=feather,
        color_match=bool(color_match),
    )
    return out_rgb, {
        "method": "donor_patch",
        "mask_coverage_pct": coverage,
        "scale": sc,
        "offset_x_pct": ox_pct,
        "offset_y_pct": oy_pct,
        "rotate_deg": rot,
        "flip_horizontal": bool(flip_horizontal),
        "color_match": bool(color_match),
        "feather_px": feather,
        "non_passport_only": True,
    }


def apply_symmetry_mirror(
    base_image: Image.Image,
    mask: Image.Image,
    *,
    source_side: str = "left",
    midline_x_pct: float = 50.0,
    tilt_deg: float = 0.0,
    feather_px: int = 12,
    color_match: bool = True,
) -> tuple[Image.Image, dict[str, Any]]:
    """Mirror the healthy side across ``midline_x_pct`` strictly inside white ``mask`` pixels."""
    if base_image is None or not isinstance(base_image, Image.Image):
        raise gr.Error("Load a base image first.")
    if mask is None or not isinstance(mask, Image.Image):
        raise gr.Error("Create or paint a mask over the damaged/obstructed side first.")
    if source_side not in ("left", "right"):
        raise gr.Error("source_side must be 'left' or 'right'.")

    mid_pct = _validate_finite_range(midline_x_pct, "midline_x_pct", 10.0, 90.0)
    tilt = _validate_finite_range(tilt_deg, "tilt_deg", -45.0, 45.0)
    feather = int(_validate_finite_range(feather_px, "feather_px", 0, 64))

    base_rgb = base_image.convert("RGB")
    w, h = base_rgb.size
    bin_mask = _binarize_mask(mask, (w, h))
    mx = float(w) * (mid_pct / 100.0)

    work = base_rgb
    if abs(tilt) > 1e-4:
        work = work.rotate(
            -tilt,
            resample=Image.Resampling.BICUBIC,
            center=(mx, h / 2.0),
            expand=False,
        )

    arr = np.asarray(work, dtype=np.uint8).copy()
    split_x = max(1, min(w - 1, round(mx)))
    if source_side == "left":
        src_half = arr[:, :split_x, :][:, ::-1, :]
        dst_w = min(src_half.shape[1], w - split_x)
        arr[:, split_x : split_x + dst_w, :] = src_half[:, :dst_w, :]
    else:
        src_half = arr[:, split_x:, :][:, ::-1, :]
        dst_w = min(src_half.shape[1], split_x)
        arr[:, split_x - dst_w : split_x, :] = src_half[
            :, src_half.shape[1] - dst_w :, :
        ]

    mirrored = Image.fromarray(arr, mode="RGB")
    if abs(tilt) > 1e-4:
        mirrored = mirrored.rotate(
            tilt,
            resample=Image.Resampling.BICUBIC,
            center=(mx, h / 2.0),
            expand=False,
        )

    out_rgb, coverage = _composite_strict(
        base_rgb,
        mirrored,
        bin_mask,
        feather_px=feather,
        color_match=bool(color_match),
    )
    return out_rgb, {
        "method": "symmetry_mirror",
        "source_side": source_side,
        "midline_x_pct": mid_pct,
        "tilt_deg": tilt,
        "color_match": bool(color_match),
        "feather_px": feather,
        "mask_coverage_pct": coverage,
        "non_passport_only": True,
    }


def assess_face_obstruction_and_resolution(
    image: Image.Image,
    face_box_xywh: Sequence[int],
    *,
    min_passport_face_px: int = 120,
) -> dict[str, Any]:
    """Conservative CPU check for low-resolution or lower-face medical-mask obstruction."""
    fx, fy, fw, fh = (round(float(v)) for v in face_box_xywh)
    min_side = max(0, min(fw, fh))
    reasons: list[str] = []
    low_resolution = min_side < int(min_passport_face_px)
    if low_resolution:
        reasons.append(
            f"Face crop too small ({fw}×{fh} px, min {min_passport_face_px} px) "
            "for reliable ICA passport submission."
        )

    rgb = image.convert("RGB")
    x0 = max(0, min(rgb.width - 1, fx))
    y0 = max(0, min(rgb.height - 1, fy))
    x1 = max(x0 + 1, min(rgb.width, fx + max(1, fw)))
    y1 = max(y0 + 1, min(rgb.height, fy + max(1, fh)))
    face_arr = np.asarray(rgb.crop((x0, y0, x1, y1)), dtype=np.int16)
    fh_c, fw_c = face_arr.shape[:2]

    obstruction_suspected = False
    lower_mask_ratio = 0.0
    if fh_c >= 20 and fw_c >= 20:
        cx0 = round(fw_c * 0.20)
        cx1 = max(cx0 + 1, round(fw_c * 0.80))
        uy0 = round(fh_c * 0.12)
        uy1 = max(uy0 + 1, round(fh_c * 0.44))
        ly0 = round(fh_c * 0.52)
        ly1 = max(ly0 + 1, round(fh_c * 0.92))

        upper = face_arr[uy0:uy1, cx0:cx1, :]
        lower = face_arr[ly0:ly1, cx0:cx1, :]

        ur, ug, ub = upper[:, :, 0], upper[:, :, 1], upper[:, :, 2]
        upper_skin = (ur > ug) & (ug >= ub - 8) & ((ur - ub) >= 12)
        upper_skin_ratio = float(upper_skin.mean()) if upper_skin.size else 0.0

        lr, lg, lb = lower[:, :, 0], lower[:, :, 1], lower[:, :, 2]
        l_min = np.minimum(np.minimum(lr, lg), lb)
        l_max = np.maximum(np.maximum(lr, lg), lb)
        cool_or_white = ((lb >= lr - 2) & (lg >= lr - 4)) | (
            (l_min > 175) & ((l_max - l_min) < 25)
        )
        lower_mask_ratio = float(cool_or_white.mean()) if cool_or_white.size else 0.0

        if upper_skin_ratio >= 0.35 and lower_mask_ratio >= 0.45:
            obstruction_suspected = True
            reasons.append(
                "Possible lower-face obstruction detected "
                f"(non-skin band covers {lower_mask_ratio * 100:.0f}% of lower face)."
            )

    return {
        "min_face_side_px": min_side,
        "low_resolution": low_resolution,
        "obstruction_suspected": obstruction_suspected,
        "lower_mask_ratio": round(lower_mask_ratio, 3),
        "reasons": reasons,
    }
