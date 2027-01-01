"""Apache-2.0 adapter for Google GNM (`google/GNM@aa3c115`, `google/gnm-v4`).

Only Apache-2.0 upstream Google GNM components are referenced here. GPL-3.0
third-party wrappers are not used, and JAX / Mitsuba / Dr.Jit / LLVM are never
imported into default PyTorch environments.
"""

from __future__ import annotations

import importlib.util
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

GNM_REPO_URL = "https://github.com/google/GNM"
GNM_PINNED_COMMIT = "aa3c115"
GNM_WEIGHTS_REPO = "google/gnm-v4"
GNM_LICENSE = "Apache-2.0"
GNM_LANDMARK_COUNT = 729
GNM_REGIONS: tuple[str, ...] = (
    "face_oval",
    "eyes",
    "eyebrows",
    "nose",
    "lips_mouth",
    "teeth_intraoral",
)

# Provisional disjoint index slices inside [0, 728] under Apache-2.0.
# Replace once the live `google/gnm-v4` 729-landmark schema is verified.
PROVISIONAL_REGION_INDICES: dict[str, tuple[int, ...]] = {
    "face_oval": tuple(range(140)),
    "eyes": tuple(range(140, 260)),
    "eyebrows": tuple(range(260, 340)),
    "nose": tuple(range(340, 440)),
    "lips_mouth": tuple(range(440, 580)),
    "teeth_intraoral": tuple(range(580, 729)),
}

_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "glr_edge_xxs": {
        "approx_mb": 33,
        "tier": "drive_small",
        "purpose": "729-point facial landmark regressor (edge, TFLite/LiteRT)",
    },
    "gmr_vit_large": {
        "approx_mb": 1900,
        "tier": "local_ephemeral",
        "purpose": "3D head/face mesh regressor (ViT-Large)",
    },
    "glr_vit_large": {
        "approx_mb": 1600,
        "tier": "local_ephemeral",
        "purpose": "729-point facial landmark regressor (ViT-Large)",
    },
}


def _safe_find_spec(module_name: str) -> bool:
    """Return True if *module_name* can be located without importing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def gnm_install_hint() -> str:
    """Return explicit opt-in install instructions for Apache-2.0 Google GNM."""
    return (
        f"Install opt-in Apache-2.0 Google GNM from {GNM_REPO_URL}@{GNM_PINNED_COMMIT} "
        f"and stage weights from {GNM_WEIGHTS_REPO} (plus ai_edge_litert or tflite_runtime "
        "for edge landmarks). No JAX/Mitsuba/Dr.Jit/LLVM dependencies are required for "
        "the PyTorch/NumPy mesh projection helpers."
    )


def gnm_storage_plan(
    small_models_dir: str | None = None,
    local_models_dir: str | None = None,
) -> dict[str, Any]:
    """Plan where each `google/gnm-v4` artifact belongs without touching disk.

    Routes `glr_edge_xxs` (~33 MB) to `small_models_dir` (defaulting to
    `LAB_SMALL_MODELS_DIR`, Google Drive on Colab) and routes `gmr_vit_large`
    (~1.9 GB) and `glr_vit_large` (~1.6 GB) to ephemeral local disk.
    """
    env_small = os.environ.get("LAB_SMALL_MODELS_DIR") or None
    resolved_small = (
        small_models_dir if small_models_dir is not None else env_small
    ) or None
    resolved_local = (
        local_models_dir
        if local_models_dir is not None
        else os.environ.get("HF_HOME")
        or str(Path.home() / ".cache" / "vision_lab" / "gnm_local")
    )
    small_root = Path(resolved_small) if resolved_small else Path(resolved_local)
    local_root = Path(resolved_local)

    models: dict[str, dict[str, Any]] = {}
    for model_name, spec in _MODEL_SPECS.items():
        if spec["tier"] == "drive_small":
            target_dir = str(small_root / "gnm" / model_name)
            persistent = resolved_small is not None
        else:
            target_dir = str(local_root / "gnm" / model_name)
            persistent = False
        models[model_name] = {
            "path": target_dir,
            "approx_mb": spec["approx_mb"],
            "tier": spec["tier"],
            "persistent": persistent,
            "purpose": spec["purpose"],
        }

    return {
        "weights_repo": GNM_WEIGHTS_REPO,
        "commit": GNM_PINNED_COMMIT,
        "license": GNM_LICENSE,
        "small_models_dir": resolved_small,
        "local_models_dir": resolved_local,
        "models": models,
    }


def gnm_available() -> dict[str, Any]:
    """Check whether Google GNM and its lightweight runtimes are importable."""
    has_gnm = _safe_find_spec("gnm")
    has_shape = _safe_find_spec("gnm.shape.gnm_pytorch") or _safe_find_spec(
        "gnm.shape.gnm_numpy"
    )
    has_tflite = _safe_find_spec("ai_edge_litert") or _safe_find_spec("tflite_runtime")
    return {
        "available": bool(has_gnm and has_shape and has_tflite),
        "has_shape": bool(has_shape),
        "has_tflite": bool(has_tflite),
        "install_hint": gnm_install_hint(),
        "license": GNM_LICENSE,
        "commit": GNM_PINNED_COMMIT,
        "weights_repo": GNM_WEIGHTS_REPO,
    }


def _convex_hull_2d(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Compute the 2D convex hull using Andrew's monotone chain algorithm."""
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) <= 2:
        return pts

    def cross(
        origin: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> float:
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (
            b[0] - origin[0]
        )

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def _validate_image_size(image_size: tuple[int, int]) -> tuple[int, int]:
    if len(image_size) != 2:
        raise ValueError(f"image_size must be (width, height), got {image_size!r}")
    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError(
            f"image_size dimensions must be positive, got ({width}, {height})"
        )
    return width, height


def landmarks_to_region_mask(
    landmarks_729: Sequence[Sequence[float]] | np.ndarray,
    image_size: tuple[int, int],
    region: str,
    *,
    sigmas: Sequence[float] | np.ndarray | None = None,
    max_sigma: float | None = None,
    expand_px: int = 4,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Build a binary `"L"` mask and tight bbox for a provisional GNM face region.

    Supports both normalized `[0, 1]` and pixel-space `(x, y)` (or `(x, y, z)`)
    coordinates. When both `sigmas` and `max_sigma` are supplied, points whose
    uncertainty exceeds `max_sigma` are excluded before hull construction.
    """
    if region not in GNM_REGIONS:
        raise ValueError(
            f"Unknown GNM region {region!r}; expected one of {GNM_REGIONS}"
        )
    if len(landmarks_729) != GNM_LANDMARK_COUNT:
        raise ValueError(
            f"Expected {GNM_LANDMARK_COUNT} landmarks, got {len(landmarks_729)}"
        )
    if sigmas is not None and len(sigmas) != GNM_LANDMARK_COUNT:
        raise ValueError(f"Expected {GNM_LANDMARK_COUNT} sigmas, got {len(sigmas)}")
    if expand_px < 0:
        raise ValueError(f"expand_px must be non-negative, got {expand_px}")

    width, height = _validate_image_size(image_size)

    coords = np.asarray(landmarks_729, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] != GNM_LANDMARK_COUNT or coords.shape[1] < 2:
        raise ValueError(
            f"landmarks_729 must have shape (729, >=2), got {coords.shape}"
        )
    xy = coords[:, :2]
    finite_mask = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    if not np.any(finite_mask):
        empty = Image.new("L", (width, height), 0)
        return empty, (0, 0, 0, 0)

    max_abs = float(np.max(np.abs(xy[finite_mask])))
    normalized = max_abs <= 1.5

    sigma_arr: np.ndarray | None = None
    if sigmas is not None:
        sigma_arr = np.asarray(sigmas, dtype=np.float64).reshape(-1)

    selected: list[tuple[float, float]] = []
    for idx in PROVISIONAL_REGION_INDICES[region]:
        if not finite_mask[idx]:
            continue
        if sigma_arr is not None and max_sigma is not None:
            s_val = float(sigma_arr[idx])
            if not math.isfinite(s_val) or s_val > max_sigma:
                continue
        px = float(xy[idx, 0]) * (width - 1) if normalized else float(xy[idx, 0])
        py = float(xy[idx, 1]) * (height - 1) if normalized else float(xy[idx, 1])
        px = min(max(px, 0.0), float(width - 1))
        py = min(max(py, 0.0), float(height - 1))
        selected.append((px, py))

    mask = Image.new("L", (width, height), 0)
    if not selected:
        return mask, (0, 0, 0, 0)

    draw = ImageDraw.Draw(mask)
    hull = _convex_hull_2d(selected)
    if len(hull) >= 3:
        draw.polygon(hull, fill=255)
    elif len(hull) == 2:
        draw.line(hull, fill=255, width=1)
    else:
        x0, y0 = hull[0]
        draw.point((x0, y0), fill=255)

    if expand_px > 0:
        mask = mask.filter(ImageFilter.MaxFilter(2 * expand_px + 1))

    bbox = mask.getbbox() or (0, 0, 0, 0)
    return mask, bbox


def project_mesh_normals_and_depth(
    vertices: Sequence[Sequence[float]] | np.ndarray,
    faces: Sequence[Sequence[int]] | np.ndarray,
    image_size: tuple[int, int],
) -> tuple[Image.Image, Image.Image]:
    """Render orthographic normal-map RGB and depth-map `"L"` images in pure NumPy.

    Lightweight rasterizer intended for `gnm.shape.gnm_pytorch` / `gnm_numpy`
    meshes without pulling in Mitsuba, JAX, Dr.Jit, or LLVM.
    """
    width, height = _validate_image_size(image_size)
    normal_buf = np.zeros((height, width, 3), dtype=np.uint8)
    depth_raw = np.full((height, width), -np.inf, dtype=np.float64)

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if (
        verts.ndim != 2
        or verts.shape[1] != 3
        or verts.shape[0] == 0
        or tris.ndim != 2
        or tris.shape[1] != 3
        or tris.shape[0] == 0
    ):
        return (
            Image.fromarray(normal_buf, mode="RGB"),
            Image.new("L", (width, height), 0),
        )

    min_xy = verts[:, :2].min(axis=0)
    max_xy = verts[:, :2].max(axis=0)
    span_xy = np.maximum(max_xy - min_xy, 1e-8)
    pad = 0.08
    usable_w = max(width * (1.0 - 2.0 * pad), 1.0)
    usable_h = max(height * (1.0 - 2.0 * pad), 1.0)
    scale = min(usable_w / span_xy[0], usable_h / span_xy[1])
    center_xy = (min_xy + max_xy) * 0.5

    proj_x = (verts[:, 0] - center_xy[0]) * scale + (width - 1) * 0.5
    proj_y = (center_xy[1] - verts[:, 1]) * scale + (height - 1) * 0.5
    proj_z = verts[:, 2]

    for tri in tris:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if (
            i0 < 0
            or i1 < 0
            or i2 < 0
            or i0 >= verts.shape[0]
            or i1 >= verts.shape[0]
            or i2 >= verts.shape[0]
        ):
            continue

        e1 = verts[i1] - verts[i0]
        e2 = verts[i2] - verts[i0]
        fn = np.cross(e1, e2)
        fn_len = float(np.linalg.norm(fn))
        if fn_len <= 1e-12:
            continue
        fn = fn / fn_len
        if fn[2] < 0.0:
            fn = -fn
        rgb = np.clip((fn * 0.5 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)

        x0, y0, z0 = proj_x[i0], proj_y[i0], proj_z[i0]
        x1, y1, z1 = proj_x[i1], proj_y[i1], proj_z[i1]
        x2, y2, z2 = proj_x[i2], proj_y[i2], proj_z[i2]

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) <= 1e-12:
            continue

        bx0 = max(math.floor(min(x0, x1, x2)), 0)
        bx1 = min(math.ceil(max(x0, x1, x2)), width - 1)
        by0 = max(math.floor(min(y0, y1, y2)), 0)
        by1 = min(math.ceil(max(y0, y1, y2)), height - 1)
        if bx0 > bx1 or by0 > by1:
            continue

        xs = np.arange(bx0, bx1 + 1, dtype=np.float64)[None, :]
        ys = np.arange(by0, by1 + 1, dtype=np.float64)[:, None]

        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(inside):
            continue

        z_interp = w0 * z0 + w1 * z1 + w2 * z2
        cur_z = depth_raw[by0 : by1 + 1, bx0 : bx1 + 1]
        update = inside & (z_interp > cur_z)
        if np.any(update):
            cur_z[update] = z_interp[update]
            normal_buf[by0 : by1 + 1, bx0 : bx1 + 1][update] = rgb

    depth_u8 = np.zeros((height, width), dtype=np.uint8)
    hit = np.isfinite(depth_raw)
    if np.any(hit):
        z_min = float(depth_raw[hit].min())
        z_max = float(depth_raw[hit].max())
        if z_max - z_min <= 1e-12:
            depth_u8[hit] = 255
        else:
            depth_u8[hit] = np.clip(
                1.0 + ((depth_raw[hit] - z_min) / (z_max - z_min)) * 254.0,
                1.0,
                255.0,
            ).astype(np.uint8)

    return (
        Image.fromarray(normal_buf, mode="RGB"),
        Image.fromarray(depth_u8, mode="L"),
    )


def run_gnm_region_mask(
    image: Image.Image,
    region: str = "lips_mouth",
    *,
    expand_px: int = 4,
) -> tuple[Image.Image, tuple[int, int, int, int], str]:
    """Fail-closed entry point for GNM 729-point facial region masking."""
    import gradio as gr

    if region not in GNM_REGIONS:
        raise gr.Error(
            f"Unknown GNM region {region!r}; choose one of {', '.join(GNM_REGIONS)}."
        )
    if image is None:
        raise gr.Error("Add an image first.")

    status = gnm_available()
    if not status["available"]:
        raise gr.Error(
            f"Google GNM ({GNM_REPO_URL}@{GNM_PINNED_COMMIT}, weights {GNM_WEIGHTS_REPO}, "
            f"{GNM_LICENSE}) is not installed in this environment "
            f"(has_shape={status['has_shape']}, has_tflite={status['has_tflite']}). "
            f"{status['install_hint']}"
        )

    plan = gnm_storage_plan()
    raise gr.Error(
        f"Google GNM ({GNM_REPO_URL}@{GNM_PINNED_COMMIT}, weights {GNM_WEIGHTS_REPO}) "
        "runtime weights are not staged for automatic execution. Place glr_edge_xxs "
        f"under {plan['models']['glr_edge_xxs']['path']} before running live inference."
    )


def symmetrize_mesh_vertices(
    vertices: Sequence[Sequence[float]] | np.ndarray,
    *,
    axis: int = 0,
    source_side: str = "left",
    occluded_indices: Sequence[int] | None = None,
    sigmas: Sequence[float] | None = None,
    max_sigma: float | None = None,
    blend: float = 1.0,
) -> np.ndarray:
    """Reconstitute deformed or occluded 3D vertices by mirroring the intact contralateral side.

    Pure NumPy (Apache-2.0): requires no JAX, Mitsuba, Dr.Jit, or LLVM.
    """
    verts = np.asarray(vertices, dtype=np.float64).copy()
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] == 0:
        raise ValueError(f"vertices must have shape (N, 3), got {verts.shape}")
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2 (got {axis!r})")
    if source_side not in ("left", "right"):
        raise ValueError(
            f"source_side must be 'left' or 'right' (got {source_side!r})"
        )
    blend_f = float(blend)
    if not math.isfinite(blend_f) or not (0.0 <= blend_f <= 1.0):
        raise ValueError(f"blend must be finite in [0.0, 1.0] (got {blend!r})")

    n = verts.shape[0]
    target_mask = np.zeros(n, dtype=bool)
    explicit_targets = False
    if occluded_indices is not None:
        explicit_targets = True
        for idx in occluded_indices:
            if 0 <= int(idx) < n:
                target_mask[int(idx)] = True

    if sigmas is not None:
        sig_arr = np.asarray(sigmas, dtype=np.float64).reshape(-1)
        if sig_arr.shape[0] != n:
            raise ValueError(f"Expected {n} sigmas, got {sig_arr.shape[0]}")
        if max_sigma is not None:
            explicit_targets = True
            target_mask |= (~np.isfinite(sig_arr)) | (sig_arr > float(max_sigma))

    finite_mask = np.all(np.isfinite(verts), axis=1)
    reliable = finite_mask & (~target_mask)
    if np.any(finite_mask):
        midline = float(np.median(verts[finite_mask, axis]))
    else:
        return verts

    if source_side == "left":
        donor_mask = reliable & (verts[:, axis] <= midline)
        if not explicit_targets:
            target_mask = finite_mask & (verts[:, axis] > midline)
    else:
        donor_mask = reliable & (verts[:, axis] >= midline)
        if not explicit_targets:
            target_mask = finite_mask & (verts[:, axis] < midline)

    donor_indices = np.flatnonzero(donor_mask)
    target_indices = np.flatnonzero(target_mask & finite_mask)
    if donor_indices.size == 0 or target_indices.size == 0 or blend_f == 0.0:
        return verts

    donors = verts[donor_indices].copy()
    mirrored_donors = donors.copy()
    mirrored_donors[:, axis] = 2.0 * midline - donors[:, axis]

    targets = verts[target_indices]
    # Pair each target vertex with its nearest mirrored donor vertex in 3D space.
    diff = targets[:, None, :] - mirrored_donors[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    nearest = np.argmin(dist2, axis=1)
    rebuilt = mirrored_donors[nearest]
    verts[target_indices] = (1.0 - blend_f) * targets + blend_f * rebuilt
    return verts


def generate_canonical_face_mesh(
    image_size: tuple[int, int],
    face_box_xywh: Sequence[int] | None = None,
    *,
    yaw_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a lightweight parametric 3D anatomical face surface mesh (~323 verts).

    Provides an honest geometric normal/depth scaffold when live ``google/gnm-v4``
    weights are not yet staged locally.
    """
    width, height = _validate_image_size(image_size)
    if face_box_xywh is not None and len(face_box_xywh) == 4:
        fx, fy, fw, fh = (float(v) for v in face_box_xywh)
    else:
        side = min(width, height) * 0.55
        fw, fh = side * 0.82, side
        fx = (width - fw) * 0.5
        fy = (height - fh) * 0.5

    rx = max(1.0, fw * 0.5)
    ry = max(1.0, fh * 0.5)
    rz = max(1.0, min(rx, ry) * 0.88)

    nu, nv = 17, 19
    us = np.linspace(-1.0, 1.0, nu)
    vs = np.linspace(-1.0, 1.0, nv)

    verts_list: list[tuple[float, float, float]] = []
    for v in vs:
        for u in us:
            r2 = u * u + v * v
            dome = math.sqrt(max(0.0, 1.0 - min(0.98, r2 * 0.72)))
            # Subtle chin taper on lower half + anatomical nose ridge + brow ridge
            taper = 1.0 - 0.16 * max(0.0, -v)
            x = u * rx * taper
            y = v * ry
            nose = 0.24 * math.exp(-((u / 0.16) ** 2) - (((v + 0.02) / 0.34) ** 2))
            brow = 0.09 * math.exp(-((u / 0.62) ** 2) - (((v - 0.28) / 0.12) ** 2))
            cheek = 0.08 * math.exp(
                -(((abs(u) - 0.42) / 0.24) ** 2) - (((v + 0.04) / 0.25) ** 2)
            )
            eye_socket = -0.07 * math.exp(
                -(((abs(u) - 0.34) / 0.16) ** 2) - (((v - 0.16) / 0.11) ** 2)
            )
            z = rz * (dome + nose + brow + cheek + eye_socket)
            verts_list.append((x, y, z))

    verts = np.asarray(verts_list, dtype=np.float64)
    yaw_rad = math.radians(float(yaw_deg))
    if abs(yaw_rad) > 1e-6:
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        rot = np.array(
            [[cos_y, 0.0, sin_y], [0.0, 1.0, 0.0], [-sin_y, 0.0, cos_y]],
            dtype=np.float64,
        )
        verts = verts @ rot.T

    # Shift mesh center to face box center in centered coordinates
    cx_off = (fx + fw * 0.5) - (width * 0.5)
    cy_off = (height * 0.5) - (fy + fh * 0.5)
    verts[:, 0] += cx_off
    verts[:, 1] += cy_off

    faces_list: list[tuple[int, int, int]] = []
    for j in range(nv - 1):
        for i in range(nu - 1):
            a = j * nu + i
            b = a + 1
            c = a + nu
            d = c + 1
            faces_list.append((a, b, d))
            faces_list.append((a, d, c))

    return verts, np.asarray(faces_list, dtype=np.int64)


def build_reconstruction_scaffold(
    image: Image.Image,
    mask: Image.Image | None = None,
    *,
    face_box_xywh: Sequence[int] | None = None,
    vertices: Sequence[Sequence[float]] | np.ndarray | None = None,
    faces: Sequence[Sequence[int]] | np.ndarray | None = None,
    sigmas: Sequence[float] | np.ndarray | None = None,
    max_sigma: float | None = None,
    source_side: str = "left",
    blend: float = 1.0,
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Build symmetrized normal-map (RGB) and depth-map (L) structural guides.

    Uses live ``google/GNM`` ``vertices``/``faces`` when supplied; otherwise builds
    an honest parametric canonical 3D face mesh fallback positioned over
    ``face_box_xywh`` (or the image center).
    """
    if image is None or not isinstance(image, Image.Image):
        raise ValueError("image must be a PIL Image.")
    width, height = image.size

    if vertices is not None and faces is not None:
        raw_verts = np.asarray(vertices, dtype=np.float64)
        tri_faces = np.asarray(faces, dtype=np.int64)
        mode = "gnm_3d_mesh"
    else:
        raw_verts, tri_faces = generate_canonical_face_mesh(
            (width, height), face_box_xywh=face_box_xywh
        )
        mode = "canonical_3d_fallback"

    rebuilt_verts = symmetrize_mesh_vertices(
        raw_verts,
        axis=0,
        source_side=source_side,
        sigmas=sigmas,
        max_sigma=max_sigma,
        blend=blend,
    )
    normal_img, depth_img = project_mesh_normals_and_depth(
        rebuilt_verts, tri_faces, (width, height)
    )
    mask_pct = 0.0
    if mask is not None and isinstance(mask, Image.Image):
        m_arr = np.asarray(mask.convert("L"), dtype=np.uint8) > 127
        mask_pct = round(float(m_arr.mean()) * 100.0, 2)

    meta = {
        "mode": mode,
        "gnm_installed": bool(gnm_available()["available"]),
        "license": GNM_LICENSE,
        "source_side": source_side,
        "blend": float(blend),
        "vertex_count": int(rebuilt_verts.shape[0]),
        "face_count": int(tri_faces.shape[0]),
        "mask_coverage_pct": mask_pct,
        "non_passport_only": True,
    }
    return normal_img, depth_img, meta
