"""Consolidated Colab stage engine for ComfyUI portrait and upscale workflows."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path, PurePath
from typing import Any

SCHEMA_VERSION = 1
PINNED_KANDINSKY_NODE_REV = "9babb2e8287bc2fefd7b975825925318fba1414f"
SUPPORTED_TOOLS = (
    "face_landmarks",
    "subject_extract",
    "ideogram_edit",
    "krea_edit",
    "inpaint",
    "outpaint",
    "super_resolution",
    "gnm_reconstruct",
)
SPATIAL_KINDS = ("image", "mask", "landmarks", "roi")
APPROVAL_POLICIES = ("interactive", "preapproved")

TOOL_REQUIRED_NODES: dict[str, tuple[str, ...]] = {
    "face_landmarks": ("LoadImage", "SaveImage"),
    "subject_extract": ("SAM3_Detect", "MaskToImage"),
    "ideogram_edit": ("UNETLoader", "ReferenceMultiLatent", "SamplerCustomAdvanced"),
    "krea_edit": ("UnetLoaderGGUF", "SaveImage"),
    "inpaint": ("VAEEncodeForInpaint",),
    "outpaint": ("ImagePadForOutpaint",),
    "super_resolution": (
        "KandinskyImageSR2Loader",
        "KandinskyImageSR2Upscale",
        "VAELoader",
    ),
    "gnm_reconstruct": ("GNMReconstruct",),
}

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_RUN_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")
_SECRET_KEY_RE = re.compile(
    r"(?:^|[_\-.])(token|password|passwd|pwd|api[_-]?key|apikey|dsn|secret|"
    r"authorization|credential|credentials|private[_-]?key|access[_-]?key|cookie)"
    r"(?:$|[_\-.])|(token|password|api_key|apikey|secret|dsn)",
    re.IGNORECASE,
)
_URL_CRED_RE = re.compile(
    r"\b((?:postgresql|postgres|mysql|redis|amqp|mongodb|https?)://)[^/\s@]+@",
    re.IGNORECASE,
)
_AUTH_SCHEME_RE = re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"\b(token|password|passwd|api_key|apikey|secret|dsn)\s*([=:])\s*([^\s,;'\"]+)",
    re.IGNORECASE,
)
_PREFIX_TOKEN_RE = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|gho_[A-Za-z0-9]{8,}|"
    r"github_pat_[A-Za-z0-9_]{8,}|sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{10,})\b"
)
_PATH_TOKEN_RE = re.compile(r"(?:[A-Za-z]:\\|(?<!://)/(?:[\w.@-]+/)+)[\w.@-]+")

_COLLECTION_MARKERS: dict[str, tuple[str, ...]] = {
    "qwen_loras": ("lora_urls.txt", "lora_manifest.json"),
    "qwen_models": ("model_urls.txt", "vae"),
    "ideogram": ("Results", "Inputs", "References", "inventory.json"),
    "comfyui": ("main.py", "custom_nodes"),
}
_ACTIVE_MARKER = ".active-root"


class StageHoldError(RuntimeError):
    """Raise when a workflow stage or Drive layout requires manual review."""


class StageValidationError(ValueError):
    """Raise when stage configuration, inputs, or aliases fail validation."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise StageValidationError(f"{label} must be a 64-character lowercase hex hash")
    return value


def _require_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StageValidationError(f"{label} must be a non-empty string")
    return value


def _require_basename(value: Any, label: str) -> str:
    text = _require_nonempty_str(value, label)
    if PurePath(text).name != text or text in (".", ".."):
        raise StageValidationError(f"{label} must be a local filename")
    return text


def _require_dimensions(dimensions: Any) -> list[int]:
    if (
        not isinstance(dimensions, (list, tuple))
        or len(dimensions) != 2
        or not _is_int(dimensions[0])
        or not _is_int(dimensions[1])
        or dimensions[0] <= 0
        or dimensions[1] <= 0
    ):
        raise StageValidationError("dimensions must be two positive integers")
    return [dimensions[0], dimensions[1]]


def _strict_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _strict_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _strict_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _import_sibling(name: str) -> Any:
    if __package__:
        try:
            return importlib.import_module(f"{__package__}.{name}")
        except ModuleNotFoundError:
            pass
    return importlib.import_module(name)


def _find_stage_index(cfg: dict[str, Any], stage_id: str) -> int:
    stages = cfg.get("stages")
    if not isinstance(stages, list):
        raise StageValidationError("config must contain a stages list")
    for idx, rec in enumerate(stages):
        if rec.get("stage_id") == stage_id:
            return idx
    raise StageValidationError(f"Unknown stage_id: {stage_id}")


def _record_event(
    cfg: dict[str, Any],
    stage: dict[str, Any],
    event: str,
    **details: Any,
) -> None:
    entry: dict[str, Any] = {
        "event": event,
        "stage_id": stage["stage_id"],
        "tool": stage["tool"],
    }
    entry.update(details)
    stage.setdefault("history", []).append(copy.deepcopy(entry))
    cfg.setdefault("history", []).append(copy.deepcopy(entry))


def _invalidate_from(
    cfg: dict[str, Any],
    start_index: int,
    reason: str,
    *,
    include_unapproved: bool = False,
) -> list[str]:
    invalidated: list[str] = []
    for stage in cfg["stages"][start_index:]:
        was_approved = stage.get("approved") is True
        if was_approved or include_unapproved:
            prev_output = stage.get("output_sha256")
            stage["approved"] = False
            if was_approved:
                stage["status"] = "invalidated"
                stage["verification_status"] = "unverified"
                invalidated.append(stage["stage_id"])
            _record_event(
                cfg,
                stage,
                "invalidated",
                reason=reason,
                previous_output_sha256=prev_output,
            )
    return invalidated


def build_run_config(
    source_image: str | os.PathLike[str],
    source_sha256: str,
    drive_root: str | os.PathLike[str],
    *,
    approval_policy: str = "interactive",
    run_name: str = "run-01",
) -> dict[str, Any]:
    """Create a versioned JSON run configuration."""
    src_text = _require_nonempty_str(os.fspath(source_image), "source_image")
    src_hash = _require_sha256(source_sha256, "source_sha256")
    drive_text = _require_nonempty_str(os.fspath(drive_root), "drive_root")
    if approval_policy not in APPROVAL_POLICIES:
        raise StageValidationError(
            f"approval_policy must be one of {APPROVAL_POLICIES}"
        )
    if not isinstance(run_name, str) or not _RUN_NAME_RE.fullmatch(run_name):
        raise StageValidationError(
            "run_name must use only letters, digits, hyphens, or underscores"
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "run_name": run_name,
        "approval_policy": approval_policy,
        "drive_root": drive_text,
        "source": {
            "path": src_text,
            "sha256": src_hash,
            "immutable": True,
        },
        "stages": [],
        "spatial_refs": {kind: {} for kind in SPATIAL_KINDS},
        "history": [],
    }


def add_stage(
    cfg: dict[str, Any],
    tool: str,
    settings: dict[str, Any] | None = None,
    *,
    stage_id: str | None = None,
    optional: bool = False,
) -> dict[str, Any]:
    """Append a stage instance to the run configuration."""
    if tool not in SUPPORTED_TOOLS:
        raise StageValidationError(f"Unsupported tool: {tool}")
    if not isinstance(optional, bool):
        raise StageValidationError("optional must be a boolean")
    if settings is not None and not isinstance(settings, dict):
        raise StageValidationError("settings must be a dictionary")
    existing_ids = {s["stage_id"] for s in cfg["stages"]}
    if stage_id is None:
        index = 1
        while f"{tool}-{index}" in existing_ids:
            index += 1
        stage_id = f"{tool}-{index}"
    else:
        stage_id = _require_nonempty_str(stage_id, "stage_id")
        if stage_id in existing_ids:
            raise StageValidationError(f"Duplicate stage_id: {stage_id}")
    stage_rec: dict[str, Any] = {
        "stage_id": stage_id,
        "tool": tool,
        "optional": optional,
        "settings": copy.deepcopy(settings) if settings is not None else {},
        "status": "pending",
        "approved": False,
        "verification_status": "unverified",
        "input_sha256": None,
        "output_path": None,
        "output_sha256": None,
        "dimensions": None,
        "seed": None,
        "runtime_revision": "",
        "model_revisions": {},
        "rejection_reason": None,
        "history": [],
    }
    cfg["stages"].append(stage_rec)
    _record_event(cfg, stage_rec, "added", settings=stage_rec["settings"])
    return stage_rec


def reorder_stages(
    cfg: dict[str, Any], ordered_ids: list[str] | tuple[str, ...]
) -> list[str]:
    """Reorder existing stages and invalidate approvals from the earliest moved index."""
    if not isinstance(ordered_ids, (list, tuple)) or not all(
        isinstance(item, str) for item in ordered_ids
    ):
        raise StageValidationError("ordered_ids must be a sequence of stage IDs")
    old_ids = [s["stage_id"] for s in cfg["stages"]]
    if len(ordered_ids) != len(old_ids) or set(ordered_ids) != set(old_ids):
        raise StageValidationError(
            "ordered_ids must be an exact permutation of existing stage IDs"
        )
    by_id = {s["stage_id"]: s for s in cfg["stages"]}
    first_changed: int | None = None
    for idx, (old_id, new_id) in enumerate(zip(old_ids, ordered_ids)):
        if old_id != new_id:
            first_changed = idx
            break
    cfg["stages"] = [by_id[sid] for sid in ordered_ids]
    if first_changed is None:
        return []
    return _invalidate_from(cfg, first_changed, "stage_reordered")


def update_stage_settings(
    cfg: dict[str, Any],
    stage_id: str,
    settings: dict[str, Any],
    *,
    replace: bool = False,
) -> dict[str, Any]:
    """Update one stage's settings and invalidate that stage and downstream approvals."""
    if not isinstance(settings, dict):
        raise StageValidationError("settings must be a dictionary")
    idx = _find_stage_index(cfg, stage_id)
    stage = cfg["stages"][idx]
    previous = copy.deepcopy(stage["settings"])
    if replace:
        stage["settings"] = copy.deepcopy(settings)
    else:
        merged = copy.deepcopy(stage["settings"])
        merged.update(copy.deepcopy(settings))
        stage["settings"] = merged
    _record_event(
        cfg,
        stage,
        "settings_updated",
        previous_settings=previous,
        new_settings=stage["settings"],
    )
    _invalidate_from(cfg, idx, f"upstream_settings_updated:{stage_id}")
    return stage


def approve_stage(
    cfg: dict[str, Any],
    stage_id: str,
    *,
    output_path: str | os.PathLike[str],
    output_sha256: str,
    dimensions: list[int] | tuple[int, int],
    input_sha256: str,
    seed: int | None = None,
    runtime_revision: str = "",
    model_revisions: dict[str, str] | None = None,
    verification_status: str = "verified",
) -> dict[str, Any]:
    """Record an approved output and metadata for one stage."""
    idx = _find_stage_index(cfg, stage_id)
    stage = cfg["stages"][idx]
    out_path_str = _require_nonempty_str(os.fspath(output_path), "output_path")
    out_hash = _require_sha256(output_sha256, "output_sha256")
    in_hash = _require_sha256(input_sha256, "input_sha256")
    dims = _require_dimensions(dimensions)
    if seed is not None and (not _is_int(seed) or seed < 0):
        raise StageValidationError("seed must be a non-negative integer or None")
    if not isinstance(runtime_revision, str):
        raise StageValidationError("runtime_revision must be a string")
    if model_revisions is not None and not isinstance(model_revisions, dict):
        raise StageValidationError("model_revisions must be a dictionary or None")
    status_text = _require_nonempty_str(verification_status, "verification_status")

    previous_output = stage.get("output_sha256")
    was_approved = stage.get("approved") is True
    stage["status"] = "approved"
    stage["approved"] = True
    stage["input_sha256"] = in_hash
    stage["output_path"] = out_path_str
    stage["output_sha256"] = out_hash
    stage["dimensions"] = dims
    stage["seed"] = seed
    stage["runtime_revision"] = runtime_revision
    stage["model_revisions"] = (
        copy.deepcopy(model_revisions) if model_revisions is not None else {}
    )
    stage["verification_status"] = status_text
    stage["rejection_reason"] = None

    _record_event(
        cfg,
        stage,
        "approved",
        input_sha256=in_hash,
        output_path=out_path_str,
        output_sha256=out_hash,
        dimensions=dims,
        seed=seed,
        runtime_revision=runtime_revision,
        model_revisions=stage["model_revisions"],
        verification_status=status_text,
        settings=stage["settings"],
    )
    if was_approved and previous_output != out_hash:
        _invalidate_from(cfg, idx + 1, f"upstream_output_changed:{stage_id}")
    return stage


def reject_stage(cfg: dict[str, Any], stage_id: str, reason: str) -> dict[str, Any]:
    """Reject a stage result and invalidate downstream approvals."""
    idx = _find_stage_index(cfg, stage_id)
    reason_text = _require_nonempty_str(reason, "reason")
    stage = cfg["stages"][idx]
    stage["approved"] = False
    stage["status"] = "rejected"
    stage["verification_status"] = "rejected"
    stage["rejection_reason"] = reason_text
    _record_event(cfg, stage, "rejected", reason=reason_text)
    _invalidate_from(cfg, idx + 1, f"upstream_rejected:{stage_id}")
    return stage


def clear_stage_selection(cfg: dict[str, Any], stage_id: str) -> dict[str, Any]:
    """Clear a stage selection and invalidate downstream approvals without erasing history."""
    idx = _find_stage_index(cfg, stage_id)
    stage = cfg["stages"][idx]
    prev = {
        "output_path": stage.get("output_path"),
        "output_sha256": stage.get("output_sha256"),
        "dimensions": stage.get("dimensions"),
    }
    stage["approved"] = False
    stage["status"] = "pending"
    stage["verification_status"] = "unverified"
    stage["input_sha256"] = None
    stage["output_path"] = None
    stage["output_sha256"] = None
    stage["dimensions"] = None
    stage["rejection_reason"] = None
    _record_event(cfg, stage, "selection_cleared", previous_selection=prev)
    _invalidate_from(cfg, idx + 1, f"upstream_cleared:{stage_id}")
    return stage


def can_resume_stage(
    stage_rec: dict[str, Any],
    *,
    expected_input_sha256: str,
    expected_settings: dict[str, Any],
    verify_output_fn: Callable[[str, str], bool],
) -> bool:
    """Return True only when a stage is verified and matches inputs, settings, and output."""
    if not isinstance(stage_rec, dict) or not callable(verify_output_fn):
        return False
    if stage_rec.get("approved") is not True:
        return False
    if stage_rec.get("status") != "approved":
        return False
    if stage_rec.get("verification_status") != "verified":
        return False
    if (
        not isinstance(expected_input_sha256, str)
        or stage_rec.get("input_sha256") != expected_input_sha256
    ):
        return False
    if not _strict_equal(stage_rec.get("settings"), expected_settings):
        return False
    output_path = stage_rec.get("output_path")
    output_sha256 = stage_rec.get("output_sha256")
    if not isinstance(output_path, str) or not output_path:
        return False
    if not isinstance(output_sha256, str) or not _HEX64_RE.fullmatch(output_sha256):
        return False
    try:
        return verify_output_fn(output_path, output_sha256) is True
    except (StageValidationError, OSError):
        return False


def requires_checkpoint_pause(
    cfg: dict[str, Any],
    stage_id: str,
    *,
    headless: bool = False,
) -> bool:
    """Return True when execution must stop for review before continuing."""
    if not isinstance(headless, bool):
        raise StageValidationError("headless must be a boolean")
    idx = _find_stage_index(cfg, stage_id)
    stage = cfg["stages"][idx]
    if stage.get("approved") is True and stage.get("status") == "approved":
        return False
    return (not headless) or (cfg.get("approval_policy") != "preapproved")


def _validate_roi(box: Any) -> list[int | float]:
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or not all(_is_number(v) for v in box)
    ):
        raise StageValidationError("ROI payload must be four numbers [x1, y1, x2, y2]")
    if box[0] >= box[2] or box[1] >= box[3]:
        raise StageValidationError("ROI coordinates must satisfy x1 < x2 and y1 < y2")
    return [box[0], box[1], box[2], box[3]]


def _validate_landmarks(points: Any) -> list[Any]:
    if not isinstance(points, (list, tuple)) or not points:
        raise StageValidationError(
            "landmarks payload must be a non-empty list of points"
        )
    result: list[Any] = []
    for pt in points:
        if (
            not isinstance(pt, (list, tuple))
            or len(pt) != 2
            or not _is_number(pt[0])
            or not _is_number(pt[1])
        ):
            raise StageValidationError("Each landmark must be a numeric (x, y) pair")
        result.append((pt[0], pt[1]) if isinstance(pt, tuple) else [pt[0], pt[1]])
    return result


def register_spatial_ref(
    cfg: dict[str, Any],
    kind: str,
    ref_id: str,
    *,
    image_sha256: str,
    coord_system: str,
    width: int,
    height: int,
    payload: Any,
) -> dict[str, Any]:
    """Store a spatial reference bound to one image checksum and coordinate system."""
    if kind not in SPATIAL_KINDS:
        raise StageValidationError(f"kind must be one of {SPATIAL_KINDS}")
    clean_id = _require_nonempty_str(ref_id, "ref_id")
    img_hash = _require_sha256(image_sha256, "image_sha256")
    cs = _require_nonempty_str(coord_system, "coord_system")
    w, h = _require_dimensions((width, height))
    if kind == "roi":
        stored_payload: Any = _validate_roi(payload)
    elif kind == "landmarks":
        stored_payload = _validate_landmarks(payload)
    else:
        stored_payload = copy.deepcopy(payload)
    entry: dict[str, Any] = {
        "kind": kind,
        "ref_id": clean_id,
        "image_sha256": img_hash,
        "coord_system": cs,
        "width": w,
        "height": h,
        "status": "valid",
        "payload": stored_payload,
    }
    ledger = cfg.setdefault("spatial_refs", {k: {} for k in SPATIAL_KINDS})
    ledger.setdefault(kind, {})[clean_id] = entry
    return entry


def _mark_stale(
    ref: dict[str, Any],
    op: str,
    new_image_sha256: str,
    *,
    width: int | None = None,
    height: int | None = None,
    reason: str,
) -> dict[str, Any]:
    stale = copy.deepcopy(ref)
    stale["image_sha256"] = new_image_sha256
    stale["source_image_sha256"] = ref.get("image_sha256")
    stale["transform_op"] = op
    if width is not None:
        stale["width"] = width
    if height is not None:
        stale["height"] = height
    stale["status"] = "stale"
    stale["needs_regeneration"] = True
    stale["stale_reason"] = reason
    return stale


def transform_spatial_ref(
    ref: dict[str, Any],
    op: str,
    params: dict[str, Any],
    *,
    new_image_sha256: str,
) -> dict[str, Any]:
    """Transform ROI or landmark coordinates across crop, resize, or outpaint."""
    new_hash = _require_sha256(new_image_sha256, "new_image_sha256")
    if not isinstance(ref, dict):
        raise StageValidationError("ref must be a dictionary")
    old_w, old_h = _require_dimensions((ref.get("width"), ref.get("height")))
    kind = ref.get("kind")
    cs = ref.get("coord_system")
    if ref.get("status") != "valid":
        return _mark_stale(ref, op, new_hash, reason="input_ref_stale")
    if not isinstance(params, dict) or params.get("verified") is False:
        return _mark_stale(ref, op, new_hash, reason="unverified_transform")
    if op not in ("crop", "resize", "outpaint"):
        return _mark_stale(ref, op, new_hash, reason=f"unsupported_op:{op}")
    if cs not in ("pixel", "normalized"):
        return _mark_stale(ref, op, new_hash, reason=f"unsupported_coord_system:{cs}")

    if op == "crop":
        keys = ("x", "y", "width", "height")
        if not all(k in params and _is_int(params[k]) for k in keys):
            return _mark_stale(ref, op, new_hash, reason="invalid_crop_params")
        cx, cy, cw, ch = params["x"], params["y"], params["width"], params["height"]
        if cx < 0 or cy < 0 or cw <= 0 or ch <= 0 or cx + cw > old_w or cy + ch > old_h:
            return _mark_stale(ref, op, new_hash, reason="crop_out_of_bounds")
        new_w, new_h = cw, ch
    elif op == "resize":
        if not (
            "width" in params
            and "height" in params
            and _is_int(params["width"])
            and _is_int(params["height"])
            and params["width"] > 0
            and params["height"] > 0
        ):
            return _mark_stale(ref, op, new_hash, reason="invalid_resize_params")
        new_w, new_h = params["width"], params["height"]
    else:
        keys = ("left", "top", "right", "bottom")
        if not all(k in params and _is_int(params[k]) and params[k] >= 0 for k in keys):
            return _mark_stale(ref, op, new_hash, reason="invalid_outpaint_params")
        new_w = old_w + params["left"] + params["right"]
        new_h = old_h + params["top"] + params["bottom"]

    if kind not in ("roi", "landmarks"):
        return _mark_stale(
            ref,
            op,
            new_hash,
            width=new_w,
            height=new_h,
            reason=f"raster_ref_requires_regeneration:{kind}",
        )

    def to_px(x: float, y: float) -> tuple[float, float]:
        if cs == "normalized":
            return (x * old_w, y * old_h)
        return (x, y)

    def from_px(x: float, y: float) -> tuple[float, float]:
        if cs == "normalized":
            return (x / new_w, y / new_h)
        return (x, y)

    def map_point(x: float, y: float) -> tuple[float, float]:
        px, py = to_px(x, y)
        if op == "crop":
            nx, ny = px - params["x"], py - params["y"]
        elif op == "resize":
            nx, ny = px * (new_w / old_w), py * (new_h / old_h)
        else:
            nx, ny = px + params["left"], py + params["top"]
        return from_px(nx, ny)

    updated = copy.deepcopy(ref)
    updated["image_sha256"] = new_hash
    updated["source_image_sha256"] = ref.get("image_sha256")
    updated["transform_op"] = op
    updated["width"] = new_w
    updated["height"] = new_h

    if kind == "roi":
        x1, y1, x2, y2 = _validate_roi(ref["payload"])
        nx1, ny1 = map_point(x1, y1)
        nx2, ny2 = map_point(x2, y2)
        if op == "crop":
            max_x = 1.0 if cs == "normalized" else new_w
            max_y = 1.0 if cs == "normalized" else new_h
            nx1 = max(0, min(max_x, nx1))
            ny1 = max(0, min(max_y, ny1))
            nx2 = max(0, min(max_x, nx2))
            ny2 = max(0, min(max_y, ny2))
            if nx1 >= nx2 or ny1 >= ny2:
                return _mark_stale(
                    ref,
                    op,
                    new_hash,
                    width=new_w,
                    height=new_h,
                    reason="roi_outside_crop",
                )
        updated["payload"] = [nx1, ny1, nx2, ny2]
        updated["status"] = "valid"
        return updated

    pts = _validate_landmarks(ref["payload"])
    mapped_pts: list[Any] = []
    max_x = 1.0 if cs == "normalized" else new_w
    max_y = 1.0 if cs == "normalized" else new_h
    out_of_bounds = False
    for pt in pts:
        nx, ny = map_point(pt[0], pt[1])
        if op == "crop" and (nx < 0 or ny < 0 or nx > max_x or ny > max_y):
            out_of_bounds = True
        mapped_pts.append((nx, ny) if isinstance(pt, tuple) else [nx, ny])
    if out_of_bounds:
        stale = _mark_stale(
            ref,
            op,
            new_hash,
            width=new_w,
            height=new_h,
            reason="landmarks_outside_crop",
        )
        stale["payload"] = mapped_pts
        return stale
    updated["payload"] = mapped_pts
    updated["status"] = "valid"
    return updated


def check_optional_tool_availability(
    tool: str,
    object_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """Check whether ComfyUI object_info provides all required nodes for a tool."""
    if tool not in SUPPORTED_TOOLS:
        raise StageValidationError(f"Unsupported tool: {tool}")
    available_nodes = set(object_info) if isinstance(object_info, dict) else set()
    required = TOOL_REQUIRED_NODES[tool]
    missing = [node for node in required if node not in available_nodes]
    return {
        "tool": tool,
        "available": len(missing) == 0,
        "missing": missing,
    }


def _extract_node_choices(
    object_info: dict[str, Any],
    node_name: str,
    field_name: str,
) -> list[str] | None:
    node = object_info.get(node_name)
    if not isinstance(node, dict):
        return None
    inputs = node.get("input")
    if not isinstance(inputs, dict):
        return None
    for bucket in ("required", "optional"):
        section = inputs.get(bucket)
        if isinstance(section, dict) and field_name in section:
            spec = section[field_name]
            if isinstance(spec, (list, tuple)) and spec:
                first = spec[0]
                # V3 io.Combo.Input publishes options in the widget metadata.
                if first == "COMBO":
                    if len(spec) < 2 or not isinstance(spec[1], dict):
                        return None
                    first = spec[1].get("options")
                    if not isinstance(first, (list, tuple)):
                        return None
                if isinstance(first, (list, tuple)):
                    return [item for item in first if isinstance(item, str)]
                if all(isinstance(item, str) for item in spec):
                    return list(spec)
    return None


def resolve_kandinsky_aliases(
    object_info: dict[str, Any],
    model_name: str,
    vae_name: str,
) -> dict[str, str]:
    """Verify Kandinsky checkpoint and VAE aliases against ComfyUI object_info."""
    clean_model = _require_nonempty_str(model_name, "model_name")
    clean_vae = _require_nonempty_str(vae_name, "vae_name")
    if not isinstance(object_info, dict):
        raise StageValidationError("object_info must be a dictionary")

    loader_models = _extract_node_choices(
        object_info, "KandinskyImageSR2Loader", "model_name"
    )
    diff_models_raw = object_info.get("diffusion_models")
    diffusion_models = (
        [item for item in diff_models_raw if isinstance(item, str)]
        if isinstance(diff_models_raw, (list, tuple, set))
        else None
    )
    if loader_models is None and diffusion_models is None:
        raise StageValidationError(
            "object_info has no KandinskyImageSR2Loader or diffusion_models choices"
        )
    if diffusion_models is not None and clean_model not in diffusion_models:
        raise StageValidationError(
            f"Kandinsky model alias not found in diffusion_models: {clean_model}"
        )
    if loader_models is not None and clean_model not in loader_models:
        raise StageValidationError(
            f"Kandinsky model alias not listed by KandinskyImageSR2Loader: {clean_model}"
        )

    vae_choices = _extract_node_choices(object_info, "VAELoader", "vae_name")
    if vae_choices is None:
        raw_vae = object_info.get("vae")
        if isinstance(raw_vae, (list, tuple, set)):
            vae_choices = [item for item in raw_vae if isinstance(item, str)]
    if vae_choices is None or clean_vae not in vae_choices:
        raise StageValidationError(f"VAE alias not listed by VAELoader: {clean_vae}")

    return {
        "model_name": clean_model,
        "vae_name": clean_vae,
        "model_source": (
            "diffusion_models"
            if diffusion_models is not None
            else "KandinskyImageSR2Loader"
        ),
        "vae_source": "VAELoader",
        "node_revision": PINNED_KANDINSKY_NODE_REV,
    }


def _build_gnm_branch_prompt(
    image_name: str,
    roi: list[int | float] | None,
    gnm_compat: dict[str, str],
    recon_settings: dict[str, Any],
    filename_prefix: str,
) -> dict[str, dict[str, Any]]:
    inputs: dict[str, Any] = {
        "image": ["1", 0],
        "model_name": gnm_compat["model"],
        "source": gnm_compat["source"],
    }
    inputs.update(copy.deepcopy(recon_settings))
    if roi is not None:
        inputs["roi"] = list(roi)
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {"class_type": gnm_compat["node"], "inputs": inputs},
        "3": {
            "class_type": "SaveImage",
            "inputs": {"images": ["2", 0], "filename_prefix": filename_prefix},
        },
    }


def build_stage_prompt(
    stage_rec: dict[str, Any],
    upstream_image_name: str,
    *,
    object_info: dict[str, Any] | None = None,
    gnm_verified: bool = False,
    gnm_compat: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ComfyUI API prompt or paired GNM spec for one stage record."""
    if not isinstance(stage_rec, dict):
        raise StageValidationError("stage_rec must be a dictionary")
    tool = stage_rec.get("tool")
    if tool not in SUPPORTED_TOOLS:
        raise StageValidationError(f"Unsupported tool: {tool}")
    stage_id = _require_nonempty_str(stage_rec.get("stage_id", tool), "stage_id")
    image_name = _require_basename(upstream_image_name, "upstream_image_name")
    settings = stage_rec.get("settings") or {}
    if not isinstance(settings, dict):
        raise StageValidationError("stage settings must be a dictionary")
    prefix = _require_nonempty_str(
        settings.get("filename_prefix", stage_id), "filename_prefix"
    )

    if tool == "gnm_reconstruct":
        if (
            gnm_verified is not True
            or not isinstance(gnm_compat, dict)
            or gnm_compat.get("verified") is False
            or not all(
                isinstance(gnm_compat.get(k), str) and gnm_compat[k].strip()
                for k in ("source", "model", "node")
            )
        ):
            raise StageHoldError("GNM compatibility remains unverified")
        if object_info is not None and gnm_compat["node"] not in object_info:
            raise StageValidationError(
                f"GNM node missing from object_info: {gnm_compat['node']}"
            )
        baseline_image = _require_basename(
            settings.get("baseline_image", image_name), "baseline_image"
        )
        upscaled_image = _require_basename(
            settings.get("upscaled_image", image_name), "upscaled_image"
        )
        baseline_roi = (
            _validate_roi(settings["baseline_roi"])
            if settings.get("baseline_roi") is not None
            else None
        )
        upscaled_roi = (
            _validate_roi(settings["upscaled_roi"])
            if settings.get("upscaled_roi") is not None
            else None
        )
        if baseline_roi is not None and upscaled_roi is None and "scale" in settings:
            scale = settings["scale"]
            if not _is_number(scale) or scale <= 0:
                raise StageValidationError("scale must be a positive number")
            upscaled_roi = [coord * scale for coord in baseline_roi]
        recon_settings = copy.deepcopy(
            settings.get("reconstruction_settings")
            or {
                "seed": settings.get("seed", 0),
                "iterations": settings.get("iterations", 100),
                "camera_fov": settings.get("camera_fov", 50.0),
            }
        )
        compat_meta = {
            "source": gnm_compat["source"],
            "model": gnm_compat["model"],
            "node": gnm_compat["node"],
        }
        return {
            "mode": "paired_comparison",
            "compat": compat_meta,
            "reconstruction_settings": copy.deepcopy(recon_settings),
            "baseline_crop": {
                "label": "baseline_crop",
                "image": baseline_image,
                "roi": baseline_roi,
                "reconstruction_settings": copy.deepcopy(recon_settings),
                "prompt": _build_gnm_branch_prompt(
                    baseline_image,
                    baseline_roi,
                    compat_meta,
                    recon_settings,
                    f"{prefix}_baseline_crop",
                ),
            },
            "kandinsky_upscaled": {
                "label": "kandinsky_upscaled",
                "image": upscaled_image,
                "roi": upscaled_roi,
                "reconstruction_settings": copy.deepcopy(recon_settings),
                "prompt": _build_gnm_branch_prompt(
                    upscaled_image,
                    upscaled_roi,
                    compat_meta,
                    recon_settings,
                    f"{prefix}_kandinsky_upscaled",
                ),
            },
        }

    if object_info is not None:
        avail = check_optional_tool_availability(tool, object_info)
        if not avail["available"]:
            raise StageValidationError(
                f"Tool {tool} missing required ComfyUI nodes: {avail['missing']}"
            )

    if tool == "super_resolution":
        node_rev = settings.get("node_revision", PINNED_KANDINSKY_NODE_REV)
        if node_rev != PINNED_KANDINSKY_NODE_REV:
            raise StageValidationError(
                f"Kandinsky node_revision must match pinned {PINNED_KANDINSKY_NODE_REV[:7]}"
            )
        model_name = _require_nonempty_str(settings.get("model_name"), "model_name")
        vae_name = _require_nonempty_str(settings.get("vae_name"), "vae_name")
        scale = settings.get("scale", 2)
        creativity = settings.get("creativity", 2)
        if object_info is not None:
            resolve_kandinsky_aliases(object_info, model_name, vae_name)
        kandinsky_graph = _import_sibling("kandinsky_graph")
        prompt: dict[str, dict[str, Any]] = {
            "1": {"class_type": "LoadImage", "inputs": {"image": image_name}}
        }
        try:
            out_link = kandinsky_graph.add_upscale(
                prompt,
                ["1", 0],
                model_name=model_name,
                vae_name=vae_name,
                scale=scale,
                creativity=creativity,
            )
        except ValueError as exc:
            raise StageValidationError(str(exc)) from exc
        for node in prompt.values():
            if node["class_type"] in (
                "KandinskyImageSR2Loader",
                "KandinskyImageSR2Upscale",
            ):
                node["_meta"] = {
                    "title": node["class_type"],
                    "node_revision": PINNED_KANDINSKY_NODE_REV,
                }
        save_id = str(int(out_link[0]) + 1)
        prompt[save_id] = {
            "class_type": "SaveImage",
            "inputs": {"images": out_link, "filename_prefix": prefix},
        }
        return prompt

    if tool == "subject_extract":
        character_batch = _import_sibling("character_batch")
        prompt = character_batch.detect(image_name, prefix)
        if "query" in settings:
            prompt["38"]["inputs"]["text"] = _require_nonempty_str(
                settings["query"], "query"
            )
        if "threshold" in settings:
            prompt["40"]["inputs"]["threshold"] = settings["threshold"]
        if "refine_iterations" in settings:
            prompt["40"]["inputs"]["refine_iterations"] = settings["refine_iterations"]
        return prompt

    if tool == "krea_edit":
        krea_edit = _import_sibling("krea_edit")
        allowed = (
            "second_image",
            "width",
            "height",
            "ref_boost",
            "grounding_px",
            "fit_mode",
            "lora_filename",
            "lora_strength",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "seed",
        )
        kwargs = {k: settings[k] for k in allowed if k in settings}
        instruction = settings.get("instruction", "Edit the image.")
        try:
            return krea_edit.build_graph(
                source_image=image_name,
                instruction=instruction,
                filename_prefix=prefix,
                **kwargs,
            )
        except (ValueError, TypeError) as exc:
            raise StageValidationError(str(exc)) from exc

    if tool == "inpaint":
        mask_image = _require_basename(
            settings.get("mask_image", "mask.png"), "mask_image"
        )
        seed = settings.get("seed", 1)
        if not _is_int(seed) or seed < 0:
            raise StageValidationError("seed must be a non-negative integer")
        return {
            "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "2": {
                "class_type": "LoadImageMask",
                "inputs": {
                    "image": mask_image,
                    "channel": settings.get("mask_channel", "red"),
                },
            },
            "3": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {
                    "ckpt_name": settings.get("ckpt_name", "inpaint_model.safetensors")
                },
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["3", 1], "text": settings.get("prompt", "")},
            },
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "clip": ["3", 1],
                    "text": settings.get("negative_prompt", ""),
                },
            },
            "6": {
                "class_type": "VAEEncodeForInpaint",
                "inputs": {
                    "pixels": ["1", 0],
                    "vae": ["3", 2],
                    "mask": ["2", 0],
                    "grow_mask_by": settings.get("grow_mask_by", 6),
                },
            },
            "7": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["3", 0],
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "latent_image": ["6", 0],
                    "seed": seed,
                    "steps": settings.get("steps", 20),
                    "cfg": settings.get("cfg", 7.0),
                    "sampler_name": settings.get("sampler_name", "euler"),
                    "scheduler": settings.get("scheduler", "normal"),
                    "denoise": settings.get("denoise", 1.0),
                },
            },
            "8": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["7", 0], "vae": ["3", 2]},
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {"images": ["8", 0], "filename_prefix": prefix},
            },
        }

    if tool == "outpaint":
        sides = {
            side: settings.get(side, 64) for side in ("left", "top", "right", "bottom")
        }
        if not all(_is_int(v) and v >= 0 for v in sides.values()):
            raise StageValidationError(
                "outpaint padding values must be non-negative ints"
            )
        seed = settings.get("seed", 1)
        if not _is_int(seed) or seed < 0:
            raise StageValidationError("seed must be a non-negative integer")
        return {
            "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "2": {
                "class_type": "ImagePadForOutpaint",
                "inputs": {
                    "image": ["1", 0],
                    **sides,
                    "feathering": settings.get("feathering", 40),
                },
            },
            "3": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {
                    "ckpt_name": settings.get("ckpt_name", "outpaint_model.safetensors")
                },
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["3", 1], "text": settings.get("prompt", "")},
            },
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "clip": ["3", 1],
                    "text": settings.get("negative_prompt", ""),
                },
            },
            "6": {
                "class_type": "VAEEncodeForInpaint",
                "inputs": {
                    "pixels": ["2", 0],
                    "vae": ["3", 2],
                    "mask": ["2", 1],
                    "grow_mask_by": settings.get("grow_mask_by", 6),
                },
            },
            "7": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["3", 0],
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "latent_image": ["6", 0],
                    "seed": seed,
                    "steps": settings.get("steps", 20),
                    "cfg": settings.get("cfg", 7.0),
                    "sampler_name": settings.get("sampler_name", "euler"),
                    "scheduler": settings.get("scheduler", "normal"),
                    "denoise": settings.get("denoise", 1.0),
                },
            },
            "8": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["7", 0], "vae": ["3", 2]},
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {"images": ["8", 0], "filename_prefix": prefix},
            },
        }

    if tool == "face_landmarks":
        max_faces = settings.get("max_faces", 4)
        min_conf = settings.get("min_confidence", 0.5)
        if not _is_int(max_faces) or max_faces <= 0:
            raise StageValidationError("max_faces must be a positive integer")
        if not _is_number(min_conf) or not 0.0 <= min_conf <= 1.0:
            raise StageValidationError("min_confidence must be between 0 and 1")
        return {
            "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "2": {
                "class_type": settings.get("node_class", "FaceLandmarksDetect"),
                "inputs": {
                    "image": ["1", 0],
                    "max_faces": max_faces,
                    "min_confidence": min_conf,
                    "select_index": settings.get("select_index", 0),
                },
            },
            "3": {
                "class_type": "SaveImage",
                "inputs": {"images": ["2", 0], "filename_prefix": prefix},
            },
        }

    reference = _require_basename(
        settings.get("reference_image", "reference.png"), "reference_image"
    )
    mask = _require_basename(settings.get("mask_image", "mask.png"), "mask_image")
    caption = _require_nonempty_str(
        settings.get(
            "caption",
            "Edit the selected subject in image one to match image two.",
        ),
        "caption",
    )
    seed = settings.get("seed", 1)
    if not _is_int(seed) or not 0 <= seed < 2**63:
        raise StageValidationError("seed must be a non-negative 63-bit integer")
    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": settings.get("unet_name", "ideogram_model.safetensors"),
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": settings.get("clip_name", "ideogram_clip.safetensors"),
                "type": "ideogram4",
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": settings.get("vae_name", "ideogram_vae.safetensors")
            },
        },
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "5": {"class_type": "LoadImage", "inputs": {"image": reference}},
        "6": {
            "class_type": "LoadImageMask",
            "inputs": {"image": mask, "channel": "red"},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": caption},
        },
        "8": {
            "class_type": "ReferenceMultiLatent",
            "inputs": {
                "positive": ["7", 0],
                "vae": ["3", 0],
                "images.image0": ["4", 0],
                "images.image1": ["5", 0],
                "resolution": "keep resolution",
            },
        },
        "9": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["1", 0], "conditioning": ["8", 0]},
        },
        "10": {"class_type": "GetImageSize", "inputs": {"image": ["4", 0]}},
        "11": {
            "class_type": "Ideogram4Scheduler",
            "inputs": {
                "steps": settings.get("steps", 12),
                "width": ["10", 0],
                "height": ["10", 1],
                "mu": 1.25,
                "std": 2.25,
                "alpha": 0.25,
            },
        },
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "13": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "14": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["13", 0],
                "guider": ["9", 0],
                "sampler": ["12", 0],
                "sigmas": ["11", 0],
                "latent_image": ["8", 2],
            },
        },
        "15": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["14", 0], "vae": ["3", 0]},
        },
        "16": {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": ["4", 0],
                "source": ["15", 0],
                "x": 0,
                "y": 0,
                "resize_source": True,
                "mask": ["6", 0],
            },
        },
        "72": {
            "class_type": "SaveImage",
            "inputs": {"images": ["16", 0], "filename_prefix": prefix},
        },
    }


def verify_immutable_source(
    path: str | os.PathLike[str],
    expected_sha256: str,
) -> bool:
    """Confirm that the source image file exists, is not a symlink, and matches SHA-256."""
    expected = _require_sha256(expected_sha256, "expected_sha256")
    file_path = Path(path)
    if file_path.is_symlink() or not file_path.is_file():
        raise StageValidationError(f"Source file missing or symlink: {file_path}")
    with file_path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise StageValidationError(
            f"Immutable source SHA-256 changed: expected {expected}, got {actual}"
        )
    return True


def _is_visible_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and not path.is_symlink()
        and not path.name.startswith(".")
        and not path.name.startswith("_")
    )


def _has_marker(directory: Path, collection: str) -> bool:
    return any(
        (directory / marker).exists() for marker in _COLLECTION_MARKERS[collection]
    )


def _resolve_collection_in_root(
    root: Path,
    collection: str,
    named_candidates: tuple[Path, ...],
    *,
    scan_root: Path | None,
    default_path: Path,
) -> Path:
    candidates: list[Path] = []
    seen: set[Path] = set()
    for cand in named_candidates:
        if _is_visible_dir(cand):
            resolved = cand.resolve()
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(cand)
    if scan_root is not None and _is_visible_dir(scan_root):
        for child in sorted(scan_root.iterdir()):
            if _is_visible_dir(child) and _has_marker(child, collection):
                resolved = child.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(child)

    if not candidates:
        return default_path
    if len(candidates) == 1:
        return candidates[0]

    active = [c for c in candidates if (c / _ACTIVE_MARKER).is_file()]
    if len(active) == 1:
        return active[0]
    if len(active) > 1:
        raise StageHoldError(
            f"Ambiguous duplicate active markers for {collection}: {[str(c) for c in active]}"
        )

    marked = [c for c in candidates if _has_marker(c, collection)]
    if len(marked) > 1:
        raise StageHoldError(
            f"Ambiguous duplicate marked collections for {collection}: {[str(c) for c in marked]}"
        )
    if len(marked) == 1:
        return marked[0]
    raise StageHoldError(
        f"Ambiguous duplicate unmarked collections for {collection}: {[str(c) for c in candidates]}"
    )


def _normalize_layout_hint(layout_hint: str | None) -> str | None:
    if layout_hint is None:
        return None
    mapping = {
        "legacy": "legacy",
        "colab-data": "colab-data",
        "colab_data": "colab-data",
        "unified": "unified",
        "comfyui": "unified",
        "mydrive/comfyui": "unified",
        "mydrive_comfyui": "unified",
    }
    key = layout_hint.strip().lower() if isinstance(layout_hint, str) else ""
    if key not in mapping:
        raise StageValidationError(f"Unsupported layout_hint: {layout_hint}")
    return mapping[key]


def resolve_drive_layout(
    mount_root: str | os.PathLike[str],
    *,
    layout_hint: str | None = None,
) -> dict[str, str]:
    """Resolve Drive collection roots across legacy, colab-data, and unified layouts."""
    base = Path(mount_root)
    if not base.is_dir():
        raise StageValidationError(f"Drive mount root does not exist: {base}")
    mydrive = base / "MyDrive" if (base / "MyDrive").is_dir() else base
    hint = _normalize_layout_hint(layout_hint)

    colab_data = mydrive / "colab-data"
    comfy_root = mydrive / "ComfyUI"

    legacy_present = {
        "qwen_loras": any(
            _is_visible_dir(mydrive / n) for n in ("qwen-loras", "loras")
        ),
        "qwen_models": any(
            _is_visible_dir(mydrive / n) for n in ("qwen-models", "models")
        ),
        "ideogram": _is_visible_dir(mydrive / "Ideogram"),
        "comfyui": _is_visible_dir(comfy_root),
    }
    colab_present = {
        "qwen_loras": _is_visible_dir(colab_data)
        and (
            any(_is_visible_dir(colab_data / n) for n in ("qwen-loras", "loras"))
            or any(
                _is_visible_dir(c) and _has_marker(c, "qwen_loras")
                for c in colab_data.iterdir()
            )
        ),
        "qwen_models": _is_visible_dir(colab_data)
        and (
            any(_is_visible_dir(colab_data / n) for n in ("qwen-models", "models"))
            or any(
                _is_visible_dir(c) and _has_marker(c, "qwen_models")
                for c in colab_data.iterdir()
            )
        ),
        "ideogram": _is_visible_dir(colab_data / "Ideogram"),
        "comfyui": _is_visible_dir(colab_data / "ComfyUI"),
    }
    unified_signals = _is_visible_dir(comfy_root) and any(
        _is_visible_dir(p)
        for p in (
            comfy_root / "Ideogram",
            comfy_root / "models" / "loras",
            comfy_root / "qwen-loras",
            comfy_root / "qwen-models",
        )
    )

    if hint is None:
        overlap = [
            name
            for name in ("qwen_loras", "qwen_models", "ideogram", "comfyui")
            if legacy_present[name] and colab_present[name]
        ]
        if overlap:
            raise StageHoldError(
                f"Ambiguous duplicate Drive collections across legacy and colab-data: {overlap}"
            )
        has_legacy_non_comfy = any(
            legacy_present[k] for k in ("qwen_loras", "qwen_models", "ideogram")
        )
        has_colab = _is_visible_dir(colab_data) and any(colab_present.values())
        if has_legacy_non_comfy and has_colab:
            raise StageHoldError(
                "Ambiguous Drive layout: both legacy and colab-data trees exist"
            )
        if has_legacy_non_comfy and any(
            _is_visible_dir(p)
            for p in (
                comfy_root / "Ideogram",
                comfy_root / "qwen-loras",
                comfy_root / "qwen-models",
            )
        ):
            raise StageHoldError(
                "Ambiguous Drive layout: both legacy and unified ComfyUI collections exist"
            )
        if has_colab:
            layout = "colab-data"
        elif has_legacy_non_comfy:
            layout = "legacy"
        elif unified_signals:
            layout = "unified"
        elif legacy_present["comfyui"]:
            layout = "legacy"
        else:
            layout = "colab-data"
    else:
        layout = hint

    if layout == "legacy":
        paths = {
            "qwen_loras": _resolve_collection_in_root(
                mydrive,
                "qwen_loras",
                (mydrive / "qwen-loras", mydrive / "loras"),
                scan_root=mydrive,
                default_path=mydrive / "qwen-loras",
            ),
            "qwen_models": _resolve_collection_in_root(
                mydrive,
                "qwen_models",
                (mydrive / "qwen-models", mydrive / "models"),
                scan_root=mydrive,
                default_path=mydrive / "qwen-models",
            ),
            "ideogram": _resolve_collection_in_root(
                mydrive,
                "ideogram",
                (mydrive / "Ideogram",),
                scan_root=None,
                default_path=mydrive / "Ideogram",
            ),
            "comfyui": _resolve_collection_in_root(
                mydrive,
                "comfyui",
                (comfy_root,),
                scan_root=None,
                default_path=comfy_root,
            ),
        }
    elif layout == "colab-data":
        paths = {
            "qwen_loras": _resolve_collection_in_root(
                colab_data,
                "qwen_loras",
                (colab_data / "qwen-loras", colab_data / "loras"),
                scan_root=colab_data,
                default_path=colab_data / "loras",
            ),
            "qwen_models": _resolve_collection_in_root(
                colab_data,
                "qwen_models",
                (colab_data / "qwen-models", colab_data / "models"),
                scan_root=colab_data,
                default_path=colab_data / "models",
            ),
            "ideogram": _resolve_collection_in_root(
                colab_data,
                "ideogram",
                (colab_data / "Ideogram",),
                scan_root=None,
                default_path=colab_data / "Ideogram",
            ),
            "comfyui": _resolve_collection_in_root(
                colab_data,
                "comfyui",
                (colab_data / "ComfyUI",),
                scan_root=None,
                default_path=colab_data / "ComfyUI",
            ),
        }
    else:
        paths = {
            "qwen_loras": _resolve_collection_in_root(
                comfy_root,
                "qwen_loras",
                (
                    comfy_root / "models" / "loras",
                    comfy_root / "qwen-loras",
                    comfy_root / "loras",
                ),
                scan_root=comfy_root,
                default_path=comfy_root / "models" / "loras",
            ),
            "qwen_models": _resolve_collection_in_root(
                comfy_root,
                "qwen_models",
                (comfy_root / "models", comfy_root / "qwen-models"),
                scan_root=None,
                default_path=comfy_root / "models",
            ),
            "ideogram": _resolve_collection_in_root(
                comfy_root,
                "ideogram",
                (comfy_root / "Ideogram",),
                scan_root=None,
                default_path=comfy_root / "Ideogram",
            ),
            "comfyui": comfy_root,
        }

    return {
        "layout": layout,
        "mount_root": str(mydrive),
        "qwen_loras": str(paths["qwen_loras"]),
        "qwen_models": str(paths["qwen_models"]),
        "ideogram": str(paths["ideogram"]),
        "comfyui": str(paths["comfyui"]),
        "ideogram_results": str(paths["ideogram"] / "Results"),
    }


def _redact_string(text: str) -> str:
    redacted = _URL_CRED_RE.sub(r"\1[REDACTED]@", text)
    redacted = _AUTH_SCHEME_RE.sub(r"\1 [REDACTED]", redacted)
    redacted = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", redacted)
    redacted = _PREFIX_TOKEN_RE.sub("[REDACTED]", redacted)
    return redacted


def sanitize_held_text(text: str, *, max_len: int = 160) -> str:
    """Return a single-line redacted summary without secrets or host paths."""
    if not isinstance(text, str):
        return ""
    redacted = _redact_string(text)
    redacted = _PATH_TOKEN_RE.sub("[PATH]", redacted)
    collapsed = " ".join(redacted.split())
    if len(collapsed) > max_len:
        return collapsed[: max_len - 3] + "..."
    return collapsed


def redact_event_log(record: Any) -> Any:
    """Return a deep copy of a log record with secret keys and values masked."""
    if isinstance(record, dict):
        cleaned: dict[Any, Any] = {}
        for key, value in record.items():
            if isinstance(key, str) and _SECRET_KEY_RE.search(key):
                cleaned[key] = "[REDACTED]"
            else:
                cleaned[key] = redact_event_log(value)
        return cleaned
    if isinstance(record, list):
        return [redact_event_log(item) for item in record]
    if isinstance(record, tuple):
        return tuple(redact_event_log(item) for item in record)
    if isinstance(record, str):
        return _redact_string(record)
    return record


def build_run_manifest(
    cfg: dict[str, Any],
    *,
    outputs: list[dict[str, Any]] | dict[str, dict[str, Any]],
    node_revision: str = PINNED_KANDINSKY_NODE_REV,
) -> dict[str, Any]:
    """Build a Drive-persistence-compatible JSON manifest for a run."""
    run_name = cfg.get("run_name")
    if not isinstance(run_name, str) or not _RUN_NAME_RE.fullmatch(run_name):
        raise StageValidationError(
            "run_name must match colab_persistence batch name rules"
        )
    source = cfg.get("source") or {}
    source_sha = _require_sha256(source.get("sha256"), "source.sha256")
    rev = _require_nonempty_str(node_revision, "node_revision")

    raw_outputs: list[dict[str, Any]]
    if isinstance(outputs, dict):
        raw_outputs = [{"stage_id": sid, **info} for sid, info in outputs.items()]
    elif isinstance(outputs, list):
        raw_outputs = list(outputs)
    else:
        raise StageValidationError("outputs must be a list or dictionary")

    normalized_outputs: list[dict[str, Any]] = []
    for item in raw_outputs:
        if not isinstance(item, dict):
            raise StageValidationError("each output entry must be a dictionary")
        out_path = _require_nonempty_str(
            item.get("output_path") or item.get("path"), "output_path"
        )
        out_sha = _require_sha256(
            item.get("output_sha256") or item.get("sha256"), "output_sha256"
        )
        entry: dict[str, Any] = {
            "stage_id": item.get("stage_id", ""),
            "path": out_path,
            "sha256": out_sha,
        }
        if "size" in item:
            entry["size"] = item["size"]
        if "dimensions" in item and item["dimensions"] is not None:
            entry["dimensions"] = _require_dimensions(item["dimensions"])
        normalized_outputs.append(entry)

    models: list[dict[str, Any]] = []
    stage_summaries: list[dict[str, Any]] = []
    for stage in cfg.get("stages", []):
        st_settings = copy.deepcopy(stage.get("settings") or {})
        model_entry: dict[str, Any] = {
            "stage_id": stage["stage_id"],
            "tool": stage["tool"],
            "model_revisions": copy.deepcopy(stage.get("model_revisions") or {}),
        }
        for key in ("model_name", "vae_name", "unet_name", "clip_name", "ckpt_name"):
            if key in st_settings:
                model_entry[key] = st_settings[key]
        models.append(model_entry)
        stage_summaries.append(
            {
                "stage_id": stage["stage_id"],
                "tool": stage["tool"],
                "optional": stage.get("optional", False),
                "status": stage.get("status", "pending"),
                "approved": stage.get("approved", False),
                "verification_status": stage.get("verification_status", "unverified"),
                "input_sha256": stage.get("input_sha256"),
                "output_path": stage.get("output_path"),
                "output_sha256": stage.get("output_sha256"),
                "dimensions": stage.get("dimensions"),
                "seed": stage.get("seed"),
                "runtime_revision": stage.get("runtime_revision", ""),
                "model_revisions": copy.deepcopy(stage.get("model_revisions") or {}),
                "settings": st_settings,
            }
        )

    config_digest = hashlib.sha256(
        json.dumps(
            {
                "schema_version": cfg.get("schema_version", SCHEMA_VERSION),
                "source_sha256": source_sha,
                "stages": [
                    {
                        "stage_id": s["stage_id"],
                        "tool": s["tool"],
                        "settings": s["settings"],
                    }
                    for s in stage_summaries
                ],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_name": run_name,
        "results_subpath": f"Results/{run_name}",
        "approval_policy": cfg.get("approval_policy", "interactive"),
        "config_sha256": config_digest,
        "node_revision": rev,
        "source": {
            "path": source.get("path", ""),
            "sha256": source_sha,
            "immutable": True,
        },
        "models": models,
        "stages": stage_summaries,
        "outputs": normalized_outputs,
        "persistence": {
            "verifier": "colab_persistence.verify",
            "results_dir_name": run_name,
            "verified_via_drive_api": False,
        },
    }
    return redact_event_log(manifest)
