"""Stage-batched patient photo triage, compliance framing, and generation pipeline.

Helper module only (no ``TAB_ID``), so ``app.py`` does not register it as a tab.
Heavy GPU libraries (``torch``, ``ultralytics``, ``onnxruntime``, ``diffusers``,
``cv2``) are never imported at module import time; all Vision Lab model hooks
are loaded lazily inside ``default_vision_lab_backends()``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

OUTPUT_SPECS: dict[str, str] = {
    "passport_sg": "1. Singapore Passport face (400×514, non-generative)",
    "portrait_upper": (
        "2. Upper-body portrait (generic attire, remove tattoos/jewelry)"
    ),
    "side_left": "3a. Side view left",
    "side_right": "3b. Side view right",
    "full_front": "4a. Full body front view",
    "full_side": "4b. Full body side view",
    "full_back": "4c. Full body back view",
}

EXPOSED_ANATOMY_CLASSES: frozenset[str] = frozenset(
    {
        "FEMALE_BREAST_EXPOSED",
        "MALE_BREAST_EXPOSED",
        "BELLY_EXPOSED",
        "BUTTOCKS_EXPOSED",
        "FEMALE_GENITALIA_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
        "ANUS_EXPOSED",
    }
)

MIN_AGE_SAFETY_FLOOR: float = 18.0
SG_PASSPORT_SIZE: tuple[int, int] = (400, 514)

DEFAULT_ATTIRE_PROMPT: str = (
    "Plain neat collared button-down shirt in neutral navy or light grey, "
    "clean neutral light-grey studio backdrop, remove all visible tattoos and "
    "jewelry, natural even studio lighting, preserve the person's exact facial "
    "identity and age."
)

MULTI_PERSON_POLICIES: tuple[str, ...] = (
    "isolate_elderly",
    "review_all_multi",
    "skip_multi",
)

GENERATOR_BACKENDS: tuple[str, ...] = ("dry_run", "qwen", "ideogram")

OUTPUT_FILENAMES: dict[str, str] = {
    "passport_sg": "01_passport_ica_400x514.png",
    "attire_prepass": "00_attire_prepass.png",
    "portrait_upper": "02_portrait_upper_generic.png",
    "side_left": "03a_side_left.png",
    "side_right": "03b_side_right.png",
    "full_front": "04a_full_front.png",
    "full_side": "04b_full_side.png",
    "full_back": "04c_full_back.png",
}

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_OUTPUT_KEYS = frozenset(OUTPUT_SPECS.keys())
_DRY_RUN_SIZES: dict[str, tuple[int, int]] = {
    "attire_prepass": (768, 1024),
    "portrait_upper": (768, 960),
    "side_left": (768, 960),
    "side_right": (768, 960),
    "full_front": (640, 1024),
    "full_side": (640, 1024),
    "full_back": (640, 1024),
}


def _safe_name(raw: str, fallback: str = "item") -> str:
    """Sanitize a filename segment to a safe single basename."""
    base = Path(str(raw)).name
    cleaned = _SAFE_SEGMENT_RE.sub("_", base).strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned


def _safe_output_path(output_root: Path, *segments: str) -> Path:
    """Resolve a path strictly inside ``output_root`` or raise ``ValueError``."""
    root = output_root.resolve()
    clean_parts = [_safe_name(seg) for seg in segments]
    candidate = root.joinpath(*clean_parts).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Output path escapes output_dir: {candidate}")
    return candidate


def _open_rgb_safe(raw_path: str | Path) -> Image.Image:
    """Open an image file upright (EXIF transposed) as RGB."""
    resolved = Path(os.path.realpath(str(raw_path)))
    with Image.open(resolved) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _validate_policy(policy: str) -> str:
    if policy not in MULTI_PERSON_POLICIES:
        raise ValueError(
            f"Unsupported multi_person_policy {policy!r}; "
            f"expected one of {MULTI_PERSON_POLICIES}."
        )
    return policy


def _validate_backend(backend: str) -> str:
    if backend not in GENERATOR_BACKENDS:
        raise ValueError(
            f"Unsupported generator_backend {backend!r}; "
            f"expected one of {GENERATOR_BACKENDS}."
        )
    return backend


def _require_consent(config: WorkflowConfig) -> None:
    if config.consent_confirmed is not True:
        raise ValueError(
            "Patient consent must be confirmed before running batch photo processing."
        )


def _match_person_box(
    people_boxes: Sequence[Sequence[int]],
    face_box_xywh: Sequence[int] | None,
) -> list[int] | None:
    """Find the person box (xyxy) containing the face center, or best overlap."""
    if not people_boxes or face_box_xywh is None or len(face_box_xywh) != 4:
        return None
    fx, fy, fw, fh = (float(v) for v in face_box_xywh)
    fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
    fx2, fy2 = fx + fw, fy + fh

    containing: list[tuple[float, list[int]]] = []
    overlaps: list[tuple[float, list[int]]] = []
    for raw in people_boxes:
        if len(raw) != 4:
            continue
        px1, py1, px2, py2 = (round(float(v)) for v in raw)
        area = max(1.0, float((px2 - px1) * (py2 - py1)))
        if px1 <= fcx <= px2 and py1 <= fcy <= py2:
            containing.append((area, [px1, py1, px2, py2]))
        ix = max(0.0, min(fx2, px2) - max(fx, px1))
        iy = max(0.0, min(fy2, py2) - max(fy, py1))
        inter = ix * iy
        if inter > 0.0:
            overlaps.append((inter, [px1, py1, px2, py2]))

    if containing:
        containing.sort(key=lambda pair: pair[0])
        return containing[0][1]
    if overlaps:
        overlaps.sort(key=lambda pair: -pair[0])
        return overlaps[0][1]
    return None


@dataclass
class WorkflowConfig:
    consent_confirmed: bool = False
    min_age: float = 55.0
    max_age: float | None = None
    multi_person_policy: str = "isolate_elderly"
    flag_exposed_anatomy: bool = True
    exposed_threshold: float = 0.30
    outputs_requested: tuple[str, ...] = field(
        default_factory=lambda: tuple(OUTPUT_SPECS.keys())
    )
    attire_prompt: str = DEFAULT_ATTIRE_PROMPT
    generator_backend: str = "dry_run"
    auto_generate_clean: bool = False
    consent_id: str = ""
    consent_timestamp: str = ""
    consent_source: str = ""
    consent_operator: str = ""
    consent_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["outputs_requested"] = list(self.outputs_requested)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkflowConfig:
        raw_outputs = data.get("outputs_requested", tuple(OUTPUT_SPECS.keys()))
        return cls(
            consent_confirmed=bool(data.get("consent_confirmed", False)),
            min_age=float(data.get("min_age", 55.0)),
            max_age=(None if data.get("max_age") is None else float(data["max_age"])),
            multi_person_policy=str(data.get("multi_person_policy", "isolate_elderly")),
            flag_exposed_anatomy=bool(data.get("flag_exposed_anatomy", True)),
            exposed_threshold=float(data.get("exposed_threshold", 0.30)),
            outputs_requested=tuple(str(k) for k in raw_outputs),
            attire_prompt=str(data.get("attire_prompt", DEFAULT_ATTIRE_PROMPT)),
            generator_backend=str(data.get("generator_backend", "dry_run")),
            auto_generate_clean=bool(data.get("auto_generate_clean", False)),
            consent_id=str(data.get("consent_id", "") or ""),
            consent_timestamp=str(data.get("consent_timestamp", "") or ""),
            consent_source=str(data.get("consent_source", "") or ""),
            consent_operator=str(data.get("consent_operator", "") or ""),
            consent_note=str(data.get("consent_note", "") or ""),
        )


def _consent_record_for_config(config: WorkflowConfig) -> dict[str, Any]:
    from tabs import consent_output

    return consent_output.current_consent(
        override_confirmed=config.consent_confirmed,
        override_source=config.consent_source or None,
        override_operator=config.consent_operator or None,
        override_note=config.consent_note or None,
        override_id=config.consent_id or None,
        override_timestamp=config.consent_timestamp or None,
    )


@dataclass
class StageMemoryEvent:
    stage: str
    items_processed: int
    models_released: list[str] = field(default_factory=list)
    seconds: float = 0.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "items_processed": int(self.items_processed),
            "models_released": list(self.models_released),
            "seconds": round(float(self.seconds), 4),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StageMemoryEvent:
        return cls(
            stage=str(data.get("stage", "")),
            items_processed=int(data.get("items_processed", 0)),
            models_released=[str(m) for m in data.get("models_released", [])],
            seconds=float(data.get("seconds", 0.0)),
            note=str(data.get("note", "")),
        )


@dataclass
class PatientItemState:
    item_id: str
    source_name: str
    source_path: str
    status: str = "pending"
    reasons: list[str] = field(default_factory=list)
    people_boxes: list[list[int]] = field(default_factory=list)
    faces: list[dict[str, Any]] = field(default_factory=list)
    target_face_box: list[int] | None = None
    target_person_box: list[int] | None = None
    anatomy_detections: list[dict[str, Any]] = field(default_factory=list)
    needs_attire_prepass: bool = False
    review_boxed_path: str | None = None
    review_blurred_path: str | None = None
    subject_mask_path: str | None = None
    attire_mask_path: str | None = None
    passport_check: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    approved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "source_name": self.source_name,
            "source_path": self.source_path,
            "status": self.status,
            "reasons": list(self.reasons),
            "people_boxes": [list(b) for b in self.people_boxes],
            "faces": [dict(f) for f in self.faces],
            "target_face_box": (
                None if self.target_face_box is None else list(self.target_face_box)
            ),
            "target_person_box": (
                None if self.target_person_box is None else list(self.target_person_box)
            ),
            "anatomy_detections": [dict(d) for d in self.anatomy_detections],
            "needs_attire_prepass": bool(self.needs_attire_prepass),
            "review_boxed_path": self.review_boxed_path,
            "review_blurred_path": self.review_blurred_path,
            "subject_mask_path": self.subject_mask_path,
            "attire_mask_path": self.attire_mask_path,
            "passport_check": dict(self.passport_check),
            "outputs": dict(self.outputs),
            "approved": bool(self.approved),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PatientItemState:
        raw_face = data.get("target_face_box")
        raw_person = data.get("target_person_box")
        return cls(
            item_id=str(data["item_id"]),
            source_name=str(data.get("source_name", "")),
            source_path=str(data.get("source_path", "")),
            status=str(data.get("status", "pending")),
            reasons=[str(r) for r in data.get("reasons", [])],
            people_boxes=[[int(v) for v in b] for b in data.get("people_boxes", [])],
            faces=[dict(f) for f in data.get("faces", [])],
            target_face_box=(None if raw_face is None else [int(v) for v in raw_face]),
            target_person_box=(
                None if raw_person is None else [int(v) for v in raw_person]
            ),
            anatomy_detections=[dict(d) for d in data.get("anatomy_detections", [])],
            needs_attire_prepass=bool(data.get("needs_attire_prepass", False)),
            review_boxed_path=data.get("review_boxed_path"),
            review_blurred_path=data.get("review_blurred_path"),
            subject_mask_path=data.get("subject_mask_path"),
            attire_mask_path=data.get("attire_mask_path"),
            passport_check=dict(data.get("passport_check", {})),
            outputs={str(k): str(v) for k, v in data.get("outputs", {}).items()},
            approved=bool(data.get("approved", False)),
        )


@dataclass
class BatchRunResult:
    run_id: str
    output_dir: str
    config: dict[str, Any] = field(default_factory=dict)
    items: list[PatientItemState] = field(default_factory=list)
    stage_events: list[StageMemoryEvent] = field(default_factory=list)
    manifest_path: str | None = None
    summary_csv_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "output_dir": self.output_dir,
            "config": dict(self.config),
            "items": [item.to_dict() for item in self.items],
            "stage_events": [ev.to_dict() for ev in self.stage_events],
            "manifest_path": self.manifest_path,
            "summary_csv_path": self.summary_csv_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchRunResult:
        return cls(
            run_id=str(data["run_id"]),
            output_dir=str(data["output_dir"]),
            config=dict(data.get("config", {})),
            items=[
                PatientItemState.from_dict(entry) for entry in data.get("items", [])
            ],
            stage_events=[
                StageMemoryEvent.from_dict(ev) for ev in data.get("stage_events", [])
            ],
            manifest_path=data.get("manifest_path"),
            summary_csv_path=data.get("summary_csv_path"),
        )


def triage_faces_and_age(
    faces: list[dict[str, Any]],
    *,
    people_count: int = 0,
    min_age: float = 55.0,
    max_age: float | None = None,
    multi_person_policy: str = "isolate_elderly",
) -> dict[str, Any]:
    """Filter detected faces by age (with 18+ safety floor) and multi-person policy."""
    _validate_policy(multi_person_policy)
    effective_min = max(MIN_AGE_SAFETY_FLOOR, float(min_age))
    max_age_val = None if max_age is None else float(max_age)

    annotated: list[dict[str, Any]] = []
    qualifying: list[dict[str, Any]] = []
    for raw_face in faces:
        entry = dict(raw_face)
        raw_age = entry.get("age_years")
        try:
            age_val = float(raw_age) if raw_age is not None else float("nan")
        except (TypeError, ValueError):
            age_val = float("nan")
        valid_age = not math.isnan(age_val)
        qualifies = valid_age and age_val >= effective_min
        if qualifies and max_age_val is not None:
            qualifies = age_val <= max_age_val
        entry["qualifies"] = bool(qualifies)
        annotated.append(entry)
        if qualifies:
            qualifying.append(entry)

    total_people = max(len(annotated), int(people_count))
    qualifying_count = len(qualifying)
    ignored_count = len(annotated) - qualifying_count
    reasons: list[str] = []
    target_face: dict[str, Any] | None = None

    if len(annotated) == 0:
        status = "skipped_no_face"
        reasons.append("No face detected")
    elif qualifying_count == 0:
        status = "skipped_age"
        upper = f" and <= {max_age_val:.1f}" if max_age_val is not None else ""
        reasons.append(f"No face meets age range (>= {effective_min:.1f}{upper} years)")
    elif total_people > 1 and multi_person_policy == "skip_multi":
        status = "skipped_multi"
        reasons.append(
            f"Multiple people detected ({total_people}); skipped by skip_multi policy"
        )
    elif total_people > 1 and multi_person_policy == "review_all_multi":
        status = "review_required"
        reasons.append(
            f"Multiple people detected ({total_people}); review required by policy"
        )
        if qualifying_count == 1:
            target_face = qualifying[0]
    elif multi_person_policy == "isolate_elderly":
        if qualifying_count == 1:
            status = "triage_pass"
            target_face = qualifying[0]
            if total_people > 1:
                reasons.append(
                    f"Isolated single qualifying adult (ignored {ignored_count} younger bystander(s))"
                )
        else:
            status = "review_required"
            reasons.append(
                f"Ambiguous target: {qualifying_count} qualifying adults detected"
            )
    elif qualifying_count == 1:
        status = "triage_pass"
        target_face = qualifying[0]
    else:
        status = "review_required"
        reasons.append(
            f"Ambiguous target: {qualifying_count} qualifying adults detected"
        )

    return {
        "status": status,
        "reasons": reasons,
        "target_face": target_face,
        "qualifying_count": qualifying_count,
        "ignored_count": ignored_count,
        "effective_min_age": effective_min,
        "faces": annotated,
    }


def triage_anatomy(
    detections: list[dict[str, Any]],
    *,
    threshold: float = 0.30,
) -> tuple[bool, list[dict[str, Any]]]:
    """Return ``(flagged, matched)`` for exposed anatomy above ``threshold``."""
    cutoff = float(threshold)
    matched: list[dict[str, Any]] = []
    for det in detections:
        label = str(det.get("class", ""))
        if label not in EXPOSED_ANATOMY_CLASSES:
            continue
        try:
            score = float(det.get("score", 0.0))
        except (TypeError, ValueError):
            continue
        if score >= cutoff:
            copy_det = dict(det)
            copy_det["class"] = label
            copy_det["score"] = score
            if "box" in det and det["box"] is not None:
                copy_det["box"] = [round(float(v)) for v in det["box"]]
            matched.append(copy_det)
    return (bool(matched), matched)


def make_sg_passport_photo(
    image: Image.Image,
    face_box_xywh: tuple[int, int, int, int],
    *,
    subject_mask: Image.Image | None = None,
    size: tuple[int, int] = SG_PASSPORT_SIZE,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> tuple[Image.Image, dict[str, Any]]:
    """Non-generative ICA Singapore passport crop/frame (400×514, 35×45 mm)."""
    out_w, out_h = int(size[0]), int(size[1])
    if out_w <= 0 or out_h <= 0:
        raise ValueError(f"Invalid target passport size: {size!r}")
    fx, fy, fw, fh = (float(v) for v in face_box_xywh)
    if fw <= 0 or fh <= 0:
        raise ValueError(f"Invalid face box dimensions: {face_box_xywh!r}")

    src = image.convert("RGB")
    background_replaced = False
    if subject_mask is not None:
        mask_l = subject_mask.convert("L")
        if mask_l.size != src.size:
            mask_l = mask_l.resize(src.size, Image.Resampling.BILINEAR)
        soft_mask = mask_l.filter(ImageFilter.GaussianBlur(1))
        bg_layer = Image.new("RGB", src.size, bg_color)
        src = Image.composite(src, bg_layer, soft_mask)
        background_replaced = True

    target_ratio = 0.58
    crop_h = fh / target_ratio
    crop_w = crop_h * (out_w / out_h)
    cx = fx + fw / 2.0
    left = cx - crop_w / 2.0
    top = fy - 0.20 * crop_h

    crop_wi = max(1, round(crop_w))
    crop_hi = max(1, round(crop_h))
    x0 = round(left)
    y0 = round(top)
    x1 = x0 + crop_wi
    y1 = y0 + crop_hi

    canvas = Image.new("RGB", (crop_wi, crop_hi), bg_color)
    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(src.width, x1)
    sy1 = min(src.height, y1)
    padded = x0 < 0 or y0 < 0 or x1 > src.width or y1 > src.height
    if sx1 > sx0 and sy1 > sy0:
        patch = src.crop((sx0, sy0, sx1, sy1))
        canvas.paste(patch, (sx0 - x0, sy0 - y0))

    passport_img = canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)

    actual_ratio = fh / crop_hi
    face_cx_norm = ((fx + fw / 2.0) - x0) / crop_wi
    face_top_norm = (fy - y0) / crop_hi
    face_bot_norm = (fy + fh - y0) / crop_hi
    centered_ok = abs(face_cx_norm - 0.5) <= 0.08
    ratio_ok = 0.50 <= actual_ratio <= 0.72
    headroom_ok = 0.08 <= face_top_norm <= 0.35 and face_bot_norm <= 0.92
    ica_ready = bool(centered_ok and ratio_ok and headroom_ok)

    notes: list[str] = []
    if padded:
        notes.append("Padded out-of-bounds margin with solid background.")
    if not centered_ok:
        notes.append(f"Horizontal face center offset ({face_cx_norm:.3f}).")
    if not ratio_ok:
        notes.append(
            f"Face height ratio {actual_ratio:.3f} outside 0.50-0.72 ICA range."
        )
    if not headroom_ok:
        notes.append(
            f"Vertical headroom outside bounds (top={face_top_norm:.3f}, bottom={face_bot_norm:.3f})."
        )
    if not background_replaced:
        notes.append("Original background kept (no subject_mask supplied).")

    low_resolution_face = False
    obstruction_suspected = False
    recommended_action = ""
    try:
        from tabs import reconstruction as _recon

        quality = _recon.assess_face_obstruction_and_resolution(
            image, (round(fx), round(fy), round(fw), round(fh))
        )
        low_resolution_face = bool(quality.get("low_resolution"))
        obstruction_suspected = bool(quality.get("obstruction_suspected"))
        if low_resolution_face or obstruction_suspected:
            ica_ready = False
            notes.extend(quality.get("reasons") or [])
            recommended_action = (
                "Non-passport only: open in Prep & Mask → manually crop subject → "
                "4× upscale (Kandinsky / CPU) → use Reconstruct & Patch "
                "(donor patch, symmetry mirror, or 3D mesh guide)."
            )
    except ImportError:
        pass

    check = {
        "size": [out_w, out_h],
        "generative_face_edit": False,
        "face_height_ratio": round(actual_ratio, 3),
        "centered_ok": centered_ok,
        "background_replaced": background_replaced,
        "low_resolution_face": low_resolution_face,
        "obstruction_suspected": obstruction_suspected,
        "non_passport_recommended_action": recommended_action,
        "ica_ready": ica_ready,
        "notes": notes,
    }
    return passport_img, check


def build_attire_transfer_mask(
    image_size: tuple[int, int],
    person_box_xyxy: Sequence[int] | None,
    face_box_xywh: Sequence[int] | None,
    anatomy_detections: list[dict[str, Any]],
    *,
    subject_mask: Image.Image | None = None,
) -> Image.Image:
    """Build binary ``L`` edit mask covering clothing/exposed areas minus protected face."""
    w, h = int(image_size[0]), int(image_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image_size: {image_size!r}")

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)

    if person_box_xyxy is not None and len(person_box_xyxy) == 4:
        px1, py1, px2, py2 = (round(float(v)) for v in person_box_xyxy)
    else:
        px1, py1, px2, py2 = 0, 0, w, h

    px1 = max(0, min(w - 1, px1))
    py1 = max(0, min(h - 1, py1))
    px2 = max(px1, min(w - 1, px2))
    py2 = max(py1, min(h - 1, py2))

    body_y1 = py1
    if face_box_xywh is not None and len(face_box_xywh) == 4:
        _, fy, _, fh = (float(v) for v in face_box_xywh)
        neck_y = round(fy + fh * 1.05)
        body_y1 = max(py1, min(py2, neck_y))

    if px2 > px1 and py2 > body_y1:
        draw.rectangle([px1, body_y1, px2, py2], fill=255)

    for det in anatomy_detections or []:
        if str(det.get("class", "")) not in EXPOSED_ANATOMY_CLASSES:
            continue
        box = det.get("box")
        if not box or len(box) != 4:
            continue
        bx1, by1, bx2, by2 = (round(float(v)) for v in box)
        bx1 = max(0, min(w - 1, bx1))
        by1 = max(0, min(h - 1, by1))
        bx2 = max(bx1, min(w - 1, bx2))
        by2 = max(by1, min(h - 1, by2))
        if bx2 > bx1 and by2 > by1:
            draw.rectangle([bx1, by1, bx2, by2], fill=255)

    if subject_mask is not None:
        sm = subject_mask.convert("L")
        if sm.size != (w, h):
            sm = sm.resize((w, h), Image.Resampling.NEAREST)
        merged = np.where(
            (np.asarray(mask) > 127) & (np.asarray(sm) > 127), 255, 0
        ).astype(np.uint8)
        mask = Image.fromarray(merged, mode="L")
        draw = ImageDraw.Draw(mask)

    # Strictly subtract expanded protected face + head region last so face stays 0.
    if face_box_xywh is not None and len(face_box_xywh) == 4:
        fx, fy, fw, fh = (float(v) for v in face_box_xywh)
        ex1 = max(0, round(fx - 0.25 * fw))
        ey1 = max(0, round(fy - 0.35 * fh))
        ex2 = min(w - 1, round(fx + fw + 0.25 * fw))
        ey2 = min(h - 1, round(fy + fh + 0.15 * fh))
        if ex2 >= ex1 and ey2 >= ey1:
            draw.rectangle([ex1, ey1, ex2, ey2], fill=0)

    return mask


def build_generation_prompts(
    config: WorkflowConfig,
    item: PatientItemState,
) -> dict[str, dict[str, Any]]:
    """Build deterministic generation recipes for an item."""
    attire = config.attire_prompt.strip() or DEFAULT_ATTIRE_PROMPT
    identity_clause = (
        "Preserve the exact facial identity, apparent age, facial structure, "
        "and natural skin tone of the person. "
        "Remove all visible tattoos and jewelry (rings, necklaces, earrings, "
        "bracelets, watches). "
        "No text, no watermarks, no extra limbs."
    )
    negative_prompt = (
        "tattoos, ink, jewelry, necklace, earrings, rings, bracelet, watch, "
        "nudity, exposed skin, altered identity, different face, younger face, "
        "blurry, distorted anatomy, extra limbs, watermark, text"
    )

    recipes: dict[str, dict[str, Any]] = {}
    if item.needs_attire_prepass:
        recipes["attire_prepass"] = {
            "key": "attire_prepass",
            "filename": OUTPUT_FILENAMES["attire_prepass"],
            "prompt": (
                f"Clothe the subject neatly inside the masked body area. {attire} "
                f"Keep the unmasked face and head strictly unchanged. {identity_clause}"
            ),
            "negative_prompt": negative_prompt,
            "angle_hint": "<mva> front preserve original pose",
            "aspect_size": _DRY_RUN_SIZES["attire_prepass"],
            "uses_mask": True,
        }

    view_specs: dict[str, tuple[str, str]] = {
        "portrait_upper": (
            "<mva> front",
            (
                "Straight-on upper-body studio portrait from head to mid-torso, "
                "neutral relaxed expression, facing camera."
            ),
        ),
        "side_left": (
            "<mva> left profile",
            (
                "90-degree left side profile upper-body studio portrait, facing left, "
                "neutral relaxed posture."
            ),
        ),
        "side_right": (
            "<mva> right profile",
            (
                "90-degree right side profile upper-body studio portrait, facing right, "
                "neutral relaxed posture."
            ),
        ),
        "full_front": (
            "<mva> front full body",
            (
                "Full-body front view standing straight in neutral pose, head to toe, "
                "wearing plain neutral trousers and simple closed shoes matching the shirt."
            ),
        ),
        "full_side": (
            "<mva> side full body",
            (
                "Full-body 90-degree side profile standing straight in neutral pose, "
                "head to toe, wearing plain neutral trousers and simple closed shoes."
            ),
        ),
        "full_back": (
            "<mva> back full body",
            (
                "Full-body rear back view standing straight in neutral pose, head to toe, "
                "wearing plain neutral trousers and simple closed shoes, consistent hair and build."
            ),
        ),
    }

    for key in config.outputs_requested:
        if key == "passport_sg" or key not in _ALLOWED_OUTPUT_KEYS:
            continue
        angle_hint, view_desc = view_specs[key]
        recipes[key] = {
            "key": key,
            "filename": OUTPUT_FILENAMES[key],
            "prompt": f"{angle_hint} {view_desc} {attire} {identity_clause}",
            "negative_prompt": negative_prompt,
            "angle_hint": angle_hint,
            "aspect_size": _DRY_RUN_SIZES[key],
            "uses_mask": False,
        }

    return recipes


def _draw_boxes_pil(
    image: Image.Image,
    detections: list[dict[str, Any]],
) -> Image.Image:
    """Pure-PIL fallback drawing boxes and labels for review previews."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    side = max(out.size)
    line = max(2, round(side / 350))
    font = _load_font(max(12, round(side / 55)))
    pad = max(2, line)
    for det in detections:
        box = det.get("box")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = (round(float(v)) for v in box)
        label = str(det.get("class", "region"))
        score = float(det.get("score", 0.0))
        color = (220, 60, 40) if label in EXPOSED_ANATOMY_CLASSES else (70, 70, 80)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        text = f"{label.lower().replace('_', ' ')} {score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw = right - left + 2 * pad
        th = bottom - top + 2 * pad
        tx = min(max(0, x1), max(0, out.width - tw))
        ty = y1 - th if y1 >= th else max(0, y1)
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=color)
        draw.text((tx + pad - left, ty + pad - top), text, fill="white", font=font)
    return out


def _blur_regions_pil(
    image: Image.Image,
    detections: list[dict[str, Any]],
) -> Image.Image:
    """Pure-PIL fallback pixelating and blurring detected anatomy regions."""
    out = image.convert("RGB").copy()
    for det in detections:
        box = det.get("box")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = (round(float(v)) for v in box)
        x1 = max(0, min(out.width, x1))
        y1 = max(0, min(out.height, y1))
        x2 = max(x1, min(out.width, x2))
        y2 = max(y1, min(out.height, y2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        crop = out.crop((x1, y1, x2, y2))
        block = max(4, max(crop.size) // 12)
        small = crop.resize(
            (max(1, crop.width // block), max(1, crop.height // block)),
            Image.Resampling.BILINEAR,
        )
        blurred = small.resize(crop.size, Image.Resampling.NEAREST).filter(
            ImageFilter.GaussianBlur(max(1.0, block / 2.0))
        )
        out.paste(blurred, (x1, y1))
    return out


def _dry_run_card(
    base_image: Image.Image,
    recipe: dict[str, Any],
    *,
    mask_image: Image.Image | None = None,
) -> Image.Image:
    """Produce a clean placeholder card without loading any GPU weights."""
    target_w, target_h = recipe.get("aspect_size", (640, 800))
    card = Image.new("RGB", (int(target_w), int(target_h)), (240, 242, 245))
    thumb = ImageOps.contain(
        base_image.convert("RGB"),
        (max(1, card.width - 64), max(1, card.height - 150)),
    )
    tx = (card.width - thumb.width) // 2
    ty = 96 + (card.height - 128 - thumb.height) // 2
    card.paste(thumb, (tx, ty))
    draw = ImageDraw.Draw(card)
    draw.rectangle([0, 0, card.width, 84], fill=(42, 52, 65))
    font_title = _load_font(22)
    font_sub = _load_font(14)
    key = str(recipe.get("key", "output"))
    angle = str(recipe.get("angle_hint", ""))
    mask_note = " | mask applied" if mask_image is not None else ""
    draw.text((20, 16), f"DRY RUN · {key}", fill=(255, 255, 255), font=font_title)
    draw.text(
        (20, 48),
        f"{angle}{mask_note}",
        fill=(210, 220, 232),
        font=font_sub,
    )
    return card


def default_vision_lab_backends(generator_backend: str = "dry_run") -> dict[str, Any]:
    """Return lazily wired Vision Lab backend callables for each pipeline stage."""
    _validate_backend(generator_backend)
    state: dict[str, Any] = {"yolo": None}

    def _detect_people(image: Image.Image) -> list[list[int]]:
        from ultralytics import YOLO

        from tabs import yolo26

        if state["yolo"] is None:
            weights_file = yolo26.weights(yolo26.model_name("detect", "s"))
            state["yolo"] = YOLO(weights_file)
        result = state["yolo"].predict(
            source=image, classes=[0], conf=0.25, imgsz=640, verbose=False
        )[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        return [[round(float(v)) for v in xyxy] for xyxy in boxes.xyxy.tolist()]

    def _release_people() -> list[str]:
        if state["yolo"] is not None:
            state["yolo"] = None
            return ["yolo26"]
        return []

    def _detect_faces_age(image: Image.Image) -> dict[str, Any]:
        from tabs import face_age

        boxes = face_age.detect_faces(image)
        if not boxes:
            return {"model": face_age.REPO, "detector": "haar", "faces": []}
        crops = [face_age.crop_face(image, b, 0.4) for b in boxes]
        ages = face_age.predict(crops)
        return {
            "model": face_age.REPO,
            "detector": "haar",
            "faces": [
                {"face": idx, "box": list(b), "age_years": round(float(a), 1)}
                for idx, (b, a) in enumerate(zip(boxes, ages, strict=True), start=1)
            ],
        }

    def _release_faces_age() -> list[str]:
        return []

    def _detect_anatomy(image: Image.Image, threshold: float) -> list[dict[str, Any]]:
        from tabs import nsfw_check

        return nsfw_check.detect(image, nsfw_check.DEFAULT_DETECTOR, float(threshold))

    def _draw_review_boxes(
        image: Image.Image, detections: list[dict[str, Any]]
    ) -> Image.Image:
        try:
            from tabs import nsfw_check

            return nsfw_check.draw_regions(image, detections, labels="confidence")
        except Exception:  # noqa: BLE001 - fall back to pure-PIL preview
            return _draw_boxes_pil(image, detections)

    def _blur_review_regions(
        image: Image.Image, detections: list[dict[str, Any]]
    ) -> Image.Image:
        try:
            from tabs import nsfw_check

            return nsfw_check.blur_regions(image, detections, EXPOSED_ANATOMY_CLASSES)
        except Exception:  # noqa: BLE001 - fall back to pure-PIL preview
            return _blur_regions_pil(image, detections)

    def _release_anatomy() -> list[str]:
        return []

    def _segment_subject(
        image: Image.Image,
        target_person_box: list[int] | None,
    ) -> Image.Image | None:
        from tabs import sam3_model

        sam3_model.load()
        drawn, found, _note = sam3_model.segment_image(
            image, ["person"], threshold=0.35, mask_threshold=0.5, panorama=False
        )
        labels = found.labels
        if labels is None or labels.size == 0 or int(labels.max()) == 0:
            return None
        if target_person_box is not None and len(target_person_box) == 4:
            sx = drawn.width / max(1, image.width)
            sy = drawn.height / max(1, image.height)
            px1 = target_person_box[0] * sx
            py1 = target_person_box[1] * sy
            px2 = target_person_box[2] * sx
            py2 = target_person_box[3] * sy
            best_id = 0
            best_overlap = -1
            for match_idx in range(len(found.boxes)):
                bx1, by1, bx2, by2 = found.boxes[match_idx]
                ix = max(0.0, min(px2, bx2) - max(px1, bx1))
                iy = max(0.0, min(py2, by2) - max(py1, by1))
                overlap = ix * iy
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_id = match_idx + 1
            if best_id > 0:
                mask_arr = np.where(labels == best_id, 255, 0).astype(np.uint8)
                return Image.fromarray(mask_arr, mode="L")
        return sam3_model.mask_image(labels)

    def _release_segment() -> list[str]:
        try:
            from tabs import sam3_model

            if sam3_model._state.get("model") is not None:
                sam3_model._state["model"] = None
                sam3_model._state["processor"] = None
                return ["sam3"]
        except Exception:  # noqa: BLE001 - best effort release
            return []
        return []

    def _free_vram() -> list[str]:
        try:
            from tabs import gpu

            return gpu.release_all_heavy()
        except Exception:  # noqa: BLE001 - offline / no torch fallback
            return []

    def _apply_face_protected_composite(
        base_image: Image.Image,
        edited_image: Image.Image,
        mask_image: Image.Image | None,
    ) -> Image.Image:
        """Keep every pixel outside *mask_image* bit-identical to *base_image*."""
        if mask_image is None:
            raise ValueError(
                "Masked attire_prepass requires a non-empty mask_image to protect the face."
            )
        base_rgb = base_image.convert("RGB")
        edited_rgb = edited_image.convert("RGB")
        if edited_rgb.size != base_rgb.size:
            edited_rgb = edited_rgb.resize(base_rgb.size, Image.Resampling.LANCZOS)
        mask_l = mask_image.convert("L")
        if mask_l.size != base_rgb.size:
            mask_l = mask_l.resize(base_rgb.size, Image.Resampling.NEAREST)
        mask_bin = mask_l.point(lambda p: 255 if p > 127 else 0)
        return Image.composite(edited_rgb, base_rgb, mask_bin)

    def _resolve_qwen_app():
        import sys

        main_mod = sys.modules.get("__main__")
        if main_mod is not None and callable(getattr(main_mod, "generate", None)):
            return main_mod
        import app as qwen_app

        return qwen_app

    def _generate_output(
        base_image: Image.Image,
        recipe: dict[str, Any],
        *,
        mask_image: Image.Image | None = None,
        reference_image: Image.Image | None = None,
    ) -> Image.Image:
        if generator_backend == "dry_run":
            return _dry_run_card(base_image, recipe, mask_image=mask_image)
        uses_mask = bool(recipe.get("uses_mask"))
        if uses_mask and mask_image is None:
            raise ValueError(
                "Masked attire_prepass requires a non-empty mask_image to protect the face."
            )
        if generator_backend == "qwen":
            import tempfile

            qwen_app = _resolve_qwen_app()
            w, h = recipe.get("aspect_size", (768, 960))
            ref_img = (reference_image or base_image).convert("RGB")
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    prefix="vl_patient_ref_", suffix=".png", delete=False
                ) as tmp_fh:
                    tmp_path = tmp_fh.name
                ref_img.save(tmp_path)
                out_val, *_rest = qwen_app.generate(
                    recipe["prompt"],
                    recipe.get("negative_prompt", ""),
                    [tmp_path],
                    w,
                    h,
                    28,
                    4.0,
                    -1,
                    {},
                )
            finally:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            out_img = (
                out_val.convert("RGB")
                if isinstance(out_val, Image.Image)
                else _open_rgb_safe(out_val)
            )
            if uses_mask:
                return _apply_face_protected_composite(base_image, out_img, mask_image)
            return out_img
        if generator_backend == "ideogram":
            from tabs import ideogram

            w, h = recipe.get("aspect_size", (768, 960))
            refs = [(reference_image or base_image).convert("RGB")]
            out_val, *_rest = ideogram._run(
                recipe["prompt"], refs, w, h, 28, 42, False, False, "Stock"
            )
            out_img = (
                out_val.convert("RGB")
                if isinstance(out_val, Image.Image)
                else _open_rgb_safe(out_val)
            )
            if uses_mask:
                return _apply_face_protected_composite(base_image, out_img, mask_image)
            return out_img
        raise ValueError(f"Unsupported generator_backend: {generator_backend!r}")

    def _release_generator() -> list[str]:
        if generator_backend == "dry_run":
            return []
        try:
            from tabs import gpu

            return gpu.release_all_heavy()
        except Exception:  # noqa: BLE001 - best effort release
            return []

    return {
        "detect_people": _detect_people,
        "release_people": _release_people,
        "detect_faces_age": _detect_faces_age,
        "release_faces_age": _release_faces_age,
        "detect_anatomy": _detect_anatomy,
        "draw_review_boxes": _draw_review_boxes,
        "blur_review_regions": _blur_review_regions,
        "release_anatomy": _release_anatomy,
        "segment_subject": _segment_subject,
        "release_segment": _release_segment,
        "free_vram": _free_vram,
        "generate_output": _generate_output,
        "release_generator": _release_generator,
    }


def _call_release(backends: dict[str, Any], key: str) -> list[str]:
    fn = backends.get(key)
    if not callable(fn):
        return []
    res = fn()
    if isinstance(res, list):
        return [str(x) for x in res]
    if res:
        return [str(res)]
    return []


def _write_reports(run_result: BatchRunResult) -> None:
    """Persist ``batch_manifest.json`` and ``summary.csv`` inside ``output_dir``."""
    out_root = Path(run_result.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = _safe_output_path(out_root, "batch_manifest.json")
    csv_path = _safe_output_path(out_root, "summary.csv")

    run_result.manifest_path = str(manifest_path)
    run_result.summary_csv_path = str(csv_path)

    manifest_path.write_text(
        json.dumps(run_result.to_dict(), indent=2),
        encoding="utf-8",
    )

    fieldnames = [
        "item_id",
        "source_name",
        "status",
        "approved",
        "needs_attire_prepass",
        "people_count",
        "face_count",
        "anatomy_count",
        "ica_ready",
        "outputs",
        "reasons",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in run_result.items:
            writer.writerow(
                {
                    "item_id": item.item_id,
                    "source_name": item.source_name,
                    "status": item.status,
                    "approved": item.approved,
                    "needs_attire_prepass": item.needs_attire_prepass,
                    "people_count": len(item.people_boxes),
                    "face_count": len(item.faces),
                    "anatomy_count": len(item.anatomy_detections),
                    "ica_ready": item.passport_check.get("ica_ready", ""),
                    "outputs": ",".join(sorted(item.outputs.keys())),
                    "reasons": "; ".join(item.reasons),
                }
            )


class BatchPhotoOrchestrator:
    """Runs patient photo batches strictly stage-by-stage to bound peak VRAM."""

    def __init__(self, backends: dict[str, Any] | None = None) -> None:
        self._backends = backends

    def _resolve_backends(self, config: WorkflowConfig) -> dict[str, Any]:
        if self._backends is not None:
            return self._backends
        return default_vision_lab_backends(config.generator_backend)

    def run_pass_1_triage_and_segment(
        self,
        image_paths: Sequence[str | Path],
        config: WorkflowConfig,
        output_dir: str | Path,
    ) -> BatchRunResult:
        """Execute Stage 1A -> 1B -> 1C -> Stage 2 across all items in order."""
        _require_consent(config)
        _validate_policy(config.multi_person_policy)
        _validate_backend(config.generator_backend)

        backends = self._resolve_backends(config)
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:12]

        items: list[PatientItemState] = []
        images: dict[str, Image.Image] = {}
        item_dirs: dict[str, Path] = {}

        for idx, raw_path in enumerate(image_paths, start=1):
            item_id = f"item_{idx:03d}"
            source_name = _safe_name(str(raw_path), fallback=f"{item_id}.png")
            source_path = str(Path(os.path.realpath(str(raw_path))))
            item = PatientItemState(
                item_id=item_id,
                source_name=source_name,
                source_path=source_path,
            )
            item_dir = _safe_output_path(out_root, item_id)
            item_dir.mkdir(parents=True, exist_ok=True)
            item_dirs[item_id] = item_dir
            try:
                images[item_id] = _open_rgb_safe(raw_path)
            except Exception as exc:  # noqa: BLE001 - isolate bad input image
                item.status = "failed"
                item.reasons.append(f"Could not open image: {exc}")
            items.append(item)

        stage_events: list[StageMemoryEvent] = []

        # Stage 1A: People detection on ALL loaded items before release.
        t0 = time.perf_counter()
        processed_1a = 0
        released_1a: list[str] = []
        try:
            for item in items:
                img = images.get(item.item_id)
                if img is None:
                    continue
                boxes = backends["detect_people"](img) or []
                item.people_boxes = [
                    [round(float(v)) for v in b] for b in boxes if len(b) == 4
                ]
                processed_1a += 1
        finally:
            released_1a = _call_release(backends, "release_people")
            stage_events.append(
                StageMemoryEvent(
                    stage="people_detect",
                    items_processed=processed_1a,
                    models_released=released_1a,
                    seconds=time.perf_counter() - t0,
                )
            )

        # Stage 1B: Face + age triage on ALL loaded items before release.
        t0 = time.perf_counter()
        processed_1b = 0
        released_1b: list[str] = []
        try:
            for item in items:
                img = images.get(item.item_id)
                if img is None:
                    continue
                age_out = backends["detect_faces_age"](img) or {}
                raw_faces = list(age_out.get("faces", []))
                triaged = triage_faces_and_age(
                    raw_faces,
                    people_count=len(item.people_boxes),
                    min_age=config.min_age,
                    max_age=config.max_age,
                    multi_person_policy=config.multi_person_policy,
                )
                item.status = triaged["status"]
                item.reasons.extend(triaged["reasons"])
                item.faces = triaged["faces"]
                target_face = triaged["target_face"]
                if target_face is not None and target_face.get("box") is not None:
                    item.target_face_box = [round(float(v)) for v in target_face["box"]]
                    item.target_person_box = _match_person_box(
                        item.people_boxes, item.target_face_box
                    )
                processed_1b += 1
        finally:
            released_1b = _call_release(backends, "release_faces_age")
            stage_events.append(
                StageMemoryEvent(
                    stage="face_age_triage",
                    items_processed=processed_1b,
                    models_released=released_1b,
                    seconds=time.perf_counter() - t0,
                )
            )

        # Stage 1C: Anatomy detection on ALL non-skipped items before release.
        t0 = time.perf_counter()
        processed_1c = 0
        released_1c: list[str] = []
        try:
            if config.flag_exposed_anatomy:
                draw_fn = backends.get("draw_review_boxes") or _draw_boxes_pil
                blur_fn = backends.get("blur_review_regions") or _blur_regions_pil
                for item in items:
                    img = images.get(item.item_id)
                    if img is None or item.status not in (
                        "triage_pass",
                        "review_required",
                    ):
                        continue
                    detections = (
                        backends["detect_anatomy"](img, config.exposed_threshold) or []
                    )
                    flagged, matched = triage_anatomy(
                        detections, threshold=config.exposed_threshold
                    )
                    item.anatomy_detections = matched
                    if flagged:
                        item.status = "review_required"
                        item.needs_attire_prepass = True
                        labels = sorted({d["class"] for d in matched})
                        item.reasons.append(
                            f"Exposed anatomy flagged for review: {', '.join(labels)}"
                        )
                        boxed_img = draw_fn(img, matched)
                        blurred_img = blur_fn(img, matched)
                        boxed_path = _safe_output_path(
                            out_root, item.item_id, "review_boxed.png"
                        )
                        blurred_path = _safe_output_path(
                            out_root, item.item_id, "review_blurred.png"
                        )
                        boxed_img.save(boxed_path)
                        blurred_img.save(blurred_path)
                        item.review_boxed_path = str(boxed_path)
                        item.review_blurred_path = str(blurred_path)
                    processed_1c += 1
        finally:
            released_1c = _call_release(backends, "release_anatomy")
            stage_events.append(
                StageMemoryEvent(
                    stage="anatomy_detect",
                    items_processed=processed_1c,
                    models_released=released_1c,
                    seconds=time.perf_counter() - t0,
                    note="" if config.flag_exposed_anatomy else "disabled",
                )
            )

        # Stage 2: Subject segmentation, attire mask, and non-generative passport.
        t0 = time.perf_counter()
        processed_2 = 0
        released_2: list[str] = []
        try:
            for item in items:
                img = images.get(item.item_id)
                if img is None or item.status not in (
                    "triage_pass",
                    "review_required",
                ):
                    continue
                subj_mask = backends["segment_subject"](img, item.target_person_box)
                if subj_mask is not None:
                    subj_mask = subj_mask.convert("L")
                    mask_path = _safe_output_path(
                        out_root, item.item_id, "subject_mask.png"
                    )
                    subj_mask.save(mask_path)
                    item.subject_mask_path = str(mask_path)

                attire_mask = build_attire_transfer_mask(
                    img.size,
                    item.target_person_box,
                    item.target_face_box,
                    item.anatomy_detections,
                    subject_mask=subj_mask,
                )
                attire_path = _safe_output_path(
                    out_root, item.item_id, "attire_mask.png"
                )
                attire_mask.save(attire_path)
                item.attire_mask_path = str(attire_path)

                if (
                    "passport_sg" in config.outputs_requested
                    and item.target_face_box is not None
                ):
                    from tabs import consent_output

                    passport_img, check = make_sg_passport_photo(
                        img,
                        tuple(item.target_face_box),
                        subject_mask=subj_mask,
                    )
                    passport_dir, passport_uuid, passport_ts = (
                        consent_output.make_image_output_dir(
                            _safe_output_path(out_root, item.item_id),
                            "passport_sg",
                        )
                    )
                    passport_path = passport_dir / OUTPUT_FILENAMES["passport_sg"]
                    passport_img.save(passport_path)
                    consent_output.write_image_sidecars(
                        passport_path,
                        output_uuid=passport_uuid,
                        created_at=passport_ts,
                        tool="Batch photo prep · passport_sg",
                        consent=_consent_record_for_config(config),
                        metadata={
                            "item_id": item.item_id,
                            "source_name": item.source_name,
                            "output_key": "passport_sg",
                            "generative_face_edit": False,
                            "ica_ready": bool(check.get("ica_ready", False)),
                            "passport_check": check,
                        },
                    )
                    item.outputs["passport_sg"] = str(passport_path)
                    item.passport_check = check
                    if check.get("obstruction_suspected") or check.get(
                        "low_resolution_face"
                    ):
                        item.status = "review_required"
                        for reason in check.get("notes") or []:
                            if (
                                (
                                    "obstruction" in reason.lower()
                                    or "too small" in reason.lower()
                                )
                                and reason not in item.reasons
                            ):
                                item.reasons.append(reason)
                processed_2 += 1
        finally:
            released_2 = _call_release(backends, "release_segment")
            released_2.extend(_call_release(backends, "free_vram"))
            stage_events.append(
                StageMemoryEvent(
                    stage="segment_and_passport",
                    items_processed=processed_2,
                    models_released=released_2,
                    seconds=time.perf_counter() - t0,
                )
            )

        result = BatchRunResult(
            run_id=run_id,
            output_dir=str(out_root),
            config=config.to_dict(),
            items=items,
            stage_events=stage_events,
        )
        _write_reports(result)
        return result

    def run_pass_2_generate_outputs(
        self,
        run_result: BatchRunResult,
        config: WorkflowConfig,
        *,
        approved_ids: Iterable[str] | None = None,
        rejected_ids: Iterable[str] | None = None,
    ) -> BatchRunResult:
        """Execute Stage 3 generation on eligible/approved items, releasing once."""
        _require_consent(config)
        _validate_backend(config.generator_backend)

        backends = self._resolve_backends(config)
        out_root = Path(run_result.output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        approved_set = set(approved_ids or ())
        rejected_set = set(rejected_ids or ())

        eligible: list[PatientItemState] = []
        for item in run_result.items:
            if item.item_id in rejected_set:
                item.status = "rejected"
                item.approved = False
                if "Rejected by reviewer" not in item.reasons:
                    item.reasons.append("Rejected by reviewer")
                continue
            if item.item_id in approved_set:
                item.approved = True
            if item.status in ("triage_pass", "approved_for_gen") or (
                item.status == "review_required" and item.approved is True
            ):
                eligible.append(item)

        t0 = time.perf_counter()
        processed_3 = 0
        from tabs import consent_output

        consent_info = _consent_record_for_config(config)
        try:
            for item in eligible:
                try:
                    source_img = _open_rgb_safe(item.source_path)
                    attire_mask = (
                        _open_rgb_safe(item.attire_mask_path).convert("L")
                        if item.attire_mask_path
                        else None
                    )
                    recipes = build_generation_prompts(config, item)
                    base_img = source_img

                    # Always run attire_prepass FIRST when flagged.
                    if item.needs_attire_prepass and "attire_prepass" in recipes:
                        pre_recipe = recipes["attire_prepass"]
                        pre_img = backends["generate_output"](
                            source_img,
                            pre_recipe,
                            mask_image=attire_mask,
                            reference_image=source_img,
                        )
                        pre_dir, pre_uuid, pre_ts = (
                            consent_output.make_image_output_dir(
                                _safe_output_path(out_root, item.item_id),
                                "attire_prepass",
                            )
                        )
                        pre_path = pre_dir / pre_recipe["filename"]
                        pre_img.save(pre_path)
                        consent_output.write_image_sidecars(
                            pre_path,
                            output_uuid=pre_uuid,
                            created_at=pre_ts,
                            tool="Batch photo prep · attire_prepass",
                            consent=consent_info,
                            metadata={
                                "item_id": item.item_id,
                                "source_name": item.source_name,
                                "output_key": "attire_prepass",
                                "generator_backend": config.generator_backend,
                                "generative_face_edit": True,
                                "prompt": pre_recipe.get("prompt", ""),
                                "negative_prompt": pre_recipe.get("negative_prompt", ""),
                                "angle_hint": pre_recipe.get("angle_hint", ""),
                                "uses_mask": bool(pre_recipe.get("uses_mask", False)),
                            },
                        )
                        item.outputs["attire_prepass"] = str(pre_path)
                        base_img = pre_img

                    for key, recipe in recipes.items():
                        if key == "attire_prepass":
                            continue
                        gen_img = backends["generate_output"](
                            base_img,
                            recipe,
                            mask_image=None,
                            reference_image=base_img,
                        )
                        gen_dir, gen_uuid, gen_ts = (
                            consent_output.make_image_output_dir(
                                _safe_output_path(out_root, item.item_id),
                                key,
                            )
                        )
                        gen_path = gen_dir / recipe["filename"]
                        gen_img.save(gen_path)
                        consent_output.write_image_sidecars(
                            gen_path,
                            output_uuid=gen_uuid,
                            created_at=gen_ts,
                            tool=f"Batch photo prep · {key}",
                            consent=consent_info,
                            metadata={
                                "item_id": item.item_id,
                                "source_name": item.source_name,
                                "output_key": key,
                                "generator_backend": config.generator_backend,
                                "generative_face_edit": True,
                                "prompt": recipe.get("prompt", ""),
                                "negative_prompt": recipe.get("negative_prompt", ""),
                                "angle_hint": recipe.get("angle_hint", ""),
                                "uses_mask": bool(recipe.get("uses_mask", False)),
                            },
                        )
                        item.outputs[key] = str(gen_path)

                    item.status = "completed"
                    processed_3 += 1
                except Exception as exc:  # noqa: BLE001 - isolate item failure
                    item.status = "failed"
                    item.reasons.append(f"Generation failed: {exc}")
        finally:
            released_3 = _call_release(backends, "release_generator")
            released_3.extend(_call_release(backends, "free_vram"))
            run_result.stage_events.append(
                StageMemoryEvent(
                    stage="generate_outputs",
                    items_processed=processed_3,
                    models_released=released_3,
                    seconds=time.perf_counter() - t0,
                )
            )
        run_result.config = config.to_dict()
        _write_reports(run_result)
        return run_result

    def run_one_pass(
        self,
        image_paths: Sequence[str | Path],
        config: WorkflowConfig,
        output_dir: str | Path,
        *,
        approved_ids: Iterable[str] | None = None,
    ) -> BatchRunResult:
        """Run Pass 1, then Pass 2 when auto-generating clean items or approving IDs."""
        result = self.run_pass_1_triage_and_segment(image_paths, config, output_dir)
        if config.auto_generate_clean or approved_ids:
            result = self.run_pass_2_generate_outputs(
                result, config, approved_ids=approved_ids
            )
        return result
