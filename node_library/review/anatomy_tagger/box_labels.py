"""Separate explicit reviewed-box export; never auto-called by proposal code."""

from pathlib import Path
from .taxonomy import BY_ID
from .review import current_image_decision


def yolo_payload(
    root: Path,
    intake: dict,
    image_review: dict,
    source_relative: str,
    decisions: list[dict],
    labels_dir: Path,
    width: int,
    height: int,
    *,
    detections: dict | None = None,
    check_collision: bool = True,
) -> tuple[Path, bytes]:
    """Validate a reviewed label export and render it without writing it."""
    p = Path(source_relative)
    if p.is_absolute() or ".." in p.parts or width <= 0 or height <= 0:
        raise ValueError("unsafe label export input")
    if (
        intake["intake_state"] != "accepted"
        or image_review.get("image_decision") != "approved"
        or current_image_decision(root, intake["image_id"]) != "approved"
    ):
        raise ValueError("explicit current approval required")
    if any(
        d["image_id"] != intake["image_id"]
        or d["review_state"] in {"uncertain", "not_reviewed"}
        for d in decisions
    ):
        raise ValueError("invalid review state")
    target = labels_dir / p.with_suffix(".txt")
    if target.exists() and check_collision:
        raise FileExistsError("label collision; refusing overwrite")
    ordered = list(BY_ID)
    lines = []
    for d in decisions:
        if d["review_state"] != "reviewed_present":
            continue
        boxes = list(d.get("corrected_boxes") or d.get("selected_boxes", []))
        for selected in d.get("selected_detection_ids", []):
            if detections and selected in detections:
                boxes.append(detections[selected]["box"])
        for box in boxes:
            x, y, w, h = (box[k] for k in ("x", "y", "width", "height"))
            lines.append(
                f"{ordered.index(d['class_id'])} {(x + w / 2) / width:.6f} {(y + h / 2) / height:.6f} {w / width:.6f} {h / height:.6f}"
            )
    return target, ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def export_yolo(
    root: Path,
    intake: dict,
    image_review: dict,
    source_relative: str,
    decisions: list[dict],
    labels_dir: Path,
    width: int,
    height: int,
    *,
    detections: dict | None = None,
) -> Path:
    target, payload = yolo_payload(
        root,
        intake,
        image_review,
        source_relative,
        decisions,
        labels_dir,
        width,
        height,
        detections=detections,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError("label collision; refusing overwrite")
    target.write_bytes(payload)
    return target
