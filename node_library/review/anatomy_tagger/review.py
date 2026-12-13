"""Append-only local intake and review records; callers execute inference separately."""

from __future__ import annotations
import hashlib, json, uuid
from datetime import datetime, timezone
from pathlib import Path
from .taxonomy import CLASSES, VERSION, normalize


def _now():
    return datetime.now(timezone.utc).isoformat()


def _id():
    return str(uuid.uuid4())


def _safe_relative(value: str) -> str:
    p = Path(value)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("source path must be a safe relative path")
    return p.as_posix()


def _append(root: Path, name: str, record: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / name).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def content_sha256(source: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_intent(
    intake_record: dict, source: Path, source_relative: str, captions_relative: str
) -> dict:
    """Adapter-safe payload binding a visible source selection to accepted content.

    A Comfy/folder adapter may serialize this dict, but must not turn it into an
    export call without the curator's separate approval action.
    """
    if (
        intake_record["intake_state"] != "accepted"
        or content_sha256(source) != intake_record["content_sha256"]
    ):
        raise ValueError("source no longer matches accepted intake")
    return {
        "intent_type": "approved_caption_export",
        "image_id": intake_record["image_id"],
        "source_relative": _safe_relative(source_relative),
        "captions_relative": _safe_relative(captions_relative),
    }


def intake(
    root: Path,
    source: Path,
    source_relative: str,
    adult_status: str,
    authorization_status: str,
    consent_status: str,
) -> dict:
    relative = _safe_relative(source_relative)
    sha = content_sha256(source)
    path = root / "intake.jsonl"
    if path.exists():
        latest_for_source = None
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("source_path") == relative:
                latest_for_source = record
        if latest_for_source is not None and (
            latest_for_source.get("content_sha256") == sha
            and (
                latest_for_source.get("adult_status"),
                latest_for_source.get("authorization_status"),
                latest_for_source.get("consent_status"),
            )
            == (adult_status, authorization_status, consent_status)
        ):
            return latest_for_source
    accepted = (adult_status, authorization_status, consent_status) == (
        "verified_adult",
        "authorized",
        "documented",
    )
    record = {
        "record_type": "intake",
        "image_id": sha,
        "source_path": relative,
        "content_sha256": sha,
        "adult_status": adult_status,
        "authorization_status": authorization_status,
        "consent_status": consent_status,
        "intake_state": "accepted" if accepted else "quarantined",
        "recorded_at": _now(),
    }
    _append(root, "intake.jsonl", record)
    return record


def detector_run(
    root: Path,
    intake_record: dict,
    *,
    model_id: str,
    model_sha256: str,
    resolution: int,
    requested_provider: str,
    actual_provider: str,
    threshold: float = 0.30,
    implementation_path: str = "impact_onnx",
) -> dict:
    if intake_record["intake_state"] != "accepted":
        raise ValueError("only accepted intake may run")
    path = root / "runs.jsonl"
    fingerprint = (
        intake_record["image_id"],
        model_id,
        model_sha256,
        resolution,
        requested_provider,
        actual_provider,
        threshold,
        implementation_path,
    )
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            prior = json.loads(line)
            if (
                tuple(
                    prior.get(k)
                    for k in (
                        "image_id",
                        "model_id",
                        "model_sha256",
                        "resolution",
                        "requested_provider",
                        "actual_provider",
                        "threshold",
                        "implementation_path",
                    )
                )
                == fingerprint
            ):
                return prior
    record = {
        "record_type": "detector_run",
        "run_id": _id(),
        "image_id": intake_record["image_id"],
        "model_id": model_id,
        "model_sha256": model_sha256,
        "resolution": resolution,
        "requested_provider": requested_provider,
        "actual_provider": actual_provider,
        "threshold": threshold,
        "implementation_path": implementation_path,
        "recorded_at": _now(),
    }
    _append(root, "runs.jsonl", record)
    return record


def proposals(root: Path, run: dict, raw_detections: list[dict]) -> list[dict]:
    grouped = {c.class_id: [] for c in CLASSES}
    for raw in raw_detections:
        if raw["source_label"] not in {c.source_label for c in CLASSES}:
            continue
        detection = {
            "detection_id": raw.get("detection_id", _id()),
            "source_label": raw["source_label"],
            "class_id": normalize(raw["source_label"]),
            "score": raw["score"],
            "box": raw.get("box"),
        }
        grouped[detection["class_id"]].append(detection)
    result = []
    for klass in CLASSES:
        detections = grouped[klass.class_id]
        result.append(
            {
                "record_type": "proposal",
                "proposal_id": _id(),
                "image_id": run["image_id"],
                "class_id": klass.class_id,
                "baseline_state": "supported_detection"
                if detections
                else "supported_no_detection",
                "detections": detections,
                "review_state": "not_reviewed",
                "run_id": run["run_id"],
                "taxonomy_version": VERSION,
                "recorded_at": _now(),
            }
        )
    for item in result:
        _append(root, "proposals.jsonl", item)
    return result


def decision(
    root: Path,
    image_id: str,
    class_id: str,
    review_state: str,
    *,
    rationale: str = "",
    selected_detection_ids: list[str] | None = None,
    corrected_boxes: list[dict] | None = None,
    supersedes_decision_id: str | None = None,
    curator_role: str = "curator",
) -> dict:
    if class_id not in {c.class_id for c in CLASSES}:
        raise ValueError("unknown taxonomy class")
    if review_state not in {
        "not_reviewed",
        "uncertain",
        "reviewed_absent",
        "reviewed_present",
        "not_applicable",
    }:
        raise ValueError("invalid review state")
    existing = []
    path = root / "decisions.jsonl"
    if path.exists():
        existing = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]
    prior = [
        item
        for item in existing
        if item["image_id"] == image_id and item["class_id"] == class_id
    ]
    if prior and supersedes_decision_id not in {item["decision_id"] for item in prior}:
        raise ValueError("a later class decision must supersede its prior decision")
    record = {
        "record_type": "review_decision",
        "decision_id": _id(),
        "image_id": image_id,
        "class_id": class_id,
        "review_state": review_state,
        "reviewer_role": curator_role,
        "rationale": rationale,
        "selected_detection_ids": selected_detection_ids or [],
        "corrected_boxes": corrected_boxes or [],
        "supersedes_decision_id": supersedes_decision_id,
        "taxonomy_version": VERSION,
        "decided_at": _now(),
    }
    _append(root, "decisions.jsonl", record)
    return record


def image_decision(
    root: Path, intake_record: dict, value: str, *, curator_role: str = "curator"
) -> dict:
    if value not in {"pending", "approved", "rejected"}:
        raise ValueError("invalid image decision")
    if value == "approved" and intake_record["intake_state"] != "accepted":
        raise ValueError("only accepted intake may be approved")
    record = {
        "record_type": "image_review",
        "image_id": intake_record["image_id"],
        "image_decision": value,
        "curator_role": curator_role,
        "recorded_at": _now(),
    }
    _append(root, "image_reviews.jsonl", record)
    return record


def current_image_decision(root: Path, image_id: str) -> str | None:
    """Return the latest persisted explicit decision, never an inferred value."""
    path = root / "image_reviews.jsonl"
    if not path.exists():
        return None
    latest = None
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("image_id") == image_id:
            latest = record["image_decision"]
    return latest


def latest_image_review(root: Path, image_id: str) -> dict | None:
    """Return the latest persisted image-review record for idempotent saves."""
    path = root / "image_reviews.jsonl"
    if not path.exists():
        return None
    latest = None
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("image_id") == image_id:
            latest = record
    return latest


def latest_class_decision(root: Path, image_id: str, class_id: str) -> dict | None:
    path = root / "decisions.jsonl"
    if not path.exists():
        return None
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    matches = [
        item
        for item in records
        if item["image_id"] == image_id and item["class_id"] == class_id
    ]
    return matches[-1] if matches else None


def review_operation(
    root: Path,
    image_id: str,
    class_id: str,
    operation: str,
    *,
    intake_record: dict | None = None,
    prior_decision: dict | None = None,
    boxes: list[dict] | None = None,
    target_class_id: str | None = None,
) -> dict:
    """Generic adapter operation: add/move/remove/reclassify remain append-only."""
    if operation not in {"add", "move", "remove", "reclassify"}:
        raise ValueError("unknown review operation")
    if intake_record is not None and (
        intake_record.get("image_id") != image_id
        or intake_record.get("intake_state") != "accepted"
    ):
        raise ValueError("operation intake binding is invalid")
    if operation == "reclassify":
        if target_class_id not in {item.class_id for item in CLASSES}:
            raise ValueError("reclassification requires a taxonomy target")
        class_id = target_class_id
    if operation == "remove":
        state, corrected = "reviewed_absent", []
    else:
        state, corrected = "reviewed_present", boxes or []
    prior_id = (prior_decision or {}).get("decision_id")
    path = root / "decisions.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if (
                item.get("image_id"),
                item.get("class_id"),
                item.get("rationale"),
                item.get("supersedes_decision_id"),
                item.get("corrected_boxes"),
            ) == (image_id, class_id, operation, prior_id, corrected):
                return item
    return decision(
        root,
        image_id,
        class_id,
        state,
        rationale=operation,
        corrected_boxes=corrected,
        supersedes_decision_id=prior_id,
    )
