"""Explicit Spark adapter boundary; no queueing or exports occur implicitly."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from . import review
from .export import caption_payload
from .box_labels import yolo_payload
from .taxonomy import CLASSES


def _source(root: Path, source_ref: str) -> Path:
    candidate = (root / source_ref).resolve()
    if (
        not source_ref
        or Path(source_ref).is_absolute()
        or root.resolve() not in candidate.parents
    ):
        raise ValueError("source_ref escapes approved root")
    if not candidate.is_file():
        raise ValueError("source_ref is not a regular file")
    return candidate


def _destination(root: Path, ref: str) -> Path:
    candidate = (root / ref).resolve()
    if Path(ref).is_absolute() or root.resolve() not in candidate.parents:
        raise ValueError("destination escapes approved root")
    return candidate


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _stage(target: Path, payload: bytes) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=".anatomy-stage-", delete=False
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        return Path(handle.name)


def _commit(stage: Path, target: Path) -> None:
    """Create a target without replacing a pre-existing file."""
    try:
        os.link(stage, target)
    except FileExistsError as exc:
        raise FileExistsError("export collision; refusing overwrite") from exc
    finally:
        stage.unlink(missing_ok=True)


def _remove_if_created(targets: list[Path]) -> None:
    for target in targets:
        target.unlink(missing_ok=True)


def _legacy_caption_tokens(source: Path) -> list[str]:
    """Read, but never modify, an adjacent same-stem source caption."""
    legacy = source.with_suffix(".txt")
    if not legacy.exists():
        return []
    if not legacy.is_file():
        raise ValueError("legacy source caption is not a regular file")
    return [
        token.strip()
        for token in legacy.read_text(encoding="utf-8").split(",")
        if token.strip()
    ]


def intake_source(
    private_root: Path,
    source_ref: str,
    *,
    adult_status: str,
    authorization_status: str,
    consent_status: str,
) -> dict:
    source = _source(private_root, source_ref)
    return review.intake(
        private_root / ".anatomy-state",
        source,
        source_ref,
        adult_status,
        authorization_status,
        consent_status,
    )


def persist_detector(
    private_root: Path, intake_record: dict, payload: dict
) -> list[dict]:
    state = _destination(private_root, ".anatomy-state")
    run = review.detector_run(
        state,
        intake_record,
        model_id=payload["model_id"],
        model_sha256=payload["model_sha256"],
        resolution=payload["resolution"],
        requested_provider=payload["requested_provider"],
        actual_provider=payload["actual_provider"],
        threshold=payload.get("threshold", 0.30),
        implementation_path=payload.get("implementation_path", "impact_onnx"),
    )
    return review.proposals(state, run, payload.get("detections", []))


def persist_review(
    private_root: Path, intake_record: dict, states: dict, *, image_decision: str
) -> tuple[list[dict], dict]:
    if set(states) != {item.class_id for item in CLASSES}:
        raise ValueError("exactly three taxonomy review states are required")
    state = private_root / ".anatomy-state"
    decisions = []
    for class_id in (item.class_id for item in CLASSES):
        value = states[class_id]
        selected_detection_ids = value.get("selected_detection_ids") or []
        corrected_boxes = value.get("corrected_boxes") or []
        latest = review.latest_class_decision(
            state, intake_record["image_id"], class_id
        )
        unchanged = latest is not None and (
            latest["review_state"] == value["review_state"]
            and latest.get("selected_detection_ids", []) == selected_detection_ids
            and latest.get("corrected_boxes", []) == corrected_boxes
        )
        if unchanged:
            decisions.append(latest)
            continue
        decisions.append(
            review.decision(
                state,
                intake_record["image_id"],
                class_id,
                value["review_state"],
                selected_detection_ids=selected_detection_ids,
                corrected_boxes=corrected_boxes,
                supersedes_decision_id=latest["decision_id"] if latest else None,
            )
        )
    latest_image = review.latest_image_review(state, intake_record["image_id"])
    if latest_image is not None and latest_image["image_decision"] == image_decision:
        return decisions, latest_image
    return decisions, review.image_decision(state, intake_record, image_decision)


def explicit_export(
    private_root: Path,
    intake_record: dict,
    image_review: dict,
    decisions: list[dict],
    source_ref: str,
    *,
    captions_ref: str,
    labels_ref: str | None = None,
    image_size: tuple[int, int] | None = None,
    check_only: bool = False,
) -> dict:
    """Commit an approved reviewed export as one idempotent local transaction.

    Both output payloads are validated and rendered before any target is
    created.  A durable request manifest makes an exact retry a no-op while
    preserving fail-closed behavior for any changed request or collision.
    """
    source = _source(private_root, source_ref)
    captions = _destination(private_root, captions_ref)
    state = _destination(private_root, ".anatomy-state")
    labels = _destination(private_root, labels_ref) if labels_ref else None
    if labels is not None and image_size is None:
        raise ValueError("image_size required for label export")
    intent = review.export_intent(intake_record, source, source_ref, captions_ref)
    result, caption_target, caption_bytes = caption_payload(
        state,
        intake_record,
        image_review,
        decisions,
        source_ref,
        captions,
        _legacy_caption_tokens(source),
        source=source,
        intent=intent,
        check_collision=False,
    )
    if result["export_state"] != "exported":
        return result
    label_target = None
    label_bytes = None
    if labels is not None:
        label_target, label_bytes = yolo_payload(
            state,
            intake_record,
            image_review,
            source_ref,
            decisions,
            labels,
            *image_size,
            check_collision=False,
        )
    request = {
        "image_id": intake_record["image_id"],
        "content_sha256": intake_record["content_sha256"],
        "source_ref": source_ref,
        "caption_ref": captions_ref,
        "label_ref": labels_ref,
        "caption_target": caption_target.relative_to(private_root).as_posix(),
        "caption_sha256": hashlib.sha256(caption_bytes).hexdigest(),
        "label_target": label_target.relative_to(private_root).as_posix()
        if label_target
        else None,
        "label_sha256": hashlib.sha256(label_bytes).hexdigest()
        if label_bytes is not None
        else None,
        "decision_ids": [item["decision_id"] for item in decisions],
        "image_decision": image_review["image_decision"],
    }
    fingerprint = hashlib.sha256(_canonical_bytes(request)).hexdigest()
    manifests = _destination(private_root, ".anatomy-state/exports")
    manifest_path = manifests / f"{fingerprint}.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        outputs = ((caption_target, caption_bytes),)
        if label_target is not None:
            outputs += ((label_target, label_bytes),)
        if saved.get("request") == request and all(
            target.is_file() and target.read_bytes() == payload
            for target, payload in outputs
        ):
            returned = dict(saved["result"])
            returned["idempotent_retry"] = True
            return returned
        raise FileExistsError("export manifest or outputs no longer match request")
    outputs = [(caption_target, caption_bytes)]
    if label_target is not None:
        outputs.append((label_target, label_bytes))
    if any(target.exists() for target, _ in outputs):
        raise FileExistsError("export collision; refusing overwrite")
    if check_only:
        return {"export_state": "ready"}
    stages: list[Path] = []
    committed: list[Path] = []
    try:
        stages = [_stage(target, payload) for target, payload in outputs]
        for stage, (target, _) in zip(stages, outputs, strict=True):
            _commit(stage, target)
            committed.append(target)
        result["label_path"] = (
            label_target.relative_to(private_root).as_posix() if label_target else None
        )
        durable = {"request": request, "result": result}
        manifests.mkdir(parents=True, exist_ok=True)
        manifest_stage = _stage(manifest_path, _canonical_bytes(durable) + b"\n")
        _commit(manifest_stage, manifest_path)
    except Exception:
        for stage in stages:
            stage.unlink(missing_ok=True)
        _remove_if_created(committed)
        raise
    return result
