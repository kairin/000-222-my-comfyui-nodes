"""Explicit caption export. It never runs as part of intake or review."""

from __future__ import annotations
import hashlib, json, os, tempfile
from datetime import datetime, timezone
from pathlib import Path
from .taxonomy import BY_ID, VERSION
from .review import content_sha256, current_image_decision, latest_class_decision


def _relative_stem(source_relative: str) -> Path:
    p = Path(source_relative)
    if p.is_absolute() or ".." in p.parts or not p.stem:
        raise ValueError("unsafe source path")
    return p.parent / p.name.rsplit(".", 1)[0]


def _caption_target(captions_dir: Path, source_relative: str) -> Path:
    """Build a same-stem caption path without stripping dots in the stem."""
    stem = _relative_stem(source_relative)
    return captions_dir / stem.parent / f"{stem.name}.txt"


def _complete_decisions(intake: dict, decisions: list[dict]) -> list[dict]:
    by_class = {}
    for item in decisions:
        if item["image_id"] != intake["image_id"]:
            raise ValueError("review evidence belongs to another source")
        by_class[item["class_id"]] = item
    if len(decisions) != 3 or len(by_class) != 3 or set(by_class) != set(BY_ID):
        raise ValueError("exactly one current decision per taxonomy class is required")
    latest = list(by_class.values())
    if any(item["review_state"] in {"uncertain", "not_reviewed"} for item in latest):
        raise ValueError("uncertain or unreviewed state cannot export")
    return latest


def caption_payload(
    root: Path,
    intake: dict,
    image_review: dict,
    decisions: list[dict],
    source_relative: str,
    captions_dir: Path,
    preserved_tokens: list[str] = [],
    *,
    allow_append: bool = False,
    source: Path | None = None,
    intent: dict | None = None,
    check_collision: bool = True,
) -> tuple[dict, Path, bytes]:
    """Validate an export and render its caption without writing it."""
    manifest = {
        "schema_version": "1.0",
        "image_id": intake["image_id"],
        "intake_state": intake["intake_state"],
        "image_decision": image_review["image_decision"],
        "export_state": "blocked",
        "taxonomy_version": VERSION,
        "review_decision_ids": [d["decision_id"] for d in decisions],
    }
    if image_review["image_id"] != intake["image_id"]:
        raise ValueError("review evidence belongs to another source")
    if source is not None and content_sha256(source) != intake["content_sha256"]:
        raise ValueError("source changed after intake")
    if intent is not None and (
        intent.get("intent_type") != "approved_caption_export"
        or intent.get("image_id") != intake["image_id"]
        or intent.get("source_relative") != source_relative
    ):
        raise ValueError("invalid export intent")
    decisions = _complete_decisions(intake, decisions)
    # A serialized UI payload is only valid while it names the latest persisted
    # decision chain.  This rejects stale/replayed approval after a correction.
    for item in decisions:
        latest = latest_class_decision(root, intake["image_id"], item["class_id"])
        if latest is None or latest["decision_id"] != item["decision_id"]:
            raise ValueError("stale or replayed review decision")
    ready = (
        intake["intake_state"] == "accepted"
        and image_review["image_decision"] == "approved"
        and current_image_decision(root, intake["image_id"]) == "approved"
    )
    if not ready:
        return (
            manifest,
            _caption_target(captions_dir, source_relative),
            b"",
        )
    tokens = list(
        dict.fromkeys(
            [
                *preserved_tokens,
                *[
                    BY_ID[d["class_id"]].caption_token
                    for d in decisions
                    if d["review_state"] == "reviewed_present"
                ],
            ]
        )
    )
    target = _caption_target(captions_dir, source_relative)
    if target.exists():
        if not allow_append and check_collision:
            raise FileExistsError("caption collision; refusing overwrite")
        if not allow_append:
            # The transaction owner compares this rendered request with its
            # durable manifest before allowing an exact retry.
            pass
        else:
            existing = target.read_text(encoding="utf-8").strip()
            existing_tokens = [
                part.strip() for part in existing.split(",") if part.strip()
            ]
            tokens = list(dict.fromkeys([*existing_tokens, *tokens]))
    payload = (", ".join(tokens) + "\n").encode("utf-8")
    manifest.update(
        {
            "export_state": "exported",
            "caption_relative_path": target.relative_to(captions_dir).as_posix(),
            "caption_sha256": hashlib.sha256(payload).hexdigest(),
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    return manifest, target, payload


def export_caption(
    root: Path,
    intake: dict,
    image_review: dict,
    decisions: list[dict],
    source_relative: str,
    captions_dir: Path,
    preserved_tokens: list[str] = [],
    *,
    allow_append: bool = False,
    source: Path | None = None,
    intent: dict | None = None,
) -> dict:
    manifest, target, payload = caption_payload(
        root,
        intake,
        image_review,
        decisions,
        source_relative,
        captions_dir,
        preserved_tokens,
        allow_append=allow_append,
        source=source,
        intent=intent,
    )
    if manifest["export_state"] != "exported":
        return manifest
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_bytes() == payload:
        # An intentional retry is idempotent and does not rewrite the caption.
        pass
    else:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            handle.write(payload)
            temporary = Path(handle.name)
        os.replace(temporary, target)
    with (root / "export-manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(manifest, sort_keys=True) + "\n")
    return manifest
