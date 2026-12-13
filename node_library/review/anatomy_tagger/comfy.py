"""ComfyUI folder intake and interactive anatomy review."""

from __future__ import annotations

import base64
from functools import lru_cache
from io import BytesIO
import hashlib
import json
import math
import os
from pathlib import Path

from . import orchestrator, review as records
from .taxonomy import BY_ID, BY_SOURCE

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
CLASS_STATES = {
    "not_reviewed",
    "reviewed_absent",
    "reviewed_present",
    "not_applicable",
    "uncertain",
}


def _private_root():
    override = os.environ.get("ANATOMY_TAGGER_PRIVATE_ROOT")
    if override:
        return Path(override).resolve()
    import folder_paths

    return (Path(folder_paths.get_input_directory()) / "anatomy-review").resolve()


def _folder_refs():
    root = _private_root()
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES
        and path.is_file()
        and path.resolve().is_relative_to(root)
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    )


def _image_lists():
    refs = _folder_refs()
    root = _private_root()
    ledger = root / ".anatomy-state"
    approvals = {}
    decisions = {}
    for name in ("image_reviews", "decisions"):
        path = ledger / f"{name}.jsonl"
        if path.is_file():
            with path.open(encoding="utf-8") as rows:
                for line in rows:
                    row = json.loads(line)
                    digest = row["image_id"]
                    if name == "image_reviews":
                        approvals[digest] = row["image_decision"]
                    else:
                        decisions.setdefault(digest, {})[row["class_id"]] = row["decision_id"]
    exported = set()
    available = set(refs)
    for path in (ledger / "exports").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        request = record["request"]
        ref, digest = request["source_ref"], request["content_sha256"]
        current = decisions.get(digest, {})
        if (ref not in available or approvals.get(digest) != "approved"
                or set(current) != set(BY_ID)
                or set(current.values()) != set(request["decision_ids"])
                or record["result"]["export_state"] != "exported"):
            continue
        stem = Path(ref).with_suffix(".txt")
        files = [(root / ref, digest)]
        for kind, directory in (("caption", "captions"), ("label", "labels")):
            relative = (directory / stem).as_posix()
            if request.get(f"{kind}_target") != relative:
                break
            files.append((root / relative, request[f"{kind}_sha256"]))
        else:
            if all(p.resolve().is_relative_to(root) and p.is_file()
                   and records.content_sha256(p) == expected for p, expected in files):
                exported.add(ref)
    return {"pending": [ref for ref in refs if ref not in exported], "exported": sorted(exported)}


class AnatomyFolderImage:
    CATEGORY = "Anatomy Tagger"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "STRING")
    RETURN_NAMES = ("image", "mask", "source_ref", "content_sha256")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_ref": (_folder_refs() or ["(add images to anatomy-review)"],),
                "verified_adult": ("BOOLEAN", {"default": False}),
                "authorized": ("BOOLEAN", {"default": False}),
                "documented": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "documented consent",
                        "label_off": "consent unconfirmed",
                    },
                ),
            }
        }

    @classmethod
    def IS_CHANGED(cls, source_ref, **kwargs):
        path = orchestrator._source(_private_root(), source_ref)
        return records.content_sha256(path)

    def load(self, source_ref, verified_adult, authorized, documented):
        root = _private_root()
        intake = orchestrator.intake_source(
            root,
            source_ref,
            adult_status="verified_adult" if verified_adult else "unverified",
            authorization_status="authorized" if authorized else "unverified",
            consent_status="documented" if documented else "unverified",
        )
        if intake["intake_state"] != "accepted":
            raise ValueError(
                "Confirm adult status, authorization and documented consent before detection."
            )
        from PIL import Image, ImageOps
        import numpy as np
        import torch

        data = orchestrator._source(root, source_ref).read_bytes()
        if hashlib.sha256(data).hexdigest() != intake["content_sha256"]:
            raise ValueError("Image changed during intake. Load it again.")
        with Image.open(BytesIO(data)) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
        pixels = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255)[None, ...]
        return (
            pixels,
            torch.zeros((1, rgb.height, rgb.width)),
            source_ref,
            intake["content_sha256"],
        )


def _checked_box(raw, width, height):
    box = {}
    for key in ("x", "y", "width", "height"):
        value = raw.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
        ):
            raise ValueError("Each box requires four finite source-pixel coordinates.")
        box[key] = value
    x, y, w, h = box.values()
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width + 1e-6 or y + h > height + 1e-6:
        raise ValueError("A reviewed box falls outside the source image.")
    return box


def _preview_url(image):
    from PIL import Image

    frame = image[0]
    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().numpy()
    preview = Image.fromarray((frame.clip(0, 1) * 255).astype("uint8"))
    preview.thumbnail((1000, 1000))
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def _draft_detections(bboxes):
    # Impact returns one list of XYWH records per batch image.
    if not isinstance(bboxes, (list, tuple)):
        raise ValueError("Expected a single-image Impact bounding-box list.")
    if bboxes and isinstance(bboxes[0], (list, tuple)):
        if len(bboxes) != 1:
            raise ValueError("Folder review accepts one image at a time.")
        bboxes = bboxes[0]
    result = []
    for item in bboxes:
        if item["label"] in BY_SOURCE:
            result.append(
                {
                    "source_label": item["label"],
                    "score": item["score"],
                    "box": {k: item[k] for k in ("x", "y", "width", "height")},
                }
            )
    return result


@lru_cache(maxsize=4)
def _model_digest(path, mtime_ns, byte_size):
    return records.content_sha256(Path(path))


def _detector_metadata(prompt, unique_id):
    # In the delivered graph the box converter receives SEGS from the Impact detector.
    threshold = 0.30
    model = "640m.onnx"
    if prompt and unique_id:
        converter = prompt[str(prompt[str(unique_id)]["inputs"]["bboxes"][0])]
        detector = prompt[str(converter["inputs"]["segs"][0])]["inputs"]
        threshold = detector["threshold"]
        model = prompt[str(detector["bbox_detector"][0])]["inputs"]["model_name"]
    if model != "640m.onnx":
        raise ValueError("Folder Review v1 expects the verified 640m.onnx weight.")
    configured = os.environ.get("ANATOMY_TAGGER_ONNX_PATH")
    if configured:
        path = Path(configured)
    else:
        import folder_paths

        path = Path(folder_paths.get_full_path_or_raise("onnx", model))
    stat = path.stat()
    return {
        "model_id": "nudenet-640m",
        "model_sha256": _model_digest(str(path), stat.st_mtime_ns, stat.st_size),
        "resolution": 640,
        "requested_provider": "CPUExecutionProvider",
        "actual_provider": "CPUExecutionProvider",
        "threshold": float(threshold),
        "implementation_path": "impact_onnx",
    }


def _confirmed_intake(root, source_ref, digest):
    path = orchestrator._source(root, source_ref)
    if records.content_sha256(path) != digest:
        raise ValueError("The source changed. Load a fresh preview.")
    ledger = root / ".anatomy-state" / "intake.jsonl"
    match = None
    if ledger.is_file():
        with ledger.open(encoding="utf-8") as rows:
            for row in rows:
                item = json.loads(row)
                if (
                    item["content_sha256"] == digest
                    and item["source_path"] == source_ref
                ):
                    match = item
    if not match or match["intake_state"] != "accepted":
        raise ValueError("Run the approved folder image loader before review.")
    return match


def _saved(root, digest):
    ledger = root / ".anatomy-state"
    return {c: records.latest_class_decision(ledger, digest, c) for c in BY_ID}


def _annotations_from_saved(saved):
    return [
        {"class_id": c, "geometry": {"kind": "box", **box}}
        for c, row in saved.items()
        if row
        for box in row["corrected_boxes"]
    ]


def _states(draft, width, height):
    classes = draft.get("class_states", {})
    if set(classes) != set(BY_ID) or any(
        state not in CLASS_STATES for state in classes.values()
    ):
        raise ValueError("Select a review state for each of the three classes.")
    states = {c: {"review_state": v, "corrected_boxes": []} for c, v in classes.items()}
    for item in draft["annotations"]:
        c = item["class_id"]
        if c not in states or item["geometry"].get("kind", "box") != "box":
            raise ValueError("Choose a supported box class.")
        states[c]["corrected_boxes"].append(
            _checked_box(item["geometry"], width, height)
        )
    for c, row in states.items():
        if (
            row["review_state"] in {"reviewed_absent", "not_applicable"}
            and row["corrected_boxes"]
        ):
            raise ValueError(f"Remove boxes for {c} or change its review state.")
        if row["review_state"] == "reviewed_present" and not row["corrected_boxes"]:
            raise ValueError(f"Draw or keep a box for {c}.")
    return states


class AnatomyFolderReview:
    CATEGORY = "Anatomy Tagger"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("preview", "reviewed_annotations", "export_result", "status")
    FUNCTION = "review"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "source_ref": ("STRING", {"forceInput": True}),
                "content_sha256": ("STRING", {"forceInput": True}),
                "bboxes": ("BOUNDING_BOX",),
                "review_state": ("STRING", {"default": "{}", "multiline": True}),
                "action": (["preview", "save", "export"],),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Reopen persisted decisions and acknowledge every explicit user action.
        return float("nan")

    def review(
        self,
        image,
        source_ref,
        content_sha256,
        bboxes,
        review_state="{}",
        action="preview",
        prompt=None,
        unique_id=None,
    ):
        root = _private_root()
        intake = _confirmed_intake(root, source_ref, content_sha256)
        height, width = map(int, image.shape[1:3])
        raw = _draft_detections(bboxes)
        saved = _saved(root, content_sha256)
        ledger = root / ".anatomy-state"
        previous = records.current_image_decision(ledger, content_sha256) or "pending"
        payload = {
            "source_ref": source_ref,
            "content_sha256": content_sha256,
            "width": width,
            "height": height,
            "class_states": {
                c: row["review_state"] if row else "not_reviewed"
                for c, row in saved.items()
            },
            "image_decision": previous,
        }
        export = {}
        export_args = {
            "captions_ref": "captions",
            "labels_ref": "labels",
            "image_size": (width, height),
        }
        status = (
            "Saved review loaded."
            if all(saved.values())
            else "Draft proposals ready for review."
        )
        if action == "preview":
            metadata = _detector_metadata(prompt, unique_id)
            orchestrator.persist_detector(root, intake, {**metadata, "detections": raw})
            payload["annotations"] = (
                _annotations_from_saved(saved)
                if all(saved.values())
                else [
                    {
                        "class_id": BY_SOURCE[r["source_label"]].class_id,
                        "score": r["score"],
                        "geometry": {"kind": "box", **r["box"]},
                    }
                    for r in raw
                ]
            )
        else:
            draft = json.loads(review_state)
            if (
                draft.get("source_ref") != source_ref
                or draft.get("content_sha256") != content_sha256
            ):
                raise ValueError(
                    "Load this image before saving or exporting its review."
                )
            states = _states(draft, width, height)
            decision = draft["image_decision"]
            if decision not in {"approved", "pending", "rejected"}:
                raise ValueError("Choose approve, reject, or pending.")
            if action == "save":
                if decision == "approved" and any(
                    v["review_state"] in {"not_reviewed", "uncertain"}
                    for v in states.values()
                ):
                    raise ValueError("Resolve each class before approving this image.")
                decisions, _ = orchestrator.persist_review(
                    root, intake, states, image_decision=decision
                )
                saved = {row["class_id"]: row for row in decisions}
                status = f"Review saved ({decision})."
            elif action == "export":
                if decision != "approved" or previous != "approved":
                    raise ValueError(
                        "Save an explicitly approved review before export."
                    )
                for c, state in states.items():
                    if (
                        not saved[c]
                        or state["review_state"] != saved[c]["review_state"]
                        or state["corrected_boxes"] != saved[c]["corrected_boxes"]
                    ):
                        raise ValueError("Save your latest corrections before export.")
                export = orchestrator.explicit_export(
                    root,
                    intake,
                    {"image_id": content_sha256, "image_decision": "approved"},
                    list(saved.values()),
                    source_ref,
                    **export_args,
                )
                if export["export_state"] != "exported":
                    raise ValueError("Export is blocked by the saved review.")
                status = f"Exported captions/{export['caption_relative_path']} and {export['label_path']}."
            else:
                raise ValueError("Unknown review action.")
            payload.update(
                annotations=draft["annotations"],
                class_states=draft["class_states"],
                image_decision=decision,
            )
        export_block = ""
        if action != "export" and payload["image_decision"] == "approved":
            if not all(saved.values()):
                export_block = "Save all three class decisions before exporting."
            else:
                try:
                    check = orchestrator.explicit_export(
                        root, intake,
                        {"image_id": content_sha256, "image_decision": "approved"},
                        [saved[c] for c in BY_ID], source_ref,
                        check_only=True, **export_args,
                    )
                    if check["export_state"] == "exported":
                        status = f"Already exported to captions/{check['caption_relative_path']} and {check['label_path']}."
                    elif check["export_state"] == "ready":
                        status += " Ready to export."
                    elif check["export_state"] == "blocked":
                        export_block = "The saved review is ineligible for export."
                except FileExistsError:
                    export_block = "Existing export files conflict with this review."
                except (OSError, ValueError) as exc:
                    export_block = f"Export check failed: {exc}"
        payload["status"] = status
        compact = json.dumps(payload)
        payload["export_block"] = export_block
        payload["refresh_image_lists"] = action in {"save", "export"}
        payload["preview"] = _preview_url(image)
        return {
            "ui": {"review": [payload]},
            "result": (image, compact, json.dumps(export), status),
        }


NODE_CLASS_MAPPINGS = {
    "AnatomyFolderImage": AnatomyFolderImage,
    "AnatomyFolderReview": AnatomyFolderReview,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AnatomyFolderImage": "Approved Folder Image",
    "AnatomyFolderReview": "Anatomy Folder Review",
}
