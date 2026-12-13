"""Review and edit the text sidecars written by a caption run."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from threading import RLock


CAPTION_WRITE_LOCK = RLock()
RECEIPT_DIR = Path.home() / ".local/state/spark-caption-review"
RUN_ID = re.compile(r"[a-f0-9]{32}")


def write_bytes(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".review-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def caption_segments(text, tag_list, mode):
    if tag_list:
        return [segment.strip() for segment in text.split(",") if segment.strip()]
    punctuation = r"(?<=[.!?;,])\s+" if mode == "part" else r"(?<=[.!?])\s+"
    return [segment.strip() for segment in re.split(punctuation, text) if segment.strip()]


def add_review_segments(entry, tag_list):
    if entry["file"].endswith(".txt"):
        entry["segments"] = {
            mode: caption_segments(entry["final"], tag_list, mode)
            for mode in ("sentence", "part")
        }


def join_remaining(segments, selected, tag_list, mode):
    retained = [(index, part) for index, part in enumerate(segments) if index not in selected]
    if tag_list:
        return ", ".join(part for _, part in retained)
    if mode == "sentence":
        return " ".join(part for _, part in retained)
    result = []
    for position, (index, part) in enumerate(retained):
        following = retained[position + 1][0] if position + 1 < len(retained) else len(segments)
        if part.endswith((",", ";")) and following > index + 1:
            stop = next((item[-1] for item in reversed(segments[index + 1:following]) if item.endswith((".", "!", "?"))), "")
            if stop or following == len(segments):
                part = part.rstrip(",;") + stop
        result.append(part)
    return " ".join(result)


def write_review(result_dir, root, report, tag_list, archive_paths=()):
    report.update(revision=0, tag_list=tag_list)
    for entry in report["entries"]:
        add_review_segments(entry, tag_list)
    report["editable"] = not report.get("preview_only") and any("segments" in entry for entry in report["entries"])
    data = json_bytes(report)
    write_bytes(result_dir / "results.json", data)
    if report["editable"]:
        RECEIPT_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        receipt = {
            "root": str(root),
            "archive": [path.relative_to(root).as_posix() for path in archive_paths],
            "manifest_sha256": hashlib.sha256(data).hexdigest(),
        }
        write_bytes(RECEIPT_DIR / (result_dir.name + ".json"), json_bytes(receipt))


class StaleCaptionError(ValueError):
    pass


def read_review(result_dir, revision):
    if not RUN_ID.fullmatch(result_dir.name):
        raise ValueError("Invalid caption run.")
    manifest = result_dir / "results.json"
    receipt_path = RECEIPT_DIR / (result_dir.name + ".json")
    if not receipt_path.is_file() or not manifest.is_file():
        raise FileNotFoundError("This caption run is no longer available for editing.")
    original_manifest = manifest.read_bytes()
    original_receipt = receipt_path.read_bytes()
    receipt = json.loads(original_receipt)
    if receipt["manifest_sha256"] != hashlib.sha256(original_manifest).hexdigest():
        raise StaleCaptionError("The caption review data changed. Reload the run.")
    report = json.loads(original_manifest)
    if type(revision) is not int or revision != report["revision"]:
        raise StaleCaptionError("This caption run was edited. Reload before editing again.")
    root = Path(receipt["root"])
    if not root.is_dir() or root.resolve() != root:
        raise StaleCaptionError("The caption folder moved.")
    return manifest, receipt_path, original_manifest, original_receipt, receipt, report, root


def selected_parts(root, report, payload):
    mode = payload.get("mode")
    edits = payload.get("edits")
    if mode not in ("sentence", "part") or not isinstance(edits, list) or not edits:
        raise ValueError("Select one or more caption parts.")
    seen = set()
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("Invalid caption selection.")
        index, selected = edit.get("entry"), edit.get("parts")
        if (type(index) is not int or index in seen or not 0 <= index < len(report["entries"])
                or not isinstance(selected, list) or not selected):
            raise ValueError("Invalid caption selection.")
        seen.add(index)
        entry = report["entries"][index]
        segments = entry.get("segments", {}).get(mode)
        if segments is None or any(type(part) is not int or not 0 <= part < len(segments) for part in selected):
            raise ValueError("A selected part no longer exists.")
        path = root / entry["file"]
        if (not path.is_relative_to(root) or path.suffix != ".txt" or path.resolve() != path
                or not path.is_file() or path.read_text(encoding="utf-8") != entry["final"] + "\n"):
            raise StaleCaptionError("A selected caption changed on disk. Start from the latest caption run.")
        yield index, entry, path, segments, set(selected), edit


def replacement_text(original, proposed, tag_list):
    if not isinstance(proposed, str) or len(proposed) > 4000 or not proposed.strip():
        raise ValueError("Each replacement must contain between 1 and 4,000 characters.")
    proposed = " ".join(proposed.split())
    if not proposed.strip(".!?,;:"):
        raise ValueError("The replacement needs text beyond punctuation.")
    if tag_list:
        return proposed.strip(", ")
    if original.endswith((".", "!", "?", ",", ";", ":")):
        return proposed.rstrip(".!?,;:") + original[-1]
    return proposed


def apply_review_edit(result_dir, payload, save_caption, save_archive, *, rephrase=False):
    mode = payload.get("mode")
    with CAPTION_WRITE_LOCK:
        manifest, receipt_path, original_manifest, original_receipt, receipt, report, root = read_review(
            result_dir, payload.get("revision"),
        )
        changes = []
        for _, entry, path, segments, selected, edit in selected_parts(root, report, payload):
            original = entry["final"]
            if rephrase:
                proposed = edit.get("replacements")
                if not isinstance(proposed, dict) or set(proposed) != {str(part) for part in selected}:
                    raise ValueError("Provide one replacement for each selected part.")
                segments = [
                    replacement_text(segment, proposed[str(index)], report["tag_list"]) if index in selected else segment
                    for index, segment in enumerate(segments)
                ]
            entry["final"] = join_remaining(segments, set() if rephrase else selected, report["tag_list"], mode)
            add_review_segments(entry, report["tag_list"])
            changes.append((path, original, entry["final"]))
        report["revision"] += 1
        applied = []
        try:
            for path, original, replacement in changes:
                if not save_caption(path, replacement, overwrite=True):
                    raise StaleCaptionError("A selected caption could not be written.")
                applied.append((path, original))
            data = json_bytes(report)
            receipt["manifest_sha256"] = hashlib.sha256(data).hexdigest()
            write_bytes(manifest, data)
            write_bytes(receipt_path, json_bytes(receipt))
            if receipt["archive"]:
                archive_paths = [root / name for name in receipt["archive"]]
                if any(not path.is_relative_to(root) or path.resolve() != path for path in archive_paths):
                    raise StaleCaptionError("A file in the caption archive moved.")
                save_archive(root, [path for path in archive_paths if path.is_file()])
        except (OSError, ValueError):
            for path, original in reversed(applied):
                save_caption(path, original, overwrite=True)
            write_bytes(manifest, original_manifest)
            write_bytes(receipt_path, original_receipt)
            raise
        return report
