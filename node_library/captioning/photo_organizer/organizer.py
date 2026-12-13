from contextlib import ExitStack, contextmanager, nullcontext
from time import monotonic
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

import comfy.model_management
import comfy.utils

from .run_report import RunObservation, format_report
from .uploads import UPLOADS


DESTINATION = "By Theme"
ENCODE_BATCH = 8
MAX_PREVIEW_GROUPS = 12
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif", ".gif"}


TIMED_STEPS = {
    "engine_selection": "Engine selection",
    "scanning": "Folder scan",
    "engine_loading": "Encoder loading",
    "preparing": "Photo preparation",
    "encoding": "Encoding (organizer elapsed)",
    "grouping": "Grouping",
    "contact_sheet": "Contact sheet",
    "move_plan": "Move plan",
    "server_move": "Server moves",
}


class StepTimings:
    def __init__(self, status=None, clock=monotonic):
        self.status = status
        self.clock = clock
        self.elapsed = {}
        self.last_stage = None

    @contextmanager
    def measure(self, stage):
        start = self.clock()
        if self.status is not None and stage != self.last_stage:
            self.last_stage = stage
            self.status("timing", active_step=stage, timings=dict(self.elapsed))
        try:
            yield
        finally:
            self.elapsed[stage] = self.elapsed.get(stage, 0) + self.clock() - start

    def summary(self):
        lines = ["Server step timings"]
        for stage, label in TIMED_STEPS.items():
            duration = f"{self.elapsed[stage]:.2f} s" if stage in self.elapsed else "Skipped"
            lines.append(f"{label}: {duration}")
        lines.append(f"Measured server total: {sum(self.elapsed.values()):.2f} s")
        return "\n".join(lines)


def scan_images(root, status=None):
    paths = []
    errors = []
    for directory, folders, files in os.walk(root, onerror=errors.append):
        parent = Path(directory)
        folders[:] = [
            name for name in folders
            if not name.startswith(".")
            and name != UPLOADS
            and parent / name != root / DESTINATION
            and not (parent / name).is_symlink()
        ]
        for name in files:
            path = parent / name
            if path.suffix.lower() in PHOTO_EXTENSIONS and not name.startswith(".") and not path.is_symlink():
                if path.is_file():
                    paths.append(path)
                    if status is not None and len(paths) % 64 == 0:
                        status("scanning", found=len(paths))
    return sorted(paths, key=lambda path: (str(path).casefold(), str(path))), [str(error) for error in errors]


def signature(path):
    info = path.stat(follow_symlinks=False)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def encode_images(paths, root, clip_vision, status=None, return_counts=False, timings=None):
    """Decode and submit photos in order, retaining only one input window.

    ``fill_capacity`` is deliberately an opt-in session property.  Saved
    workflows still use the historical eight-photo boundary even when a newer
    TensorRT plan happens to support a larger profile.
    """
    encoded = []
    errors = []
    counts = {"read_errors": 0, "rejected": 0, "submitted": 0}
    progress = comfy.utils.ProgressBar(len(paths))
    size = clip_vision.image_size
    prepare_image = getattr(clip_vision, "prepare_image", None)
    capacity = getattr(clip_vision, "fill_capacity", None)
    try:
        batch_size = int(capacity) if capacity is not None else ENCODE_BATCH
    except (TypeError, ValueError):
        batch_size = ENCODE_BATCH
    batch_size = max(1, batch_size)
    examined = 0
    images = []
    batch = []

    def submit_batch():
        if not images:
            return
        comfy.model_management.throw_exception_if_processing_interrupted()
        pixels = torch.from_numpy(np.stack(images)).float().div_(255)
        result = clip_vision.encode_image(pixels, crop=False).image_embeds
        if result is None or result.ndim != 2:
            raise ValueError(
                "Choose a vision model that provides one image embedding per photo."
            )
        features = result.detach().float().cpu().numpy()
        if len(features) != len(batch):
            raise ValueError(
                "Choose a vision model that provides one image embedding per photo."
            )
        counts["submitted"] += len(batch)
        for (path, before), vector in zip(batch, features, strict=True):
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm <= 0:
                counts["rejected"] += 1
                errors.append(f"{path.relative_to(root)} — no usable visual embedding")
                continue
            encoded.append((path, before, vector / norm))
        images.clear()
        batch.clear()

    def submit():
        if images:
            with timings.measure("encoding") if timings else nullcontext():
                submit_batch()

    def prepare(path):
        try:
            before = signature(path)
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                if prepare_image is not None:
                    square = prepare_image(image)
                else:
                    square = ImageOps.pad(
                        image, (size, size), Image.Resampling.LANCZOS, color="#727272"
                    )
            if before != signature(path):
                raise OSError("image changed while it was being read")
            batch.append((path, before))
            images.append(np.asarray(square))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            counts["read_errors"] += 1
            errors.append(f"{path.relative_to(root)} — {error}")

    for path in paths:
        # Cancellation during a partial window must not enqueue that window,
        # or leave a plan that could later be applied.
        comfy.model_management.throw_exception_if_processing_interrupted()
        with timings.measure("preparing") if timings else nullcontext():
            prepare(path)
        examined += 1
        progress.update_absolute(examined, len(paths))
        if status is not None:
            status(
                "preparing",
                done=examined,
                total=len(paths),
                prepared=len(encoded),
                skipped=counts["read_errors"] + counts["rejected"],
            )
        if len(images) == batch_size:
            submit()
        # Legacy mode preserves its old path-window boundaries: bad decodes
        # leave a short request. Maximum mode fills only with readable photos.
        if capacity is None and examined % batch_size == 0:
            submit()
    submit()
    if status is not None:
        status(
            "preparing",
            done=examined,
            total=len(paths),
            prepared=len(encoded),
            skipped=counts["read_errors"] + counts["rejected"],
        )
    return (encoded, errors, counts) if return_counts else (encoded, errors)


def group_images(encoded, threshold, status=None, cutoff_examples=None):
    if not encoded:
        return []
    vectors = np.stack([item[2] for item in encoded])
    centroids = np.empty_like(vectors)
    sums = np.empty_like(vectors)
    groups = []
    for i, vector in enumerate(vectors):
        if i % 64 == 0:
            comfy.model_management.throw_exception_if_processing_interrupted()
            if status is not None:
                status("grouping", done=i, total=len(encoded))
        if groups:
            scores = np.einsum("ij,j->i", centroids[:len(groups)], vector)
            best = int(scores.argmax())
            joins = bool(scores[best] >= threshold)
            if cutoff_examples is not None:
                score = float(scores[best])
                previous = cutoff_examples.get(joins)
                if previous is None or abs(score - threshold) < abs(previous[2] - threshold):
                    cutoff_examples[joins] = (i, groups[best][0], score)
            if joins:
                groups[best].append(i)
                sums[best] += vector
                centroids[best] = sums[best] / np.linalg.norm(sums[best])
                continue
        next_group = len(groups)
        centroids[next_group] = sums[next_group] = vector
        groups.append([i])
    clusters = sorted((group for group in groups if len(group) > 1), key=lambda group: (-len(group), group[0]))
    result = [(f"Theme {i:02d}", members) for i, members in enumerate(clusters, 1)]
    isolated = [group[0] for group in groups if len(group) == 1]
    if isolated:
        result.append(("Unmatched", isolated))
    return result


def paste_thumbnail(sheet, draw, path, x, y):
    try:
        with Image.open(path) as image:
            thumb = ImageOps.pad(
                ImageOps.exif_transpose(image).convert("RGB"),
                (128, 92),
                Image.Resampling.LANCZOS,
                color="#202733",
            )
        sheet.paste(thumb, (x, y))
    except (OSError, ValueError, Image.DecompressionBombError):
        draw.text((x, y + 28), "Preview unavailable", fill="#a9b5c7")


def make_preview(groups, encoded, threshold, cutoff_examples):
    shown = groups[:MAX_PREVIEW_GROUPS]
    cutoff_height = 98 + len(cutoff_examples) * 108 if cutoff_examples else 0
    sheet = Image.new("RGB", (560, cutoff_height + max(len(shown), 1) * 108 + 16), "#151b24")
    draw = ImageDraw.Draw(sheet)
    if cutoff_examples:
        draw.rectangle((8, 8, 551, cutoff_height - 4), fill="#202b38", outline="#415065")
        draw.text((18, 16), f"Similarity cutoff {threshold:.2f}", fill="#f5f7fb")
        draw.text((18, 33), "Lower cutoff makes joining easier. Higher cutoff requires a closer match.", fill="#cdd7e5")
        draw.text((18, 49), "Scores compare each photo with the group's average visual profile.", fill="#cdd7e5")
        draw.text((18, 65), "Closest scores on either side of the cutoff in this run", fill="#cdd7e5")
        draw.text((18, 83), "Photo being placed", fill="#f5f7fb")
        draw.text((156, 83), "First photo in best group", fill="#f5f7fb")
        track_start, track_end = 298, 529
        cutoff_x = track_start + round((threshold + 1) * (track_end - track_start) / 2)
        y = 98
        for joins, (photo, seed, score) in sorted(cutoff_examples.items(), reverse=True):
            paste_thumbnail(sheet, draw, encoded[photo][0], 18, y)
            paste_thumbnail(sheet, draw, encoded[seed][0], 156, y)
            label = "Joined the group" if joins else "Started a new group"
            color = "#a6e9c2" if joins else "#ffcf94"
            draw.text((track_start, y + 9), label, fill=color)
            draw.text((track_start, y + 28), f"Group score {score:.3f}", fill="#f5f7fb")
            track_y = y + 55
            draw.line((track_start, track_y, cutoff_x, track_y), fill="#9a744c", width=4)
            draw.line((cutoff_x, track_y, track_end, track_y), fill="#619c80", width=4)
            draw.line((cutoff_x, track_y - 9, cutoff_x, track_y + 9), fill="#e6edf6", width=2)
            score_x = track_start + round((max(-1, min(1, score)) + 1) * (track_end - track_start) / 2)
            draw.ellipse((score_x - 4, track_y - 4, score_x + 4, track_y + 4), fill=color, outline="#202b38")
            draw.text((track_start, y + 70), "-1", fill="#cdd7e5")
            draw.text((track_start + 38, y + 70), "Dot = score   Line = cutoff", fill="#cdd7e5")
            draw.text((track_end - 5, y + 70), "1", fill="#cdd7e5")
            y += 108
    if not shown:
        draw.text((16, 18), "No unorganized images found", fill="#f5f7fb")
    for row, (label, members) in enumerate(shown):
        y = cutoff_height + 12 + row * 108
        draw.text((15, y + 24), label, fill="#f5f7fb")
        draw.text((15, y + 44), f"{len(members)} images", fill="#a9b5c7")
        for index, member in enumerate(members[:3]):
            x = 142 + 136 * index
            paste_thumbnail(sheet, draw, encoded[member][0], x, y)
    return torch.from_numpy(np.array(sheet)).unsqueeze(0).float().div_(255)


def plan_groups(run, groups, encoded):
    plan = []
    for label, members in groups:
        used_names = set()
        for member in members:
            source, original_signature, _ = encoded[member]
            name = source.name
            index = 2
            while name.casefold() in used_names:
                name = f"{source.stem} ({index}){source.suffix}"
                index += 1
            used_names.add(name.casefold())
            plan.append((source, run / label / name, original_signature))
    return plan


def move_groups(root, out, groups, encoded, timings=None):
    with timings.measure("move_plan") if timings else nullcontext():
        out.mkdir(exist_ok=True)
        if out.is_symlink() or not out.is_dir():
            raise ValueError(f"{DESTINATION} must be a regular folder inside the source.")
        stamp = datetime.now().strftime("%Y-%m-%d %H%M%S")
        run = Path(tempfile.mkdtemp(prefix=f"{stamp} ", dir=out))
        plan = plan_groups(run, groups, encoded)
        manifest = run / "move-plan.json"
        manifest.write_text(json.dumps([
            {"from": str(source.relative_to(root)), "to": str(target.relative_to(root))}
            for source, target, _ in plan
        ], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with timings.measure("server_move") if timings else nullcontext():
        errors = []
        moved = 0
        progress = comfy.utils.ProgressBar(len(plan))
        for source, target, original_signature in plan:
            comfy.model_management.throw_exception_if_processing_interrupted()
            try:
                if source.is_symlink() or not source.resolve(strict=True).is_relative_to(root):
                    raise OSError("source is no longer inside the selected folder")
                if signature(source) != original_signature:
                    raise OSError("image changed after it was evaluated")
                target.parent.mkdir(exist_ok=True)
                target.touch(exist_ok=False)
                try:
                    shutil.move(str(source), str(target))
                except BaseException:
                    if source.exists():
                        target.unlink(missing_ok=True)
                    raise
                moved += 1
            except OSError as error:
                errors.append(f"{source.relative_to(root)} — {error}")
            finally:
                progress.update(1)
    return run, moved, errors


def organize_images(
    root, clip_vision, similarity, action, local_upload=None, vision_backend="CLIP ViT-H/14",
    requested_backend=None, engine_selection=None, status=None, *, requested_engine=None, observation=None, timings=None, selection_seconds=None,
):
    if requested_engine is None:
        requested_engine = engine_selection
    if observation is None:
        observation = RunObservation()
    observation.start()
    if timings is None:
        timings = StepTimings(status)
    if selection_seconds is not None:
        timings.elapsed["engine_selection"] = selection_seconds
    try:
        return _organize_images(root, clip_vision, similarity, action, local_upload, vision_backend,
                                requested_backend, requested_engine, status, observation, timings)
    finally:
        observation.finish()


def _organize_images(root, clip_vision, similarity, action, local_upload, vision_backend,
                     requested_backend, requested_engine, status, observation, timings):
    out = root / DESTINATION
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError(f"{DESTINATION} must be a regular folder inside the source.")

    if status is not None:
        status("scanning", found=0)
    with timings.measure("scanning"):
        photos, errors = scan_images(root, status)
    if status is not None:
        status("preparing", done=0, total=len(photos), prepared=0, skipped=0)
    resolved_engine = getattr(clip_vision, "engine_filename", None) or getattr(clip_vision, "engine", None)
    capacity = getattr(clip_vision, "capacity", None)
    batch_counts = {}
    open_encoder = getattr(clip_vision, "open_encoder", None)
    if photos:
        with ExitStack() as stack:
            with timings.measure("engine_loading") if open_encoder else nullcontext():
                encoder = stack.enter_context(open_encoder()) if open_encoder else clip_vision
            encoded, more_errors, counts = encode_images(
                photos, root, encoder, status, return_counts=True, timings=timings
            )
            batch_counts = dict(getattr(encoder, "batch_counts", {}))
            capacity = getattr(encoder, "capacity", None)
            del encoder
        errors.extend(more_errors)
    else:
        encoded = []
        counts = {"submitted": 0, "rejected": 0}
        if open_encoder and requested_backend == "DINOv3 TensorRT" and capacity is None:
            with timings.measure("engine_loading"), open_encoder() as encoder:
                capacity = encoder.capacity
    cutoff_examples = {} if action == "Preview" or local_upload else None
    with timings.measure("grouping") if encoded else nullcontext():
        groups = group_images(encoded, similarity, status, cutoff_examples)
    if status is not None:
        status("contact_sheet", prepared=len(encoded))
    with timings.measure("contact_sheet"):
        preview = make_preview(groups, encoded, similarity, cutoff_examples)
    report = [str(root), f"Similarity threshold: {similarity:.2f}", f"Images evaluated: {len(encoded)}"]
    unmatched = next((len(members) for label, members in groups if label == "Unmatched"), 0)
    group_count = sum(label != "Unmatched" for label, _ in groups)
    report.extend([
        f"Vision backend: {vision_backend}",
        f"{len(encoded) - unmatched} images in {group_count} groups · {unmatched} unmatched",
    ])
    if resolved_engine is not None:
        report.append(f"TensorRT engine: {resolved_engine}")
    if requested_backend == "Auto (prefer TensorRT)" and vision_backend == "CLIP ViT-H/14":
        report.append("Auto used CLIP because it could not open the configured TensorRT engine.")
    if local_upload:
        report.append("Preview only. Use Apply groups on this computer to move the originals.")
    elif action == "Move into theme folders" and groups:
        run, moved, move_errors = move_groups(root, out, groups, encoded, timings)
        errors.extend(move_errors)
        report.extend([f"Destination: {run}", f"Images moved: {moved}", f"Move plan: {run / 'move-plan.json'}"])
    elif action == "Preview":
        report.extend([f"Destination on move: {out}", "Preview only."])
    else:
        report.append("No images to move.")
    if len(groups) > MAX_PREVIEW_GROUPS:
        report.append(f"Contact sheet shows the first {MAX_PREVIEW_GROUPS} groups.")
    for label, members in groups:
        examples = ", ".join(str(encoded[i][0].relative_to(root)) for i in members[:3])
        report.append(f"{label} — {len(members)} images · {examples}")
    if errors:
        report.extend([f"Skipped or failed: {len(errors)}", *errors[:20]])
    plan = None
    if local_upload:
        with timings.measure("move_plan"):
            plan = [
                {"from": source.relative_to(root).as_posix(), "to": target.as_posix()}
                for source, target, _ in plan_groups(Path(), groups, encoded)
            ]
    skipped = len(photos) - len(encoded)
    if status is not None:
        status("ready", prepared=len(encoded), skipped=skipped, timings=dict(timings.elapsed))
    observation.finish()
    report.append(format_report(
        actual_backend=vision_backend, requested_backend=requested_backend, selection=requested_engine,
        resolved_engine=resolved_engine, capacity=capacity, batches=batch_counts, observation=observation,
        counts={"discovered": len(photos), "accepted": len(encoded), "skipped": skipped,
                "rejected": counts["rejected"], "submitted": counts["submitted"]},
    ))
    report.append(timings.summary())
    result = ("\n".join(report), preview)
    if local_upload:
        return {"ui": {"photo_organizer_plan": [{
            "upload": local_upload, "similarity": similarity, "vision_backend": requested_backend or vision_backend,
            "vision_engine": requested_engine, "resolved_vision_engine": resolved_engine, "moves": plan,
        }]}, "result": result}
    return result
