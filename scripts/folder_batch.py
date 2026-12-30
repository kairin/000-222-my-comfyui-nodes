"""Build a private batch plan from two nested image folders."""

import contextlib
import hashlib
import json
import os
import zipfile
from pathlib import Path

from launch import digest, require
from PIL import Image, ImageOps

EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


def scan(folder):
    seen = {}

    def fail(exc):
        raise exc

    for base, dirs, files in os.walk(folder, onerror=fail):
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".") and not (Path(base) / d).is_symlink()
        )
        for name in sorted(files):
            f = Path(base) / name
            if (
                name.startswith(".")
                or f.suffix.lower() not in EXT
                or f.is_symlink()
                or not f.is_file()
            ):
                continue
            with Image.open(f) as im:
                im.verify()
            seen.setdefault(digest(f), f)
    return seen


def detect_new(c, f, h, dest, run):
    from character_batch import detect, queue
    from launch import request
    from subject_depth import graph
    from subject_export import MODELS, export_frame

    stage = Path(c["worker"]) / "ComfyUI/input" / ("scan-" + h + ".png")
    stage.parent.mkdir(exist_ok=True)
    graphs = {k: graph(stage.name, k) for k in MODELS}
    available = set(request("object_info"))
    absent = {n["class_type"] for g in graphs.values() for n in g.values()} - available
    if absent:
        return "Missing depth nodes: " + ", ".join(sorted(absent))
    with Image.open(f) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((768, 768))
        image.info.clear()
        image.save(stage)
    raw = run / "Raw"
    work = run / "Analysis" / ("scan-" + h)
    if work.exists():
        return "Interrupted scan. Inspect before retry."
    work.mkdir()
    graphs["sam"] = detect(stage.name, "scan")
    graphs["sam"]["38"]["inputs"]["text"] = "man:16"
    graphs["sam"]["40"]["inputs"]["threshold"] = 0.35
    results = {}
    for k, g in graphs.items():
        if k != "sam":
            g["72"] = g.pop("9")
        g["72"]["class_type"] = "SaveImage"
        g["72"]["inputs"]["filename_prefix"] = "scan-" + h + "-" + k
        results[k] = []
        for i, data in enumerate(queue(g, raw)):
            p = work / f"{k}-{i}.png"
            p.write_bytes(data)
            results[k].append(p)
    if any(len(results[k]) != 1 for k in MODELS):
        return "Depth output count"
    export_frame(f, {k: results[k][0] for k in MODELS}, results["sam"], dest)
    return None


def plan(c, targets, references, jewellery=False, mode="training", seed=3510):
    from colab_persistence import guard

    require(
        c["approved"] is True and mode in ("training", "comparison"),
        "Confirm session and mode",
    )
    c.pop("jobs_digest", None)
    c.pop("reviewed", None)
    c["generate"] = False
    root = Path(c["root"]).resolve()
    run = root / "Results" / c["run_name"]
    guard(run)
    paths = []
    for value in (targets, references):
        p = (root / value).resolve()
        require(
            p.is_dir()
            and root in p.parents
            and p.relative_to(root).parts[0]
            not in {"Results", "Runtime", "Review", "Masks"},
            "Choose an input folder inside Ideogram",
        )
        paths.append(p)
    a, b = paths
    require(
        a != b and a not in b.parents and b not in a.parents,
        "Choose separate input and reference trees",
    )
    src, refs = scan(a), scan(b)
    ring_sha = c.get("ring_sha256")
    ring = refs.pop(ring_sha, None) if ring_sha else None
    require(not jewellery or ring is not None, "Missing verified ring reference")
    require(
        src
        and refs
        and not set(src).intersection(refs)
        and (ring_sha not in src if ring_sha else True),
        "Empty or overlapping images",
    )
    print("SCAN", len(src), "targets", len(refs), "characters")
    review = root / c.get("review_zip", "Review/target-review.zip")
    decisions = root / "Review/subject-choices.json"
    choices = json.loads(decisions.read_text()) if decisions.exists() else {}
    known = {}
    if review.exists() and c.get("review_sha256"):
        require(digest(review) == c["review_sha256"], "Unexpected review archive")
        with zipfile.ZipFile(review) as z:
            for path in z.namelist():
                if path.endswith("/boxes.json"):
                    rec = json.loads(z.read(path))
                    known[rec["sha256"]] = (path, rec)
    analysis = run / "Analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    jobs = []
    held = []

    def rel(p):
        return str(p.relative_to(root))

    z = zipfile.ZipFile(review) if known else contextlib.nullcontext()
    with z:
        for h, f in src.items():
            dest = analysis / h
            boxes = dest / "boxes.json"
            if h in known:
                path, record = known[h]
                dest.mkdir(exist_ok=True)
                for item in record["boxes"]:
                    name = item["mask"]
                    require(Path(name).name == name, "Invalid mask name")
                    payload = z.read(str(Path(path).parent / name))
                    mask = dest / name
                    if not mask.exists():
                        mask.write_bytes(payload)
                    require(mask.read_bytes() == payload, "Changed candidate mask")
                record["source"] = f.name
                if not boxes.exists():
                    boxes.write_text(json.dumps(record))
                require(
                    json.loads(boxes.read_text()) == record, "Conflicting selection"
                )
            elif not boxes.exists():
                reason = detect_new(c, f, h, dest, run)
                if reason:
                    held.append([rel(f), reason])
                    continue
            rec = json.loads(boxes.read_text())
            require(rec["sha256"] == h and rec["source"] == f.name, "Source mismatch")
            selected = rec.get("proposed")
            if h in choices:
                choice = choices[h]
                selected = choice["candidate"]
                match = next(
                    (
                        box
                        for box in rec["boxes"]
                        if isinstance(selected, int)
                        and not isinstance(selected, bool)
                        and box["id"] == selected
                    ),
                    None,
                )
                require(
                    match and digest(dest / match["mask"]) == choice["mask_sha256"],
                    "Invalid reviewed mask",
                )
            if selected is None:
                held.append([rel(f), rec["reason"]])
                continue
            sel_box = next((box for box in rec["boxes"] if box["id"] == selected), None)
            require(sel_box is not None, "Selected box missing from record")
            for rh, ref in refs.items():
                j = {
                    "source": rel(f),
                    "target_sha256": h,
                    "reference": rel(ref),
                    "character_sha256": rh,
                    "boxes": rel(boxes),
                    "approved_ids": [selected],
                    "selected_mask_sha256": digest(dest / sel_box["mask"]),
                    "authorized": True,
                    "variation_mode": mode,
                    "seed": seed,
                }
                if h in choices:
                    j["manual_mask_sha256"] = choice["mask_sha256"]
                if jewellery:
                    j.update(
                        jewellery_reference=rel(ring),
                        jewellery_sha256=digest(ring),
                        all_visible_men_are_adults=True,
                    )
                jobs.append(j)

    def record_file(prefix, rows):
        payload = json.dumps(rows, sort_keys=True, indent=2).encode()
        file = run / (prefix + "-" + hashlib.sha256(payload).hexdigest() + ".json")
        if not file.exists():
            with file.open("xb") as stream:
                stream.write(payload)
        require(file.read_bytes() == payload, "Plan conflict")
        return file

    record_file("held", held)
    print(
        "PLAN",
        len(jobs),
        "pairings, at most",
        len(jobs) * 6,
        "outputs;",
        len(held),
        "targets held. See Results for details.",
    )
    require(jobs, "No unambiguous targets")
    manifest = record_file("plan", jobs)
    c.update(
        jobs_path=str(manifest),
        target_folder=str(a),
        jobs_digest=digest(manifest),
        variants=[mode] + (["jewellery"] if jewellery else []),
        expanded_digest=hashlib.sha256(
            json.dumps(jobs, sort_keys=True).encode()
        ).hexdigest(),
    )


def archive_completed(c, ledger, verify):
    """Only after visual acceptance and Drive API verification. Never remove an input on failed Drive sync."""
    require(
        c.get("results_id"),
        "results_id is required to verify Drive sync before moving originals",
    )
    import re
    import shutil
    from collections import defaultdict

    from batch_stage import _compute_job_key
    from character_batch import BRANCHES

    root = Path(c["root"]).resolve()
    run = root / "Results" / c["run_name"]
    manifest = Path(c["jobs_path"])
    require(
        manifest.parent == run and digest(manifest) == c["jobs_digest"], "Changed plan"
    )
    groups = defaultdict(list)
    for job in json.loads(manifest.read_text()):
        groups[job["source"]].append(job)
    pending = []
    for name, jobs in groups.items():
        keys = [_compute_job_key(j, j["variation_mode"]) for j in jobs]
        if not all(
            ledger["jobs"].get(k, {}).get("state") == "done"
            and ledger["jobs"][k].get("review_status") == "approved"
            for k in keys
        ):
            continue
        src = root / name
        require(
            src.resolve() == src
            and src.is_relative_to(Path(c["target_folder"]))
            and not src.is_symlink(),
            "Invalid source",
        )
        h = jobs[0]["target_sha256"]
        require(re.fullmatch("[a-f0-9]{64}", h), "Invalid source digest")
        folder = run / "Analysis" / h
        require(
            folder.resolve() == folder
            and json.loads((folder / "boxes.json").read_text())["sha256"] == h,
            "Missing target record",
        )
        for k in keys:
            data = json.loads((folder / (k + ".json")).read_text())
            require(
                [r["branch"] for r in data["branches"]] == list(BRANCHES),
                "Incomplete branch list",
            )
            for r in data["branches"]:
                require(
                    r["status"] == "complete"
                    and r["source_sha256"] == h
                    and re.fullmatch("[a-f0-9]{64}", r["id"]),
                    "Incomplete output",
                )
                out = run / r["id"]
                require(
                    digest(out / "result.png") == (out / "done").read_text(),
                    "Invalid result hash",
                )
        dst = folder / src.name
        require(not dst.is_symlink(), "Linked destination")
        if src.exists():
            require(src.is_file() and digest(src) == h, "Changed input")
            if not dst.exists():
                with src.open("rb") as f, dst.open("xb") as g:
                    shutil.copyfileobj(f, g)
            pending.append((src, dst, h))
        require(digest(dst) == h, "Missing or conflicting archived original")
    verify(run, c["results_id"])
    for src, dst, h in pending:
        require(
            src.resolve() == src
            and dst.resolve() == dst
            and digest(src) == h
            and digest(dst) == h,
            "Changed file before move",
        )
        src.unlink()
    print("PASS verified and moved", len(pending), "originals")
