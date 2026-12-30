"""One local ComfyUI queue, one batch, persistent results under a fresh run directory."""

import argparse
import hashlib
import io
import json
import time
import urllib.request
from functools import partial
from pathlib import Path

from PIL import Image, ImageChops, ImageOps


def detect(source, prefix):
    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    return {
        "4": node(
            "CheckpointLoaderSimple",
            ckpt_name="SAM 3.1/sam3.1_multiplex_fp16.safetensors",
        ),
        "5": node("LoadImage", image=source),
        "38": node("CLIPTextEncode", clip=["4", 1], text="person:16"),
        "40": node(
            "SAM3_Detect",
            model=["4", 0],
            image=["5", 0],
            conditioning=["38", 0],
            threshold=0.5,
            refine_iterations=2,
            individual_masks=True,
        ),
        "41": node("MaskToImage", mask=["40", 0]),
        "72": node("SaveImage", images=["41", 0], filename_prefix=prefix),
    }


def queue(graph, output, *, on_accepted=None, output_node=None):
    if output_node is not None:
        target_nodes = (str(output_node),)
    elif (
        isinstance(graph, dict)
        and "72" in graph
        and isinstance(graph["72"], dict)
        and graph["72"].get("class_type") == "SaveImage"
    ):
        target_nodes = ("72",)
    elif isinstance(graph, dict):
        target_nodes = tuple(
            str(nid)
            for nid, spec in graph.items()
            if isinstance(spec, dict) and spec.get("class_type") == "SaveImage"
        )
    else:
        target_nodes = ()
    if not target_nodes:
        raise ValueError("graph has no SaveImage output node")

    def call(endpoint, data=None):
        request = urllib.request.Request(
            "http://127.0.0.1:8188/" + endpoint,
            data,
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    pid = call("prompt", json.dumps({"prompt": graph}).encode())["prompt_id"]
    if not isinstance(pid, str) or not pid.strip():
        raise ValueError("invalid prompt acknowledgement")
    if on_accepted is not None:
        on_accepted(pid)
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        history = call("history/" + pid)
        if pid in history:
            entry = history[pid]
            if entry["status"]["status_str"] != "success":
                raise RuntimeError("ComfyUI job failed")
            outputs = entry.get("outputs")
            if not isinstance(outputs, dict):
                raise ValueError("missing outputs in history entry")
            files = []
            output_root = output.resolve()
            for nid in target_nodes:
                if nid not in outputs:
                    raise KeyError(f"missing output for node {nid}")
                node_output = outputs[nid]
                images = (
                    node_output.get("images") if isinstance(node_output, dict) else None
                )
                if not isinstance(images, list) or not images:
                    raise ValueError(f"output node {nid} produced no images")
                for item in images:
                    path = (output / item["subfolder"] / item["filename"]).resolve()
                    if item["type"] != "output" or not path.is_relative_to(output_root):
                        raise ValueError("unexpected output")
                    files.append(path.read_bytes())
            return files
        time.sleep(1)
    raise TimeoutError("check queue before retry")


def png(data):
    with Image.open(io.BytesIO(data)) as image:
        result = ImageOps.exif_transpose(image).convert("RGB")
    buf = io.BytesIO()
    result.save(buf, "PNG")
    return buf.getvalue()


def save(path, data):
    with path.open("xb") as stream:
        stream.write(data)
    if path.read_bytes() != data:
        raise OSError("readback failed")


def placement_masks(people, anchors, size):
    """Require two distinct visible anchors per subject and no overlapping edits."""

    def binary(data):
        im = Image.open(io.BytesIO(data)).convert("L")
        if im.size != size:
            raise ValueError("wrong detection dimensions")
        return im.point(lambda x: 255 if x >= 128 else 0)

    bodies = [binary(p) for p in people]
    points = [[] for _ in bodies]
    if not bodies or len(anchors) != 2 * len(bodies):
        return []
    for data in anchors:
        rect = binary(data).getbbox()
        if not rect:
            return []
        left, t, r, b = rect
        center = ((left + r) // 2, (t + b) // 2)
        owners = [j for j, body in enumerate(bodies) if body.getpixel(center)]
        if len(owners) != 1:
            return []
        points[owners[0]].append(center)
    plans = []
    for pair in points:
        if len(pair) != 2:
            return []
        (x, y), (u, v) = sorted(pair)
        span = u - x
        if span < 16 or abs(y - v) > span * 0.4:
            return []
        plans.append(sorted(pair))
    return plans, bodies


def choose_template(masks, points, size):
    """Prefer the wider complete detection anchored near either side."""
    span = points[1][0] - points[0][0]
    choices = []
    for index, payload in enumerate(masks):
        mask = Image.open(io.BytesIO(payload)).convert("L")
        if mask.size != size:
            return None
        mask = mask.point(lambda x: 255 if x >= 128 else 0)
        rect = mask.getbbox()
        if not rect:
            continue
        left, t, r, b = rect
        w, h = r - left, b - t
        if not (
            0.04 * span <= w <= 0.25 * span
            and 0.3 * span <= h <= 0.9 * span
            and h >= 2 * w
        ):
            continue
        if left == 0 or t == 0 or r == size[0] or b == size[1]:
            continue
        if any(not mask.crop((left, y, r, y + 1)).getbbox() for y in range(t, b)):
            continue
        for side, (x, y) in enumerate(points):
            if abs((left + r) / 2 - x) > span * 0.08 or abs(t - y) > span * 0.1:
                continue
            positions = [(left + px - x, t + py - y) for px, py in points]
            if any(
                a < 0 or c < 0 or a + w > size[0] or c + h > size[1]
                for a, c in positions
            ):
                continue
            choices.append((w, h, index, side, rect, positions, mask))
    return max(choices, key=lambda item: item[:2], default=None)


def pair_graph(current, raw, template, rect, positions, prefix):
    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    left, t, r, b = rect
    crop = {"x": left, "y": t, "width": r - left, "height": b - t}
    graph = {
        "1": node("LoadImage", image=current),
        "2": node("LoadImage", image=raw),
        "3": node("LoadImage", image=template),
        "8": node("ImageToMask", image=["3", 0], channel="red"),
        "4": node("ImageCrop", image=["2", 0], **crop),
        "5": node("CropMask", mask=["8", 0], **crop),
    }
    previous = "1"
    for key, (x, y) in zip(("6", "7"), positions):
        graph[key] = node(
            "ImageCompositeMasked",
            destination=[previous, 0],
            source=["4", 0],
            mask=["5", 0],
            resize_source=False,
            x=x,
            y=y,
        )
        previous = key
    graph["72"] = node("SaveImage", images=["7", 0], filename_prefix=prefix)
    return graph


def mask_png(mask):
    buf = io.BytesIO()
    mask.convert("RGB").save(buf, "PNG")
    return buf.getvalue()


def jewellery_pass(data, ref, seed, key, dest, stage, submit, output):
    from character_graph import build

    current = stage("finished", data)
    detections = []
    for label, query in (("men", "man:16"), ("anchors", "nipple:32")):
        graph = detect(current, key + "__SAM3.1__" + label)
        graph["38"]["inputs"]["text"] = query
        masks = submit(graph, output)
        for i, m in enumerate(masks):
            save(dest / f"SAM3.1-{label}-{i}.png", m)
        detections.append(masks)
    base = Image.open(io.BytesIO(data)).convert("RGB")
    plans = placement_masks(*detections, base.size)
    if not plans:
        return None
    plans, bodies = plans
    reference = stage("jewellery", ref)
    caption = (
        "Edit image one. On the indicated adult man's visible chest, match the jewellery in image two: "
        "one small gold hoop at each nipple, each with a fine dangling gold chain and matching gold crucifix. "
        "Match the reference proportions, gravity, perspective, reflections and shadows. Preserve all anatomy, clothing and other details."
    )
    for i, points in enumerate(plans):
        label = f"jewellery-{i}"
        graph = build(
            current,
            reference,
            "unused.png",
            caption + f" Target coordinates (x,y) in pixels: {points}.",
            (seed + i + 1) % 2**63,
            key + "__ideogram_4.6__raw-" + label,
        )
        # Segmentation needs the complete chain, including any overhang.
        del graph["6"], graph["16"]
        graph["72"]["inputs"]["images"] = ["15", 0]
        renders = submit(graph, output)
        for j, payload in enumerate(renders):
            save(dest / f"ideogram_4.6-raw-{label}-{j}.png", payload)
        if len(renders) != 1:
            return None
        raw = Image.open(io.BytesIO(renders[0])).convert("RGB")
        if raw.size != base.size:
            return None
        raw_name = stage(label + "-raw", renders[0])
        detector = detect(raw_name, key + "__SAM3.1__gold-" + str(i))
        detector["38"]["inputs"]["text"] = "gold jewelry:4"
        detector["40"]["inputs"]["threshold"] = 0.2
        candidates = submit(detector, output)
        for j, payload in enumerate(candidates):
            save(dest / f"SAM3.1-{label}-{j}.png", payload)
        chosen = choose_template(candidates, points, base.size)
        if chosen is None:
            return None
        w, h, index, side, rect, positions, template = chosen
        template_bytes = mask_png(template)
        save(dest / f"{label}-template.png", template_bytes)
        union = Image.new("L", base.size)
        patch = template.crop(rect)
        regions = []
        for x, y in positions:
            region = (x, y, x + w, y + h)
            if any(
                j != i and ImageChops.multiply(body.crop(region), patch).getbbox()
                for j, body in enumerate(bodies)
            ):
                return None
            union.paste(patch, (x, y))
            regions.append(region)
        save(dest / f"{label}-mask.png", mask_png(union))
        metadata = {
            "model": graph["1"]["inputs"]["unet_name"],
            "reference_sha256": hashlib.sha256(ref).hexdigest(),
            "anchors": points,
            "seed": graph["13"]["inputs"]["noise_seed"],
            "candidate": index,
            "template_side": side,
            "crop": rect,
            "placements": regions,
        }
        save(dest / f"{label}.json", json.dumps(metadata, indent=2).encode())
        pair = pair_graph(
            current,
            raw_name,
            stage(label + "-template", template_bytes),
            rect,
            positions,
            key + "__ideogram_4.6__matched-" + label,
        )
        results = submit(pair, output)
        for j, payload in enumerate(results):
            save(dest / f"ideogram_4.6-matched-{label}-{j}.png", payload)
        if len(results) != 1:
            return None
        data = results[0]
        edited = Image.open(io.BytesIO(data)).convert("RGB")
        if edited.size != base.size:
            return None
        diff = ImageChops.difference(base, edited)
        if ImageChops.multiply(diff, ImageOps.invert(union).convert("RGB")).getbbox():
            return None
        for region in regions:
            mismatch = ImageChops.difference(edited.crop(region), raw.crop(rect))
            if (
                ImageChops.multiply(mismatch, patch.convert("RGB")).getbbox()
                or not diff.crop(region).getbbox()
            ):
                return None
        base = edited
        if i + 1 < len(plans):
            current = stage(label + "-result", data)
    return data


def process(source, reference, job, run, submit=queue, *, override=None, receipt=None):
    from character_graph import build

    seed = job.get("seed", 0)
    caption = job.get(
        "caption",
        "Replace only the selected person in image one with the character in image two. Preserve pose, action, lighting and scene.",
    )
    if (
        job.get("authorized") is not True
        or not isinstance(seed, int)
        or isinstance(seed, bool)
        or not 0 <= seed < 2**63
    ):
        raise ValueError("authorize inputs and check seed")

    def read(name):
        path = (job["assets"] / name).resolve()
        if not path.is_relative_to(job["assets"].resolve()):
            raise ValueError("outside assets")
        return png(path.read_bytes())

    src_path = (job["assets"] / source).resolve()
    if not src_path.is_relative_to(job["assets"].resolve()) or not src_path.is_file():
        raise ValueError("invalid source path")
    src_raw = src_path.read_bytes()
    if (
        job.get("expected_source_sha256")
        and hashlib.sha256(src_raw).hexdigest() != job["expected_source_sha256"]
    ):
        raise ValueError("source changed during variations")
    ref_path = (job["assets"] / reference).resolve()
    if not ref_path.is_relative_to(job["assets"].resolve()) or not ref_path.is_file():
        raise ValueError("invalid reference path")
    ref_raw = ref_path.read_bytes()
    if (
        job.get("character_sha256")
        and hashlib.sha256(ref_raw).hexdigest() != job["character_sha256"]
    ):
        raise ValueError("reference changed before render")
    src, ref = png(src_raw), png(ref_raw)
    mask = (
        override
        if override is not None
        else (read(job["mask"]) if job.get("mask") else None)
    )
    jewel = None
    if "jewellery_reference" in job:
        if job.get("all_visible_men_are_adults") is not True:
            raise ValueError("confirm adult subjects before enabling jewellery")
        jewel_raw_path = (job["assets"] / job["jewellery_reference"]).resolve()
        if (
            not jewel_raw_path.is_relative_to(job["assets"].resolve())
            or not jewel_raw_path.is_file()
        ):
            raise ValueError("invalid jewellery reference path")
        jewel_raw = jewel_raw_path.read_bytes()
        if (
            job.get("jewellery_sha256")
            and hashlib.sha256(jewel_raw).hexdigest() != job["jewellery_sha256"]
        ):
            raise ValueError("jewellery reference hash mismatch")
        jewel = png(jewel_raw)
    key = hashlib.sha256(
        json.dumps(
            [
                "ideogram-character-v2",
                *(
                    ["matched-pair-v2", hashlib.sha256(jewel).hexdigest()]
                    if jewel
                    else []
                ),
                caption,
                seed,
                job.get("single_person", False),
                *[hashlib.sha256(x).hexdigest() for x in (src, ref, mask or b"")],
            ]
        ).encode()
    ).hexdigest()
    if receipt is not None:
        receipt["id"] = key
    dest = run / key
    try:
        dest.mkdir()
    except FileExistsError:
        if (dest / "done").exists() and hashlib.sha256(
            (dest / "result.png").read_bytes()
        ).hexdigest() == (dest / "done").read_text():
            return "complete"
        return "held"

    save(
        dest / "job.json",
        json.dumps(
            {
                "id": key,
                "original_name": Path(source).name,
                "reference_name": Path(reference).name,
                "reference_sha256": hashlib.sha256(ref).hexdigest(),
                "seed": seed,
            }
        ).encode(),
    )

    if submit is queue:
        submission = 0

        def record_submission(prompt_id):
            nonlocal submission
            submission += 1
            data = {"job_id": key, "prompt_id": prompt_id, "submission": submission}
            save(dest / f"submission-{submission:04d}.json", json.dumps(data).encode())

        submit = partial(queue, on_accepted=record_submission)

    def stage(label, data):
        path = job["comfy"] / "input" / (key + label + ".png")
        save(path, data)
        return path.name

    name = stage("source", src)
    output = job.get("raw", job["comfy"] / "output")
    if mask is None:
        candidates = submit(detect(name, key + "detect"), output)
        for i, data in enumerate(candidates):
            save(dest / f"candidate-{i}.png", data)
        if len(candidates) != 1 or job.get("single_person") is not True:
            return "review"
        mask = candidates[0]
    base = Image.open(io.BytesIO(src))
    region = Image.open(io.BytesIO(mask)).convert("L")
    if region.size != base.size or region.getextrema() != (0, 255):
        return "review"
    save(dest / "mask.png", mask)
    graph = build(
        name, stage("reference", ref), stage("mask", mask), caption, seed, key + "edit"
    )
    results = submit(graph, output)
    for index, data in enumerate(results):
        save(dest / f"render-{index}.png", data)
    if len(results) != 1:
        return "review"
    result = Image.open(io.BytesIO(results[0])).convert("RGB")
    if result.size != base.size:
        return "review"
    diff = ImageChops.difference(base, result)
    if (
        not diff.getbbox()
        or Image.composite(
            diff, Image.new("RGB", base.size), region.point(lambda x: 0 if x else 255)
        ).getbbox()
    ):
        return "review"
    if jewel:
        final = jewellery_pass(
            results[0], jewel, seed, key, dest, stage, submit, output
        )
        if final is None:
            return "review"
        results = [final]
        save(dest / "ideogram_4.6-final.png", final)
    save(dest / "result.png", results[0])
    save(dest / "done", hashlib.sha256(results[0]).hexdigest().encode())
    return "complete"


BRANCHES = ("apple-h", "apple-l", "mono", "nested", "v2", "largest")


def selections(record, approved):
    for branch in BRANCHES:
        candidates = (
            [record["largest"]]
            if branch == "largest"
            else record["nearest"].get(branch, [])
        )
        valid = [
            box
            for box in record["boxes"]
            if box["eligible"] and box["id"] in approved and candidates == [box["id"]]
        ]
        yield branch, valid[0] if len(valid) == 1 else None


def variations(job, run, submit=queue):
    """Consume one shared depth/SAM export. Never authorize a new target by depth alone."""
    mode = job["variation_mode"]
    seed = job.get("seed", 0)
    if (
        mode not in ("training", "comparison")
        or not isinstance(seed, int)
        or isinstance(seed, bool)
        or not 0 <= seed < 2**63
        or job.get("authorized") is not True
    ):
        raise ValueError("invalid variation request")

    def asset(name):
        path = (job["assets"] / name).resolve()
        if not path.is_relative_to(job["assets"].resolve()):
            raise ValueError("outside assets")
        return path

    path = asset(job["boxes"])
    record = json.loads(path.read_text())
    source = asset(job["source"])
    source_raw = source.read_bytes()
    if job.get("target_sha256") and (
        hashlib.sha256(source_raw).hexdigest() != job["target_sha256"]
        or record["sha256"] != job["target_sha256"]
    ):
        raise ValueError("target differs from plan")
    if (
        source.name != record["source"]
        or hashlib.sha256(source_raw).hexdigest() != record["sha256"]
    ):
        raise ValueError("source mismatch")
    size = tuple(record["source_size"])
    if Image.open(io.BytesIO(png(source_raw))).size != size:
        raise ValueError("size mismatch")
    approved = job.get("approved_ids")
    if not isinstance(approved, list) or not all(
        isinstance(x, int) and not isinstance(x, bool) for x in approved
    ):
        raise ValueError("supply reviewed subject IDs")
    limit = None
    if job.get("mask"):
        limit = Image.open(asset(job["mask"])).convert("L")
        if limit.size != size:
            raise ValueError("edit mask mismatch")
    box_raw_masks = {
        b["id"]: asset(path.parent / b["mask"]).read_bytes()
        for b in record["boxes"]
        if b["id"] in approved
    }
    if job.get("selected_mask_sha256"):
        sel_ids = [b["id"] for b in record["boxes"] if b["id"] in approved]
        if (
            len(sel_ids) != 1
            or hashlib.sha256(box_raw_masks[sel_ids[0]]).hexdigest()
            != job["selected_mask_sha256"]
        ):
            raise ValueError("selected mask differs from plan")
    rows = []
    seen = {}
    branches = selections(record, approved)
    if job.get("manual_mask_sha256"):
        target = next((b for b in record["boxes"] if [b["id"]] == approved), None)
        if (
            target is None
            or hashlib.sha256(box_raw_masks[target["id"]]).hexdigest()
            != job["manual_mask_sha256"]
        ):
            raise ValueError("reviewed mask differs")
        branches = ((name, target) for name in BRANCHES)
    for index, (branch, box) in enumerate(branches):
        value = (seed + index) % 2**63 if mode == "training" else seed
        row = {
            "branch": branch,
            "seed": value,
            "status": "review",
            "candidate": None,
            "source_sha256": record["sha256"],
        }
        rows.append(row)
        if not box:
            continue
        row["candidate"] = box["id"]
        mask_path = asset(path.parent / box["mask"])
        if mask_path.parent != path.parent:
            raise ValueError("outside review folder")
        region = Image.open(io.BytesIO(box_raw_masks[box["id"]])).convert("L")
        if region.size != tuple(record["grid"]):
            raise ValueError("mask grid mismatch")
        region = region.resize(size, Image.Resampling.NEAREST)
        if limit is not None:
            region = ImageChops.multiply(region, limit)
        if region.getextrema() != (0, 255):
            continue
        child = dict(
            job,
            seed=value,
            expected_source_sha256=hashlib.sha256(source_raw).hexdigest(),
        )
        result = {}
        row["status"] = process(
            job["source"],
            job["reference"],
            child,
            run,
            submit,
            override=mask_png(region),
            receipt=result,
        )
        row.update(result)
        if row["status"] == "complete":
            with Image.open(run / result["id"] / "result.png") as image:
                digest = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            row["pixel_sha256"] = digest
            row["duplicate_of"] = seen.get(digest)
            seen.setdefault(digest, branch)
    payload = json.dumps({"mode": mode, "branches": rows}, indent=2).encode()
    report = run / ("variants-" + hashlib.sha256(payload).hexdigest() + ".json")
    if not report.exists():
        save(report, payload)
    elif report.read_bytes() != payload:
        raise ValueError("changed report")
    if isinstance(job.get("report_file"), Path):
        receipt_file = job["report_file"]
        if not receipt_file.exists():
            save(receipt_file, payload)
        elif receipt_file.read_bytes() != payload:
            raise ValueError("changed receipt")
    print(report.name, len(seen), "distinct pixel outputs", flush=True)
    return "complete" if all(row["status"] == "complete" for row in rows) else "review"


def main():
    parser = argparse.ArgumentParser()
    for name in ("manifest", "comfy", "run"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--drive-results-id", help="Mandatory on Colab. Drive Results folder ID."
    )
    args = parser.parse_args()
    if Path("/content").exists() and not args.drive_results_id:
        parser.error("Colab requires --drive-results-id")
    if args.drive_results_id:
        from colab_persistence import guard, verify

        guard(args.run)
    jobs = json.loads(args.manifest.read_text())
    if not isinstance(jobs, list) or not jobs:
        parser.error("Empty job list")
    args.run.mkdir(exist_ok=True, parents=True)
    if args.drive_results_id:
        marker = args.run / "drive-check.txt"
        digest = b"Drive batch output check v1"
        if not marker.exists():
            save(marker, digest)
        verify(args.run, args.drive_results_id)
    failed = False
    for i, item in enumerate(jobs):
        job = dict(
            item, assets=args.manifest.resolve().parent, comfy=args.comfy.resolve()
        )
        try:
            if args.drive_results_id:
                guard(args.run)
                job["raw"] = args.run / "Raw"
            status = (
                variations(job, args.run)
                if "variation_mode" in job
                else process(job["source"], job["reference"], job, args.run)
            )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            print(i, "held", type(exc).__name__, flush=True)
            return 2
        if args.drive_results_id:
            verify(args.run, args.drive_results_id)
        print(i, status, flush=True)
        failed |= status != "complete"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
