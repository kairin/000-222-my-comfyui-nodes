"""Dataset tab: make YOLO-format datasets with the lab's tools. Create a dataset (boxes, outlines, one class per image,
rotated boxes or body keypoints), add images (files, a zip, or an image sent from another tab), auto-label them with
YOLO26 (pretrained or a model trained in the Train tab) or SAM 3 text prompts, review the labels, split train/val,
check the result with Ultralytics' own dataset check, and export it as a zip. The Train tab trains on these datasets.

Storage and label files: tabs/lab_data.py. Ultralytics code and weights are AGPL-3.0.
"""
import math
import time

import gradio as gr

import ui_style as ui
from tabs import lab_data as ld
from tabs.common import path_of
from tabs.gpu import GPU
from tabs import yolo26

TAB_ID = "dataset"
TAB_LABEL = "Dataset"
TAKES_IMAGE = True

LABELERS = {
    "yolo": "YOLO26",
    "sam3": "SAM 3 text prompts",
    "yolo+sam3": "YOLO26 boxes, then SAM 3 outlines",
}
SAM_VERSIONS = ["sam3", "sam3.1"]
SHOW = {"all": "All", "train": "Train", "val": "Val", "unlabeled": "Unlabeled"}
SORTS = {"name": "Name", "conf": "Least confident first", "labels": "Most labels first"}
PAGE = 40          # images per gallery page
CHUNK = 32         # images per GPU call when auto-labeling
IMG_SIZES = [320, 480, 640, 960, 1280]
TABLE_HEADERS = ["#", "class", "conf", "x1", "y1", "x2", "y2", "points"]


# ---- auto-labeling ----

def _predict_estimate(weights_file, paths, conf, imgsz, *args, **kwargs) -> int:
    """GPU seconds for one chunk of YOLO26 predictions (a first guess: about 0.15 s per image at 640)."""
    return int(min(300, 15 + 0.15 * len(paths) * max(1.0, (imgsz / 640) ** 2)))


@GPU(duration=_predict_estimate)
def _predict(weights_file: str, paths: list[str], conf: float, imgsz: int) -> list[dict]:
    """On the GPU: YOLO26 on each image. Returns plain data (no tensors): for each image its size, the objects found
    (model class name, confidence, box, outline, keypoints, rotated corners) and, for a classify model, the top 5."""
    from ultralytics import YOLO

    model = YOLO(weights_file)
    out = []
    for p in paths:
        r = model.predict(source=p, conf=conf, imgsz=imgsz, max_det=300, verbose=False)[0]
        h, w = r.orig_shape
        d = {"w": int(w), "h": int(h), "objects": [], "top": []}
        names = r.names
        if r.probs is not None:
            d["top"] = [(names[int(i)], float(c)) for i, c in zip(r.probs.top5, r.probs.top5conf.tolist(), strict=True)]
        elif r.obb is not None:
            corners = r.obb.xyxyxyxy.cpu().numpy()
            for k, (c, s) in enumerate(zip(r.obb.cls.tolist(), r.obb.conf.tolist(), strict=True)):
                pts = corners[k].tolist()
                xs, ys = [q[0] for q in pts], [q[1] for q in pts]
                d["objects"].append({"name": names[int(c)], "conf": float(s), "box": [min(xs), min(ys), max(xs),
                                     max(ys)], "polygon": pts, "obb": True, "kpts": None})
        elif r.boxes is not None:
            xyxy = r.boxes.xyxy.cpu().numpy().tolist()
            polys = [m.tolist() for m in r.masks.xy] if r.masks is not None else None
            kpts = r.keypoints.data.cpu().numpy().tolist() if r.keypoints is not None else None
            for k, (c, s) in enumerate(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), strict=True)):
                obj = {"name": names[int(c)], "conf": float(s), "box": xyxy[k], "polygon": None, "kpts": None}
                if polys is not None and k < len(polys) and len(polys[k]) >= 3:
                    obj["polygon"] = polys[k]
                if kpts is not None:   # visibility 2 (visible) if the keypoint's confidence is at least 0.5, else 0
                    obj["kpts"] = [[x, y, 2 if v >= 0.5 else 0] for x, y, v in kpts[k]]
                d["objects"].append(obj)
        out.append(d)
    return out


def parse_look_for(text: str | None, classes: list[str]) -> list[list[str]]:
    """What to look for per class: lines (or ';'-separated parts) like "vehicle = car, truck". Classes without a
    line look for their own name. Returns one list of names (YOLO26) or prompts (SAM 3) per class."""
    lower = [c.lower() for c in classes]
    out = [[c] for c in classes]
    for part in (text or "").replace(";", "\n").splitlines():
        if not part.strip():
            continue
        sep = "=" if "=" in part else ":" if ":" in part else None
        if sep is None:
            raise gr.Error(f'Write each line as "class = name, name" (got {part.strip()!r}).')
        cls, names = (p.strip() for p in part.split(sep, 1))
        if cls.lower() not in lower:
            raise gr.Error(f"{cls!r} is not a class of this dataset ({', '.join(classes)}).")
        found = [" ".join(n.split()) for n in names.split(",") if n.strip()]
        if found:
            out[lower.index(cls.lower())] = found
    return out


def _name_map(look_for: list[list[str]]) -> dict[str, int]:
    """A model class name (lower case) -> the dataset class it counts as (the first class that lists it)."""
    out = {}
    for i, names in enumerate(look_for):
        for n in names:
            out.setdefault(n.lower(), i)
    return out


def _map_objects(ds: ld.Dataset, pred: dict, names: dict[str, int], other: int | None) -> list[dict]:
    """YOLO26 objects as dataset labels: names mapped onto the dataset's classes; unknown names dropped (other None)
    or labelled as class other. Classify: the best mapped top-5 name, or the best mapped object."""
    if ds.classify:
        for name, c in pred["top"]:
            idx = names.get(name.lower(), other)
            if idx is not None:
                return [{"cls": idx, "conf": c}]
        best = None
        for o in pred["objects"]:
            idx = names.get(o["name"].lower(), other)
            if idx is not None and (best is None or o["conf"] > best["conf"]):
                best = {"cls": idx, "conf": o["conf"]}
        return [best] if best else []
    out = []
    for o in pred["objects"]:
        idx = names.get(o["name"].lower(), other)
        if idx is not None:
            out.append({**o, "cls": idx})
    return out


def _iou(a: list, b: list) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _add_sam_outlines(path: str, objects: list[dict], classes: list[str], version: str) -> int:
    """SAM 3 outlines for YOLO26 boxes (label_with_boxes), matched back to the boxes by overlap. Returns how many
    boxes got an outline."""
    from tabs.sam3_ultra_model import label_with_boxes

    res = label_with_boxes(path, [o["box"] for o in objects], [classes[o["cls"]] for o in objects], version=version)
    found = 0
    for s in (res or {}).get("objects", []):
        if not s.get("polygon") or len(s["polygon"]) < 3:
            continue
        box = s.get("box")
        if box is None:
            xs, ys = [p[0] for p in s["polygon"]], [p[1] for p in s["polygon"]]
            box = [min(xs), min(ys), max(xs), max(ys)]
        best = max(range(len(objects)), key=lambda k: _iou(objects[k]["box"], box), default=None)
        if best is not None and _iou(objects[best]["box"], box) >= 0.3 and not objects[best].get("sam"):
            objects[best].update(polygon=s["polygon"], sam=True, obb=False)
            found += 1
    return found


def _check_labeler(ds: ld.Dataset, labeler: str) -> None:
    if labeler not in LABELERS:
        raise gr.Error(f"Pick a labeler: {', '.join(LABELERS)}.")
    if ds.task == "pose" and labeler != "yolo":
        raise gr.Error("Body keypoints come only from a YOLO26 pose model: pick the YOLO26 labeler.")
    if labeler == "yolo+sam3" and ds.task not in ("segment", "obb"):
        raise gr.Error("YOLO26 boxes + SAM 3 outlines is for outline (segment) and rotated-box (obb) datasets.")


def _yolo_weights(ds: ld.Dataset, labeler: str, weights_path: str, size: str) -> tuple[str, str]:
    """(weights file, name) for the YOLO26 labeler: trained weights, or the pretrained model for the dataset's task."""
    if weights_path:
        info = ld.weights_info(weights_path)
        ok = {"detect": {"detect", "segment", "obb"}, "segment": {"segment", "detect"}, "classify": {"classify",
              "detect", "segment"}, "obb": {"obb", "detect", "segment"}, "pose": {"pose"}}[ds.task]
        if info.get("task") and info["task"] not in ok:
            raise gr.Error(f"Run {info['name']} is a {info['task']} model; a {ds.task} dataset needs "
                           f"{' or '.join(sorted(ok))}.")
        return info["weights"], f"{info['name']}/best.pt"
    task = "detect" if labeler == "yolo+sam3" else ds.task
    name = yolo26.model_name(task, size)
    return yolo26.weights(name), name


def dataset_autolabel(dataset: str, labeler: str, weights_path: str, size: str, conf: float, look_for: str,
                      others: str, scope: str, sam_version: str, keep_empty: bool, imgsz: float,
                      progress=gr.Progress()) -> str:
    """Auto-label a dataset's images with YOLO26 or SAM 3 and write YOLO label files.

    Args:
        dataset: the dataset name.
        labeler: yolo (YOLO26), sam3 (SAM 3 text prompts, one per class) or yolo+sam3 (YOLO26 boxes, then SAM 3
            outlines; segment and obb datasets).
        weights_path: trained weights (best.pt of a run in the data folder), or "" for the pretrained YOLO26 model of
            the dataset's task.
        size: the pretrained model size: n, s, m, l or x.
        conf: the confidence threshold (0 to 1).
        look_for: optional, one line per class: "class = name, name". YOLO26: the model's class names that count as
            this class; SAM 3: the text prompts. A class without a line looks for its own name.
        others: YOLO26 names that match no class: "" to drop them, or a class name to label them all as that class.
        scope: unlabeled (only images without labels) or all (replace every image's labels).
        sam_version: the SAM 3 version (sam3 or sam3.1).
        keep_empty: keep images where nothing was found as background images (no objects); else they stay
            unlabeled.
        imgsz: the image size YOLO26 works at.

    Returns:
        A line that says how many images were labeled and how many labels were written.
    """
    ds = ld.Dataset(dataset)
    _check_labeler(ds, labeler)
    if not ds.classes:
        raise gr.Error("Give the dataset its classes first.")
    if others and others not in ds.classes:
        raise gr.Error(f"others must be empty (drop them) or one of the classes: {', '.join(ds.classes)}.")
    other = ds.classes.index(others) if others else None
    look = parse_look_for(look_for, ds.classes)
    recs = [r for r in ds.records() if scope == "all" or r.split == ld.UNLABELED]
    if not recs:
        raise gr.Error("No unlabeled images: add images, or choose All images to label them again.")
    t = time.perf_counter()
    labeled = empty = written = outlined = 0
    if labeler == "sam3":
        from tabs.sam3_ultra_model import label_images

        prompts, prompt_cls = [], []
        for i, names in enumerate(look):
            for n in names:
                prompts.append(n)
                prompt_cls.append(i)
        model = f"SAM 3 ({sam_version})"
        for start in range(0, len(recs), CHUNK):
            chunk = recs[start:start + CHUNK]
            progress(start / len(recs), desc=f"SAM 3: images {start + 1}-{start + len(chunk)} of {len(recs)}")
            results = label_images([str(r.path) for r in chunk], prompts, version=sam_version, conf=float(conf))
            for rec, res in zip(chunk, results, strict=True):
                objs = [{"cls": prompt_cls[o["cls"]], "conf": o.get("conf"), "box": o.get("box"),
                         "polygon": o.get("polygon")} for o in res.get("objects", [])
                        if 0 <= int(o.get("cls", -1)) < len(prompts)]
                if ds.classify and objs:
                    objs = [max(objs, key=lambda o: o["conf"] or 0)]
                n = _write(ds, rec, objs, (res.get("width"), res.get("height")), keep_empty)
                labeled, empty, written = labeled + (n is not None), empty + (n is None), written + (n or 0)
            ds.save()
    else:
        wfile, model = _yolo_weights(ds, labeler, weights_path, size)
        names = _name_map(look)
        for start in range(0, len(recs), CHUNK):
            chunk = recs[start:start + CHUNK]
            progress(start / len(recs), desc=f"{model}: images {start + 1}-{start + len(chunk)} of {len(recs)}")
            preds = _predict(wfile, [str(r.path) for r in chunk], float(conf), int(imgsz))
            for rec, pred in zip(chunk, preds, strict=True):
                objs = _map_objects(ds, pred, names, other)
                if labeler == "yolo+sam3" and objs:
                    outlined += _add_sam_outlines(str(rec.path), objs, ds.classes, sam_version)
                n = _write(ds, rec, objs, (pred["w"], pred["h"]), keep_empty)
                labeled, empty, written = labeled + (n is not None), empty + (n is None), written + (n or 0)
            ds.save()
        if labeler == "yolo+sam3":
            model += f" + SAM 3 ({sam_version})"
    progress(1.0)
    what = "images classified" if ds.classify else f"labels written to {labeled} images"
    line = f"{model} | {written if not ds.classify else labeled} {what}"
    if labeler == "yolo+sam3":
        line += f" ({outlined} outlined by SAM 3)"
    if empty:
        line += f" | {empty} images with nothing found " + ("kept as background" if keep_empty else "left unlabeled")
    return line + f" | {time.perf_counter() - t:.1f}s"


def _write(ds: ld.Dataset, rec: ld.Rec, objects: list[dict], size: tuple, keep_empty: bool) -> int | None:
    """Write one image's labels. Returns the number of labels, or None if there were none and it was not kept."""
    if not objects and (ds.classify or not keep_empty):
        return None
    w, h = size if size and size[0] and size[1] else ld.image_size(rec.path)
    ld.write_objects(ds, rec, objects, (int(w), int(h)))
    return len(objects)


# ---- dataset actions (public) ----

def dataset_create(name: str, task: str, classes: str):
    """Create a new, empty dataset.

    Args:
        name: the dataset name (letters, digits, '-', '_', '.'); -2, -3 ... is added if it is taken.
        task: detect (boxes), segment (outlines), classify (one class per image), obb (rotated boxes) or pose (body
            keypoints, 17 COCO points).
        classes: the class names, separated by commas (pose: usually "person").

    Returns:
        The dataset menu (with the new dataset chosen) and a status line.
    """
    names = ld.parse_classes(classes)
    if not names:
        raise gr.Error('Give at least one class, for example "cat, dog".')
    ds = ld.create_dataset(name, task, names)
    return gr.Dropdown(choices=ld.dataset_choices(), value=ds.name), \
        f"Created {ds.name} | {ld.TASKS[task]} | {len(names)} classes: {', '.join(names)}"


def dataset_set_classes(dataset: str, classes: str) -> str:
    """Change a dataset's class list.

    Args:
        dataset: the dataset name.
        classes: the new class names, separated by commas. Matching is by name; "old -> new" renames a class; a class
            left out loses its labels (classify: its images become unlabeled); new names are added at the end.

    Returns:
        A line that says what changed.
    """
    return ld.set_classes(ld.Dataset(dataset), classes)


def dataset_add_images(dataset: str, files: list[str] | None) -> str:
    """Add images to a dataset (as unlabeled images).

    Args:
        dataset: the dataset name.
        files: image files and/or zips of images.

    Returns:
        A line that says how many images were added.
    """
    ds = ld.Dataset(dataset)
    paths = [path_of(f) for f in files or [] if path_of(f)]
    if not paths:
        raise gr.Error("Add image files or a zip first.")
    t = time.perf_counter()
    added, skipped = ld.add_images(ds, paths)
    line = f"{ds.name} | {added} images added"
    if skipped:
        line += f" | {len(skipped)} skipped (not images): {', '.join(skipped[:5])}"
    return line + f" | {time.perf_counter() - t:.1f}s"


def dataset_import_zip(zip_file: str | None, name: str, task: str):
    """Import a YOLO dataset zip as a new dataset, and check it with Ultralytics.

    Args:
        zip_file: the zip: a data.yaml with images/ and labels/ folders (Ultralytics or Roboflow layout), or class
            folders for classify (train/<class>/, val/<class>/, or <class>/).
        name: the new dataset's name ("" for the zip's name).
        task: auto (from the labels), detect, segment, obb, pose or classify.

    Returns:
        The dataset menu (with the new dataset chosen) and the import and check report.
    """
    path = path_of(zip_file)
    if not path:
        raise gr.Error("Add a dataset zip first.")
    ds, report = ld.import_zip(path, name, task)
    return gr.Dropdown(choices=ld.dataset_choices(), value=ds.name), report


def dataset_delete_labels(dataset: str, image: str, rows: list[str] | None) -> str:
    """Delete some labels of one image.

    Args:
        dataset: the dataset name.
        image: the image key (its path in the dataset folder, for example images/train/bus.jpg).
        rows: the label numbers to delete (1 is the first label, as in the labels table).

    Returns:
        A status line.
    """
    ds = ld.Dataset(dataset)
    rec = ds.find(image)
    if ds.classify:
        raise gr.Error("A classify image has one class: change it, or delete the image.")
    drop = {int(r) - 1 for r in rows or []}
    if not drop:
        raise gr.Error("Tick the labels to delete first.")
    objs = ld.read_objects(ds, rec)
    keep = [o for i, o in enumerate(objs) if i not in drop]
    ld.write_objects(ds, rec, keep)
    ds.save()
    return f"{rec.stem} | {len(objs) - len(keep)} labels deleted, {len(keep)} left"


def dataset_set_class(dataset: str, image: str, rows: list[str] | None, cls: str) -> tuple[str, str]:
    """Change the class of some labels of one image (classify: the image's class).

    Args:
        dataset: the dataset name.
        image: the image key (its path in the dataset folder).
        rows: the label numbers to change (1 is the first label); ignored for classify.
        cls: the new class name.

    Returns:
        A status line and the image's key (a classify image moves to its class folder).
    """
    ds = ld.Dataset(dataset)
    rec = ds.find(image)
    if cls not in ds.classes:
        raise gr.Error("Pick the new class first.")
    c = ds.classes.index(cls)
    if ds.classify:
        rec = ld.write_objects(ds, rec, [{"cls": c, "conf": None}], keep_conf=False)
        ds.save()
        return f"{rec.stem} | class {cls}", rec.key
    pick = {int(r) - 1 for r in rows or []}
    if not pick:
        raise gr.Error("Tick the labels to change first.")
    objs = ld.read_objects(ds, rec)
    for i in pick:
        if 0 <= i < len(objs):
            objs[i].update(cls=c, conf=None)
    rec = ld.write_objects(ds, rec, objs)
    ds.save()
    return f"{rec.stem} | {len(pick)} labels set to {cls}", rec.key


def dataset_mark_background(dataset: str, image: str) -> tuple[str, str]:
    """Mark one image as a background image: no objects (its labels are removed; an unlabeled image joins train or
    val). Not for classify.

    Args:
        dataset: the dataset name.
        image: the image key (its path in the dataset folder).

    Returns:
        A status line and the image's new key.
    """
    ds = ld.Dataset(dataset)
    if ds.classify:
        raise gr.Error("A classify image needs a class: set its class instead.")
    rec = ld.write_objects(ds, ds.find(image), [])
    ds.save()
    return f"{rec.stem} | background image (no objects), in {rec.split}", rec.key


def dataset_delete_image(dataset: str, image: str) -> str:
    """Delete one image and its labels from a dataset.

    Args:
        dataset: the dataset name.
        image: the image key (its path in the dataset folder).

    Returns:
        A status line.
    """
    ds = ld.Dataset(dataset)
    rec = ds.find(image)
    ld.delete_image(ds, rec)
    ds.save()
    return f"{rec.stem} deleted"


def dataset_drop_weak(dataset: str, min_conf: float) -> str:
    """Drop auto-labels whose confidence is below a threshold (labels made by hand or imported stay).

    Args:
        dataset: the dataset name.
        min_conf: the lowest confidence to keep (0 to 1). Classify: images below it become unlabeled again.

    Returns:
        A status line.
    """
    ds = ld.Dataset(dataset)
    dropped, changed = ld.drop_weak(ds, float(min_conf))
    what = "images unlabeled" if ds.classify else f"labels dropped from {changed} images"
    return f"{ds.name} | {dropped} {what} (confidence below {float(min_conf):.2f})"


def dataset_split(dataset: str, val_ratio: float, seed: float) -> str:
    """Split a dataset's labeled images into train and val at random (classify: per class).

    Args:
        dataset: the dataset name.
        val_ratio: the share of images for val (0.05 to 0.5).
        seed: the random seed (the same seed gives the same split).

    Returns:
        A status line with the images in each split.
    """
    ds = ld.Dataset(dataset)
    n_train, n_val = ld.split_dataset(ds, float(val_ratio), int(seed))
    return f"{ds.name} | train {n_train} | val {n_val} | seed {int(seed)}"


def dataset_stats(dataset: str) -> tuple[str, list[list]]:
    """Statistics of a dataset.

    Args:
        dataset: the dataset name.

    Returns:
        A summary line (images per split, background and unlabeled images) and a table: per class, the instances in
        train and in val (classify: images) and the number of images that contain it.
    """
    return ld.stats(ld.Dataset(dataset))


def dataset_check(dataset: str) -> str:
    """Check a dataset with Ultralytics' own functions (check_det_dataset or check_cls_dataset, and every label file
    with verify_image_label), as training will read it.

    Args:
        dataset: the dataset name.

    Returns:
        The check result.
    """
    return ld.check(ld.Dataset(dataset))


def dataset_export(dataset: str) -> tuple[str, str]:
    """Export a dataset as a zip in Ultralytics format (data.yaml, images/ and labels/; classify: class folders).

    Args:
        dataset: the dataset name.

    Returns:
        The zip file and a status line.
    """
    ds = ld.Dataset(dataset)
    t = time.perf_counter()
    path = ld.export_zip(ds)
    c = ld.counts(ds)
    return path, f"{ds.name}.zip | train {c['train']} + val {c['val']} images | {time.perf_counter() - t:.1f}s"


def dataset_images(dataset: str, split: str = "all", max_conf: float = 1.0) -> list[dict]:
    """List a dataset's images and their image keys (for review over the API: dataset_labels, dataset_set_class,
    dataset_delete_labels, dataset_mark_background and dataset_delete_image take a key).

    Args:
        dataset: the dataset name.
        split: "all", "train", "val" or "unlabeled".
        max_conf: only images whose weakest auto-label confidence is at most this (1.0: every image).

    Returns:
        One dict per image: key, split, labels (count; classify: 1 when it has a class), cls (classify only),
        min_conf (the weakest auto-label confidence, None for hand-made or imported labels).
    """
    ds = ld.Dataset(dataset)
    out = []
    for r in ds.records():
        if split not in ("", "all") and r.split != split:
            continue
        mc = ld.min_conf(ds, r)
        if max_conf < 1.0 and (mc is None or mc > max_conf):
            continue
        if ds.classify:
            n = 1 if r.cls else 0
        else:
            n = len(r.label.read_text(encoding="utf-8").splitlines()) if r.label and r.label.is_file() else 0
        out.append({"key": r.key, "split": r.split, "labels": n, "cls": r.cls if ds.classify else None,
                    "min_conf": None if mc is None else round(mc, 4)})
    return out


def dataset_labels(dataset: str, key: str) -> list[dict]:
    """The labels of one image, numbered as dataset_delete_labels and dataset_set_class expect.

    Args:
        dataset: the dataset name.
        key: the image key (from dataset_images).

    Returns:
        One dict per label: number (from 1), cls (class name), conf (None for hand-made labels), box ([x1, y1, x2, y2]
        in pixels), points (polygon or keypoint count). Classify: one entry with the image's class.
    """
    ds = ld.Dataset(dataset)
    rec = ds.find(key)
    if ds.classify:
        return [{"number": 1, "cls": rec.cls, "conf": ld.min_conf(ds, rec), "box": None, "points": 0}] if rec.cls \
            else []
    out = []
    for i, o in enumerate(ld.read_objects(ds, rec)):
        name = ds.classes[o["cls"]] if 0 <= o["cls"] < len(ds.classes) else f"class {o['cls']}"
        pts = len(o["polygon"]) if o.get("polygon") else (len(o["kpts"]) if o.get("kpts") else 0)
        out.append({"number": i + 1, "cls": name, "conf": None if o.get("conf") is None else round(o["conf"], 4),
                    "box": [round(v, 1) for v in o["box"]] if o.get("box") else None, "points": pts})
    return out


# ---- view (UI only) ----

def _choices_update(current: str | None):
    choices = ld.dataset_choices()
    names = [v for _, v in choices]
    return gr.Dropdown(choices=choices, value=current if current in names else (names[0] if names else None))


def _caption(ds: ld.Dataset, rec: ld.Rec) -> str:
    if ds.classify:
        what = rec.cls or ld.UNLABELED
    elif rec.split == ld.UNLABELED:
        what = ld.UNLABELED
    else:
        n = len(rec.label.read_text(encoding="utf-8").splitlines()) if rec.label and rec.label.is_file() else 0
        what = f"{n} labels" if n else "background"
    mc = ld.min_conf(ds, rec)
    return f"{rec.stem} · {rec.split} · {what}" + (f" · min {mc:.2f}" if mc is not None else "")


def _gallery(dataset: str | None, show: str, sort: str, page: float):
    """One page of drawn review images: (gallery items, their keys, page note, page number)."""
    if not dataset:
        return [], [], "No dataset.", 1
    ds = ld.Dataset(dataset)
    recs = [r for r in ds.records() if show in (None, "all") or r.split == show]
    if sort == "conf":
        recs.sort(key=lambda r: (ld.min_conf(ds, r) is None, ld.min_conf(ds, r) or 0.0))
    elif sort == "labels" and not ds.classify:
        def n_labels(r):
            return len(r.label.read_text(encoding="utf-8").splitlines()) if r.label and r.label.is_file() else -1
        recs.sort(key=n_labels, reverse=True)
    pages = max(1, math.ceil(len(recs) / PAGE))
    page = int(min(max(1, page or 1), pages))
    part = recs[(page - 1) * PAGE:page * PAGE]
    items = [(ld.thumbnail(ds, r), _caption(ds, r)) for r in part]
    return items, [r.key for r in part], f"Page {page} of {pages} | {len(recs)} images", page


def _view(dataset, show, sort, page):
    """The right column: summary, class table and the gallery page."""
    if not dataset:
        return "No dataset yet: create one (New dataset) or import a zip.", [], [], [], "No dataset.", 1
    summary, table = ld.stats(ld.Dataset(dataset))
    items, keys, note, page = _gallery(dataset, show, sort, page)
    return summary, table, items, keys, note, page


def _show(dataset: str | None, key: str | None):
    """The selected image with numbered labels, its table and the label choices."""
    empty = (None, [], gr.Dropdown(choices=[], value=[], multiselect=True),
             "Click an image in the gallery to review it.")
    if not dataset or not key:
        return empty
    ds = ld.Dataset(dataset)
    try:
        rec = ds.find(key)
    except gr.Error:
        return empty
    objs = ld.read_objects(ds, rec)
    img = ld.draw(ds, rec, 1280, objs, numbers=True)
    from tabs.common import save_png

    rows, choices = [], []
    for i, o in enumerate(objs):
        name = ds.classes[o["cls"]] if 0 <= o["cls"] < len(ds.classes) else f"class {o['cls']}"
        conf = "" if o.get("conf") is None else f"{o['conf']:.2f}"
        box = [str(round(v)) for v in o["box"]] if o.get("box") else ["", "", "", ""]
        pts = str(len(o["polygon"])) if o.get("polygon") else (str(len(o["kpts"])) if o.get("kpts") else "")
        rows.append([str(i + 1), name, conf, *box, pts])
        choices.append((f"{i + 1} {name} {conf}".strip(), str(i + 1)))
    note = f"{rec.key} | {rec.split} | {len(objs)} labels" if not ds.classify else \
        f"{rec.key} | {rec.split} | class {rec.cls or 'none'}"
    return save_png(img, "lab_review_"), rows, gr.Dropdown(choices=choices, value=[], multiselect=True), note


def _load(dataset: str | None):
    """Everything that follows the chosen dataset: classes, note, menus and the labeler note."""
    if not dataset:
        return ("", ld.root_note(), gr.Dropdown(choices=[("drop them", "")], value=""),
                gr.Dropdown(choices=[]), gr.Dropdown(), _labeler_note("yolo", None))
    ds = ld.Dataset(dataset)
    c = ld.counts(ds)
    note = (f"**{ds.name}**: {ld.TASKS[ds.task]}, {len(ds.classes)} classes | train {c['train']}, val {c['val']}, "
            f"unlabeled {c[ld.UNLABELED]} images. {ld.root_note()}")
    others = gr.Dropdown(choices=[("drop them", "")] + [(f"label them {n}", n) for n in ds.classes], value="")
    set_cls = gr.Dropdown(choices=ds.classes, value=ds.classes[0] if ds.classes else None)
    trained = [("Pretrained YOLO26 (pick a size)", "")] + ld.trained_weights()
    return (", ".join(ds.classes), note, others, set_cls, gr.Dropdown(choices=trained, value=""),
            _labeler_note("yolo", ds.task))


def _labeler_note(labeler: str, task: str | None) -> str:
    if labeler == "sam3":
        return ("SAM 3 looks for each class by its name (or the prompts you give per class) and outlines every match. "
                "Boxes come from the outlines.")
    if labeler == "yolo+sam3":
        return "YOLO26 finds the boxes (80 COCO names, or your trained model's classes); SAM 3 then outlines each box."
    pre = {"detect": "yolo26?.pt", "segment": "yolo26?-seg.pt", "classify": "yolo26?-cls.pt (1,000 ImageNet names)",
           "obb": "yolo26?-obb.pt (15 DOTA names)", "pose": "yolo26?-pose.pt (person keypoints)"}.get(task or "detect")
    return (f"YOLO26 finds objects and their names; names that match a class (or a name you list for it) become "
            f"labels. Pretrained: {pre}, or a model trained in the Train tab.")


def _receive(image, dataset):
    """An image sent from another tab: append it to the current dataset (as unlabeled)."""
    path = path_of(image)
    if not path:
        return gr.skip()
    if not dataset:
        raise gr.Error("Pick or create a dataset first, then send the image again.")
    added, _ = ld.add_images(ld.Dataset(dataset), [path])
    return f"{dataset} | {added} image added from another tab (unlabeled)"


def _select(keys: list, evt: gr.SelectData):
    i = evt.index if isinstance(evt.index, int) else (evt.index[0] if evt.index else 0)
    return keys[i] if keys and 0 <= i < len(keys) else ""


DETAILS = """
**Steps:** create a dataset (or import a YOLO zip), add images, auto-label them, check the labels in the gallery
(click an image: its labels are numbered as in the table; tick labels to delete them or change their class), split
train/val, then train it in the **Train** tab. The **Check** button runs Ultralytics' own dataset checks.

**Labelers.** *YOLO26*: a pretrained model (80 COCO names; classify: 1,000 ImageNet names; obb: 15 DOTA names; pose:
person keypoints) or a model you trained. A detected name becomes a label when it matches a class, or a name you list
under "What to look for" (`vehicle = car, truck, bus`). Other names are dropped, or labelled as one class.
*SAM 3*: each class (or each prompt you list for it) is a text prompt; SAM 3 outlines every match. *YOLO26 boxes, then
SAM 3 outlines*: for outline and rotated-box datasets. Every auto-label keeps its confidence, so weak ones can be
dropped later; the gallery can show the least confident images first.

**Files.** Standard Ultralytics layout: `images/{train,val}`, `labels/{train,val}` (one `.txt` per image:
`class x_center y_center width height`, normalised; outlines: `class x1 y1 x2 y2 ...`; rotated boxes: four corners;
pose: box then 17 `x y visibility` points), `data.yaml` with the class names. Classify: one folder per class. Images
without labels wait in `images/unlabeled` and are not used for training. Images with an EXIF rotation are stored
upright. Ultralytics code and weights are under the
[AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
"""


def build() -> dict:
    """The Dataset tab (called inside its gr.Tab). Returns {"image_in": ...}: an image sent here is added."""
    ui.tool_header("Dataset", "Make YOLO datasets: add images, auto-label them with YOLO26 or SAM 3, review, split.",
                   chips=["Ultralytics", "YOLO format", ("AGPL-3.0", "warn")], details=DETAILS)
    choices = ld.dataset_choices()
    first = choices[0][1] if choices else None
    # The selected image key: a hidden Textbox, not gr.State, so the review endpoints keep it as an API parameter.
    key_state = gr.Textbox(value="", visible=False, label="Image key")
    keys_state = gr.State([])
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            with gr.Row(equal_height=True):
                ds_dd = gr.Dropdown(choices=choices, value=first, label="Dataset", scale=4, allow_custom_value=True)
                refresh = gr.Button("Refresh", variant="secondary", scale=1, min_width=90)
            ds_note = ui.note(ld.root_note())
            with gr.Accordion("New dataset", open=not choices):
                new_name = gr.Textbox(label="Name", placeholder="my-dataset")
                new_task = gr.Radio([(label, key) for key, label in ld.TASKS.items()], value="detect", label="Task")
                new_classes = gr.Textbox(label="Classes (comma separated)", placeholder="cat, dog")
                create_btn = gr.Button("Create", variant="secondary")
            with gr.Accordion("Classes", open=False):
                classes_box = gr.Textbox(label="Classes", lines=2,
                                         info="Comma separated. Rename with old -> new. A class left out loses its "
                                              "labels.")
                classes_btn = gr.Button("Save classes", variant="secondary")
            ui.label("Add images")
            files_in = gr.File(file_count="multiple", file_types=["image", ".zip"], label="Images or zips of images")
            add_btn = gr.Button("Add to the dataset", variant="secondary")
            image_in = gr.Image(type="filepath", label="One image (an image sent from another tab is added)",
                                height=180)
            with gr.Accordion("Import a YOLO dataset zip", open=False):
                zip_in = gr.File(file_types=[".zip"], label="Dataset zip (data.yaml + images/labels, or class folders)")
                imp_name = gr.Textbox(label="New dataset name (empty: the zip's name)")
                imp_task = gr.Radio([("Auto", "auto")] + [(k, k) for k in ld.TASKS], value="auto", label="Task")
                imp_btn = gr.Button("Import and check", variant="secondary")
            ui.label("Auto-label")
            with gr.Group():
                labeler = gr.Radio([(v, k) for k, v in LABELERS.items()], value="yolo", label="Labeler")
                scope = gr.Radio([("Unlabeled images", "unlabeled"), ("All images (replace labels)", "all")],
                                 value="unlabeled", label="Images to label")
            lab_note = ui.note(_labeler_note("yolo", None))
            with gr.Row(equal_height=True):
                weights_dd = gr.Dropdown(choices=[("Pretrained YOLO26 (pick a size)", "")] + ld.trained_weights(),
                                         value="", label="YOLO26 weights", scale=4, allow_custom_value=True)
                wrefresh = gr.Button("Refresh", variant="secondary", scale=1, min_width=90)
            size = gr.Radio([(label, key) for key, label in yolo26.SIZES.items()], value="s", label="Size (pretrained)")
            look_for = gr.Textbox(label="What to look for, per class (optional)", lines=2,
                                  placeholder="vehicle = car, truck, bus",
                                  info="YOLO26: its class names that count as the class. SAM 3: text prompts. "
                                       "Default: the class name.")
            with gr.Row():
                others = gr.Dropdown(choices=[("drop them", "")], value="", label="YOLO26 names that match no class",
                                     allow_custom_value=True)
                sam_version = gr.Dropdown(SAM_VERSIONS, value="sam3", label="SAM 3 version")
            with gr.Row():
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
                imgsz = gr.Dropdown(IMG_SIZES, value=640, label="YOLO26 image size")
            keep_empty = gr.Checkbox(value=False, label="Keep images where nothing is found, as background images")
            run = ui.run_button("Auto-label")
            with gr.Accordion("Split, check and export", open=False):
                with gr.Row():
                    val_ratio = gr.Slider(0.05, 0.5, value=0.2, step=0.05, label="Val share")
                    seed = gr.Number(value=0, precision=0, label="Seed")
                split_btn = gr.Button("Split train/val", variant="secondary")
                with gr.Row():
                    check_btn = gr.Button("Check with Ultralytics", variant="secondary")
                    export_btn = gr.Button("Export zip", variant="secondary")
                export_file = gr.File(label="Dataset zip", interactive=False)
        with gr.Column(scale=7):
            status = ui.status()
            summary = ui.note("")
            stats_table = gr.Dataframe(headers=["class", "train", "val", "images with it"], interactive=False,
                                       label="Instances per class (classify: images)", max_height=220)
            with gr.Row(equal_height=True):
                show = gr.Radio([(v, k) for k, v in SHOW.items()], value="all", label="Show", scale=3)
                sort = gr.Radio([(v, k) for k, v in SORTS.items()], value="name", label="Order", scale=3)
            with gr.Row(equal_height=True):
                prev_btn = gr.Button("Previous", variant="secondary", size="sm", min_width=80)
                page = gr.Number(value=1, precision=0, minimum=1, label="Page", min_width=80)
                next_btn = gr.Button("Next", variant="secondary", size="sm", min_width=80)
                page_note = ui.note("")
            gallery = gr.Gallery(label="Images (click one to review it)", columns=5, height=460, object_fit="contain",
                                 allow_preview=False, interactive=False)
            selected = gr.Image(label="Selected image (labels numbered as in the table)", type="filepath",
                                interactive=False, height=460)
            sel_note = ui.note("Click an image in the gallery to review it.")
            labels_table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False, label="Labels", max_height=240)
            ticked = gr.Dropdown(choices=[], value=[], multiselect=True, allow_custom_value=True,
                                 label="Labels to change (numbers as in the table)")
            with gr.Row(equal_height=True):
                set_cls = gr.Dropdown(choices=[], label="New class", scale=2, allow_custom_value=True)
                set_btn = gr.Button("Set class", variant="secondary", scale=1)
                del_lab_btn = gr.Button("Delete these labels", variant="secondary", scale=1)
            with gr.Row():
                bg_btn = gr.Button("Mark as background (no objects)", variant="secondary")
                del_img_btn = gr.Button("Delete image", variant="secondary")
            with gr.Row(equal_height=True):
                min_conf = gr.Slider(0.05, 0.95, value=0.4, step=0.05, label="Drop auto-labels below", scale=3)
                weak_btn = gr.Button("Drop weak labels", variant="secondary", scale=1)

    private = {"api_visibility": "private"}
    view_in = [ds_dd, show, sort, page]
    view_out = [summary, stats_table, gallery, keys_state, page_note, page]
    load_out = [classes_box, ds_note, others, set_cls, weights_dd, lab_note]
    show_out = [selected, labels_table, ticked, sel_note]

    def after(event):
        """Refresh the view, the dataset notes and the selected image after an action."""
        return (event.then(_view, view_in, view_out, **private)
                .then(_load, ds_dd, load_out, **private)
                .then(_show, [ds_dd, key_state], show_out, **private))

    ds_dd.change(_load, ds_dd, load_out, **private).then(lambda: (1, ""), None, [page, key_state], **private) \
        .then(_view, view_in, view_out, **private).then(_show, [ds_dd, key_state], show_out, **private)
    refresh.click(_choices_update, ds_dd, ds_dd, **private).then(_view, view_in, view_out, **private)
    wrefresh.click(lambda: gr.Dropdown(choices=[("Pretrained YOLO26 (pick a size)", "")] + ld.trained_weights()),
                   None, weights_dd, **private)
    gr.on([show.change, sort.change], lambda: 1, None, page, **private).then(_view, view_in, view_out, **private)
    prev_btn.click(lambda p: max(1, int(p or 1) - 1), page, page, **private).then(_view, view_in, view_out, **private)
    next_btn.click(lambda p: int(p or 1) + 1, page, page, **private).then(_view, view_in, view_out, **private)
    page.submit(_view, view_in, view_out, **private)
    gallery.select(_select, keys_state, key_state, **private).then(_show, [ds_dd, key_state], show_out, **private)
    labeler.change(lambda lab, d: _labeler_note(lab, ld.Dataset(d).task if d else None), [labeler, ds_dd], lab_note,
                   **private)

    create_btn.click(dataset_create, [new_name, new_task, new_classes], [ds_dd, status])
    after(classes_btn.click(dataset_set_classes, [ds_dd, classes_box], status))
    after(add_btn.click(dataset_add_images, [ds_dd, files_in], status)).then(lambda: None, None, files_in, **private)
    after(image_in.change(_receive, [image_in, ds_dd], status, **private))
    imp_btn.click(dataset_import_zip, [zip_in, imp_name, imp_task], [ds_dd, status])
    after(run.click(dataset_autolabel, [ds_dd, labeler, weights_dd, size, conf, look_for, others, scope, sam_version,
                                        keep_empty, imgsz], status))
    after(split_btn.click(dataset_split, [ds_dd, val_ratio, seed], status))
    check_btn.click(dataset_check, ds_dd, status)
    export_btn.click(dataset_export, ds_dd, [export_file, status])
    after(del_lab_btn.click(dataset_delete_labels, [ds_dd, key_state, ticked], status))
    after(set_btn.click(dataset_set_class, [ds_dd, key_state, ticked, set_cls], [status, key_state]))
    after(bg_btn.click(dataset_mark_background, [ds_dd, key_state], [status, key_state]))
    after(del_img_btn.click(dataset_delete_image, [ds_dd, key_state], status).then(lambda: "", None, key_state,
                                                                                    **private))
    after(weak_btn.click(dataset_drop_weak, [ds_dd, min_conf], status))
    gr.api(dataset_images)   # API/MCP only: the image keys the review endpoints take
    gr.api(dataset_labels)
    gr.api(dataset_stats)    # the page shows the same numbers through _view

    parent = ld.parent_tab()
    if parent is not None:   # fresh menus and view each time the tab is opened (runs and datasets change elsewhere)
        parent.select(_choices_update, ds_dd, ds_dd, **private).then(_load, ds_dd, load_out, **private) \
            .then(_view, view_in, view_out, **private)
    return {"image_in": image_in}
