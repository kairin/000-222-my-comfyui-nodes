"""Shared storage for the Dataset and Train tabs: YOLO datasets and training runs, in one data folder.

Where the data folder is: LAB_DATA_DIR if set (the Colab app points it at a Google Drive folder, so datasets and
trained weights stay between sessions); else <QWEN_OUTPUT_DIR>/lab-data; else a folder in the system temp dir (a Space
has no persistent disk: everything there is lost when the Space restarts).

Layout (standard Ultralytics, so `YOLO(...).train(data=...)` and other tools read it as it is):

    datasets/<name>/lab.json                 task, classes, split settings, auto-label confidences (the lab's own)
    datasets/<name>/data.yaml                detect, segment, obb, pose: train/val folders and names (no "path" key:
                                             paths are relative to the file's folder, so the folder can move)
    datasets/<name>/images/{train,val}/      images; labels/{train,val}/<stem>.txt, one YOLO label file each
    datasets/<name>/images/unlabeled/        images that have no labels yet (not used for training)
    datasets/<name>/{train,val}/<class>/     classify: one folder per class; unlabeled/ for images with no class
    runs/<run>/                              Ultralytics training output: weights/best.pt, last.pt, results.csv ...

An image is known by its key, its path relative to the dataset folder (for example "images/train/bus.jpg"). Stems
(file names without the extension) are unique in a dataset, because a label file is found by the image's stem.

Not a tab (no TAB_ID).
"""
import hashlib
import json
import math
import os
import random
import re
import shutil
import tempfile
import threading
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw, ImageFont, ImageOps

# task key: what its labels are (menu label)
TASKS = {
    "detect": "Boxes (detect)",
    "segment": "Outlines (segment)",
    "classify": "One class per image (classify)",
    "obb": "Rotated boxes (obb)",
    "pose": "Body keypoints (pose)",
}
SPLITS = ("train", "val")
UNLABELED = "unlabeled"
META = "lab.json"
# Image files kept as they are (Ultralytics, OpenCV and PIL all read them); anything else PIL opens becomes a JPEG.
KEEP_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
READ_EXTS = KEEP_EXTS | {".gif", ".jfif", ".avif", ".heic", ".heif", ".jp2", ".dng", ".mpo", ".pfm"}
POSE_KPT_SHAPE = [17, 3]   # COCO body keypoints (x, y, visibility), what the YOLO26 pose models find
POSE_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
MAX_POLY_POINTS = 200      # longer outlines are thinned to this many points
MAX_ZIP_BYTES = 8 * 1024**3
MAX_ZIP_FILES = 50_000
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
# Ultralytics' own 20-colour palette, for the boxes and outlines drawn into review images.
PALETTE = [(4, 42, 255), (11, 219, 235), (243, 243, 243), (0, 223, 183), (17, 31, 104), (255, 111, 221),
           (255, 68, 79), (204, 237, 0), (0, 243, 68), (189, 0, 255), (0, 180, 255), (221, 0, 186), (0, 255, 255),
           (38, 192, 0), (1, 255, 179), (125, 36, 255), (123, 0, 104), (255, 27, 108), (252, 109, 47), (162, 255, 11)]

_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


# ---- the data folder ----

def data_root() -> Path:
    """The data folder (created if needed): LAB_DATA_DIR, else <QWEN_OUTPUT_DIR>/lab-data, else the temp dir."""
    if os.environ.get("LAB_DATA_DIR"):
        base = Path(os.environ["LAB_DATA_DIR"]).expanduser()
    elif os.environ.get("QWEN_OUTPUT_DIR"):
        base = Path(os.environ["QWEN_OUTPUT_DIR"]).expanduser() / "lab-data"
    else:
        base = Path(tempfile.gettempdir()) / "vision-lab-data"
    base.mkdir(parents=True, exist_ok=True)
    return base


def is_temporary() -> bool:
    """True if the data folder is in the temp dir (lost when the Space or runtime restarts)."""
    return not (os.environ.get("LAB_DATA_DIR") or os.environ.get("QWEN_OUTPUT_DIR"))


def datasets_dir() -> Path:
    path = data_root() / "datasets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def runs_dir() -> Path:
    path = data_root() / "runs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def root_note() -> str:
    """One line that says where datasets and runs are kept."""
    root = data_root()
    if is_temporary():
        return (f"Data folder `{root}`: **temporary**, lost when the Space restarts (a Space has no persistent disk). "
                "Export a dataset as a zip and download best.pt to keep them.")
    return f"Data folder `{root}`: datasets and training runs stay here between sessions."


def servable(path: str | Path | None) -> str | None:
    """A path Gradio may send to the browser: files outside the temp dir and the working dir are copied to a new
    temporary file first (on Colab the data folder is on Google Drive)."""
    if not path or not Path(path).is_file():
        return None
    path = Path(path).resolve()
    for allowed in (Path(tempfile.gettempdir()).resolve(), Path.cwd().resolve()):
        if allowed in path.parents:
            return str(path)
    folder = Path(tempfile.mkdtemp(prefix="lab_file_"))
    return str(shutil.copy2(path, folder / path.name))


def parent_tab():
    """The gr.Tab that a tab's build() runs in (app.py opens it), so the tab can refresh its menus when it is
    selected. None if build() is not called directly inside a gr.Tab."""
    try:
        from gradio.context import Context

        block = Context.block
        return block if isinstance(block, gr.Tab) else None
    except Exception:   # noqa: BLE001 - an internal Gradio detail: without it the tab keeps its Refresh buttons
        return None


def lock(name: str) -> threading.RLock:
    """The lock that serialises changes to one dataset."""
    with _locks_guard:
        return _locks.setdefault(name, threading.RLock())


# ---- names ----

def clean_name(text: str | None, what: str = "dataset") -> str:
    """A folder name from free text: letters, digits, '.', '_' and '-' (spaces become '-'), at most 64 characters."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", (text or "").strip()).strip("-._")[:64]
    if not name or not NAME_RE.fullmatch(name):
        raise gr.Error(f"Give the {what} a name (letters, digits, '-', '_' or '.').")
    return name


def unique_name(folder: Path, name: str) -> str:
    """name, or name-2, name-3 ... if a folder of that name exists."""
    if not (folder / name).exists():
        return name
    i = 2
    while (folder / f"{name}-{i}").exists():
        i += 1
    return f"{name}-{i}"


def parse_classes(text: str | list | None) -> list[str]:
    """Class names from comma- or line-separated text, trimmed, each once (case-insensitive)."""
    parts = text if isinstance(text, list) else re.split(r"[,\n;]", text or "")
    out, seen = [], set()
    for part in parts:
        name = " ".join(str(part).split()).strip(" ./\\")
        name = name.replace("/", "-").replace("\\", "-")[:64]
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


# ---- datasets ----

def list_datasets() -> list[str]:
    """The names of the datasets in the data folder, newest first."""
    found = [d for d in datasets_dir().iterdir() if (d / META).is_file()]
    return [d.name for d in sorted(found, key=lambda d: (d / META).stat().st_mtime, reverse=True)]


def dataset_choices() -> list[tuple[str, str]]:
    """(label, name) for a dropdown: the name, the task and the image count."""
    out = []
    for name in list_datasets():
        try:
            meta = json.loads((datasets_dir() / name / META).read_text(encoding="utf-8"))
            out.append((f"{name} ({meta.get('task', '?')}, {len(meta.get('classes', []))} classes)", name))
        except (OSError, ValueError):
            continue
    return out


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class Rec:
    """One image of a dataset."""
    key: str             # path relative to the dataset folder
    path: Path
    split: str           # train, val or unlabeled
    label: Path | None   # detect/segment/obb/pose: its label file (None if unlabeled)
    cls: str | None = None   # classify: its class folder

    @property
    def stem(self) -> str:
        return self.path.stem


class Dataset:
    """One dataset folder, datasets/<name>. Raises a gr.Error if there is none."""

    def __init__(self, name: str | None):
        name = (name or "").strip()
        if not name:
            raise gr.Error("Pick a dataset first, or create one.")
        if not NAME_RE.fullmatch(name):
            raise gr.Error(f"{name!r} is not a dataset name.")
        self.name = name
        self.dir = datasets_dir() / name
        if not (self.dir / META).is_file():
            raise gr.Error(f"There is no dataset named {name!r} in {datasets_dir()}.")
        self.meta = json.loads((self.dir / META).read_text(encoding="utf-8"))

    # ---- settings ----
    @property
    def task(self) -> str:
        return self.meta["task"]

    @property
    def classes(self) -> list[str]:
        return list(self.meta.get("classes", []))

    @property
    def classify(self) -> bool:
        return self.task == "classify"

    @property
    def kpt_shape(self) -> list[int] | None:
        return self.meta.get("kpt_shape") if self.task == "pose" else None

    @property
    def confs(self) -> dict:
        """stem -> the confidence of each label row (None for a label made by hand or imported); classify: one."""
        return self.meta.setdefault("conf", {})

    def save(self) -> None:
        """Write lab.json (and data.yaml)."""
        _write_json(self.dir / META, self.meta)
        if not self.classify:
            self.write_yaml()

    def write_yaml(self) -> Path:
        """data.yaml in Ultralytics' format. No "path" key: Ultralytics then reads the folders relative to the file."""
        lines = ["# Ultralytics YOLO dataset (written by the Vision Lab). Folders are relative to this file.",
                 "train: images/train", "val: images/val", "names:"]
        lines += [f"  {i}: {json.dumps(n, ensure_ascii=False)}" for i, n in enumerate(self.classes)]
        if self.task == "pose":
            lines.append(f"kpt_shape: {json.dumps(self.meta.get('kpt_shape', POSE_KPT_SHAPE))}")
            if self.meta.get("flip_idx"):
                lines.append(f"flip_idx: {json.dumps(self.meta['flip_idx'])}")
        path = self.dir / "data.yaml"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def data_arg(self) -> str:
        """What to pass as data= to Ultralytics: data.yaml, or the dataset folder for classify."""
        return str(self.dir) if self.classify else str(self.write_yaml())

    # ---- folders ----
    def image_dir(self, split: str, cls: str | None = None) -> Path:
        if self.classify:
            path = self.dir / split if split == UNLABELED else self.dir / split / cls
        else:
            path = self.dir / "images" / split
        path.mkdir(parents=True, exist_ok=True)
        return path

    def label_dir(self, split: str) -> Path:
        path = self.dir / "labels" / split
        path.mkdir(parents=True, exist_ok=True)
        return path

    def make_folders(self) -> None:
        if self.classify:
            for split in SPLITS:
                for cls in self.classes:
                    self.image_dir(split, cls)
        else:
            for split in SPLITS:
                self.image_dir(split)
                self.label_dir(split)
        self.image_dir(UNLABELED)

    # ---- images ----
    def records(self) -> list[Rec]:
        """Every image, in name order within each split (train, val, unlabeled)."""
        out = []
        if self.classify:
            for split in SPLITS:
                base = self.dir / split
                for cls_dir in sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []:
                    for f in sorted(cls_dir.iterdir()):
                        if f.suffix.lower() in KEEP_EXTS:
                            out.append(Rec(f.relative_to(self.dir).as_posix(), f, split, None, cls_dir.name))
            base = self.dir / UNLABELED
        else:
            for split in SPLITS:
                base = self.dir / "images" / split
                for f in sorted(base.iterdir()) if base.is_dir() else []:
                    if f.suffix.lower() in KEEP_EXTS:
                        out.append(Rec(f.relative_to(self.dir).as_posix(), f, split,
                                       self.dir / "labels" / split / f"{f.stem}.txt"))
            base = self.dir / "images" / UNLABELED
        for f in sorted(base.iterdir()) if base.is_dir() else []:
            if f.suffix.lower() in KEEP_EXTS:
                out.append(Rec(f.relative_to(self.dir).as_posix(), f, UNLABELED, None))
        return out

    def rec_at(self, path: Path) -> Rec | None:
        """The record of an image file of this dataset (None if the path is not one of its image places)."""
        try:
            parts = path.relative_to(self.dir).parts
        except ValueError:
            return None
        if path.suffix.lower() not in KEEP_EXTS:
            return None
        key = "/".join(parts)
        if self.classify:
            if len(parts) == 2 and parts[0] == UNLABELED:
                return Rec(key, path, UNLABELED, None)
            if len(parts) == 3 and parts[0] in SPLITS:
                return Rec(key, path, parts[0], None, parts[1])
            return None
        if len(parts) == 3 and parts[0] == "images" and parts[1] in (*SPLITS, UNLABELED):
            split = parts[1]
            label = None if split == UNLABELED else self.dir / "labels" / split / f"{path.stem}.txt"
            return Rec(key, path, split, label)
        return None

    def find(self, key: str | None) -> Rec:
        """The image with this key (path relative to the dataset folder). A gr.Error if there is none."""
        if not key:
            raise gr.Error("Select an image first (click it in the gallery).")
        path = (self.dir / key).resolve()
        rec = self.rec_at(self.dir / Path(key)) if self.dir.resolve() in path.parents and path.is_file() else None
        if rec is None:
            raise gr.Error(f"{key!r} is not an image of dataset {self.name} (it may have moved: refresh the gallery).")
        return rec

    def stems(self) -> set[str]:
        return {r.stem for r in self.records()}


def create_dataset(name: str, task: str, classes: list[str]) -> Dataset:
    """A new empty dataset (the name gets -2, -3 ... if it is taken)."""
    if task not in TASKS:
        raise gr.Error(f"Pick a task: {', '.join(TASKS)}.")
    name = unique_name(datasets_dir(), clean_name(name))
    folder = datasets_dir() / name
    folder.mkdir(parents=True)
    meta = {"task": task, "classes": classes, "created": datetime.now().isoformat(timespec="seconds"),
            "split": {"val": 0.2, "seed": 0}, "conf": {}}
    if task == "pose":
        meta.update(kpt_shape=list(POSE_KPT_SHAPE), flip_idx=list(POSE_FLIP_IDX))
    _write_json(folder / META, meta)
    ds = Dataset(name)
    ds.make_folders()
    ds.save()
    return ds


# ---- adding images ----

def _safe_members(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """The zip's files that are safe to extract (no absolute paths, no '..', no macOS metadata), within the limits."""
    members, total = [], 0
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        parts = [p for p in name.split("/") if p]
        if info.is_dir() or not parts or name.startswith("/") or ".." in parts or re.match(r"^[A-Za-z]:", name):
            continue
        if parts[0] == "__MACOSX" or any(p.startswith(".") for p in parts):
            continue
        members.append(info)
        total += info.file_size
    if len(members) > MAX_ZIP_FILES or total > MAX_ZIP_BYTES:
        raise gr.Error(f"The zip is too large: at most {MAX_ZIP_FILES} files and {MAX_ZIP_BYTES // 1024**3} GB "
                       "uncompressed.")
    return members


def extract_zip(path: str | Path) -> Path:
    """Extract a zip into a new temporary folder, safely (see _safe_members). Returns the folder."""
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as err:
        raise gr.Error(f"{Path(path).name} is not a zip file.") from err
    out = Path(tempfile.mkdtemp(prefix="lab_zip_"))
    with zf:
        for info in _safe_members(zf):
            target = out.joinpath(*[p for p in info.filename.replace("\\", "/").split("/") if p])
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return out


def _unique_stem(stem: str, taken: set[str]) -> str:
    stem = re.sub(r"[^\w.-]+", "_", stem).strip("._") or "image"
    stem = stem[:80]
    new, i = stem, 1
    while new.lower() in taken:
        new = f"{stem}_{i}"
        i += 1
    taken.add(new.lower())
    return new


def store_image(src: str | Path, folder: Path, taken: set[str]) -> Path | None:
    """Copy an image into folder under a stem not in taken. Images with an EXIF rotation are saved upright (YOLO
    label coordinates refer to the upright image), other formats become JPEG. None if the file is not an image."""
    src = Path(src)
    try:
        with Image.open(src) as im:
            im.load()
            fmt = (im.format or "").upper()
            orientation = im.getexif().get(0x0112, 1)
            keep = (src.suffix.lower() in KEEP_EXTS and fmt in {"JPEG", "PNG", "BMP", "WEBP", "TIFF", "MPO"}
                    and orientation in (0, 1) and im.mode in {"RGB", "L", "RGBA", "P", "LA"})
            stem = _unique_stem(src.stem, taken)
            if keep:
                ext = ".jpg" if src.suffix.lower() in {".jpeg", ".jpg"} else src.suffix.lower()
                return Path(shutil.copy2(src, folder / f"{stem}{ext}"))
            upright = ImageOps.exif_transpose(im).convert("RGB")
            dst = folder / f"{stem}.jpg"
            upright.save(dst, quality=95)
            return dst
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def add_images(ds: Dataset, files: list[str], cls: str | None = None) -> tuple[int, list[str]]:
    """Add image files and zips of images as unlabeled images (classify: into class cls if given).

    Returns (images added, names skipped)."""
    added, skipped = 0, []
    with lock(ds.name):
        taken = {s.lower() for s in ds.stems()}
        if cls is not None and cls not in ds.classes:
            raise gr.Error(f"Dataset {ds.name} has no class {cls!r}.")
        folder = ds.image_dir("train", cls) if (cls and ds.classify) else ds.image_dir(UNLABELED)
        for f in files or []:
            path = Path(f)
            if path.suffix.lower() == ".zip":
                root = extract_zip(path)
                try:
                    for g in sorted(root.rglob("*")):
                        if g.is_file() and g.suffix.lower() in READ_EXTS:
                            if store_image(g, folder, taken):
                                added += 1
                            else:
                                skipped.append(g.name)
                finally:
                    shutil.rmtree(root, ignore_errors=True)
            elif store_image(path, folder, taken):
                added += 1
            else:
                skipped.append(path.name)
        ds.meta["changed"] = datetime.now().isoformat(timespec="seconds")
        ds.save()
    return added, skipped


# ---- labels ----

def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def read_objects(ds: Dataset, rec: Rec, size: tuple[int, int] | None = None) -> list[dict]:
    """The labels of one image as objects: {"cls", "conf", "box" [x1,y1,x2,y2] pixels, "polygon" [[x,y],...] pixels
    or None, "kpts" [[x,y,v],...] pixels or None}. Classify: one object with the class and no box."""
    confs = ds.confs.get(rec.stem)
    if ds.classify:
        if rec.cls is None or rec.cls not in ds.classes:
            return []
        conf = confs if isinstance(confs, (int, float)) else None
        return [{"cls": ds.classes.index(rec.cls), "conf": conf, "box": None, "polygon": None, "kpts": None}]
    if rec.label is None or not rec.label.is_file():
        return []
    w, h = size or image_size(rec.path)
    kshape = ds.kpt_shape
    out = []
    for i, line in enumerate(rec.label.read_text(encoding="utf-8").splitlines()):
        try:
            vals = [float(v) for v in line.split()]
        except ValueError:
            continue
        if len(vals) < 5:
            continue
        c, rest = int(vals[0]), vals[1:]
        obj = {"cls": c, "conf": None, "box": None, "polygon": None, "kpts": None}
        if kshape and len(rest) == 4 + kshape[0] * kshape[1]:
            pts = rest[4:]
            nd = kshape[1]
            obj["kpts"] = [[pts[j] * w, pts[j + 1] * h, (pts[j + 2] if nd == 3 else 2.0)]
                           for j in range(0, len(pts), nd)]
            rest = rest[:4]
        if len(rest) == 4:
            cx, cy, bw, bh = rest
            obj["box"] = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        elif len(rest) >= 6 and len(rest) % 2 == 0:
            poly = [[rest[j] * w, rest[j + 1] * h] for j in range(0, len(rest), 2)]
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            obj["polygon"], obj["box"] = poly, [min(xs), min(ys), max(xs), max(ys)]
            obj["obb"] = ds.task == "obb" and len(poly) == 4
        else:
            continue
        if isinstance(confs, list) and i < len(confs):
            obj["conf"] = confs[i]
        out.append(obj)
    return out


def _clip(v: float) -> float:
    return min(1.0, max(0.0, v))


def _thin(poly: list) -> list:
    if len(poly) <= MAX_POLY_POINTS:
        return poly
    step = math.ceil(len(poly) / MAX_POLY_POINTS)
    return poly[::step]


def _obb_corners(obj: dict) -> list:
    """Four corners for a rotated box: the smallest rotated rectangle around the outline, or the box corners."""
    if obj.get("polygon") and len(obj["polygon"]) >= 3:
        import cv2
        import numpy as np

        pts = np.asarray(obj["polygon"], dtype=np.float32)
        if len(pts) == 4 and obj.get("obb"):
            return pts.tolist()
        return cv2.boxPoints(cv2.minAreaRect(pts)).tolist()
    x1, y1, x2, y2 = obj["box"]
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def format_rows(ds: Dataset, objects: list[dict], w: int, h: int) -> tuple[list[str], list]:
    """YOLO label lines for the dataset's task (normalised to 0..1), and the confidence of each kept line."""
    rows, confs = [], []
    nk = ds.kpt_shape
    for obj in objects:
        c = int(obj["cls"])
        if not 0 <= c < len(ds.classes):
            continue
        box = obj.get("box")
        if box is None and obj.get("polygon"):
            xs, ys = [p[0] for p in obj["polygon"]], [p[1] for p in obj["polygon"]]
            box = [min(xs), min(ys), max(xs), max(ys)]
        if box is None:
            continue
        x1, y1, x2, y2 = (_clip(box[0] / w), _clip(box[1] / h), _clip(box[2] / w), _clip(box[3] / h))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        if ds.task == "detect":
            vals = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
        elif ds.task == "segment":
            poly = obj.get("polygon") if obj.get("polygon") and len(obj["polygon"]) >= 3 else \
                [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
            vals = [v for x, y in _thin(poly) for v in (_clip(x / w), _clip(y / h))]
        elif ds.task == "obb":
            vals = [v for x, y in _obb_corners(obj) for v in (_clip(x / w), _clip(y / h))]
        elif ds.task == "pose":
            kpts = obj.get("kpts") or []
            if not nk or len(kpts) != nk[0]:
                continue
            vals = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
            for x, y, v in kpts:
                vis = int(round(v)) if v is not None else 0
                vals += [_clip(x / w), _clip(y / h)] if vis > 0 else [0.0, 0.0]
                if nk[1] == 3:
                    vals.append(float(min(2, max(0, vis))))
        else:
            continue
        rows.append(f"{c} " + " ".join(f"{v:.6f}" for v in vals))
        confs.append(None if obj.get("conf") is None else round(float(obj["conf"]), 4))
    return rows, confs


def _split_for(ds: Dataset, stem: str) -> str:
    """Where a newly labeled image goes: val for about the dataset's val share of images (by a hash of its name and
    the split seed, so the choice is stable), else train. dataset_split later makes the shares exact."""
    s = ds.meta.get("split", {})
    val, seed = float(s.get("val", 0.2)), int(s.get("seed", 0))
    return "val" if random.Random(f"{seed}:{stem}").random() < val else "train"


def write_objects(ds: Dataset, rec: Rec, objects: list[dict], size: tuple[int, int] | None = None,
                  keep_conf: bool = True) -> Rec:
    """Replace one image's labels with these objects (an empty list marks it as a background image). An unlabeled
    image moves into train or val. Classify: the first object's class (none: back to unlabeled).
    Call ds.save() afterwards (lab.json holds the confidences)."""
    with lock(ds.name):
        if ds.classify:
            if not objects:
                dst = ds.image_dir(UNLABELED) / rec.path.name
                ds.confs.pop(rec.stem, None)
            else:
                cls = ds.classes[int(objects[0]["cls"])]
                split = rec.split if rec.split in SPLITS else _split_for(ds, rec.stem)
                dst = ds.image_dir(split, cls) / rec.path.name
                conf = objects[0].get("conf")
                if conf is None or not keep_conf:
                    ds.confs.pop(rec.stem, None)
                else:
                    ds.confs[rec.stem] = round(float(conf), 4)
            if dst != rec.path:
                shutil.move(str(rec.path), dst)
            return ds.rec_at(dst)
        w, h = size or image_size(rec.path)
        rows, confs = format_rows(ds, objects, w, h)
        split = rec.split if rec.split in SPLITS else _split_for(ds, rec.stem)
        img = rec.path
        if rec.split == UNLABELED:
            img = Path(shutil.move(str(rec.path), ds.image_dir(split) / rec.path.name))
        label = ds.label_dir(split) / f"{img.stem}.txt"
        label.write_text("".join(r + "\n" for r in rows), encoding="utf-8")
        if keep_conf and any(c is not None for c in confs):
            ds.confs[img.stem] = confs
        else:
            ds.confs.pop(img.stem, None)
        return Rec(img.relative_to(ds.dir).as_posix(), img, split, label)


def set_unlabeled(ds: Dataset, rec: Rec) -> Rec:
    """Remove an image's labels and move it back to the unlabeled images."""
    with lock(ds.name):
        dst = ds.image_dir(UNLABELED) / rec.path.name
        if rec.label is not None and rec.label.is_file():
            rec.label.unlink()
        if dst != rec.path:
            shutil.move(str(rec.path), dst)
        ds.confs.pop(rec.stem, None)
        return ds.rec_at(dst)


def delete_image(ds: Dataset, rec: Rec) -> None:
    """Delete an image and its labels."""
    with lock(ds.name):
        if rec.label is not None and rec.label.is_file():
            rec.label.unlink()
        rec.path.unlink(missing_ok=True)
        ds.confs.pop(rec.stem, None)


def drop_weak(ds: Dataset, min_conf: float) -> tuple[int, int]:
    """Drop auto-labels below min_conf (labels made by hand or imported have no confidence and stay). Classify: an
    image whose class is less certain goes back to the unlabeled images. Returns (labels dropped, images changed)."""
    dropped = changed = 0
    with lock(ds.name):
        for rec in ds.records():
            conf = ds.confs.get(rec.stem)
            if conf is None or rec.split == UNLABELED:
                continue
            if ds.classify:
                if isinstance(conf, (int, float)) and conf < min_conf:
                    set_unlabeled(ds, rec)
                    dropped += 1
                    changed += 1
                continue
            objects = read_objects(ds, rec)
            keep = [o for o in objects if o["conf"] is None or o["conf"] >= min_conf]
            if len(keep) < len(objects):
                write_objects(ds, rec, keep)
                dropped += len(objects) - len(keep)
                changed += 1
        ds.save()
    return dropped, changed


def set_classes(ds: Dataset, text: str) -> str:
    """Change the class list. Matching is by name; "old -> new" renames a class. Classes left out lose their labels
    (classify: their images go back to the unlabeled ones); new names are added. Returns what changed."""
    entries = [e.strip() for e in re.split(r"[,\n;]", text or "") if e.strip()]
    renames, names = {}, []
    for e in entries:
        if "->" in e:
            old, new = (p.strip() for p in e.split("->", 1))
            new = parse_classes([new])[0] if parse_classes([new]) else ""
            if old and new:
                renames[old.lower()] = new
                names.append(new)
        else:
            names.append(e)
    names = parse_classes(names)
    if not names:
        raise gr.Error("Give at least one class name.")
    old = ds.classes
    old_to_new = {}
    for i, name in enumerate(old):
        target = renames.get(name.lower(), name)
        if target.lower() in [n.lower() for n in names]:
            old_to_new[i] = [n.lower() for n in names].index(target.lower())
    removed = [old[i] for i in range(len(old)) if i not in old_to_new]
    with lock(ds.name):
        if ds.classify:
            for i, j in old_to_new.items():
                if old[i] != names[j]:
                    for split in SPLITS:
                        src = ds.dir / split / old[i]
                        if src.is_dir():
                            dst = ds.image_dir(split, names[j])
                            for f in src.iterdir():
                                shutil.move(str(f), dst / f.name)
                            src.rmdir()
            for name in removed:
                for split in SPLITS:
                    src = ds.dir / split / name
                    if src.is_dir():
                        for f in src.iterdir():
                            shutil.move(str(f), ds.image_dir(UNLABELED) / f.name)
                        src.rmdir()
        else:
            for rec in ds.records():
                if rec.label is None or not rec.label.is_file():
                    continue
                lines = rec.label.read_text(encoding="utf-8").splitlines()
                confs = ds.confs.get(rec.stem)
                new_lines, new_confs = [], []
                for k, line in enumerate(lines):
                    parts = line.split()
                    if not parts:
                        continue
                    try:
                        c = int(float(parts[0]))
                    except ValueError:
                        continue
                    if c in old_to_new:
                        new_lines.append(" ".join([str(old_to_new[c])] + parts[1:]))
                        new_confs.append(confs[k] if isinstance(confs, list) and k < len(confs) else None)
                if new_lines != lines:
                    rec.label.write_text("".join(x + "\n" for x in new_lines), encoding="utf-8")
                    if any(c is not None for c in new_confs):
                        ds.confs[rec.stem] = new_confs
                    else:
                        ds.confs.pop(rec.stem, None)
        ds.meta["classes"] = names
        ds.make_folders()
        ds.save()
    renamed = [f"{old[i]} -> {names[j]}" for i, j in old_to_new.items() if old[i] != names[j]]
    added = [names[j] for j in range(len(names)) if j not in set(old_to_new.values())]
    parts = [f"{len(names)} classes"]
    if renamed:
        parts.append("renamed " + ", ".join(renamed))
    if removed:
        what = "their images are unlabeled again" if ds.classify else "their labels deleted"
        parts.append("removed " + ", ".join(removed) + f" ({what})")
    if added:
        parts.append("added " + ", ".join(added))
    return " | ".join(parts)


# ---- split, statistics, checks, export ----

def split_dataset(ds: Dataset, val_ratio: float, seed: int) -> tuple[int, int]:
    """Shuffle the labeled images (with this seed) and put val_ratio of them in val, the rest in train. Classify:
    per class, so that each class has val images. Unlabeled images stay where they are. Returns (train, val)."""
    val_ratio = float(min(0.9, max(0.0, val_ratio)))
    with lock(ds.name):
        recs = [r for r in ds.records() if r.split in SPLITS]
        groups: dict[str, list[Rec]] = {}
        for r in recs:
            groups.setdefault(r.cls if ds.classify else "", []).append(r)
        n_train = n_val = 0
        for _, group in sorted(groups.items()):
            group.sort(key=lambda r: r.stem)
            random.Random(seed).shuffle(group)
            n_val_g = round(len(group) * val_ratio)
            if val_ratio > 0 and len(group) >= 2:
                n_val_g = min(len(group) - 1, max(1, n_val_g))
            for i, r in enumerate(group):
                split = "val" if i < n_val_g else "train"
                n_val += split == "val"
                n_train += split == "train"
                if split == r.split:
                    continue
                if ds.classify:
                    shutil.move(str(r.path), ds.image_dir(split, r.cls) / r.path.name)
                else:
                    shutil.move(str(r.path), ds.image_dir(split) / r.path.name)
                    if r.label is not None and r.label.is_file():
                        shutil.move(str(r.label), ds.label_dir(split) / r.label.name)
                    else:
                        (ds.label_dir(split) / f"{r.stem}.txt").write_text("", encoding="utf-8")
        ds.meta["split"] = {"val": val_ratio, "seed": int(seed)}
        ds.save()
    return n_train, n_val


def stats(ds: Dataset) -> tuple[str, list[list]]:
    """A one-line summary and a table: per class, the instances (classify: images) in train and in val, and the
    number of images that contain the class."""
    recs = ds.records()
    per = {s: {"images": 0, "objects": 0, "background": 0} for s in SPLITS}
    inst = {s: [0] * len(ds.classes) for s in SPLITS}
    imgs = [0] * len(ds.classes)
    unl = 0
    for r in recs:
        if r.split == UNLABELED:
            unl += 1
            continue
        per[r.split]["images"] += 1
        if ds.classify:
            if r.cls in ds.classes:
                i = ds.classes.index(r.cls)
                inst[r.split][i] += 1
                imgs[i] += 1
            continue
        objs = read_objects(ds, r) if r.label is not None and r.label.is_file() else []
        if not objs:
            per[r.split]["background"] += 1
            continue
        per[r.split]["objects"] += 1
        seen = set()
        for o in objs:
            if 0 <= o["cls"] < len(ds.classes):
                inst[r.split][o["cls"]] += 1
                seen.add(o["cls"])
        for c in seen:
            imgs[c] += 1
    if ds.classify:
        summary = (f"{ds.name} ({ds.task}) | train {per['train']['images']} images | val {per['val']['images']} | "
                   f"unlabeled {unl}")
    else:
        summary = (f"{ds.name} ({ds.task}) | train {per['train']['images']} images "
                   f"({per['train']['background']} background) | val {per['val']['images']} "
                   f"({per['val']['background']} background) | unlabeled {unl}")
    table = [[name, inst["train"][i], inst["val"][i], imgs[i]] for i, name in enumerate(ds.classes)]
    return summary, table


def counts(ds: Dataset) -> dict:
    """Image counts: train, val, unlabeled."""
    out = {"train": 0, "val": 0, UNLABELED: 0}
    for r in ds.records():
        out[r.split] += 1
    return out


def clear_caches(ds: Dataset) -> None:
    """Delete Ultralytics' label caches (labels/*.cache): they are keyed by file sizes, so an edit that keeps a label
    file's size (a changed class number) would otherwise be missed."""
    for f in (ds.dir / "labels").glob("*.cache"):
        f.unlink(missing_ok=True)
    for f in ds.dir.glob("*.cache"):
        f.unlink(missing_ok=True)


def check(ds: Dataset) -> str:
    """Check the dataset with Ultralytics' own functions: check_det_dataset / check_cls_dataset (what training reads)
    and verify_image_label on every labeled image (what the data loader does). Returns a summary; raises a gr.Error
    with the first problem."""
    from ultralytics.data.utils import check_cls_dataset, check_det_dataset, verify_image_label

    clear_caches(ds)
    c = counts(ds)
    if not c["train"] or not c["val"]:
        raise gr.Error(f"Dataset {ds.name} has {c['train']} train and {c['val']} val images: label images (or mark "
                       "them as background), then split it into train and val.")
    if ds.classify:
        try:
            info = check_cls_dataset(str(ds.dir), split="val")
        except Exception as err:   # noqa: BLE001 - Ultralytics raises several kinds
            raise gr.Error(f"Ultralytics check failed: {err}") from err
        c = counts(ds)
        return f"check_cls_dataset ok: {info['nc']} classes | train {c['train']} | val {c['val']} images"
    try:
        info = check_det_dataset(ds.data_arg(), autodownload=False)
    except Exception as err:   # noqa: BLE001
        raise gr.Error(f"Ultralytics check failed: {err}") from err
    kshape = ds.kpt_shape
    bad, n = [], 0
    for r in ds.records():
        if r.split == UNLABELED:
            continue
        n += 1
        res = verify_image_label((str(r.path), str(r.label), "", bool(kshape), len(ds.classes),
                                  kshape[0] if kshape else 0, kshape[1] if kshape else 0, False))
        if res[8]:   # corrupt count
            bad.append(res[9].strip())
    if bad:
        raise gr.Error(f"{len(bad)} of {n} labeled images would be skipped by Ultralytics. First: {bad[0]}")
    return f"check_det_dataset ok: {info['nc']} classes | {n} labeled images verified"


def export_zip(ds: Dataset) -> str:
    """The dataset as a zip (Ultralytics layout, labeled images only; unlabeled images and lab.json left out).
    Returns the path of a new temporary file."""
    folder = Path(tempfile.mkdtemp(prefix="lab_export_"))
    out = folder / f"{ds.name}.zip"
    with lock(ds.name):
        if not ds.classify:
            ds.write_yaml()
        with zipfile.ZipFile(out, "w") as zf:
            if not ds.classify:
                zf.write(ds.dir / "data.yaml", f"{ds.name}/data.yaml", compress_type=zipfile.ZIP_DEFLATED)
            for r in ds.records():
                if r.split == UNLABELED:
                    continue
                zf.write(r.path, f"{ds.name}/{r.key}", compress_type=zipfile.ZIP_STORED)
                if r.label is not None and r.label.is_file():
                    zf.write(r.label, f"{ds.name}/{r.label.relative_to(ds.dir).as_posix()}",
                             compress_type=zipfile.ZIP_DEFLATED)
            if ds.classify:   # empty class folders too, so the class list survives
                for split in SPLITS:
                    for cls in ds.classes:
                        zf.writestr(f"{ds.name}/{split}/{cls}/", "")
    return str(out)


# ---- importing a YOLO dataset zip ----

def _load_yaml(path: Path) -> dict:
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace")) or {}
    except yaml.YAMLError as err:
        raise gr.Error(f"{path.name} is not valid YAML: {err}") from err
    if not isinstance(data, dict):
        raise gr.Error(f"{path.name} is not a dataset YAML (no train/val/names).")
    return data


def _resolve_split_dir(root: Path, yaml_dir: Path, base: str | None, entry) -> list[Path]:
    """Image folders for one split entry of a data YAML, found inside the extracted zip only."""
    entries = entry if isinstance(entry, list) else [entry]
    out = []
    for e in entries:
        if not isinstance(e, str) or not e.strip():
            continue
        e = e.strip().replace("\\", "/")
        cands = []
        for start in ([yaml_dir / base] if base and not Path(base).is_absolute() else []) + [yaml_dir, root]:
            cands += [start / e, start / e.lstrip("./")]
            if e.startswith("../"):
                cands.append(start / e[3:])
        cands.append(yaml_dir / Path(e).name)
        for c in cands:
            try:
                c = c.resolve()
            except OSError:
                continue
            if (c == root.resolve() or root.resolve() in c.parents) and c.is_dir():
                out.append(c)
                break
    return out


def _label_for(img: Path) -> Path:
    """Ultralytics' rule: the last /images/ in the path becomes /labels/, the extension .txt."""
    s = img.as_posix()
    i = s.rfind("/images/")
    if i >= 0:
        return Path(s[:i] + "/labels/" + s[i + len("/images/"):]).with_suffix(".txt")
    return img.with_suffix(".txt")


def _guess_task(label_files: list[Path], kpt_shape) -> str:
    if kpt_shape:
        return "pose"
    lengths = set()
    for f in label_files[:2000]:
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            n = len(line.split())
            if n:
                lengths.add(n)
    if not lengths or lengths == {5}:
        return "detect"
    if lengths == {9}:
        return "obb"
    return "segment"


def import_zip(path: str, name: str = "", task: str = "auto") -> tuple[Dataset, str]:
    """Import a YOLO dataset zip as a new dataset: a data.yaml with images/labels folders (detect, segment, obb,
    pose: Ultralytics or Roboflow layout), or class folders (classify: train/<class>/, val/<class>/ or <class>/).

    train, val (or valid) and test are kept (test goes into val). data.yaml is rewritten (only names, kpt_shape and
    flip_idx are kept: a "download" script in it is never run). Returns (dataset, report)."""
    if not path:
        raise gr.Error("Add a dataset zip first.")
    root = extract_zip(path)
    try:
        return _import_folder(root, clean_name(name or Path(path).stem), task)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _is_data_yaml(path: Path) -> bool:
    try:
        data = _load_yaml(path)
    except gr.Error:
        return False
    return "train" in data and ("names" in data or "nc" in data)


def _import_folder(root: Path, name: str, task: str) -> tuple[Dataset, str]:
    yamls = [p for p in root.rglob("*") if p.suffix.lower() in {".yaml", ".yml"} and p.is_file()]
    yamls = [p for p in yamls if _is_data_yaml(p)]
    if yamls:
        yamls.sort(key=lambda p: (p.name.lower() != "data.yaml", len(p.parts)))
        return _import_det(root, yamls[0], name, task)
    return _import_cls(root, name, task)


def _import_det(root: Path, yaml_file: Path, name: str, task: str) -> tuple[Dataset, str]:
    data = _load_yaml(yaml_file)
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda k: int(k))]
    elif names is None and isinstance(data.get("nc"), int):
        names = [f"class_{i}" for i in range(data["nc"])]
    if not isinstance(names, list) or not names:
        raise gr.Error(f"{yaml_file.name} has no class names (names:).")
    names = [str(n) for n in names]
    base = data.get("path") if isinstance(data.get("path"), str) else None
    splits = {}
    for key, target in (("train", "train"), ("val", "val"), ("valid", "val"), ("validation", "val"), ("test", "val")):
        if data.get(key):
            dirs = _resolve_split_dir(root, yaml_file.parent, base, data[key])
            splits.setdefault(target, []).extend(dirs)
    if not splits.get("train"):
        raise gr.Error(f"{yaml_file.name}: its train images are not in the zip.")
    kpt_shape = data.get("kpt_shape") if isinstance(data.get("kpt_shape"), list) else None
    pairs = {s: [(img, _label_for(img)) for d in dirs for img in sorted(d.rglob("*"))
                 if img.is_file() and img.suffix.lower() in READ_EXTS] for s, dirs in splits.items()}
    labels = [lb for ps in pairs.values() for _, lb in ps if lb.is_file()]
    task = task if task in TASKS and task != "classify" else _guess_task(labels, kpt_shape)
    if task == "pose" and not kpt_shape:
        raise gr.Error("A pose dataset needs kpt_shape in its data.yaml.")
    ds = create_dataset(name, task, parse_classes(names) if len(parse_classes(names)) == len(names) else names)
    if task == "pose":
        ds.meta["kpt_shape"] = kpt_shape
        ds.meta["flip_idx"] = data.get("flip_idx") if isinstance(data.get("flip_idx"), list) else None
    n_img, n_lab, skipped = {}, 0, []
    with lock(ds.name):
        taken = set()
        for split, ps in pairs.items():
            for img, lb in ps:
                dst = store_image(img, ds.image_dir(split), taken)
                if dst is None:
                    skipped.append(img.name)
                    continue
                n_img[split] = n_img.get(split, 0) + 1
                target = ds.label_dir(split) / f"{dst.stem}.txt"
                if lb.is_file():
                    shutil.copyfile(lb, target)
                    n_lab += 1
                else:
                    target.write_text("", encoding="utf-8")   # no label file: a background image
        if not n_img.get("val") and n_img.get("train", 0) >= 2:
            ds.save()
            split_dataset(ds, 0.2, 0)
        ds.save()
    report = (f"Imported {yaml_file.name} as {ds.name} ({task}, {len(names)} classes): "
              + ", ".join(f"{s} {n}" for s, n in n_img.items()) + f" images, {n_lab} label files")
    if "test" in data:
        report += " (test images went into val)"
    if skipped:
        report += f"; {len(skipped)} unreadable images skipped"
    return ds, report + " | " + check(ds)


def _import_cls(root: Path, name: str, task: str) -> tuple[Dataset, str]:
    if task not in ("auto", "classify"):
        raise gr.Error("No data.yaml in the zip: only a classify dataset (class folders) can be imported without one.")
    top = root
    subdirs = [d for d in top.iterdir() if d.is_dir()]
    while len(subdirs) == 1 and not any(f.is_file() for f in top.iterdir()) and \
            subdirs[0].name.lower() not in {"train", "val", "valid", "test"}:
        top = subdirs[0]
        subdirs = [d for d in top.iterdir() if d.is_dir()]
    split_names = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "val"}
    layout = {}
    if any(d.name.lower() in split_names for d in subdirs):
        for d in subdirs:
            if d.name.lower() in split_names:
                for c in d.iterdir():
                    if c.is_dir():
                        layout.setdefault(split_names[d.name.lower()], []).append(c)
    else:
        layout["train"] = subdirs
    classes = parse_classes(sorted({c.name for cs in layout.values() for c in cs}))
    if not classes:
        raise gr.Error("The zip has neither a data.yaml (detect, segment, obb, pose) nor class folders (classify).")
    ds = create_dataset(name, "classify", classes)
    n_img, taken = {}, set()
    with lock(ds.name):
        for split, cls_dirs in layout.items():
            for c in cls_dirs:
                cls = parse_classes([c.name])[0]
                for img in sorted(c.rglob("*")):
                    if img.is_file() and img.suffix.lower() in READ_EXTS and \
                            store_image(img, ds.image_dir(split, cls), taken):
                        n_img[split] = n_img.get(split, 0) + 1
        if not n_img.get("val"):
            split_dataset(ds, 0.2, 0)
        ds.save()
    report = f"Imported class folders as {ds.name} (classify, {len(classes)} classes): " + \
        ", ".join(f"{s} {n}" for s, n in n_img.items()) + " images"
    return ds, report + " | " + check(ds)


# ---- drawing labels into images (review) ----

def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:   # Pillow < 10.1
        return ImageFont.load_default()


def draw(ds: Dataset, rec: Rec, max_side: int = 1024, objects: list[dict] | None = None,
         numbers: bool = False) -> Image.Image:
    """The image (at most max_side) with its labels drawn in: boxes, outlines (filled lightly), keypoints, and the
    class name with the confidence. numbers: the label row number in front of the name (to match the table)."""
    with Image.open(rec.path) as im:
        img = im.convert("RGB")
    w, h = img.size
    if objects is None:
        objects = read_objects(ds, rec, (w, h))
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    side = max(img.size)
    lw = max(1, round(side / 300))
    font = _font(max(10, round(side / 45)))
    if ds.classify:
        d = ImageDraw.Draw(img)
        text = f"{ds.classes[objects[0]['cls']]}" if objects else UNLABELED
        if objects and objects[0].get("conf") is not None:
            text += f" {objects[0]['conf']:.2f}"
        bb = d.textbbox((0, 0), text, font=font)
        d.rectangle([0, 0, bb[2] + 8, bb[3] + 6], fill=PALETTE[objects[0]["cls"] % 20] if objects else (60, 60, 60))
        d.text((4, 2), text, fill=(255, 255, 255), font=font)
        return img
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for o in objects:
        if o.get("polygon"):
            color = PALETTE[o["cls"] % 20]
            od.polygon([(x * scale, y * scale) for x, y in o["polygon"]], fill=color + (70,))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(img)
    for i, o in enumerate(objects):
        color = PALETTE[o["cls"] % 20]
        if o.get("polygon"):
            pts = [(x * scale, y * scale) for x, y in o["polygon"]]
            d.line(pts + [pts[0]], fill=color, width=lw)
        if o.get("box") and (ds.task != "segment" or not o.get("polygon")) and ds.task != "obb":
            x1, y1, x2, y2 = (v * scale for v in o["box"])
            d.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        for x, y, v in o.get("kpts") or []:
            if v and v > 0:
                r = max(2, lw + 1)
                d.ellipse([x * scale - r, y * scale - r, x * scale + r, y * scale + r], fill=color)
        if o.get("box"):
            name = ds.classes[o["cls"]] if 0 <= o["cls"] < len(ds.classes) else f"class {o['cls']}"
            text = (f"{i + 1} " if numbers else "") + name + (f" {o['conf']:.2f}" if o.get("conf") is not None else "")
            x1, y1 = o["box"][0] * scale, o["box"][1] * scale
            bb = d.textbbox((x1, y1), text, font=font)
            ty = y1 - (bb[3] - bb[1]) - 4 if y1 - (bb[3] - bb[1]) - 4 > 0 else y1
            bb = d.textbbox((x1, ty), text, font=font)
            d.rectangle([bb[0] - 2, bb[1] - 2, bb[2] + 2, bb[3] + 2], fill=color)
            luma = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            d.text((x1, ty), text, fill=(0, 0, 0) if luma > 150 else (255, 255, 255), font=font)
    return img


def thumbnail(ds: Dataset, rec: Rec, max_side: int = 320) -> str:
    """A drawn review image in a cache folder in the temp dir (keyed by the files' times and the classes)."""
    label_m = rec.label.stat().st_mtime_ns if rec.label is not None and rec.label.is_file() else 0
    conf = json.dumps(ds.confs.get(rec.stem))
    key = f"{rec.path}|{rec.path.stat().st_mtime_ns}|{label_m}|{max_side}|{ds.classes}|{conf}|{rec.cls}"
    folder = Path(tempfile.gettempdir()) / "vision-lab-thumbs"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{hashlib.sha1(key.encode()).hexdigest()}.jpg"
    if not out.is_file():
        tmp = out.with_name(out.stem + f".{threading.get_ident()}.tmp.jpg")
        draw(ds, rec, max_side).save(tmp, quality=85)
        os.replace(tmp, out)
    return str(out)


def min_conf(ds: Dataset, rec: Rec) -> float | None:
    """The lowest auto-label confidence of an image (None if it has none)."""
    c = ds.confs.get(rec.stem)
    if isinstance(c, (int, float)):
        return float(c)
    vals = [v for v in c or [] if v is not None] if isinstance(c, list) else []
    return min(vals) if vals else None


# ---- training runs ----

def run_info(folder: Path) -> dict | None:
    """What a run folder holds: task, dataset, classes, weights, date (None if it is not a training run)."""
    import yaml

    if not folder.is_dir():
        return None
    args, lab = {}, {}
    if (folder / "args.yaml").is_file():
        try:
            args = yaml.safe_load((folder / "args.yaml").read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            args = {}
    if (folder / "lab_run.json").is_file():
        try:
            lab = json.loads((folder / "lab_run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            lab = {}
    if not args and not lab:
        return None
    best, last = folder / "weights" / "best.pt", folder / "weights" / "last.pt"
    when = next((p.stat().st_mtime for p in (best, last, folder) if p.exists()), 0)
    return {"name": folder.name, "dir": str(folder), "task": lab.get("task") or args.get("task") or "detect",
            "dataset": lab.get("dataset", ""), "classes": lab.get("classes") or [], "base": lab.get("base") or
            args.get("model", ""), "imgsz": int(args.get("imgsz") or 640), "status": lab.get("status", ""),
            "best": str(best) if best.is_file() else "", "last": str(last) if last.is_file() else "",
            "date": datetime.fromtimestamp(when), "metrics": lab.get("metrics") or {}}


def list_runs(with_weights: bool = True) -> list[dict]:
    """The training runs in the data folder, newest first (with_weights: only those with best.pt or last.pt)."""
    out = [i for d in runs_dir().iterdir() if (i := run_info(d))]
    if with_weights:
        out = [i for i in out if i["best"] or i["last"]]
    return sorted(out, key=lambda i: i["date"], reverse=True)


def run_label(info: dict) -> str:
    return f"{info['name']} · {info['task']} · {info['date']:%Y-%m-%d %H:%M}"


def run_choices(task: str | None = None) -> list[tuple[str, str]]:
    """(label, run name) of the runs that have weights (of one task if given)."""
    return [(run_label(i), i["name"]) for i in list_runs() if task in (None, "", i["task"])]


def trained_weights(task: str | None = None) -> list[tuple[str, str]]:
    """(label, path of best.pt) of every run that has a best.pt, newest first: for the YOLO26 and Dataset tabs."""
    return [(run_label(i), i["best"]) for i in list_runs() if i["best"] and task in (None, "", i["task"])]


def get_run(name: str | None) -> dict:
    """The run of this name (a gr.Error if there is none)."""
    if not name or not NAME_RE.fullmatch(str(name)):
        raise gr.Error("Pick a training run first.")
    info = run_info(runs_dir() / name)
    if info is None:
        raise gr.Error(f"There is no training run named {name!r} in {runs_dir()}.")
    return info


def weights_info(path: str | None) -> dict:
    """The run that a trained weights file belongs to. Only files inside the runs folder are accepted (so an API
    caller cannot load any file on the machine). A gr.Error otherwise."""
    if not path:
        raise gr.Error("Pick trained weights first.")
    p = Path(path).resolve()
    root = runs_dir().resolve()
    if root not in p.parents or p.suffix != ".pt" or not p.is_file():
        raise gr.Error(f"{path!r} is not a weights file of a training run in {root}.")
    run_dir = p.parent.parent if p.parent.name == "weights" else p.parent
    info = run_info(run_dir) or {"name": run_dir.name, "task": "", "classes": [], "date": datetime.now()}
    return {**info, "weights": str(p)}
