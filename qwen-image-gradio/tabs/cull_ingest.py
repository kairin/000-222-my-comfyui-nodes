"""Photo culling, step 1: the photos in (uploads or a local folder), opened once each, with their EXIF.

Not a tab (no TAB_ID). Used by tabs/photo_cull.py.

- HEIC/HEIF photos open through pi-heif (decode only) or pillow-heif, whichever is installed; without either they are
  skipped and named in the result line.
- `open_photo(path)`: one decode per file (JPEGs at reduced size), upright (EXIF rotation applied): a working copy
  (long edge 1024, for the face and eye checks) and a proxy (long edge 512, for the models, the gallery and the
  sharpness numbers), plus the capture time and camera settings from EXIF.
- A local folder can be read only where the app is not public (not on a Space): see `folder_allowed`.
"""
import math
import os
from datetime import datetime

import gradio as gr
from PIL import Image, ImageOps

from tabs.common import path_of

HEIF = ""   # the HEIC/HEIF opener in use ("pi-heif" / "pillow-heif"), or "" if none is installed
for _module, _name in (("pi_heif", "pi-heif"), ("pillow_heif", "pillow-heif")):
    try:
        __import__(_module).register_heif_opener()
        HEIF = _name
        break
    except Exception:  # noqa: BLE001 - not installed, or a build without the opener: HEIC files are skipped
        continue

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".tif", ".tiff", ".bmp")
MAX_PHOTOS = int(os.environ.get("LAB_CULL_MAX_PHOTOS", "200"))   # photos per run; the env var may raise it
WORK_EDGE = 1024     # the working copy: faces and eyes are read here
PROXY_EDGE = 512     # the proxy: models, gallery, whole-frame sharpness, exposure, contrast
PROXY_QUALITY = 88

# EXIF tags (Pillow numbers): IFD0 DateTime; Exif IFD DateTimeOriginal/Digitized, sub-seconds, camera settings.
_EXIF_IFD = 0x8769
_DATETIME, _DT_ORIGINAL, _DT_DIGITIZED = 306, 36867, 36868
_SUBSEC_ORIGINAL, _SUBSEC_DIGITIZED = 37521, 37522
_ISO, _FOCAL, _FNUMBER, _EXPOSURE = 34855, 37386, 33437, 33434


def folder_allowed() -> bool:
    """A local folder path is offered only where the app is not public: not on a Hugging Face Space (SPACE_ID) and
    not with HOSTED=1. On a Space a folder box would read the server's disk; uploads are the only input there."""
    return not os.environ.get("SPACE_ID") and os.environ.get("HOSTED") != "1"


def list_folder(folder: str) -> list[str]:
    """The image files directly in a folder (not its subfolders), by name."""
    path = os.path.expanduser((folder or "").strip())
    if not os.path.isdir(path):
        raise gr.Error(f"Not a folder: {folder}")
    return sorted(os.path.join(path, n) for n in os.listdir(path)
                  if n.lower().endswith(EXTENSIONS) and os.path.isfile(os.path.join(path, n)))


def collect(files, folder: str = "", max_photos: int = MAX_PHOTOS) -> tuple[list[str], str]:
    """The photo paths to cull and where they came from ("upload" or "folder"). Uploads win over a folder."""
    paths = [p for p in (path_of(f) for f in (files or [])) if p]
    source = "upload"
    if not paths and (folder or "").strip():
        if not folder_allowed():
            raise gr.Error("A folder path cannot be read here (a public app); upload the photos instead.")
        paths, source = list_folder(folder), "folder"
        if not paths:
            raise gr.Error(f"No photos in {folder} ({', '.join(EXTENSIONS)}).")
    if not paths:
        raise gr.Error("Add photos first" + (" (or a folder path)." if folder_allowed() else "."))
    if len(paths) > max_photos:
        raise gr.Error(f"At most {max_photos} photos at a time ({len(paths)} were given). The app's "
                       "LAB_CULL_MAX_PHOTOS environment variable can raise the limit.")
    return paths, source


def _number(value) -> float | None:
    """An EXIF number (int, IFDRational, a (num, den) pair or a one-item tuple) as a float."""
    try:
        if isinstance(value, (tuple, list)):
            if len(value) == 2 and all(isinstance(v, int) for v in value) and value[1]:
                return value[0] / value[1]
            value = value[0]
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError, ZeroDivisionError, IndexError):
        return None


def _time(text, subsec) -> datetime | None:
    """EXIF "YYYY:MM:DD HH:MM:SS" (+ sub-seconds) as a datetime; None if it is missing or not a date."""
    if not text:
        return None
    try:
        stamp = datetime.strptime(str(text).strip("\x00 ").strip()[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    digits = "".join(c for c in str(subsec or "") if c.isdigit())
    return stamp.replace(microsecond=int(digits.ljust(6, "0")[:6])) if digits else stamp


def read_exif(img: Image.Image) -> dict:
    """Capture time and camera settings, best effort: anything missing is None."""
    out = {"timestamp": None, "iso": None, "focal": None, "aperture": None, "shutter": None}
    try:
        exif = img.getexif()
        ifd = exif.get_ifd(_EXIF_IFD)
    except Exception:  # noqa: BLE001 - a broken EXIF block: no EXIF
        return out
    out["timestamp"] = (_time(ifd.get(_DT_ORIGINAL), ifd.get(_SUBSEC_ORIGINAL))
                        or _time(ifd.get(_DT_DIGITIZED), ifd.get(_SUBSEC_DIGITIZED))
                        or _time(exif.get(_DATETIME), None))
    iso = _number(ifd.get(_ISO))
    out["iso"] = int(iso) if iso else None
    out["focal"] = _number(ifd.get(_FOCAL))
    out["aperture"] = _number(ifd.get(_FNUMBER))
    exposure = _number(ifd.get(_EXPOSURE))
    if exposure:
        out["shutter"] = f"1/{round(1 / exposure)}" if exposure < 1 else f"{exposure:g}"
    return out


def _present(value) -> bool:
    """Not None, not NaN (a table turns a missing number into NaN), not empty."""
    if value is None or value == "":
        return False
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def exif_line(row) -> str:
    """ISO, focal length, aperture and shutter, as one short line ("no EXIF" if none)."""
    bits = []
    if _present(row.get("iso")):
        bits.append(f"ISO {int(row['iso'])}")
    if _present(row.get("focal")):
        bits.append(f"{float(row['focal']):.0f} mm")
    if _present(row.get("aperture")):
        bits.append(f"f/{float(row['aperture']):.1f}")
    if _present(row.get("shutter")):
        bits.append(f"{row['shutter']} s")
    return " · ".join(bits) or "no EXIF"


def open_upright(path: str, long_edge: int | None = None) -> Image.Image:
    """A photo, upright and RGB; with long_edge, at most that size (JPEGs are decoded at reduced size)."""
    with Image.open(path) as img:
        if long_edge:
            w, h = img.size
            s = min(1.0, long_edge / max(w, h))
            img.draft("RGB", (max(1, math.ceil(w * s)), max(1, math.ceil(h * s))))
        out = ImageOps.exif_transpose(img).convert("RGB")
    if long_edge and max(out.size) > long_edge:
        out.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
    return out


def open_photo(path: str) -> tuple[Image.Image, Image.Image, dict, tuple[int, int]]:
    """One decode of a photo file.

    Returns:
        (work, proxy, exif, size): the upright working copy (long edge WORK_EDGE at most), the proxy (PROXY_EDGE), the
        EXIF fields of read_exif, and the upright size of the original in pixels.
    """
    with Image.open(path) as img:
        exif = read_exif(img)
        w, h = img.size
        try:
            orientation = img.getexif().get(0x0112, 1)
        except Exception:  # noqa: BLE001 - a broken EXIF block: upright as stored
            orientation = 1
        s = min(1.0, WORK_EDGE / max(w, h))
        img.draft("RGB", (max(1, math.ceil(w * s)), max(1, math.ceil(h * s))))   # JPEG: decode at 1/2, 1/4, 1/8
        work = ImageOps.exif_transpose(img).convert("RGB")
    if orientation in (5, 6, 7, 8):
        w, h = h, w
    if max(work.size) > WORK_EDGE:
        work.thumbnail((WORK_EDGE, WORK_EDGE), Image.Resampling.LANCZOS)
    proxy = work.copy()
    proxy.thumbnail((PROXY_EDGE, PROXY_EDGE), Image.Resampling.LANCZOS)
    return work, proxy, exif, (w, h)


def file_time(path: str) -> datetime | None:
    """The file's modification time (used for a folder's photos that carry no EXIF time; uploads have none)."""
    try:
        return datetime.fromtimestamp(os.path.getmtime(path))
    except OSError:
        return None


def unique_names(paths: list[str]) -> list[str]:
    """File names, made unique: a repeated name gets "_2", "_3" ... before its extension."""
    seen: dict[str, int] = {}
    out = []
    for p in paths:
        name = os.path.basename(p)
        n = seen.get(name.lower(), 0) + 1
        seen[name.lower()] = n
        if n > 1:
            stem, ext = os.path.splitext(name)
            name = f"{stem}_{n}{ext}"
        out.append(name)
    return out
