"""Export review-only subject geometry and depth previews. No source photos."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

MODELS = {
    "mono": "DA3 Mono-Large",
    "nested": "DA3 Nested Giant-Large 1.1",
    "apple-l": "Depth Pro 2 L",
    "apple-h": "Depth Pro 2 H",
    "v2": "Depth Anything V2 ViT-L",
}


def scale_box(box, grid, source):
    """Outward rounding, with exclusive right and bottom edges."""
    return [
        (math.floor if i < 2 else math.ceil)(v * source[i % 2] / grid[i % 2])
        for i, v in enumerate(box)
    ]


def plane(path):
    with Image.open(path) as im:
        im.load()
        a = np.asarray(im)
        if im.mode == "RGB":
            if not np.array_equal(a[:, :, 0], a[:, :, 1]) or not np.array_equal(
                a[:, :, 0], a[:, :, 2]
            ):
                raise ValueError("Expected a grayscale map")
            a = a[:, :, 0]
        elif im.mode != "L":
            raise ValueError("Expected an 8-bit preview")
        return Image.fromarray(a.copy())


def export_frame(source, depths, masks, dest):
    """Export a single immutable entry. Caller owns the new destination."""
    if set(depths) != set(MODELS):
        raise ValueError("All five depth branches are required")
    source = Path(source)
    with Image.open(source) as im:
        size = im.size
        if im.getexif().get(274, 1) in (5, 6, 7, 8):
            size = size[::-1]
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    maps = {k: plane(depths[k]) for k in MODELS}
    grid = maps["mono"].size
    if (
        max(
            abs(size[0] * grid[1] / size[1] - grid[0]),
            abs(size[1] * grid[0] / size[0] - grid[1]),
        )
        > 4
    ):
        raise ValueError("Unexpected aspect ratio")
    dest.mkdir()
    for k, im in maps.items():
        im.save(dest / f"{k}.png")
    rows = []
    for j, path in enumerate(masks, 1):
        mask = plane(path)
        if mask.size != grid:
            raise ValueError("Mask grid mismatch")
        binary = mask.point(lambda x: 255 if x >= 128 else 0)
        box = binary.getbbox()
        if not box:
            continue
        filename = f"mask-{j:02d}.png"
        mask.save(dest / filename)
        core = np.asarray(binary.filter(ImageFilter.MinFilter(5))) > 0
        area = int(np.count_nonzero(np.asarray(binary)))
        enough = int(core.sum()) >= 64
        scores = {
            k: float(np.median(np.asarray(d.resize(grid))[core])) if enough else None
            for k, d in maps.items()
        }
        rows.append(
            {
                "id": j,
                "mask": filename,
                "xyxy": scale_box(box, grid, size),
                "grid_xyxy": list(box),
                "area_px": area,
                "area_fraction": area / (grid[0] * grid[1]),
                "depth": scores,
                "eligible": enough and area >= grid[0] * grid[1] * 0.003,
            }
        )
    usable = [r for r in rows if r["eligible"]]
    leaders = {}
    for k in MODELS:
        ranked = sorted(usable, key=lambda r: r["depth"][k], reverse=True)
        leaders[k] = [r["id"] for r in ranked if r["depth"][k] == ranked[0]["depth"][k]]
    largest = max(usable, key=lambda r: r["area_px"])["id"] if usable else None
    reason = "no usable mask"
    if len(masks) >= 16:
        reason = "detection cap"
    elif len(usable) == 1 and len(rows) == 1:
        reason = "single candidate"
    elif usable:
        if not all(top == [largest] for top in leaders.values()):
            reason = "rank conflict or tie"
        elif len(usable) > 1 and any(
            max([r["depth"][k] for r in usable])
            - sorted([r["depth"][k] for r in usable])[-2]
            < 10
            for k in MODELS
        ):
            reason = "narrow depth margin"
        elif len(usable) != len(rows):
            reason = "small candidate"
        else:
            reason = "depth and area agree"
    entry = {
        "source": source.name,
        "sha256": digest,
        "source_size": list(size),
        "grid": list(grid),
        "map_sizes": {k: list(d.size) for k, d in maps.items()},
        "boxes": rows,
        "largest": largest,
        "nearest": leaders,
        "reason": reason,
        "proposed": largest
        if reason in ("single candidate", "depth and area agree")
        else None,
    }
    (dest / "boxes.json").write_text(
        json.dumps(entry, indent=2, allow_nan=False) + "\n"
    )
    return entry
