"""Measure changed pixels, outside-mask area, overlap, and item areas."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.int16)


def _load_mask(path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.uint8)
    if arr.shape != expected_shape:
        raise ValueError(
            f"Mask size mismatch for {path}: {arr.shape} != {expected_shape}"
        )
    return arr > 127


def _dilate_mask(mask: np.ndarray, grow: int) -> np.ndarray:
    if grow <= 0 or not np.any(mask):
        return mask
    pil_mask = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    grown = pil_mask.filter(ImageFilter.MaxFilter(size=2 * grow + 1))
    return np.asarray(grown, dtype=np.uint8) > 127


def measure_images(
    before_path: Path,
    after_path: Path,
    mask_paths: list[Path],
    painted_path: Path | None = None,
    item_specs: list[str] | None = None,
    grow: int = 16,
    threshold: int = 10,
) -> dict[str, Any]:
    before = _load_rgb(before_path)
    after = _load_rgb(after_path)
    if before.shape != after.shape:
        raise ValueError(
            f"Image size mismatch: {before.shape[:2]} != {after.shape[:2]}"
        )

    hw = before.shape[:2]
    changed = np.any(np.abs(before - after) > threshold, axis=-1)
    changed_px = int(np.count_nonzero(changed))

    union_mask = np.zeros(hw, dtype=bool)
    for mp in mask_paths:
        union_mask |= _load_mask(mp, hw)

    grown_mask = _dilate_mask(union_mask, grow)
    changed_outside_px = int(np.count_nonzero(changed & ~grown_mask))
    changed_outside_pct = (
        round((changed_outside_px / changed_px) * 100.0, 4) if changed_px > 0 else 0.0
    )

    result: dict[str, Any] = {
        "changed_px": changed_px,
        "changed_outside_px": changed_outside_px,
        "changed_outside_pct": changed_outside_pct,
    }

    if painted_path is not None:
        painted_mask = _load_mask(painted_path, hw)
        inter = int(np.count_nonzero(union_mask & painted_mask))
        uni = int(np.count_nonzero(union_mask | painted_mask))
        result["overlap"] = round((inter / uni) if uni > 0 else 0.0, 6)

    if item_specs:
        items: list[dict[str, Any]] = []
        for spec in item_specs:
            if "=" not in spec or "," not in spec.split("=", 1)[1]:
                raise ValueError(
                    f"Invalid --item format (expected NAME=BEFORE,AFTER): {spec}"
                )
            name, pair = spec.split("=", 1)
            b_str, a_str = pair.split(",", 1)
            b_mask = _load_mask(Path(b_str), hw)
            a_mask = _load_mask(Path(a_str), hw)
            items.append(
                {
                    "name": name,
                    "before_px": int(np.count_nonzero(b_mask)),
                    "after_px": int(np.count_nonzero(a_mask)),
                }
            )
        result["items"] = items

    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Measure image changes and mask overlaps.")
    p.add_argument("--before", required=True, help="Before image path")
    p.add_argument("--after", required=True, help="After image path")
    p.add_argument(
        "--mask", action="append", default=[], help="Edit mask image path(s)"
    )
    p.add_argument("--painted", help="Painted mask image path for IoU overlap")
    p.add_argument(
        "--item",
        action="append",
        default=[],
        help="Item masks NAME=BEFORE_MASK,AFTER_MASK",
    )
    p.add_argument("--grow", type=int, default=16, help="Mask grow radius in pixels")
    p.add_argument(
        "--threshold", type=int, default=10, help="Per-channel difference threshold"
    )
    p.add_argument("--records", help="Optional JSONL records file")
    p.add_argument("--case", help="Scenario ID when --records is given")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.records and not args.case:
        print("--case is required when --records is specified", file=sys.stderr)
        return 2

    try:
        res = measure_images(
            before_path=Path(args.before),
            after_path=Path(args.after),
            mask_paths=[Path(m) for m in args.mask],
            painted_path=Path(args.painted) if args.painted else None,
            item_specs=args.item,
            grow=args.grow,
            threshold=args.threshold,
        )
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(json.dumps(res))

    if args.records:
        rec_path = Path(args.records)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"check": "measure", "case": args.case, **res}
        with rec_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
