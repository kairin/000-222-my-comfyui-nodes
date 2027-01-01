"""Apache-2.0 ComfyUI V3 node stub for `google/GNM@aa3c115` (`google/gnm-v4`).

Fails closed with actionable installation instructions when Google GNM is not
installed locally. Never triggers silent external downloads and never uses
GPL-3.0 third-party wrappers.
"""

from __future__ import annotations

import importlib.util
import json
import math
from typing import Any

from comfy_api.latest import io

GNM_DEFAULT_MODEL = "google/gnm-v4"
GNM_DEFAULT_SOURCE = "https://github.com/google/GNM@aa3c115"
GNM_LICENSE = "Apache-2.0"

DEFAULT_GNM_COMPAT: dict[str, Any] = {
    "source": GNM_DEFAULT_SOURCE,
    "model": GNM_DEFAULT_MODEL,
    "node": "GNMReconstruct",
    "package": "node_library/geometry/spark_gnm_reconstruct",
    "license": GNM_LICENSE,
    "verified": False,
}


def _safe_find_spec(module_name: str) -> bool:
    """Return True if *module_name* is discoverable without importing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def parse_roi(roi_text: str) -> list[float] | None:
    """Parse optional JSON `[x0, y0, x1, y1]` ROI coordinates."""
    if roi_text is None:
        return None
    if not isinstance(roi_text, str):
        raise TypeError("roi must be a JSON string or empty")
    stripped = roi_text.strip()
    if not stripped:
        return None
    try:
        data: Any = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"roi must be valid JSON [x0, y0, x1, y1]: {exc}") from exc
    if not isinstance(data, list) or len(data) != 4:
        raise ValueError("roi JSON must be a 4-element list [x0, y0, x1, y1]")
    coords: list[float] = []
    for item in data:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError("roi entries must be finite numbers")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError("roi entries must be finite numbers")
        coords.append(val)
    x0, y0, x1, y1 = coords
    if x1 <= x0 or y1 <= y0:
        raise ValueError("roi requires x1 > x0 and y1 > y0")
    return coords


class GNMReconstruct(io.ComfyNode):
    """Schema-parity ComfyUI V3 node for paired GNM reconstruction experiments."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GNMReconstruct",
            display_name="GNM Reconstruct (Apache-2.0)",
            category="Spark/Geometry/GNM",
            inputs=[
                io.Image.Input("image"),
                io.String.Input("model_name", default=GNM_DEFAULT_MODEL),
                io.String.Input("source", default=GNM_DEFAULT_SOURCE),
                io.Int.Input("seed", default=42),
                io.Int.Input("iterations", default=80, min=1, max=1000),
                io.Float.Input("camera_fov", default=45.0, min=10.0, max=120.0),
                io.String.Input("roi", default="", optional=True),
            ],
            outputs=[
                io.Image.Output(display_name="rendered_image"),
                io.String.Output(display_name="metadata_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image,
        model_name: str = GNM_DEFAULT_MODEL,
        source: str = GNM_DEFAULT_SOURCE,
        seed: int = 42,
        iterations: int = 80,
        camera_fov: float = 45.0,
        roi: str = "",
    ):
        parsed_roi = parse_roi(roi)
        if not _safe_find_spec("gnm"):
            raise RuntimeError(
                f"GNMReconstruct requires opt-in Apache-2.0 Google GNM ({source}, "
                f"model {model_name}, license {GNM_LICENSE}). Install Google GNM "
                "explicitly and stage local weights before running this node; "
                "silent external downloads are disabled."
            )
        metadata = {
            "source": source,
            "model_name": model_name,
            "license": GNM_LICENSE,
            "seed": int(seed),
            "iterations": int(iterations),
            "camera_fov": float(camera_fov),
            "roi": parsed_roi,
        }
        raise RuntimeError(
            "Google GNM is importable, but verified local weight loading and "
            "reconstruction execution are not yet enabled for GNMReconstruct. "
            f"Requested config: {json.dumps(metadata, sort_keys=True)}"
        )
