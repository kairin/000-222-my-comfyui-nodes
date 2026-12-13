"""Serialize finite JSON and typed numeric runtime values without retaining Python objects."""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
from typing import Any
from zipfile import ZIP_STORED, ZipFile

RAW_TYPES = frozenset({
    "POSE_KEYPOINT", "MHR_POSE_DATA", "DA3_GEOMETRY", "DEPTHPRO2_DEPTH",
    "EXTRINSICS", "INTRINSICS", "BOUNDING_BOX", "LOAD3D_CAMERA", "JSON",
    "STRING", "TEXT", "INT", "FLOAT", "BOOLEAN", "LATENT", "CONDITIONING",
    "FILE3D", "MESH", "DA3_POINT_CLOUD",
})


@dataclass
class EncodedArtifact:
    suffix: str
    data: bytes
    content_type: str


def _snapshot(value: Any, arrays: dict, seen: frozenset[int] = frozenset(), depth: int = 0):
    if depth > 32:
        return {"omitted": "nested runtime object"}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"nonfinite": "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"}
    if id(value) in seen:
        return {"omitted": "cyclic runtime object"}
    next_seen = seen | {id(value)}
    if isinstance(value, dict):
        return {str(key): _snapshot(item, arrays, next_seen, depth + 1) for key, item in value.items() if type(key) in (str, int)}
    if isinstance(value, (list, tuple)):
        return [_snapshot(item, arrays, next_seen, depth + 1) for item in value]

    import numpy as np
    if isinstance(value, np.generic):
        return _snapshot(value.item(), arrays, next_seen, depth + 1)
    if isinstance(value, np.ndarray):
        data = value
        dtype = str(data.dtype)
    else:
        import torch
        if not torch.is_tensor(value) or value.is_sparse or value.is_quantized:
            return {"omitted": type(value).__name__}
        tensor = value.detach().cpu().contiguous()
        dtype = str(tensor.dtype)
        if tensor.dtype == torch.bfloat16:
            # Preserve the exact bfloat16 bit patterns without relying on a NumPy extension dtype.
            data = tensor.view(torch.uint16).numpy()
        else:
            try:
                data = tensor.numpy()
            except TypeError:
                return {"omitted": f"unsupported tensor dtype {dtype}"}
    if data.dtype.hasobject:
        return {"omitted": "object array"}
    key = f"array_{len(arrays):04}"
    arrays[key] = data
    return {"array": f"{key}.npy", "dtype": dtype, "shape": list(data.shape)}


def encode_artifact(value: Any, output_type: str) -> EncodedArtifact | None:
    if output_type.startswith("FILE_3D") and type(value).__name__ == "File3D" and type(value).__module__.endswith("geometry_types"):
        if value.is_disk_backed:
            # Returning a file path here could read arbitrary files. The caller
            # recognizes existing, safely resolved outputs separately.
            return None
        formats = {"glb", "gltf", "obj", "ply", "bvh", "stl", "fbx", "usdz", "splat", "spz", "ksplat"}
        suffix = value.format.lower()
        source = getattr(value, "_source", None)
        if suffix in formats and isinstance(source, io.BytesIO):
            return EncodedArtifact("." + suffix, source.getvalue(), "application/octet-stream")
        return None
    if output_type not in RAW_TYPES:
        return None
    arrays: dict = {}
    document = _snapshot(value, arrays)
    if isinstance(document, dict) and set(document) == {"omitted"}:
        return None
    metadata = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if not arrays:
        return EncodedArtifact(".json", metadata, "application/json")
    import numpy as np
    archive = io.BytesIO()
    with ZipFile(archive, "w", compression=ZIP_STORED, allowZip64=True) as handle:
        handle.writestr("metadata.json", metadata)
        for key, data in arrays.items():
            with handle.open(f"{key}.npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, data, allow_pickle=False)
    return EncodedArtifact(".zip", archive.getvalue(), "application/zip")


def existing_artifact(value: Any, output_root: Path) -> Path | None:
    """Recognize an existing generated document/model inside the Comfy output root."""
    if type(value).__name__ == "File3D" and type(value).__module__.endswith("geometry_types") and value.is_disk_backed:
        value = value.get_source()
    if type(value) is not str or len(value) > 4096 or "\n" in value or "\0" in value:
        return None
    pathname = Path(value)
    if pathname.suffix.lower() not in {".ply", ".glb", ".gltf", ".obj", ".bvh", ".stl", ".splat", ".json", ".npz", ".npy"}:
        return None
    root = output_root.resolve()
    resolved = (root / pathname).resolve()
    return resolved if root in resolved.parents and resolved.is_file() else None
