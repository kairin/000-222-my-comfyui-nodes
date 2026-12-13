"""Passive trace hook for one ComfyUI workflow; see README.md before deployment."""
from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from urllib.parse import urlencode
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from .raw_artifacts import RAW_TYPES, encode_artifact, existing_artifact
except ImportError:
    from raw_artifacts import RAW_TYPES, encode_artifact, existing_artifact

try:
    from .image_provenance import remember_inputs, attach_provenance, finalize_native_provenance
except ImportError:
    try:
        from image_provenance import remember_inputs, attach_provenance, finalize_native_provenance
    except ImportError:
        remember_inputs = attach_provenance = finalize_native_provenance = None

WORKFLOW_ID = "b6341665-033d-4acd-88ce-001bab802478"
TRACE_NAME = "llama-v2-trace"
_SAFE_NAME = re.compile(r"^[a-zA-Z0-9_.-]{1,180}\.(?:png|webp|jpe?g)$", re.IGNORECASE)
_ACTIVE: contextvars.ContextVar[RunState | None] = contextvars.ContextVar("llama_v2_trace", default=None)
_LOCK = threading.RLock()
_INSTALLED = False
_ORIGINALS: dict[str, Any] = {}
_LOG = logging.getLogger(__name__)
ROW_BANDS = ((1, "Subject preflight", 535), (2, "Standing references", 1650),
             (3, "Removal comparison", 2765), (4, "Reference angles", 3880),
             (5, "Final passes", 4995), (6, "Dataset production", 6110))
ROW_NAMES = {row: f"{row:02d} - {label}" for row, label, _ in ROW_BANDS}


@dataclass
class RunState:
    prompt_id: str
    workflow_id: str
    started: float
    staging: Path
    events: list[dict[str, Any]] = field(default_factory=list)
    assets: list[dict[str, Any]] = field(default_factory=list)
    sequence: int = 0
    bytes_written: int = 0
    assets_capped: bool = False
    resolved_inputs: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    stage_dirs: set[str] = field(default_factory=set)
    step_labels: dict[str, str] = field(default_factory=dict)
    output_root: Path | None = None
    row_map: dict[str, list[int]] = field(default_factory=dict)
    node_meta: dict[str, dict[str, str]] = field(default_factory=dict)


def workflow_id_from_extra(extra_data: Any) -> str | None:
    if not isinstance(extra_data, dict):
        return None
    extra = extra_data.get("extra_pnginfo")
    if not isinstance(extra, dict):
        return None
    workflow = extra.get("workflow")
    if not isinstance(workflow, dict):
        return None
    value = workflow.get("id")
    return value if isinstance(value, str) else None


def _root() -> Path:
    configured = os.environ.get("COMFY_V2_TRACE_DIR")
    if configured:
        path = Path(configured)
    else:
        import folder_paths
        path = Path(folder_paths.get_output_directory()) / TRACE_NAME
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        path.chmod(0o700)
    except OSError:
        pass
    return path


def _write_json_atomic(path: Path, value: Any) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".trace-", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try: os.unlink(temporary)
        except OSError: pass
        raise


def _prompt_values(input_data: dict, node_type: str) -> list[dict[str, str]]:
    lowered_type = node_type.casefold()
    found = []
    prompt_keys = {"prompt", "positive", "negative", "positive_prompt", "negative_prompt",
                   "generation_prompt", "first_prompt", "prompt_enhancer", "instructions"}
    for key, raw in input_data.items():
        lk = str(key).casefold()
        if lk not in prompt_keys and not (lk == "text" and any(t in lowered_type for t in ("textencode", "prompt", "krea", "clip"))):
            continue
        values = raw if isinstance(raw, (list, tuple)) else [raw]
        for value in values:
            if isinstance(value, str):
                found.append({"field": str(key), "text": value})
    return found


def _input_text(value: Any, key: str) -> str | None:
    if isinstance(value, str): return value
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, str): return item
    return None


def _has_nonempty_image(value: Any) -> bool:
    if value is None: return False
    try:
        if hasattr(value, "numel"): return int(value.numel()) > 0
        if hasattr(value, "size") and not isinstance(value, (list, tuple, str, bytes)):
            size = value.size
            if callable(size): size = size()
            return int(size) > 0
        if isinstance(value, (list, tuple)): return any(_has_nonempty_image(item) for item in value)
        return bool(value)
    except Exception:
        return False


def _llama_capture(inputs: dict, output_data: Any) -> dict[str, Any] | None:
    benchmark_model = _input_text(inputs.get("benchmark_model"), "benchmark_model")
    if benchmark_model == "Skip": return None
    instructions = _input_text(inputs.get("instructions"), "instructions")
    response = timing = None
    if isinstance(output_data, (list, tuple)):
        response = _input_text(output_data[0], "response") if output_data else None
        timing = _input_text(output_data[1], "timing") if len(output_data) > 1 else None
    return {"model": benchmark_model if benchmark_model is not None else _input_text(inputs.get("model"), "model"),
            "system": instructions if instructions and instructions.strip() else None,
            "user": _input_text(inputs.get("prompt"), "prompt"),
            "image_attached": _has_nonempty_image(inputs.get("image")),
            "response": response, "timing": timing}


def _node_title(run: RunState, node_id: str, prompt: dict, process_root_id: str | None = None) -> str:
    for candidate in (node_id, process_root_id):
        meta = prompt.get(str(candidate), {}).get("_meta", {}) if isinstance(prompt, dict) and candidate is not None else {}
        title = meta.get("title") if isinstance(meta, dict) else None
        if isinstance(title, str): return title
    return ""


def _row_for_y(y: Any) -> int | None:
    try: y = float(y)
    except (TypeError, ValueError): return None
    for row, _label, top in ROW_BANDS:
        if top <= y < top + 845: return row
    return None


def _row_map(extra_data: Any) -> dict[str, list[int]]:
    mapping: dict[str, set[int]] = {}
    def add(node_id: Any, row: Any) -> None:
        try: row = int(row)
        except (TypeError, ValueError): return
        if 1 <= row <= 6 and node_id is not None:
            mapping.setdefault(str(node_id), set()).add(row)
    if not isinstance(extra_data, dict): return {}
    extra = extra_data.get("extra_pnginfo")
    workflow = extra.get("workflow") if isinstance(extra, dict) else None
    if not isinstance(workflow, dict): return {}
    for node in workflow.get("nodes", []):
        if not isinstance(node, dict) or node.get("id") is None: continue
        pos = node.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) > 1:
            add(node["id"], _row_for_y(pos[1]))
    configured = os.environ.get("COMFY_V2_TRACE_MANIFEST")
    manifest_path = Path(configured) if configured else Path(__file__).with_name("workbench-manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        wrapper_rows: dict[str, set[int]] = {}
        for row_data in manifest.get("rows", []):
            row = row_data.get("index")
            for field_name in ("llama", "steps"):
                for entry in row_data.get(field_name, []):
                    node_id = entry.get("id") if isinstance(entry, dict) else entry
                    if node_id is None: continue
                    text_id = str(node_id)
                    add(text_id, row)
                    # Dynamic execution IDs are hierarchical colon-separated paths.
                    parts = text_id.split(":")
                    for end_index in range(1, len(parts)):
                        add(":".join(parts[:end_index]), row)
                    if field_name == "steps":
                        try: wrapper_rows.setdefault(text_id, set()).add(int(row))
                        except (TypeError, ValueError): pass
        for old_id, wrapper_id in manifest.get("moved", {}).items():
            for row in wrapper_rows.get(str(wrapper_id), set()): add(old_id, row)
    except (OSError, ValueError, TypeError, KeyError):
        _LOG.warning("V2 trace row manifest unavailable")
    return {key: sorted(value) for key, value in mapping.items()}


def _step_labels() -> dict[str, str]:
    configured = os.environ.get("COMFY_V2_TRACE_MANIFEST")
    manifest_path = Path(configured) if configured else Path(__file__).with_name("workbench-manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {str(step["id"]): step["label"] for row in manifest.get("rows", [])
                for step in row.get("steps", []) if isinstance(step, dict) and step.get("id") is not None and isinstance(step.get("label"), str)}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def _folder_component(value: str) -> str:
    text = re.sub(r"[\\/\x00-\x1f]+", "_", value).strip(" .")
    text = re.sub(r"\s+", " ", text)[:96]
    return text if text not in ("", ".", "..") else "ComfyUI output"


def _technology(run: RunState, node_type: str, process_root_id: str, title: str = "") -> str:
    lowered = node_type.casefold().replace("_", "")
    title_lower = title.casefold()
    if "llamacppsaveimage" in lowered or "krea" in lowered: return "Krea 2"
    if "llamacpp" in lowered or "llama_cpp" in lowered: return "llama.cpp"
    if "sam3d" in lowered or "mhr" in lowered: return "SAM 3D Body"
    if "sam3_detect" in node_type.casefold() or "sam 3.1" in title_lower: return "SAM 3.1"
    if "depthpro" in lowered:
        if title_lower.endswith(" h") or " depth pro 2 h" in title_lower: return "Depth Pro 2 H"
        if title_lower.endswith(" l") or " depth pro 2 l" in title_lower: return "Depth Pro 2 L"
        return "Depth Pro 2"
    for marker, label in (("depthanything", "Depth Anything 3"), ("sam3", "SAM 3"),
                          ("florence", "Florence-2"), ("birefnet", "BiRefNet"),
                          ("rtdetr", "RT-DETRv4"), ("qwen", "Qwen Image 2.1")):
        if marker in lowered: return label
    generic = {"saveimage", "previewimage", "loadimage", "loadimageoutput", "loadimagemask", "showtext|pysssss", "showtext"}
    if lowered in generic:
        return run.step_labels.get(process_root_id) or "ComfyUI review and export"
    label = run.step_labels.get(process_root_id)
    if label:
        return label
    return node_type or "ComfyUI output"


def _stage_location(run: RunState, row: int, technology: str) -> tuple[str, Path]:
    row_folder = ROW_NAMES.get(row, "00 - Unmapped V2 outputs")
    tech_folder = _folder_component(technology)
    relative = Path(row_folder) / tech_folder / run.prompt_id
    run.stage_dirs.add(relative.as_posix())
    target = run.staging / relative
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    return relative.as_posix(), target


def _rows_for_execution(run: RunState, node_id: str, meta: dict[str, str]) -> tuple[str, list[int]]:
    root_id = str(meta.get("display_node") or meta.get("parent_node") or node_id)
    rows = set()
    for candidate in (node_id, root_id, meta.get("display_node"), meta.get("parent_node"), meta.get("real_node_id")):
        if candidate is not None: rows.update(run.row_map.get(str(candidate), []))
    return root_id, sorted(rows)

def _declared_output_info(obj: Any) -> list[tuple[str, str]]:
    cls = type(obj)
    legacy = getattr(cls, "RETURN_TYPES", None)
    if legacy:
        names = getattr(cls, "RETURN_NAMES", ())
        return [(str(kind).upper(), str(names[i]) if i < len(names) else f"output_{i}")
                for i, kind in enumerate(legacy)]
    try:
        schema = cls.define_schema()
        result = []
        for index, output in enumerate(getattr(schema, "outputs", [])):
            getter = getattr(output, "get_io_type", None)
            kind = getter() if callable(getter) else getattr(output, "io_type", None)
            name = getattr(output, "id", None) or getattr(output, "display_name", None) or f"output_{index}"
            result.append((str(kind or "").upper(), str(name)))
        return result
    except Exception:
        return []


def _output_filename(rows: list[int], process_root_id: str, node_id: str, slot: int,
                     output_type: str, item: int, sub: int, suffix: str) -> str:
    row_tag = "-".join(str(r) for r in rows) if rows else "unmapped"
    root_hash = hashlib.sha256(str(process_root_id).encode()).hexdigest()[:8]
    node_hash = hashlib.sha256(str(node_id).encode()).hexdigest()[:12]
    kind = re.sub(r"[^a-zA-Z0-9_-]+", "_", output_type.casefold())[:24] or "data"
    return f"v2-r{row_tag}-root{root_hash}-node{node_hash}-slot{slot}-item{item}-part{sub}-{kind}{suffix}"


def _write_trace_asset(run: RunState, *, node_id: str, process_root_id: str, rows: list[int],
                       node_type: str, title: str, output_type: str, output_name: str,
                       slot_index: int, item_index: int, sub_index: int, suffix: str, data: bytes,
                       kind: str = "typed_data", native_path: str | None = None) -> None:
    configured_bytes = os.environ.get("COMFY_V2_TRACE_MAX_BYTES")
    configured_assets = os.environ.get("COMFY_V2_TRACE_MAX_ASSETS")
    over_bytes = configured_bytes is not None and run.bytes_written + len(data) > int(configured_bytes)
    over_assets = configured_assets is not None and len(run.assets) >= int(configured_assets)
    if over_bytes or over_assets:
        run.assets_capped = True
        run.warnings.append("Configured per-run output cap reached; later outputs were not retained.")
        return
    technology = _technology(run, node_type, process_root_id, title)
    for row in rows or [0]:
        stage_rel, stage_dir = _stage_location(run, row, technology)
        filename = _output_filename([row], process_root_id, node_id, slot_index, output_type, item_index, sub_index, suffix)
        (stage_dir / filename).write_bytes(data)
        run.assets.append({"kind": kind, "storage": "trace", "node_id": str(node_id),
            "process_root_id": str(process_root_id), "rows": [row], "row": row,
            "technology": technology, "stage_directory": stage_rel,
            "node_type": node_type, "title": title, "output_type": output_type,
            "output_name": output_name, "slot": slot_index, "batch": item_index,
            "item": item_index, "sub_index": sub_index, "filename": filename,
            "trace_filename": filename, "staged_path": f"{stage_rel}/{filename}",
            "output_path": f"{TRACE_NAME}/{stage_rel}/{filename}",
            "source_prompt_id": run.prompt_id, **({"native_path": native_path} if native_path else {})})
    run.bytes_written += len(data) * max(1, len(rows))


def _register_event(run: RunState, event: dict[str, Any], node_type: str) -> None:
    process_root_id = str(event.get("process_root_id", event.get("node_id", "")))
    technology = _technology(run, node_type, process_root_id, event.get("title", ""))
    event["technology"] = technology
    for row in event.get("rows", []) or [0]:
        stage_rel, _ = _stage_location(run, row, technology)
        row_event = dict(event); row_event["row"] = row; row_event["stage_directory"] = stage_rel
        run.events.append(row_event)

def _to_pil(value: Any, kind: str):
    import numpy as np
    from PIL import Image
    tensor = value.detach().cpu() if hasattr(value, "detach") else value
    array = np.asarray(tensor)
    if array.ndim == 4:
        if array.shape[0] != 1:
            return [item for sample in array for item in _to_pil(sample, kind)]
        array = array[0]
    if kind == "MASK":
        if array.ndim == 3:
            return [picture for sample in array for picture in _to_pil(sample, kind)]
        array = np.squeeze(array)
        if array.ndim != 2: return []
        array = np.clip(array.astype(np.float32), 0, 1)
        return [Image.fromarray((array * 255).astype(np.uint8), mode="L")]
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3: return []
    if array.dtype != np.uint8:
        array = np.clip(array.astype(np.float32), 0, 1)
        array = (array * 255).astype(np.uint8)
    if array.shape[-1] == 1:
        return [Image.fromarray(array[..., 0], mode="L")]
    if array.shape[-1] == 3:
        return [Image.fromarray(array, mode="RGB")]
    if array.shape[-1] == 4:
        return [Image.fromarray(array, mode="RGBA")]
    return []


def _safe_image_filename(value: Any) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 240: return None
    if value in (".", "..") or "/" in value or "\\" in value or any(ord(ch) < 32 for ch in value): return None
    if Path(value).suffix.lower() not in {".png", ".webp", ".jpg", ".jpeg"}: return None
    return value


def _safe_subfolder(value: Any) -> str | None:
    if not isinstance(value, str): return None
    if value in ("", "."): return ""
    parts = value.replace("\\", "/").split("/")
    if any(part in ("", ".", "..") or len(part) > 128 or any(ord(ch) < 32 for ch in part) for part in parts):
        return None
    return "/".join(parts)


def _capture_ui_assets(run: RunState, node_id: str, process_root_id: str, rows: list[int], node_type: str,
                       title: str, output_ui: Any, output_root: Path) -> bool:
    images = output_ui.get("images", []) if isinstance(output_ui, dict) else []
    if not isinstance(images, list): return False
    captured = False
    technology = _technology(run, node_type, process_root_id, title)
    for index, descriptor in enumerate(images):
        if not isinstance(descriptor, dict): continue
        filename = _safe_image_filename(descriptor.get("filename"))
        subfolder = _safe_subfolder(descriptor.get("subfolder", ""))
        kind = descriptor.get("type")
        if filename is None or subfolder is None or kind not in {"output", "temp"}: continue
        try:
            if kind == "output":
                source_root = output_root
                source = (source_root / subfolder / filename).resolve()
                native_path = source.relative_to(output_root).as_posix() if output_root in source.parents and source.is_file() else None
            else:
                import folder_paths
                source_root = Path(folder_paths.get_temp_directory()).resolve()
                source = (source_root / subfolder / filename).resolve()
                native_path = None
            if source_root not in source.parents or not source.is_file():
                if kind == "output":
                    run.assets.append({"kind":"comfy_image", "storage":"comfy_output", "node_id":str(node_id),
                        "process_root_id":str(process_root_id), "rows":rows, "node_type":node_type, "title":title,
                        "filename":filename, "subfolder":subfolder, "image_type":"output",
                        "source_prompt_id":run.prompt_id, "warnings":["Native output archive copy unavailable."]})
                    captured = True
                else:
                    run.warnings.append("A temp preview disappeared before archival.")
                continue
            suffix = Path(filename).suffix.lower()
            data = source.read_bytes()
            for row in rows or [0]:
                stage_rel, stage_dir = _stage_location(run, row, technology)
                trace_name = _output_filename([row], process_root_id, node_id, 0, "IMAGE", index, 0, suffix)
                (stage_dir / trace_name).write_bytes(data)
                asset = {"kind":"comfy_image", "storage":"trace", "node_id":str(node_id),
                    "process_root_id":str(process_root_id), "rows":[row], "row":row, "technology":technology,
                    "stage_directory":stage_rel, "node_type":node_type, "title":title,
                    "filename":trace_name, "trace_filename":trace_name, "output_type":"IMAGE",
                    "output_name":"images", "slot":0, "batch":index, "image_index":index,
                    "image_type":"output", "staged_path":f"{stage_rel}/{trace_name}",
                    "output_path":f"{TRACE_NAME}/{stage_rel}/{trace_name}", "source_prompt_id":run.prompt_id}
                if native_path: asset["native_path"] = native_path
                run.assets.append(asset)
                run.bytes_written += len(data)
            captured = True
        except Exception as exc:
            _LOG.warning("V2 trace UI image archival skipped (%s)", type(exc).__name__)
    return captured

def _capture_tensors(run: RunState, node_id: str, process_root_id: str, rows: list[int], node_type: str,
                     title: str, output_data: Any, obj: Any, output_root: Path, ui_images_archived: bool = False) -> None:
    if run.assets_capped or not isinstance(output_data, (list, tuple)): return
    for slot, (kind, output_name) in enumerate(_declared_output_info(obj)):
        if slot >= len(output_data): continue
        if ui_images_archived and slot == 0 and kind in {"IMAGE", "MASK"}: continue
        values = output_data[slot]
        if not isinstance(values, (list, tuple)): values = [values]
        for item_index, value in enumerate(values):
            if run.assets_capped: return
            try:
                if kind in {"IMAGE", "MASK"}:
                    pictures = _to_pil(value, kind)
                    for sub_index, picture in enumerate(pictures):
                        buffer = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
                        picture.save(buffer, format="PNG", optimize=True)
                        buffer.seek(0); data = buffer.read(); buffer.close()
                        _write_trace_asset(run, node_id=node_id, process_root_id=process_root_id, rows=rows,
                            node_type=node_type, title=title, output_type=kind, output_name=output_name,
                            slot_index=slot, item_index=item_index, sub_index=sub_index, suffix=".png", data=data,
                            kind="image" if kind == "IMAGE" else "mask")
                    continue
                if kind in RAW_TYPES:
                    encoded = encode_artifact(value, kind)
                elif kind.startswith(("FILE3D", "FILE_3D")):
                    encoded = encode_artifact(value, kind if kind.startswith("FILE_3D") else "FILE_3D")
                elif kind.startswith("COMFY_MATCHTYPE_V3/") or type(value) in (str, bool, int, float, dict, list, tuple):
                    encoded = encode_artifact(value, "JSON")
                else:
                    encoded = None
                if encoded is not None:
                    _write_trace_asset(run, node_id=node_id, process_root_id=process_root_id, rows=rows,
                        node_type=node_type, title=title, output_type=kind, output_name=output_name,
                        slot_index=slot, item_index=item_index, sub_index=0, suffix=encoded.suffix, data=encoded.data)
                if isinstance(value, str):
                    generated = existing_artifact(value, output_root)
                    if generated is not None:
                        rel = generated.relative_to(output_root).as_posix()
                        data = generated.read_bytes()
                        _write_trace_asset(run, node_id=node_id, process_root_id=process_root_id, rows=rows,
                            node_type=node_type, title=title, output_type=kind, output_name=output_name,
                            slot_index=slot, item_index=item_index, sub_index=0,
                            suffix=generated.suffix.lower(), data=data, kind="existing_artifact_copy", native_path=rel)
            except Exception as exc:
                _LOG.warning("V2 trace typed output skipped (%s)", type(exc).__name__)

def _merge_latest(previous: dict | None, run: RunState, completed_at: float) -> dict:
    state = previous if isinstance(previous, dict) and previous.get("workflow_id") == WORKFLOW_ID else {
        "workflow_id": WORKFLOW_ID, "stages": {}}
    stages = dict(state.get("stages", {}))
    touched = sorted({int(row) for item in run.events + run.assets for row in item.get("rows", [])
                      if isinstance(row, int) and 1 <= row <= 6})
    for row in touched:
        key = str(row)
        prior = stages.get(key, {"row": row, "label": ROW_BANDS[row - 1][1], "events": [], "assets": []})
        events = { (str(item.get("process_root_id")), str(item.get("node_id")), str(item.get("kind"))): item
                   for item in prior.get("events", []) }
        def asset_key(item):
            if item.get("kind") == "comfy_image":
                return (str(item.get("process_root_id")), str(item.get("node_id")), "ui", str(item.get("image_type")), str(item.get("image_index", 0)))
            return (str(item.get("process_root_id")), str(item.get("node_id")), str(item.get("output_type")), str(item.get("slot")), str(item.get("batch")), str(item.get("sub_index", 0)))
        assets = {asset_key(item): item for item in prior.get("assets", [])}
        for item in run.events:
            if row in item.get("rows", []):
                row_item = dict(item); row_item["row"] = row
                events[(str(item.get("process_root_id")), str(item.get("node_id")), str(item.get("kind")))] = row_item
        for item in run.assets:
            if row in item.get("rows", []):
                row_item = dict(item); row_item["row"] = row
                assets[asset_key(row_item)] = row_item
        stages[key] = {"row": row, "label": ROW_BANDS[row - 1][1], "prompt_id": run.prompt_id,
                       "completed_at": completed_at, "events": list(events.values()), "assets": list(assets.values())}
    for row in touched:
        stage = stages[str(row)]
        stage["warnings"] = list(dict.fromkeys(stage.get("warnings", []) + run.warnings))
    return {"workflow_id": WORKFLOW_ID, "status": "ok", "prompt_id": run.prompt_id,
            "completed_at": completed_at, "stages": stages}


def _publish(run: RunState, status: str = "success") -> None:
    root = _root()
    output_root = run.output_root or root.parent
    completed_at = time.time()
    run_status = status
    if attach_provenance is not None:
        try:
            sidecars = attach_provenance(run, output_root) or []
            for item in sidecars:
                if not isinstance(item, dict): continue
                item.setdefault("source_prompt_id", run.prompt_id)
                item.setdefault("storage", "trace")
                item.setdefault("kind", "image_metadata")
                item.setdefault("row", (item.get("rows") or [0])[0])
                path = item.get("staged_path")
                if isinstance(path, str): run.stage_dirs.add(Path(path).parent.as_posix())
                run.assets.append(item)
        except Exception as exc:
            run.warnings.append("Image provenance metadata unavailable.")
            _LOG.warning("V2 trace image provenance skipped (%s)", type(exc).__name__)

    # Every row/technology/run leaf receives its own durable archive record.
    for relative in sorted(run.stage_dirs):
        stage = run.staging / relative
        stage.mkdir(parents=True, exist_ok=True, mode=0o700)
        row_events = [e for e in run.events if e.get("stage_directory") == relative]
        row_assets = [a for a in run.assets if a.get("stage_directory") == relative or
                      (isinstance(a.get("staged_path"), str) and Path(a["staged_path"]).parent.as_posix() == relative)]
        record = {"workflow_id": WORKFLOW_ID, "prompt_id": run.prompt_id, "status": run_status,
                  "completed_at": completed_at, "events": row_events, "assets": row_assets,
                  "warnings": run.warnings}
        _write_json_atomic(stage / "record.json", record)

    moved = []
    with _LOCK:
        for relative in sorted(run.stage_dirs):
            staged = run.staging / relative
            final = root / relative
            final.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if final.exists():
                raise FileExistsError("run destination already exists")
            os.replace(staged, final)
            moved.append((relative, final))
        if attach_provenance is not None:
            try: finalize_native_provenance(run)
            except Exception as exc: _LOG.warning("V2 trace native image finalization skipped (%s)", type(exc).__name__)
        for relative, final in moved:
            row_events = [e for e in run.events if e.get("stage_directory") == relative]
            row_assets = [a for a in run.assets if a.get("stage_directory") == relative or
                          (isinstance(a.get("staged_path"), str) and Path(a["staged_path"]).parent.as_posix() == relative)]
            try:
                _write_json_atomic(final / "record.json", {"workflow_id": WORKFLOW_ID, "prompt_id": run.prompt_id,
                    "status": run_status, "completed_at": completed_at, "events": row_events,
                    "assets": row_assets, "warnings": run.warnings})
            except Exception as exc: _LOG.warning("V2 trace stage record refresh skipped (%s)", type(exc).__name__)
        run_index_path = root / "runs-index.json"
        try: run_index = json.loads(run_index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError): run_index = {"workflow_id": WORKFLOW_ID, "runs": []}
        run_index.setdefault("runs", []).append({"prompt_id": run.prompt_id, "status": run_status,
            "completed_at": completed_at, "stage_paths": [path for path, _ in moved], "warnings": run.warnings})
        _write_json_atomic(run_index_path, run_index)
        if run_status == "success":
            previous = None
            try: previous = json.loads((root / "latest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError): pass
            merged = _merge_latest(previous, run, completed_at)
            _write_json_atomic(root / "latest.json", merged)
    # The pending parent is task-owned scratch; final output leaves above remain untouched.
    shutil.rmtree(run.staging, ignore_errors=True)

def _read_latest() -> dict | None:
    root = _root()
    record = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    if record.get("workflow_id") != WORKFLOW_ID or not isinstance(record.get("stages"), dict): return None
    return record

def _install_routes(prompt_server: Any) -> None:
    from aiohttp import web
    routes = prompt_server.routes

    @routes.get("/llama-v2-trace/latest")
    async def latest_trace(request):
        if not _INSTALLED: raise web.HTTPNotFound()
        try:
            with _LOCK:
                record = _read_latest()
        except (OSError, ValueError, KeyError, TypeError):
            record = None
        if record is None:
            return web.json_response({"workflow_id": WORKFLOW_ID, "status": "no_successful_run", "stages": [], "events": [], "assets": []})
        public = dict(record)
        public_stages = []
        all_events, all_assets = [], []
        for key, stage in sorted(record["stages"].items(), key=lambda item: int(item[0])):
            item = dict(stage)
            item["events"] = [dict(x) for x in stage.get("events", [])]
            item["assets"] = [dict(x) for x in stage.get("assets", [])]
            for asset in item["assets"]:
                output_path = asset.get("output_path")
                if isinstance(output_path, str):
                    path = Path(output_path)
                    asset["url"] = "/view?" + urlencode({"filename": path.name, "subfolder": path.parent.as_posix(), "type": "output"})
                elif asset.get("storage") == "comfy_output":
                    asset["url"] = "/view?" + urlencode({"filename": asset["filename"], "subfolder": asset.get("subfolder", ""), "type": "output"})
                else:
                    asset["url"] = "/view?" + urlencode({"filename": asset["filename"], "subfolder": asset.get("subfolder", ""), "type":"temp"})
                    asset["availability"] = "temporary; may expire when ComfyUI clears temp files"
            all_events.extend(item["events"])
            all_assets.extend(item["assets"])
            public_stages.append(item)
        public["stages"] = public_stages
        public["events"] = all_events
        public["assets"] = all_assets
        return web.json_response(public)

    @routes.get("/llama-v2-trace/assets/{prompt_id}/{filename}")
    async def trace_asset(request):
        if not _INSTALLED: raise web.HTTPNotFound()
        prompt_id = request.match_info.get("prompt_id", "")
        filename = request.match_info.get("filename", "")
        if not re.fullmatch(r"[a-fA-F0-9-]{36}", prompt_id) or not _SAFE_NAME.fullmatch(filename):
            raise web.HTTPForbidden()
        try:
            with _LOCK:
                root = _root().resolve()
                latest = _read_latest()
                if latest is None: raise web.HTTPNotFound()
                referenced = any(asset.get("source_prompt_id") == prompt_id and asset.get("storage") == "trace" and asset.get("trace_filename") == filename
                                 for stage in latest["stages"].values() for asset in stage.get("assets", []))
                if not referenced: raise web.HTTPNotFound()
                target = (root / prompt_id / filename).resolve()
                if target.parent != (root / prompt_id).resolve() or not target.is_file():
                    raise web.HTTPNotFound()
                payload = target.read_bytes()
            ext = Path(filename).suffix.lower()
            content_type = {".png": "image/png", ".webp": "image/webp", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(ext, "application/octet-stream")
            return web.Response(body=payload, content_type=content_type, headers={"Cache-Control": "no-store"})
        except OSError:
            raise web.HTTPNotFound()


def install() -> None:
    """Install once when imported by a ComfyUI custom-node startup module."""
    global _INSTALLED, _ORIGINALS
    if _INSTALLED: return
    import execution
    from server import PromptServer

    original_execute_async = execution.PromptExecutor.execute_async
    original_get_output_data = execution.get_output_data
    original_execute_node = execution.execute

    async def traced_get_output_data(prompt_id, unique_id, obj, input_data_all, *args, **kwargs):
        result = await original_get_output_data(prompt_id, unique_id, obj, input_data_all, *args, **kwargs)
        run = _ACTIVE.get()
        if run is None or not isinstance(result, tuple) or len(result) != 4 or result[3]:
            return result
        try:
            node_id = str(unique_id)
            node_type = type(obj).__name__
            if remember_inputs is not None:
                remember_inputs(run.resolved_inputs, node_id, node_type, input_data_all)
            _observe_node(run, prompt_id, unique_id, obj, input_data_all, result)
        except Exception as exc:
            _LOG.warning("V2 trace observation skipped (%s)", type(exc).__name__)
        return result

    def _observe_node(run, prompt_id, unique_id, obj, input_data_all, result):
        output_data, output_ui, has_subgraph, pending = result
        if pending or has_subgraph: return result
        node_id = str(unique_id)
        meta = run.node_meta.get(node_id, {})
        process_root_id, rows = _rows_for_execution(run, node_id, meta)
        node_type = type(obj).__name__
        title = _node_title(run, node_id, getattr(run, "original_prompt", {}), process_root_id)
        lowered = node_type.casefold()
        if "llamacppchat" in lowered:
            capture = _llama_capture(input_data_all, output_data)
            if capture is None: return
            _register_event(run, {"kind": "llama_cpp", "node_id": node_id, "process_root_id": process_root_id,
                               "rows": rows, "title": title, "source_prompt_id": run.prompt_id, **capture}, node_type)
        else:
            prompts = _prompt_values(input_data_all, node_type)
            if "prompt" in node_type.casefold() or "krea" in node_type.casefold():
                output_info = _declared_output_info(obj)
                for slot, (output_type, _output_name) in enumerate(output_info):
                    if output_type not in {"STRING", "TEXT"} or slot >= len(output_data):
                        continue
                    for value in output_data[slot] if isinstance(output_data[slot], (list, tuple)) else [output_data[slot]]:
                        if isinstance(value, str): prompts.append({"field": f"output_{slot}", "text": value})
            if prompts:
                _register_event(run, {"kind": "renderer_prompt", "node_id": node_id,
                                   "process_root_id": process_root_id, "rows": rows,
                                   "source_prompt_id": run.prompt_id, "node_type": node_type,
                                   "title": title, "fields": prompts}, node_type)
        # UI images are already part of Comfy history. This hook covers intermediate
        # tensor outputs for executed nodes whose UI/history output has no image asset.
        has_history_images = _capture_ui_assets(run, node_id, process_root_id, rows, node_type, title, output_ui, run.output_root or Path("."))
        try:
            import folder_paths
            output_root = Path(folder_paths.get_output_directory()).resolve()
            _capture_tensors(run, node_id, process_root_id, rows, node_type, title, output_data, obj, output_root,
                             ui_images_archived=has_history_images)
        except Exception as exc:
            _LOG.warning("V2 trace output store skipped (%s)", type(exc).__name__)

    async def traced_execute_node(server, dynprompt, caches, current_item, extra_data, executed, prompt_id,
                                  execution_list, pending_subgraph_results, pending_async_nodes, ui_outputs, asset_manager):
        run = _ACTIVE.get()
        if run is not None:
            node_id = str(current_item)
            try:
                run.node_meta[node_id] = {
                    "display_node": str(dynprompt.get_display_node_id(current_item) or node_id),
                    "parent_node": str(dynprompt.get_parent_node_id(current_item) or node_id),
                    "real_node_id": str(dynprompt.get_real_node_id(current_item) or node_id),
                }
            except Exception:
                run.node_meta[node_id] = {"display_node": node_id}
        return await original_execute_node(server, dynprompt, caches, current_item, extra_data, executed, prompt_id,
                                           execution_list, pending_subgraph_results, pending_async_nodes, ui_outputs, asset_manager)

    async def traced_execute_async(self, prompt, prompt_id, extra_data=None, execute_outputs=None):
        data = extra_data if isinstance(extra_data, dict) else {}
        if workflow_id_from_extra(data) != WORKFLOW_ID or not re.fullmatch(r"[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[1-8][a-fA-F0-9]{3}-[89abAB][a-fA-F0-9]{3}-[a-fA-F0-9]{12}", str(prompt_id)):
            return await original_execute_async(self, prompt, prompt_id, data, execute_outputs or [])
        try:
            root = _root()
            staging = Path(tempfile.mkdtemp(prefix=f".{prompt_id}-", dir=root))
            try: staging.chmod(0o700)
            except OSError: pass
            state = RunState(str(prompt_id), WORKFLOW_ID, time.time(), staging)
            state.original_prompt = prompt
            state.row_map = _row_map(data)
            state.step_labels = _step_labels()
            import folder_paths
            state.output_root = Path(folder_paths.get_output_directory()).resolve()
        except Exception as exc:
            _LOG.warning("V2 trace staging unavailable (%s)", type(exc).__name__)
            return await original_execute_async(self, prompt, prompt_id, data, execute_outputs or [])
        token = _ACTIVE.set(state)
        try:
            result = await original_execute_async(self, prompt, prompt_id, data, execute_outputs or [])
            emitted_success = any(event == "execution_success" and data.get("prompt_id") == prompt_id
                                  for event, data in getattr(self, "status_messages", []))
            run_status = "success" if getattr(self, "success", False) and emitted_success else "partial_error"
            try: _publish(state, run_status)
            except Exception as exc:
                _LOG.warning("V2 trace publish skipped (%s)", type(exc).__name__)
                try: _write_json_atomic(staging / "publish-warning.json", {"status": run_status, "warning": type(exc).__name__})
                except Exception: pass
            return result
        except BaseException as exc:
            interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit)) or "interrupt" in type(exc).__name__.casefold() or "cancel" in type(exc).__name__.casefold()
            try: _publish(state, "interrupted" if interrupted else "partial_error")
            except Exception as trace_exc:
                _LOG.warning("V2 partial trace publish skipped (%s)", type(trace_exc).__name__)
                try: _write_json_atomic(staging / "publish-warning.json", {"status": "partial_error", "warning": type(trace_exc).__name__})
                except Exception: pass
            raise
        finally:
            _ACTIVE.reset(token)

    _ORIGINALS = {"execution": execution, "execute_async": original_execute_async,
                  "get_output_data": original_get_output_data, "execute": original_execute_node}
    execution.get_output_data = traced_get_output_data
    execution.execute = traced_execute_node
    execution.PromptExecutor.execute_async = traced_execute_async
    _INSTALLED = True
    try:
        _install_routes(PromptServer.instance)
    except Exception as exc:
        uninstall()
        _LOG.warning("V2 trace routes unavailable (%s)", type(exc).__name__)


def uninstall() -> None:
    """Disable observation immediately; route removal from the active app needs restart."""
    global _INSTALLED, _ORIGINALS
    _INSTALLED = False
    execution = _ORIGINALS.get("execution")
    if execution is not None:
        execution.get_output_data = _ORIGINALS.get("get_output_data", execution.get_output_data)
        execution.execute = _ORIGINALS.get("execute", execution.execute)
        execution.PromptExecutor.execute_async = _ORIGINALS.get("execute_async", execution.PromptExecutor.execute_async)
    _ORIGINALS = {}


if os.environ.get("COMFY_V2_TRACE_AUTOINSTALL") == "1":
    install()
