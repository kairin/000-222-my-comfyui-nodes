"""Add per-image provenance for observed V2 execution without re-encoding pixels."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import struct
import tempfile
from urllib.parse import urlencode
import zlib

TRACE_FOLDER = "llama-v2-trace"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_KEY = b"llama_v2_provenance"
_LOADED = {"LoadImage", "LoadImageOutput", "LoadImageMask"}
_SETTING_FIELDS = {
    "seed", "noise_seed", "steps", "cfg", "cfg_scale", "sampler", "sampler_name", "scheduler",
    "denoise", "denoise_strength", "width", "height", "batch_size", "model", "model_name",
    "unet_name", "clip_name", "vae_name", "lora_name", "strength_model", "strength_clip",
    "strength", "control_strength", "start_percent", "end_percent", "temperature", "max_tokens",
    "max_continuations", "benchmark_model", "row", "switch", "source_model", "sampler_mode",
}
_LOG = logging.getLogger(__name__)


def _scalars(value):
    values = value if isinstance(value, (tuple, list)) else [value]
    selected = [item for item in values if type(item) in (str, bool, int, float)]
    return selected[0] if len(selected) == 1 else selected if selected else None


def remember_inputs(store, node_id, node_type, inputs):
    values = {}
    sources = {}
    for key, value in inputs.items():
        if key in _SETTING_FIELDS:
            actual = _scalars(value)
            if actual is not None:
                values[key] = actual
        if node_type in _LOADED and key in ("image", "filename", "directory"):
            actual = _scalars(value)
            if actual is not None:
                sources[key] = actual
    if "lora" in node_type.lower():
        raw = inputs.get("loras")
        raw = raw if isinstance(raw, (list, tuple)) else [raw]
        active = []
        for entry in raw:
            if isinstance(entry, dict):
                entries = entry.get("__value__", [])
            elif isinstance(entry, list):
                entries = entry
            else:
                continue
            if not isinstance(entries, list):
                continue
            for lora in entries:
                if not isinstance(lora, dict) or not lora.get("active", True):
                    continue
                item = {key: lora[key] for key in ("name", "strength", "clipStrength") if type(lora.get(key)) in (str, int, float)}
                if item:
                    active.append(item)
        if active:
            values["active_loras"] = active
    store[str(node_id)] = {"node_type": node_type, "values": values, "sources": sources}


def _links(prompt, observations):
    parents = {}
    children = defaultdict(set)
    for node_id, node in prompt.items():
        if not isinstance(node, dict):
            continue
        identifier = str(node_id)
        inputs = node.get("inputs") or {}
        chosen = observations.get(identifier, {}).get("values", {}).get("switch")
        links = {}
        for name, value in inputs.items():
            if name in {"wait_for", "timing", "trigger", "execution_order"}:
                continue
            if name in {"on_true", "on_false"} and (type(chosen) is not bool or name != ("on_true" if chosen else "on_false")):
                # An unresolved lazy branch cannot establish per-image provenance.
                continue
            if isinstance(value, (list, tuple)) and len(value) == 2 and type(value[0]) in (int, str) and type(value[1]) is int:
                source = str(value[0])
                if source in prompt:
                    links[name] = (source, value[1])
                    children[source].add(identifier)
        parents[identifier] = links
    return parents, children


def _reachable(first, children):
    seen = set()
    visit = [first]
    while visit:
        current = str(visit.pop())
        if current in seen:
            continue
        seen.add(current)
        visit.extend(children.get(current, ()))
    return seen


def _title(prompt, node_id):
    node = prompt.get(node_id) or {}
    return node.get("_meta", {}).get("title") or node.get("class_type") or node_id


def _trace_subfolder(run):
    return f"{TRACE_FOLDER}/{run.prompt_id}"


def _relative(asset, run):
    if asset.get("output_path"):
        path = Path(asset["output_path"])
    elif asset.get("storage") == "comfy_output":
        path = Path(asset.get("subfolder", "")) / asset["filename"]
    elif asset.get("storage") == "trace":
        filename = asset.get("trace_filename")
        if not filename:
            return None
        path = Path(_trace_subfolder(run)) / filename
    else:
        return None
    if path.is_absolute() or ".." in path.parts:
        return None
    return path


def _path_within(root, path):
    candidate = (root / path).resolve()
    return candidate if root in candidate.parents else None


def _source_file(asset, run, root):
    if asset.get("staged_path"):
        stage = run.staging.resolve()
        return _path_within(stage, Path(asset["staged_path"]))
    if asset.get("storage") == "trace":
        stage = run.staging.resolve()
        return _path_within(stage, asset.get("trace_filename", asset.get("filename", "")))
    relative = _relative(asset, run)
    return _path_within(root, relative) if relative else None


def _item_name(asset, image_id, occupied):
    stem = Path(asset.get("trace_filename", asset["filename"])).stem
    # Native folders can use equal basenames, so reserve the conventional stem
    # for the first path and add identity only when disambiguation is necessary.
    name = stem + ".json"
    if name in occupied:
        name = stem + "-" + image_id + ".json"
    occupied.add(name)
    return name


def _image(asset):
    return asset.get("kind") == "comfy_image" or asset.get("output_type") in {"IMAGE", "MASK"} or asset.get("content_type", "").startswith("image/")


def _chunk(data):
    kind = b"iTXt"
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png_with_provenance(path, metadata):
    """Insert one PNG chunk before image data, preserving every original byte."""
    if path.suffix.lower() != ".png":
        return False
    metadata_bytes = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode()
    if len(metadata_bytes) > 4096:
        raise ValueError("Per-image provenance pointer exceeded the PNG metadata limit")
    marker = _chunk(PNG_KEY + b"\0\0\0\0\0" + metadata_bytes)
    old = path.stat()
    with path.open("rb") as source:
        if source.read(8) != PNG_SIGNATURE:
            return False
        offset = 8
        while True:
            header = source.read(8)
            if len(header) != 8:
                return False
            length, chunk = struct.unpack(">I4s", header)
            if chunk == b"IDAT":
                break
            if chunk == b"IEND" or offset + 12 + length > old.st_size:
                return False
            if chunk in (b"iTXt", b"tEXt", b"zTXt") and source.read(min(length, len(PNG_KEY) + 1)) == PNG_KEY + b"\0":
                # A new archive must never rewrite unrelated existing provenance.
                return False
            offset += length + 12
            source.seek(offset)
        fd, temporary = tempfile.mkstemp(prefix=".v2-image-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as target:
                os.fchmod(target.fileno(), old.st_mode & 0o777)
                source.seek(0)
                left = offset
                while left:
                    data = source.read(min(left, 64 * 1024))
                    if not data:
                        raise EOFError("PNG changed during provenance attachment")
                    target.write(data)
                    left -= len(data)
                target.write(marker)
                shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
            current = path.stat()
            if (old.st_ino, old.st_mtime_ns, old.st_size) != (current.st_ino, current.st_mtime_ns, current.st_size):
                return False
            os.replace(temporary, path)
            return True
        finally:
            Path(temporary).unlink(missing_ok=True)


def attach_provenance(run, output_dir):
    root = Path(output_dir).resolve()
    prompt = {str(key): value for key, value in run.original_prompt.items() if isinstance(value, dict)}
    observed = run.resolved_inputs
    parents, reverse = _links(prompt, observed)
    parent_nodes = {key: [source for source, _ in values.values()] for key, values in parents.items()}
    sidecars = []
    name_cache = {}
    contexts = {}
    source_assets = list(run.assets)
    for asset in source_assets:
        if not _image(asset):
            continue
        try:
            node_id = str(asset["node_id"])
            relative = _relative(asset, run)
            path = _source_file(asset, run, root)
            if relative is None or path is None or not path.is_file():
                continue
            slot = asset.get("slot", 0)
            batch = asset.get("batch", asset.get("image_index", 0))
            frame = asset.get("sub_index", 0)
            identity_source = json.dumps([run.prompt_id, node_id, slot, batch, frame, relative.as_posix()], ensure_ascii=False)
            image_id = hashlib.sha256(identity_source.encode()).hexdigest()
            name = _item_name(asset, image_id[:12], name_cache.setdefault(relative.parent.as_posix(), set()))
            if node_id not in contexts:
                route = _reachable(node_id, parent_nodes)
                checked = route & set(observed)
                direct_upstream = set(parents.get(node_id, {}).values())
                contexts[node_id] = {
                    "settings": [{"node_id": key, "title": _title(prompt, key), **observed[key]["values"]}
                                 for key in sorted(checked) if observed[key]["values"]],
                    "source_references": [{"node_id": key, "title": _title(prompt, key), **observed[key]["sources"]}
                                          for key in sorted(checked) if observed[key]["sources"]],
                    "messages_and_prompts": [event for event in run.events if str(event.get("node_id")) in checked],
                    "linked_artifacts": [
                        {"node_id": item["node_id"], "type": item.get("output_type", item.get("kind")),
                         "path": resolved.as_posix()}
                        for item in source_assets if str(item.get("node_id")) in checked and str(item.get("node_id")) != node_id
                        and (resolved := _relative(item, run)) is not None
                        and (not _image(item) or (str(item.get("node_id")), item.get("slot", 0)) in direct_upstream)
                    ],
                    "unobserved_input_nodes": sorted(route - checked),
                }
            producer = {
                "node_id": node_id, "process_root_id": asset.get("process_root_id"), "title": asset.get("title"),
                "node_type": asset.get("node_type"), "output_slot": slot, "batch_index": batch, "frame_index": frame,
            }
            if asset.get("staged_path"):
                asset_staged = Path(asset["staged_path"])
                sidecar_stage_path = asset_staged.parent / name
                filename = _path_within(run.staging.resolve(), sidecar_stage_path)
                if filename is None:
                    continue
                subfolder = relative.parent.as_posix()
            else:
                sidecar_stage_path = None
                filename = run.staging / name
                subfolder = _trace_subfolder(run)
            metadata_relative = f"{subfolder}/{name}"
            immediate_children = [child for child in reverse.get(node_id, ())
                                  if (node_id, slot) in parents.get(child, {}).values()]
            descendants = set().union(*(_reachable(child, reverse) for child in immediate_children)) & set(observed)
            downstream = [
                {"node_id": item["node_id"], "type": item.get("output_type", item.get("kind")),
                 "path": resolved.as_posix(), "relation": "downstream of this output slot"}
                for item in source_assets if str(item.get("node_id")) in descendants
                and (resolved := _relative(item, run)) is not None and not _image(item)
            ]
            payload = {
                "schema": 1, "workflow_id": run.workflow_id, "run_id": run.prompt_id, "image_id": image_id,
                "image": relative.as_posix(), "rows": asset.get("rows", []), "producer": producer,
                **contexts[node_id], "observed_downstream_artifacts": downstream,
            }
            with filename.open("xb") as stream:
                stream.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())
                stream.flush()
                os.fsync(stream.fileno())
            annotation = {
                "schema": 1, "image_id": image_id, "workflow_id": run.workflow_id, "run_id": run.prompt_id,
                "producer": producer, "sidecar": metadata_relative,
            }
            asset["image_id"] = image_id
            asset["metadata_url"] = "/view?" + urlencode({"filename": name, "subfolder": subfolder, "type": "output"})
            if asset.get("storage") == "comfy_output":
                if not hasattr(run, "native_png_annotations"):
                    run.native_png_annotations = []
                run.native_png_annotations.append((path, annotation, asset))
                asset["metadata_embedded"] = False
            else:
                try:
                    asset["metadata_embedded"] = png_with_provenance(path, annotation)
                except OSError:
                    asset["metadata_embedded"] = False
            if asset.get("native_path"):
                native = _path_within(root, Path(asset["native_path"]))
                if native and native.is_file() and native != path:
                    if not hasattr(run, "native_png_annotations"):
                        run.native_png_annotations = []
                    run.native_png_annotations.append((native, annotation, asset))
            sidecar = {
                "kind": "image_metadata", "node_id": node_id, "process_root_id": asset.get("process_root_id"),
                "rows": asset.get("rows", []), "node_type": asset.get("node_type"), "title": asset.get("title"),
                "filename": name, "trace_filename": name, "storage": "trace", "content_type": "application/json",
                "source_prompt_id": run.prompt_id, "image_id": image_id,
                "output_type": "IMAGE_METADATA", "slot": slot, "batch": batch, "sub_index": frame,
                "output_path": metadata_relative,
            }
            if sidecar_stage_path is not None:
                sidecar["staged_path"] = sidecar_stage_path.as_posix()
            sidecars.append(sidecar)
        except Exception as exc:
            _LOG.warning("V2 image provenance could not be attached (%s)", type(exc).__name__)
    return sidecars


def finalize_native_provenance(run):
    """Native pixels get their reference only after the sidecar folder is durable."""
    sources = defaultdict(list)
    for path, annotation, asset in getattr(run, "native_png_annotations", ()):
        sources[path].append((annotation, asset))
    for path, observations in sources.items():
        metadata = dict(observations[0][0])
        if len(observations) > 1:
            metadata["additional_sidecars"] = [
                {"image_id": item["image_id"], "sidecar": item["sidecar"]}
                for item, _ in observations[1:]
            ]
        try:
            embedded = png_with_provenance(path, metadata)
            for _, asset in observations:
                asset["native_metadata_embedded"] = embedded
                if asset.get("storage") == "comfy_output":
                    asset["metadata_embedded"] = embedded
        except Exception as exc:
            _LOG.warning("V2 saved image retained without embedded provenance (%s)", type(exc).__name__)
