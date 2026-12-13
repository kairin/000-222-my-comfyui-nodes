import os
import struct
import tempfile
import zlib
from pathlib import Path


def _node(prompt, link):
    if isinstance(link, list) and len(link) == 2:
        return prompt.get(str(link[0]), {})
    return {}


def _stage(prompt, sampler):
    inputs = sampler.get("inputs", {})
    result = {key: inputs[key] for key in ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise") if key in inputs}
    model = _node(prompt, inputs.get("model"))
    loras = []
    seen = set()
    while model and id(model) not in seen:
        seen.add(id(model))
        values = model.get("inputs", {})
        if model.get("class_type") == "Lora Loader (LoraManager)":
            entries = values.get("loras", [])
            if isinstance(entries, dict):
                entries = entries.get("__value__", [])
            if isinstance(entries, list):
                loras.extend({"name": x.get("name"), "strength": x.get("strength"), "clip_strength": x.get("clipStrength")} for x in entries if isinstance(x, dict) and x.get("active") and x.get("name"))
        model_name = values.get("model_name") or values.get("unet_name") or values.get("ckpt_name")
        if model_name:
            result["model"] = model_name
            break
        model = _node(prompt, values.get("model"))
    result["loras"] = loras
    return result


def build_metadata(prompt, save_id, width, height, generated_text=None, actual_prompt=None, first_prompt=None):
    save = prompt.get(str(save_id), {})
    decode = _node(prompt, save.get("inputs", {}).get("images"))
    face_detail = None
    if decode.get("class_type") == "FaceDetailer":
        face_detail = _stage(prompt, decode)
        face_inputs = decode.get("inputs", {})
        for key in ("guide_size", "max_size", "bbox_threshold", "bbox_dilation", "bbox_crop_factor", "feather", "cycle"):
            if key in face_inputs:
                face_detail[key] = face_inputs[key]
        detector = _node(prompt, face_inputs.get("bbox_detector"))
        if detector.get("inputs", {}).get("model_name"):
            face_detail["detector"] = detector["inputs"]["model_name"]
        decode = _node(prompt, face_inputs.get("image"))
    sampler = _node(prompt, decode.get("inputs", {}).get("samples"))
    if sampler.get("class_type") != "KSampler":
        raise ValueError("Could not identify the image's KSampler.")
    current = _stage(prompt, sampler)
    encoder = _node(prompt, sampler.get("inputs", {}).get("latent_image"))
    first_decode = _node(prompt, encoder.get("inputs", {}).get("pixels"))
    first_sampler = _node(prompt, first_decode.get("inputs", {}).get("samples"))
    first = _stage(prompt, first_sampler) if first_sampler.get("class_type") == "KSampler" else None
    stage_list = ([first] if first else []) + [current]
    metadata = {"width": width, "height": height, "current_pass": current, "first_pass": first, "face_detail": face_detail,
                "generated_text": generated_text, "positive_prompt": actual_prompt, "first_pass_prompt": first_prompt}
    text = actual_prompt if actual_prompt is not None else generated_text
    tags = []
    for stage in stage_list:
        for entry in stage["loras"]:
            name = Path(entry["name"]).name
            tag = f"<lora:{name}:{entry['strength']}>"
            if tag not in tags:
                tags.append(tag)
    if text is None:
        text = ""
    if tags:
        text = (text.rstrip() + "\n" + " ".join(tags)).strip()
    parts = []
    for key, label in (("steps", "Steps"), ("sampler_name", "Sampler"), ("scheduler", "Schedule type"), ("cfg", "CFG scale"), ("seed", "Seed")):
        if key in current:
            parts.append(f"{label}: {current[key]}")
    parts.append(f"Size: {width}x{height}")
    if current.get("model"):
        parts.append(f"Model: {Path(current['model']).name}")
    if "denoise" in current:
        parts.append(f"Denoising strength: {current['denoise']}")
    if face_detail:
        for key, label in (("steps", "Face detail steps"), ("denoise", "Face detail denoise"), ("seed", "Face detail seed"), ("detector", "Face detector")):
            if key in face_detail:
                parts.append(f"{label}: {face_detail[key]}")
    parameters = f"{text}\nNegative prompt: \n" + ", ".join(parts)
    return metadata, parameters


def write_png_text(path, entries):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Refusing to replace a symbolic link")
    original_stat = path.stat()
    original = path.read_bytes()
    if not original.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Not a PNG file")
    position = 8
    output = bytearray(original[:8])
    old_idat = bytearray()
    new_idat = bytearray()
    inserted = False
    while position < len(original):
        length = struct.unpack_from(">I", original, position)[0]
        end = position + length + 12
        if end > len(original):
            raise ValueError("Truncated PNG")
        kind = original[position + 4:position + 8]
        data = original[position + 8:position + 8 + length]
        if zlib.crc32(kind + data) & 0xffffffff != struct.unpack_from(">I", original, end - 4)[0]:
            raise ValueError("Invalid PNG chunk checksum")
        keyword = data.split(b"\0", 1)[0].decode("latin-1") if kind in (b"tEXt", b"zTXt", b"iTXt") else None
        if kind == b"IDAT":
            old_idat.extend(data)
        if kind == b"IDAT" and not inserted:
            for key, value in entries.items():
                payload = key.encode("latin-1") + b"\0\0\0\0\0" + value.encode("utf-8")
                chunk = b"iTXt" + payload
                output.extend(struct.pack(">I", len(payload)) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xffffffff))
            inserted = True
        if keyword not in entries:
            output.extend(original[position:end])
            if kind == b"IDAT":
                new_idat.extend(data)
        position = end
        if kind == b"IEND":
            break
    if position != len(original) or kind != b"IEND" or not inserted or old_idat != new_idat:
        raise ValueError("PNG integrity check failed")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".metadata-", suffix=".png", delete=False) as tmp:
        tmpname = tmp.name
        try:
            tmp.write(output)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(tmpname)
            raise
    os.chmod(tmpname, path.stat().st_mode & 0o777)
    os.utime(tmpname, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    if path.read_bytes() != original:
        os.unlink(tmpname)
        raise RuntimeError("Image changed during metadata update")
    os.replace(tmpname, path)
