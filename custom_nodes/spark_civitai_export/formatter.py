"""Format a native ComfyUI PNG without recompressing pixels or rewriting its graph."""

import argparse
import json
import os
import struct
import tempfile
from pathlib import Path
from zlib import crc32

from PIL import Image

SAVERS = {"SaveImage", "SaveImageAdvanced"}
SAMPLERS = {"KSampler", "KSamplerAdvanced"}
SAMPLER_NAMES = {
    "euler": "Euler",
    "euler_ancestral": "Euler a",
    "dpmpp_2m": "DPM++ 2M",
    "dpmpp_2m_sde": "DPM++ 2M SDE",
    "dpmpp_sde": "DPM++ SDE",
    "dpmpp_2s_ancestral": "DPM++ 2S a",
}


def basename(value):
    return value.replace("\\", "/").split("/")[-1] if isinstance(value, str) else None


def trace(nodes, save_id=None, lookup=None):
    """Follow the saved image backwards. Never guess between multiple output paths."""
    saved = [k for k, v in nodes.items() if v.get("class_type") in SAVERS]
    if save_id is None and len(saved) == 1:
        save_id = saved[0]
    if save_id not in saved:
        raise ValueError("Identify the exact native Save Image node with --save-id.")
    warnings = []

    def resolve(value, depth=0):
        if not isinstance(value, list):
            return value
        if depth > 80 or len(value) != 2:
            raise ValueError("Invalid link or cyclic workflow")
        node = nodes.get(str(value[0]), {})
        kind, args = node.get("class_type"), node.get("inputs", {})
        if kind == "ComfySwitchNode":
            selected = resolve(args.get("switch"), depth + 1)
            if not isinstance(selected, bool):
                raise ValueError("Cannot resolve the active switch from this PNG")
            return resolve(args.get("on_true" if selected else "on_false"), depth + 1)
        if kind == "BranchNode":
            keys = args.get("branch_names", [])
            if isinstance(keys, dict):
                keys = keys.get("__value__", [])
            slot = "branch" + str(keys.index(resolve(args["branch"], depth + 1)))
            return resolve(
                args.get("autogrow." + slot, args.get("autogrow", {}).get(slot)),
                depth + 1,
            )
        if kind in {
            "PrimitiveString",
            "PrimitiveStringMultiline",
            "PrimitiveInt",
            "PrimitiveFloat",
            "PrimitiveBoolean",
        }:
            return resolve(args.get("value"), depth + 1)
        if kind == "Reroute":
            return resolve(next(iter(args.values())), depth + 1)
        return value

    def walk(link, fields):
        seen = set()
        while isinstance(link := resolve(link), list):
            key = str(link[0])
            if key in seen:
                raise ValueError("Cyclic generation path")
            seen.add(key)
            node = nodes[key]
            args = node["inputs"]
            yield key, node["class_type"], args
            candidates = [args[f] for f in fields if isinstance(args.get(f), list)]
            if len(candidates) != 1:
                return
            link = candidates[0]

    def prompt(link):
        for _, kind, args in walk(link, ("conditioning",)):
            if kind in {"CLIPTextEncode", "CLIPTextEncodeSDXL"}:
                text = resolve(args.get("text", args.get("text_g")))
                if isinstance(text, str):
                    return text
        warnings.append("Prompt not available as literal text")
        return ""

    passes = []
    for key, kind, args in walk(
        nodes[save_id]["inputs"]["images"],
        ("samples", "latent_image", "image", "images", "pixels"),
    ):
        if kind not in SAMPLERS:
            continue
        stage = {
            "node": key,
            "sampler": kind,
            "positive": prompt(args["positive"]),
            "negative": prompt(args["negative"]),
            "loras": [],
            "model": None,
        }
        for k in (
            "seed",
            "noise_seed",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "denoise",
            "start_at_step",
            "end_at_step",
            "add_noise",
            "return_with_leftover_noise",
        ):
            if k in args:
                v = resolve(args[k])
                if isinstance(v, list):
                    raise ValueError(f"Cannot recover linked {k} at sampler {key}")
                stage[k] = v
        for _, loader, inputs in walk(args["model"], ("model",)):
            if loader in {"LoraLoader", "LoraLoaderModelOnly"}:
                file = basename(resolve(inputs.get("lora_name")))
                weight = resolve(inputs.get("strength_model"))
                clip = resolve(inputs.get("strength_clip"))
                if (
                    file
                    and isinstance(weight, (float, int))
                    and not isinstance(clip, list)
                ):
                    if weight or clip:
                        stage["loras"].append(
                            {
                                "file": file,
                                "weight": weight,
                                "clip": clip,
                                **(
                                    lookup("loras", resolve(inputs["lora_name"]))
                                    if lookup
                                    else {}
                                ),
                            }
                        )
                else:
                    warnings.append("Unresolved LoRA settings")
            for field, category in (
                ("ckpt_name", "checkpoints"),
                ("unet_name", "diffusion_models"),
            ):
                name = resolve(inputs.get(field))
                if isinstance(name, str):
                    stage["model"] = basename(name)
                    if lookup:
                        stage.update(lookup(category, name))
                    break
            if stage["model"]:
                break
        if not stage["model"]:
            warnings.append(f"Unknown model at sampler {key}")
        stage["loras"].reverse()
        passes.append(stage)
    if not passes:
        raise ValueError(
            "No supported sampler on this image path. Original PNG is unchanged."
        )
    return {
        "save_node": save_id,
        "passes": passes[::-1],
        "warnings": sorted(set(warnings)),
    }


def parameters(report, size):
    base = report["passes"][0]
    lines = [base["positive"], "", "Generation details"]
    hashes, resources = {}, {}
    for i, stage in enumerate(report["passes"], 1):
        seed = stage.get("seed", stage.get("noise_seed"))
        lines.append(
            f"Pass {i} · {stage['model'] or 'unknown model'} · {stage['sampler_name']} "
            f"· {stage['scheduler']} · {stage['steps']} steps · CFG {stage['cfg']} · seed {seed}"
        )
        if "denoise" in stage:
            lines[-1] += f" · denoise {stage['denoise']}"
        if "start_at_step" in stage:
            lines[-1] += f" · range {stage['start_at_step']}–{stage['end_at_step']}"
        if stage.get("hash"):
            hashes["model" if i == 1 else f"pass{i}model"] = stage["hash"][:10]
        if stage.get("version"):
            version = stage["version"]
            resources.setdefault(
                version, {"type": "checkpoint", "modelVersionId": version}
            )
        for key in ("positive", "negative"):
            if stage[key] != base[key]:
                lines.append(f"Pass {i} {key} · {stage[key]}")
        if stage["loras"]:
            lines.append("LoRAs used (in application order)")
        for lora in stage["loras"]:
            line = f"{lora['file']} — model {lora['weight']}"
            if lora["clip"] is not None:
                line += f", CLIP {lora['clip']}"
            lines.append(line)
            if lora.get("version"):
                version = lora["version"]
                resources.setdefault(
                    version,
                    {
                        "type": "lora",
                        "modelVersionId": version,
                        "weight": lora["weight"],
                    },
                )
            if lora.get("hash"):
                hashes["lora:" + Path(lora["file"]).stem] = lora["hash"][:10]
    sampler = SAMPLER_NAMES.get(base["sampler_name"], base["sampler_name"])
    fields = [
        f"Steps: {base['steps']}",
        f"Sampler: {sampler}",
        f"Schedule type: {base['scheduler']}",
        f"CFG scale: {base['cfg']}",
        f"Seed: {base.get('seed', base.get('noise_seed'))}",
        f"Size: {size[0]}x{size[1]}",
    ]
    if base["model"]:
        fields.append(
            "Model: " + json.dumps(Path(base["model"]).stem, ensure_ascii=False)
        )
    if "denoise" in base:
        fields.append(f"Denoising strength: {base['denoise']}")
    fields.extend(["Generator: ComfyUI", "Engine: ComfyUI"])
    if base.get("hash"):
        fields.append("Model hash: " + base["hash"][:10])
    if hashes:
        fields.append("Hashes: " + json.dumps(hashes))
    if resources:
        fields.append(
            "Civitai resources: "
            + json.dumps(list(resources.values()), separators=(",", ":"))
        )
    return "\n".join(
        lines + ["Negative prompt: " + base["negative"], ", ".join(fields)]
    )


def chunk(key, text):
    payload = key.encode("ascii") + bytes(5) + text.encode("utf-8")
    body = b"iTXt" + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", crc32(body))


def export(source, output, save_id=None, lookup=None):
    source, output = Path(source), Path(output)
    with source.open("rb") as stream:
        with Image.open(stream, formats=["PNG"]) as image:
            image.load()
            meta, size = image.text, image.size
        if not meta.get("prompt") or not meta.get("workflow"):
            raise ValueError("PNG needs native ComfyUI prompt and workflow metadata")
        if "parameters" in meta or "spark_civitai" in meta:
            raise ValueError("PNG already contains formatted metadata")
        report = trace(json.loads(meta["prompt"]), save_id, lookup)
        text = parameters(report, size)
        stream.seek(0)
        data = stream.read()
    # Only insert text before the first IDAT. Keep all original chunks byte for byte.
    pos = 8
    while data[pos + 4 : pos + 8] != b"IDAT":
        if pos + 12 > len(data):
            raise ValueError("Missing PNG image data")
        pos += int.from_bytes(data[pos : pos + 4], "big") + 12
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tmp_path.open("wb") as f:
            f.write(data[:pos])
            f.write(chunk("parameters", text))
            f.write(
                chunk(
                    "spark_civitai",
                    json.dumps(report, ensure_ascii=False, allow_nan=False),
                )
            )
            f.write(data[pos:])
        for i in range(10000):
            suffix = "" if i == 0 else f"_{i}"
            target = output / f"{source.stem.rstrip('_')}_civitai{suffix}.png"
            try:
                os.link(tmp_path, target)
                return target, report
            except FileExistsError:
                continue
        raise FileExistsError("No free export filename")
    finally:
        tmp_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-id")
    opts = parser.parse_args()
    path, record = export(
        opts.png, opts.output or opts.png.parent / "Civitai", opts.save_id
    )
    print(path, record["warnings"])
