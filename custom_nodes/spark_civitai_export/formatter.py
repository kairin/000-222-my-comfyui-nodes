"""Format a native ComfyUI PNG without recompressing pixels or rewriting its graph."""

import argparse
import json
import math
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


def trace(nodes, save_id=None, lookup=None, runtime=None):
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
        if runtime and kind in {
            "ComfyAndNode",
            "ImageExists",
            "RegexMatch",
            "PlacementMasks",
            "ImpactIsNotEmptySEGS",
            "easy isMaskEmpty",
            "LazySwitchKJ",
            "ImpactConditionalBranch",
            "SeedGenerator",
            "ComfyNumberConvert",
            "ComfySwitchNode",
            "BranchNode",
        }:
            scalar = runtime(str(value[0]), value[1])
            if type(scalar) in (bool, int, float):
                return scalar
        if kind == "SeedreamProviderChoice":
            return resolve(args.get("use_comfy_balance"), depth + 1)
        if kind in {"SeedreamProviderImage", "SeedreamProviderImageRGBA"}:
            choice = resolve(args.get("use_comfy_balance"), depth + 1)
            if not isinstance(choice, bool):
                raise ValueError("Cannot resolve the active provider")
            return resolve(
                args.get("comfy_balance") if choice else args.get("byteplus", args.get("bypass_image")),
                depth + 1,
            )
        if kind == "SeedGenerator":
            return resolve(args["seed"], depth + 1)
        if kind == "CustomCombo" and value[1] == 0:
            return resolve(args["choice"], depth + 1)
        if kind == "ClampFloat":
            x, low, high = [
                resolve(args[k], depth + 1) for k in ("value", "min", "max")
            ]
            if all(isinstance(a, (int, float)) for a in (x, low, high)):
                return min(max(x, low), high)
        if kind == "easy ifElse":
            test = resolve(args["boolean"], depth + 1)
            if isinstance(test, bool):
                return resolve(args["on_true" if test else "on_false"], depth + 1)
            return value
        if kind == "ImpactConditionalBranch":
            cond = resolve(args["cond"], depth + 1)
            if not isinstance(cond, bool):
                raise ValueError("Cannot resolve the active switch from this PNG")
            return resolve(args["tt_value" if cond else "ff_value"], depth + 1)
        if kind == "KSampler Config (rgthree)":
            return resolve(
                args[
                    ("steps_total", "refiner_step", "cfg", "sampler_name", "scheduler")[
                        value[1]
                    ]
                ],
                depth + 1,
            )
        if kind == "ComfyNumberConvert":
            number = resolve(args["value"], depth + 1)
            if isinstance(number, (int, float, str)) and value[1] == 1:
                return int(float(number))
        if kind == "StringReplace":
            text = resolve(args["string"], depth + 1)
            if isinstance(text, str) and all(
                isinstance(args.get(k), str) and len(args[k]) <= 1
                for k in ("find", "replace")
            ):
                return text.replace(args["find"], args["replace"])
        if kind == "JsonExtractString":
            text = resolve(args["json_string"], depth + 1)
            field = resolve(args["key"], depth + 1)
            if isinstance(text, str) and isinstance(field, str):
                data = json.loads(text)
                if isinstance(data, dict) and field in data:
                    return str(data[field])
        if kind in {"ComfySwitchNode", "LazySwitchKJ"}:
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
        if kind == "easy blocker":
            return resolve(args["in"], depth + 1)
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

    text_budget = 512

    def read_text(value, depth=0):
        nonlocal text_budget
        text_budget -= 1
        if text_budget < 0:
            return None
        if depth > 24:
            return None
        result = resolve(value)
        if isinstance(result, str):
            return result
        if runtime and isinstance(result, list):
            text = runtime(str(result[0]), result[1])
            if isinstance(text, str):
                return text
        if isinstance(result, list):
            source = nodes.get(str(result[0]), {})
            inputs = source.get("inputs", {})
            kind = source.get("class_type")
            if kind == "PreviewAny":
                return read_text(inputs.get("source"), depth + 1)
            if kind == "StringConcatenate":
                a = read_text(inputs.get("string_a"), depth + 1)
                if a is None:
                    return None
                b = read_text(inputs.get("string_b"), depth + 1)
                delimiter = inputs.get("delimiter", "")
                if (
                    b is not None
                    and isinstance(delimiter, str)
                    and len(a) + len(b) + len(delimiter) < 1000000
                ):
                    return a + delimiter + b
        return None

    def prompt(link):
        if not isinstance(link, list):
            return ""
        for _, kind, args in walk(
            link, ("conditioning", "positive" if link[1] == 0 else "negative")
        ):
            if kind == "ConditioningZeroOut":
                return ""
            if kind in {
                "CLIPTextEncode",
                "CLIPTextEncodeSDXL",
                "Krea2EditGroundedEncode",
                "TextEncodeBooguEdit",
                "TextEncodeQwenImage21",
                "TextEncodeQwenImageEditPlus",
                "SparkTextEncode",
                "MOSSAnyPaintEncode",
            }:
                text = read_text(
                    args.get("negative_prompt")
                    if kind in {"TextEncodeQwenImage21", "TextEncodeBooguEdit"}
                    and link[1] == 1
                    else args.get("text", args.get("text_g", args.get("prompt")))
                )
                if isinstance(text, str):
                    return text
        warnings.append("Prompt not available as literal text")
        return ""

    passes = []
    for key, kind, args in walk(
        nodes[save_id]["inputs"]["images"],
        ("samples", "latent_image", "image", "images", "pixels", "source", "image_in"),
    ):

        def linked(field, args=args):
            ref = resolve(args.get(field))
            return nodes[str(ref[0])]["inputs"] if isinstance(ref, list) else {}

        if kind in {"ByteDanceSeedreamNodeV3", "SparkArkImageGenerate", "SparkCLIImage"} and not passes:
            if kind == "SparkCLIImage":
                model = resolve(args.get("provider"))
                seed = None
                warnings.append("CLI provider only. Image model and seed unavailable.")
            elif kind == "SparkArkImageGenerate":
                if resolve(args.get("billing_route")) == "Agent Plan":
                    model = resolve(args.get("plan_model"))
                else:
                    model = resolve(args.get("endpoint_id"))
                if not isinstance(model, str) or not model.startswith(("dola-seedream-", "seedream-")):
                    model = "BytePlus ModelArk"
                seed = resolve(args.get("seed")) if resolve(args.get("send_seed")) is True else None
            else:
                model = resolve(args.get("model"))
                seed = resolve(args.get("model.seed"))
            provider = {
                "node": key,
                "model": model,
                "positive": read_text(args.get("prompt")) or "",
                "seed": seed,
            }
            if not isinstance(provider["model"], str):
                raise ValueError("Cannot resolve the provider model")
            if type(provider["seed"]) != int or provider["seed"] < 0:
                provider.pop("seed")
            warnings.append(
                "Sampler trace unavailable. Steps 0 is a compatibility marker."
            )
            if not provider["positive"]:
                warnings.append("Provider prompt unavailable")
            return {
                "save_node": save_id,
                "passes": [],
                "provider": provider,
                "warnings": warnings,
            }
        if kind == "SamplerCustomAdvanced":
            guider = linked("guider")
            schedule = linked("sigmas")
            args = {
                **args,
                "positive": guider.get("positive", guider.get("conditioning")),
                "negative": guider.get("negative"),
                "model": guider.get("model"),
                "cfg": guider.get("cfg"),
                "noise_seed": linked("noise").get("noise_seed"),
                "sampler_name": linked("sampler").get("sampler_name"),
                "scheduler": schedule.get(
                    "scheduler", nodes[str(args["sigmas"][0])]["class_type"]
                ),
                "steps": schedule.get("steps"),
            }
            if "denoise" in schedule:
                args["denoise"] = schedule["denoise"]
        elif kind == "MaskDetailerPipe":
            args = {**linked("basic_pipe"), **args}
        elif kind not in SAMPLERS and kind not in {"FaceDetailer", "DetailerForEach"}:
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
                if isinstance(v, list) or (v is None and k != "cfg"):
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
            if loader in {
                "Lora Loader (LoraManager)",
                "Power Lora Loader (rgthree)",
                "Lora Loader Stack (rgthree)",
            }:
                entries = inputs.get("loras", [])
                if isinstance(entries, dict):
                    entries = entries.get("__value__", [])
                if loader == "Power Lora Loader (rgthree)":
                    entries = [
                        v
                        for k, v in inputs.items()
                        if k.startswith("lora_") and isinstance(v, dict)
                    ]
                if loader == "Lora Loader Stack (rgthree)":
                    entries = [
                        {
                            "lora": v,
                            "strength": inputs.get("strength_" + k[5:]),
                            "on": True,
                        }
                        for k, v in inputs.items()
                        if k.startswith("lora_") and v not in ("None", None)
                    ]
                for entry in reversed(entries):
                    if not isinstance(entry, dict) or not entry.get(
                        "active", entry.get("on")
                    ):
                        continue
                    name = entry.get("name", entry.get("lora"))
                    try:
                        weight = float(entry["strength"])
                        clip = entry.get("clipStrength", entry.get("strengthTwo"))
                        if clip is not None:
                            clip = float(clip)
                        if (
                            not math.isfinite(weight)
                            or (clip is not None and not math.isfinite(clip))
                            or not basename(name)
                        ):
                            raise ValueError
                    except (KeyError, TypeError, ValueError):
                        warnings.append("Unresolved LoRA settings")
                        continue
                    if weight or clip:
                        stage["loras"].append(
                            {
                                "file": basename(name),
                                "weight": weight,
                                "clip": clip,
                                **(lookup("loras", name) if lookup else {}),
                            }
                        )
            model_fields = [
                ("ckpt_name", "checkpoints"),
                ("unet_name", "diffusion_models"),
            ]
            if loader == "GGUFLoaderKJ":
                model_fields.append(("model_name", "diffusion_models"))
            for field, category in model_fields:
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
    if "provider" in report:
        info = report["provider"]
        fields = [
            "Steps: 0",
            "Sampler trace: unavailable",
            f"Size: {size[0]}x{size[1]}",
            "Model: " + json.dumps(info["model"]),
            "Generator: ComfyUI",
        ]
        if "seed" in info:
            fields.append("Seed: " + str(info["seed"]))
        return (
            info["positive"]
            + "\n\nGeneration details\nProvider model · "
            + info["model"]
            + "\nNegative prompt: \n"
            + ", ".join(fields)
        )
    base = report["passes"][0]
    lines = [base["positive"], "", "Generation details"]
    hashes, resources = {}, {}
    for i, stage in enumerate(report["passes"], 1):
        seed = stage.get("seed", stage.get("noise_seed"))
        lines.append(
            f"Pass {i} · {stage['model'] or 'unknown model'} · {stage['sampler_name']} "
            f"· {stage['scheduler']} · {stage['steps']} steps"
            + (f" · CFG {stage['cfg']}" if stage["cfg"] is not None else "")
            + f" · seed {seed}"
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
    for key, value in report.get("connected_text", {}).items():
        if (
            value not in lines
            and value != base["negative"]
            and key
            not in (
                "positive_prompt",
                "negative_prompt",
                "base_positive",
                "base_negative",
                "refiner_positive",
                "refiner_negative",
            )
        ):
            lines.append(key.replace("_", " ") + " · " + value)
    sampler = SAMPLER_NAMES.get(base["sampler_name"], base["sampler_name"])
    fields = [
        f"Steps: {base['steps']}",
        f"Sampler: {sampler}",
        f"Schedule type: {base['scheduler']}",
        *([f"CFG scale: {base['cfg']}"] if base["cfg"] is not None else []),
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


def export(source, output, save_id=None, lookup=None, context=None, runtime=None):
    source, output = Path(source), Path(output)
    with source.open("rb") as stream:
        with Image.open(stream, formats=["PNG"]) as image:
            image.load()
            meta, size = image.text, image.size
        if not meta.get("prompt") or not meta.get("workflow"):
            raise ValueError("PNG needs native ComfyUI prompt and workflow metadata")
        if "parameters" in meta or "spark_civitai" in meta:
            raise ValueError("PNG already contains formatted metadata")
        report = trace(json.loads(meta["prompt"]), save_id, lookup, runtime)
        if context:
            if (
                report["passes"]
                and not report["passes"][-1]["positive"]
                and context.get("generation_prompt")
            ):
                report["passes"][-1]["positive"] = context["generation_prompt"]
            report["connected_text"] = {
                k: v for k, v in context.items() if isinstance(v, str) and v
            }
            for i, stage in enumerate(report["passes"]):
                prefix = "base_" if i == 0 else "refiner_"
                if i == 0 or i == len(report["passes"]) - 1:
                    for key in ("positive", "negative"):
                        value = context.get(prefix + key)
                        if i == len(report["passes"]) - 1:
                            value = value or context.get(key + "_prompt")
                        if isinstance(value, str) and value:
                            stage[key] = value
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
