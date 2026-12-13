"""Unified PNG and legacy two-pass savers for ComfyUI."""

import json
import logging
from pathlib import Path
import sys

import folder_paths
from PIL import Image

log = logging.getLogger(__name__)


def metadata_modules():
    suffix = "ComfyUI-SeeSee-Civitai-Metadata.civitai_save"
    for name, module in tuple(sys.modules.items()):
        if name.endswith(suffix):
            formatter = sys.modules[name.rsplit(".", 1)[0] + ".a1111_format"]
            return module, formatter
    raise RuntimeError("Install ComfyUI-SeeSee-Civitai-Metadata before using this saver.")


def process_label(graph, sampler_id):
    inputs = graph.inputs(sampler_id) if sampler_id is not None else {}
    for name in ("latent_image", "latent", "samples", "image", "images", "pixels"):
        link = inputs.get(name)
        if isinstance(link, (list, tuple)) and len(link) == 2:
            if graph.class_type(str(link[0])) in {"VAEEncode", "VAEEncodeForInpaint"}:
                return "img2img"
            break
    return "txt2img"


def minimal_record(width, height):
    # Civitai only reads this PNG parameters format when a Steps field is present.
    return (
        f"\nNegative prompt: \nSteps: 0, Size: {width}x{height}, Generator: ComfyUI, "
        "process: txt2img, Sampler trace: unavailable"
    )


def has_single_image_lineage(graph, node_id):
    seen = set()
    while node_id not in seen:
        seen.add(node_id)
        parents = set()
        for value in graph.inputs(node_id).values():
            if isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int):
                source = str(value[0])
                if graph.node(source) and graph.output_type(source, value[1]) in {"IMAGE", "LATENT", "*", None}:
                    parents.add((source, value[1]))
        if len(parents) > 1:
            return False
        if not parents:
            return True
        node_id, _ = parents.pop()
    return False


def final_record(saver, node_id, dynprompt, prompt, width, height):
    adapter = saver._ComfyAdapter(dynprompt, prompt)
    graph = saver.Graph(adapter.get_node, adapter.get_runtime, adapter.get_class, adapter.find_file)
    if not has_single_image_lineage(graph, str(node_id)):
        return minimal_record(width, height)
    generation = saver.trace(graph, str(node_id))
    if generation is None:
        return minimal_record(width, height)
    parameters = saver.build_parameters(generation, width, height, adapter.resource_info)
    return f"{parameters}, process: {process_label(graph, generation.base.node_id)}"


def parameters_for_image(saver, fmt, node_id, dynprompt, prompt, size, texts, caption_report):
    adapter = saver._ComfyAdapter(dynprompt, prompt)
    graph = saver.Graph(adapter.get_node, adapter.get_runtime, adapter.get_class, adapter.find_file)
    generation = saver.trace(graph, str(node_id))
    if generation is None or len(generation.passes) != 2:
        raise ValueError("Expected two samplers upstream of the final image.")

    base, refiner = generation.passes
    base.positive, base.negative, refiner.positive, refiner.negative = (
        value or original for value, original in zip(texts, (base.positive, base.negative, refiner.positive, refiner.negative))
    )
    if any(None in (stage.model, stage.steps, stage.cfg, stage.seed) for stage in generation.passes):
        raise ValueError("Could not trace the model or settings of both samplers.")

    def resource_info(resource):
        digest, _ = adapter.resource_info(resource)
        return digest, None

    parameters = saver.build_parameters(generation, *size, resource_info)
    head, details = parameters.rsplit("\n", 1)
    marker = ", Hashes: "
    if marker in details and refiner.model.filename != base.model.filename:
        details, hashes = details.rsplit(marker, 1)
        hashes = json.loads(hashes)
        digest, _ = resource_info(refiner.model)
        if digest:
            hashes["refinermodel"] = digest
        details += marker + json.dumps(hashes, ensure_ascii=False)

    def lora_weights(stage):
        return json.dumps([{"name": lora.name, "strength": lora.weight} for lora in stage.loras],
                          ensure_ascii=False, separators=(",", ":"))

    extra = [
        "Engine: ComfyUI",
        f"Pass 1 denoising strength: {fmt.fmt_number(base.denoise)}",
        f"Pass 1 LoRAs: {lora_weights(base)}",
        f"Pass 2 LoRAs: {lora_weights(refiner)}",
        f"Refiner prompt: {fmt.quote(refiner.positive)}",
        f"Refiner negative prompt: {fmt.quote(refiner.negative)}",
        f"Refiner CFG scale: {fmt.fmt_number(refiner.cfg)}",
        f"Refiner seed: {refiner.seed}",
        f"Refiner sampler: {fmt.quote(fmt.sampler_label(refiner.sampler))}",
        f"Refiner schedule type: {fmt.quote(fmt.scheduler_label(refiner.scheduler))}",
    ]
    extra.append(f"process: {process_label(graph, base.node_id)}")
    enhancer = ""
    if caption_report:
        report = json.loads(caption_report)
        if report.get("model") and not report.get("skipped"):
            enhancer = report["model"]
            extra.append(f"Prompt enhancer: {fmt.quote(enhancer)}")

    def pass_summary(label, stage):
        def hash_for(resource):
            digest, _ = resource_info(resource)
            return digest or "unavailable"

        loras = [
            f"  {lora.name} × {fmt.fmt_number(lora.weight)} [{hash_for(lora)}]"
            for lora in stage.loras
        ]
        return "\n".join([
            label,
            f"Model  {stage.model.name} [{hash_for(stage.model)}]",
            f"Steps  {stage.steps}    CFG  {fmt.fmt_number(stage.cfg)}    Seed  {stage.seed}",
            f"Sampler  {stage.sampler}    Scheduler  {stage.scheduler}",
            f"Denoise  {fmt.fmt_number(stage.denoise)}    Size  {size[0]} × {size[1]}",
            "LoRAs (model strength and SHA-256 prefix)", *loras,
            "", "Positive prompt", stage.positive, "", "Negative prompt", stage.negative,
        ])

    parameters = head + "\n" + ", ".join([details, *extra])
    return parameters, (
        f"Prompt enhancer  {enhancer or 'unavailable'}\n\n{base.positive}",
        pass_summary("Pass 1", base),
        pass_summary("Pass 2", refiner),
    )


class CivitaiTwoPassSave:
    @classmethod
    def INPUT_TYPES(cls):
        text = ("STRING", {"forceInput": True})
        return {
            "required": {
                "images": ("IMAGE",),
                "base_positive": text,
                "base_negative": text,
                "refiner_positive": text,
                "refiner_negative": text,
                "filename_prefix": ("STRING", {"default": "Civitai/Krea2_demo"}),
                "embed_workflow": ("BOOLEAN", {"default": False}),
            },
            "optional": {"caption_report": text},
            "hidden": {
                "prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT",
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("enhancer", "pass 1", "pass 2", "saved PNG parameters")
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def save_images(self, images, base_positive, base_negative, refiner_positive, refiner_negative,
                    filename_prefix, embed_workflow, caption_report=None, prompt=None,
                    extra_pnginfo=None, unique_id=None, dynprompt=None):
        saver, fmt = metadata_modules()
        height, width = images.shape[1:3]
        texts = base_positive, base_negative, refiner_positive, refiner_negative
        try:
            parameters, panels = parameters_for_image(
                saver, fmt, unique_id, dynprompt, prompt, (width, height), texts, caption_report,
            )
        except Exception:
            log.exception("Could not trace Civitai metadata for saver %s", unique_id)
            parameters = minimal_record(width, height)
            panels = ("Sampler metadata unavailable. The PNG contains a minimal Civitai record.",) * 3

        writer = saver.SeeSeeCivitaiSaveImage()
        writer._build = lambda *_: parameters
        result = writer.save_images(images, filename_prefix, embed_workflow, prompt,
                                    extra_pnginfo, unique_id, dynprompt)
        files = result["ui"]["images"]
        output_dir = Path(folder_paths.get_output_directory())
        summaries = []
        for entry in files:
            location = Path(entry["subfolder"]) / entry["filename"]
            with Image.open(output_dir / location) as image:
                saved = image.text.get("parameters")
            summaries.append(f"{location.as_posix()}\n\n" + (
                saved or "Saved without Civitai parameters. Check the ComfyUI server log."
            ))
        return {"ui": result["ui"], "result": (*panels, "\n\n".join(summaries))}


def _selected_branch(inputs):
    names = inputs.get("branch_names")
    if isinstance(names, dict):
        names = names.get("__value__")
    selected = inputs.get("branch")
    if not isinstance(names, (list, tuple)) or not isinstance(selected, str) or selected not in names:
        return None
    slot = f"branch{names.index(selected)}"
    nested = inputs.get("autogrow")
    return inputs.get(f"autogrow.{slot}", nested.get(slot) if isinstance(nested, dict) else None)


def _trace_inputs(prompt, node_id):
    """Resolve named branches on contributing paths in a private tracing copy."""
    graph = dict(prompt or {})
    pending = [str(node_id)]
    visited = set()
    changed = False
    while pending:
        key = pending.pop()
        if key in visited or key not in graph:
            continue
        visited.add(key)
        inputs = graph[key].get("inputs", {})
        updates = {}
        for name, original in inputs.items():
            link = original
            seen = set()
            while (isinstance(link, (list, tuple)) and len(link) == 2
                   and isinstance(link[0], (str, int)) and isinstance(link[1], int)):
                parent = str(link[0])
                if parent in seen:
                    break
                seen.add(parent)
                node = graph.get(parent, {})
                args = node.get("inputs", {})
                kind = node.get("class_type")
                if kind == "BranchNode":
                    selected = _selected_branch(args)
                elif kind == "ComfySwitchNode":
                    choice = args.get("switch")
                    if isinstance(choice, (list, tuple)) and len(choice) == 2 and choice[1] == 0:
                        source = graph.get(str(choice[0]), {})
                        if source.get("class_type") == "PrimitiveBoolean":
                            choice = source.get("inputs", {}).get("value")
                    if not isinstance(choice, bool):
                        break
                    selected = args.get("on_true" if choice else "on_false")
                elif kind == "easy imageIndexSwitch" and isinstance(args.get("index"), int):
                    selected = args.get(f"image{args['index']}")
                elif kind == "SparkDownscaleLongestSide1536" and key == str(node_id) and name == "images":
                    selected = args.get("image")
                else:
                    pending.append(parent)
                    break
                if selected is None:
                    break
                link = selected
            if link is not original:
                updates[name] = link
        if updates:
            graph[key] = {**graph[key], "inputs": {**inputs, **updates}}
            changed = True
    return graph, changed


def _lora_settings(graph, stage):
    """Read loader settings without requiring a file lookup or registry match."""
    import re

    rows = []
    seen = set()

    def resolve(value):
        if isinstance(value, (tuple, list)):
            return graph.resolve_scalar(value)
        return value

    def add(name, model, clip=None, settings=None):
        name, model, clip = map(resolve, (name, model, clip))
        if not isinstance(name, str) or name.strip().lower() in ("", "none", "disabled"):
            return
        if model == 0 and not clip:
            return
        name = " ".join(name.replace("\\", "/").split("/")[-1].split())
        name = re.sub(r"(?i)negative prompt:", "negative prompt :", name)
        name = name.replace("<", "‹").replace(">", "›")
        values = [f"model {model if isinstance(model, (int, float)) else 'unknown'}"]
        if isinstance(clip, (int, float)):
            values.append(f"CLIP {clip}")
        for key in ("start_percent", "end_percent", "start", "end", "lbw", "curve"):
            value = (settings or {}).get(key)
            if isinstance(value, (int, float)) or (
                isinstance(value, str) and re.fullmatch(r"[\w., +%()\[\]-]{1,200}", value)
            ):
                values.append(f"{key} {value}")
        rows.append((name, ", ".join(values)))

    def stack(entries):
        if isinstance(entries, dict):
            entries = entries.get("__value__", [entries])
        if not isinstance(entries, (list, tuple)):
            return
        for item in entries:
            if isinstance(item, dict):
                if not item.get("active", item.get("on", True)):
                    continue
                model = item.get("strength", item.get("model_strength"))
                clip = item.get("clipStrength", item.get("strengthTwo", item.get("clip_strength")))
                add(item.get("name") or item.get("lora") or item.get("path"),
                    model, model if clip is None else clip, item)
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                add(item[0], item[1], item[2] if len(item) > 2 else None)

    def visit(node_id):
        if node_id in seen or len(seen) >= 300:
            return
        seen.add(node_id)
        inputs = graph.inputs(node_id)
        kind = graph.class_type(node_id) or ""
        if kind == "LazySwitchKJ":
            choice = graph.resolve_scalar(inputs.get("switch"), (bool,))
            if choice is None:
                return
            inputs = {"model": inputs.get("on_true" if choice else "on_false")}
        for key in ("guider", "model", "lora_stack", "positive", "negative", "conditioning", "clip"):
            link = inputs.get(key)
            if isinstance(link, (list, tuple)) and len(link) == 2 and isinstance(link[1], int):
                if key == "lora_stack":
                    entries = graph.resolve(link)
                    if isinstance(entries, (list, tuple)):
                        stack(entries)
                        continue
                visit(str(link[0]))
        if "lora" not in kind.lower() or inputs.get("bypass") is True or inputs.get("enabled") is False:
            return
        if "lora_name" in inputs:
            strength = next((inputs[k] for k in ("strength_model", "strength", "model_strength",
                            "lora_strength", "lora_weight", "weight") if k in inputs), None)
            add(inputs["lora_name"], strength, inputs.get("strength_clip", inputs.get("clip_strength")), inputs)
        for key, value in inputs.items():
            if key == "loras" or (key.lower().startswith("lora") and isinstance(value, dict)):
                stack(value)
            elif re.fullmatch(r"lora_\d+", key) and isinstance(value, str):
                strength = inputs.get(key.replace("lora_", "strength_"))
                add(value, strength, strength)

    visit(str(stage.node_id))
    # Keep other loader types recognized by the installed ComfyUI tracer.
    known = {Path(name).stem.casefold() for name, _ in rows} | {name.casefold() for name, _ in rows}
    for resource in stage.loras:
        if resource.name.casefold() not in known:
            add(resource.filename, resource.weight)
    return rows


def _prompt_loras(saver, graph_data, dynamic, node_id, parameters):
    adapter = saver._ComfyAdapter(dynamic, graph_data)
    graph = saver.Graph(adapter.get_node, adapter.get_runtime, adapter.get_class, adapter.find_file)
    if not has_single_image_lineage(graph, str(node_id)):
        return parameters
    generation = saver.trace(graph, str(node_id))
    if not generation:
        return parameters
    stages = [_lora_settings(graph, stage) for stage in generation.passes]
    positive, marker, rest = parameters.rpartition("\nNegative prompt: ")
    if not marker or not any(stages):
        return parameters
    if all(rows == stages[0] for rows in stages):
        stages = stages[:1]
    lines = ["LoRAs used (in application order)"]
    for index, rows in enumerate(stages, 1):
        if len(stages) > 1:
            lines.append(f"Pass {index}" if rows else f"Pass {index} — no LoRAs detected")
        lines.extend(f"{n}. {name} — {settings}" for n, (name, settings) in enumerate(rows, 1))
    return positive + ("\n\n" if positive else "") + "\n".join(lines) + marker + rest


def _helper(node_type):
    from nodes import NODE_CLASS_MAPPINGS as installed

    cls = installed.get(node_type)
    if cls is None:
        raise ValueError(f"Install the package that provides {node_type} to use this profile.")
    return sys.modules[cls.__module__]


class CivitaiWorkflowSave:
    PROFILES = ["Auto", "Civitai", "Two-pass", "Krea", "llama.cpp", "Seedream catalog"]

    @classmethod
    def INPUT_TYPES(cls):
        text = ("STRING", {"default": "", "multiline": True})
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "embed_workflow": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "profile": (cls.PROFILES, {"default": "Auto"}),
                "positive_prompt": text,
                "negative_prompt": text,
                "refiner_positive": text,
                "refiner_negative": text,
                "prompt_enhancer": ("STRING", {"default": ""}),
                "model": ("STRING", {"default": ""}),
                "row": ("INT", {"default": 1, "min": 1, "max": 4}),
                "pass_name": (["first_pass", "refined", "face_detail"],),
                **{k: ("STRING", {"forceInput": True}) for k in (
                    "generated_text", "generation_prompt", "first_prompt", "caption_report", "catalog_prefix", "metadata_json"
                )},
            },
            "hidden": {
                "prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT",
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("images", "parameters", "saved_path", "all_paths", "details", "enhancer", "pass_1", "pass_2")
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image"
    DESCRIPTION = ("Save one PNG per image. Auto selects the metadata format from the supplied inputs. "
                   "Catalog prefixes override the filename prefix. Workflow embedding is independent of PNG parameters.")

    def save_images(self, *args, **kwargs):
        return _write_prepared(self.prepare(*args, **kwargs))

    def prepare(self, images, filename_prefix="ComfyUI", embed_workflow=True,
                    prompt=None, extra_pnginfo=None, unique_id=None, dynprompt=None,
                    profile="Auto", positive_prompt="", negative_prompt="", refiner_positive="",
                    refiner_negative="", prompt_enhancer="", model="", generated_text=None,
                    generation_prompt=None, first_prompt=None, caption_report=None, catalog_prefix=None,
                    row=1, pass_name="first_pass", metadata_json=None):
        from comfy.cli_args import args

        if profile not in self.PROFILES:
            raise ValueError("Unknown image metadata profile.")
        if profile == "Auto":
            if refiner_positive or refiner_negative or caption_report:
                profile = "Two-pass"
            elif prompt_enhancer:
                profile = "Krea"
            elif model or generated_text or generation_prompt:
                profile = "llama.cpp"
            elif catalog_prefix:
                profile = "Seedream catalog"
            else:
                profile = "Civitai"

        saver, fmt = metadata_modules()
        height, width = images.shape[1:3]
        graph, changed = _trace_inputs(prompt, unique_id)
        dynamic = None if changed else dynprompt
        prefix = catalog_prefix or filename_prefix
        if profile == "Seedream catalog" and not catalog_prefix and prefix == "ComfyUI":
            prefix = "Seedream/Folder Catalog/ComfyUI"
        if profile == "Krea" and not catalog_prefix and not prefix.startswith("Civitai/"):
            prefix = "Civitai/" + prefix
        panels = ("", "", "")
        info = dict(extra_pnginfo or {}) if embed_workflow else {}
        info.pop("parameters", None)
        # Keep user data separate from workflow, parameters and profile-owned fields.
        if metadata_json is not None and not args.disable_metadata:
            try:
                fields = json.loads(metadata_json)
                if not isinstance(fields, dict):
                    raise ValueError
                json.dumps(fields, allow_nan=False)
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError("metadata_json must contain a valid JSON object. Check the input pattern.") from exc
            info["spark_metadata"] = fields
        warnings = []
        positive = positive_prompt or generation_prompt or generated_text or ""
        if prompt_enhancer:
            info["prompt_enhancement"] = {"model": prompt_enhancer}
        if caption_report:
            info["caption_report"] = caption_report
        llama_parameters = None
        if profile == "llama.cpp" or model or generated_text or generation_prompt:
            info["llama_cpp"] = {"model": model, "row": row, "pass": pass_name, "generated_text": generated_text}
            try:
                info["generation_metadata"], llama_parameters = _helper("LlamaCppSaveImage").build_metadata(
                    graph, unique_id, width, height, generated_text, generation_prompt or positive_prompt or None,
                    first_prompt,
                )
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                warnings.append(f"llama.cpp trace unavailable: {exc}")
                info["generation_metadata"] = {"positive_prompt": positive, "first_pass_prompt": first_prompt}

        parameters = None
        try:
            if profile == "Two-pass":
                texts = (positive, negative_prompt, refiner_positive, refiner_negative)
                parameters, panels = parameters_for_image(
                    saver, fmt, unique_id, dynamic, graph, (width, height), texts, caption_report
                )
            elif profile == "Krea":
                parameters = _helper("KreaCivitaiSaveImage").parameters_for_image(
                    saver, fmt, unique_id, dynamic, graph, width, height,
                    positive, negative_prompt, prompt_enhancer, first_prompt,
                )
            elif profile == "llama.cpp" and llama_parameters:
                parameters = llama_parameters.replace("\nNegative prompt: \n", f"\nNegative prompt: {negative_prompt}\n")
        except Exception as exc:
            warnings.append(f"{profile} metadata incomplete: {exc}")

        if not parameters:
            try:
                parameters = final_record(saver, unique_id, dynamic, graph, width, height)
            except Exception:
                parameters = minimal_record(width, height)
            if "Sampler trace: unavailable" in parameters:
                warnings.append("Sampler trace unavailable")
            if positive or negative_prompt:
                head, sep, tail = parameters.rpartition("\nNegative prompt: ")
                if sep and "\n" in tail:
                    negative, details = tail.rsplit("\n", 1)
                    parameters = f"{positive or head}\nNegative prompt: {negative_prompt or negative}\n{details}"
            if refiner_positive or refiner_negative:
                parameters += (f", Refiner prompt: {fmt.quote(refiner_positive)}, "
                               f"Refiner negative prompt: {fmt.quote(refiner_negative)}")
            if prompt_enhancer:
                parameters += f", Prompt enhancer: {fmt.quote(prompt_enhancer)}"

        if args.disable_metadata:
            parameters = ""
            warnings.append("Server metadata disabled")
        else:
            try:
                parameters = _prompt_loras(saver, graph, dynamic, unique_id, parameters)
            except Exception as exc:
                warnings.append(f"LoRA prompt list unavailable: {exc}")
        return (images, prefix, embed_workflow, info, parameters, profile, warnings, panels,
                prompt if embed_workflow else None, unique_id)


def _write_prepared(packet):
    from comfy.cli_args import args

    (images, prefix, embed_workflow, info, parameters, profile, warnings, panels,
     prompt, unique_id) = packet
    height, width = images.shape[1:3]
    saver, _ = metadata_modules()
    writer = saver.SeeSeeCivitaiSaveImage()
    writer._build = lambda *_: parameters
    saved = writer.save_images(images, prefix, bool(info) or embed_workflow,
                               prompt if embed_workflow else None, info, unique_id, None)
    paths = [(Path(f["subfolder"]) / f["filename"]).as_posix() for f in saved["ui"]["images"]]
    details = json.dumps({"profile": profile, "size": [width, height], "files": paths,
                          "workflow": embed_workflow and not args.disable_metadata,
                          "warnings": warnings}, ensure_ascii=False)
    saved["result"] = (images, parameters, paths[0], json.dumps(paths, ensure_ascii=False), details, *panels)
    return saved


class SparkInspectImage:
    CATEGORY = "Spark/Image"
    FUNCTION = "inspect_image"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report_json",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)}, "hidden": {
            "unique_id": "UNIQUE_ID", "prompt": "PROMPT", "dynprompt": "DYNPROMPT"}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Graph settings can change even when the resulting pixels are cached.
        return float("nan")

    def inspect_image(self, images, unique_id, prompt=None, dynprompt=None):
        saver, _ = metadata_modules()
        data, changed = _trace_inputs(prompt, unique_id)
        adapter = saver._ComfyAdapter(None if changed else dynprompt, data)
        graph = saver.Graph(adapter.get_node, adapter.get_runtime, adapter.get_class, adapter.find_file)
        stages = []
        report = {"width": int(images.shape[2]), "height": int(images.shape[1]),
                  "batch_size": int(images.shape[0]), "passes": stages}
        try:
            generation = saver.trace(graph, str(unique_id)) if has_single_image_lineage(graph, str(unique_id)) else None
            if generation:
                for stage in generation.passes:
                    stages.append({
                        "node_id": str(stage.node_id), "model": getattr(stage.model, "name", None),
                        "model_file": getattr(stage.model, "filename", None),
                        "model_category": getattr(stage.model, "category", None),
                        "seed": stage.seed, "steps": stage.steps, "cfg": stage.cfg,
                        "sampler": stage.sampler, "scheduler": stage.scheduler, "denoise": stage.denoise,
                        "positive": stage.positive, "negative": stage.negative,
                        "loras": [{"file": name, "settings": settings}
                                  for name, settings in _lora_settings(graph, stage)],
                    })
            json.dumps(stages, allow_nan=False)
        except Exception:
            log.warning("Incomplete generation trace for image input %s", unique_id, exc_info=True)
            stages.clear()
        # Native JsonExtractString reads top-level keys. Never guess from a previous pass.
        report["primary_model_file"] = stages[-1]["model_file"] if stages else None
        report["pass_count"] = len(stages)
        report["trace"] = "available" if stages else "unavailable"
        return (json.dumps(report, ensure_ascii=False),)


class SparkPrepareImage(CivitaiWorkflowSave):
    FUNCTION = "pack"
    OUTPUT_NODE = False
    RETURN_TYPES = ("SPARK_IMAGE_OUTPUT",)
    RETURN_NAMES = ("prepared_image",)
    DESCRIPTION = "Bundle the image and metadata for Save Image (Prepared). No file is written here."

    @classmethod
    def INPUT_TYPES(cls):
        spec = super().INPUT_TYPES()
        spec["optional"]["profile"] = ("STRING", {"forceInput": True})
        return spec

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def pack(self, **kwargs):
        return (self.prepare(**kwargs),)


class SparkSavePreparedImage:
    CATEGORY = "Spark/Image"
    FUNCTION = "write"
    OUTPUT_NODE = True
    RETURN_TYPES = ()
    DESCRIPTION = "Write the prepared PNG files and show their previews."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prepared_image": ("SPARK_IMAGE_OUTPUT",)}}

    def write(self, prepared_image):
        saved = _write_prepared(prepared_image)
        saved["ui"]["spark_details"] = [saved["result"][4]]
        return {"ui": saved["ui"], "result": ()}


NODE_CLASS_MAPPINGS = {
    "SparkInspectImage": SparkInspectImage,
    "SparkPrepareImage": SparkPrepareImage,
    "SparkSavePreparedImage": SparkSavePreparedImage,
    "CivitaiTwoPassSave": CivitaiTwoPassSave,
    "CivitaiWorkflowSave": CivitaiWorkflowSave,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SparkInspectImage": "Inspect Image Generation",
    "SparkPrepareImage": "Prepare Image Metadata",
    "SparkSavePreparedImage": "Save Image (Prepared)",
    "CivitaiTwoPassSave": "Save Two-Pass Image (Civitai Metadata)",
    "CivitaiWorkflowSave": "Save Image (Unified)",
}
