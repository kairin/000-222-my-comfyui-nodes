"""Two-pass Civitai metadata saver for ComfyUI."""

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
    base.positive, base.negative, refiner.positive, refiner.negative = texts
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
        pass_summary("Pass 1 · Krea 2 Raw", base),
        pass_summary("Pass 2 · Krea 2 Turbo", refiner),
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


class CivitaiWorkflowSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "embed_workflow": ("BOOLEAN", {"default": True}),
            },
            "hidden": {
                "prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT",
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "parameters")
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def save_images(self, images, filename_prefix="ComfyUI", embed_workflow=True,
                    prompt=None, extra_pnginfo=None, unique_id=None, dynprompt=None):
        saver, _ = metadata_modules()
        height, width = images.shape[1:3]
        try:
            parameters = final_record(saver, unique_id, dynprompt, prompt, width, height)
        except Exception:
            log.exception("Could not trace Civitai metadata for saver %s", unique_id)
            parameters = minimal_record(width, height)
        writer = saver.SeeSeeCivitaiSaveImage()
        writer._build = lambda *_: parameters
        return writer.save_images(images, filename_prefix, embed_workflow, prompt,
                                  extra_pnginfo, unique_id, dynprompt)


NODE_CLASS_MAPPINGS = {
    "CivitaiTwoPassSave": CivitaiTwoPassSave,
    "CivitaiWorkflowSave": CivitaiWorkflowSave,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CivitaiTwoPassSave": "Save Two-Pass Image (Civitai Metadata)",
    "CivitaiWorkflowSave": "Save Image (Civitai Export)",
}
