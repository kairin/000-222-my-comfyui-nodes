"""Save the two-pass Krea workflow with Civitai-readable provenance."""
import json
import sys
from functools import cache

from comfy.cli_args import args


@cache
def metadata_tools():
    matches = [
        (name, module) for name, module in tuple(sys.modules.items())
        if name.endswith("ComfyUI-SeeSee-Civitai-Metadata.civitai_save")
    ]
    if len(matches) != 1:
        raise RuntimeError("The SeeSee Civitai Metadata node pack must be loaded.")
    name, saver = matches[0]
    formatter = sys.modules[name.rsplit(".", 1)[0] + ".a1111_format"]
    return saver, formatter


def parameters_for_image(saver, formatter, unique_id, dynprompt, prompt, width, height,
                         positive_prompt, negative_prompt, prompt_enhancer, first_prompt=None):
    adapter = saver._ComfyAdapter(dynprompt, prompt)

    def get_node(node_id):
        node = adapter.get_node(node_id)
        if node and node.get("class_type") == "LazySwitchKJ":
            inputs = node["inputs"]
            selected = graph.resolve_scalar(inputs["switch"], (bool,))
            if selected is None:
                raise ValueError("Could not resolve the active refinement model.")
            branch = "on_true" if selected else "on_false"
            return {**node, "inputs": {"model": inputs[branch]}}
        return node

    graph = saver.Graph(get_node, adapter.get_runtime, adapter.get_class, adapter.find_file)
    generation = saver.trace(graph, str(unique_id))
    if generation is None:
        raise ValueError("Could not identify the sampler for the saved image.")

    final = generation.final
    final.positive, final.negative = positive_prompt, negative_prompt
    if len(generation.passes) > 1 and first_prompt is not None:
        generation.base.positive = first_prompt
    for stage in generation.passes:
        if stage.steps is None or stage.cfg is None or stage.seed is None or stage.model is None:
            raise ValueError("Could not read the sampler settings or model for image metadata.")

    def resource_info(resource):
        # The byte hash attributes only the exact weights used to render the image.
        digest, _ = adapter.resource_info(resource)
        return digest, None

    parameters = saver.build_parameters(generation, width, height, resource_info)
    prefix, details = parameters.rsplit("\n", 1)
    fields = [f"Prompt enhancer: {formatter.quote(prompt_enhancer)}"] if prompt_enhancer else []
    for key in ("latent_image", "latent"):
        source = graph.inputs(generation.base.node_id).get(key)
        if not isinstance(source, (list, tuple)) or len(source) != 2:
            continue
        source_kind = graph.class_type(str(source[0]))
        if source_kind in {"EmptyLatentImage", "EmptySD3LatentImage"}:
            fields.append("process: txt2img")
        elif source_kind in {"VAEEncode", "VAEEncodeForInpaint"}:
            fields.append("process: img2img")
        break
    if len(generation.passes) > 1:
        fields.extend([
            f"Refiner prompt: {formatter.quote(final.positive)}",
            f"Refiner negative prompt: {formatter.quote(final.negative)}",
            f"Refiner CFG scale: {formatter.fmt_number(final.cfg)}",
            f"Refiner seed: {final.seed}",
            f"Refiner sampler: {formatter.quote(formatter.sampler_label(final.sampler))}",
            f"Refiner schedule type: {formatter.quote(formatter.scheduler_label(final.scheduler))}",
        ])
        digest, _ = resource_info(final.model)
        marker = ", Hashes: "
        if digest and final.model.filename != generation.base.model.filename and marker in details:
            before, block = details.rsplit(marker, 1)
            hashes = json.loads(block)
            hashes["refinermodel"] = digest
            details = before + marker + json.dumps(hashes, ensure_ascii=False)
    return prefix + "\n" + ", ".join([details, *fields])


class KreaCivitaiSaveImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "Krea2"}),
                "positive_prompt": ("STRING", {"forceInput": True}),
                "negative_prompt": ("STRING", {"forceInput": True}),
                "prompt_enhancer": ("STRING", {"forceInput": True}),
                "embed_workflow": ("BOOLEAN", {"default": True}),
            },
            "optional": {"first_prompt": ("STRING", {"forceInput": True})},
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

    def save_images(self, images, filename_prefix, positive_prompt, negative_prompt, prompt_enhancer,
                    embed_workflow=True, prompt=None, extra_pnginfo=None, unique_id=None, dynprompt=None, first_prompt=None):
        saver, formatter = metadata_tools()
        height, width = images.shape[1:3]
        parameters = parameters_for_image(
            saver, formatter, unique_id, dynprompt, prompt, width, height,
            positive_prompt, negative_prompt, prompt_enhancer, first_prompt,
        )
        writer = saver.SeeSeeCivitaiSaveImage()
        writer._build = lambda *_: parameters
        info = dict(extra_pnginfo or {})
        if prompt_enhancer and not args.disable_metadata:
            info["prompt_enhancement"] = {"model": prompt_enhancer}
        return writer.save_images(
            images, filename_prefix="Civitai/" + filename_prefix, embed_workflow=embed_workflow,
            prompt=prompt, extra_pnginfo=info, unique_id=unique_id, dynprompt=dynprompt,
        )


NODE_CLASS_MAPPINGS = {"KreaCivitaiSaveImage": KreaCivitaiSaveImage}
NODE_DISPLAY_NAME_MAPPINGS = {"KreaCivitaiSaveImage": "Save Krea Image (Civitai Metadata)"}
