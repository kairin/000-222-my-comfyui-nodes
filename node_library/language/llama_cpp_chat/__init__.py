import base64
import io
import json
import logging
import os
import re
import time

import numpy as np
import requests
from aiohttp import ClientError, ClientSession, ClientTimeout, web
from comfy_api.latest import io as comfy_io
from comfy_api.latest import ui
from comfy_execution.graph import ExecutionBlocker
from nodes import SaveImage
from PIL import Image
from server import PromptServer

from .generation_metadata import build_metadata, write_png_text
from .ideogram_encode import LlamaCppIdeogramEncode
from .model_inventory import (
    DEFAULT,
    INHERIT,
    SERVER,
    available_models,
    editor_inventory,
    fetch_models,
    inventory,
    model_status,
    validate_model,
)

WEB_DIRECTORY = "./web"


@PromptServer.instance.routes.get("/llama-benchmark/models")
async def benchmark_models(request):
    try:
        async with (
            ClientSession(timeout=ClientTimeout(total=3), trust_env=False) as session,
            session.get(f"{SERVER}/v1/models", allow_redirects=False) as response,
        ):
            response.raise_for_status()
            data = await response.json()
        return web.json_response(editor_inventory(inventory(data)), headers={"Cache-Control": "no-store"})
    except (ClientError, TimeoutError, KeyError, TypeError, ValueError):
        return web.json_response({"error": "Cannot reach the llama.cpp router."}, status=503)


class SparkPromptModels:
    CATEGORY = "text/llama.cpp"
    FUNCTION = "select"
    RETURN_TYPES = ("STRING",) * 3
    RETURN_NAMES = ("description_model", "enhancement_model", "final_model")

    @classmethod
    def INPUT_TYPES(cls):
        try:
            info = editor_inventory(fetch_models())
        except (requests.RequestException, TypeError, ValueError):
            info = {"models": [], "vision_models": []}
        choices = [entry["id"] for entry in info["models"]]
        return {"required": {
            "default_model": (list(dict.fromkeys([DEFAULT, *choices])), {"default": DEFAULT}),
            "description_model": ([INHERIT, *info["vision_models"]],),
            "enhancement_model": ([INHERIT, *choices],),
            "final_model": ([INHERIT, *choices],),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, default_model=None, description_model=None, enhancement_model=None, final_model=None):
        # Validate at the consuming node so unused stages never block generation.
        return True

    def select(self, default_model, description_model, enhancement_model, final_model):
        return tuple(default_model if value == INHERIT else value
                     for value in (description_model, enhancement_model, final_model))


class LlamaCppChat(comfy_io.ComfyNode):
    SERVER = SERVER
    available_models = staticmethod(available_models)
    validate_model = staticmethod(validate_model)

    @classmethod
    def validate_inputs(cls, model=None):
        # A wired benchmark or stage selection supersedes this local combo.
        return True


    @classmethod
    def define_schema(cls):
        return comfy_io.Schema(
            node_id="LlamaCppChat",
            display_name="llama.cpp Chat (Model Select)",
            category="text/llama.cpp",
            description="Send text and an optional image to a model available on the local llama.cpp server.",
            not_idempotent=True,
            inputs=[
                comfy_io.Combo.Input("model", options=available_models()),
                comfy_io.String.Input("prompt", multiline=True, default="Describe the image in detail."),
                comfy_io.String.Input("instructions", multiline=True, default="Answer the user's request accurately."),
                comfy_io.Int.Input("max_tokens", default=512, min=1, max=8192),
                comfy_io.Float.Input("temperature", default=0.4, min=0.0, max=2.0, step=0.05),
                comfy_io.Image.Input("image", optional=True),
                comfy_io.Int.Input("max_continuations", default=3, min=0, max=10, optional=True, tooltip="Additional requests if a response reaches max_tokens. Set to 0 to disable."),
                comfy_io.String.Input("wait_for", force_input=True, optional=True, tooltip="Connect another node's response to run after it finishes. Its text is not included in this request."),
                comfy_io.String.Input("benchmark_model", force_input=True, optional=True, tooltip="Model selected by the benchmark control; overrides this node's model dropdown."),
            ],
            outputs=[comfy_io.String.Output("response"), comfy_io.String.Output("timing")],
        )

    @classmethod
    def execute(cls, model, prompt, instructions, max_tokens, temperature, image=None, max_continuations=3, wait_for=None, benchmark_model=None):
        if benchmark_model == "Skip":
            return comfy_io.NodeOutput("Skipped", json.dumps({"model": "Skipped", "skipped": True}))
        if benchmark_model is not None:
            model = benchmark_model
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            if len(image) != 1:
                raise ValueError("Connect one image at a time.")
            pixels = (image[0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            picture = Image.fromarray(pixels).convert("RGB")
            with io.BytesIO() as buf:
                picture.save(buf, format="PNG")
                encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
        messages = []
        if instructions.strip():
            messages.append({"role": "system", "content": instructions})
        messages.append({"role": "user", "content": content})
        parts = []
        with requests.Session() as session:
            session.trust_env = False
            load_start = time.monotonic()
            models_response = session.get(f"{SERVER}/v1/models", timeout=5)
            models_response.raise_for_status()
            models = inventory(models_response.json())
            validate_model(model, vision_required=image is not None, models=models)
            was_loaded = model_status(models[model]) == "loaded"
            if not was_loaded:
                load_response = session.post(f"{SERVER}/models/load", json={"model": model}, timeout=(3, 30), allow_redirects=False)
                load_response.raise_for_status()
                deadline = time.monotonic() + 600
                while True:
                    status_response = session.get(f"{SERVER}/v1/models", timeout=5)
                    status_response.raise_for_status()
                    payload = status_response.json()
                    rows = payload.get("data") if isinstance(payload, dict) else None
                    item = (
                        next((row for row in rows if isinstance(row, dict) and row.get("id") == model), None)
                        if isinstance(rows, list)
                        else None
                    )
                    status = model_status(item)
                    if status == "loaded":
                        break
                    if status in ("error", "failed") or time.monotonic() >= deadline:
                        raise RuntimeError(f"Model {model} did not load (status: {status}).")
                    time.sleep(0.5)
            load_seconds = time.monotonic() - load_start
            generation_start = time.monotonic()
            for attempt in range(max_continuations + 1):
                response = session.post(
                    f"{SERVER}/v1/chat/completions",
                    json={"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": "none"},
                    timeout=(3, 600),
                    allow_redirects=False,
                )
                if not response.ok:
                    raise RuntimeError(f"llama.cpp returned HTTP {response.status_code}: {response.text[:1000]}")
                choice = response.json()["choices"][0]
                text = choice["message"].get("content") or ""
                if not text.strip():
                    raise RuntimeError("The model returned no text. Try increasing max_tokens.")
                parts.append(text.strip())
                if choice.get("finish_reason") != "length":
                    break
                if attempt == max_continuations:
                    logging.getLogger(__name__).warning("llama.cpp response reached the continuation limit and may be incomplete.")
                    break
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content": "Continue exactly where you stopped. Do not repeat earlier text."})
        timing = json.dumps({"model": model, "already_loaded": was_loaded, "load_seconds": load_seconds, "response_seconds": time.monotonic() - generation_start})
        return comfy_io.NodeOutput(" ".join(parts), timing)


def format_timing(raw):
    timing = json.loads(raw)
    if timing.get("skipped"):
        return "Skipped"
    load = "already loaded" if timing["already_loaded"] else f"{timing['load_seconds']:.1f} s"
    return f"{timing['model']}\nLoad: {load}\nResponse: {timing['response_seconds']:.1f} s"


class LlamaCppBenchmarkControl(comfy_io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = ["Skip"] + available_models()
        defaults = ["krea-qwen27b", "joycaption-q4", "joycaption-iq4", "joycaption-f16"]
        return comfy_io.Schema(
            node_id="LlamaCppBenchmarkControl",
            display_name="llama.cpp Benchmark Control",
            category="text/llama.cpp",
            inputs=[comfy_io.Combo.Input(f"row_{i}", options=options, default=model if model in options else "Skip") for i, model in enumerate(defaults, 1)],
            outputs=[comfy_io.String.Output(f"row_{i}") for i in range(1, 5)],
        )

    @classmethod
    def execute(cls, row_1, row_2, row_3, row_4):
        return comfy_io.NodeOutput(row_1, row_2, row_3, row_4)


class LlamaCppModelTiming(comfy_io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return comfy_io.Schema(
            node_id="LlamaCppModelTiming",
            display_name="llama.cpp Model Timing",
            category="text/llama.cpp",
            is_output_node=True,
            not_idempotent=True,
            inputs=[comfy_io.String.Input("timing", force_input=True)],
            outputs=[comfy_io.String.Output("timing")],
        )

    @classmethod
    def execute(cls, timing):
        return comfy_io.NodeOutput(timing, ui=ui.PreviewText(format_timing(timing)))


class LlamaCppSelectPrompt(comfy_io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return comfy_io.Schema(
            node_id="LlamaCppSelectPrompt",
            display_name="Choose llama.cpp Response for Krea",
            category="text/llama.cpp",
            inputs=[
                comfy_io.Combo.Input("row", options=["Row 1", "Row 2", "Row 3", "Row 4"], default="Row 1"),
                *[comfy_io.String.Input(f"response_{i}", force_input=True) for i in range(1, 5)],
            ],
            outputs=[comfy_io.String.Output("prompt")],
        )

    @classmethod
    def execute(cls, row, response_1, response_2, response_3, response_4):
        prompt = {"Row 1": response_1, "Row 2": response_2, "Row 3": response_3, "Row 4": response_4}[row]
        if prompt == "Skipped":
            raise ValueError(f"{row} is skipped. Choose an active model row for Krea.")
        return comfy_io.NodeOutput(prompt)


class LlamaCppKreaRowPrompt(comfy_io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return comfy_io.Schema(
            node_id="LlamaCppKreaRowPrompt",
            display_name="Krea Prompt for Benchmark Row",
            category="text/llama.cpp",
            inputs=[comfy_io.String.Input("response", force_input=True), comfy_io.String.Input("timing", force_input=True)],
            outputs=[comfy_io.String.Output("prompt")],
        )

    @classmethod
    def execute(cls, response, timing):
        if json.loads(timing).get("skipped"):
            return comfy_io.NodeOutput(ExecutionBlocker(None))
        return comfy_io.NodeOutput(response)


class LlamaCppImageNames(comfy_io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return comfy_io.Schema(
            node_id="LlamaCppImageNames",
            display_name="Krea Image Names by Model",
            category="text/llama.cpp",
            inputs=[comfy_io.String.Input("model", force_input=True), comfy_io.Int.Input("row", default=1, min=1, max=4)],
            outputs=[comfy_io.String.Output("first_pass"), comfy_io.String.Output("refined"), comfy_io.String.Output("face_detail")],
        )

    @classmethod
    def execute(cls, model, row):
        safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._") or "model"
        prefix = f"Krea2_row{row}_{safe_model}"
        return comfy_io.NodeOutput(f"{prefix}_first_pass", f"{prefix}_refined", f"{prefix}_face_detail")


class LlamaCppSaveImage(SaveImage):
    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        base["required"].update({
            "model": ("STRING", {"forceInput": True}),
            "generated_text": ("STRING", {"forceInput": True}),
            "row": ("INT", {"default": 1, "min": 1, "max": 4}),
            "pass_name": (["first_pass", "refined", "face_detail"],),
        })
        base["optional"] = {"generation_prompt": ("STRING", {"forceInput": True}), "first_prompt": ("STRING", {"forceInput": True})}
        base["hidden"]["unique_id"] = "UNIQUE_ID"
        return base

    CATEGORY = "text/llama.cpp"

    def save_images(self, images, filename_prefix, model, generated_text, row, pass_name, prompt=None, extra_pnginfo=None, unique_id=None, generation_prompt=None, first_prompt=None):
        info = dict(extra_pnginfo or {})
        info["llama_cpp"] = {"model": model, "row": row, "pass": pass_name, "generated_text": generated_text}
        metadata, parameters = build_metadata(prompt or {}, unique_id, images.shape[2], images.shape[1], generated_text, generation_prompt, first_prompt)
        info["generation_metadata"] = metadata
        result = super().save_images(images, filename_prefix, prompt=prompt, extra_pnginfo=info)
        for saved in result["ui"]["images"]:
            write_png_text(os.path.join(self.output_dir, saved["subfolder"], saved["filename"]), {"parameters": parameters})
        return result


class LlamaCppBenchmarkReport(comfy_io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return comfy_io.Schema(
            node_id="LlamaCppBenchmarkReport",
            display_name="llama.cpp Benchmark Report",
            category="text/llama.cpp",
            not_idempotent=True,
            inputs=[comfy_io.String.Input(f"model_{i}", force_input=True) for i in range(1, 5)],
            outputs=[comfy_io.String.Output("report")],
        )

    @classmethod
    def execute(cls, model_1, model_2, model_3, model_4):
        running, _ = PromptServer.instance.prompt_queue.get_current_queue()
        created = running[0][3].get("create_time") if len(running) == 1 else None
        lines = [f"Total since submission: {(time.time() * 1000 - created) / 1000:.1f} s" if created else "Total since submission: unavailable", ""]
        for raw in (model_1, model_2, model_3, model_4):
            lines.append(format_timing(raw))
        return comfy_io.NodeOutput("\n".join(lines))


NODE_CLASS_MAPPINGS = {"LlamaCppChat": LlamaCppChat, "LlamaCppBenchmarkReport": LlamaCppBenchmarkReport, "LlamaCppModelTiming": LlamaCppModelTiming, "LlamaCppBenchmarkControl": LlamaCppBenchmarkControl, "LlamaCppSelectPrompt": LlamaCppSelectPrompt, "LlamaCppKreaRowPrompt": LlamaCppKreaRowPrompt, "LlamaCppImageNames": LlamaCppImageNames, "LlamaCppSaveImage": LlamaCppSaveImage}
NODE_DISPLAY_NAME_MAPPINGS = {"LlamaCppChat": "llama.cpp Chat (Model Select)", "LlamaCppBenchmarkReport": "llama.cpp Benchmark Report", "LlamaCppModelTiming": "llama.cpp Model Timing", "LlamaCppBenchmarkControl": "llama.cpp Benchmark Control", "LlamaCppSelectPrompt": "Choose llama.cpp Response for Krea", "LlamaCppKreaRowPrompt": "Krea Prompt for Benchmark Row", "LlamaCppImageNames": "Krea Image Names by Model", "LlamaCppSaveImage": "Save Image with llama.cpp Metadata"}

NODE_CLASS_MAPPINGS["LlamaCppIdeogramEncode"] = LlamaCppIdeogramEncode
NODE_DISPLAY_NAME_MAPPINGS["LlamaCppIdeogramEncode"] = "llama.cpp Ideogram 4.6 Encode"

NODE_CLASS_MAPPINGS["SparkPromptModels"] = SparkPromptModels
NODE_DISPLAY_NAME_MAPPINGS["SparkPromptModels"] = "Spark Prompt Models"
