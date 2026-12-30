import base64
import io

import numpy as np
import requests
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy_api.latest import io as io_api
from nodes import NODE_CLASS_MAPPINGS as registered_nodes
from PIL import Image

DEFAULT_MODEL = "krea-qwen27b"
SERVER = "http://127.0.0.1:18200"
OVERRIDE_TOOLTIP = "A connected stage selection overrides this model dropdown."


def model_choices(vision_only=False):
    # ComfyUI registers each package independently, in no guaranteed order.
    chat = registered_nodes.get("LlamaCppChat")
    if chat is None or not hasattr(chat, "available_models"):
        return [DEFAULT_MODEL]
    choices = chat.available_models(vision_only=vision_only)
    # Never replace a saved legacy default with the first alternative on refresh.
    return [DEFAULT_MODEL, *(model for model in choices if model != DEFAULT_MODEL)]


class KreaLocalPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "Photorealistic portrait in natural light."}),
                "instructions": ("STRING", {"multiline": True, "default": "Rewrite the user's request as a concise image generation prompt. Preserve the subject, identity, pose, composition, setting and explicit details. If an image is provided, describe its visible features. Output only the final prompt."}),
                "max_tokens": ("INT", {"default": 384, "min": 32, "max": 2048}),
            },
            "optional": {
                "image": ("IMAGE",),
                "model": (model_choices(), {"default": DEFAULT_MODEL}),
                "model_override": ("STRING", {"forceInput": True, "tooltip": OVERRIDE_TOOLTIP}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "rewrite"
    CATEGORY = "text/prompt enhancement"

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        # A wired override may supersede a removed dropdown ID. Check the
        # effective ID in rewrite, after ComfyUI resolves graph connections.
        return True

    def rewrite(self, prompt, instructions, max_tokens, image=None, model=DEFAULT_MODEL, model_override=None):
        if not prompt.strip():
            raise ValueError("Enter a prompt or instruction for the reference image.")
        if model_override is not None:
            model = model_override
        chat = registered_nodes.get("LlamaCppChat")
        validator = getattr(chat, "validate_model", None)
        if callable(validator):
            validator(model, vision_required=image is not None)
        elif image is not None or model != DEFAULT_MODEL:
            raise ValueError(
                "Install the matching LlamaCppChat package with callable validate_model to verify vision or alternate Spark models."
            )
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            if len(image) != 1:
                raise ValueError("Connect a single reference image.")
            pixels = (image[0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            picture = Image.fromarray(pixels).convert("RGB")
            picture.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            with io.BytesIO() as buf:
                picture.save(buf, format="JPEG", quality=90)
                data = base64.b64encode(buf.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}})
        with requests.Session() as session:
            session.trust_env = False
            server = getattr(chat, "SERVER", SERVER)
            response = session.post(f"{server}/v1/chat/completions", json={
                "model": model,
                "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0.4, "reasoning_effort": "none",
            }, timeout=(3, 300), allow_redirects=False)
            response.raise_for_status()
            choice = response.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError("Prompt was cut off; increase max_tokens.")
        text = choice["message"].get("content") or ""
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1]
        if not text.strip():
            raise RuntimeError(f"{model} returned an empty prompt.")
        return (text.strip(),)


class KreaDescribeFiveImages(io_api.ComfyNode):
    @classmethod
    def validate_inputs(cls, model=None):
        # The shared rewrite path validates the selected ID for each image.
        return True

    @classmethod
    def define_schema(cls):
        return io_api.Schema(
            node_id="KreaDescribeFiveImages",
            display_name="llama.cpp Describe up to 5 Images (Spark)",
            category=KreaLocalPrompt.CATEGORY,
            description="Describe each connected image independently with the same prompt. Output numbers match the image input numbers.",
            inputs=[
                io_api.Autogrow.Input("images", template=io_api.Autogrow.TemplateNames(
                    io_api.Image.Input("image"), names=[f"image_{i}" for i in range(1, 6)], min=1,
                )),
                io_api.String.Input("prompt", multiline=True, default="Describe this image accurately in one concise paragraph."),
                io_api.String.Input("instructions", multiline=True, default="Describe only what is visible. Return only the description."),
                io_api.Int.Input("max_tokens", default=1024, min=32, max=2048, tooltip="Maximum output tokens per image."),
                io_api.Combo.Input("model", options=model_choices(vision_only=True), default=DEFAULT_MODEL, optional=True),
                io_api.String.Input("model_override", force_input=True, optional=True, tooltip=OVERRIDE_TOOLTIP),
            ],
            outputs=[io_api.String.Output(f"description_{i}") for i in range(1, 6)],
        )

    @classmethod
    def execute(cls, images, prompt, instructions, max_tokens, model=DEFAULT_MODEL, model_override=None):
        descriptions = [""] * 5
        enhancer = KreaLocalPrompt()
        for index in range(5):
            slot = f"image_{index + 1}"
            image = images.get(slot)
            if image is None:
                continue
            throw_exception_if_processing_interrupted()
            try:
                descriptions[index], = enhancer.rewrite(
                    prompt, instructions, max_tokens, image, model=model, model_override=model_override,
                )
            except (ValueError, RuntimeError, requests.RequestException) as exc:
                raise RuntimeError(f"{slot}: {exc}") from exc
        return io_api.NodeOutput(*descriptions)


NODE_CLASS_MAPPINGS = {
    "KreaLocalPrompt": KreaLocalPrompt,
    "KreaDescribeFiveImages": KreaDescribeFiveImages,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KreaLocalPrompt": "llama.cpp Prompt Enhancer (Spark)",
    "KreaDescribeFiveImages": "llama.cpp Describe up to 5 Images (Spark)",
}
