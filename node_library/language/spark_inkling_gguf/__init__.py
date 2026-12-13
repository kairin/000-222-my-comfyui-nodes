import base64
import io
import time

import numpy as np
import requests
from PIL import Image

import comfy.model_management
from server import PromptServer


SERVER = "http://127.0.0.1:18200"
SERVICE = "Spark llama.cpp router"
DEFAULT_MODEL = "inkling-2-mini-uncensored-q4"
LEGACY_MODELS = {"inkling-2-mini": DEFAULT_MODEL}
REFERENCE_INPUTS = {"ref0": ("IMAGE",), "ref1": ("IMAGE",), "ref2": ("IMAGE",)}
NODE_ID = {"unique_id": "UNIQUE_ID"}


def local_session():
    session = requests.Session()
    session.trust_env = False
    return session


def get_local(session, path):
    try:
        response = session.get(f"{SERVER}{path}", timeout=2, allow_redirects=False)
        return response.json() if response.status_code == 200 else {}
    except (requests.RequestException, ValueError):
        return {}


def start_server(session, report):
    report("Checking the Spark llama.cpp connection")
    if get_local(session, "/health").get("status") != "ok":
        raise RuntimeError("Cannot reach Spark llama.cpp. Check the MSI SSH tunnel and Spark router.")


def report_status(node_id, started, model=None, references=None):
    server = getattr(PromptServer, "instance", None)
    client_id = server.client_id if server is not None else None

    def report(phase, running=True, generated_tokens=None):
        if node_id is not None and client_id:
            server.send_sync(
                "spark-llama-status",
                {
                    "node": node_id, "model": model, "phase": phase, "running": running,
                    "references": references, "seconds": time.monotonic() - started,
                    "generated_tokens": generated_tokens,
                },
                sid=client_id,
            )

    return report


def encode_reference(image):
    if len(image) != 1:
        raise ValueError("Connect one image to each llama.cpp reference input.")
    pixels = (image[0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    reference = Image.fromarray(pixels).convert("RGB")
    reference.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    with io.BytesIO() as buffer:
        reference.save(buffer, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def complete(session, model, prompt, system_prompt, max_tokens, references, report):
    model = LEGACY_MODELS.get(model, model)
    if not prompt.strip():
        raise ValueError("Enter a prompt before running llama.cpp.")
    content = [{"type": "text", "text": prompt}]
    for index, image in enumerate(references):
        if image is not None:
            content.append({"type": "text", "text": f"\nref{index}: "})
            content.append({"type": "image_url", "image_url": {"url": encode_reference(image)}})

    catalog = get_local(session, "/v1/models").get("data", [])
    entry = next((item for item in catalog if item.get("id") == model), None)
    if entry is None:
        raise ValueError(f"llama.cpp does not list {model}. Check the configured models on the Spark.")
    state = (entry.get("status") or {}).get("value")
    report("Loading model and rewriting" if state in {"unloaded", "loading", "sleeping"} else "Rewriting prompt")
    try:
        response = session.post(
            f"{SERVER}/v1/chat/completions",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.2,
                "reasoning_effort": "none",
                "stream": False,
            },
            timeout=(3, 240),
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        raise RuntimeError("The local llama.cpp request failed or timed out.") from exc
    if response.status_code != 200:
        raise RuntimeError(f"llama.cpp returned HTTP {response.status_code} for {model}. Check {SERVICE}.")
    try:
        result = response.json()
        choice = result["choices"][0]
        text = choice["message"]["content"]
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise RuntimeError("llama.cpp did not return a final reply.") from exc
    if choice.get("finish_reason") == "length":
        raise RuntimeError("The rewritten prompt was cut off. Increase max_tokens on the rewrite node.")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("llama.cpp returned an empty prompt.")
    return text.strip(), (result.get("usage") or {}).get("completion_tokens")


def rewrite(prompt, system_prompt, max_tokens, references, model, unique_id, start=False):
    started = time.monotonic()
    count = sum(image is not None for image in references)
    report = report_status(unique_id, started, model=model, references=count)
    report("Connecting to llama.cpp")
    try:
        with local_session() as session:
            if start:
                start_server(session, report)
            text, tokens = complete(session, model, prompt, system_prompt, max_tokens, references, report)
    except comfy.model_management.InterruptProcessingException:
        report("Interrupted", running=False)
        raise
    except Exception:
        report("Failed", running=False)
        raise
    report("Rewrite complete", running=False, generated_tokens=tokens)
    info = f"{model} · {count} reference images · {time.monotonic() - started:.1f} s"
    if isinstance(tokens, int):
        info += f" · {tokens} generated tokens"
    return text, info


class SparkLlamaServer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "hidden": NODE_ID}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        with local_session() as session:
            return SERVER if get_local(session, "/health").get("status") == "ok" else float("nan")

    RETURN_TYPES = ("SPARK_LLAMA_SERVER",)
    RETURN_NAMES = ("server",)
    FUNCTION = "connect"
    CATEGORY = "text/llama.cpp"
    DESCRIPTION = "Check the private connection to the Spark llama.cpp router."

    def connect(self, unique_id=None):
        report = report_status(unique_id, time.monotonic())
        try:
            with local_session() as session:
                start_server(session, report)
        except comfy.model_management.InterruptProcessingException:
            report("Interrupted", running=False)
            raise
        except Exception:
            report("Server start failed", running=False)
            raise
        report("llama.cpp ready", running=False)
        return (SERVER,)


class SparkLlamaModel:
    @classmethod
    def INPUT_TYPES(cls):
        with local_session() as session:
            catalog = get_local(session, "/v1/models").get("data", [])
        models = sorted({item["id"] for item in catalog if item.get("id")}) or [DEFAULT_MODEL]
        if DEFAULT_MODEL in models:
            models.append("inkling-2-mini")
        return {"required": {"model": (models, {"default": DEFAULT_MODEL if DEFAULT_MODEL in models else models[0]})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("model_id",)
    FUNCTION = "select"
    CATEGORY = "text/llama.cpp"
    DESCRIPTION = "Choose a GGUF from the same presets used by Llama Chat."

    def select(self, model):
        return (LEGACY_MODELS.get(model, model),)


class SparkLlamaRewrite:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server": ("SPARK_LLAMA_SERVER",),
                "model_id": ("STRING", {"forceInput": True}),
                "prompt": ("STRING", {"forceInput": True}),
                "system_prompt": ("STRING", {"forceInput": True}),
                "max_tokens": ("INT", {"default": 1024, "min": 32, "max": 2048}),
            },
            "optional": REFERENCE_INPUTS,
            "hidden": NODE_ID,
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("rewritten_prompt", "run_details")
    FUNCTION = "generate"
    CATEGORY = "text/llama.cpp"
    DESCRIPTION = "Send a draft and optional reference images to the selected local model."

    def generate(self, server, model_id, prompt, system_prompt, max_tokens, ref0=None, ref1=None, ref2=None, unique_id=None):
        if server != SERVER:
            raise ValueError("Connect the Spark llama.cpp Server node.")
        return rewrite(prompt, system_prompt, max_tokens, (ref0, ref1, ref2), model_id, unique_id)


class SparkLlamaStatus:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"run_details": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "display"
    CATEGORY = "text/llama.cpp"
    DESCRIPTION = "Show live status for the connected rewrite and link to Llama Chat."

    def display(self, run_details):
        return {"ui": {"text": [run_details]}}


class SparkInklingPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"forceInput": True}),
                "system_prompt": ("STRING", {"forceInput": True}),
                "max_tokens": ("INT", {"default": 384, "min": 32, "max": 2048}),
            },
            "optional": REFERENCE_INPUTS,
            "hidden": NODE_ID,
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "enhance"
    CATEGORY = "text/prompt enhancement"

    def enhance(self, prompt, system_prompt, max_tokens, ref0=None, ref1=None, ref2=None, unique_id=None):
        text, _ = rewrite(prompt, system_prompt, max_tokens, (ref0, ref1, ref2), DEFAULT_MODEL, unique_id, start=True)
        return (text,)


WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {
    "SparkLlamaServer": SparkLlamaServer,
    "SparkLlamaModel": SparkLlamaModel,
    "SparkLlamaRewrite": SparkLlamaRewrite,
    "SparkLlamaStatus": SparkLlamaStatus,
    "SparkInklingPrompt": SparkInklingPrompt,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SparkLlamaServer": "llama.cpp Server (Spark)",
    "SparkLlamaModel": "Select Local GGUF Model",
    "SparkLlamaRewrite": "Rewrite Prompt with llama.cpp",
    "SparkLlamaStatus": "llama.cpp Status and Links",
    "SparkInklingPrompt": "Inkling 2 Mini Prompt Enhancer (Local GGUF)",
}
