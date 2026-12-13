"""Select and run ComfyUI, GGUF, and Florence-2 captioning models."""

import base64
from contextlib import ExitStack, closing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

import comfy.model_management
import folder_paths
import nodes
from comfy_extras.nodes_textgen import TextGenerateV2


GGUF_LABEL = "GGUF · "
FLORENCE_LABEL = "Florence-2 Large PromptGen v2.0"
FLORENCE_FOLDER = "Florence-2-large-PromptGen-v2.0"
JOYCAPTION_LABEL = "JoyCaption Beta One"
JOYCAPTION_FOLDER = Path(folder_paths.models_dir) / "caption_models/By Use/Caption Generation/JoyCaption Beta One"
FLORENCE_TASKS = {
    "Generate Tags": ("prompt_gen_tags", "<GENERATE_TAGS>"),
    "Short Caption": ("caption", "<CAPTION>"),
    "Detailed Caption": ("detailed_caption", "<DETAILED_CAPTION>"),
    "More Detailed Caption": ("more_detailed_caption", "<MORE_DETAILED_CAPTION>"),
    "Mixed Caption": ("prompt_gen_mixed_caption", "<MIXED_CAPTION>"),
}
GGUF_VISION_ARCHES = {"qwen2vl", "qwen25vl", "qwen3vl", "qwen3vlmoe", "qwen35", "qwen35moe", "gemma4"}
QUANT_SUFFIX = re.compile(r"[-_.](?:i?q[0-9]+(?:_[a-z0-9]+)*|(?:b|p)?f(?:16|32))$", re.I)
PROJECTOR_PREFIX = re.compile(r"^mmproj[-_.]", re.I)
PROJECTOR_SUFFIX = re.compile(r"[-_.]mmproj$", re.I)


@dataclass(frozen=True)
class GGUFVisionModel:
    model: Path
    projector: Path
    device: str


@dataclass(frozen=True)
class FlorenceCaptionModel:
    model: dict
    task: str
    instruction: str


@dataclass(frozen=True)
class JoyCaptionModel:
    device: str


def is_projector(path):
    return bool(PROJECTOR_PREFIX.match(path.stem) or PROJECTOR_SUFFIX.search(QUANT_SUFFIX.sub("", path.stem)))


def gguf_base(path):
    stem = PROJECTOR_PREFIX.sub("", path.stem)
    return PROJECTOR_SUFFIX.sub("", QUANT_SUFFIX.sub("", stem)).casefold()


def gguf_model_roots():
    roots = {
        "LLM": [Path(folder_paths.models_dir) / "LLM"],
        "text_encoders": [Path(path) for path in folder_paths.get_folder_paths("text_encoders")],
    }
    if "LLM" in folder_paths.folder_names_and_paths:
        roots["LLM"].extend(Path(path) for path in folder_paths.get_folder_paths("LLM"))
    return roots


def gguf_pairs():
    roots = gguf_model_roots()
    pairs = {}
    seen = set()
    for category, folders in roots.items():
        for root in dict.fromkeys(folders):
            if not root.is_dir():
                continue
            files = sorted(path for path in root.rglob("*.gguf") if path.is_file())
            projectors = {}
            for path in files:
                if is_projector(path):
                    projectors.setdefault((path.parent, gguf_base(path)), []).append(path)
            for path in files:
                if is_projector(path):
                    continue
                matching = projectors.get((path.parent, gguf_base(path)), [])
                identity = path.resolve()
                if len(matching) == 1 and identity not in seen:
                    key = f"{GGUF_LABEL}{category}/{path.relative_to(root).as_posix()}"
                    pairs.setdefault(key, (path, matching[0]))
                    seen.add(identity)
    return pairs


@dataclass(frozen=True)
class GGUFPromptModel:
    path: Path
    device: str


def gguf_prompt_models():
    models = {}
    seen = set()
    for category, folders in gguf_model_roots().items():
        for root in dict.fromkeys(folders):
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*.gguf")):
                if is_projector(path) or not path.is_file():
                    continue
                identity = path.resolve()
                if identity not in seen:
                    label = f"{GGUF_LABEL}{category}/{path.relative_to(root).as_posix()}"
                    models.setdefault(label, path)
                    seen.add(identity)
    return models


class SparkPromptEnhancerLoader:
    @classmethod
    def INPUT_TYPES(cls):
        fields = nodes.CLIPLoader.INPUT_TYPES()
        names, *_ = fields["required"]["clip_name"]
        native = {name for name in names if not name.lower().endswith(".gguf")}
        fields["required"]["clip_name"] = (sorted(native | gguf_prompt_models().keys()), {
            "tooltip": "Choose a native text model or a GGUF from the text_encoders or LLM folder.",
        })
        types, *options = fields["required"]["type"]
        fields["required"]["type"] = (types, {
            **(options[0] if options else {}),
            "tooltip": "Encoder type for native weights. GGUF uses its own architecture and chat template.",
        })
        return fields

    RETURN_TYPES = ("SPARK_PROMPT_ENHANCER",)
    RETURN_NAMES = ("prompt_model",)
    FUNCTION = "load"
    CATEGORY = "Spark/Text"

    def load(self, clip_name, type, device="default"):
        if not clip_name.startswith(GGUF_LABEL):
            return nodes.CLIPLoader().load_clip(clip_name, type, device=device)
        path = gguf_prompt_models().get(clip_name)
        if path is None:
            raise ValueError("The selected GGUF could not be found. Refresh the model list.")
        return (GGUFPromptModel(path, device),)


class SparkWriteEditPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SPARK_PROMPT_ENHANCER",),
                "prompt": ("STRING", {"forceInput": True, "multiline": True}),
                "mode": (["Enhance existing prompt", "Write from idea"],
                         {"default": "Enhance existing prompt"}),
                "max_length": ("INT", {"default": 160, "min": 16, "max": 1024}),
            },
            "optional": {"system_prompt": ("STRING", {"forceInput": True})},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("generated_text",)
    FUNCTION = "write"
    CATEGORY = "Spark/Text"

    def write(self, model, prompt, mode, max_length, system_prompt=""):
        prompt = prompt.strip()
        if not prompt:
            return ("",)
        if mode == "Write from idea":
            task = "Expand the brief idea into a complete visual edit prompt with specific, compatible detail."
        else:
            task = "Rewrite the existing image-edit prompt while preserving its intended change."
        instructions = "\n\n".join(filter(None, (task, system_prompt.strip())))
        if isinstance(model, GGUFPromptModel):
            text = self.generate_gguf(model, prompt, instructions, max_length)
        else:
            text = TextGenerateV2.execute(
                model, prompt, max_length, {"sampling_mode": "off"},
                thinking=False, mtp="off", system_prompt=instructions,
            )[0]
        text = text.strip()
        if not text:
            raise ValueError("The prompt model returned an empty response.")
        return (text,)

    @staticmethod
    def generate_gguf(model, prompt, instructions, max_length):
        from llama_cpp import Llama, llama_supports_gpu_offload
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ]
        offload = model.device != "cpu" and llama_supports_gpu_offload()
        settings = {"max_tokens": max_length, "temperature": 0, "repeat_penalty": 1.05, "stream": True}
        comfy.model_management.throw_exception_if_processing_interrupted()
        chunks = []
        with closing(Llama(str(model.path), n_gpu_layers=-1 if offload else 0, n_ctx=4096,
                           n_batch=256, verbose=False)) as llama:
            template = llama.metadata.get("tokenizer.chat_template")
            if template:
                eos_id, bos_id = llama.token_eos(), llama.token_bos()
                eos = llama.detokenize([eos_id], special=True).decode("utf-8") if eos_id >= 0 else ""
                bos = llama.detokenize([bos_id], special=True).decode("utf-8") if bos_id >= 0 else ""
                formatter = Jinja2ChatFormatter(template=template, eos_token=eos, bos_token=bos)
                chat = formatter(messages=messages, enable_thinking=False)
                tokens = llama.tokenize(chat.prompt.encode("utf-8"), add_bos=False, special=True)
                stream = llama.create_completion(tokens, stop=[token for token in chat.stop if token], **settings)
            else:
                stream = llama.create_chat_completion(messages, **settings)
            with closing(stream):
                for item in stream:
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    choice = item["choices"][0]
                    content = choice.get("text") if template else choice.get("delta", {}).get("content")
                    if content:
                        chunks.append(content)
        text = "".join(chunks).strip()
        _, found, answer = text.partition("</think>")
        if found:
            return answer.strip()
        return "" if text.startswith("<think>") else text


class SparkCaptionVisionLoader:
    @classmethod
    def INPUT_TYPES(cls):
        fields = nodes.CLIPLoader.INPUT_TYPES()
        options, *_ = fields["required"]["clip_name"]
        native = (name for name in options if not name.lower().endswith(".gguf"))
        options = sorted(set(native) | gguf_pairs().keys())
        if (JOYCAPTION_FOLDER / "model-00004-of-00004.safetensors").is_file():
            options = [JOYCAPTION_LABEL, *options]
        fields["required"]["clip_name"] = (options, {
            "tooltip": "Choose JoyCaption, a native vision encoder or a GGUF with a matching mmproj in the same folder.",
        })
        types, *rest = fields["required"]["type"]
        fields["required"]["type"] = (types, {
            **(rest[0] if rest else {}),
            "tooltip": "Encoder type for native weights. GGUF uses its own model metadata.",
        })
        return fields

    RETURN_TYPES = ("SPARK_CAPTION_MODEL",)
    RETURN_NAMES = ("vision_model",)
    FUNCTION = "load_clip"
    CATEGORY = "Spark/Dataset"

    def load_clip(self, clip_name, type, device="default"):
        if clip_name == JOYCAPTION_LABEL:
            return (JoyCaptionModel(device),)
        if not clip_name.startswith(GGUF_LABEL):
            return nodes.CLIPLoader().load_clip(clip_name, type, device=device)

        from gguf import GGUFReader
        try:
            from llama_cpp.llama_chat_format import MTMDChatHandler
        except ImportError as error:
            raise ValueError("GGUF photo captioning requires a multimodal llama-cpp-python build.") from error
        if MTMDChatHandler is None:
            raise ValueError("GGUF photo captioning requires a multimodal llama-cpp-python build.")
        pair = gguf_pairs().get(clip_name)
        if pair is None:
            raise ValueError("Put the matching mmproj beside the selected vision GGUF and refresh the model list.")
        model, projector = pair
        reader = GGUFReader(model)
        field = reader.get_field("general.architecture")
        architecture = bytes(field.parts[field.data[0]]).decode("utf-8") if field is not None else ""
        if architecture not in GGUF_VISION_ARCHES:
            raise ValueError(f"GGUF photo captioning does not support the {architecture or 'unknown'} architecture.")
        return (GGUFVisionModel(model, projector, device),)


class SparkFirstCaptionVisionLoader(SparkCaptionVisionLoader):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        options, *_ = fields["required"]["clip_name"]
        loader = nodes.NODE_CLASS_MAPPINGS.get("Florence2ModelLoader")
        if loader is not None and "Florence2Run" in nodes.NODE_CLASS_MAPPINGS:
            candidates = loader.INPUT_TYPES()["required"]["model"][0]
            if FLORENCE_FOLDER in candidates:
                options = [FLORENCE_LABEL, *options]
        fields["required"]["clip_name"] = (options, {
            "tooltip": "Choose Florence-2 PromptGen, a native vision encoder, or a vision GGUF.",
        })
        fields["optional"]["florence_task"] = (list(FLORENCE_TASKS), {
            "default": "Generate Tags",
            "tooltip": "Task for Florence-2 PromptGen. The refinement model can apply the caption template.",
        })
        return fields

    def load_clip(self, clip_name, type, device="default", florence_task="Generate Tags"):
        if clip_name != FLORENCE_LABEL:
            return super().load_clip(clip_name, type, device=device)
        loader = nodes.NODE_CLASS_MAPPINGS["Florence2ModelLoader"]
        loader.INPUT_TYPES()  # Refresh the loader's NAS folder lookup for API prompts.
        model, = loader().loadmodel(FLORENCE_FOLDER, precision="bf16")
        task, instruction = FLORENCE_TASKS[florence_task]
        return (FlorenceCaptionModel(model, task, instruction),)


class CaptionVisionSessions(ExitStack):
    def __init__(self):
        super().__init__()
        self.gguf_sessions = {}
        self.joycaption_sessions = {}

    def generate(self, model, prompt, max_tokens, sampling, image):
        if isinstance(model, JoyCaptionModel):
            return self.generate_joycaption(model, prompt, max_tokens, image)
        if isinstance(model, FlorenceCaptionModel):
            run = nodes.NODE_CLASS_MAPPINGS["Florence2Run"]()
            _, _, caption, _ = run.encode(
                image=image, text_input="", florence2_model=model.model, task=model.task,
                fill_mask=False, keep_model_loaded=True, max_new_tokens=max_tokens,
                do_sample=sampling["sampling_mode"] == "on", seed=sampling.get("seed"),
            )
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError("Florence-2 did not return a caption.")
            return caption.strip()

        if not isinstance(model, GGUFVisionModel):
            result = TextGenerateV2.execute(
                model, prompt, max_tokens, sampling, images={"image1": image}, mtp="off",
            )
            return result.result[0]

        llama, handler = self.gguf_sessions.get(model) or self.load_gguf(model)
        pixels = (image[0].detach().cpu().numpy() * 255).round().astype(np.uint8)
        with BytesIO() as buffer:
            Image.fromarray(pixels).save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        seed = sampling.get("seed")
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
            {"type": "text", "text": prompt},
        ]}]
        stream = handler(
            llama=llama, messages=messages, enable_thinking=False, stream=True,
            max_tokens=max_tokens, seed=None if seed is None else seed % (2**32 - 1),
            temperature=sampling.get("temperature", 0) if sampling["sampling_mode"] == "on" else 0,
            top_k=sampling.get("top_k", 40), top_p=sampling.get("top_p", 1.0),
            repeat_penalty=sampling.get("repetition_penalty", 1.1),
        )
        chunks = []
        with closing(stream):
            for chunk in stream:
                comfy.model_management.throw_exception_if_processing_interrupted()
                content = chunk["choices"][0]["delta"].get("content")
                if content:
                    chunks.append(content)
        text = "".join(chunks).strip()
        _, separator, final = text.partition("</think>")
        if separator:
            text = final.strip()
        if not text or text.startswith("<think>"):
            raise ValueError("The GGUF model did not return a finished caption.")
        return text

    def generate_joycaption(self, spec, prompt, max_tokens, image):
        if spec not in self.joycaption_sessions:
            from transformers import AutoProcessor, LlavaForConditionalGeneration

            device = torch.device("cpu") if spec.device == "cpu" else comfy.model_management.get_torch_device()
            dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
            processor = AutoProcessor.from_pretrained(JOYCAPTION_FOLDER, local_files_only=True)
            llava = LlavaForConditionalGeneration.from_pretrained(
                JOYCAPTION_FOLDER, local_files_only=True, dtype=dtype, device_map={"": device},
            ).eval()
            self.joycaption_sessions[spec] = (processor, llava)
            self.callback(self.joycaption_sessions.pop, spec)
        processor, llava = self.joycaption_sessions[spec]
        photo = Image.fromarray((image[0].detach().cpu().numpy() * 255).round().astype(np.uint8))
        messages = [
            {"role": "system", "content": "You are a helpful image captioner."},
            {"role": "user", "content": prompt},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[photo], return_tensors="pt").to(llava.device, dtype=llava.dtype)
        comfy.model_management.throw_exception_if_processing_interrupted()
        with torch.inference_mode():
            generated = llava.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        answer = processor.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if not answer:
            raise ValueError("JoyCaption did not return a caption.")
        return answer

    def load_gguf(self, spec):
        from llama_cpp import Llama, llama_supports_gpu_offload
        from llama_cpp.llama_chat_format import MTMDChatHandler

        offload = spec.device != "cpu" and llama_supports_gpu_offload()
        handler = MTMDChatHandler(str(spec.projector), verbose=False, use_gpu=offload)
        llama = Llama(
            str(spec.model), n_gpu_layers=-1 if offload else 0, n_ctx=8192,
            chat_handler=handler, verbose=False,
        )
        self.callback(llama.close)
        # MTMD stores its native context in this stack. Free it before the language model.
        self.callback(handler._exit_stack.close)
        self.gguf_sessions[spec] = (llama, handler)
        return llama, handler
