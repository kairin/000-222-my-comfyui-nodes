"""ComfyUI node for Ideogram 4.6 text conditioning via llama.cpp."""

import torch

from . import ideogram_tokens, ideogram_wire

DEFAULT_MODEL = "qwen3-vl-8b-abliterated-q4"
IDEOGRAM4_HIDDEN_DIM = 4096 * 13
MAX_TOKENS = 512


class LlamaCppIdeogramEncode:
    """Encode a prompt into Ideogram 4.6 CONDITIONING using a llama.cpp server.

    Load ownership is explicit (autoload=false; the caller/planner loads the
    model). Chat/planner model selection in LlamaCppChat is independent of
    the compatible Qwen3-VL 8B encoder model used here.
    """

    CATEGORY = "text/llama.cpp"
    FUNCTION = "encode"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": (
                    "STRING",
                    {"default": "", "multiline": True, "dynamicPrompts": True},
                ),
                "model": ("STRING", {"default": DEFAULT_MODEL}),
            },
            "optional": {
                "load_model_if_needed": ("BOOLEAN", {"default": False}),
            },
        }

    def encode(self, text, model=DEFAULT_MODEL, load_model_if_needed=False):
        if not isinstance(text, str):
            raise TypeError("Prompt text must be a string.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model name must be a non-empty string.")
        if not isinstance(load_model_if_needed, bool):
            raise TypeError("load_model_if_needed must be a bool.")
        model_name = model.strip()

        tokens = ideogram_tokens.token_ids(text)
        if not isinstance(tokens, (list, tuple)) or not (
            1 <= len(tokens) <= MAX_TOKENS
        ):
            raise ValueError(f"Token count must be between 1 and {MAX_TOKENS}.")

        # Native ComfyUI masks the sequence from its first padding token.
        # The text-only GGUF request has no way to express that mask.
        if 151643 in tokens:
            raise ValueError("Embedded padding requires the native Ideogram encoder.")

        cond = ideogram_wire.fetch(
            model_name,
            list(tokens),
            load_model_if_needed=load_model_if_needed,
        )
        if not isinstance(cond, torch.Tensor):
            raise TypeError("ideogram_wire.fetch must return a torch.Tensor.")
        expected_shape = (1, len(tokens), IDEOGRAM4_HIDDEN_DIM)
        if tuple(cond.shape) != expected_shape:
            raise ValueError(
                f"Unexpected conditioning tensor shape {tuple(cond.shape)}; expected {expected_shape}."
            )
        if cond.dtype != torch.float32:
            raise ValueError(
                f"Unexpected conditioning tensor dtype {cond.dtype}; expected torch.float32."
            )
        if cond.device.type != "cpu":
            raise ValueError(
                f"Unexpected conditioning tensor device {cond.device}; expected cpu."
            )
        if not torch.isfinite(cond).all():
            raise ValueError("Conditioning tensor contains non-finite values.")
        if not cond.is_contiguous():
            cond = cond.contiguous()

        attention_mask = torch.ones((1, len(tokens)), dtype=torch.long)
        conditioning = [
            [cond, {"pooled_output": None, "attention_mask": attention_mask}]
        ]
        return (conditioning,)
