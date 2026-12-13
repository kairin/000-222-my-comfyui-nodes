"""Native ComfyUI tokenization for Ideogram 4.6 (Qwen3-VL-8B)."""

from __future__ import annotations

import threading

_TOKENIZER_LOCK = threading.Lock()
_TOKENIZER = None

__all__ = ["token_ids"]


def _get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is not None:
        return _TOKENIZER

    with _TOKENIZER_LOCK:
        if _TOKENIZER is not None:
            return _TOKENIZER

        from comfy.text_encoders.ideogram4 import Ideogram4Tokenizer

        _TOKENIZER = Ideogram4Tokenizer()
        return _TOKENIZER


def token_ids(text: str) -> list[int]:
    """Return Ideogram 4.6 token IDs using ComfyUI's native Ideogram4Tokenizer.

    Applies the native chat template unless ``text`` already starts with
    ``<|im_start|>``, with weights disabled and no BOS/EOS/padding tokens.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    tokenizer = _get_tokenizer()
    tokenized = tokenizer.tokenize_with_weights(text)
    batches = tokenized["qwen3vl_8b"]
    return [int(tok) for batch in batches for tok, _weight in batch]
