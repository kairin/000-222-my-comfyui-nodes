"""Stdlib HTTP wire client for llama.cpp Ideogram 4.6 layer-input encoding."""

from __future__ import annotations

import array
import http.client
import json
import math
import sys
from collections.abc import Sequence

import torch

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 18200
ENCODE_PATH = "/ideogram/encode"

IDEOGRAM_LAYERS: tuple[int, ...] = (1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36)
NUM_LAYERS = len(IDEOGRAM_LAYERS)
HIDDEN_SIZE = 4096
OUT_HIDDEN_SIZE = NUM_LAYERS * HIDDEN_SIZE  # 53248

MIN_TOKENS = 1
MAX_TOKENS = 512
FLOAT32_BYTES = 4
BYTES_PER_TOKEN = NUM_LAYERS * HIDDEN_SIZE * FLOAT32_BYTES
MAX_RESPONSE_BYTES = MAX_TOKENS * BYTES_PER_TOKEN
DEFAULT_TIMEOUT = 120.0
MAX_MODEL_NAME_LEN = 256


def _validate_model(model: str) -> str:
    if not isinstance(model, str):
        raise TypeError("Model name must be a string.")
    cleaned = model.strip()
    if not cleaned or len(cleaned) > MAX_MODEL_NAME_LEN:
        raise ValueError("Model name must be a non-empty string up to 256 characters.")
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("Model name contains invalid control characters.")
    return cleaned


def _validate_tokens(tokens: Sequence[int]) -> list[int]:
    if isinstance(tokens, (str, bytes, bytearray)) or not isinstance(tokens, Sequence):
        raise TypeError("Tokens must be a sequence of integer token IDs.")
    n_tokens = len(tokens)
    if not (MIN_TOKENS <= n_tokens <= MAX_TOKENS):
        raise ValueError(f"Token count must be between {MIN_TOKENS} and {MAX_TOKENS}.")
    validated: list[int] = []
    for tok in tokens:
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise TypeError("Each token ID must be an integer.")
        if tok < 0 or tok >= 2**31:
            raise ValueError("Token ID out of valid range.")
        validated.append(tok)
    return validated


def _validate_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("Timeout must be a positive number.")
    value = float(timeout)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("Timeout must be a positive finite number.")
    return value


def _decode_little_endian_float32(raw: bytes, n_tokens: int) -> torch.Tensor:
    expected_bytes = n_tokens * BYTES_PER_TOKEN
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unexpected payload size: got {len(raw)} bytes, expected {expected_bytes}."
        )

    if sys.byteorder == "little":
        buf = bytearray(raw)
    else:
        arr = array.array("f")
        arr.frombytes(raw)
        arr.byteswap()
        buf = bytearray(arr.tobytes())

    raw_tensor = torch.frombuffer(buf, dtype=torch.float32).reshape(
        NUM_LAYERS, n_tokens, HIDDEN_SIZE
    )
    if not torch.isfinite(raw_tensor).all():
        raise ValueError("llama.cpp ideogram encode returned non-finite values.")

    # Interleave taps into [1, T, H * 13] where feature index = h * 13 + tap.
    interleaved = raw_tensor.permute(1, 2, 0).reshape(1, n_tokens, OUT_HIDDEN_SIZE)
    return interleaved.contiguous()


def fetch(
    model: str,
    tokens: Sequence[int],
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> torch.Tensor:
    """Fetch Ideogram 4.6 layer-input features from the local llama.cpp server.

    Posts JSON {model, tokens, layers} to http://127.0.0.1:18200/ideogram/encode
    with no proxies and no redirects, validates the [13, T, 4096] little-endian
    float32 payload, checks finiteness, and returns a contiguous CPU float32
    tensor of shape [1, T, 53248] with feature index = h * 13 + tap.
    """
    model_name = _validate_model(model)
    token_list = _validate_tokens(tokens)
    timeout_s = _validate_timeout(timeout)

    n_tokens = len(token_list)
    expected_bytes = n_tokens * BYTES_PER_TOKEN
    payload = json.dumps(
        {
            "model": model_name,
            "tokens": token_list,
            "layers": list(IDEOGRAM_LAYERS),
        },
        allow_nan=False,
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/octet-stream",
    }

    conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=timeout_s)
    try:
        try:
            conn.request("POST", ENCODE_PATH, body=payload, headers=headers)
            resp = conn.getresponse()
        except TimeoutError as exc:
            raise RuntimeError("llama.cpp ideogram encode request timed out.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(
                f"llama.cpp ideogram encode request failed ({type(exc).__name__})."
            ) from exc

        status = resp.status
        if 300 <= status < 400:
            raise RuntimeError(
                f"llama.cpp ideogram encode rejected unexpected redirect (HTTP {status})."
            )
        if status == 404:
            raise RuntimeError("HTTP 404: check the loaded model and install the Ideogram llama.cpp patch.")
        if status != 200:
            raise RuntimeError(f"llama.cpp ideogram encode failed with HTTP {status}.")

        content_type = resp.getheader("Content-Type")
        if not content_type:
            raise RuntimeError("Missing Ideogram response Content-Type.")
        if content_type is not None:
            media_type = content_type.split(";", 1)[0].strip().lower()
            if media_type != "application/octet-stream":
                raise RuntimeError(
                    "llama.cpp ideogram encode returned unexpected Content-Type."
                )

        content_length_hdr = resp.getheader("Content-Length")
        if content_length_hdr is not None:
            try:
                content_length = int(content_length_hdr.strip())
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if content_length < 0 or content_length > MAX_RESPONSE_BYTES:
                raise ValueError("Response Content-Length exceeds allowed limits.")
            if content_length != expected_bytes:
                raise ValueError(
                    f"Unexpected Content-Length {content_length}; expected {expected_bytes}."
                )

        try:
            raw = resp.read(expected_bytes + 1)
        except TimeoutError as exc:
            raise RuntimeError("llama.cpp ideogram encode response timed out.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(
                f"llama.cpp ideogram encode response failed ({type(exc).__name__})."
            ) from exc
    finally:
        conn.close()

    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError("Response body must be bytes.")
    return _decode_little_endian_float32(bytes(raw), n_tokens)
