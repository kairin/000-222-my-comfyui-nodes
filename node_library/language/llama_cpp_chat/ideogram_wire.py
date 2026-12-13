"""Stdlib HTTP wire client for llama.cpp Ideogram 4.6 layer-input encoding."""

from __future__ import annotations

import array
import http.client
import json
import math
import re
import sys
import time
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
DEFAULT_LOAD_TIMEOUT = 120.0
MODELS_PATH = "/v1/models"
LOAD_MODEL_PATH = "/models/load"
MAX_MODELS_BODY_BYTES = 256 * 1024
MAX_MODEL_NAME_LEN = 256
MAX_ERROR_BODY_BYTES = 1024
MAX_ERROR_REASON_LEN = 120
_MODEL_NOT_FOUND_RE = re.compile(r"^model '([^']*)' not found$", re.IGNORECASE)
_KNOWN_SAFE_ERRORS: dict[str, str] = {
    "model mismatch": "model mismatch",
    "context limit": "context limit",
    "unsupported ideogram model or token sequence": (
        "unsupported Ideogram model or token sequence"
    ),
    "invalid ideogram request": "invalid Ideogram request",
    "ideogram encoding failed": "Ideogram encoding failed",
    "unexpected encoding result": "unexpected encoding result",
}


def _extract_safe_error_reason(resp: http.client.HTTPResponse) -> str | None:
    """Read a bounded error body and return only a known, sanitized reason."""
    try:
        raw = resp.read(MAX_ERROR_BODY_BYTES)
    except (OSError, TimeoutError, http.client.HTTPException):
        return None
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return None

    try:
        payload = json.loads(bytes(raw).decode("utf-8", errors="replace"))
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None

    msg: object = None
    err_field = payload.get("error")
    if isinstance(err_field, dict) and isinstance(err_field.get("message"), str):
        msg = err_field["message"]
    elif isinstance(err_field, str):
        msg = err_field
    elif isinstance(payload.get("message"), str):
        msg = payload["message"]

    if not isinstance(msg, str):
        return None

    normalized = re.sub(r"[\x00-\x1f\x7f]+", " ", msg).strip()
    if not normalized:
        return None

    lowered = normalized.lower()
    if lowered == "model is not loaded":
        return (
            "model is not loaded (autoload=false; preload encoder or enable "
            "load_model_if_needed)"
        )[:MAX_ERROR_REASON_LEN]

    if _MODEL_NOT_FOUND_RE.match(normalized) is not None:
        return "unknown model"

    safe = _KNOWN_SAFE_ERRORS.get(lowered)
    if safe is not None:
        return safe[:MAX_ERROR_REASON_LEN]
    return None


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


def _validate_poll_interval(poll_interval: float) -> float:
    if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)):
        raise TypeError("poll_interval must be a non-negative number.")
    value = float(poll_interval)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("poll_interval must be a non-negative finite number.")
    return value


def _get_models_payload(timeout_s: float) -> list[dict]:
    conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=timeout_s)
    try:
        try:
            conn.request("GET", MODELS_PATH, headers={"Accept": "application/json"})
            resp = conn.getresponse()
        except TimeoutError as exc:
            raise RuntimeError("llama.cpp models query timed out.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(
                f"llama.cpp models query failed ({type(exc).__name__})."
            ) from exc

        status = resp.status
        if 300 <= status < 400:
            raise RuntimeError(
                f"llama.cpp models query rejected unexpected redirect (HTTP {status})."
            )
        if status != 200:
            raise RuntimeError(f"llama.cpp models query failed with HTTP {status}.")

        try:
            raw = resp.read(MAX_MODELS_BODY_BYTES + 1)
        except TimeoutError as exc:
            raise RuntimeError("llama.cpp models response timed out.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(
                f"llama.cpp models response failed ({type(exc).__name__})."
            ) from exc
    finally:
        conn.close()

    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_MODELS_BODY_BYTES:
        raise RuntimeError("llama.cpp models response exceeded size limit.")

    try:
        payload = json.loads(bytes(raw).decode("utf-8", errors="replace"))
    except (ValueError, TypeError) as exc:
        raise RuntimeError("llama.cpp models response returned invalid JSON.") from exc

    if not isinstance(payload, dict) or "data" not in payload:
        raise RuntimeError("llama.cpp models response missing data list.")
    data = payload["data"]
    if type(data) is not list:
        raise RuntimeError("llama.cpp models response missing data list.")
    return [item for item in data if isinstance(item, dict)]


def _post_load_model(model_name: str, timeout_s: float) -> None:
    payload = json.dumps({"model": model_name}, allow_nan=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=timeout_s)
    try:
        try:
            conn.request("POST", LOAD_MODEL_PATH, body=payload, headers=headers)
            resp = conn.getresponse()
        except TimeoutError as exc:
            raise RuntimeError("llama.cpp model load request timed out.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(
                f"llama.cpp model load request failed ({type(exc).__name__})."
            ) from exc

        status = resp.status
        if 300 <= status < 400:
            raise RuntimeError(
                f"llama.cpp model load rejected unexpected redirect (HTTP {status})."
            )
        if status != 200:
            reason = _extract_safe_error_reason(resp)
            if reason:
                raise RuntimeError(
                    f"llama.cpp model load failed with HTTP {status}: {reason}."
                )
            raise RuntimeError(f"llama.cpp model load failed with HTTP {status}.")
    finally:
        conn.close()


def ensure_model_loaded(
    model: str,
    *,
    timeout: float = DEFAULT_LOAD_TIMEOUT,
    poll_interval: float = 0.5,
) -> None:
    """Ensure the requested model is loaded on the loopback llama.cpp server."""
    model_name = _validate_model(model)
    timeout_s = _validate_timeout(timeout)
    poll_s = _validate_poll_interval(poll_interval)

    deadline = time.monotonic() + timeout_s
    entries = _get_models_payload(min(timeout_s, 10.0))
    match = next((item for item in entries if item.get("id") == model_name), None)
    if match is None:
        raise RuntimeError("Requested model is not registered on the llama.cpp server.")

    status_obj = match.get("status")
    if status_obj is None:
        return
    if isinstance(status_obj, dict) and status_obj.get("value") == "loaded":
        return

    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise RuntimeError("Timed out waiting for llama.cpp model to load.")
    _post_load_model(model_name, min(remaining, 30.0))

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise RuntimeError("Timed out waiting for llama.cpp model to load.")
        entries = _get_models_payload(min(remaining, 10.0))
        match = next((item for item in entries if item.get("id") == model_name), None)
        if match is None:
            raise RuntimeError(
                "Requested model is not registered on the llama.cpp server."
            )
        status_obj = match.get("status")
        if status_obj is None:
            return
        if isinstance(status_obj, dict):
            state = status_obj.get("value")
            if state == "loaded":
                return
            if state in ("error", "failed"):
                raise RuntimeError("llama.cpp model failed to load.")
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise RuntimeError("Timed out waiting for llama.cpp model to load.")
        if poll_s > 0.0:
            time.sleep(min(poll_s, remaining))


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
    load_model_if_needed: bool = False,
    load_timeout: float = DEFAULT_LOAD_TIMEOUT,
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
    if not isinstance(load_model_if_needed, bool):
        raise TypeError("load_model_if_needed must be a bool.")
    load_timeout_s = _validate_timeout(load_timeout)

    if load_model_if_needed:
        ensure_model_loaded(model_name, timeout=load_timeout_s)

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
            raise RuntimeError(
                "HTTP 404: ensure the llama.cpp server is started with literal "
                "--host 127.0.0.1, ::1, or [::1] (not localhost), the model is "
                "loaded, and the Ideogram llama.cpp patch is installed."
            )
        if status != 200:
            reason = _extract_safe_error_reason(resp)
            if reason:
                raise RuntimeError(
                    f"llama.cpp ideogram encode failed with HTTP {status}: {reason}."
                )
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
