"""Versioned, bounded JSON and safetensors messages. No executable serialization."""

import json
import re
import struct

LIMIT = 512 * 1024**2
PORT = 18246
ROUTE = "/v1/encode"
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_REQUEST_ID = re.compile(r"[0-9a-f]{32}\Z")
_WORKER = re.compile(r"[A-Za-z0-9_.-]{1,64}\Z")
_DTYPES = {"torch.float32", "torch.float16", "torch.bfloat16"}


def validate_identity(identity):
    """Return a canonical verified-worker identity or raise ``ValueError``."""
    if not isinstance(identity, dict):
        raise ValueError("Invalid worker identity")  # noqa: TRY004 - wire errors share one exception
    required = {"version", "worker", "release", "type", "sha256", "lora_sha256"}
    if (
        set(identity) != required
        or type(identity["version"]) is not int
        or identity["version"] != 1
    ):
        raise ValueError("Invalid worker identity")
    if not all(
        isinstance(identity[key], str) and _WORKER.fullmatch(identity[key])
        for key in ("worker", "release", "type")
    ):
        raise ValueError("Invalid worker identity")
    hashes = identity["sha256"]
    if (
        not isinstance(hashes, list)
        or not hashes
        or not all(isinstance(value, str) and _HEX.fullmatch(value) for value in hashes)
    ):
        raise ValueError("Invalid worker identity")
    lora = identity["lora_sha256"]
    if lora is not None and (not isinstance(lora, str) or not _HEX.fullmatch(lora)):
        raise ValueError("Invalid worker identity")
    return {
        "version": 1,
        "worker": identity["worker"],
        "release": identity["release"],
        "type": identity["type"],
        "sha256": list(hashes),
        "lora_sha256": lora,
    }


def _validate_verified(verified):
    if not isinstance(verified, dict) or set(verified) != {
        "request_id",
        "profile",
        "identity",
    }:
        raise ValueError("Invalid verified request")
    if not isinstance(verified["request_id"], str) or not _REQUEST_ID.fullmatch(
        verified["request_id"]
    ):
        raise ValueError("Invalid verified request")
    if not isinstance(verified["profile"], str) or not _WORKER.fullmatch(
        verified["profile"]
    ):
        raise ValueError("Invalid verified request")
    return {
        "request_id": verified["request_id"],
        "profile": verified["profile"],
        "identity": validate_identity(verified["identity"]),
    }


def pack(meta, tensors):
    from safetensors.torch import save

    header = json.dumps(meta, allow_nan=False).encode()
    if len(header) > 1024**2 or sum(t.nbytes for t in tensors.values()) > LIMIT:
        raise ValueError("Encoder message too large")
    data = save({k: v.detach().cpu().contiguous() for k, v in tensors.items()})
    result = struct.pack(">I", len(header)) + header + data
    if len(result) > LIMIT:
        raise ValueError("Encoder message too large")
    return result


def unpack(body):
    from safetensors.torch import load

    if not 12 <= len(body) <= LIMIT:
        raise ValueError("Invalid message size")
    length = struct.unpack_from(">I", body)[0]
    if not 0 < length <= 1024**2:
        raise ValueError("Invalid header")
    meta = json.loads(body[4 : 4 + length])
    if not isinstance(meta, dict):
        raise TypeError("Invalid metadata")
    return meta, load(body[4 + length :])


def encode_result(conditions, caption):
    import torch

    tensors, rows = {}, []
    for index, (features, fields) in enumerate(conditions):
        tensors[str(index)] = features
        plain = {}
        for key, value in fields.items():
            if isinstance(value, torch.Tensor):
                tensors[f"{index}/{key}"] = value
            else:
                plain[key] = value
        rows.append(plain)
    return pack({"rows": rows, "caption": caption}, tensors)


def decode_result(body):
    meta, tensors = unpack(body)
    result = []
    for i, fields in enumerate(meta["rows"]):
        prefix = f"{i}/"
        fields.update(
            {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
        )
        result.append([tensors[str(i)], fields])
    if not result or not isinstance(meta["caption"], str):
        raise ValueError("Invalid encoder result")
    return result, meta["caption"]


def _validate_conditioning(features):
    """Validate the exact conditioning tensor contract for verified replies."""
    if (
        str(features.dtype) not in _DTYPES
        or not bool(features.isfinite().all())
        or features.ndim != 3
        or features.shape[0] != 1
        or features.shape[1] < 1
        or features.shape[2] != 53248
    ):
        raise ValueError("Invalid verified conditioning")


def _verified_rows(meta, tensors):
    """Reconstruct verified rows without silently replacing or ignoring fields."""
    import torch

    plain = meta.get("rows")
    if (
        not isinstance(plain, list)
        or not plain
        or not isinstance(meta.get("caption"), str)
        or any(not isinstance(row, dict) for row in plain)
    ):
        raise ValueError("Invalid verified rows")
    # JSON decoding also accepts non-finite numbers, including nested values.
    json.dumps(plain, allow_nan=False)
    fields = {str(i): row.copy() for i, row in enumerate(plain)}
    rows = []
    for index, row in fields.items():
        features = tensors.get(index)
        if features is None:
            raise ValueError("Missing verified conditioning")
        _validate_conditioning(features)
        rows.append([features, row])
    for name, value in tensors.items():
        index, sep, key = name.partition("/")
        if index not in fields:
            raise ValueError("Unknown verified tensor row")
        if not sep:
            continue
        if not key or "/" in key or key in fields[index]:
            raise ValueError("Ambiguous verified tensor field")
        if not bool(value.isfinite().all()):
            raise ValueError("Non-finite verified metadata")
        fields[index][key] = value

    for features, row in rows:
        if "attention_mask" in row:
            mask = row["attention_mask"]
            if (
                not isinstance(mask, torch.Tensor)
                or mask.shape != features.shape[:2]
                or mask.is_complex()
                or not bool(((mask == 0) | (mask == 1)).all())
            ):
                raise ValueError("Invalid verified attention mask")
        pooled = row.get("pooled_output")
        if pooled is not None and (
            not isinstance(pooled, torch.Tensor)
            or str(pooled.dtype) not in _DTYPES
            or pooled.ndim != 2
            or pooled.shape[0] != features.shape[0]
            or pooled.shape[1] < 1
        ):
            raise ValueError("Invalid verified pooled output")
    return rows


def bind_result(body, verified):
    """Bind a legacy result to a verified request without changing its rows."""
    verified = _validate_verified(verified)
    meta, tensors = unpack(body)
    rows = _verified_rows(meta, tensors)
    descriptions = []
    for features, _fields in rows:
        descriptions.append(
            {
                "shape": list(features.shape),
                "dtype": str(features.dtype).removeprefix("torch."),
            }
        )
    meta["verified"] = verified
    meta["verified_rows"] = descriptions
    header = json.dumps(meta, allow_nan=False, separators=(",", ":")).encode()
    from safetensors.torch import save

    result = (
        struct.pack(">I", len(header))
        + header
        + save(
            {key: value.detach().cpu().contiguous() for key, value in tensors.items()}
        )
    )
    if len(result) > LIMIT:
        raise ValueError("Encoder message too large")
    return result


def decode_verified_result(body, verified):
    """Decode and validate a result bound to the caller's verified request."""
    verified = _validate_verified(verified)
    meta, tensors = unpack(body)
    if meta.get("verified") != verified:
        raise ValueError("Verified request mismatch")
    rows = _verified_rows(meta, tensors)
    descriptions = meta.get("verified_rows")
    if not isinstance(descriptions, list) or len(descriptions) != len(rows):
        raise ValueError("Invalid verified row metadata")
    for (features, _fields), description in zip(rows, descriptions, strict=True):
        if not isinstance(description, dict) or description.get("shape") != list(
            features.shape
        ):
            raise ValueError("Invalid verified row metadata")
        if description.get("dtype") != str(features.dtype).removeprefix("torch."):
            raise ValueError("Invalid verified row metadata")
    return rows, meta["caption"]
