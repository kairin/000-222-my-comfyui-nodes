"""Versioned, bounded JSON and safetensors messages. No executable serialization."""

import json
import struct

LIMIT = 512 * 1024**2
PORT = 18246
ROUTE = "/v1/encode"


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
