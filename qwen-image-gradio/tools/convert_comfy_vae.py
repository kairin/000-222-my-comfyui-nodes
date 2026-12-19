"""Convert the ComfyUI-style single-file Qwen-Image-2.1 VAE into the diffusers
`AutoencoderKLQwenImage21` folder layout.

Usage (from qwen-image-gradio/, in its uv project):
    uv run python tools/convert_comfy_vae.py \
        --input  qwen_image_2.1_vae_bf16.safetensors \
        --config vae/config.json           # base repo Qwen/Qwen-Image-2.1, vae/config.json
        --output out_dir                   # gets config.json + diffusion_pytorch_model.safetensors

Rules:
* Names: Wan 2.2 nested layout -> diffusers. Leaf rules come from diffusers
  `scripts/convert_wan_to_diffusers.py::convert_vae_22` and
  `loaders/single_file_utils.py::convert_wan_vae_to_diffusers`.
* Shapes: 5-D conv weights `(O, I, 1, kH, kW)` lose dim 2 (`squeeze_dim2`),
  because `QwenImage21CausalConv3d` is an `nn.Conv2d`. Nothing else is reshaped.
* Output dtype: the input dtype is kept (bf16 for the community file). No cast,
  so no value changes. `--dtype float32` is available but adds no information.
* Fails (exit code 2, nothing written) on: unmapped name, duplicate target,
  missing target, or a shape that does not match the model built from config.

Only the standard library, torch and safetensors are needed for `map_state_dict`;
diffusers is needed for the target key list (built on the meta device).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

RES_LEAF = {
    "residual.0.gamma": "norm1.gamma",
    "residual.2.weight": "conv1.weight",
    "residual.2.bias": "conv1.bias",
    "residual.3.gamma": "norm2.gamma",
    "residual.6.weight": "conv2.weight",
    "residual.6.bias": "conv2.bias",
    "shortcut.weight": "conv_shortcut.weight",
    "shortcut.bias": "conv_shortcut.bias",
}
ATTN_LEAF = {"norm.gamma", "to_qkv.weight", "to_qkv.bias", "proj.weight", "proj.bias"}
RESAMPLE_LEAF = {"resample.1.weight", "resample.1.bias", "time_conv.weight", "time_conv.bias"}
TOP = {
    "conv1.weight": "quant_conv.weight",
    "conv1.bias": "quant_conv.bias",
    "conv2.weight": "post_quant_conv.weight",
    "conv2.bias": "post_quant_conv.bias",
}
SIDE_LEAF = {
    "conv1.weight": "conv_in.weight",
    "conv1.bias": "conv_in.bias",
    "head.0.gamma": "norm_out.gamma",
    "head.2.weight": "conv_out.weight",
    "head.2.bias": "conv_out.bias",
}
NESTED = re.compile(r"^(encoder\.downsamples|decoder\.upsamples)\.(\d+)\.(?:downsamples|upsamples)\.(\d+)\.(.+)$")
MIDDLE = re.compile(r"^(encoder|decoder)\.middle\.(\d)\.(.+)$")


class MappingError(ValueError):
    pass


def map_key(key: str) -> str:
    """Return the diffusers name for one community name, or raise MappingError."""
    if key in TOP:
        return TOP[key]
    side, _, rest = key.partition(".")
    if side in ("encoder", "decoder") and rest in SIDE_LEAF:
        return f"{side}.{SIDE_LEAF[rest]}"
    m = MIDDLE.match(key)
    if m:
        side, idx, leaf = m.groups()
        if idx in ("0", "2") and leaf in RES_LEAF:
            return f"{side}.mid_block.resnets.{int(idx) // 2}.{RES_LEAF[leaf]}"
        if idx == "1" and leaf in ATTN_LEAF:
            return f"{side}.mid_block.attentions.0.{leaf}"
        raise MappingError(f"unmapped middle tensor: {key}")
    m = NESTED.match(key)
    if m:
        group, block, sub, leaf = m.groups()
        side, blocks, sampler = (
            ("encoder", "down_blocks", "downsampler") if group.startswith("encoder") else ("decoder", "up_blocks", "upsampler")
        )
        if leaf in RES_LEAF:
            return f"{side}.{blocks}.{block}.resnets.{sub}.{RES_LEAF[leaf]}"
        if leaf in RESAMPLE_LEAF:
            # `sub` is the position after the resnets; the target model check
            # below rejects a resample at an unexpected block.
            return f"{side}.{blocks}.{block}.{sampler}.{leaf}"
        raise MappingError(f"unmapped block tensor: {key}")
    raise MappingError(f"unmapped tensor: {key}")


def needs_squeeze(src_shape, dst_shape) -> bool:
    return len(src_shape) == 5 and src_shape[2] == 1 and len(dst_shape) == 4


def build_mapping(src_shapes: dict, dst_shapes: dict) -> dict:
    """Map every source tensor exactly once onto every target tensor.

    src_shapes / dst_shapes: name -> shape (list or tuple).
    Returns {src_name: {"target": dst_name, "ops": [..], "src_shape": .., "dst_shape": ..}}.
    """
    out, seen, errors = {}, {}, []
    for src in sorted(src_shapes):
        try:
            dst = map_key(src)
        except MappingError as e:
            errors.append(str(e))
            continue
        if dst in seen:
            errors.append(f"duplicate target {dst}: {seen[dst]} and {src}")
            continue
        if dst not in dst_shapes:
            errors.append(f"target not in model: {src} -> {dst}")
            continue
        s, d = list(src_shapes[src]), list(dst_shapes[dst])
        ops = []
        if needs_squeeze(s, d):
            ops.append("squeeze_dim2")
            s2 = s[:2] + s[3:]
        else:
            s2 = s
        if s2 != d:
            errors.append(f"shape mismatch {src} {s} -> {dst} {d}")
            continue
        seen[dst] = src
        out[src] = {"target": dst, "ops": ops, "src_shape": s, "dst_shape": d}
    missing = sorted(set(dst_shapes) - set(seen))
    if missing:
        errors.append(f"{len(missing)} model tensors not covered, e.g. {missing[:5]}")
    if errors:
        raise MappingError("; ".join(errors[:20]) + (f" (+{len(errors) - 20} more)" if len(errors) > 20 else ""))
    return out


def map_state_dict(state_dict: dict, dst_shapes: dict) -> tuple[dict, dict]:
    """Apply build_mapping to real tensors. Returns (new_state_dict, mapping)."""
    mapping = build_mapping({k: tuple(v.shape) for k, v in state_dict.items()}, dst_shapes)
    new = {}
    for src, info in mapping.items():
        t = state_dict[src]
        if "squeeze_dim2" in info["ops"]:
            t = t.squeeze(2)
        new[info["target"]] = t.contiguous()
    return new, mapping


def target_shapes(config_path: Path) -> dict:
    import torch
    from diffusers import AutoencoderKLQwenImage21

    cfg = json.loads(Path(config_path).read_text())
    with torch.device("meta"):
        model = AutoencoderKLQwenImage21.from_config(cfg)
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    import torch
    from safetensors.torch import load_file, save_file

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--dtype", choices=["keep", "bfloat16", "float32"], default="keep")
    ap.add_argument("--mapping-out", type=Path, help="also write the mapping as JSON")
    a = ap.parse_args(argv)

    sd = load_file(str(a.input))
    try:
        new, mapping = map_state_dict(sd, target_shapes(a.config))
    except MappingError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    if a.dtype != "keep":
        new = {k: v.to(getattr(torch, a.dtype)) for k, v in new.items()}
    dtypes = sorted({str(v.dtype).removeprefix("torch.") for v in new.values()})

    a.output.mkdir(parents=True, exist_ok=True)
    out_file = a.output / "diffusion_pytorch_model.safetensors"
    # sorted keys + fixed metadata -> byte-identical output for the same input
    save_file({k: new[k] for k in sorted(new)}, str(out_file), metadata={"format": "pt"})
    shutil.copyfile(a.config, a.output / "config.json")
    if a.mapping_out:
        a.mapping_out.write_text(json.dumps(mapping, indent=1, sort_keys=True))
    n_sq = sum("squeeze_dim2" in m["ops"] for m in mapping.values())
    print(f"wrote {out_file} ({len(new)} tensors, {n_sq} squeezed, dtype={','.join(dtypes)}, sha256={sha256(out_file)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
