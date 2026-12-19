"""LoRA discovery + conversion for Qwen-Image-2.1 (diffusers layout).

Many Qwen-Image-2.1 LoRAs (BFS, "Fix", other ComfyUI-trained files) target the
*fused* SwiGLU layer ``img_mlp.gate_up``. The diffusers transformer has it split
into ``img_mlp.gate_layer`` (gate, first half) and ``img_mlp.proj`` (up, second
half). Loaded as-is, diffusers silently skips those MLP modules. We split them
in memory, so nothing extra is written to disk.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import torch
from safetensors.torch import load_file

DEFAULT_PATTERNS = [
    "~/Apps/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/*.safetensors",
    "~/Apps/Qwen-Image-2.1-Fix/*.safetensors",
    "~/Apps/BFS-Best-Face-Swap/*2.1*.safetensors",
]
_PREFIXES = ("diffusion_model.", "transformer.")


@dataclass(frozen=True)
class LoraInfo:
    name: str  # unique adapter name (file stem)
    path: str
    repo: str = ""  # Hugging Face repo it came from (from the manifest); "" if unknown


def discover(patterns: list[str] | None = None, manifest: str | None = None) -> dict[str, LoraInfo]:
    """Find LoRA files (recursive). ``QWEN_LORA_GLOBS`` (colon separated) overrides defaults.

    If ``manifest`` (or env ``QWEN_LORA_MANIFEST``) points to lora_manifest.json, only
    files listed there are returned, matched by path suffix, and named by the
    manifest's ``file`` stem. This keeps whole-repo downloads (checkpoints, old
    versions) out of the dropdowns.
    """
    if patterns is None:
        env = os.environ.get("QWEN_LORA_GLOBS")
        patterns = env.split(":") if env else DEFAULT_PATTERNS
    manifest = manifest or os.environ.get("QWEN_LORA_MANIFEST")
    wanted = None
    if manifest and os.path.exists(manifest):
        import json
        wanted = [(m["path_in_repo"], os.path.splitext(m["file"])[0], m.get("repo", ""))
                  for m in json.load(open(manifest)) if m.get("path_in_repo")]
    found: dict[str, LoraInfo] = {}
    repo_of = ""
    for pat in patterns:
        for p in sorted(glob.glob(os.path.expanduser(pat), recursive=True)):
            stem = os.path.splitext(os.path.basename(p))[0]
            if wanted is not None:
                hit = [(n, r) for rel, n, r in wanted if p.endswith("/" + rel) or p.endswith(rel)]
                if not hit:
                    continue
                stem, repo_of = hit[0]
            elif stem in found:  # same filename in two folders
                stem = f"{os.path.basename(os.path.dirname(p))}/{stem}"
            found[stem] = LoraInfo(stem, p, repo_of)
    return found


def split_fused_gate_up(sd: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], int]:
    """Return (converted state dict, number of fused modules split)."""
    out: dict[str, torch.Tensor] = {}
    n = 0
    for k, v in sd.items():
        if ".img_mlp.gate_up." not in k:
            out[k] = v
            continue
        head, tail = k.split(".img_mlp.gate_up.", 1)
        gate_k = f"{head}.img_mlp.gate_layer.{tail}"
        up_k = f"{head}.img_mlp.proj.{tail}"
        if tail.startswith("lora_A"):  # shared down-projection
            out[gate_k], out[up_k] = v, v.clone()
        elif tail.startswith(("lora_B", "dora_scale")):  # rows = [gate | up]
            out[gate_k], out[up_k] = (t.contiguous() for t in v.chunk(2, dim=0))
            n += tail.startswith("lora_B")
        else:
            raise ValueError(f"Unhandled fused-MLP LoRA key: {k}")
    return out, n


def _module_names(sd: dict[str, torch.Tensor]) -> set[str]:
    mods = set()
    for k in sd:
        for marker in (".lora_A.", ".lora_B.", ".dora_scale"):
            if marker in k:
                m = k.split(marker)[0]
                for p in _PREFIXES:
                    m = m.removeprefix(p)
                mods.add(m)
    return mods


def load_converted(path: str, transformer_keys: set[str] | None = None):
    """Load a LoRA file ready for ``pipe.load_lora_weights``.

    Returns (state_dict, report). If ``transformer_keys`` (the base model's
    state-dict keys) is given, ``report['unmatched']`` lists LoRA modules that
    still have no target.
    """
    sd = load_file(path)
    sd, split = split_fused_gate_up(sd)
    mods = _module_names(sd)
    report = {"modules": len(mods), "fused_mlp_split": split, "unmatched": []}
    if transformer_keys is not None:
        report["unmatched"] = sorted(m for m in mods if f"{m}.weight" not in transformer_keys)
    return sd, report
