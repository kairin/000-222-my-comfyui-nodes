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

# Without QWEN_LORA_GLOBS: the .safetensors in any ~/Apps folder whose name has "lora" in it (no LoRA is named here)
DEFAULT_PATTERNS = ["~/Apps/*[Ll][Oo][Rr][Aa]*/**/*.safetensors"]
_PREFIXES = ("diffusion_model.", "transformer.")


@dataclass(frozen=True)
class LoraInfo:
    name: str  # unique adapter name (file stem)
    path: str
    repo: str = ""  # Hugging Face repo it came from (from the manifest); "" if unknown
    remote: str = ""
    size: int = 0


def _glob_files(pattern: str) -> list[str]:
    """Sorted glob matches without files inside dot-subfolders (such as .cache or .Trash)."""
    expanded = os.path.expanduser(pattern)
    base_parts = []
    for part in expanded.replace(os.sep, "/").split("/"):
        if any(ch in part for ch in "*?["):
            break
        base_parts.append(part)
    base = "/".join(base_parts)
    out = []
    for p in sorted(glob.glob(expanded, recursive=True)):
        rel_dirs = os.path.relpath(p, base).replace(os.sep, "/").split("/")[:-1]
        if not any(d.startswith(".") for d in rel_dirs):
            out.append(p)
    return out


def discover(patterns: list[str] | None = None, manifest: str | None = None) -> dict[str, LoraInfo]:
    """Find LoRA files (recursive). ``QWEN_LORA_GLOBS`` (colon separated) overrides defaults.

    If ``manifest`` (or env ``QWEN_LORA_MANIFEST``) points to lora_manifest.json, only
    files listed there are returned. This keeps whole-repo downloads (checkpoints, old
    versions) out of the dropdowns. The downloader puts each repo in
    ``<LORA_DIR>/<repo name>/`` (``<repo name>`` = part of ``repo`` after the last
    ``/``), so a file matches an entry only when its path ends with
    ``/<repo name>/<path_in_repo>`` (or ``/<path_in_repo>`` if the entry has no
    repo). Every entry with a file gets its own row, named by the ``file`` stem, or
    ``<repo name>/<stem>`` when two entries share a stem.
    """
    if patterns is None:
        env = os.environ.get("QWEN_LORA_GLOBS")
        patterns = env.split(":") if env else DEFAULT_PATTERNS
    manifest = manifest or os.environ.get("QWEN_LORA_MANIFEST")
    files = [p for pat in patterns for p in _glob_files(pat)]
    if manifest and os.path.exists(manifest):
        import json
        with open(manifest) as fh:
            return _match_manifest(files, json.load(fh))
    found: dict[str, LoraInfo] = {}
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in found:  # same filename in two folders
            stem = f"{os.path.basename(os.path.dirname(p))}/{stem}"
        found[stem] = LoraInfo(stem, p, "")
    return found


def _match_manifest(files: list[str], entries: list[dict]) -> dict[str, LoraInfo]:
    """One row per manifest entry that has a file on disk; unique row names."""
    wanted = []  # (suffix to match, stem, repo, repo name, path_in_repo)
    for m in entries:
        rel = (m.get("path_in_repo") or "").strip("/")
        if not rel:
            continue
        repo = m.get("repo") or ""
        rname = repo.rstrip("/").rsplit("/", 1)[-1]
        stem = os.path.splitext(os.path.basename(m.get("file") or rel))[0]
        key = ("/" + rname if rname else "") + "/" + rel
        if all(w[0] != key for w in wanted):  # a duplicated manifest entry gives one row
            wanted.append((key, stem, repo, rname, rel))
    picked: dict[int, str] = {}  # entry index -> first matching file, in discovery order
    for p in files:
        norm = "/" + p.replace(os.sep, "/")  # a relative glob result still has a boundary at its start
        for i, w in enumerate(wanted):
            if i not in picked and norm.endswith(w[0]):
                picked[i] = p
    picked = dict(sorted(picked.items(), key=lambda kv: files.index(kv[1])))
    stems = [wanted[i][1] for i in picked]
    names: dict[int, str] = {}
    for i in picked:
        _, stem, _, rname, rel = wanted[i]
        names[i] = stem if stems.count(stem) == 1 else f"{rname}/{stem}" if rname else stem
    clash = {i for i in names if list(names.values()).count(names[i]) > 1}
    for i in clash:  # still clashing (same repo and stem, or no repo): use the path in the repo
        _, _, _, rname, rel = wanted[i]
        names[i] = "/".join(x for x in (rname, os.path.splitext(rel)[0]) if x)
    return {names[i]: LoraInfo(names[i], p, wanted[i][2]) for i, p in picked.items()}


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
