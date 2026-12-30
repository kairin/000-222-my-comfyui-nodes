"""Optional Krea 2 Edit environment, assets, and ComfyUI graph helpers.

Adapted from the Krea 2 Edit notebook cells into reusable functions. No module-level
network calls, no interactive prompts, and no dependency on a runner `flow` object.
Subprocess and HTTP helpers accept injectable callables for offline tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

FIXED_UNET_URL = "https://huggingface.co/vantagewithai/Krea-2-Turbo-GGUF/resolve/main/krea2_turbo-Q6_K.gguf"
TEXT_ENCODER_URL = "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"
VAE_URL = "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors"
DEFAULT_LORA_URL = "https://huggingface.co/conradlocke/krea2-identity-edit/resolve/main/krea2_identity_edit_v1_2.safetensors"

UNET_FILENAME = "krea2_turbo-Q6_K.gguf"
TEXT_ENCODER_FILENAME = "qwen3vl_4b_fp8_scaled.safetensors"
VAE_FILENAME = "qwen_image_vae.safetensors"
DEFAULT_LORA_FILENAME = "krea2_identity_edit_v1_2.safetensors"

COMFY_REPO = "https://github.com/comfyanonymous/ComfyUI"
KREA_NODE_REPO = "https://github.com/lbouaraba/comfyui-krea2edit"
GGUF_NODE_REPO = "https://github.com/city96/ComfyUI-GGUF"

SAMPLERS = (
    "euler",
    "euler_ancestral",
    "dpmpp_2m",
    "dpmpp_sde",
    "dpmpp_2m_sde",
    "dpmpp_3m_sde",
    "uni_pc",
    "lcm",
)
SCHEDULERS = (
    "normal",
    "karras",
    "exponential",
    "sgm_uniform",
    "simple",
    "ddim_uniform",
    "beta",
)


def _run(cmd, run=subprocess.run, **kwargs):
    return run(cmd, check=True, **kwargs)


def setup_workspace(workspace="/content/ComfyUI", python=None, run=subprocess.run):
    """Clone or update ComfyUI and the Krea2Edit and GGUF nodes with uv package installs."""
    ws = Path(workspace)
    py = str(python or sys.executable)
    ws.mkdir(parents=True, exist_ok=True)

    if not (ws / ".git").is_dir():
        _run(["git", "clone", "--depth", "1", COMFY_REPO, str(ws)], run)
    else:
        _run(["git", "-C", str(ws), "pull"], run)
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            py,
            "-q",
            "-r",
            str(ws / "requirements.txt"),
        ],
        run,
    )
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            py,
            "-q",
            "gguf",
            "torchsde",
            "websocket-client",
        ],
        run,
    )

    for repo, name in (
        (KREA_NODE_REPO, "comfyui-krea2edit"),
        (GGUF_NODE_REPO, "ComfyUI-GGUF"),
    ):
        node_dir = ws / "custom_nodes" / name
        if not node_dir.is_dir():
            _run(["git", "clone", repo, str(node_dir)], run)
        else:
            _run(["git", "-C", str(node_dir), "pull"], run)
        if name == "ComfyUI-GGUF" and (node_dir / "requirements.txt").is_file():
            _run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    py,
                    "-q",
                    "-r",
                    str(node_dir / "requirements.txt"),
                ],
                run,
            )
    return ws


def model_dirs(workspace="/content/ComfyUI"):
    ws = Path(workspace)
    return {
        "unet": ws / "models/unet",
        "clip": ws / "models/clip",
        "text_encoders": ws / "models/text_encoders",
        "vae": ws / "models/vae",
        "loras": ws / "models/loras",
        "input": ws / "input",
    }


def download_file(
    url, target_dir, filename=None, min_bytes=1_000_000, run=subprocess.run
):
    """Download with aria2c resume. Only files with a verified completion record pass cache checks."""
    if not url or not url.strip():
        return None
    clean = url.strip()
    if filename is None:
        filename = os.path.basename(urllib.parse.urlparse(clean).path)
    if not filename or filename in (".", "..") or "/" in filename or "\\" in filename:
        raise ValueError("Invalid download filename")
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)

    def state_for(name):
        p = target / name
        done_side = target / (name + ".source-url")
        part_side = target / (name + ".partial-url")
        aria = target / (name + ".aria2")
        cached = (
            p.is_file()
            and not p.is_symlink()
            and not aria.exists()
            and done_side.is_file()
            and done_side.read_text(encoding="utf-8") == clean
            and p.stat().st_size > min_bytes
        )
        partial_mine = (
            part_side.is_file()
            and part_side.read_text(encoding="utf-8") == clean
            and aria.is_file()
        )
        occupied_by_other = p.exists() and not cached and not partial_mine
        return cached, partial_mine, occupied_by_other

    stem, ext = os.path.splitext(filename)
    url_tag = hashlib.sha256(clean.encode()).hexdigest()[:10]
    candidates = [filename, f"{stem}-{url_tag}{ext}"] + [
        f"{stem}-{url_tag}-{i}{ext}" for i in range(1, 200)
    ]
    base_name = None
    for cand in candidates:
        cached, _pm, occupied = state_for(cand)
        if cached:
            return target / cand
        if not occupied:
            base_name = cand
            break
    if base_name is None:
        raise RuntimeError("No free download filename available")

    dest = target / base_name
    sidecar = target / (base_name + ".source-url")
    partial_side = target / (base_name + ".partial-url")
    aria2_ctl = target / (base_name + ".aria2")
    cmd = [
        "aria2c",
        "--console-log-level=error",
        "--summary-interval=10",
        "-c",
        "-x",
        "16",
        "-s",
        "16",
        "-k",
        "1M",
        "-o",
        base_name,
        clean,
        "-d",
        str(target),
    ]
    partial_side.write_text(clean, encoding="utf-8")
    _run(cmd, run)
    if (
        not dest.is_file()
        or dest.is_symlink()
        or aria2_ctl.exists()
        or dest.stat().st_size <= min_bytes
    ):
        raise RuntimeError(
            "Downloader did not produce a complete target file of expected minimum size"
        )
    sidecar.write_text(clean, encoding="utf-8")
    if partial_side.exists():
        partial_side.unlink()
    return dest


def _bind_fixed_name(path, expected_name):
    """Ensure expected_name points to the freshly verified download bytes (move unrelated stale file aside)."""
    path = Path(path)
    target = path.parent / expected_name
    if path == target:
        return target
    if target.exists():
        target_sha = _sha256(target)
        backup = path.parent / (expected_name + ".replaced-" + target_sha[:10])
        idx = 0
        while backup.exists():
            if (
                backup.is_file()
                and not backup.is_symlink()
                and _sha256(backup) == target_sha
            ):
                break
            idx += 1
            backup = path.parent / (
                expected_name + f".replaced-{target_sha[:10]}-{idx}"
            )
        if not backup.exists():
            import shutil as _shutil

            _shutil.copyfile(target, backup)
            if _sha256(backup) != target_sha:
                raise RuntimeError(
                    "Backup verification failed before replacing legacy file"
                )
    os.replace(path, target)
    sidecar = path.parent / (path.name + ".source-url")
    if sidecar.is_file():
        os.replace(sidecar, target.parent / (target.name + ".source-url"))
    return target


def fetch_assets(
    workspace="/content/ComfyUI",
    extra_lora_url="",
    lora_source="default",
    run=subprocess.run,
):
    """Fetch the fixed Krea 2 base weights and optional LoRA. Returns active LoRA filename."""
    dirs = model_dirs(workspace)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    _bind_fixed_name(
        download_file(FIXED_UNET_URL, dirs["unet"], run=run), UNET_FILENAME
    )
    enc = _bind_fixed_name(
        download_file(TEXT_ENCODER_URL, dirs["clip"], run=run), TEXT_ENCODER_FILENAME
    )
    _bind_fixed_name(download_file(VAE_URL, dirs["vae"], run=run), VAE_FILENAME)
    default_lora_path = download_file(DEFAULT_LORA_URL, dirs["loras"], run=run)

    clip_dst = dirs["text_encoders"] / TEXT_ENCODER_FILENAME
    if clip_dst.exists() or clip_dst.is_symlink():
        if clip_dst.is_symlink() and clip_dst.resolve() == enc.resolve():
            pass
        elif clip_dst.is_symlink():
            clip_dst.unlink()
        else:
            raise RuntimeError(f"Refusing to replace non-symlink file at {clip_dst}")
    if not clip_dst.exists():
        rel_target = os.path.relpath(enc.resolve(), clip_dst.parent)
        clip_dst.symlink_to(rel_target)
    if not clip_dst.exists():
        raise RuntimeError("Encoder symlink target missing after link")

    active = default_lora_path.name
    if lora_source == "url" and extra_lora_url and extra_lora_url.strip():
        clean = extra_lora_url.strip()
        name = os.path.basename(urllib.parse.urlparse(clean).path)
        if not name.endswith((".safetensors", ".pt", ".ckpt")):
            name = "downloaded_lora.safetensors"
        downloaded = download_file(clean, dirs["loras"], name, run=run)
        if downloaded is not None:
            active = downloaded.name
    return active


def build_graph(
    source_image="source_input.png",
    instruction="Change her outfit to a red raincoat.",
    *,
    second_image=None,
    width=1024,
    height=1024,
    ref_boost=4.0,
    grounding_px=768,
    fit_mode="fit",
    lora_filename=DEFAULT_LORA_FILENAME,
    lora_strength=1.0,
    steps=10,
    cfg=1.0,
    sampler_name="euler",
    scheduler="beta",
    seed=None,
    filename_prefix="krea2-edit",
):
    """Build a Krea2Edit ComfyUI prompt graph with validated parameters."""
    if not isinstance(source_image, str) or not source_image.strip():
        raise ValueError("source_image must be a non-empty filename")
    if not isinstance(instruction, str):
        raise TypeError("instruction must be a string")
    if (
        not isinstance(width, int)
        or isinstance(width, bool)
        or not 256 <= width <= 2048
    ):
        raise ValueError("width out of range")
    if (
        not isinstance(height, int)
        or isinstance(height, bool)
        or not 256 <= height <= 2048
    ):
        raise ValueError("height out of range")
    if fit_mode not in ("fit", "crop"):
        raise ValueError("fit_mode must be fit or crop")
    if sampler_name not in SAMPLERS or scheduler not in SCHEDULERS:
        raise ValueError("Unsupported sampler or scheduler")
    if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= 100:
        raise ValueError("steps out of range")
    if lora_strength < 0:
        raise ValueError("lora_strength must be non-negative")
    if seed is None or seed == 0:
        seed = random.randint(1, 1125899906842624)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    graph = {
        "55": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": UNET_FILENAME}},
        "56": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": TEXT_ENCODER_FILENAME,
                "type": "krea2",
                "device": "default",
            },
        },
        "57": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_FILENAME}},
        "72": {"class_type": "LoadImage", "inputs": {"image": source_image}},
        "73": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["72", 0], "vae": ["57", 0]},
        },
        "82": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
    }
    model_out = ["55", 0]
    if lora_strength > 0 and lora_filename and lora_filename.lower() != "none":
        graph["71"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": lora_filename,
                "strength_model": lora_strength,
                "model": ["55", 0],
            },
        }
        model_out = ["71", 0]

    patch = {
        "model": model_out,
        "source_latent": ["73", 0],
        "vae": ["57", 0],
        "source_image": ["72", 0],
        "target_latent": ["82", 0],
        "ref_boost": ref_boost,
        "ref_boost_a": 1.0,
        "fit_mode": fit_mode,
    }
    pos = {
        "clip": ["56", 0],
        "prompt": instruction,
        "image": ["72", 0],
        "grounding_px": grounding_px,
    }
    neg = {
        "clip": ["56", 0],
        "prompt": "",
        "image": ["72", 0],
        "grounding_px": grounding_px,
    }
    if second_image:
        graph["90"] = {"class_type": "LoadImage", "inputs": {"image": second_image}}
        graph["92"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["90", 0], "vae": ["57", 0]},
        }
        patch["source_latent_b"] = ["92", 0]
        patch["source_image_b"] = ["90", 0]
        pos["image_b"] = ["90", 0]
        neg["image_b"] = ["90", 0]

    graph["79"] = {"class_type": "Krea2EditModelPatch", "inputs": patch}
    graph["84"] = {"class_type": "Krea2EditGroundedEncode", "inputs": pos}
    graph["85"] = {"class_type": "Krea2EditGroundedEncode", "inputs": neg}
    graph["53"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": 1.0,
            "model": ["79", 0],
            "positive": ["84", 0],
            "negative": ["85", 0],
            "latent_image": ["82", 0],
        },
    }
    graph["54"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["53", 0], "vae": ["57", 0]},
    }
    graph["29"] = {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": filename_prefix, "images": ["54", 0]},
    }
    return graph


def ensure_server(
    workspace="/content/ComfyUI",
    base_url="http://127.0.0.1:8188",
    timeout_s=3600,
    sleep=time.sleep,
    opener=None,
):
    """Return once a ComfyUI server answers on base_url, starting one if needed."""
    open_url = opener or (lambda req, **kw: urllib.request.urlopen(req, timeout=5))
    req = urllib.request.Request(base_url + "/system_stats")

    def up():
        try:
            with open_url(req) as r:
                return r.status == 200
        except OSError:
            return False

    if up():
        return True
    subprocess.Popen(
        [sys.executable, "main.py", "--port", base_url.rsplit(":", 1)[-1]],
        cwd=workspace,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if up():
            return True
        sleep(2)
    raise TimeoutError("ComfyUI server did not become ready")


def submit_and_wait(
    graph,
    base_url="http://127.0.0.1:8188",
    timeout_s=1800,
    sleep=time.sleep,
    opener=None,
):
    """Submit a prompt graph and return its history entry when complete."""
    open_url = opener or (lambda req, **kw: urllib.request.urlopen(req, timeout=30))
    data = json.dumps({"prompt": graph}).encode()
    req = urllib.request.Request(
        base_url + "/prompt", data=data, headers={"Content-Type": "application/json"}
    )
    with open_url(req) as resp:
        payload = json.loads(resp.read().decode())
    prompt_id = payload.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id.strip():
        raise RuntimeError(f"ComfyUI prompt rejected: {payload.get('error', payload)}")

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with open_url(
            urllib.request.Request(f"{base_url}/history/{prompt_id}")
        ) as resp:
            history = json.loads(resp.read().decode())
        if prompt_id in history:
            entry = history[prompt_id]
            status = (entry.get("status") or {}).get("status_str")
            if status and status != "success":
                raise RuntimeError(f"ComfyUI run failed with status {status}")
            return entry
        sleep(1)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out")


def output_paths(entry, workspace="/content/ComfyUI"):
    """Resolve output image paths reported by ComfyUI history under workspace/output."""
    out_root = (Path(workspace) / "output").resolve()
    paths = []
    for node_out in (entry.get("outputs") or {}).values():
        for image in node_out.get("images", []):
            name = image.get("filename", "")
            if not name or Path(name).name != name:
                raise ValueError("Unexpected image filename in history")
            sub = image.get("subfolder") or ""
            if Path(sub).is_absolute() or ".." in Path(sub).parts:
                raise ValueError("Unexpected image subfolder in history")
            p = (out_root / sub / name).resolve()
            if not p.is_relative_to(out_root):
                raise ValueError("Image path escapes output directory")
            paths.append(p)
    return paths


def _sha256(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def copy_verified(src, dest_dir):
    """Copy a result file to dest_dir and confirm identical SHA-256. Never overwrites different bytes."""
    src = Path(src)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_digest = _sha256(src)
    dst = dest_dir / src.name
    if dst.exists() and _sha256(dst) != src_digest:
        dst = dest_dir / f"{src_digest[:12]}-{src.name}"
    try:
        with src.open("rb") as f_in, dst.open("xb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    except FileExistsError:
        if _sha256(dst) != src_digest:
            raise RuntimeError("Copy destination has conflicting bytes")
    if _sha256(dst) != src_digest:
        raise RuntimeError("Copy verification failed")
    return dst
