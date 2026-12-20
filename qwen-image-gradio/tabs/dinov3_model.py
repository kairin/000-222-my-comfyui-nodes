"""DINOv3 backbones shared by the image similarity, few-shot and photo culling tabs. Not a tab (no TAB_ID).

- `BACKBONES`: the image models offered (Meta's DINOv3, gated on Hugging Face), from ViT-S+ to the two ViT-7B models.
- `load(key)`: the processor and model, loaded the first time they are needed and kept for the next call. Small
  backbones wait in CPU memory (bf16, at most MAX_CACHED of them). A 7B model is a big model like Qwen-Image or
  Ideogram: loading it frees them (tabs.gpu.claim_heavy), it stays on its GPU, and it runs under tabs.gpu.HEAVY_LOCK.
  It is offered only where it fits (`heavy_status`).
- `open_images(files, ...)`: the uploaded files, opened small and upright on the CPU (JPEGs are decoded at reduced
  size, so 200 camera photos open in seconds).
- `embed(key, images)`: one L2-normalised vector per image (the model's pooler_output: the class token after the final
  norm for a ViT, the pooled feature map for a ConvNeXt). Only this step runs on the GPU, 16 images per batch.
"""
import contextlib
import functools
import gc
import os
import sys
import threading
import time
from dataclasses import dataclass

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel

from tabs import gpu
from tabs.common import model_repo, path_of
from tabs.gpu import GPU, on_gpu

SMALL_FILES = ("*.json", "model.safetensors")             # config, preprocessor config, the weights; nothing else
SHARDED_FILES = ("*.json", "model-*-of-*.safetensors")    # the same, plus the shard index, for a sharded checkpoint


@dataclass(frozen=True)
class Backbone:
    repo: str          # the Hugging Face repo (gated: the account behind HF_TOKEN must have accepted the licence)
    kind: str          # "vit" or "convnext"
    params: str        # parameters, for the menu
    size_mb: int       # download size (float32 safetensors)
    threshold: float   # photo culling: the default near-duplicate distance (a first guess; see the culling tab)
    note: str          # what it is good for
    heavy: bool = False                 # a big model (the 7B): GPU of 40 GB+, frees the image models, local disk only
    files: tuple[str, ...] = SMALL_FILES   # allow_patterns for the download


BACKBONES = {
    "ViT-S+/16": Backbone("facebook/dinov3-vits16plus-pretrain-lvd1689m", "vit", "29 M", 115, 0.15,
                          "small and fast"),
    "ViT-B/16": Backbone("facebook/dinov3-vitb16-pretrain-lvd1689m", "vit", "86 M", 343, 0.15,
                         "the default: a good balance of speed and detail"),
    "ViT-L/16": Backbone("facebook/dinov3-vitl16-pretrain-lvd1689m", "vit", "303 M", 1213, 0.15,
                         "finer detail, slower"),
    "ViT-L/16 satellite": Backbone("facebook/dinov3-vitl16-pretrain-sat493m", "vit", "303 M", 1213, 0.12,
                                   "trained on satellite images (SAT-493M): for aerial and map images, not photos"),
    "ViT-H+/16": Backbone("facebook/dinov3-vith16plus-pretrain-lvd1689m", "vit", "841 M", 3362, 0.15,
                          "the largest of the small ones: the most detail, the slowest to load"),
    "ViT-7B/16": Backbone("facebook/dinov3-vit7b16-pretrain-lvd1689m", "vit", "6.7 B", 26864, 0.15,
                          "the 7B model all the others were distilled from: the most detail; 13.4 GB on the GPU, "
                          "frees the image model while loaded", heavy=True, files=SHARDED_FILES),
    "ViT-7B/16 satellite": Backbone("facebook/dinov3-vit7b16-pretrain-sat493m", "vit", "6.7 B", 26864, 0.12,
                                    "the 7B model trained on satellite images (SAT-493M): for aerial and map images; "
                                    "13.4 GB on the GPU, frees the image model while loaded",
                                    heavy=True, files=SHARDED_FILES),
    "ConvNeXt tiny": Backbone("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", "convnext", "28 M", 111, 0.12,
                              "a CNN, the fastest"),
    "ConvNeXt base": Backbone("facebook/dinov3-convnext-base-pretrain-lvd1689m", "convnext", "88 M", 350, 0.12,
                              "a CNN, medium"),
    "ConvNeXt large": Backbone("facebook/dinov3-convnext-large-pretrain-lvd1689m", "convnext", "196 M", 785, 0.12,
                               "a CNN, the most detail of the three"),
}
DEFAULT_BACKBONE = "ViT-B/16"
ALLOW_PATTERNS = list(SMALL_FILES)   # kept for callers of the first version
BATCH = 16          # images per forward pass
MAX_CACHED = 3      # small backbones kept in CPU memory (ViT-H+ alone is 1.7 GB in bf16); the 7B is not counted
INPUT_SIDE = 224    # every DINOv3 preprocessor config resizes to 224 x 224
HEAVY_NAME = "DINOv3 7B"               # its name for tabs.gpu.claim_heavy
HEAVY_MIN_GPU_BYTES = 40 * 10**9       # 40 GB (an A100 40GB reports 42.5e9 bytes)

_models: dict[str, tuple] = {}   # small backbones: key -> (processor, model); the last used is last
_heavy: dict[str, tuple] = {}    # the 7B in memory: at most one entry
_load_lock = threading.Lock()
_run_lock = threading.Lock()     # one forward pass at a time on a shared model (Colab: one process, several tabs)

DETAILS = """
[DINOv3](https://huggingface.co/docs/transformers/model_doc/dinov3) (Meta, 2025, [arXiv 2508.10104](https://arxiv.org/abs/2508.10104))
is a self-supervised image model: it turns an image into one vector, and images that look alike get vectors that
point the same way (cosine similarity near 1). It keeps instance-level detail, so two shots of the same scene score
higher than two different scenes of the same kind. **Backbones:** ViT-S+/16, B/16, L/16, H+/16 and ConvNeXt
tiny/base/large (all distilled from DINOv3 ViT-7B on 1.7 B web images, LVD-1689M) and ViT-L/16 satellite (493 M
satellite images, SAT-493M), 0.1 to 3.4 GB each, downloaded on first use and kept in CPU memory (bf16) for the next
run. Images are resized to 224 x 224 for the model.

**The two ViT-7B models** (web and satellite; 6.7 B parameters, a 26.9 GB download, 13.4 GB on the GPU in bf16) are
offered only on a GPU with at least 40 GB, and not on a ZeroGPU Space (its GPU holds the image model) unless the
environment sets LAB_DINO_7B=1 (LAB_DINO_7B=0 turns them off anywhere). Loading one frees the big image model
(Qwen-Image or Ideogram) and the other way round; it is downloaded to the Hugging Face cache (on Colab the local disk,
not the Drive folder). Their GPU time and photo-culling threshold defaults are guesses, not measured.

The weights are under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license) (gated:
the Hugging Face account must accept it).
"""


# ---- where the 7B may run ----
def _truthy(value: str | None) -> bool:
    """The way the spaces package reads a boolean environment variable (spaces.config.boolean)."""
    return value is not None and value.strip().lower() in ("1", "t", "true")


def on_zero_gpu() -> bool:
    """A ZeroGPU Space. The spaces package (0.53) decides this from SPACES_ZERO_GPU (spaces.config.Config.zero_gpu,
    read when spaces is imported); either that or the variable itself counts. A Space with dedicated hardware has no
    SPACES_ZERO_GPU (SPACE_ID alone does not mean ZeroGPU)."""
    spaces = sys.modules.get("spaces")
    config = getattr(getattr(spaces, "config", None), "Config", None)
    return _truthy(os.environ.get("SPACES_ZERO_GPU")) or bool(getattr(config, "zero_gpu", False))


@functools.cache
def heavy_status() -> tuple[bool, str]:
    """(offered, why): whether the 7B models are offered here. LAB_DINO_7B=1 / 0 decides; else not on ZeroGPU, and
    only with a GPU of at least 40 GB. Checked once per process (the ZeroGPU test comes first: no CUDA call there)."""
    forced = os.environ.get("LAB_DINO_7B", "").strip()
    if forced == "0":
        return False, "turned off here (LAB_DINO_7B=0)"
    if forced == "1":
        return True, "turned on here (LAB_DINO_7B=1)"
    if on_zero_gpu():
        return False, ("not on this ZeroGPU Space: its GPU is shared with the image model (the Space can allow it with "
                       "LAB_DINO_7B=1)")
    if not torch.cuda.is_available():
        return False, "needs a GPU with at least 40 GB; there is no GPU here"
    total = torch.cuda.get_device_properties(0).total_memory
    if total < HEAVY_MIN_GPU_BYTES:
        return False, f"needs a GPU with at least 40 GB; this one has {total / 1e9:.0f} GB"
    return True, f"this GPU has {total / 1e9:.0f} GB"


def _resident() -> bool:
    """Keep the 7B on the GPU between calls: a GPU of its own (not ZeroGPU, whose workers get the GPU per call)."""
    return not on_zero_gpu() and torch.cuda.is_available()


# ---- the menu ----
def backbone(key: str) -> Backbone:
    """The backbone for a menu key; a clear error for anything else (and for a 7B model where it is not offered)."""
    if key not in BACKBONES:
        raise gr.Error(f"Pick a backbone: {', '.join(BACKBONES)}.")
    spec = BACKBONES[key]
    if spec.heavy:
        offered, why = heavy_status()
        if not offered:
            raise gr.Error(f"DINOv3 {key} is {why}. Pick a smaller backbone.")
    return spec


def choices() -> list[tuple[str, str]]:
    """The backbone menu: (label with size, key). A 7B model where it is not offered is marked "not available here"."""
    out = []
    for key, b in BACKBONES.items():
        size = f"{b.size_mb / 1000:.1f} GB" if b.size_mb >= 1000 else f"{b.size_mb} MB"
        label = f"{key} · {b.params} · {size}"
        if b.heavy and not heavy_status()[0]:
            label += " · not available here"
        out.append((label, key))
    return out


def backbone_note(key: str) -> str:
    """The line under the backbone choice: the repo, its size and what it is good for (or why it is not offered)."""
    if key not in BACKBONES:
        return ""
    b = BACKBONES[key]
    size = f"{b.size_mb / 1000:.1f} GB" if b.size_mb >= 1000 else f"{b.size_mb} MB"
    note = f"`{b.repo}`: {b.params} parameters, {size} download; {b.note}."
    if b.heavy:
        offered, why = heavy_status()
        note += f" Offered here: {why}." if offered else f" **Not available here:** {why}."
    return note


def short_name(key: str) -> str:
    """For status lines: "DINOv3 ViT-B/16"."""
    return f"DINOv3 {key}"


# ---- loading ----
def _fetch(spec: Backbone) -> str:
    """The backbone's files on local disk (downloaded once). The 7B goes to the Hugging Face cache, never to Drive."""
    try:
        if spec.heavy:
            return model_repo(spec.repo, list(spec.files), keep_on_drive=False)
        return model_repo(spec.repo, list(spec.files))
    except Exception as e:  # noqa: BLE001 - a gated repo without access is the usual cause
        if "gated" in type(e).__name__.lower() or "401" in str(e) or "403" in str(e):
            raise gr.Error(f"{spec.repo} is gated: accept the DINOv3 licence on its model page with the account of "
                           "HF_TOKEN, then try again.") from e
        raise


def _read(folder: str, device: str = "cpu"):
    """(processor, model) from a local folder, in bf16. No locks: a ZeroGPU worker may call it."""
    processor = AutoImageProcessor.from_pretrained(folder)
    model = None
    if device != "cpu":
        try:   # straight to the GPU, shard by shard: no 13 GB copy in CPU memory
            model = AutoModel.from_pretrained(folder, dtype=torch.bfloat16, device_map=device)
        except (ImportError, ValueError, RuntimeError) as e:   # e.g. no accelerate: load on the CPU, then move
            print(f"[{HEAVY_NAME}] device_map load failed ({e!r}); loading on the CPU first", flush=True)
    if model is None:
        model = AutoModel.from_pretrained(folder, dtype=torch.bfloat16).to(device)
    return processor, model.eval()


def release_heavy() -> None:
    """Free the 7B model (tabs.gpu.claim_heavy calls this when Qwen-Image or Ideogram loads)."""
    had = list(_heavy)
    _heavy.clear()
    gc.collect()
    if torch.cuda.is_available() and not on_zero_gpu():
        torch.cuda.empty_cache()
    if had:
        print(f"[{HEAVY_NAME}] unloaded {had[0]}", flush=True)


def _load_heavy(key: str, spec: Backbone):
    """A 7B model: downloaded first (outside HEAVY_LOCK, so image generations go on during a 27 GB download), then the
    other big models are freed and it loads (on its GPU, or in CPU memory on ZeroGPU), under HEAVY_LOCK."""
    folder = None if key in _heavy else _fetch(spec)
    with gpu.HEAVY_LOCK:
        if key in _heavy:
            return _heavy[key]
        folder = folder or _fetch(spec)
        gpu.claim_heavy(HEAVY_NAME, release_heavy)   # frees Qwen-Image or Ideogram
        release_heavy()                              # the other 7B model, if one is loaded
        t = time.perf_counter()
        processor, model = _read(folder, "cuda" if _resident() else "cpu")
        _heavy[key] = (processor, model, folder)
        print(f"[{HEAVY_NAME}] {key} loaded in {time.perf_counter() - t:.0f}s on "
              f"{next(model.parameters()).device}", flush=True)
        return _heavy[key]


def _load(key: str):
    """(processor, model, local folder) of a backbone, loading it if needed."""
    spec = backbone(key)
    if spec.heavy:
        return _load_heavy(key, spec)
    with _load_lock:
        if key in _models:
            _models[key] = _models.pop(key)   # now the most recently used
            return _models[key]
        folder = _fetch(spec)
        processor, model = _read(folder)
        while len(_models) >= MAX_CACHED:
            _models.pop(next(iter(_models)))
        _models[key] = (processor, model, folder)
        return _models[key]


def load(key: str):
    """The (processor, model) of a backbone: downloaded and loaded on first use, then cached.

    Small backbones: CPU memory, bf16. A 7B model: on its GPU (or in CPU memory on ZeroGPU), after freeing the other big
    models. Call it in the main process before a GPU call, so the download happens outside GPU time.
    """
    processor, model, _ = _load(key)
    return processor, model


# ---- images ----
def _open_small(path: str, long_edge: int) -> Image.Image:
    """An image file, upright and RGB, with its long edge at most `long_edge` (JPEGs are decoded at reduced size)."""
    with Image.open(path) as img:
        img.draft("RGB", (long_edge, long_edge))   # JPEG only: decode at 1/2, 1/4 or 1/8 size, still >= long_edge
        img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((long_edge, long_edge), Image.Resampling.BILINEAR)
    return img


def open_images(files, max_files: int, min_files: int = 1, long_edge: int = 512, what: str = "images"):
    """Open uploaded files for a batch tool.

    Args:
        files: Gradio file values (paths, file dicts or (path, caption) pairs).
        max_files: the most files accepted.
        min_files: the fewest usable images needed.
        long_edge: the long edge of the returned images, in pixels.
        what: what to call the files in messages.

    Returns:
        (images, names, skipped): the opened images, their file names, and the names of files that could not be read.
    """
    paths = [p for p in (path_of(f) for f in (files or [])) if p]
    if not paths:
        raise gr.Error(f"Add {what} first.")
    if len(paths) > max_files:
        raise gr.Error(f"At most {max_files} {what} at a time ({len(paths)} were added).")
    images, names, skipped = [], [], []
    for p in paths:
        name = os.path.basename(p)
        try:
            images.append(_open_small(p, long_edge))
            names.append(name)
        except Exception:  # noqa: BLE001 - not an image, or a format Pillow cannot read (HEIC, RAW)
            skipped.append(name)
    if len(images) < min_files:
        raise gr.Error(f"Need at least {min_files} readable {what}; got {len(images)}"
                       + (f" (could not read: {', '.join(skipped[:5])})." if skipped else "."))
    return images, names, skipped


def model_input(images: list[Image.Image]) -> list[Image.Image]:
    """The images at the model's input size (224 x 224, as the processor resizes them): small to send to the GPU."""
    side = (INPUT_SIDE, INPUT_SIDE)
    return [im if im.size == side else im.resize(side, Image.Resampling.BILINEAR) for im in images]


# ---- embedding ----
def gpu_seconds(key: str, images: list, *_args, **_kwargs) -> int:
    """GPU seconds to reserve: 10 s, plus about 0.3 s per image (more for the large backbones), at most 120 s.
    A 7B model (a guess, not measured): 60 s (moving 13.4 GB to the GPU, or reading it in a fresh ZeroGPU worker),
    plus 0.25 s per image, at most 120 s."""
    spec = BACKBONES.get(key)
    if spec is not None and spec.heavy:
        return int(min(120, 60 + 0.25 * len(images or ())))
    size_mb = spec.size_mb if spec is not None else 3400
    return int(min(120, 10 + 0.3 * len(images or ()) * (1 + size_mb / 2000)))


@GPU(duration=gpu_seconds)
def _embed_gpu(key: str, images: list[Image.Image], folder: str | None = None) -> np.ndarray:
    """On the GPU: the L2-normalised pooler_output of each image, as a float32 numpy array [N, dim].

    The model is the one load() kept. A ZeroGPU worker forked before it was loaded reads it again from `folder`, with
    no lock (a forked worker must not wait on a lock that the main process held at the fork).
    """
    entry = _heavy.get(key) or _models.get(key)
    if entry is None:
        if folder is None:
            raise RuntimeError(f"DINOv3 {key} is not loaded; call load() first.")
        entry = (*_read(folder), folder)
        cache = _heavy if BACKBONES[key].heavy else _models   # this worker keeps it for its next call
        while cache and len(cache) >= (1 if cache is _heavy else MAX_CACHED):
            cache.pop(next(iter(cache)))
        cache[key] = entry
    processor, model = entry[0], entry[1]
    first = next(model.parameters())
    place = contextlib.nullcontext(first.device.type) if first.is_cuda else on_gpu(model)   # a resident 7B stays put
    chunks = []
    with _run_lock, place as dev, torch.inference_mode():
        for start in range(0, len(images), BATCH):
            pixels = processor(images=images[start:start + BATCH], return_tensors="pt")["pixel_values"]
            feats = model(pixel_values=pixels.to(dev, first.dtype)).pooler_output.float()
            chunks.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def embed(key: str, images: list[Image.Image]) -> tuple[np.ndarray, float]:
    """One L2-normalised DINOv3 vector per image.

    The model is loaded (and downloaded) here, in the main process; only the forward passes use GPU time. A 7B model
    loads and runs under tabs.gpu.HEAVY_LOCK, so it takes turns with Qwen-Image and Ideogram.

    Returns:
        (embeddings [N, dim] float32, seconds the GPU call took).
    """
    if not images:
        raise gr.Error("No images to embed.")
    spec = backbone(key)
    if spec.heavy and key not in _heavy:
        _fetch(spec)   # a first download (27 GB) runs before HEAVY_LOCK is taken: image generations go on meanwhile
    with gpu.HEAVY_LOCK if spec.heavy else contextlib.nullcontext():
        _, _, folder = _load(key)
        t = time.perf_counter()
        vectors = _embed_gpu(key, model_input(images), folder)
    return vectors, time.perf_counter() - t
