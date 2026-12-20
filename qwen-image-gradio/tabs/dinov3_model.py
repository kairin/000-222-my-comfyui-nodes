"""DINOv3 backbones shared by the image similarity, few-shot and photo culling tabs. Not a tab (no TAB_ID).

- `BACKBONES`: the image models offered (Meta's DINOv3, gated on Hugging Face; the 7B models are not offered).
- `load(key)`: the processor and model, loaded the first time they are needed (in CPU memory, bf16, under a lock) and
  kept for the next call (at most MAX_CACHED backbones).
- `open_images(files, ...)`: the uploaded files, opened small and upright on the CPU (JPEGs are decoded at reduced
  size, so 200 camera photos open in seconds).
- `embed(key, images)`: one L2-normalised vector per image (the model's pooler_output: the class token after the final
  norm for a ViT, the pooled feature map for a ConvNeXt). Only this step runs on the GPU, 16 images per batch.
"""
import os
import threading
import time
from dataclasses import dataclass

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel

from tabs.common import model_repo, path_of
from tabs.gpu import GPU, on_gpu


@dataclass(frozen=True)
class Backbone:
    repo: str          # the Hugging Face repo (gated: the account behind HF_TOKEN must have accepted the licence)
    kind: str          # "vit" or "convnext"
    params: str        # parameters, for the menu
    size_mb: int       # model.safetensors (float32) download size
    threshold: float   # photo culling: the default near-duplicate distance (a first guess; see the culling tab)
    note: str          # what it is good for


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
                          "the largest offered here: the most detail, the slowest to load"),
    "ConvNeXt tiny": Backbone("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", "convnext", "28 M", 111, 0.12,
                              "a CNN, the fastest"),
    "ConvNeXt base": Backbone("facebook/dinov3-convnext-base-pretrain-lvd1689m", "convnext", "88 M", 350, 0.12,
                              "a CNN, medium"),
    "ConvNeXt large": Backbone("facebook/dinov3-convnext-large-pretrain-lvd1689m", "convnext", "196 M", 785, 0.12,
                               "a CNN, the most detail of the three"),
}
DEFAULT_BACKBONE = "ViT-B/16"
ALLOW_PATTERNS = ["*.json", "model.safetensors"]   # config, preprocessor config and the weights; nothing else
BATCH = 16          # images per forward pass
MAX_CACHED = 3      # backbones kept in CPU memory (ViT-H+ alone is 1.7 GB in bf16)
INPUT_SIDE = 224    # every DINOv3 preprocessor config resizes to 224 x 224

_models: dict[str, tuple] = {}   # key -> (processor, model); the last used is last
_load_lock = threading.Lock()
_run_lock = threading.Lock()     # one forward pass at a time on a shared model (Colab: one process, several tabs)

DETAILS = """
[DINOv3](https://huggingface.co/docs/transformers/model_doc/dinov3) (Meta, 2025, [arXiv 2508.10104](https://arxiv.org/abs/2508.10104))
is a self-supervised image model: it turns an image into one vector, and images that look alike get vectors that
point the same way (cosine similarity near 1). It keeps instance-level detail, so two shots of the same scene score
higher than two different scenes of the same kind. **Backbones:** ViT-S+/16, B/16, L/16, H+/16 and ConvNeXt
tiny/base/large (all distilled from DINOv3 ViT-7B on 1.7 B web images, LVD-1689M) and ViT-L/16 satellite (493 M
satellite images, SAT-493M), 0.1 to 3.4 GB each, downloaded on first use and kept in CPU memory (bf16) for the next
run. The 7B models themselves (13 to 27 GB) are not offered. Images are
resized to 224 x 224 for the model. The weights are under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license) (gated: the Hugging Face account
must accept it).
"""


def backbone(key: str) -> Backbone:
    """The backbone for a menu key; a clear error for anything else."""
    if key not in BACKBONES:
        raise gr.Error(f"Pick a backbone: {', '.join(BACKBONES)}.")
    return BACKBONES[key]


def choices() -> list[tuple[str, str]]:
    """The backbone menu: (label with size, key)."""
    return [(f"{key} · {b.params} · {b.size_mb / 1000:.1f} GB" if b.size_mb >= 1000
             else f"{key} · {b.params} · {b.size_mb} MB", key) for key, b in BACKBONES.items()]


def backbone_note(key: str) -> str:
    """The line under the backbone choice: the repo, its size and what it is good for."""
    if key not in BACKBONES:
        return ""
    b = BACKBONES[key]
    return f"`{b.repo}`: {b.params} parameters, {b.size_mb} MB download; {b.note}."


def short_name(key: str) -> str:
    """For status lines: "DINOv3 ViT-B/16"."""
    return f"DINOv3 {key}"


def load(key: str):
    """The (processor, model) of a backbone: downloaded and loaded on first use (CPU, bf16), then cached.

    Call it in the main process before a GPU call, so the download happens outside GPU time.
    """
    spec = backbone(key)
    with _load_lock:
        if key in _models:
            _models[key] = _models.pop(key)   # now the most recently used
            return _models[key]
        try:
            folder = model_repo(spec.repo, ALLOW_PATTERNS)
        except Exception as e:  # noqa: BLE001 - a gated repo without access is the usual cause
            if "gated" in type(e).__name__.lower() or "401" in str(e) or "403" in str(e):
                raise gr.Error(f"{spec.repo} is gated: accept the DINOv3 licence on its model page with the account "
                               "of HF_TOKEN, then try again.") from e
            raise
        processor = AutoImageProcessor.from_pretrained(folder)
        model = AutoModel.from_pretrained(folder, dtype=torch.bfloat16).eval()
        while len(_models) >= MAX_CACHED:
            _models.pop(next(iter(_models)))
        _models[key] = (processor, model)
        return _models[key]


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


def gpu_seconds(key: str, images: list, *_args, **_kwargs) -> int:
    """GPU seconds to reserve: 10 s, plus about 0.3 s per image (more for the large backbones), at most 120 s."""
    size_mb = BACKBONES[key].size_mb if key in BACKBONES else 3400
    return int(min(120, 10 + 0.3 * len(images or ()) * (1 + size_mb / 2000)))


@GPU(duration=gpu_seconds)
def _embed_gpu(key: str, images: list[Image.Image]) -> np.ndarray:
    """On the GPU: the L2-normalised pooler_output of each image, as a float32 numpy array [N, dim]."""
    processor, model = _models.get(key) or load(key)   # a cache hit; a ZeroGPU worker forked earlier reloads from disk
    dtype = next(model.parameters()).dtype
    chunks = []
    with _run_lock, on_gpu(model) as dev, torch.inference_mode():
        for start in range(0, len(images), BATCH):
            pixels = processor(images=images[start:start + BATCH], return_tensors="pt")["pixel_values"]
            feats = model(pixel_values=pixels.to(dev, dtype)).pooler_output.float()
            chunks.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def embed(key: str, images: list[Image.Image]) -> tuple[np.ndarray, float]:
    """One L2-normalised DINOv3 vector per image.

    The model is loaded (and downloaded) here, in the main process; only the forward passes use GPU time.

    Returns:
        (embeddings [N, dim] float32, seconds the GPU call took).
    """
    if not images:
        raise gr.Error("No images to embed.")
    load(key)
    t = time.perf_counter()
    vectors = _embed_gpu(key, model_input(images))
    return vectors, time.perf_counter() - t
