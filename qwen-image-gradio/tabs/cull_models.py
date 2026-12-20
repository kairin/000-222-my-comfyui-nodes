"""Photo culling: the optional models (context prompt and captions). Not a tab (no TAB_ID).

- SigLIP (google/siglip-base-patch16-224, Apache-2.0, 813 MB): image and text vectors in one space, for the "scene
  similarity" context prompt (a soft tie-breaker inside a burst).
- OWLv2 (google/owlv2-base-patch16-ensemble, Apache-2.0, 620 MB): open-vocabulary object detection, for the "object
  detection" context prompt ("is the ball in frame"); its confidence can also gate the keeper.
- Captioners, all native in transformers (no trust_remote_code), safetensors only: Florence-2 base and large
  (florence-community, MIT; 0.46 / 1.55 GB) and BLIP large (Salesforce, BSD-3-Clause, 1.88 GB). BLIP base is not
  offered: its repo has only pickle weights (pytorch_model.bin, tf_model.h5).

Every model is downloaded and loaded the first time it is needed, in the main process, into CPU memory (SigLIP and
the captioners in bf16, OWLv2 in float32), under a lock; only the forward passes run inside @GPU functions (ZeroGPU),
in chunks so that each call stays under two minutes. A ZeroGPU worker forked before a model was loaded reads it again
from its local folder (no lock in a worker).
"""
import os
import sys
import threading
from dataclasses import dataclass

import gradio as gr
import numpy as np
import torch
from PIL import Image

from tabs.common import model_repo
from tabs.gpu import GPU, on_gpu

SIGLIP_REPO = "google/siglip-base-patch16-224"
SIGLIP_FILES = ["*.json", "spiece.model", "model.safetensors"]
SIGLIP_MB = 813
SIGLIP_SIDE = 224
OWL_REPO = "google/owlv2-base-patch16-ensemble"
OWL_FILES = ["*.json", "merges.txt", "model.safetensors"]
OWL_MB = 620
OWL_THRESHOLD = 0.12     # OWLv2 confidences run low; 0.10-0.15 is the usual band (the reference's value)
OWL_BATCH = 4
OWL_CHUNK = 64           # photos per GPU call
EMBED_BATCH = 32


@dataclass(frozen=True)
class Captioner:
    repo: str
    family: str          # "florence" or "blip"
    size_mb: int
    license: str
    files: tuple[str, ...]
    note: str


CAPTIONERS = {
    "Florence-2 base": Captioner("florence-community/Florence-2-base", "florence", 463, "MIT",
                                 ("*.json", "merges.txt", "model.safetensors"),
                                 "0.23 B parameters; short, detailed or paragraph captions"),
    "Florence-2 large": Captioner("florence-community/Florence-2-large", "florence", 1554, "MIT",
                                  ("*.json", "merges.txt", "model.safetensors"),
                                  "0.77 B parameters; better detail, slower"),
    "BLIP large": Captioner("Salesforce/blip-image-captioning-large", "blip", 1879, "BSD-3-Clause",
                            ("*.json", "vocab.txt", "model.safetensors"),
                            "the BLIP the reference is named after; one short caption"),
}
DEFAULT_CAPTIONER = "Florence-2 base"
CAPTION_LENGTHS = {"Short": "<CAPTION>", "Detailed": "<DETAILED_CAPTION>", "Paragraph": "<MORE_DETAILED_CAPTION>"}
CAPTION_EDGE = 768           # captions read the original photo at this long edge (Florence-2 sees 768 x 768)
CAPTION_CHUNK = 32           # photos per GPU call
CAPTION_BATCH = 8

_models: dict[str, tuple] = {}     # repo -> (processor, model, folder)
_load_lock = threading.Lock()
_run_lock = threading.Lock()


def _fetch(repo: str, files) -> str:
    """The repo's needed files on local disk (downloaded once, in the main process)."""
    return model_repo(repo, list(files))


def _read(repo: str, folder: str):
    """(processor, model) from a local folder, on the CPU. No locks: a ZeroGPU worker may call it."""
    from transformers import AutoProcessor
    if repo == SIGLIP_REPO:
        from transformers import SiglipModel as cls
        dtype = torch.bfloat16
    elif repo == OWL_REPO:
        from transformers import Owlv2ForObjectDetection as cls
        dtype = torch.float32
    elif "Florence-2" in repo:
        from transformers import Florence2ForConditionalGeneration as cls
        dtype = torch.bfloat16
    else:
        from transformers import BlipForConditionalGeneration as cls
        dtype = torch.bfloat16
    processor = AutoProcessor.from_pretrained(folder)
    model = cls.from_pretrained(folder, dtype=dtype).eval()
    return processor, model


def load(repo: str, files) -> str:
    """Download and load a model in the main process (cached). Returns its local folder, for the GPU call."""
    with _load_lock:
        if repo not in _models:
            folder = _fetch(repo, files)
            _models[repo] = (*_read(repo, folder), folder)
        return _models[repo][2]


def _entry(repo: str, folder: str):
    """(processor, model) inside a GPU call: the loaded one, or read again in a fresh ZeroGPU worker."""
    entry = _models.get(repo)
    if entry is None:
        entry = (*_read(repo, folder), folder)
        _models[repo] = entry
    return entry[0], entry[1]


def _pooled(out) -> torch.Tensor:
    """get_*_features returns a tensor (transformers 4) or an output object with pooler_output (transformers 5)."""
    return out if torch.is_tensor(out) else out.pooler_output


def _on_zero_gpu() -> bool:
    """A ZeroGPU Space (the spaces package's own answer if it is imported, else SPACES_ZERO_GPU), checked without
    touching CUDA."""
    spaces = sys.modules.get("spaces")
    config = getattr(getattr(spaces, "config", None), "Config", None)
    if config is not None and hasattr(config, "zero_gpu"):
        return bool(config.zero_gpu)
    return os.environ.get("SPACES_ZERO_GPU", "").strip().lower() in ("1", "t", "true")


def detection_available() -> bool:
    """Object detection needs a GPU: OWLv2 pads every photo to 960 x 960 (3600 tokens), minutes per photo batch on a
    CPU. True on ZeroGPU (a GPU per call), with CUDA, or with ALLOW_CPU_DETECTION=1."""
    if os.environ.get("ALLOW_CPU_DETECTION") == "1" or _on_zero_gpu():
        return True
    return torch.cuda.is_available()


# ---- SigLIP ----
def _siglip_seconds(folder, images, texts, *_a, **_k) -> int:
    return int(min(120, 12 + 0.06 * len(images or ()) + 1.0 * len(texts or ())))


@GPU(duration=_siglip_seconds)
def _siglip_gpu(folder: str, images: list[Image.Image], texts: list[str]):
    """On the GPU: L2-normalised SigLIP vectors of images [N, D] and texts [M, D] (None for an empty list)."""
    processor, model = _entry(SIGLIP_REPO, folder)
    dtype = next(model.parameters()).dtype
    img = txt = None
    with _run_lock, on_gpu(model) as dev, torch.inference_mode():
        if images:
            chunks = []
            for start in range(0, len(images), EMBED_BATCH):
                px = processor(images=images[start:start + EMBED_BATCH], return_tensors="pt")["pixel_values"]
                feats = _pooled(model.get_image_features(pixel_values=px.to(dev, dtype))).float()
                chunks.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
            img = np.concatenate(chunks).astype(np.float32)
        if texts:
            tok = processor(text=texts, padding="max_length", truncation=True, return_tensors="pt")
            feats = _pooled(model.get_text_features(input_ids=tok["input_ids"].to(dev))).float()
            txt = torch.nn.functional.normalize(feats, dim=-1).cpu().numpy().astype(np.float32)
    return img, txt


def siglip(images: list[Image.Image] | None, texts: list[str] | None):
    """SigLIP vectors: (images [N, D] or None, texts [M, D] or None). Images are resized to 224 x 224 here."""
    folder = load(SIGLIP_REPO, SIGLIP_FILES)
    small = [im.resize((SIGLIP_SIDE, SIGLIP_SIDE), Image.Resampling.BICUBIC) for im in (images or [])]
    return _siglip_gpu(folder, small, list(texts or []))


# ---- OWLv2 ----
def parse_queries(prompt: str) -> list[str]:
    """A comma-separated prompt as detection queries: short noun phrases ("a cricket ball, a bat") work best."""
    return [q.strip() for q in (prompt or "").split(",") if q.strip()]


def _owl_seconds(folder, images, queries, *_a, **_k) -> int:
    return int(min(120, 15 + 0.5 * len(images or ())))


@GPU(duration=_owl_seconds)
def _owl_gpu(folder: str, images: list[Image.Image], queries: list[str]) -> list[dict]:
    """On the GPU: per image, the best confidence over the queries and up to 8 boxes [x0, y0, x1, y1, score, query]."""
    processor, model = _entry(OWL_REPO, folder)
    dtype = next(model.parameters()).dtype
    out = []
    with _run_lock, on_gpu(model) as dev, torch.inference_mode():
        for start in range(0, len(images), OWL_BATCH):
            batch = images[start:start + OWL_BATCH]
            inputs = processor(text=[queries] * len(batch), images=batch, return_tensors="pt")
            inputs = {k: (v.to(dev, dtype) if k == "pixel_values" else v.to(dev)) for k, v in inputs.items()
                      if torch.is_tensor(v)}
            res = model(**inputs)
            # OWLv2 pads each photo to a square (bottom and right): boxes are fractions of that square
            sides = [(max(im.size), max(im.size)) for im in batch]
            parsed = processor.post_process_grounded_object_detection(
                outputs=res, threshold=OWL_THRESHOLD, target_sizes=torch.tensor(sides, device=dev))
            for im, r in zip(batch, parsed, strict=True):
                scores = r["scores"].float().cpu().numpy()
                labels = r["labels"].cpu().numpy()
                coords = r["boxes"].float().cpu().numpy()
                boxes = []
                for b, s, lab in zip(coords, scores, labels, strict=True):
                    x0, y0 = max(0.0, float(b[0])), max(0.0, float(b[1]))
                    x1, y1 = min(float(im.width), float(b[2])), min(float(im.height), float(b[3]))
                    if x1 > x0 and y1 > y0:
                        q = queries[int(lab)] if int(lab) < len(queries) else "?"
                        boxes.append([x0 / im.width, y0 / im.height, x1 / im.width, y1 / im.height, float(s), q])
                boxes.sort(key=lambda b: -b[4])
                out.append({"score": boxes[0][4] if boxes else 0.0, "boxes": boxes[:8]})
    return out


def owl(images: list[Image.Image], queries: list[str], progress=None) -> list[dict]:
    """OWLv2 on the photos (chunks of OWL_CHUNK per GPU call). Boxes are fractions of each photo's width and height."""
    if not queries:
        raise gr.Error("Write what to detect: short noun phrases, comma separated (a cricket ball, a bat).")
    folder = load(OWL_REPO, OWL_FILES)
    out = []
    for start in range(0, len(images), OWL_CHUNK):
        if progress is not None:
            progress(start / max(len(images), 1), desc=f"Detecting {', '.join(queries)} (OWLv2)")
        out.extend(_owl_gpu(folder, images[start:start + OWL_CHUNK], queries))
    return out


# ---- captions ----
def captioner(key: str) -> Captioner:
    if key not in CAPTIONERS:
        raise gr.Error(f"Pick a captioner: {', '.join(CAPTIONERS)}.")
    return CAPTIONERS[key]


def _caption_rate(repo: str, task: str) -> float:
    """Seconds per photo (guesses with headroom): more for a longer caption and for the large models."""
    base = {"<CAPTION>": 0.4, "<DETAILED_CAPTION>": 0.8, "<MORE_DETAILED_CAPTION>": 1.5}.get(task, 0.6)
    return base * (2.0 if "large" in repo.lower() else 1.0)


def _caption_seconds(repo, folder, images, task, *_a, **_k) -> int:
    return int(min(120, 20 + _caption_rate(repo, task) * len(images or ())))


@GPU(duration=_caption_seconds)
def _caption_gpu(repo: str, folder: str, images: list[Image.Image], task: str) -> list[str]:
    """On the GPU: one caption per image (Florence-2 with a task prompt, or BLIP unconditional)."""
    processor, model = _entry(repo, folder)
    dtype = next(model.parameters()).dtype
    florence = "Florence-2" in repo
    max_new = {"<CAPTION>": 40, "<DETAILED_CAPTION>": 120, "<MORE_DETAILED_CAPTION>": 256}.get(task, 60)
    out = []
    with _run_lock, on_gpu(model) as dev, torch.inference_mode():
        for start in range(0, len(images), CAPTION_BATCH):
            batch = images[start:start + CAPTION_BATCH]
            if florence:
                inputs = processor(text=[task] * len(batch), images=batch, return_tensors="pt")
                ids = model.generate(input_ids=inputs["input_ids"].to(dev),
                                     pixel_values=inputs["pixel_values"].to(dev, dtype),
                                     max_new_tokens=max_new, num_beams=3, do_sample=False)
                texts = processor.batch_decode(ids, skip_special_tokens=False)
                for im, text in zip(batch, texts, strict=True):
                    parsed = processor.post_process_generation(text, task=task, image_size=(im.width, im.height))
                    out.append(str(parsed.get(task, "")).strip())
            else:
                inputs = processor(images=batch, return_tensors="pt")
                ids = model.generate(pixel_values=inputs["pixel_values"].to(dev, dtype), max_new_tokens=40,
                                     num_beams=3, do_sample=False)
                out.extend(t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True))
    return out


def caption(key: str, images: list[Image.Image], length: str = "Detailed", progress=None) -> list[str]:
    """Captions for the images with a local captioner (chunks of CAPTION_CHUNK per GPU call)."""
    spec = captioner(key)
    task = CAPTION_LENGTHS.get(length, "<DETAILED_CAPTION>") if spec.family == "florence" else "<CAPTION>"
    folder = load(spec.repo, spec.files)
    out = []
    for start in range(0, len(images), CAPTION_CHUNK):
        if progress is not None:
            progress(start / max(len(images), 1), desc=f"Captioning with {key}")
        out.extend(_caption_gpu(spec.repo, folder, images[start:start + CAPTION_CHUNK], task))
    return out
