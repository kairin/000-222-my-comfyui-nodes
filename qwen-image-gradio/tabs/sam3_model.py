"""SAM 3 for the Vision Lab: the model loader and the inference that the concept and multiclass tabs share.

SAM 3 (Meta, "Segment Anything with Concepts") finds every object that matches a short noun phrase and outlines each
one. It runs through transformers (`Sam3Model`, `Sam3Processor`) from the gated repo facebook/sam3: 3.4 GB of fp32
weights, kept in CPU memory in bf16 (1.7 GB) from the first call on, and moved to the GPU for one call at a time.

Not a tab: it has no TAB_ID, so app.py does not list it in TOOLS.
"""
import colorsys
import re
import threading
import time
from dataclasses import dataclass

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFont

from tabs.common import model_repo
from tabs.gpu import GPU, on_gpu

REPO = "facebook/sam3"
# The transformers checkpoint and its small config, processor and tokenizer files. Not sam3.pt: the same weights again,
# for Meta's own sam3 package.
FILES = ["model.safetensors", "*.json", "*.txt"]
NAME = "sam3"            # the model's name at the start of the result line
MAX_SIDE = 2048          # results are drawn at most this large (the model itself always works at 1008 x 1008)
MAX_PER_PHRASE = 100     # the most matches kept per phrase, the most confident first (SAM 3 proposes 200)
MAX_TOKENS = 32          # SAM 3's text encoder reads at most 32 tokens, start and end tokens included

_state = {"model": None, "processor": None, "fp32": False}
_load_lock = threading.Lock()
_run_lock = threading.Lock()   # one call at a time moves the shared model to the GPU and back


def _build():
    """Download (once) and load the processor and the model, in bf16 on the CPU."""
    from huggingface_hub.errors import GatedRepoError
    from transformers import Sam3Model, Sam3Processor

    try:
        path = model_repo(REPO, allow_patterns=FILES)
    except GatedRepoError as err:
        raise gr.Error(f"{REPO} is gated: accept its license on huggingface.co/{REPO}, then set HF_TOKEN to a token "
                       "of that account.") from err
    processor = Sam3Processor.from_pretrained(path)
    model = Sam3Model.from_pretrained(path, dtype=torch.bfloat16).eval()
    return model, processor


def load():
    """The model and its processor, loaded the first time (under a lock), in the main process, outside GPU time."""
    if _state["model"] is None:
        with _load_lock:
            if _state["model"] is None:
                model, processor = _build()
                _state["processor"] = processor
                _state["model"] = model
    return _state["model"], _state["processor"]


# ---- inputs ----

def parse_phrases(text: str | None, most: int, what: str = "phrase") -> list[str]:
    """Phrases separated by commas (or new lines), trimmed, each one once. A gr.Error if there are none or too many."""
    phrases = {}
    for part in re.split(r"[,\n]", text or ""):
        part = " ".join(part.split())
        if part and part.lower() not in phrases:
            phrases[part.lower()] = part
    if not phrases:
        raise gr.Error(f'Type what to find: one or more {what}s separated by commas, for example "dog, red car".')
    if len(phrases) > most:
        raise gr.Error(f"Use at most {most} {what}s (you gave {len(phrases)}).")
    return list(phrases.values())


def check_lengths(phrases: list[str]) -> None:
    """A gr.Error for a phrase longer than the text encoder reads (call after load())."""
    tokenizer = _state["processor"].tokenizer
    for phrase in phrases:
        if len(tokenizer(phrase)["input_ids"]) > MAX_TOKENS:
            raise gr.Error(f'"{phrase[:40]}..." is too long: SAM 3 reads about 30 words at most, and a short noun '
                           "phrase works best.")


def check_threshold(value, what: str) -> float:
    """A threshold as a float from 0 to 1, or a gr.Error."""
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise gr.Error(f"The {what} must be between 0 and 1 (got {value}).")
    return value


def fit(image: Image.Image) -> tuple[Image.Image, str]:
    """The image at most MAX_SIDE pixels on its longer side, and a note for the result line if it was made smaller."""
    w, h = image.size
    if max(w, h) <= MAX_SIDE:
        return image, ""
    scale = MAX_SIDE / max(w, h)
    small = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    return small, f"drawn at {small.width}x{small.height} (input {w}x{h})"


# ---- inference ----

@dataclass
class Found:
    """What SAM 3 found in one image for some phrases. Numpy only, so it can leave a ZeroGPU worker."""
    labels: np.ndarray    # (H, W) int16: 0 = nothing, k = match k - 1 (where matches overlap, the most confident wins)
    phrase: np.ndarray    # (N,) int16: the phrase of each match (an index into the phrases)
    scores: np.ndarray    # (N,) float32: the detection score of each match
    boxes: np.ndarray     # (N, 4) float32: the box of each match, x1 y1 x2 y2 in pixels
    areas: np.ndarray     # (P,) int64: per phrase, the pixels its masks cover (overlaps counted once)
    capped: list          # per phrase: True if more than MAX_PER_PHRASE matches passed the threshold
    seconds: float = 0.0

    def counts(self, n_phrases: int) -> list[int]:
        """The number of matches per phrase."""
        return np.bincount(self.phrase.astype(np.int64), minlength=n_phrases).tolist()


def _dtype_error(err: Exception) -> bool:
    text = str(err).lower()
    return any(k in text for k in ("dtype", "bfloat16", "scalar type", "should be the same"))


def _segment(model, processor, dev: str, image: Image.Image, phrases: list[str], threshold: float,
             mask_threshold: float, autocast: bool) -> Found:
    """One vision pass, one text pass per phrase, then the masks of the kept matches at the image's size."""
    w, h = image.size
    picked = []   # per phrase: (scores, boxes, low-resolution mask probabilities) of the matches kept
    capped = []
    with torch.inference_mode():
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=autocast):
            pixels = processor(images=image, return_tensors="pt")["pixel_values"].to(dev)
            vision = model.get_vision_features(pixel_values=pixels)
            for phrase in phrases:
                text = processor(text=phrase, return_tensors="pt").to(dev)
                out = model(vision_embeds=vision, input_ids=text["input_ids"], attention_mask=text["attention_mask"])
                # the score of Sam3Processor.post_process_instance_segmentation: query score x presence score
                scores = out.pred_logits[0].float().sigmoid()
                if out.presence_logits is not None:
                    scores = scores * out.presence_logits[0].float().sigmoid()
                keep = (scores > threshold).nonzero().flatten()
                keep = keep[scores[keep].argsort(descending=True)]
                capped.append(len(keep) > MAX_PER_PHRASE)
                keep = keep[:MAX_PER_PHRASE]
                boxes = out.pred_boxes[0, keep].float() * torch.tensor([w, h, w, h], device=dev, dtype=torch.float32)
                picked.append((scores[keep], boxes, out.pred_masks[0, keep].float().sigmoid()))

        scores = torch.cat([p[0] for p in picked])
        boxes = torch.cat([p[1] for p in picked])
        probs = torch.cat([p[2] for p in picked])
        phrase_of = [i for i, p in enumerate(picked) for _ in range(len(p[0]))]
        labels = torch.zeros((h, w), dtype=torch.int16, device=dev)
        union = torch.zeros((len(phrases), h, w), dtype=torch.bool, device=dev)
        # Paint the least confident first, so the most confident match wins where masks overlap. The masks are
        # resized like the processor does (bilinear, then the mask threshold), a few at a time to bound memory.
        for chunk in (scores.argsort().split(8) if len(scores) else ()):
            masks = F.interpolate(probs[chunk].unsqueeze(0), size=(h, w), mode="bilinear",
                                  align_corners=False)[0] > mask_threshold
            for i, mask in zip(chunk.tolist(), masks, strict=True):
                labels[mask] = i + 1
                union[phrase_of[i]] |= mask
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        return Found(labels=labels.cpu().numpy(), phrase=np.array(phrase_of, dtype=np.int16),
                     scores=scores.cpu().numpy(), boxes=boxes.cpu().numpy(),
                     areas=union.flatten(1).sum(1).cpu().numpy().astype(np.int64), capped=capped)


def _duration(image, phrases, *args, **kwargs) -> int:
    """GPU seconds to reserve: the model's move to the GPU and the vision pass, then a little per phrase."""
    return min(45, 20 + 3 * len(phrases))


@GPU(duration=_duration)
def segment(image: Image.Image, phrases: list[str], threshold: float, mask_threshold: float) -> Found:
    """On the GPU: find and outline every match of each phrase. The phrases share one vision pass."""
    t = time.perf_counter()
    model, processor = load()   # already loaded by the caller in the main process; a no-op then
    with _run_lock, on_gpu(model) as dev:
        try:
            found = _segment(model, processor, dev, image, phrases, threshold, mask_threshold, _state["fp32"])
        except RuntimeError as err:
            if _state["fp32"] or not _dtype_error(err):
                raise
            # bf16 weights failed on this torch: fp32 weights with bf16 autocast from now on
            model.float()
            _state["fp32"] = True
            found = _segment(model, processor, dev, image, phrases, threshold, mask_threshold, True)
    found.seconds = time.perf_counter() - t
    return found


# ---- drawing ----

def instance_colors(n: int) -> np.ndarray:
    """n vivid, well-separated colours (golden-ratio hue steps), as an (n, 3) uint8 array."""
    rgb = [colorsys.hsv_to_rgb((0.08 + i * 0.618034) % 1.0, 0.75, 1.0) for i in range(n)]
    return (np.array(rgb, dtype=np.float32).reshape(-1, 3) * 255).round().astype(np.uint8)


def _edges(labels: np.ndarray, width: int) -> np.ndarray:
    """The pixels on the border of each labelled region, `width` pixels thick (inside the regions)."""
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:-1] |= labels[:-1] != labels[1:]
    edge[1:] |= labels[1:] != labels[:-1]
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    for _ in range(width - 1):
        grown = edge.copy()
        grown[:-1] |= edge[1:]
        grown[1:] |= edge[:-1]
        grown[:, :-1] |= edge[:, 1:]
        grown[:, 1:] |= edge[:, :-1]
        edge = grown
    return edge & (labels > 0)


def blend(image: Image.Image, labels: np.ndarray, colors: np.ndarray, alpha: float = 0.5) -> Image.Image:
    """The image with each match tinted in its colour and outlined in it. colors: (N, 3) uint8, one per match."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    lut = np.zeros((len(colors) + 1, 3), dtype=np.float32)
    lut[1:] = colors
    tint = lut[labels]
    out = base.copy()
    inside = labels > 0
    out[inside] = base[inside] * (1.0 - alpha) + tint[inside] * alpha
    edge = _edges(labels, max(2, round(max(labels.shape) / 600)))
    out[edge] = tint[edge]
    return Image.fromarray(out.round().clip(0, 255).astype(np.uint8))


def mask_image(labels: np.ndarray) -> Image.Image:
    """All matches as one mask: white on black."""
    return Image.fromarray(np.where(labels > 0, 255, 0).astype(np.uint8))   # 2-D uint8: an "L" (grey) image


def font(size: int):
    """A sans-serif font of about `size` pixels: DejaVu if installed, else Pillow's own."""
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:   # Pillow < 10.1
        return ImageFont.load_default()


def ink_on(color) -> tuple:
    """Black or white text, whichever reads better on `color`."""
    r, g, b = (int(c) for c in color[:3])
    return (20, 18, 16) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (250, 248, 244)
