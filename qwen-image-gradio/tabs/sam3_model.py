"""SAM 3 for the Vision Lab: the model loader and the inference that the concept and multiclass tabs share.

SAM 3 (Meta, "Segment Anything with Concepts") finds every object that matches a short noun phrase and outlines each
one. It runs through transformers (`Sam3Model`, `Sam3Processor`) from the gated repo facebook/sam3: 3.4 GB of fp32
weights, kept in CPU memory in bf16 (1.7 GB) from the first call on, and moved to the GPU for one call at a time.

Panoramas: the model always looks at a 1008 x 1008 square, so a very wide (or tall) image would be squashed. An image
at least PANORAMA_RATIO times wider than tall (or taller than wide) is cut into overlapping square tiles; each tile is
segmented on its own, and the matches are merged back (one match where two tiles saw the same object).

Not a tab: it has no TAB_ID, so app.py does not list it in TOOLS.
"""
import colorsys
import math
import re
import threading
import time
from dataclasses import dataclass, field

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
MODEL_SIDE = 1008        # the square the model works at (processor_config.json): tiles are sent at most this large

# Panorama tiling. Tiles are squares as tall as the image (as wide, for a tall image), so the model sees them without
# distortion; neighbours overlap by a quarter. Two matches of the same phrase from neighbouring tiles are one object
# when at least MERGE_SHARE of the smaller one's pixels in the shared strip are the other's too.
PANORAMA_RATIO = 2.5
TILE_OVERLAP = 0.25
MAX_TILES = 12           # very long strips get wider tiles instead of more (each tile is one vision pass)
MERGE_SHARE = 0.5
# A tiled panorama is drawn larger than MAX_SIDE on its long side: up to the pixels of a MAX_SIDE square, and at most
# PANORAMA_MAX_SIDE long (else an 8000 x 2000 panorama would be drawn only 512 pixels tall).
PANORAMA_MAX_PIXELS = MAX_SIDE * MAX_SIDE
PANORAMA_MAX_SIDE = 3 * MAX_SIDE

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


def fit(image: Image.Image, panorama: bool = False) -> tuple[Image.Image, str]:
    """The image at most MAX_SIDE pixels on its longer side (a tiled panorama: at most PANORAMA_MAX_PIXELS pixels and
    PANORAMA_MAX_SIDE long), and a note for the result line if it was made smaller."""
    w, h = image.size
    if panorama:
        scale = min(1.0, math.sqrt(PANORAMA_MAX_PIXELS / (w * h)), PANORAMA_MAX_SIDE / max(w, h))
    else:
        scale = min(1.0, MAX_SIDE / max(w, h))
    if scale >= 1.0:
        return image, ""
    small = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    return small, f"drawn at {small.width}x{small.height} (input {w}x{h})"


def draw_side(size: tuple[int, int]) -> int:
    """The side that drawn text and lines are scaled by: the longer side, at most twice the shorter one (so the labels
    of a panorama do not grow with its width)."""
    return min(max(size), 2 * min(size))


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
    tiles: int = 0        # panorama tiles the image was cut into (0: segmented whole)
    unions: np.ndarray | None = field(default=None, repr=False)   # (P, H, W) bool per phrase, for merging tiles only

    def counts(self, n_phrases: int) -> list[int]:
        """The number of matches per phrase."""
        return np.bincount(self.phrase.astype(np.int64), minlength=n_phrases).tolist()


def _dtype_error(err: Exception) -> bool:
    text = str(err).lower()
    return any(k in text for k in ("dtype", "bfloat16", "scalar type", "should be the same"))


def _texts(model, processor, dev: str, phrases: list[str]) -> list:
    """Each phrase through the text encoder once: (text features, attention mask) per phrase, reused by every image."""
    texts = []
    for phrase in phrases:
        text = processor(text=phrase, return_tensors="pt").to(dev)
        features = model.get_text_features(input_ids=text["input_ids"], attention_mask=text["attention_mask"])
        texts.append((features, text["attention_mask"]))
    return texts


def _segment(model, processor, dev: str, image: Image.Image, texts: list, threshold: float, mask_threshold: float,
             size: tuple[int, int] | None = None, unions: bool = False) -> Found:
    """One vision pass, one decoder pass per phrase, then the masks of the kept matches at `size` (default: the
    image's size). Call inside torch.inference_mode() and the autocast context the text features were made in."""
    w, h = size or image.size
    picked = []   # per phrase: (scores, boxes, low-resolution mask probabilities) of the matches kept
    capped = []
    pixels = processor(images=image, return_tensors="pt")["pixel_values"].to(dev)
    vision = model.get_vision_features(pixel_values=pixels)
    for features, attention_mask in texts:
        out = model(vision_embeds=vision, text_embeds=features, attention_mask=attention_mask)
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
    union = torch.zeros((len(texts), h, w), dtype=torch.bool, device=dev)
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
                 areas=union.flatten(1).sum(1).cpu().numpy().astype(np.int64), capped=capped,
                 unions=union.cpu().numpy() if unions else None)


def _run(images: list, sizes: list, phrases: list[str], threshold: float, mask_threshold: float,
         unions: bool) -> list[Found]:
    """Segment each image (drawn at its size in `sizes`) with the model on the GPU; the phrases go through the text
    encoder once. Falls back to fp32 weights with bf16 autocast if bf16 weights fail on this torch."""
    model, processor = load()   # already loaded by the caller in the main process; a no-op then

    def attempt(dev: str, autocast: bool) -> list[Found]:
        with torch.inference_mode(), torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=autocast):
            texts = _texts(model, processor, dev, phrases)
            return [_segment(model, processor, dev, image, texts, threshold, mask_threshold, size, unions)
                    for image, size in zip(images, sizes, strict=True)]

    with _run_lock, on_gpu(model) as dev:
        try:
            return attempt(dev, _state["fp32"])
        except RuntimeError as err:
            if _state["fp32"] or not _dtype_error(err):
                raise
            # bf16 weights failed on this torch: fp32 weights with bf16 autocast from now on
            model.float()
            _state["fp32"] = True
            return attempt(dev, True)


def _duration(image, phrases, *args, **kwargs) -> int:
    """GPU seconds to reserve: the model's move to the GPU and the vision pass, then a little per phrase."""
    return min(45, 20 + 3 * len(phrases))


@GPU(duration=_duration)
def segment(image: Image.Image, phrases: list[str], threshold: float, mask_threshold: float) -> Found:
    """On the GPU: find and outline every match of each phrase in the whole image. The phrases share one vision pass."""
    t = time.perf_counter()
    found = _run([image], [image.size], phrases, threshold, mask_threshold, unions=False)[0]
    found.seconds = time.perf_counter() - t
    return found


def _tiles_duration(tiles, sizes, phrases, *args, **kwargs) -> int:
    """GPU seconds to reserve for a panorama: as for one image, plus a vision pass and the phrases per tile."""
    return min(90, 20 + 3 * len(phrases) + len(tiles) * (2 + len(phrases)))


@GPU(duration=_tiles_duration)
def segment_tiles(tiles: list[Image.Image], sizes: list[tuple[int, int]], phrases: list[str], threshold: float,
                  mask_threshold: float) -> tuple[list[Found], float]:
    """On the GPU: segment each panorama tile, its masks drawn at its size in `sizes`. Returns the tiles' results
    (with the per-phrase masks, to merge them) and the seconds it took."""
    t = time.perf_counter()
    parts = _run(tiles, sizes, phrases, threshold, mask_threshold, unions=True)
    return parts, time.perf_counter() - t


# ---- panoramas ----

def is_panorama(size: tuple[int, int]) -> bool:
    """True for an image at least PANORAMA_RATIO times wider than tall, or taller than wide."""
    w, h = size
    return max(w, h) >= PANORAMA_RATIO * max(1, min(w, h))


def plan_tiles(image: Image.Image, size: tuple[int, int]) -> list[tuple[Image.Image, tuple[int, int, int, int]]]:
    """Overlapping tiles along the image's long side. Each tile is cut from the full image (at most MODEL_SIDE
    pixels, the model's own size) and comes with its box in the drawn image of `size`: (x0, y0, x1, y1)."""
    w, h = size
    wide = w >= h
    long_side, short_side = (w, h) if wide else (h, w)
    step = 1.0 - TILE_OVERLAP
    # (a hundredth of slack: a 2.5:1 image rounded to whole pixels still gets the 3 tiles it needs, not 4)
    count = 1 + math.ceil(max(0, long_side - short_side) / (short_side * step) - 0.01)
    tile = short_side
    if count > MAX_TILES:   # fewer, wider tiles, still overlapping by TILE_OVERLAP
        count = MAX_TILES
        tile = math.ceil(long_side / (1 + (count - 1) * step))
    tile = min(tile, long_side)
    starts = [round(i * (long_side - tile) / (count - 1)) for i in range(count)] if count > 1 else [0]
    sx, sy = image.width / w, image.height / h
    tiles = []
    for start in starts:
        box = (start, 0, start + tile, h) if wide else (0, start, w, start + tile)
        crop = image.crop((round(box[0] * sx), round(box[1] * sy), round(box[2] * sx), round(box[3] * sy)))
        if max(crop.size) > MODEL_SIDE:
            scale = MODEL_SIDE / max(crop.size)
            crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                               Image.Resampling.LANCZOS)
        tiles.append((crop, box))
    return tiles


def merge_tiles(parts: list[Found], boxes: list[tuple[int, int, int, int]], size: tuple[int, int],
                n_phrases: int) -> Found:
    """The tiles' results as one result for the drawn image of `size`.

    Matches of one phrase from neighbouring tiles that share their pixels in the overlap are one object: their masks,
    boxes and scores (the best) are merged. Each pixel shows the tile whose middle is nearest, or the other tile where
    that one found nothing. At most MAX_PER_PHRASE matches are kept per phrase, the most confident first."""
    w, h = size
    wide = w >= h             # as in plan_tiles
    axis = 1 if wide else 0   # the long axis of the (H, W) arrays
    spans = [(b[0], b[2]) if wide else (b[1], b[3]) for b in boxes]
    sizes = [len(p.scores) for p in parts]
    base = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)   # tile t's match k is global match base[t] + k
    parent = np.arange(int(base[-1]))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    def along(array: np.ndarray, start: int, stop: int) -> np.ndarray:
        return array[:, start:stop] if axis == 1 else array[start:stop]

    # 1. the same object seen by two neighbouring tiles
    for t in range(len(parts) - 1):
        start, stop = spans[t + 1][0], spans[t][1]   # the strip both tiles see
        if stop <= start:
            continue
        a = along(parts[t].labels, start - spans[t][0], stop - spans[t][0]).astype(np.int64)
        b = along(parts[t + 1].labels, 0, stop - start).astype(np.int64)
        area_a = np.bincount(a.ravel(), minlength=sizes[t] + 1)
        area_b = np.bincount(b.ravel(), minlength=sizes[t + 1] + 1)
        both = (a > 0) & (b > 0)
        pairs, shared = np.unique(a[both] * (sizes[t + 1] + 1) + b[both], return_counts=True)
        for pair, count in zip(pairs.tolist(), shared.tolist(), strict=True):
            i, j = divmod(pair, sizes[t + 1] + 1)
            if parts[t].phrase[i - 1] != parts[t + 1].phrase[j - 1]:
                continue
            if count >= MERGE_SHARE * min(area_a[i], area_b[j]):
                root_i, root_j = find(int(base[t]) + i - 1), find(int(base[t + 1]) + j - 1)
                if root_i != root_j:
                    parent[max(root_i, root_j)] = min(root_i, root_j)

    # 2. one label map: the nearest tile first (its own part, cut in the middle of each overlap), then the others
    canvas = np.zeros((h, w), dtype=np.int32)   # global match + 1
    cuts = [0] + [(spans[t + 1][0] + spans[t][1]) // 2 for t in range(len(parts) - 1)] + [w if wide else h]
    for t, part in enumerate(parts):
        own = along(part.labels, cuts[t] - spans[t][0], cuts[t + 1] - spans[t][0]).astype(np.int32)
        along(canvas, cuts[t], cuts[t + 1])[...] = np.where(own > 0, own + base[t], 0)
    for t, part in enumerate(parts):
        labels = part.labels.astype(np.int32)
        view = along(canvas, *spans[t])
        fill = (view == 0) & (labels > 0)
        view[fill] = labels[fill] + base[t]

    # 3. the merged matches: phrase, best score, union of boxes; then the order and the cap of a single image
    merged: dict[int, list] = {}
    for t, part in enumerate(parts):
        offset = np.array([boxes[t][0], boxes[t][1]] * 2, dtype=np.float32)
        for k in range(sizes[t]):
            root = find(int(base[t]) + k)
            box = part.boxes[k] + offset
            if root in merged:
                entry = merged[root]
                entry[1] = max(entry[1], float(part.scores[k]))
                entry[2] = np.concatenate([np.minimum(entry[2][:2], box[:2]), np.maximum(entry[2][2:], box[2:])])
            else:
                merged[root] = [int(part.phrase[k]), float(part.scores[k]), box]
    order = sorted(merged, key=lambda r: (merged[r][0], -merged[r][1]))
    kept, per_phrase = [], [0] * n_phrases
    for root in order:
        per_phrase[merged[root][0]] += 1
        if per_phrase[merged[root][0]] <= MAX_PER_PHRASE:
            kept.append(root)
    lut = np.zeros(int(base[-1]) + 1, dtype=np.int16)   # global match + 1 -> final match + 1 (0: dropped)
    new_index = {root: i + 1 for i, root in enumerate(kept)}
    for g in range(int(base[-1])):
        lut[g + 1] = new_index.get(find(g), 0)

    union = np.zeros((n_phrases, h, w), dtype=bool)
    for t, part in enumerate(parts):
        if part.unions is not None:
            view = union[:, :, spans[t][0]:spans[t][1]] if wide else union[:, spans[t][0]:spans[t][1]]
            view |= part.unions
    out_boxes = np.array([merged[r][2] for r in kept], dtype=np.float32).reshape(-1, 4)
    out_boxes[:, 0::2] = out_boxes[:, 0::2].clip(0, w)
    out_boxes[:, 1::2] = out_boxes[:, 1::2].clip(0, h)
    capped = [any(p.capped[i] for p in parts) or per_phrase[i] > MAX_PER_PHRASE for i in range(n_phrases)]
    return Found(labels=lut[canvas], phrase=np.array([merged[r][0] for r in kept], dtype=np.int16),
                 scores=np.array([merged[r][1] for r in kept], dtype=np.float32), boxes=out_boxes,
                 areas=union.reshape(n_phrases, -1).sum(1).astype(np.int64), capped=capped, tiles=len(parts))


def segment_image(image: Image.Image, phrases: list[str], threshold: float, mask_threshold: float,
                  panorama: bool = True) -> tuple[Image.Image, Found, str]:
    """Segment an image: the whole image, or (panorama=True and a panorama) in overlapping tiles that are merged back.

    Returns the image the results are drawn on (see fit), what was found, and a note for the result line ("" if
    there is nothing to say). Call load() and check_lengths() first."""
    tiled = panorama and is_panorama(image.size)
    drawn, note = fit(image, panorama=tiled)
    if not tiled:
        return drawn, segment(drawn, phrases, threshold, mask_threshold), note
    tiles = plan_tiles(image, drawn.size)
    parts, seconds = segment_tiles([t[0] for t in tiles], [(b[2] - b[0], b[3] - b[1]) for _, b in tiles],
                                   phrases, threshold, mask_threshold)
    found = merge_tiles(parts, [b for _, b in tiles], drawn.size, len(phrases))
    found.seconds = seconds
    done = f"panorama: {len(tiles)} overlapping tiles"
    return drawn, found, f"{done}, {note}" if note else done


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
    edge = _edges(labels, max(2, round(draw_side(labels.shape) / 600)))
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
