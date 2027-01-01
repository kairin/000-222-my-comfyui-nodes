"""Ideogram 4.6 dev tab for the Qwen-Image Colab app: text-to-image and edits, Ideogram's magic prompt, and a choice of
three text encoders (stock Qwen3-VL-8B-Instruct, Heretic, NSFW Vision v3).

It loads on first use: about 38 GB from Hugging Face (gated: the account behind HF_TOKEN must have accepted the license
at https://huggingface.co/ideogram-ai/Ideogram-4.6-dev). One big image model is in memory at a time: loading Ideogram
frees Qwen-Image, and the other way round (tabs.gpu.claim_heavy). With less than 46 GB of VRAM, or QWEN_OFFLOAD=1, the
model waits in CPU memory and each part moves to the GPU only while it runs (slower; needs about 40 GB of system RAM).

Text encoders: the two others have the same architecture as the stock one, so the app keeps one text encoder and copies
the chosen checkpoint's weights into it (a fingerprint of a few sampled weights tells which one it holds).

Env: IDEOGRAM_MODEL (repo id or local folder, default ideogram-ai/Ideogram-4.6-dev), IDEOGRAM_OFFLOAD (1/0, default
auto), QWEN_OUTPUT_DIR (each image and a .json record are saved there too, like the Qwen-Image tab).
"""
import gc
import glob
import math
import os
import random
import threading
import time

import gradio as gr
import torch
import ui_style as ui
from PIL import Image

from tabs import consent_output, generation, gpu, live_console, photo_history
from tabs.common import open_rgb, path_of, save_png

TAB_ID = "ideogram"
TAB_LABEL = "Ideogram 4.6"
TAKES_IMAGE = True   # a sent image becomes an input image (to edit it)
LIST_INPUT = True    # its image input is a gallery

MODEL_ID = os.environ.get("IDEOGRAM_MODEL") or "ideogram-ai/Ideogram-4.6-dev"
ENHANCER_ID = "ideogram-ai/Ideogram-4.6-dev-prompt-enhancer"
MAX_SEED = 2**31 - 1
GRID = 32           # output sides are multiples of 32
MIN_SIDE, MAX_SIDE = 256, 4096
MAX_REFS = 6
MAX_RATIO = 6       # the model's limit on aspect ratio (6:1)
HEAVY_NAME = "Ideogram 4.6"

# Short name -> (Hugging Face repo, what it is). None = the text encoder that comes with the model.
ENCODERS = {
    "Stock": (None, "Ideogram's own text encoder: stock Qwen3-VL-8B-Instruct"),
    "Heretic": ("HyperFX/Qwen3-VL-8B-Instruct-heretic",
                "Qwen3-VL-8B-Instruct with its refusals removed by Heretic (abliteration); changes a few layers"),
    "NSFW Vision v3": ("edvarde1989/nsfwvision-qwen3-vl-8b-v3-safetensors",
                       "a full fine-tune of an abliterated Qwen3-VL-8B-Instruct; changes most layers, vision included"),
}
STOCK = "Stock"
# The fingerprint: every 997th value of these tensors (changed by both other checkpoints, measured).
FP_KEYS = [f"language_model.layers.{i}.mlp.down_proj.weight" for i in (5, 15, 20, 28)] + [
    "language_model.layers.10.self_attn.o_proj.weight", "visual.blocks.10.attn.proj.weight"]
FP_STRIDE = 997

_pipe = None
_upsampler = None
_offload = False
_load_lock = threading.Lock()
_prepared: dict[str, tuple[list[str], torch.Tensor]] = {}   # short name -> (safetensors files, fingerprint)
_prepare_lock = threading.Lock()


# ---- loading and freeing ----
def offload_wanted() -> bool:
    """IDEOGRAM_OFFLOAD=1/0 decides; else QWEN_OFFLOAD=1 (the notebook's step 1) or a GPU under 46 GB means offload."""
    forced = os.environ.get("IDEOGRAM_OFFLOAD")
    if forced in ("0", "1"):
        return forced == "1"
    if os.environ.get("QWEN_OFFLOAD") == "1":
        return True
    if not torch.cuda.is_available():
        return True
    return torch.cuda.get_device_properties(0).total_memory < 46 * 1024**3


def unload() -> None:
    """Free the pipeline and the magic prompt (they load again on the next generation)."""
    global _pipe, _upsampler
    if _pipe is not None and hasattr(_pipe, "remove_all_hooks"):
        _pipe.remove_all_hooks()   # the CPU-offload hooks keep references to the modules
    _pipe = _upsampler = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{HEAVY_NAME}] unloaded", flush=True)


def _check_vram_guard() -> None:
    if os.environ.get("IDEOGRAM_ALLOW_LOW_VRAM") != "1":
        ok, total_gib = gpu.check_min_vram_gib(17.0)
        if not ok:
            raise gr.Error(
                f"Ideogram 4.6 needs at least ~17 GiB VRAM for its text encoder (this GPU has {total_gib:.1f} GiB). "
                "Use an L4 (24 GiB) or A100, or set IDEOGRAM_ALLOW_LOW_VRAM=1 to override."
            )


def _cleanup_after_oom() -> None:
    try:
        gpu.unclaim_heavy(HEAVY_NAME)
    except Exception as cleanup_exc:  # noqa: BLE001 - preserve the original OOM error
        print(f"[{HEAVY_NAME}] unclaim_heavy after OOM failed: {cleanup_exc!r}", flush=True)
    try:
        unload()
    except Exception as cleanup_exc:  # noqa: BLE001 - preserve the original OOM error
        print(f"[{HEAVY_NAME}] unload after OOM failed: {cleanup_exc!r}", flush=True)
    try:
        gpu.release_all_heavy()
    except Exception as cleanup_exc:  # noqa: BLE001 - preserve the original OOM error
        print(f"[{HEAVY_NAME}] release_all_heavy after OOM failed: {cleanup_exc!r}", flush=True)


def _load():
    """The pipeline and the magic prompt (None if it cannot load), on the GPU or with CPU offload."""
    global _offload
    _check_vram_guard()
    from diffusers import Ideogram46Pipeline

    _offload = offload_wanted()
    t0 = time.perf_counter()
    try:
        pipe = Ideogram46Pipeline.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    except Exception as e:
        raise gr.Error(f"Could not load {MODEL_ID}: {e!r}. The model is gated: accept its license on Hugging Face "
                       "with the account of your HF_TOKEN (the notebook's step 4 uses the Colab secret HF_TOKEN).") from e
    print(f"[{HEAVY_NAME}] pipeline loaded in {time.perf_counter() - t0:.0f}s (offload: {_offload})", flush=True)
    upsampler = None
    try:   # the magic prompt: Ideogram's LoRA on the pipeline's own text encoder (diffusers docs, "Prompt upsampling")
        from diffusers import ModularPipeline
        from peft.tuners.tuners_utils import cast_adapter_dtype

        t0 = time.perf_counter()
        upsampler = ModularPipeline.from_pretrained(ENHANCER_ID, trust_remote_code=True)
        upsampler.update_components(text_encoder=pipe.text_encoder)
        upsampler.load_components(names=["prompt_enhancer_head", "processor"], dtype=torch.bfloat16,
                                  trust_remote_code=True)
        lora = {"adapter_name": "magic_prompt", "adapter_kwargs": {"subfolder": "magic_prompt_lora"}}
        pipe.text_encoder.load_adapter(MODEL_ID, **lora)
        cast_adapter_dtype(pipe.text_encoder, "magic_prompt")   # trained in float32; load_adapter alone casts to bf16
        pipe.text_encoder.load_adapter(MODEL_ID, **lora, hotswap=True)
        pipe.text_encoder.disable_adapters()
        print(f"[{HEAVY_NAME}] magic prompt loaded in {time.perf_counter() - t0:.0f}s", flush=True)
    except Exception as e:  # noqa: BLE001
        upsampler = None
        print(f"[{HEAVY_NAME}] magic prompt unavailable, generating without it: {e!r}", flush=True)
    if _offload:
        pipe.enable_model_cpu_offload()
    else:
        try:
            pipe.to("cuda")
            if upsampler is not None:
                upsampler.to("cuda")
        except Exception:
            pipe = None
            upsampler = None
            raise
    return pipe, upsampler


def get_pipe():
    """The loaded pipeline and magic prompt; the first call loads them (a few minutes) and frees other big models."""
    global _pipe, _upsampler
    with _load_lock:
        if _pipe is None:
            _check_vram_guard()
            gpu.claim_heavy(HEAVY_NAME, unload)
            try:
                _pipe, _upsampler = _load()
            except Exception as exc:
                if gpu.is_oom_error(exc):
                    _cleanup_after_oom()
                else:
                    try:
                        gpu.unclaim_heavy(HEAVY_NAME)
                    except Exception as cleanup_exc:  # noqa: BLE001 - preserve the original error
                        print(f"[{HEAVY_NAME}] unclaim_heavy after load failure failed: {cleanup_exc!r}", flush=True)
                raise
        return _pipe, _upsampler


# ---- text encoders: files and fingerprints ----
def _key(name: str) -> str:
    """A checkpoint's tensor name as the text encoder module names it (full models put "model." in front)."""
    return name.removeprefix("model.")


def _fingerprint_files(files: list[str]) -> torch.Tensor:
    from safetensors import safe_open

    found = {}
    for f in files:
        with safe_open(f, framework="pt") as fh:
            for k in fh.keys():  # noqa: SIM118
                if _key(k) in FP_KEYS:
                    found[_key(k)] = fh.get_tensor(k).reshape(-1)[::FP_STRIDE].clone()
    missing = [k for k in FP_KEYS if k not in found]
    if missing:
        raise gr.Error(f"Not a Qwen3-VL-8B-Instruct checkpoint: it has no {missing[0]}")
    return torch.cat([found[k] for k in FP_KEYS])


def prepare_encoder(name: str) -> tuple[list[str], torch.Tensor]:
    """The chosen text encoder's files (downloaded once, about 17.5 GB) and fingerprint."""
    from huggingface_hub import snapshot_download

    if name not in ENCODERS:
        raise gr.Error(f"Unknown text encoder {name!r}.")
    with _prepare_lock:
        if name not in _prepared:
            repo = ENCODERS[name][0]
            if repo is None:   # the pipeline's own; already downloaded with it
                root = (os.path.join(MODEL_ID, "text_encoder") if os.path.isdir(MODEL_ID) else
                        os.path.join(snapshot_download(MODEL_ID, allow_patterns=["text_encoder/*"]), "text_encoder"))
            else:
                root = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
            files = sorted(glob.glob(os.path.join(root, "*.safetensors")))
            if not files:
                raise gr.Error(f"{name}: no .safetensors files in {repo or root}")
            _prepared[name] = (files, _fingerprint_files(files))
            print(f"[{HEAVY_NAME}] text encoder {name} ready: {len(files)} files", flush=True)
        return _prepared[name]


def _encoder_params(pipe) -> dict:
    """name -> parameter of the text encoder, named as in the checkpoints (the LoRA's wrappers left out)."""
    return {n.replace(".base_layer", ""): p for n, p in pipe.text_encoder.named_parameters() if "lora_" not in n}


@torch.no_grad()
def _use_encoder(pipe, files: list[str], fingerprint: torch.Tensor) -> float:
    """Make the text encoder hold these weights. Returns the seconds the copy took (0 if it already held them)."""
    from safetensors import safe_open

    params = _encoder_params(pipe)
    now = torch.cat([params[k].reshape(-1)[::FP_STRIDE] for k in FP_KEYS]).cpu()
    if torch.equal(now, fingerprint):
        return 0.0
    t, missing = time.perf_counter(), []
    for f in files:
        with safe_open(f, framework="pt") as fh:
            for k in fh.keys():  # noqa: SIM118
                name = _key(k)
                if name.startswith("lm_head"):   # full models have an LM head; the pipeline's text encoder does not
                    continue
                if name in params:
                    params[name].copy_(fh.get_tensor(k))
                else:
                    missing.append(name)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if missing:
        print(f"[{HEAVY_NAME}] {len(missing)} checkpoint tensors not in the text encoder, e.g. {missing[:2]}",
              flush=True)
    return time.perf_counter() - t


# ---- one image ----
def _run(prompt: str, refs: list, width: int, height: int, steps: int, seed: int, snapback: bool, magic: bool,
         encoder: str, guidance: float = 1.0, negative: str = ""):
    """The chosen text encoder, the magic-prompt caption (if asked), then the image. Returns (image, caption, timings).
    Holds the big-model lock: Qwen-Image and Ideogram take turns."""
    with gpu.HEAVY_LOCK:
        timings, caption = {}, ""
        t = time.perf_counter()
        pipe, upsampler = get_pipe()
        if time.perf_counter() - t > 1:
            timings["load"] = time.perf_counter() - t
        try:
            files, fp = prepare_encoder(encoder)
            switch = _use_encoder(pipe, files, fp)
            if switch:
                timings["encoder copy"] = switch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            if magic and upsampler is not None:
                t = time.perf_counter()
                kwargs = {"prompt": prompt, "generator": torch.Generator(device=dev).manual_seed(seed), "output": "prompt"}
                if refs:
                    kwargs["reference_images"] = refs
                else:
                    kwargs.update(width=width, height=height)
                if _offload:
                    upsampler.to(dev)   # the text encoder and the LM head, only while the caption is written
                pipe.text_encoder.enable_adapters()
                try:
                    caption = upsampler(**kwargs)
                finally:
                    pipe.text_encoder.disable_adapters()   # the text encoder refuses to encode for images with the LoRA on
                    if _offload:
                        upsampler.to("cpu")
                caption = caption[0] if isinstance(caption, (list, tuple)) else caption
                prompt = caption
                timings["magic prompt"] = time.perf_counter() - t
            t = time.perf_counter()
            kwargs = {"prompt": prompt, "num_inference_steps": steps, "generator": torch.Generator(device=dev).manual_seed(seed)}
            if refs:
                kwargs.update(reference_images=[refs], snapback=snapback)   # the output has the first image's size
            else:
                kwargs.update(width=width, height=height)
            if guidance > 1:
                kwargs.update(guidance_scale=guidance, negative_prompt=negative or "")
            image = pipe(**kwargs).images[0]
            timings["image"] = time.perf_counter() - t
            if torch.cuda.is_available():
                print(f"[{HEAVY_NAME}] {image.size} refs={len(refs)} steps={steps} magic={bool(caption)}: "
                      + ", ".join(f"{k} {v:.1f}s" for k, v in timings.items())
                      + f" | GPU peak {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB", flush=True)
                torch.cuda.empty_cache()
            return image, caption, timings
        except Exception as exc:
            if gpu.is_oom_error(exc):
                _cleanup_after_oom()
            raise


def _open(item, max_side: int) -> Image.Image:
    """An input image, upright, RGB, scaled down to at most max_side x max_side pixels in area."""
    img = open_rgb(item)
    w, h = img.size
    if max(w, h) / min(w, h) > MAX_RATIO:
        raise gr.Error(f"An input image is {w}x{h}: the model takes an aspect ratio of at most {MAX_RATIO}:1.")
    scale = min(1.0, math.sqrt(max_side * max_side / (w * h)))
    if scale < 1.0:
        img = img.resize((max(MIN_SIDE, round(w * scale)), max(MIN_SIDE, round(h * scale))), Image.LANCZOS)
    if min(img.size) < MIN_SIDE:
        raise gr.Error(f"An input image is {img.size[0]}x{img.size[1]}: each side must be at least {MIN_SIDE} pixels.")
    return img


def _inputs(prompt, refs, width, height, edit_side, seed, randomize_seed):
    if not prompt or not prompt.strip():
        raise gr.Error("Write a prompt first.")
    refs = list(refs or [])
    if len(refs) > MAX_REFS:
        raise gr.Error(f"At most {MAX_REFS} input images.")
    if not refs and (width % GRID or height % GRID or max(width, height) > MAX_RATIO * min(width, height)):
        raise gr.Error("Use multiples of 32 and an aspect ratio no wider or taller than 6:1.")
    images = [_open(r, int(edit_side)) for r in refs]
    seed = random.randint(0, MAX_SEED) if randomize_seed else int(seed)
    return prompt.strip(), images, int(width) // GRID * GRID, int(height) // GRID * GRID, seed


def _times(timings: dict) -> str:
    return ", ".join(f"{k} {v:.1f}s" for k, v in timings.items())


def _keep(image: Image.Image, record: dict, target=None, refs=None) -> str:
    """A temporary PNG for the UI; with QWEN_OUTPUT_DIR also an isolated dated/UUID folder with .md and .json sidecars."""
    path = save_png(image, "ideogram46_")
    out = target or os.environ.get("QWEN_OUTPUT_DIR")
    if out:
        item_dir, output_uuid, created_at = consent_output.make_image_output_dir(out, "ideogram")
        saved = item_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns()}-ideogram-s{record['seed']}.png"
        image.save(saved)
        consent_output.write_image_sidecars(
            saved,
            output_uuid=output_uuid,
            created_at=created_at,
            tool="Ideogram 4.6 dev",
            metadata=record,
        )
    photo_history.record("ideogram", refs or [], {"result.png": path},
                         {k: v for k, v in record.items() if k != "seconds"})
    return path


def ideogram_generate(prompt: str, refs: list | None, width: float, height: float, edit_side: float, steps: float,
                      seed: float, randomize_seed: bool, snapback: bool, magic_prompt: bool, encoder: str,
                      history: list | None, guidance: float = 1.0, negative: str = "", target=None):
    """Generate an image with Ideogram 4.6 dev.

    Args:
        prompt: what to make, or the change to make to the input image.
        refs: optional input images. The first is the image to edit (the result has its size); others are references.
        width: output width for text-to-image (multiple of 32).
        height: output height for text-to-image (multiple of 32).
        edit_side: input images are scaled down to at most this many pixels squared in area.
        steps: sampling steps (12 recommended).
        seed: random seed.
        randomize_seed: pick a new random seed.
        snapback: for edits, restore the pixels that the edit did not change from the input.
        magic_prompt: first rewrite the prompt into the model's structured caption.
        encoder: the text encoder (Stock, Heretic or NSFW Vision v3).
        history: earlier results.
        guidance: classifier-free guidance scale, off at one.
        negative: negative prompt for guided sampling.

    Returns:
        The image file, the seed used, the magic-prompt caption, a status line, and the updated history.
    """
    text, images, width, height, seed = _inputs(prompt, refs, width, height, edit_side, seed, randomize_seed)
    magic = bool(magic_prompt and not text.startswith("{"))
    image, caption, timings = _run(text, images, width, height, int(steps), seed, bool(snapback), magic, encoder, guidance, negative)
    path = _keep(
        image,
        {
            "model": MODEL_ID,
            "prompt": text,
            "caption": caption,
            "encoder": encoder,
            "seed": seed,
            "steps": int(steps),
            "size": image.size,
            "refs": len(images),
            "seconds": timings,
            "guidance_scale": guidance,
            "negative_prompt": negative if guidance > 1 else "",
            "snapback": bool(snapback),
            "magic_prompt": magic,
            "edit_side": edit_side,
        },
        target,
        refs,
    )
    status = f"{encoder} | {image.size[0]}x{image.size[1]} | seed {seed} | {_times(timings)}"
    history = [(path, f"{encoder}: {text[:70]}")] + list(history or [])
    return path, seed, caption, status, history[:12], history[:12]


def ideogram_compare(prompt: str, refs: list | None, width: float, height: float, edit_side: float, steps: float,
                     seed: float, randomize_seed: bool, snapback: bool, magic_prompt: bool, which: list | None,
                     history: list | None, guidance: float = 1.0, negative: str = "", target=None):
    """Generate the same prompt with the same seed and settings once per chosen text encoder, one after another.

    Yields the comparison gallery (one image per encoder, labeled), the captions, a status line, the seed and history.
    """
    which = [n for n in ENCODERS if n in (which or [])]
    if not which:
        raise gr.Error("Tick at least one text encoder to compare.")
    text, images, width, height, seed = _inputs(prompt, refs, width, height, edit_side, seed, randomize_seed)
    magic = bool(magic_prompt and not text.startswith("{"))
    shots, captions, history = [], [], list(history or [])
    for i, name in enumerate(which, 1):
        yield shots, "\n\n".join(captions), f"{i}/{len(which)}: {name}...", seed, history[:12], history[:12]
        try:
            image, caption, timings = _run(text, images, width, height, int(steps), seed, bool(snapback), magic, name, guidance, negative)
        except Exception as e:  # noqa: BLE001 - one encoder failing does not stop the others
            captions.append(f"**{name}:** failed: {e}")
            continue
        path = _keep(
            image,
            {
                "model": MODEL_ID,
                "prompt": text,
                "caption": caption,
                "encoder": name,
                "seed": seed,
                "steps": int(steps),
                "size": image.size,
                "refs": len(images),
                "seconds": timings,
                "guidance_scale": guidance,
                "negative_prompt": negative if guidance > 1 else "",
                "snapback": bool(snapback),
                "magic_prompt": magic,
                "edit_side": edit_side,
            },
            target,
            refs,
        )
        shots.append((path, f"{name} | seed {seed} | {_times(timings)}"))
        if caption:
            captions.append(f"**{name}:** {caption}")
        history = [(path, f"{name}: {text[:70]}")] + history
    yield shots, "\n\n".join(captions), f"Compared {len(shots)} of {len(which)} text encoders | seed {seed}", seed, \
        history[:12], history[:12]


def batch(count, folder, prompt, refs, width, height, edit_side, steps, seed, randomize, snapback,
          magic, encoder, history, guidance, negative):
    target = generation.output_dir(generation.output_root(), folder)
    shots = []
    for index, current in enumerate(generation.seeds(count, seed, randomize, MAX_SEED), 1):
        live_console.log(f"Ideogram {index}/{count} · seed {current}")
        path, used, caption, status, _, history = ideogram_generate(
            prompt, refs, width, height, edit_side, steps, current, False, snapback, magic,
            encoder, history, guidance, negative, target)
        shots.append((path, f"Seed {used}"))
        yield (path, used, caption, f"{index}/{count} · {status}", history, history,
               gr.update(value=list(shots), visible=count > 1))


def batch_with_selection(selection_state, count, *rest):
    key = generation.session_key("ideogram")
    state = generation.atomic_reset_batch(key, selection_state)
    for path, used, caption, status, history_gallery, next_history, _gallery_update in batch(count, *rest):
        state, active_img, summary = generation.atomic_record_stream_item(
            key, state, path, used
        )
        active_index = state["active_index"]
        active_seed = (
            state["items"][active_index]["seed"]
            if active_index is not None and 0 <= active_index < len(state["items"])
            else used
        )
        if active_seed is None:
            active_seed = used
        gallery_rows = generation.gallery_items(state)
        override = yield (
            active_img,
            active_seed,
            caption,
            status,
            history_gallery,
            next_history,
            gr.update(value=gallery_rows, visible=count > 1 or len(gallery_rows) > 1),
            state,
            summary,
        )
        if isinstance(override, dict):
            state = generation.atomic_session_update(
                key, override, lambda current: (current,)
            )[0]


def compare_batch(count, folder, prompt, refs, width, height, edit_side, steps, seed, randomize,
                  snapback, magic, which, history, guidance, negative):
    target = generation.output_dir(generation.output_root(), folder)
    previous = []
    current_history = history
    for index, current in enumerate(generation.seeds(count, seed, randomize, MAX_SEED), 1):
        for shots, captions, status, used, _, next_history in ideogram_compare(
                prompt, refs, width, height, edit_side, steps, current, False, snapback, magic,
                which, current_history, guidance, negative, target):
            current_history = next_history
            yield previous + shots, captions, f"{index}/{count} · {status}", used, current_history, current_history
        previous.extend(shots)


def _picked(name: str) -> str:
    return f"Text encoder: **{name}** ({ENCODERS.get(name, (None, '?'))[1]}). Switching copies its weights (about " \
           "16 GB) into the model on the next image; the first use of Heretic or NSFW Vision v3 downloads it."


DETAILS = """
Text-to-image and editing with the open [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) weights:
Defaults to 12 steps with guidance off. Leave the input images empty for text-to-image; add one to edit it. **The first generation loads
the model (about 38 GB; a few minutes) and frees Qwen-Image**; generating on the Qwen-Image tab frees Ideogram again.
The model is gated: accept its license on Hugging Face, and give the notebook a Colab secret `HF_TOKEN`. Images are
under the model's non-commercial license. The image model was trained with the stock text encoder; the other two can
change the results. Under 46 GB of VRAM the model is offloaded to the CPU between its parts (slower).
"""


def build(send_to=None) -> dict:
    """The Ideogram tab. `send_to`: [(tab_id, label)] for the "Send this image to" buttons under the result."""
    history_state = gr.State([])
    ui.tool_header("Ideogram 4.6 dev", "Text-to-image and edits, with a choice of three text encoders.",
                   chips=["unofficial", ("non-commercial", "warn"), "38 GB, loads on first use"], details=DETAILS)
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            folder = generation.destination()
            prompt = gr.Textbox(label="Prompt", lines=3,
                                placeholder="Describe an image, or the change to make to the input image")
            run, toggle, count = ui.generation_row("ideogram")
            with gr.Group(visible=False, elem_id="ideogram-settings") as panel:
                width, height = generation.size_controls(MAX_SIDE)
                with gr.Row():
                    edit_side = generation.number("Input image size", 1024, 512, MAX_SIDE, 64)
                    steps = generation.number("Steps", 12, 4, 30)
                snapback = gr.Checkbox(value=True, label="Snapback",
                                       info="Edits: keep the pixels the edit did not change, so repeated edits do not "
                                            "drift. Turn off for a subtle restyle of the whole image.")
                with gr.Row():
                    seed = generation.number("Seed", 0, 0, MAX_SEED)
                    randomize = gr.Checkbox(value=True, label="Random seed")
                guidance, negative = ui.guidance_inputs(
                    "Ideogram dev was trained without guidance. Values above 1 add a second pass per step.")
                magic_prompt = gr.Checkbox(label="Magic prompt (rewrite the prompt into the model's structured caption)",
                                           value=True)
            with gr.Accordion("Compare text encoders: same prompt, seed and settings, one image each", open=False):
                compare_with = gr.CheckboxGroup(list(ENCODERS), value=list(ENCODERS), label="Text encoders to compare")
                compare_btn, compare_toggle, compare_count = ui.generation_row("ideogram-compare", "Generate with each")
            ui.bind_settings(panel, toggle, compare_toggle)
            encoder = gr.Dropdown(list(ENCODERS), value=STOCK, label="Text encoder")
            encoder_note = ui.note(_picked(STOCK))
            ui.note(
                "1–5 clean head-and-shoulders refs on a plain backdrop work best (app caps at 6). "
                "Image 1 locks output aspect ratio (min 256 px, max 6:1). "
                "Keep Snapback ON for targeted edits; end prompt with an explicit keep clause "
                "(face, hair, glasses). Use Prep & Mask to crop or pad first."
            )
            refs = gr.Gallery(label="Input images (optional: the first is edited, the others are references)",
                              type="filepath", columns=3, object_fit="contain", interactive=True)
            clear_btn = gr.Button("Clear images", variant="secondary")
        with gr.Column(scale=6):
            selection_state = gr.State(generation.new_selection_state())
            out_image = gr.Image(label="Result", type="filepath", height=520, interactive=False, buttons=["download", "fullscreen"])
            with gr.Row():
                selection_note = gr.Markdown(generation.selection_summary(generation.new_selection_state()))
                clear_sel_btn = gr.Button("Clear selection", size="sm", variant="secondary")
            batch_gallery = generation.gallery()
            status = ui.status()
            with gr.Row():
                edit_btn = gr.Button("Edit this image", variant="secondary")
                add_btn = gr.Button("Add as reference", variant="secondary")
            send = ui.send_row(send_to)
            with gr.Accordion("Magic prompt caption", open=False):
                caption_box = gr.Textbox(show_label=False, lines=8, max_lines=20, buttons=["copy"], interactive=False)
            compare_gallery = gr.Gallery(label="Comparison: one image per text encoder", columns=3, height=380,
                                         object_fit="contain", interactive=False)
            with gr.Accordion("Comparison captions (magic prompt, per text encoder)", open=False):
                compare_captions = gr.Markdown()
            history = gr.Gallery(label="History (click to show again)", columns=6, height=150, object_fit="cover",
                                 interactive=False)

    settings = [folder, prompt, refs, width, height, edit_side, steps, seed, randomize, snapback, magic_prompt]
    run.click(
        batch_with_selection,
        [selection_state, count, *settings, encoder, history_state, guidance, negative],
        [out_image, seed, caption_box, status, history, history_state, batch_gallery, selection_state, selection_note],
    )
    compare_btn.click(compare_batch, [compare_count, *settings, compare_with, history_state, guidance, negative],
                      [compare_gallery, compare_captions, status, seed, history, history_state])
    encoder.change(_picked, encoder, encoder_note, api_visibility="private")
    batch_gallery.select(
        _select_ideogram,
        [selection_state],
        [selection_state, out_image, selection_note],
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    clear_sel_btn.click(
        _clear_ideogram,
        [selection_state],
        [selection_state, out_image, selection_note],
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    edit_btn.click(_edit_selected, [out_image, selection_state], [refs, prompt], api_visibility="private")
    add_btn.click(_add_selected_ref, [out_image, refs, selection_state], refs, api_visibility="private")
    clear_btn.click(lambda: None, None, refs, api_visibility="private")
    history.select(
        _show_history,
        [history_state, selection_state],
        [selection_state, out_image, selection_note],
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    return {"image_in": refs, "image_out": out_image, "send": send, "selection": selection_state}


def _select_ideogram(sel_state, evt: gr.SelectData):
    return generation.atomic_select_item(generation.session_key("ideogram"), sel_state, evt.index)


def _clear_ideogram(sel_state):
    return generation.atomic_clear_selection(generation.session_key("ideogram"), sel_state)


def _edit_selected(image, sel_state):
    effective = (
        generation.latest_session_selection(generation.session_key("ideogram"), sel_state)
        if isinstance(sel_state, dict)
        else sel_state
    )
    chosen = generation.resolve_selected_image(effective, fallback=image)
    return [chosen], ""


def _add_selected_ref(image, refs, sel_state):
    effective = (
        generation.latest_session_selection(generation.session_key("ideogram"), sel_state)
        if isinstance(sel_state, dict)
        else sel_state
    )
    chosen = generation.resolve_selected_image(effective, fallback=image)
    return [path_of(x) for x in (refs or [])] + [chosen]


def _show_history(history: list, sel_state, evt: gr.SelectData):
    if not history or not 0 <= evt.index < len(history):
        raise gr.Error("Select an image from history.")
    chosen = path_of(history[evt.index])

    def _pick(current):
        items = current.get("items") or []
        existing_index = next(
            (
                idx
                for idx in range(len(items) - 1, -1, -1)
                if path_of(items[idx].get("image")) == chosen
                or items[idx].get("image") == chosen
            ),
            None,
        )
        if existing_index is not None:
            return generation.select_item(current, existing_index)
        appended, _, _ = generation.record_stream_item(current, chosen, None)
        return generation.select_item(appended, len(appended["items"]) - 1)

    return generation.atomic_session_update(
        generation.session_key("ideogram"), sel_state, _pick
    )
