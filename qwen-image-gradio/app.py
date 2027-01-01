"""Gradio UI for Qwen-Image-2.1: text-to-image, editing (up to 10 refs), LoRAs, and an optional VAE comparison.

Run:  uv run python app.py            (http://127.0.0.1:7860)
Env:  QWEN_MODEL_DIR, QWEN_LORA_GLOBS, QWEN_OFFLOAD, QWEN_SHARE, GRADIO_SERVER_PORT, GRADIO_SERVER_NAME,
      QWEN_OUTPUT_DIR  (where each image gets a dated/UUID folder with .png, .md, and .json sidecars; default: outputs/)
      QWEN_APP_PASSWORD, QWEN_APP_USER  (a login for the app; QWEN_SHARE=1 needs the password; user default qwen)
      QWEN_EXTRA_VAES  (JSON {label: diffusers VAE folder}; each one is offered next to the original VAE)
      QWEN_MODEL_VARIANTS  (JSON {label: pipeline folder}; each one, a [label] variant of the notebook's model list, is
                            offered next to the standard model in QWEN_MODEL_DIR)
      LAB_SMALL_MODELS_DIR  (where the tool tabs keep small model files, e.g. a Drive folder; see tabs/README.md)

The other tabs are the Vision Lab tools in tabs/ (one module per tab: Ideogram 4.6, YOLO26 ...), all in the lab's own
design (ui_style.py, DESIGN.md). One big image model is in memory at a time: Qwen-Image or Ideogram (tabs.gpu).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import gradio as gr
import qwen_lora
import torch
import ui_style as ui
from PIL import Image
from tabs import common as tab_common
from tabs import (
    consent_output,
    drive_loras,
    inference_timing,
    layout,
    live_console,
    lora_inputs,
    photo_events,
    photo_history,
)
from tabs import generation as gen
from tabs import gpu as lab_gpu
from tabs.common import save_png

open_rgb = getattr(tab_common, "open_rgb", None)
path_of = getattr(tab_common, "path_of", None)

_local = os.path.expanduser("~/Apps/Qwen-Image-2.1")
# Local clone if present, else the Hugging Face repo id (e.g. on Colab).
MODEL_DIR = os.path.expanduser(
    os.environ.get("QWEN_MODEL_DIR") or (_local if os.path.isdir(_local) else "Qwen/Qwen-Image-2.1")
)
OFFLOAD = os.environ.get("QWEN_OFFLOAD", "0") == "1"  # low-VRAM GPUs: slower, ~12 GB+
OUT_DIR = Path(os.environ.get("QWEN_OUTPUT_DIR") or Path(__file__).parent / "outputs")   # the notebook: MyDrive/ComfyUI/outputs
OUT_DIR.mkdir(parents=True, exist_ok=True)
WARN_ACTIVE = 4  # stacking more LoRAs than this often degrades the image

_lock = lab_gpu.HEAVY_LOCK  # one generation at a time (shared with Ideogram); the pipeline is not thread-safe
HEAVY_NAME = "Qwen-Image"
_pipe = None
_loaded: dict[str, dict] = {}  # adapter name -> load report
_tkeys: set[str] | None = None


def discover_loras():
    if drive_loras.enabled():
        return drive_loras.discover()
    return qwen_lora.discover(), ""


LORAS, LORA_SOURCE = discover_loras()


def lora_summary():
    if not LORA_SOURCE:
        return f"{len(LORAS)} found"
    count = sum(drive_loras.cached(info) for info in LORAS.values())
    return f"{LORA_SOURCE} · {len(LORAS)} listed · {count} cached · selected files download on Generate"


ORIGINAL = "original"
# Extra VAEs to compare with the original, e.g. the community bf16 VAE after model_list.convert_single_file_vaes.
EXTRA_VAES: dict[str, str] = json.loads(os.environ.get("QWEN_EXTRA_VAES") or "{}")
_vaes: dict = {}  # label -> loaded extra VAE

STANDARD = "Standard model"   # the same label as model_list.STANDARD_LABEL
# Model variants next to the standard model: the [label] sections of the model list, after model_list.assemble_variant.
MODEL_VARIANTS: dict[str, str] = json.loads(os.environ.get("QWEN_MODEL_VARIANTS") or "{}")
_pipe_model: str | None = None  # the model whose pipeline is loaded

STOCK_ENCODER = "Stock"
DEFAULT_TEXT_ENCODERS: dict[str, tuple[str | None, str]] = {
    STOCK_ENCODER: (None, "Qwen-Image-2.1's built-in Qwen3-VL-8B-Instruct text encoder."),
    "NSFW Vision v3 (GitMylo)": (
        "GitMylo/nsfwvision-qwen3-vl-8b-v3-safetensors",
        (
            "Full fine-tune of an abliterated Qwen3-VL-8B-Instruct (~17.5 GB, changes most layers including vision). "
            "Uses a local copy if configured, otherwise the Hugging Face cache."
        ),
    ),
}
EXTRA_TEXT_ENCODERS: dict[str, str] = json.loads(os.environ.get("QWEN_TEXT_ENCODERS") or "{}")
TEXT_ENCODERS: dict[str, tuple[str | None, str]] = {
    **DEFAULT_TEXT_ENCODERS,
    **{label: (source, f"Custom text encoder: {source}") for label, source in EXTRA_TEXT_ENCODERS.items()},
}
_ENCODER_FP_KEYS = [f"language_model.layers.{i}.mlp.down_proj.weight" for i in (5, 15, 20, 28)] + [
    "language_model.layers.10.self_attn.o_proj.weight", "visual.blocks.10.attn.proj.weight"]
_ENCODER_FP_STRIDE = 997
_prepared_encoders: dict[tuple[str, str], tuple[list[str], torch.Tensor]] = {}
_active_encoder: str = STOCK_ENCODER


def catalog() -> dict[str, str]:
    """name -> repo for every LoRA found right now (the app shows one row per entry)."""
    return {n: i.repo for n, i in LORAS.items()}


def rescan() -> dict[str, str]:
    """Look for LoRAs again (Drive, manifest) without restarting the app."""
    global LORAS, LORA_SOURCE
    live_console.log("▶ Refresh LoRA catalog")
    rows, source = discover_loras()
    with _lock:
        LORAS, LORA_SOURCE = rows, source
    outcome = "✓ Refreshed" if source in ("", "Google Drive") else "⚠ Refresh failed"
    live_console.log(f"{outcome} · {lora_summary()}")
    return catalog()


def selected_picks(state: dict, available) -> list[tuple[str, float]]:
    """From the UI state {name: [enabled, strength]} -> [(name, strength)] for the switched-on, still-existing LoRAs."""
    return [(n, float(v[1])) for n, v in state.items() if v[0] and n in available]


def model_choices() -> list[str]:
    return [STANDARD, *MODEL_VARIANTS]


def model_dir(model: str) -> str:
    return MODEL_VARIANTS.get(model, MODEL_DIR)


def _load(path: str):
    from diffusers import QwenImage21Pipeline

    pipe = QwenImage21Pipeline.from_pretrained(path, dtype=torch.bfloat16)
    if OFFLOAD:
        pipe.enable_model_cpu_offload()
    else:
        try:
            pipe.to("cuda")
        except Exception:
            pipe = None
            raise
    return pipe


def text_encoder_choices() -> list[str]:
    return list(TEXT_ENCODERS)


def text_encoder_note(name: str) -> str:
    return TEXT_ENCODERS.get(name, TEXT_ENCODERS[STOCK_ENCODER])[1]


def _te_key(name: str) -> str:
    return name.removeprefix("model.")


def _encoder_fingerprint(files: list[str]) -> torch.Tensor:
    from safetensors import safe_open

    found = {}
    for f in files:
        with safe_open(f, framework="pt") as fh:
            for k in fh.keys():  # noqa: SIM118
                tk = _te_key(k)
                if tk in _ENCODER_FP_KEYS:
                    found[tk] = fh.get_tensor(k).reshape(-1)[::_ENCODER_FP_STRIDE].clone()
    missing = [k for k in _ENCODER_FP_KEYS if k not in found]
    if missing:
        raise gr.Error(f"Not a Qwen3-VL-8B-Instruct checkpoint: missing {missing[0]}")
    return torch.cat([found[k] for k in _ENCODER_FP_KEYS])


def prepare_text_encoder(name: str, model_source: str) -> tuple[list[str], torch.Tensor]:
    import glob

    from huggingface_hub import snapshot_download

    if name not in TEXT_ENCODERS:
        raise gr.Error(f"Unknown text encoder {name!r}.")
    cache_key = (name, model_source if name == STOCK_ENCODER else TEXT_ENCODERS[name][0] or "")
    if cache_key not in _prepared_encoders:
        source = TEXT_ENCODERS[name][0]
        if source is None:
            root = (os.path.join(model_source, "text_encoder") if os.path.isdir(model_source) else
                    os.path.join(snapshot_download(model_source, allow_patterns=["text_encoder/*"]), "text_encoder"))
        else:
            expanded = os.path.expanduser(source)
            root = expanded if os.path.isdir(expanded) else snapshot_download(
                source, allow_patterns=["*.safetensors", "*.json"])
        files = sorted(glob.glob(os.path.join(root, "*.safetensors")))
        if not files:
            raise gr.Error(f"{name}: no .safetensors files in {source or root}")
        _prepared_encoders[cache_key] = (files, _encoder_fingerprint(files))
    return _prepared_encoders[cache_key]


@torch.no_grad()
def apply_text_encoder(pipe, name: str, model_source: str) -> float:
    """Swap pipe.text_encoder weights in place when switching away from or back to Stock. Returns copy seconds."""
    global _active_encoder
    from safetensors import safe_open

    name = name if name in TEXT_ENCODERS else STOCK_ENCODER
    if name == STOCK_ENCODER and _active_encoder == STOCK_ENCODER:
        return 0.0
    files, fingerprint = prepare_text_encoder(name, model_source)
    params = {_te_key(n): p for n, p in pipe.text_encoder.named_parameters()}
    now = torch.cat([params[k].reshape(-1)[::_ENCODER_FP_STRIDE] for k in _ENCODER_FP_KEYS]).cpu()
    if torch.equal(now, fingerprint):
        _active_encoder = name
        return 0.0
    t0 = time.perf_counter()
    for f in files:
        with safe_open(f, framework="pt") as fh:
            for k in fh.keys():  # noqa: SIM118
                tk = _te_key(k)
                if tk.startswith("lm_head") or tk not in params:
                    continue
                params[tk].copy_(fh.get_tensor(k))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _active_encoder = name
    return time.perf_counter() - t0


def unload_pipe() -> None:
    """Free the loaded pipeline and its LoRAs (they load again into the next pipeline when used)."""
    global _pipe, _tkeys, _pipe_model, _active_encoder
    import gc

    if _pipe is not None and hasattr(_pipe, "remove_all_hooks"):
        _pipe.remove_all_hooks()  # the CPU-offload hooks keep references to the modules
    _pipe = _tkeys = _pipe_model = None
    _active_encoder = STOCK_ENCODER
    _loaded.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cleanup_after_oom() -> None:
    try:
        lab_gpu.unclaim_heavy(HEAVY_NAME)
    except Exception as cleanup_exc:  # noqa: BLE001 - preserve the original OOM error
        print(f"[{HEAVY_NAME}] unclaim_heavy after OOM failed: {cleanup_exc!r}", flush=True)
    try:
        unload_pipe()
    except Exception as cleanup_exc:  # noqa: BLE001 - preserve the original OOM error
        print(f"[{HEAVY_NAME}] unload_pipe after OOM failed: {cleanup_exc!r}", flush=True)
    try:
        lab_gpu.release_all_heavy()
    except Exception as cleanup_exc:  # noqa: BLE001 - preserve the original OOM error
        print(f"[{HEAVY_NAME}] release_all_heavy after OOM failed: {cleanup_exc!r}", flush=True)


def get_pipe(model: str = STANDARD):
    """The pipeline of `model`: the standard model, or a variant from MODEL_VARIANTS (an unknown name = the standard).

    One pipeline is in memory at a time: choosing another model frees the current one, then loads the other (a couple
    of minutes)."""
    global _pipe, _tkeys, _pipe_model
    model = model if model in MODEL_VARIANTS else STANDARD
    if _pipe is not None and _pipe_model != model:
        unload_pipe()
    if _pipe is None:
        lab_gpu.claim_heavy(HEAVY_NAME, unload_pipe)   # frees Ideogram (or another big model) first
        try:
            pipe = _load(model_dir(model))
            _tkeys = set(pipe.transformer.state_dict().keys())
            _pipe, _pipe_model = pipe, model
        except Exception as exc:
            if lab_gpu.is_oom_error(exc):
                _cleanup_after_oom()
            else:
                try:
                    lab_gpu.unclaim_heavy(HEAVY_NAME)
                except Exception as cleanup_exc:  # noqa: BLE001 - preserve the original error
                    print(f"[{HEAVY_NAME}] unclaim_heavy after load failure failed: {cleanup_exc!r}", flush=True)
            raise
    return _pipe


def denoise_steps(pipe, steps) -> int:
    """The steps the pipeline runs: a saved schedule (sample_sigmas in a variant's model_index.json, for example 8 steps) fixes them and the
    Steps setting is not used; otherwise the Steps setting."""
    config = getattr(pipe, "config", None)
    sigmas = config.get("sample_sigmas") if hasattr(config, "get") else None
    return len(sigmas) if sigmas else int(steps)


def vae_choices() -> list[str]:
    return [ORIGINAL, *EXTRA_VAES]


def get_vae(label: str):
    """An extra VAE, loaded once in bf16 (like the pipeline). With OFFLOAD it waits on the CPU between uses."""
    if label not in _vaes:
        from diffusers import AutoencoderKLQwenImage21

        vae = AutoencoderKLQwenImage21.from_pretrained(EXTRA_VAES[label], dtype=torch.bfloat16)
        _vaes[label] = vae if OFFLOAD else vae.to("cuda")
    return _vaes[label]


class capture_decode:
    """Record the latents that the pipeline gives to vae.decode (already unpacked and de-normalised), so another
    VAE can decode exactly the same latents. The original decode still runs."""

    def __init__(self, vae):
        self.vae, self.z = vae, None

    def __enter__(self):
        original = self.vae.decode

        def spy(z, *args, **kwargs):
            self.z = z
            return original(z, *args, **kwargs)

        self.vae.decode = spy  # an instance attribute hides the class method until __exit__
        return self

    def __exit__(self, *exc):
        del self.vae.decode
        return False


def decode_with(pipe, vae, z):
    """Decode z with `vae` the way the pipeline does: first frame, then the pipeline's own postprocess."""
    if OFFLOAD:
        vae.to(z.device)
    try:
        with torch.inference_mode():
            x = vae.decode(z.to(z.device, vae.dtype), return_dict=False)[0][:, :, 0]
        return pipe.image_processor.postprocess(x, output_type="pil")[0]
    finally:
        if OFFLOAD:
            vae.to("cpu")


def image_diff(a: Image.Image, b: Image.Image) -> dict:
    """Pixel difference of two images (8-bit, all channels): identical, max and mean absolute difference, PSNR
    (None when identical: it is infinite, and JSON has no infinity)."""
    import numpy as np

    x, y = np.asarray(a, dtype=np.int16), np.asarray(b, dtype=np.int16)
    if x.shape != y.shape:
        return {"same_size": False, "identical": False}
    d = np.abs(x - y)
    mse = float((d.astype(np.float64) ** 2).mean())
    return {"same_size": True, "identical": bool(d.max() == 0), "max_abs": int(d.max()),
            "mean_abs": round(float(d.mean()), 4),
            "psnr_db": None if mse == 0 else round(10 * math.log10(255**2 / mse), 2)}


def diff_note(label: str, d: dict) -> str:
    if not d["same_size"]:
        return f"VAE: {label} | the two images differ in size"
    if d["identical"]:
        return f"VAE: {label} | identical to the original VAE on the same latents (every pixel equal)"
    return (f"VAE: {label} | vs the original VAE on the same latents: max abs {d['max_abs']}/255, "
            f"mean abs {d['mean_abs']}, PSNR {d['psnr_db']} dB")


def _adapter(name: str) -> str:
    return name.replace(".", "_").replace("/", "_")  # PEFT adapter names cannot contain "."


def ensure_lora(pipe, name: str) -> dict:
    info = LORAS[name]
    if name in _loaded and _loaded[name].get("source_path") != info.path:
        pipe.delete_adapters([_adapter(name)])
        del _loaded[name]
    if name not in _loaded:
        sd, report = qwen_lora.load_converted(drive_loras.local_path(info), _tkeys)
        report["source_path"] = info.path
        pipe.load_lora_weights(sd, adapter_name=_adapter(name))
        _loaded[name] = report
    return _loaded[name]


def unload_unused(pipe, keep: set[str]) -> None:
    """Free the GPU memory of LoRAs that are no longer switched on."""
    drop = [n for n in list(_loaded) if n not in keep]
    if drop:
        pipe.delete_adapters([_adapter(n) for n in drop])
        for n in drop:
            _loaded.pop(n)


def apply_loras(pipe, picks: list[tuple[str, float]]) -> str:
    unload_unused(pipe, {n for n, _ in picks})
    if not picks:
        pipe.disable_lora()
        return "LoRAs: none"
    notes = []
    for n, _ in picks:
        r = ensure_lora(pipe, n)
        extra = f", fused MLP split x{r['fused_mlp_split']}" if r["fused_mlp_split"] else ""
        bad = f", UNMATCHED {len(r['unmatched'])}" if r["unmatched"] else ""
        notes.append(f"{n} ({r['modules']} modules{extra}{bad})")
    pipe.enable_lora()
    pipe.set_adapters([_adapter(n) for n, _ in picks], adapter_weights=[w for _, w in picks])
    warn = f" (WARNING: {len(picks)} active, more than {WARN_ACTIVE} often degrades quality)" if len(picks) > WARN_ACTIVE else ""
    return "LoRAs: " + "; ".join(notes) + warn


def generate(prompt, negative, refs, width, height, steps, cfg, seed, lora_state, vae_choice=ORIGINAL,
             model_choice=STANDARD, second=None, mask=None, left=0, top=0, right=0, bottom=0, editor=None,
             text_encoder=STOCK_ENCODER, progress=gr.Progress(), *, target=None):  # noqa: B008
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a prompt.")
    seed = int(seed)
    if seed < 0:
        seed = random.randrange(2**31)
    images = [open_rgb(p) for p in (refs or [])]
    if len(images) > 10:
        raise gr.Error("At most 10 reference images.")
    with _lock:
        picks = selected_picks(lora_state or {}, LORAS)
        mode = lora_inputs.profile(picks, LORAS)
        images, prompt = lora_inputs.prepare(mode, images, prompt, second, mask, (left, top, right, bottom), editor)
        if len(images) > 10:
            raise gr.Error("At most 10 reference images including additional inputs.")
        timing = inference_timing.Timing()
        model = model_choice if model_choice in MODEL_VARIANTS else STANDARD
        progress(0, desc=f"Loading {model} (the first run, and each model switch, take a couple of minutes)...")
        source = model_dir(model)
        origin = live_console.model_source(source)
        live_console.log(f"{origin} · BF16 · {'CPU offload' if OFFLOAD else 'CUDA'}")
        reused = _pipe is not None and _pipe_model == model
        try:
            with timing.stage("Model reuse" if reused else "Model loading"):
                pipe = get_pipe(model)
            runtime = inference_timing.runtime_info(pipe)
            live_console.log(f"Attention · Auto · PyTorch Flash SDP built: {runtime['flash_sdp_built']}, "
                             f"enabled: {runtime['flash_sdp_enabled']} · kernel not traced")
            live_console.log(f"Compiled transformer: {runtime['compiled_transformer']}")
            live_console.log(f"Pipeline ready · {len(picks)} LoRAs")
            encoder_name = text_encoder if text_encoder in TEXT_ENCODERS else STOCK_ENCODER
            with timing.stage("Text encoder"):
                te_copy = apply_text_encoder(pipe, encoder_name, source)
            if te_copy:
                live_console.log(f"Text encoder · switched to {encoder_name} in {te_copy:.1f}s")
            with timing.stage("LoRA setup"):
                lora_note = apply_loras(pipe, picks)
            steps = denoise_steps(pipe, steps)

            def on_step(_p, i, _t, kw):
                timing.step(i + 1, steps)
                live_console.log(f"Sampling · step {i + 1}/{steps}")
                progress((i + 1) / steps, desc=f"Step {i + 1}/{steps}")
                return kw

            kwargs = {
                "prompt": prompt,
                "num_inference_steps": steps,
                "true_cfg_scale": float(cfg),
                "generator": torch.Generator("cuda").manual_seed(seed),
                "callback_on_step_end": on_step,
            }
            if negative and negative.strip() and float(cfg) > 1:
                kwargs["negative_prompt"] = negative
            if images:
                kwargs["image"] = images if len(images) > 1 else images[0]
                if mode == "outpaint":
                    kwargs["output_resolution"] = round(math.sqrt(images[0].width * images[0].height))
                elif int(width) > 0 and int(height) > 0:
                    kwargs["width"], kwargs["height"] = int(width), int(height)
            else:
                kwargs["width"], kwargs["height"] = int(width), int(height)
            vae = vae_choice if vae_choice in EXTRA_VAES else ORIGINAL
            original_img, diff = None, None
            if vae == ORIGINAL:
                with timing.observe(pipe):
                    img = pipe(**kwargs).images[0]
            else:  # one denoising run; both VAEs decode the same latents, so any difference comes from the VAE alone
                with capture_decode(pipe.vae) as cap, timing.observe(pipe):
                    original_img = pipe(**kwargs).images[0]
                live_console.log("Decoding with alternate VAE")
                progress(1, desc=f"Decoding with VAE {vae}...")
                with timing.stage("Alternate VAE load and decode"):
                    img = decode_with(pipe, get_vae(vae), cap.z)
                diff = image_diff(img, original_img)
            timings = timing.finish()
            dt = timings["Generation total"]
        except Exception as exc:
            if lab_gpu.is_oom_error(exc):
                _cleanup_after_oom()
            raise
    stamp = time.strftime("%Y%m%d-%H%M%S")
    item_dir, output_uuid, created_at = consent_output.make_image_output_dir(target or OUT_DIR, "qwen")
    path = item_dir / f"{stamp}-{time.time_ns()}-s{seed}.png"
    img.save(path)
    meta = {
        "model": model,
        "text_encoder": encoder_name,
        "prompt": prompt,
        "negative": negative,
        "seed": seed,
        "steps": steps,
        "cfg": cfg,
        "size": img.size,
        "mode": img.mode,
        "refs": len(images),
        "loras": picks,
        "vae": vae,
        "seconds": round(dt, 1),
        "timings_seconds": timings,
        "runtime": {**runtime, "model_reused": reused, "cpu_offload": OFFLOAD, "dtype": "bfloat16"},
    }
    vae_note = ""
    extra_files: tuple[str, ...] = ()
    if original_img is not None:
        original_path = path.with_name(f"{path.stem}-original-vae.png")
        original_img.save(original_path)
        meta.update(vae_diff_vs_original=diff, original_vae_image=original_path.name)
        vae_note = "\n" + diff_note(vae, diff) + f"\noriginal VAE image: {original_path}"
        extra_files = (original_path.name,)
    md_path, _ = consent_output.write_image_sidecars(
        path,
        output_uuid=output_uuid,
        created_at=created_at,
        tool="Qwen-Image 2.1",
        metadata=meta,
        extra_files=extra_files,
    )
    if photo_history.enabled():
        inputs = list(refs or []) + [item for item in (second, mask) if item is not None]
        files = {"result.png": path}
        if original_img is not None:
            files["original-vae.png"] = original_path
        painted = lora_inputs.painted_mask(editor)
        if painted is not None:
            files["painted-mask.png"] = painted
        settings = {k: v for k, v in meta.items()
                    if k not in ("seconds", "timings_seconds", "runtime", "original_vae_image")}
        settings.update(adapter=mode, borders=[left, top, right, bottom], references=len(refs or []),
                        separate_mask=mask is not None, second_reference=second is not None)
        photo_history.record("qwen", inputs, files, settings)
    model_note = f"{model} | {steps} steps | " if MODEL_VARIANTS else ""
    te_note = f"TE: {encoder_name} | " if encoder_name != STOCK_ENCODER else ""
    status = (f"{model_note}{te_note}seed {seed} | {img.size[0]}x{img.size[1]} {img.mode} | {dt:.1f}s | {lora_note}{vae_note}"
              f"\nsaved: {path} (sidecar: {md_path.name})")
    status += "\n" + " | ".join(f"{name} {value:.2f}s" for name, value in timings.items() if name != "Generation total")
    if target is not None:
        return (str(path) if path.is_relative_to(Path.cwd()) else save_png(img, "qwen_")), status
    return img, status


def qwen_batch(count, folder, prompt, negative, refs, width, height, steps, cfg, seed, lora_state, vae_choice,
               model_choice, second, mask, left, top, right, bottom, editor, text_encoder=STOCK_ENCODER,
               progress=gr.Progress()):  # noqa: B008
    if (width == 0) != (height == 0) or (not width and not refs):
        raise gr.Error("Enter both dimensions, or set both to zero with a reference image.")
    if width % 32 or height % 32:
        raise gr.Error("Width and height must be multiples of 32.")
    target = gen.output_dir(OUT_DIR, folder)
    results = []
    for index, current in enumerate(gen.seeds(count, seed, seed < 0, 2**31 - 1), 1):
        live_console.log(f"Image {index}/{count} · seed {current}")

        def image_progress(fraction, desc, position=index):
            progress((position - 1 + fraction) / count, desc=f"Image {position}/{count} · {desc}")

        path, status = generate(prompt, negative, refs, width, height, steps, cfg, current,
                                lora_state, vae_choice, model_choice, second, mask, left, top, right, bottom,
                                editor, text_encoder, progress=image_progress, target=target)
        results.append((path, f"Seed {current}"))
        yield path, f"{index}/{count} · {status}", gr.update(value=list(results), visible=count > 1)


def qwen_batch_with_selection(
    selection_state,
    count,
    folder,
    prompt,
    negative,
    refs,
    width,
    height,
    steps,
    cfg,
    seed,
    lora_state,
    vae_choice,
    model_choice,
    second,
    mask,
    left,
    top,
    right,
    bottom,
    editor,
    text_encoder=STOCK_ENCODER,
    progress=gr.Progress(),  # noqa: B008
):
    key = gen.session_key("qwen")
    state = gen.atomic_reset_batch(key, selection_state)
    for path, status, gallery_update in qwen_batch(
        count,
        folder,
        prompt,
        negative,
        refs,
        width,
        height,
        steps,
        cfg,
        seed,
        lora_state,
        vae_choice,
        model_choice,
        second,
        mask,
        left,
        top,
        right,
        bottom,
        editor,
        text_encoder,
        progress=progress,
    ):
        rows = gallery_update.get("value") if isinstance(gallery_update, dict) else None
        caption = rows[-1][1] if rows else None
        current_seed = gen.seed_from_caption(caption, fallback=seed)
        state, active_img, summary = gen.atomic_record_stream_item(
            key, state, path, current_seed
        )
        gallery_rows = gen.gallery_items(state)
        override = yield (
            active_img,
            status,
            gr.update(value=gallery_rows, visible=count > 1 or len(gallery_rows) > 1),
            state,
            summary,
        )
        if isinstance(override, dict):
            state = gen.atomic_session_update(
                key, override, lambda current: (current,)
            )[0]


# ---- the tool tabs ----
# Each module in tabs/ is one tab (contract: tabs/README.md), placed in a group (an outer tab; tabs/layout.py). A
# module that cannot be imported is left out, with the reason in the log, so one broken tool does not take the app
# down.
GROUPS = [
    ("g-make", "Generate", ["tabs.workbench", "tabs.ideogram", "tabs.patient_workflow"]),   # the Qwen-Image tab comes first (built in build())
    ("g-find", "Detect & segment", ["tabs.yolo26", "tabs.sam3_ultra", "tabs.sam3_concept", "tabs.sam3_multiclass",
                                    "tabs.relate_anything"]),
    ("g-sort", "Sort & check", ["tabs.dino_similarity", "tabs.dino_fewshot", "tabs.photo_cull", "tabs.face_age",
                                "tabs.nsfw_check"]),
    ("g-data", "Dataset & train", ["tabs.dataset", "tabs.yolo_train"]),
]
TOOL_MODULES = [name for _, _, names in GROUPS for name in names]
TOOL_GROUPS = layout.load(GROUPS)
TOOLS = layout.tools(TOOL_GROUPS)
QWEN_TAB = ("qwen", "Qwen-Image 2.1")
QWEN_DETAILS = """
Text-to-image, or add reference images (up to 10) to edit them. **The model loads on the first generation** (a couple of
minutes) and frees Ideogram if it was loaded; each model switch reloads. LoRAs found on Drive are listed below; turn one
on and set its strength. Each image is saved with a .json record of its settings (the status box shows where).
"""


def send_targets(exclude: str = "") -> list[tuple[str, str]]:
    """The tabs that take one image, as (tab_id, label), for a "Send this image to" row."""
    targets = [QWEN_TAB] if exclude != QWEN_TAB[0] else []
    return targets + layout.senders(TOOL_GROUPS, exclude=(exclude,))


def _sender(lay: layout.Layout, tab_id: str, as_list: bool, source_scope: str | None = None):
    def send(image, sel_state=None):
        effective = (
            gen.latest_session_selection(gen.session_key(source_scope), sel_state)
            if source_scope and isinstance(sel_state, dict)
            else sel_state
        )
        chosen = gen.resolve_selected_image(effective, fallback=image)
        return ([chosen] if as_list else chosen), *lay.select(tab_id)
    return send


def _tool_kwargs(tool) -> dict:
    """Extra build() arguments: tabs that include their own "Send this image to" row."""
    return {"send_to": send_targets(exclude=tool.TAB_ID)} if tool.TAB_ID in ("ideogram", "workbench") else {}


def build():
    with gr.Blocks(fill_width=True, title=f"{ui.BRAND}: Qwen-Image 2.1 and vision tools") as demo:
        ui.brand_bar()
        try:
            from tabs import staff_guide

            staff_guide.render_as_is_banner()
        except ImportError as exc:
            print(f"[tabs] tabs.staff_guide left out: {exc!r}", flush=True)
        if photo_history.enabled():
            ui.note("Drive history on · Uploads, settings and image results are kept in ComfyUI/Photos. "
                    "Clearing a field keeps its Drive copy.")
        scan_note = live_console.panel(demo, MODEL_DIR, lora_summary())

        def qwen_tab() -> dict:
            """The Qwen-Image tab (built inside its gr.Tab). Returns its image input, result and send buttons."""
            ui.tool_header("Qwen-Image 2.1", "Text-to-image, or add reference images to edit; LoRAs from Drive.",
                           chips=["Apache-2.0", "loads on first use"], details=QWEN_DETAILS)
            with gr.Row():
                with gr.Column(scale=1):
                    folder = gen.destination()
                    prompt = gr.Textbox(label="Prompt", lines=4)
                    go, settings, count = ui.generation_row("qwen")
                    with gr.Group(visible=False, elem_id="qwen-settings") as panel:
                        width, height = gen.size_controls(2048, reference=True)
                        with gr.Row():
                            steps = gen.number("Steps", 40, 1, 60, info="A model schedule takes precedence.")
                            seed = gen.number("Seed (-1 = random)", -1, -1, 2**31 - 1)
                        cfg, negative = ui.guidance_inputs()
                    ui.bind_settings(panel, settings)
                    refs, active_note, second, masking, padding, borders, mask, editor = lora_inputs.controls()
                    recipe_note = ui.note(lora_inputs.recipe_summary(""))
                    open_wb_btn = gr.Button("Open in Prep & Mask →", size="sm", variant="secondary")
                    encoder_pick = gr.Dropdown(text_encoder_choices(), value=STOCK_ENCODER,
                                               label="Text encoder (swaps Qwen3-VL-8B weights in place)",
                                               elem_id="qwen-text-encoder")
                    encoder_note = ui.note(text_encoder_note(STOCK_ENCODER))
                    encoder_pick.change(text_encoder_note, encoder_pick, encoder_note,
                                        show_progress="hidden", api_visibility="private")
                    model_pick = gr.Radio(model_choices(), value=STANDARD, visible=len(MODEL_VARIANTS) > 0,
                                          label="Model (a variant with a saved schedule, for example 8 steps, runs that "
                                                "schedule, so the Steps setting is not used; switching the model reloads "
                                                "it: a couple of minutes)")
                    vae_pick = gr.Radio(vae_choices(), value=ORIGINAL, visible=len(EXTRA_VAES) > 0,
                                        label="VAE (another VAE decodes the same latents as the original; "
                                              "the status line shows how much the two images differ)")
                with gr.Column(scale=1):
                    picks_state = gr.State({})

                    def choices():
                        return [(f"{repo} · {name}" if repo else name, name) for name, repo in catalog().items()]

                    picker = gr.Dropdown(choices=choices(), value=[], multiselect=True, interactive=True,
                                         label="LoRAs · search by task or name", elem_id="qwen-loras")
                    with gr.Row():
                        rescan_btn = gr.Button("Rescan LoRAs", size="sm", scale=1)

                    def choose(names, picks):
                        return {n: (picks or {}).get(n, [True, 1.0]) for n in names or [] if n in LORAS}

                    def update_inputs(picks):
                        return lora_inputs.updates(selected_picks(picks or {}, LORAS), LORAS)

                    def _clear_stale_lora_inputs(picks):
                        mode = lora_inputs.profile(selected_picks(picks or {}, LORAS), LORAS)
                        needs_second = mode != "" and lora_inputs.ROLES.get(mode, ("", "", ""))[1] != ""
                        needs_mask = mode in ("selective", "remove")
                        return (
                            gr.update() if needs_second else None,
                            gr.update() if needs_mask else None,
                            gr.update() if needs_mask else None,
                        )

                    def _has_input(val):
                        return val is not None and (not isinstance(val, (list, tuple)) or len(val) > 0)

                    def _has_painted_mask(editor_val):
                        if not isinstance(editor_val, dict):
                            return False
                        layers = editor_val.get("layers")
                        if not isinstance(layers, (list, tuple)):
                            return False
                        pil_layers = [
                            layer for layer in layers if layer is not None and hasattr(layer, "getbands")
                        ]
                        if not pil_layers:
                            return False
                        return lora_inputs.painted_mask({"layers": pil_layers}) is not None

                    def update_recipe(picks, ref_items, second_ref, mask_img, editor_val):
                        mode = lora_inputs.profile(selected_picks(picks or {}, LORAS), LORAS)
                        has_mask = _has_input(mask_img) or _has_painted_mask(editor_val)
                        return lora_inputs.recipe_summary(
                            mode,
                            ref_count=len(ref_items or []),
                            has_second=_has_input(second_ref),
                            has_mask=has_mask,
                        )

                    def set_weight(picks, strength, name):
                        picks = dict(picks or {})
                        if name in picks and strength is not None:
                            picks[name] = [True, float(strength)]
                        return picks

                    picker.change(choose, [picker, picks_state], picks_state, show_progress="hidden",
                                  concurrency_id="lora-picks", concurrency_limit=1)
                    picks_state.change(update_inputs, picks_state, [refs, active_note, second, masking, padding],
                                       show_progress="hidden", api_visibility="private")
                    picks_state.change(
                        _clear_stale_lora_inputs,
                        picks_state,
                        [second, mask, editor],
                        queue=False,
                        show_progress="hidden",
                        api_visibility="private",
                    )
                    gr.on(
                        [picks_state.change, refs.change, second.change, mask.change, editor.change],
                        update_recipe,
                        [picks_state, refs, second, mask, editor],
                        recipe_note,
                        queue=False,
                        show_progress="hidden",
                        api_visibility="private",
                    )

                    @gr.render(inputs=[picker, picks_state], triggers=[demo.load, picker.change])
                    def lora_rows(names, picks):
                        for name in names or []:
                            strength = (picks or {}).get(name, [True, 1.0])[1]
                            weight = gr.Number(strength, minimum=-2, maximum=2, step=0.05, precision=2,
                                               label=f"Strength · {name}", elem_classes=["lora-weight"],
                                               interactive=True, key=("weight", name))
                            weight.input(lambda state, value, n=name: set_weight(state, value, n),
                                         [picks_state, weight], picks_state, show_progress="hidden",
                                         trigger_mode="always_last", concurrency_id="lora-picks", concurrency_limit=1)

                    def do_rescan(picks):
                        cat = rescan()
                        kept = [n for n in (picks or {}) if n in cat]
                        return gr.update(choices=choices(), value=kept), lora_summary()

                    rescan_btn.click(do_rescan, [picks_state], [picker, scan_note])
                    selection_state = gr.State(gen.new_selection_state())
                    out = gr.Image(label="Result (RGBA keeps transparency)", format="png", type="filepath" if photo_history.enabled() else "pil", image_mode=None, interactive=False, buttons=["download", "fullscreen"])
                    with gr.Row():
                        selection_note = gr.Markdown(gen.selection_summary(gen.new_selection_state()))
                        clear_sel_btn = gr.Button("Clear selection", size="sm", variant="secondary")
                    batch_gallery = gen.gallery()
                    status = gr.Textbox(label="Status", lines=5, interactive=False, elem_classes=["sl-statusbox"])
                    qwen_send = ui.send_row(send_targets(exclude=QWEN_TAB[0]))

            def _select_qwen(sel_state, evt: gr.SelectData):
                return gen.atomic_select_item(gen.session_key("qwen"), sel_state, evt.index)

            def _clear_qwen(sel_state):
                return gen.atomic_clear_selection(gen.session_key("qwen"), sel_state)

            batch_gallery.select(
                _select_qwen,
                [selection_state],
                [selection_state, out, selection_note],
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
            clear_sel_btn.click(
                _clear_qwen,
                [selection_state],
                [selection_state, out, selection_note],
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
            generation = go.click(
                qwen_batch_with_selection,
                [selection_state, count, folder, prompt, negative, refs, width, height, steps, cfg, seed, picks_state, vae_pick, model_pick,
                 second, mask, *borders, editor, encoder_pick],
                [out, status, batch_gallery, selection_state, selection_note],
            )
            generation.success(lora_summary, outputs=scan_note, show_progress="hidden", api_visibility="private")
            return {
                "image_in": refs,
                "image_out": out,
                "second_in": second,
                "mask_in": mask,
                "width_in": width,
                "height_in": height,
                "open_wb_btn": open_wb_btn,
                "send": qwen_send,
                "selection": selection_state,
            }

        try:
            from tabs import photo_tray

            tray = photo_tray.build_tray(send_targets())
        except ImportError as exc:
            print(f"[tabs] tabs.photo_tray left out: {exc!r}", flush=True)
            photo_tray = None
            tray = None

        first_tool = len(demo.fns)
        lay = layout.build(TOOL_GROUPS, inline={"g-make": [(*QWEN_TAB, qwen_tab)]}, build_kwargs=_tool_kwargs)
        tool_events = list(demo.fns.values())[first_tool:]
        photo_events.bind(tool_events)
        for event in tool_events:
            if event.fn and any(trigger == "click" for _, trigger in event.targets):
                if getattr(event, "api_visibility", None) == "private":
                    continue
                label = event.fn.__name__.strip("_").replace("_", " ")
                if event.fn.__name__ in (
                    "do_rescan",
                    "toggle_settings",
                    "reset_number",
                    "dimensions",
                    "clear_selection",
                    "_clear_qwen",
                    "_clear_ideogram",
                ):
                    continue
                event.fn = live_console.watch(
                    event.fn,
                    "Qwen-Image" if event.fn in (qwen_batch, qwen_batch_with_selection) else label,
                )
        list_input = {QWEN_TAB[0]: True, **{t.TAB_ID: getattr(t, "LIST_INPUT", False) for t in TOOLS}}
        _route_kw = {"queue": False, "show_progress": "hidden", "api_visibility": "private"}
        qwen_part = lay.parts.get(QWEN_TAB[0]) or {}
        wb_part = lay.parts.get("workbench") or {}
        ideo_part = lay.parts.get("ideogram") or {}
        pw_part = lay.parts.get("patient_workflow") or {}

        # Qwen -> Workbench ("Open in Prep & Mask →")
        if qwen_part.get("open_wb_btn") is not None and wb_part.get("image_in") is not None:
            def _open_qwen_ref_in_wb(ref_items):
                items = ref_items if isinstance(ref_items, list) else ([ref_items] if ref_items else [])
                chosen = path_of(items[0]) if items else None
                if not chosen:
                    raise gr.Error("Add a reference image first.")
                return chosen, *lay.select("workbench")

            qwen_part["open_wb_btn"].click(
                _open_qwen_ref_in_wb,
                inputs=[qwen_part["image_in"]],
                outputs=[wb_part["image_in"], *lay.tabs_for("workbench")],
                **_route_kw,
            )

        # Batch photo prep -> Workbench ("Open first flagged item in Prep & Mask →")
        if (
            pw_part.get("open_wb_btn") is not None
            and pw_part.get("run_state") is not None
            and wb_part.get("image_in") is not None
        ):
            def _open_patient_flagged_in_wb(run_state):
                items = run_state.get("items") if isinstance(run_state, dict) else None
                if not isinstance(items, list) or not items:
                    raise gr.Error("Run a batch pass first before opening an item in Prep & Mask.")
                flagged = next(
                    (
                        item
                        for item in items
                        if isinstance(item, dict)
                        and item.get("status") == "review_required"
                        and path_of(item.get("source_path"))
                    ),
                    None,
                )
                target = flagged or next(
                    (
                        item
                        for item in items
                        if isinstance(item, dict) and path_of(item.get("source_path"))
                    ),
                    None,
                )
                chosen = path_of(target.get("source_path")) if isinstance(target, dict) else None
                if not chosen:
                    raise gr.Error("Run a batch pass first before opening an item in Prep & Mask.")
                return chosen, *lay.select("workbench")

            pw_part["open_wb_btn"].click(
                _open_patient_flagged_in_wb,
                inputs=[pw_part["run_state"]],
                outputs=[wb_part["image_in"], *lay.tabs_for("workbench")],
                **_route_kw,
            )

        # Photo Tray -> tabs
        if tray and photo_tray is not None:
            def _tray_selected_path():
                asset = photo_tray.selected_asset(None)
                chosen = asset.get("path") if isinstance(asset, dict) else None
                if not chosen:
                    raise gr.Error("Select an image in the Photo Tray first.")
                return chosen

            if tray.get("open_wb_btn") is not None and wb_part.get("image_in") is not None:
                tray["open_wb_btn"].click(
                    lambda: (_tray_selected_path(), *lay.select("workbench")),
                    outputs=[wb_part["image_in"], *lay.tabs_for("workbench")],
                    **_route_kw,
                )
            if tray.get("send_qwen_scene_btn") is not None and qwen_part.get("image_in") is not None:
                tray["send_qwen_scene_btn"].click(
                    lambda: ([_tray_selected_path()], *lay.select(QWEN_TAB[0])),
                    outputs=[qwen_part["image_in"], *lay.tabs_for(QWEN_TAB[0])],
                    **_route_kw,
                )
            if tray.get("send_qwen_second_btn") is not None and qwen_part.get("second_in") is not None:
                tray["send_qwen_second_btn"].click(
                    lambda: (_tray_selected_path(), *lay.select(QWEN_TAB[0])),
                    outputs=[qwen_part["second_in"], *lay.tabs_for(QWEN_TAB[0])],
                    **_route_kw,
                )
            if tray.get("send_ideogram_btn") is not None and ideo_part.get("image_in") is not None:
                tray["send_ideogram_btn"].click(
                    lambda: ([_tray_selected_path()], *lay.select("ideogram")),
                    outputs=[ideo_part["image_in"], *lay.tabs_for("ideogram")],
                    **_route_kw,
                )
            tray_target_ids = [
                tid for tid, _ in send_targets() if lay.parts.get(tid, {}).get("image_in") is not None
            ]
            if (
                tray.get("send_target_btn") is not None
                and tray.get("target_dd") is not None
                and tray_target_ids
            ):
                inner_groups = list(lay.inner.items())

                def _send_tray_target(target_id):
                    if not target_id or target_id not in tray_target_ids:
                        raise gr.Error("Choose a destination tool first.")
                    chosen = _tray_selected_path()
                    value = [chosen] if list_input.get(target_id, False) else chosen
                    comp_updates = [value if tid == target_id else gr.update() for tid in tray_target_ids]
                    group_id = lay.group_of[target_id]
                    inner_updates = [
                        gr.Tabs(selected=target_id) if gid == group_id else gr.update()
                        for gid, _ in inner_groups
                    ]
                    return [*comp_updates, gr.Tabs(selected=group_id), *inner_updates]

                tray["send_target_btn"].click(
                    _send_tray_target,
                    inputs=[tray["target_dd"]],
                    outputs=[
                        *[lay.parts[tid]["image_in"] for tid in tray_target_ids],
                        lay.outer,
                        *[comp for _, comp in inner_groups],
                    ],
                    **_route_kw,
                )

        # Workbench action buttons -> Qwen / Ideogram / Photo Tray
        wb_actions = wb_part.get("wb_actions") or {}
        if wb_actions:
            wb_img_out = wb_part.get("image_out")
            wb_mask_out = wb_part.get("mask_out")
            wb_state = wb_part.get("wb_state")

            def _wb_prepared(img_val, state_val=None):
                chosen = path_of(img_val)
                if not chosen and isinstance(state_val, dict):
                    chosen = state_val.get("prepared") or state_val.get("source")
                if not chosen:
                    raise gr.Error("Prepare an image in Prep & Mask first.")
                return chosen

            def _wb_mask(mask_val, state_val=None):
                chosen = path_of(mask_val)
                if not chosen and isinstance(state_val, dict):
                    chosen = state_val.get("mask")
                return chosen or None

            wb_img_inputs = [wb_img_out, wb_state] if wb_state is not None else [wb_img_out]

            if (
                wb_actions.get("send_qwen_scene_mask") is not None
                and wb_img_out is not None
                and qwen_part.get("image_in") is not None
                and qwen_part.get("mask_in") is not None
            ):
                auto_match_cb = wb_actions.get("auto_match_qwen_size")
                qwen_w = qwen_part.get("width_in")
                qwen_h = qwen_part.get("height_in")
                use_auto_size = (
                    auto_match_cb is not None
                    and qwen_w is not None
                    and qwen_h is not None
                )
                sm_inputs = [wb_img_out]
                if wb_mask_out is not None:
                    sm_inputs.append(wb_mask_out)
                if wb_state is not None:
                    sm_inputs.append(wb_state)
                if use_auto_size:
                    sm_inputs.append(auto_match_cb)
                sm_outputs = [qwen_part["image_in"], qwen_part["mask_in"]]
                if use_auto_size:
                    sm_outputs.extend([qwen_w, qwen_h])
                sm_outputs.extend(lay.tabs_for(QWEN_TAB[0]))

                def _wb_to_qwen_scene_mask(*vals):
                    idx = 0
                    img_val = vals[idx]
                    idx += 1
                    mask_val = None
                    if wb_mask_out is not None:
                        mask_val = vals[idx]
                        idx += 1
                    state_val = None
                    if wb_state is not None:
                        state_val = vals[idx]
                        idx += 1
                    match_size = bool(vals[idx]) if use_auto_size else False
                    prepared = _wb_prepared(img_val, state_val)
                    mask_path = _wb_mask(mask_val, state_val)
                    size_updates = (
                        ((0, 0) if match_size else (gr.update(), gr.update()))
                        if use_auto_size
                        else ()
                    )
                    return (
                        [prepared],
                        (mask_path if mask_path is not None else gr.update()),
                        *size_updates,
                        *lay.select(QWEN_TAB[0]),
                    )

                wb_actions["send_qwen_scene_mask"].click(
                    _wb_to_qwen_scene_mask,
                    inputs=sm_inputs,
                    outputs=sm_outputs,
                    **_route_kw,
                )

            if (
                wb_actions.get("send_qwen_second") is not None
                and wb_img_out is not None
                and qwen_part.get("second_in") is not None
            ):
                def _wb_to_qwen_second(*vals):
                    img_val = vals[0]
                    state_val = vals[1] if wb_state is not None else None
                    return _wb_prepared(img_val, state_val), *lay.select(QWEN_TAB[0])

                wb_actions["send_qwen_second"].click(
                    _wb_to_qwen_second,
                    inputs=wb_img_inputs,
                    outputs=[qwen_part["second_in"], *lay.tabs_for(QWEN_TAB[0])],
                    **_route_kw,
                )

            if (
                wb_actions.get("send_ideogram_base") is not None
                and wb_img_out is not None
                and ideo_part.get("image_in") is not None
            ):
                def _wb_to_ideogram_base(*vals):
                    img_val = vals[0]
                    state_val = vals[1] if wb_state is not None else None
                    return [_wb_prepared(img_val, state_val)], *lay.select("ideogram")

                wb_actions["send_ideogram_base"].click(
                    _wb_to_ideogram_base,
                    inputs=wb_img_inputs,
                    outputs=[ideo_part["image_in"], *lay.tabs_for("ideogram")],
                    **_route_kw,
                )

            if (
                wb_actions.get("add_ideogram_ref") is not None
                and wb_img_out is not None
                and ideo_part.get("image_in") is not None
            ):
                ideo_tool = next((t for t in TOOLS if t.TAB_ID == "ideogram"), None)
                max_refs = int(getattr(ideo_tool, "MAX_REFS", 6))

                def _wb_add_ideogram_ref(*vals):
                    img_val = vals[0]
                    current_refs = vals[-1]
                    state_val = vals[1] if wb_state is not None else None
                    prepared = _wb_prepared(img_val, state_val)
                    existing = [path_of(item) for item in (current_refs or []) if path_of(item)]
                    if len(existing) >= max_refs:
                        raise gr.Error(f"Ideogram accepts at most {max_refs} reference images.")
                    return [*existing, prepared], *lay.select("ideogram")

                wb_actions["add_ideogram_ref"].click(
                    _wb_add_ideogram_ref,
                    inputs=[*wb_img_inputs, ideo_part["image_in"]],
                    outputs=[ideo_part["image_in"], *lay.tabs_for("ideogram")],
                    **_route_kw,
                )

            if (
                wb_actions.get("save_tray") is not None
                and wb_img_out is not None
                and tray
                and photo_tray is not None
            ):
                save_inputs = [wb_img_out]
                if wb_mask_out is not None:
                    save_inputs.append(wb_mask_out)
                if wb_state is not None:
                    save_inputs.append(wb_state)

                def _wb_save_to_tray(*vals):
                    img_val = vals[0]
                    mask_val = vals[1] if wb_mask_out is not None else None
                    state_val = vals[-1] if wb_state is not None else None
                    prepared = _wb_prepared(img_val, state_val)
                    mask_path = _wb_mask(mask_val, state_val)
                    if mask_path is not None:
                        photo_tray.ingest_files(None, [mask_path], kind="mask")
                    photo_tray.ingest_files(None, [prepared], kind="crop")
                    return photo_tray.snapshot(None)

                wb_actions["save_tray"].click(
                    _wb_save_to_tray,
                    inputs=save_inputs,
                    outputs=[tray["gallery"], tray["status"]],
                    **_route_kw,
                )

        # "Send this image to": every button goes to the image input of its tab, then opens that tab (and its group)
        for source_tab_id, part in lay.parts.items():
            source = part.get("image_out")
            sel = part.get("selection")
            for tab_id, btn in (part.get("send") or {}).items():
                target = lay.parts.get(tab_id, {}).get("image_in")
                if source is not None and target is not None:
                    inputs = [source, sel] if sel is not None else source
                    scope = source_tab_id if sel is not None else None
                    btn.click(
                        _sender(lay, tab_id, list_input[tab_id], source_scope=scope),
                        inputs,
                        [target, *lay.tabs_for(tab_id)],
                        api_visibility="private",
                    )
    return demo


def launch_options() -> dict:
    """The arguments for launch(). A gradio.live link (QWEN_SHARE=1: the notebook's ACCESS = 'https') can be reached from
    the internet, so it needs QWEN_APP_PASSWORD. The app then asks for QWEN_APP_USER (default qwen) and that password."""
    share = os.environ.get("QWEN_SHARE", "0") == "1"
    password = os.environ.get("QWEN_APP_PASSWORD", "")
    if share and not password:
        raise SystemExit("QWEN_SHARE=1 needs QWEN_APP_PASSWORD: a gradio.live link can be reached from the internet, "
                         "so the app must ask for a password.")
    opts = {"server_name": os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
            "server_port": int(os.environ.get("GRADIO_SERVER_PORT", "7860")), "share": share}
    if password:
        opts["auth"] = (os.environ.get("QWEN_APP_USER") or "qwen", password)
        opts["auth_message"] = "The user name and password are next to the link in step 9 of the notebook."
    return opts


if __name__ == "__main__":
    build().queue(max_size=8).launch(theme=ui.THEME, css=ui.CSS,
        head_paths=Path(__file__).parent / "tabs" / "run_history.html", **launch_options())
