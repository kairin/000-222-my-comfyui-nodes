"""Gradio UI for Qwen-Image-2.1: text-to-image, editing (up to 10 refs), LoRAs, and an optional VAE comparison.

Run:  uv run python app.py            (http://127.0.0.1:7860)
Env:  QWEN_MODEL_DIR, QWEN_LORA_GLOBS, QWEN_OFFLOAD, QWEN_SHARE, GRADIO_SERVER_PORT, GRADIO_SERVER_NAME,
      QWEN_OUTPUT_DIR  (where each image and its .json record are saved; default: outputs/ next to this file)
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
import torch
from PIL import Image

import qwen_lora
import ui_style as ui
from tabs import gpu as lab_gpu
from tabs import layout

_local = os.path.expanduser("~/Apps/Qwen-Image-2.1")
# Local clone if present, else the Hugging Face repo id (e.g. on Colab).
MODEL_DIR = os.path.expanduser(
    os.environ.get("QWEN_MODEL_DIR") or (_local if os.path.isdir(_local) else "Qwen/Qwen-Image-2.1")
)
OFFLOAD = os.environ.get("QWEN_OFFLOAD", "0") == "1"  # low-VRAM GPUs: slower, ~12 GB+
OUT_DIR = Path(os.environ.get("QWEN_OUTPUT_DIR") or Path(__file__).parent / "outputs")   # the notebook: MyDrive/qwen-models/outputs
OUT_DIR.mkdir(parents=True, exist_ok=True)
WARN_ACTIVE = 4  # stacking more LoRAs than this often degrades the image

_lock = lab_gpu.HEAVY_LOCK  # one generation at a time (shared with Ideogram); the pipeline is not thread-safe
HEAVY_NAME = "Qwen-Image"
_pipe = None
_loaded: dict[str, dict] = {}  # adapter name -> load report
_tkeys: set[str] | None = None
LORAS = qwen_lora.discover()

ORIGINAL = "original"
# Extra VAEs to compare with the original, e.g. the community bf16 VAE after model_list.convert_single_file_vaes.
EXTRA_VAES: dict[str, str] = json.loads(os.environ.get("QWEN_EXTRA_VAES") or "{}")
_vaes: dict = {}  # label -> loaded extra VAE

STANDARD = "Standard model"   # the same label as model_list.STANDARD_LABEL
# Model variants next to the standard model: the [label] sections of the model list, after model_list.assemble_variant.
MODEL_VARIANTS: dict[str, str] = json.loads(os.environ.get("QWEN_MODEL_VARIANTS") or "{}")
_pipe_model: str | None = None  # the model whose pipeline is loaded


def catalog() -> dict[str, str]:
    """name -> repo for every LoRA found right now (the app shows one row per entry)."""
    return {n: i.repo for n, i in LORAS.items()}


def rescan() -> dict[str, str]:
    """Look for LoRAs again (Drive, manifest) without restarting the app."""
    global LORAS
    LORAS = qwen_lora.discover()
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
        pipe.to("cuda")
    return pipe


def unload_pipe() -> None:
    """Free the loaded pipeline and its LoRAs (they load again into the next pipeline when used)."""
    global _pipe, _tkeys, _pipe_model
    import gc

    if _pipe is not None and hasattr(_pipe, "remove_all_hooks"):
        _pipe.remove_all_hooks()  # the CPU-offload hooks keep references to the modules
    _pipe = _tkeys = _pipe_model = None
    _loaded.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
        pipe = _load(model_dir(model))
        _tkeys = set(pipe.transformer.state_dict().keys())
        _pipe, _pipe_model = pipe, model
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
    if name not in _loaded:
        sd, report = qwen_lora.load_converted(LORAS[name].path, _tkeys)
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
             model_choice=STANDARD, progress=gr.Progress()):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a prompt.")
    picks = selected_picks(lora_state or {}, LORAS)
    seed = int(seed)
    if seed < 0:
        seed = random.randrange(2**31)
    images = [Image.open(p[0] if isinstance(p, (tuple, list)) else p).convert("RGB")
              for p in (refs or [])]
    if len(images) > 10:
        raise gr.Error("At most 10 reference images.")
    with _lock:
        t0 = time.time()
        model = model_choice if model_choice in MODEL_VARIANTS else STANDARD
        progress(0, desc=f"Loading {model} (the first run, and each model switch, take a couple of minutes)...")
        pipe = get_pipe(model)
        lora_note = apply_loras(pipe, picks)
        steps = denoise_steps(pipe, steps)

        def on_step(_p, i, _t, kw):
            progress((i + 1) / steps, desc=f"Step {i + 1}/{steps}")
            return kw

        kwargs = dict(
            prompt=prompt, num_inference_steps=steps, true_cfg_scale=float(cfg),
            generator=torch.Generator("cuda").manual_seed(seed),
            callback_on_step_end=on_step,
        )
        if negative and negative.strip() and float(cfg) > 1:
            kwargs["negative_prompt"] = negative
        if images:
            kwargs["image"] = images if len(images) > 1 else images[0]
            if int(width) > 0 and int(height) > 0:
                kwargs["width"], kwargs["height"] = int(width), int(height)
        else:
            kwargs["width"], kwargs["height"] = int(width), int(height)
        vae = vae_choice if vae_choice in EXTRA_VAES else ORIGINAL
        original_img, diff = None, None
        if vae == ORIGINAL:
            img = pipe(**kwargs).images[0]
        else:  # one denoising run; both VAEs decode the same latents, so any difference comes from the VAE alone
            with capture_decode(pipe.vae) as cap:
                original_img = pipe(**kwargs).images[0]
            progress(1, desc=f"Decoding with VAE {vae}...")
            img = decode_with(pipe, get_vae(vae), cap.z)
            diff = image_diff(img, original_img)
        dt = time.time() - t0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = OUT_DIR / f"{stamp}-s{seed}.png"
    img.save(path)
    meta = dict(model=model, prompt=prompt, negative=negative, seed=seed, steps=steps, cfg=cfg,
                size=img.size, mode=img.mode, refs=len(images),
                loras=picks, vae=vae, seconds=round(dt, 1))
    vae_note = ""
    if original_img is not None:
        original_path = path.with_name(f"{path.stem}-original-vae.png")
        original_img.save(original_path)
        meta.update(vae_diff_vs_original=diff, original_vae_image=original_path.name)
        vae_note = "\n" + diff_note(vae, diff) + f"\noriginal VAE image: {original_path}"
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    model_note = f"{model} | {steps} steps | " if MODEL_VARIANTS else ""
    status = (f"{model_note}seed {seed} | {img.size[0]}x{img.size[1]} {img.mode} | {dt:.1f}s | {lora_note}{vae_note}"
              f"\nsaved: {path}")
    return img, status


# ---- the tool tabs ----
# Each module in tabs/ is one tab (contract: tabs/README.md), placed in a group (an outer tab; tabs/layout.py). A
# module that cannot be imported is left out, with the reason in the log, so one broken tool does not take the app
# down.
GROUPS = [
    ("g-make", "Generate", ["tabs.ideogram"]),   # the Qwen-Image tab comes first (built in build())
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


def _sender(lay: layout.Layout, tab_id: str, as_list: bool):
    def send(image):
        if image is None or image == []:
            raise gr.Error("Make an image first.")
        return ([image] if as_list else image), *lay.select(tab_id)
    return send


def _tool_kwargs(tool) -> dict:
    """Extra build() arguments: the Ideogram tab gets its own "Send this image to" row."""
    return {"send_to": send_targets(exclude=tool.TAB_ID)} if tool.TAB_ID == "ideogram" else {}


def build():
    with gr.Blocks(title=f"{ui.BRAND}: Qwen-Image 2.1 and vision tools") as demo:
        ui.brand_bar()

        def qwen_tab() -> dict:
            """The Qwen-Image tab (built inside its gr.Tab). Returns its image input, result and send buttons."""
            ui.tool_header("Qwen-Image 2.1", "Text-to-image, or add reference images to edit; LoRAs from Drive.",
                           chips=["Apache-2.0", "loads on first use"], details=QWEN_DETAILS)
            with gr.Row():
                with gr.Column(scale=1):
                    prompt = gr.Textbox(label="Prompt", lines=4)
                    refs = gr.Gallery(label="Reference images (optional, up to 10 -> edit mode)",
                                      type="filepath", columns=5, height=180, interactive=True)
                    with gr.Row():
                        width = gr.Slider(0, 2048, 1024, step=16, label="Width (0 = from reference)")
                        height = gr.Slider(0, 2048, 1024, step=16, label="Height (0 = from reference)")
                    with gr.Row():
                        steps = gr.Slider(1, 60, 40, step=1, label="Steps (standard model: 40; 4/8 for few-step LoRAs)")
                        seed = gr.Number(-1, label="Seed (-1 = random)", precision=0)
                    model_pick = gr.Radio(model_choices(), value=STANDARD, visible=len(MODEL_VARIANTS) > 0,
                                          label="Model (a variant with a saved schedule, for example 8 steps, runs that "
                                                "schedule, so the Steps setting is not used; switching the model reloads "
                                                "it: a couple of minutes)")
                    vae_pick = gr.Radio(vae_choices(), value=ORIGINAL, visible=len(EXTRA_VAES) > 0,
                                        label="VAE (another VAE decodes the same latents as the original; "
                                              "the status line shows how much the two images differ)")
                    with gr.Accordion("Guidance (off by default; model is meant to run without CFG)", open=False):
                        cfg = gr.Slider(1.0, 8.0, 1.0, step=0.1, label="true_cfg_scale")
                        negative = gr.Textbox(label="Negative prompt (needs scale > 1)")
                    catalog_state = gr.State(catalog())   # {name: repo}, rebuilt by Rescan
                    picks_state = gr.State({})            # {name: [switched on, strength]}
                    with gr.Accordion("LoRAs (one row per LoRA found)", open=True):
                        with gr.Row():
                            rescan_btn = gr.Button("Rescan LoRAs", size="sm", scale=1)
                            scan_note = gr.Markdown(f"{len(LORAS)} found", container=False)

                        def set_pick(name, picks, on, strength):
                            picks = dict(picks or {})
                            picks[name] = [bool(on), float(strength)]
                            return picks

                        @gr.render(inputs=[catalog_state, picks_state], triggers=[demo.load, catalog_state.change])
                        def lora_rows(cat, picks):
                            if not cat:
                                gr.Markdown("No LoRAs found. Add some with the LoRA downloader, then press Rescan.")
                                return
                            groups: dict[str, list[str]] = {}
                            for name, repo in cat.items():
                                groups.setdefault(repo or "(other)", []).append(name)
                            for repo, names in groups.items():
                                on_now = any((picks or {}).get(n, [False])[0] for n in names)
                                with gr.Accordion(f"{repo} ({len(names)})", open=on_now):
                                    for name in names:
                                        on, strength = (picks or {}).get(name, [False, 1.0])
                                        with gr.Row():
                                            cb = gr.Checkbox(on, label=name, scale=3)
                                            sl = gr.Slider(-2, 2, strength, step=0.05, label="Strength", scale=2)
                                        gr.on([cb.change, sl.change],
                                              lambda picks_, on_, w_, n=name: set_pick(n, picks_, on_, w_),
                                              [picks_state, cb, sl], picks_state, show_progress="hidden")

                        def do_rescan(picks):
                            cat = rescan()
                            kept = {n: v for n, v in (picks or {}).items() if n in cat}   # keep the choices that still exist
                            return cat, kept, f"{len(cat)} found"

                        rescan_btn.click(do_rescan, [picks_state], [catalog_state, picks_state, scan_note])
                    go = gr.Button("Generate", variant="primary", elem_classes=["sl-run"])
                with gr.Column(scale=1):
                    out = gr.Image(label="Result (RGBA keeps transparency)", format="png", type="pil")
                    status = gr.Textbox(label="Status", lines=5, interactive=False, elem_classes=["sl-statusbox"])
                    qwen_send = ui.send_row(send_targets(exclude=QWEN_TAB[0]))
            go.click(generate, [prompt, negative, refs, width, height, steps, cfg, seed, picks_state, vae_pick, model_pick],
                     [out, status])
            return {"image_in": refs, "image_out": out, "send": qwen_send}

        lay = layout.build(TOOL_GROUPS, inline={"g-make": [(*QWEN_TAB, qwen_tab)]}, build_kwargs=_tool_kwargs)
        list_input = {QWEN_TAB[0]: True, **{t.TAB_ID: getattr(t, "LIST_INPUT", False) for t in TOOLS}}
        # "Send this image to": every button goes to the image input of its tab, then opens that tab (and its group)
        for part in lay.parts.values():
            source = part.get("image_out")
            for tab_id, btn in (part.get("send") or {}).items():
                target = lay.parts.get(tab_id, {}).get("image_in")
                if source is not None and target is not None:
                    btn.click(_sender(lay, tab_id, list_input[tab_id]), source, [target, *lay.tabs_for(tab_id)],
                              api_visibility="private")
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
    build().queue(max_size=8).launch(theme=ui.THEME, css=ui.CSS, **launch_options())
