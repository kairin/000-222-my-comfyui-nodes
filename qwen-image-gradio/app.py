"""Gradio UI for Qwen-Image-2.1: text-to-image, editing (up to 10 refs), LoRAs.

Run:  uv run python app.py            (http://127.0.0.1:7860)
Env:  QWEN_MODEL_DIR, QWEN_LORA_GLOBS, QWEN_OFFLOAD, QWEN_SHARE, GRADIO_SERVER_PORT, GRADIO_SERVER_NAME
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

import qwen_lora

_local = os.path.expanduser("~/Apps/Qwen-Image-2.1")
# Local clone if present, else the Hugging Face repo id (e.g. on Colab).
MODEL_DIR = os.path.expanduser(
    os.environ.get("QWEN_MODEL_DIR") or (_local if os.path.isdir(_local) else "Qwen/Qwen-Image-2.1")
)
OFFLOAD = os.environ.get("QWEN_OFFLOAD", "0") == "1"  # low-VRAM GPUs: slower, ~12 GB+
OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)
WARN_ACTIVE = 4  # stacking more LoRAs than this often degrades the image

_lock = threading.Lock()  # one generation at a time; pipeline is not thread-safe
_pipe = None
_loaded: dict[str, dict] = {}  # adapter name -> load report
_tkeys: set[str] | None = None
LORAS = qwen_lora.discover()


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


def get_pipe():
    global _pipe, _tkeys
    if _pipe is None:
        from diffusers import QwenImage21Pipeline

        pipe = QwenImage21Pipeline.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)
        if OFFLOAD:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        _tkeys = set(pipe.transformer.state_dict().keys())
        _pipe = pipe
    return _pipe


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


def generate(prompt, negative, refs, width, height, steps, cfg, seed, lora_state,
             progress=gr.Progress()):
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
        progress(0, desc="Loading model (first run takes a couple of minutes)...")
        pipe = get_pipe()
        lora_note = apply_loras(pipe, picks)
        steps = int(steps)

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
        img = pipe(**kwargs).images[0]
        dt = time.time() - t0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = OUT_DIR / f"{stamp}-s{seed}.png"
    img.save(path)
    meta = dict(prompt=prompt, negative=negative, seed=seed, steps=steps, cfg=cfg,
                size=img.size, mode=img.mode, refs=len(images),
                loras=picks, seconds=round(dt, 1))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    status = f"seed {seed} | {img.size[0]}x{img.size[1]} {img.mode} | {dt:.1f}s | {lora_note}\nsaved: {path}"
    return img, status


def build():
    with gr.Blocks(title="Qwen-Image-2.1") as demo:
        gr.Markdown("# Qwen-Image-2.1\nText-to-image, or add reference images to edit. "
                    "Model loads on the first generation.")
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Prompt", lines=4)
                refs = gr.Gallery(label="Reference images (optional, up to 10 -> edit mode)",
                                  type="filepath", columns=5, height=180, interactive=True)
                with gr.Row():
                    width = gr.Slider(0, 2048, 1024, step=16, label="Width (0 = from reference)")
                    height = gr.Slider(0, 2048, 1024, step=16, label="Height (0 = from reference)")
                with gr.Row():
                    steps = gr.Slider(1, 60, 40, step=1, label="Steps (4/8 for turbo LoRAs)")
                    seed = gr.Number(-1, label="Seed (-1 = random)", precision=0)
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
                go = gr.Button("Generate", variant="primary")
            with gr.Column(scale=1):
                out = gr.Image(label="Result (RGBA keeps transparency)", format="png", type="pil")
                status = gr.Textbox(label="Status", lines=3, interactive=False)
        go.click(generate, [prompt, negative, refs, width, height, steps, cfg, seed, picks_state],
                 [out, status])
    return demo


if __name__ == "__main__":
    build().queue(max_size=8).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        share=os.environ.get("QWEN_SHARE", "0") == "1",  # public gradio.live link (Colab)
    )
