"""Bounded per-session activity. Never forward process streams or callback arguments."""

import inspect
import json
import re
import shutil
import socket
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from threading import Lock

import gradio as gr
from gradio.context import LocalContext

_lock = Lock()
_logs = OrderedDict()
_active: dict[str, list[tuple[str, float]]] = {}
_SECRET_RE = re.compile(
    r"hf_[A-Za-z0-9]{12,}|ghp_\S+|github_pat_\S+|https?://[^\s/@]+:[^\s/@]+@[^\s]+|https?://[A-Za-z0-9.-]+\.gradio\.live\S*"
)


def _session():
    request = LocalContext.request.get(None)
    return getattr(request, "session_hash", None)


def _sanitize_error_text(text: str, limit: int = 160) -> str:
    collapsed = " ".join(str(text).split())
    redacted = _SECRET_RE.sub("[redacted]", collapsed)
    if limit <= 0:
        return ""
    if len(redacted) > limit:
        return redacted[: limit - 1] + "…"
    return redacted


def friendly_label(fn, fallback: str) -> str:
    module = getattr(fn, "__module__", "") or ""
    name = getattr(fn, "__name__", "") or ""
    if module.endswith("ideogram"):
        if name in ("batch", "batch_with_selection"):
            return "Ideogram 4.6"
        if name == "compare_batch":
            return "Ideogram 4.6 compare"
    if fallback in ("<lambda>", "lambda"):
        return "action"
    return fallback


def active_summary(session_key=None) -> str:
    key = _session() if session_key is None else session_key
    if not key:
        return ""
    with _lock:
        entries = list(_active.get(key, ()))
    if not entries:
        return ""
    now = time.monotonic()
    parts = [f"{name} ({int(max(0.0, now - started))}s)" for name, started in entries]
    return "Running: " + ", ".join(parts)


def _log_for(key, message):
    if not key:
        return
    with _lock:
        lines = _logs.setdefault(key, deque(maxlen=150))
        _logs.move_to_end(key)
        if len(_logs) > 128:
            _logs.popitem(last=False)
        lines.append(f"{time.strftime('%H:%M:%S')}  {message}")


def log(message):
    _log_for(_session(), message)


def _read():
    with _lock:
        return "\n".join(_logs.get(_session(), ()))


def _clear():
    with _lock:
        _logs.pop(_session(), None)
    return ""


def _free_vram():
    try:
        from tabs import gpu as lab_gpu

        try_release = getattr(lab_gpu, "try_release_all_heavy", None)
        if try_release is not None:
            acquired, freed = try_release()
        else:
            acquired, freed = True, lab_gpu.release_all_heavy()
    except Exception as exc:  # noqa: BLE001
        log(f"✗ Free VRAM · {type(exc).__name__}")
        return _read()
    if not acquired:
        log("⏳ Free VRAM skipped · generation in progress")
    elif freed:
        log(f"✓ Freed VRAM ({', '.join(freed)})")
    else:
        log("✓ VRAM cache cleared (no heavy models loaded)")
    return _read()


def watch(fn, label):
    """Preserve generator streaming, Gradio signatures and cancellation."""
    resolved_label = friendly_label(fn, label)

    @contextmanager
    def activity():
        key = _session()
        start = time.monotonic()
        entry = (resolved_label, start)
        if key:
            with _lock:
                _active.setdefault(key, []).append(entry)
        _log_for(key or _session(), f"▶ {resolved_label}")
        try:
            yield
        except gr.Error as exc:
            _log_for(
                key or _session(),
                f"✗ {resolved_label} · Error · {_sanitize_error_text(str(exc))}",
            )
            raise
        except Exception as exc:
            _log_for(
                key or _session(),
                f"✗ {resolved_label} · {type(exc).__name__} · see tool error",
            )
            raise
        except BaseException:
            _log_for(
                key or _session(),
                f"⏹ {resolved_label} · cancelled · {time.monotonic() - start:.1f}s",
            )
            raise
        else:
            _log_for(
                key or _session(),
                f"✓ {resolved_label} · {time.monotonic() - start:.1f}s",
            )
        finally:
            if key:
                with _lock:
                    entries = _active.get(key)
                    if entries is not None:
                        for idx, item in enumerate(entries):
                            if item is entry:
                                entries.pop(idx)
                                break
                        if not entries:
                            _active.pop(key, None)

    @wraps(fn)
    def stream(*args, **kwargs):
        with activity():
            yield from fn(*args, **kwargs)

    @wraps(fn)
    def run(*args, **kwargs):
        with activity():
            return fn(*args, **kwargs)

    return stream if inspect.isgeneratorfunction(fn) else run


def model_source(source):
    if Path(source).is_dir():
        return "Local folder · " + str(Path(source).absolute())
    if re.fullmatch(r"[\w.-]+/[\w.-]+", source):
        return "Hugging Face / cache · " + source
    return "Configured model"


def gpu_status():
    try:
        import pynvml as nv
    except ImportError:
        return ""
    try:
        nv.nvmlInit()
        try:
            device = nv.nvmlDeviceGetHandleByIndex(0)
            name = nv.nvmlDeviceGetName(device)
            info = f"GPU 0 · {name}"
            try:
                used = nv.nvmlDeviceGetUtilizationRates(device).gpu
                temp = nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU)
                info += f" · {used}% · {temp}°C"
            except nv.NVMLError:
                pass
            try:
                memory = nv.nvmlDeviceGetMemoryInfo(device)
                if 0 < memory.total < 2**60:
                    return (
                        info
                        + f" · VRAM {memory.used / 2**30:.1f}/{memory.total / 2**30:.1f} GiB"
                    )
            except nv.NVMLError:
                pass
            try:
                import psutil

                ram = psutil.virtual_memory()
                return (
                    info
                    + f" · System RAM {ram.available / 2**30:.1f}/{ram.total / 2**30:.1f} GiB available"
                )
            except (ImportError, OSError):
                return info
        finally:
            nv.nvmlShutdown()
    except nv.NVMLError:
        return ""


def cache_status(repo):
    from huggingface_hub.constants import HF_HUB_CACHE

    blobs = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "blobs"
    try:
        files = list(blobs.iterdir())
        size = sum(f.stat().st_blocks * 512 for f in files)
    except OSError:
        return ""
    pending = sum(f.suffix == ".incomplete" for f in files)
    return f"{repo} · cached weights and metadata (including links) {size / 2**30:.2f} GiB · {pending} partial files"


def model_path(source):
    if not model_source(source).startswith("Hugging Face"):
        return Path(source).absolute()
    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(HF_HUB_CACHE) / ("models--" + source.replace("/", "--"))
    try:
        revision = (root / "refs/main").read_text().strip()
        if re.fullmatch("[0-9a-f]{40}", revision):
            return root / "snapshots" / revision
    except OSError:
        pass
    return root


def component_status(folder):
    """Check files and indexed shards, without opening any weights."""
    try:
        indexes = list(folder.glob("*.safetensors.index.json"))
        if indexes:
            names = set(json.loads(indexes[0].read_text())["weight_map"].values())
        else:
            names = {
                p.name for p in folder.glob("*.safetensors") if "-of-" not in p.name
            }
        if not names:
            return "No weights or shard index"
        present = sum(
            1
            for name in names
            if Path(name).name == name
            and (folder / name).is_file()
            and (folder / name).stat().st_size
        )
        if present != len(names):
            return f"Incomplete ({present}/{len(names)})"
        if not (folder / "config.json").is_file():
            return "Missing config.json"
        return f"✓ Found ({present}/{len(names)})"
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return "Cannot read files or index"


def diagnostics(source):
    root = model_path(source)
    lines = [
        f"Gradio server · {socket.gethostname()}",
        gpu_status() or "GPU telemetry unavailable",
    ]
    volume = next((p for p in (root, *root.parents) if p.is_dir()), Path.cwd())
    try:
        disk = shutil.disk_usage(volume)
        lines.append(
            f"Storage · {disk.free / 2**30:.1f} GiB free of {disk.total / 2**30:.1f} GiB · {volume}"
        )
    except OSError:
        lines.append("Storage unavailable")
    lines.append(f"Standard model · {root}")
    for part in ("transformer", "text_encoder", "vae"):
        folder = root / part
        target = f" · {folder.resolve()}" if folder.is_symlink() else ""
        lines.append(
            f"{'VAE' if part == 'vae' else part.replace('_', ' ').capitalize():12} {component_status(folder)}{target}"
        )
    return "\n".join(lines)


def panel(demo, repo, lora_summary):
    def startup():
        return diagnostics(repo)

    def refresh():
        lines = _read()
        stats = [active_summary()]
        if repo and model_source(repo).startswith("Hugging Face"):
            stats.append(cache_status(repo))
        else:
            stats.append(model_source(repo))
        stats.append(gpu_status())
        return lines, "  ·  ".join(filter(None, stats))

    with gr.Accordion("Live console", open=False):
        report = gr.Textbox(
            label="Server diagnostics · on page load",
            interactive=False,
            lines=7,
            max_lines=10,
            buttons=["copy"],
            elem_id="lab-startup",
        )
        demo.load(
            startup,
            outputs=report,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        status = gr.Textbox(label="Standard model and GPU", interactive=False, lines=1)
        storage = gr.Textbox(
            lora_summary,
            label="LoRA storage",
            interactive=False,
            lines=1,
            max_lines=3,
            elem_id="lab-lora-storage",
        )
        output = gr.Textbox(
            label="Session activity",
            lines=5,
            max_lines=5,
            autoscroll=True,
            interactive=False,
            buttons=["copy"],
            placeholder="Waiting for a tool to run…",
            elem_id="lab-console",
        )
        with gr.Row():
            gr.Button("Clear console", size="sm").click(
                _clear, outputs=output, queue=False, api_visibility="private"
            )
            gr.Button("Free VRAM", size="sm").click(
                _free_vram, outputs=output, queue=False, api_visibility="private"
            )
        gr.Timer(2).tick(
            refresh,
            outputs=[output, status],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
    return storage
