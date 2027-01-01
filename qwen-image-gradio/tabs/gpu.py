"""GPU helpers that work on a ZeroGPU Space and anywhere else (Colab, a local GPU, a CPU-only check).

On ZeroGPU, `GPU` is `spaces.GPU`: the decorated function gets a GPU for `duration` seconds. Elsewhere it does nothing.
Small models wait in CPU memory and visit the GPU only for one call (`on_gpu`), so the big image models keep their
VRAM between calls and nothing extra is streamed when a ZeroGPU worker starts.
"""
import contextlib
import gc
import threading
from collections.abc import Callable

import torch

# One big image model in memory at a time (Qwen-Image, Ideogram ...): each needs most of a Colab GPU. Before a big
# model loads, claim_heavy() frees every other one through the release function it registered. HEAVY_LOCK makes their
# generations take turns (re-entrant: a generation that holds it may load its model).
HEAVY_LOCK = threading.RLock()
_heavy: dict[str, Callable[[], None]] = {}


def claim_heavy(name: str, release: Callable[[], None]) -> None:
    """Call before loading the big model `name`: frees the other big models, then registers `release` for `name`."""
    for other, free in list(_heavy.items()):
        if other != name:
            _heavy.pop(other, None)
            free()
    _heavy[name] = release


def heavy_loaded() -> list[str]:
    """The big models in memory now (at most one)."""
    return list(_heavy)


def is_oom_error(exc: BaseException) -> bool:
    """Return True if `exc` is a PyTorch/CUDA out-of-memory error."""
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if (
        isinstance(oom_cls, type)
        and issubclass(oom_cls, BaseException)
        and isinstance(exc, oom_cls)
    ):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def release_all_heavy() -> list[str]:
    """Free every registered heavy model, run GC, and clear CUDA cache."""
    freed: list[str] = []
    items = list(_heavy.items())
    _heavy.clear()
    try:
        for name, free in items:
            freed.append(name)
            try:
                free()
            except Exception as exc:  # noqa: BLE001 - continue freeing remaining models and clear VRAM
                print(f"[gpu] failed to release {name}: {exc!r}", flush=True)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return freed


def check_min_vram_gib(min_gib: float) -> tuple[bool, float | None]:
    """Return (ok, total_gib) for whether GPU 0 has at least `min_gib` GiB of VRAM."""
    if not torch.cuda.is_available():
        return True, None
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    return total_gib >= min_gib, round(total_gib, 1)


try:   # on a Space, app.py imports spaces before torch; this import then only reuses it
    import spaces

    GPU = spaces.GPU
except ImportError:
    def GPU(fn=None, **_kwargs):
        """No ZeroGPU here: @GPU and @GPU(duration=...) leave the function as it is."""
        return fn if callable(fn) else (lambda f: f)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@contextlib.contextmanager
def on_gpu(*modules):
    """Move the modules to the GPU for the block, then back to the CPU, and free the cached VRAM.

    Use it inside a @GPU function: `with on_gpu(model) as dev: ...`. Never return CUDA tensors from a @GPU function:
    move results to the CPU (or to numpy / PIL) first.
    """
    dev = device()
    moved: list = []

    def _move_to_dev() -> None:
        for m in modules:
            m.to(dev)
            moved.append(m)

    def _move_back_to_cpu() -> None:
        try:
            for m in moved:
                m.to("cpu")
        finally:
            moved.clear()

    try:
        try:
            _move_to_dev()
        except Exception as exc:
            if dev == "cuda" and is_oom_error(exc) and _heavy:
                _move_back_to_cpu()
                release_all_heavy()
                _move_to_dev()
            else:
                raise
        yield dev
    finally:
        if dev == "cuda":
            try:
                _move_back_to_cpu()
            finally:
                torch.cuda.empty_cache()
