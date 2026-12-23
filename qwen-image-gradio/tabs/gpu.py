"""GPU helpers that work on a ZeroGPU Space and anywhere else (Colab, a local GPU, a CPU-only check).

On ZeroGPU, `GPU` is `spaces.GPU`: the decorated function gets a GPU for `duration` seconds. Elsewhere it does nothing.
Small models wait in CPU memory and visit the GPU only for one call (`on_gpu`), so the big image models keep their
VRAM between calls and nothing extra is streamed when a ZeroGPU worker starts.
"""
import contextlib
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
    for m in modules:
        m.to(dev)
    try:
        yield dev
    finally:
        if dev == "cuda":
            for m in modules:
                m.to("cpu")
            torch.cuda.empty_cache()
