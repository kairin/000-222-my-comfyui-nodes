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
    with HEAVY_LOCK:
        for other, free in list(_heavy.items()):
            if other != name:
                _heavy.pop(other, None)
                free()
        _heavy[name] = release


def unclaim_heavy(name: str) -> None:
    """Remove `name` from `_heavy` under HEAVY_LOCK without invoking release callbacks."""
    with HEAVY_LOCK:
        _heavy.pop(name, None)


def heavy_loaded() -> list[str]:
    """The big models in memory now (at most one)."""
    with HEAVY_LOCK:
        return list(_heavy)


def is_oom_error(exc: BaseException) -> bool:
    """Return True if `exc` (or its cause/context chain) is a PyTorch/CUDA out-of-memory error."""
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    is_oom_type = isinstance(oom_cls, type) and issubclass(oom_cls, BaseException)
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if is_oom_type and isinstance(current, oom_cls):
            return True
        if isinstance(current, RuntimeError) and "out of memory" in str(current).lower():
            return True
        stack.append(current.__cause__)
        stack.append(current.__context__)
    return False


def release_all_heavy() -> list[str]:
    """Free every registered heavy model, run GC, and clear CUDA cache."""
    freed: list[str] = []
    with HEAVY_LOCK:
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


def try_release_all_heavy() -> tuple[bool, list[str]]:
    """Release all heavy models if HEAVY_LOCK can be acquired without blocking."""
    if not HEAVY_LOCK.acquire(blocking=False):
        return False, []
    try:
        return True, release_all_heavy()
    finally:
        HEAVY_LOCK.release()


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
            moved.append(m)
            m.to(dev)

    def _move_back_to_cpu() -> None:
        try:
            for m in moved:
                try:
                    m.to("cpu")
                except Exception as exc:  # noqa: BLE001 - continue moving remaining modules to cpu
                    print(f"[gpu] failed to move module to cpu: {exc!r}", flush=True)
        finally:
            moved.clear()

    try:
        try:
            _move_to_dev()
        except Exception as exc:
            if dev == "cuda" and is_oom_error(exc) and heavy_loaded():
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
