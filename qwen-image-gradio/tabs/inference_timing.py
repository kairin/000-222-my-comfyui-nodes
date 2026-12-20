"""Qwen timings while the caller owns HEAVY_LOCK. Never synchronize each step."""

import time
from contextlib import ExitStack, contextmanager
from functools import wraps

import torch

from . import live_console


def now():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return time.perf_counter()


def runtime_info(pipe):
    cuda = torch.backends.cuda
    return {
        "attention_policy": "Auto (pipeline defaults)",
        "flash_sdp_built": cuda.is_flash_attention_available(),
        "flash_sdp_enabled": cuda.flash_sdp_enabled(),
        "compiled_transformer": hasattr(getattr(pipe, "transformer", None), "_orig_mod"),
    }


class Timing:
    def __init__(self):
        self.start = now()
        self.seconds = {}
        self.sampling_start = None
        self.steps = 0

    def record(self, label, start):
        elapsed = now() - start
        self.seconds[label] = self.seconds.get(label, 0) + elapsed
        live_console.log(f"{label} · {elapsed:.3f} s")

    @contextmanager
    def stage(self, label):
        start = now()
        yield
        self.record(label, start)

    def step(self, number, total):
        self.steps = number
        if number == total and self.sampling_start is not None:
            self.record("Denoising", self.sampling_start)
            self.sampling_start = None

    @contextmanager
    def _observe(self, obj, name, label):
        # Restore instance overrides (including CPU offload hooks) exactly.
        original = getattr(obj, name, None)
        if original is None:
            yield
            return
        overridden = name in vars(obj)

        @wraps(original)
        def observed(*args, **kwargs):
            if label == "Denoising":
                if self.steps == 0 and self.sampling_start is None:
                    self.sampling_start = now()
                return original(*args, **kwargs)
            with self.stage(label):
                return original(*args, **kwargs)

        setattr(obj, name, observed)
        try:
            yield
        finally:
            if overridden:
                setattr(obj, name, original)
            else:
                delattr(obj, name)

    @contextmanager
    def observe(self, pipe):
        with ExitStack() as stack:
            stack.enter_context(self._observe(pipe, "encode_prompt", "Prompt encoding"))
            stack.enter_context(self._observe(getattr(pipe, "transformer", None), "forward", "Denoising"))
            stack.enter_context(
                self._observe(getattr(pipe, "vae", None), "decode", "VAE decoding")
            )
            yield

    def finish(self):
        self.record("Generation total", self.start)
        sampling = self.seconds.get("Denoising")
        if sampling and self.steps:
            live_console.log(f"Sampling average · {sampling / self.steps:.3f} s/step")
        return {key: round(value, 4) for key, value in self.seconds.items()}
