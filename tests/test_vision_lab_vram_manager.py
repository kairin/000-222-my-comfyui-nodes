"""Offline tests for Vision Lab VRAM auto-management in tabs/gpu.py, tabs/ideogram.py, and app.py."""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import threading
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "qwen-image-gradio"
TABS_DIR = APP_DIR / "tabs"


class _FakeError(Exception):
    pass


class _FakeOutOfMemoryError(RuntimeError):
    pass


class _FakeGenerator:
    def __init__(self, device="cpu"):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


def _make_fake_torch(*, cuda_available: bool = True, total_gib: float = 22.5):
    calls = {"empty_cache": 0}
    cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_properties=lambda _idx=0: types.SimpleNamespace(
            total_memory=int(total_gib * 1024**3)
        ),
        empty_cache=lambda: calls.__setitem__("empty_cache", calls["empty_cache"] + 1),
        max_memory_allocated=lambda: 0,
        synchronize=lambda: None,
    )
    torch_mod = types.ModuleType("torch")
    torch_mod.OutOfMemoryError = _FakeOutOfMemoryError
    torch_mod.Tensor = object
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.cuda = cuda
    torch_mod.Generator = _FakeGenerator
    torch_mod.no_grad = lambda: lambda fn: fn
    torch_mod._calls = calls
    return torch_mod


def _make_fake_gradio():
    gr_mod = types.ModuleType("gradio")
    gr_mod.Error = _FakeError
    gr_mod.SelectData = object
    return gr_mod


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_gpu(monkeypatch, *, cuda_available: bool = True, total_gib: float = 22.5):
    fake_torch = _make_fake_torch(cuda_available=cuda_available, total_gib=total_gib)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "spaces", raising=False)
    monkeypatch.delitem(sys.modules, "tabs.gpu", raising=False)
    gpu_mod = _load_module("_test_tabs_gpu", TABS_DIR / "gpu.py")
    monkeypatch.delitem(sys.modules, "_test_tabs_gpu", raising=False)
    return gpu_mod, fake_torch


def _load_ideogram(
    monkeypatch, *, cuda_available: bool = True, total_gib: float = 22.5
):
    fake_torch = _make_fake_torch(cuda_available=cuda_available, total_gib=total_gib)
    fake_gradio = _make_fake_gradio()

    tabs_pkg = types.ModuleType("tabs")
    tabs_pkg.__path__ = []
    ui_mod = types.ModuleType("ui_style")
    pil_pkg = types.ModuleType("PIL")
    pil_image_mod = types.ModuleType("PIL.Image")
    pil_image_mod.Image = object
    pil_image_mod.LANCZOS = 1
    common_mod = types.ModuleType("tabs.common")
    common_mod.open_rgb = lambda x: x
    common_mod.path_of = lambda x: x
    common_mod.save_png = lambda *_a, **_kw: ""

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)
    monkeypatch.setitem(sys.modules, "ui_style", ui_mod)
    monkeypatch.setitem(sys.modules, "PIL", pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.Image", pil_image_mod)
    monkeypatch.setitem(sys.modules, "tabs", tabs_pkg)
    monkeypatch.setitem(
        sys.modules, "tabs.generation", types.ModuleType("tabs.generation")
    )
    monkeypatch.setitem(
        sys.modules, "tabs.live_console", types.ModuleType("tabs.live_console")
    )
    monkeypatch.setitem(
        sys.modules, "tabs.photo_history", types.ModuleType("tabs.photo_history")
    )
    monkeypatch.setitem(sys.modules, "tabs.common", common_mod)
    monkeypatch.delitem(sys.modules, "spaces", raising=False)

    gpu_mod = _load_module("tabs.gpu", TABS_DIR / "gpu.py")
    tabs_pkg.gpu = gpu_mod
    tabs_pkg.generation = sys.modules["tabs.generation"]
    tabs_pkg.live_console = sys.modules["tabs.live_console"]
    tabs_pkg.photo_history = sys.modules["tabs.photo_history"]
    tabs_pkg.common = common_mod

    ideogram_mod = _load_module("tabs.ideogram", TABS_DIR / "ideogram.py")
    monkeypatch.delitem(sys.modules, "tabs.gpu", raising=False)
    monkeypatch.delitem(sys.modules, "tabs.ideogram", raising=False)
    return ideogram_mod, gpu_mod, fake_torch, fake_gradio


def _load_app(monkeypatch, tmp_path: Path, *, cuda_available: bool = True, total_gib: float = 22.5):
    fake_torch = _make_fake_torch(cuda_available=cuda_available, total_gib=total_gib)
    fake_gradio = _make_fake_gradio()
    fake_gradio.Progress = lambda: (lambda *_a, **_kw: None)

    qwen_lora_mod = types.ModuleType("qwen_lora")
    qwen_lora_mod.discover = lambda: ({}, "")

    tabs_pkg = types.ModuleType("tabs")
    tabs_pkg.__path__ = []
    ui_mod = types.ModuleType("ui_style")
    pil_pkg = types.ModuleType("PIL")
    pil_image_mod = types.ModuleType("PIL.Image")
    pil_image_mod.Image = object

    drive_loras_mod = types.ModuleType("tabs.drive_loras")
    drive_loras_mod.enabled = lambda: False

    class _FakeTiming:
        def stage(self, _name):
            return contextlib.nullcontext()

        def observe(self, _pipe):
            return contextlib.nullcontext()

        def step(self, *_a):
            pass

        def finish(self):
            return {"Generation total": 0.1}

    timing_mod = types.ModuleType("tabs.inference_timing")
    timing_mod.Timing = _FakeTiming
    timing_mod.runtime_info = lambda _pipe: {
        "flash_sdp_built": False,
        "flash_sdp_enabled": False,
        "compiled_transformer": False,
    }

    live_console_mod = types.ModuleType("tabs.live_console")
    live_console_mod.model_source = lambda src: str(src)
    live_console_mod.log = lambda *_a, **_kw: None

    lora_inputs_mod = types.ModuleType("tabs.lora_inputs")
    lora_inputs_mod.profile = lambda *_a, **_kw: "t2i"
    lora_inputs_mod.prepare = lambda _mode, images, prompt, *_a: (images, prompt)

    common_mod = types.ModuleType("tabs.common")
    common_mod.save_png = lambda *_a, **_kw: ""

    monkeypatch.setenv("QWEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)
    monkeypatch.setitem(sys.modules, "qwen_lora", qwen_lora_mod)
    monkeypatch.setitem(sys.modules, "ui_style", ui_mod)
    monkeypatch.setitem(sys.modules, "PIL", pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.Image", pil_image_mod)
    monkeypatch.setitem(sys.modules, "tabs", tabs_pkg)
    monkeypatch.setitem(sys.modules, "tabs.drive_loras", drive_loras_mod)
    monkeypatch.setitem(sys.modules, "tabs.inference_timing", timing_mod)
    layout_mod = types.ModuleType("tabs.layout")
    layout_mod.load = lambda _groups: []
    layout_mod.tools = lambda _groups: []
    monkeypatch.setitem(sys.modules, "tabs.layout", layout_mod)
    monkeypatch.setitem(sys.modules, "tabs.live_console", live_console_mod)
    monkeypatch.setitem(sys.modules, "tabs.lora_inputs", lora_inputs_mod)
    monkeypatch.setitem(sys.modules, "tabs.generation", types.ModuleType("tabs.generation"))
    monkeypatch.setitem(sys.modules, "tabs.photo_events", types.ModuleType("tabs.photo_events"))
    monkeypatch.setitem(sys.modules, "tabs.photo_history", types.ModuleType("tabs.photo_history"))
    monkeypatch.setitem(sys.modules, "tabs.common", common_mod)
    monkeypatch.delitem(sys.modules, "spaces", raising=False)

    gpu_mod = _load_module("tabs.gpu", TABS_DIR / "gpu.py")
    tabs_pkg.gpu = gpu_mod
    tabs_pkg.drive_loras = drive_loras_mod
    tabs_pkg.inference_timing = timing_mod
    tabs_pkg.layout = sys.modules["tabs.layout"]
    tabs_pkg.live_console = live_console_mod
    tabs_pkg.lora_inputs = lora_inputs_mod
    tabs_pkg.generation = sys.modules["tabs.generation"]
    tabs_pkg.photo_events = sys.modules["tabs.photo_events"]
    tabs_pkg.photo_history = sys.modules["tabs.photo_history"]
    tabs_pkg.common = common_mod

    app_mod = _load_module("_test_qwen_app", APP_DIR / "app.py")
    monkeypatch.delitem(sys.modules, "tabs.gpu", raising=False)
    monkeypatch.delitem(sys.modules, "_test_qwen_app", raising=False)
    return app_mod, gpu_mod, fake_torch, fake_gradio


class _FakeModule:
    def __init__(
        self, name: str, *, fail_cuda_times: int = 0, exc_factory=_FakeOutOfMemoryError
    ):
        self.name = name
        self.fail_cuda_times = fail_cuda_times
        self.exc_factory = exc_factory
        self.moves: list[str] = []

    def to(self, dev: str):
        self.moves.append(dev)
        if dev == "cuda" and self.fail_cuda_times > 0:
            self.fail_cuda_times -= 1
            raise self.exc_factory("CUDA out of memory")
        return self


def test_is_oom_error(monkeypatch):
    gpu_mod, fake_torch = _load_gpu(monkeypatch)
    assert gpu_mod.is_oom_error(_FakeOutOfMemoryError("boom")) is True
    assert (
        gpu_mod.is_oom_error(
            RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
        )
        is True
    )
    assert gpu_mod.is_oom_error(ValueError("bad argument")) is False
    assert gpu_mod.is_oom_error(RuntimeError("shape mismatch")) is False

    # Guard when torch.OutOfMemoryError is absent or not an exception type.
    monkeypatch.setattr(fake_torch, "OutOfMemoryError", None)
    assert gpu_mod.is_oom_error(RuntimeError("CUDA out of memory")) is True
    assert gpu_mod.is_oom_error(ValueError("nope")) is False
    monkeypatch.setattr(fake_torch, "OutOfMemoryError", "not-a-class")
    assert gpu_mod.is_oom_error(ValueError("nope")) is False


def test_check_min_vram_gib(monkeypatch):
    gpu_t4, _ = _load_gpu(monkeypatch, cuda_available=True, total_gib=15.0)
    assert gpu_t4.check_min_vram_gib(17.0) == (False, 15.0)

    gpu_l4, _ = _load_gpu(monkeypatch, cuda_available=True, total_gib=22.5)
    assert gpu_l4.check_min_vram_gib(17.0) == (True, 22.5)

    gpu_cpu, _ = _load_gpu(monkeypatch, cuda_available=False, total_gib=0.0)
    assert gpu_cpu.check_min_vram_gib(17.0) == (True, None)


def test_release_all_heavy_handles_raising_callback(monkeypatch):
    gpu_mod, fake_torch = _load_gpu(monkeypatch)
    called: list[str] = []
    gc_calls = 0

    def fake_collect():
        nonlocal gc_calls
        gc_calls += 1
        return 0

    monkeypatch.setattr(gpu_mod.gc, "collect", fake_collect)

    def boom():
        called.append("first")
        raise RuntimeError("unload failed")

    gpu_mod._heavy["first"] = boom
    gpu_mod._heavy["second"] = lambda: called.append("second")

    freed = gpu_mod.release_all_heavy()
    assert freed == ["first", "second"]
    assert called == ["first", "second"]
    assert gpu_mod.heavy_loaded() == []
    assert gc_calls == 1
    assert fake_torch._calls["empty_cache"] == 1


def test_on_gpu_evicts_heavy_and_retries_once_on_oom(monkeypatch):
    gpu_mod, fake_torch = _load_gpu(monkeypatch, cuda_available=True, total_gib=22.5)
    evicted: list[str] = []
    gpu_mod._heavy["Qwen-Image"] = lambda: evicted.append("Qwen-Image")

    m1 = _FakeModule("m1")
    m2 = _FakeModule("m2", fail_cuda_times=1)

    with gpu_mod.on_gpu(m1, m2) as dev:
        assert dev == "cuda"
        assert evicted == ["Qwen-Image"]
        assert gpu_mod.heavy_loaded() == []

    # First attempt moved m1 -> cuda, m2 failed mid-move -> both moved back to cpu; retry succeeded; finally moved both to cpu.
    assert m1.moves == ["cuda", "cpu", "cuda", "cpu"]
    assert m2.moves == ["cuda", "cpu", "cuda", "cpu"]
    assert (
        fake_torch._calls["empty_cache"] == 2
    )  # once in release_all_heavy, once in finally


def test_on_gpu_cleans_up_moved_modules_on_persistent_oom(monkeypatch):
    gpu_mod, fake_torch = _load_gpu(monkeypatch, cuda_available=True, total_gib=15.0)
    evicted: list[str] = []
    gpu_mod._heavy["Qwen-Image"] = lambda: evicted.append("Qwen-Image")

    m1 = _FakeModule("m1")
    m2 = _FakeModule("m2", fail_cuda_times=5)

    with pytest.raises(_FakeOutOfMemoryError), gpu_mod.on_gpu(m1, m2):
        pytest.fail("on_gpu should have raised persistent OOM")

    assert evicted == ["Qwen-Image"]
    assert m1.moves == ["cuda", "cpu", "cuda", "cpu"]
    assert m2.moves == ["cuda", "cpu", "cuda", "cpu"]
    assert fake_torch._calls["empty_cache"] == 2


def test_ideogram_load_checks_min_vram_and_honors_override(monkeypatch):
    ideogram_mod, _gpu_mod, _fake_torch, fake_gradio = _load_ideogram(
        monkeypatch, cuda_available=True, total_gib=15.0
    )
    from_pretrained_calls = 0

    class FakePipe:
        def enable_model_cpu_offload(self):
            pass

        def to(self, _dev):
            pass

    class FakeIdeogramPipeline:
        @staticmethod
        def from_pretrained(*_a, **_kw):
            nonlocal from_pretrained_calls
            from_pretrained_calls += 1
            return FakePipe()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.Ideogram46Pipeline = FakeIdeogramPipeline
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.delenv("IDEOGRAM_ALLOW_LOW_VRAM", raising=False)

    with pytest.raises(fake_gradio.Error, match="15.0 GiB"):
        ideogram_mod._load()
    assert from_pretrained_calls == 0

    monkeypatch.setenv("IDEOGRAM_ALLOW_LOW_VRAM", "1")
    pipe, upsampler = ideogram_mod._load()
    assert isinstance(pipe, FakePipe)
    assert upsampler is None
    assert from_pretrained_calls == 1


def test_ideogram_get_pipe_cleans_up_on_oom(monkeypatch):
    ideogram_mod, gpu_mod, _fake_torch, _fake_gradio = _load_ideogram(monkeypatch)
    events: list[str] = []

    monkeypatch.setattr(ideogram_mod, "_pipe", None)
    monkeypatch.setattr(ideogram_mod, "_upsampler", None)
    monkeypatch.setattr(ideogram_mod, "unload", lambda: events.append("unload"))
    monkeypatch.setattr(
        gpu_mod, "release_all_heavy", lambda: events.append("release_all_heavy") or []
    )

    def fail_load():
        raise _FakeOutOfMemoryError("CUDA out of memory during load")

    monkeypatch.setattr(ideogram_mod, "_load", fail_load)

    with pytest.raises(_FakeOutOfMemoryError, match="during load"):
        ideogram_mod.get_pipe()
    assert events == ["unload", "release_all_heavy"]


def test_ideogram_run_cleans_up_on_oom_without_masking_error(monkeypatch):
    ideogram_mod, gpu_mod, _fake_torch, _fake_gradio = _load_ideogram(monkeypatch)
    events: list[str] = []

    class OomPipe:
        def __call__(self, **_kw):
            raise _FakeOutOfMemoryError("CUDA out of memory during inference")

    def failing_unload():
        events.append("unload")
        raise RuntimeError("unload broke")

    def release_spy():
        events.append("release_all_heavy")
        return []

    monkeypatch.setattr(ideogram_mod, "get_pipe", lambda: (OomPipe(), None))
    monkeypatch.setattr(ideogram_mod, "prepare_encoder", lambda _enc: ([], object()))
    monkeypatch.setattr(ideogram_mod, "_use_encoder", lambda *_a: 0.0)
    monkeypatch.setattr(ideogram_mod, "unload", failing_unload)
    monkeypatch.setattr(gpu_mod, "release_all_heavy", release_spy)

    with pytest.raises(_FakeOutOfMemoryError, match="during inference"):
        ideogram_mod._run("a prompt", [], 512, 512, 12, 7, True, False, "Stock")
    assert events == ["unload", "release_all_heavy"]


def test_is_oom_error_walks_cause_context_and_cycles(monkeypatch):
    gpu_mod, _fake_torch = _load_gpu(monkeypatch)
    oom = _FakeOutOfMemoryError("CUDA out of memory")
    wrapped_cause = _FakeError("load failed")
    wrapped_cause.__cause__ = oom
    assert gpu_mod.is_oom_error(wrapped_cause) is True

    wrapped_context = _FakeError("outer error")
    wrapped_context.__context__ = RuntimeError("out of memory while allocating")
    assert gpu_mod.is_oom_error(wrapped_context) is True

    # Cycle guard must terminate cleanly on non-OOM exception cycles.
    a = RuntimeError("alpha")
    b = RuntimeError("beta")
    a.__cause__ = b
    b.__context__ = a
    assert gpu_mod.is_oom_error(a) is False


def test_try_release_all_heavy_respects_heavy_lock(monkeypatch):
    gpu_mod, _fake_torch = _load_gpu(monkeypatch)
    freed: list[str] = []
    gpu_mod.claim_heavy("Qwen-Image", lambda: freed.append("Qwen-Image"))

    locked = threading.Event()
    release_lock = threading.Event()

    def hold_lock():
        with gpu_mod.HEAVY_LOCK:
            locked.set()
            release_lock.wait(timeout=5)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    try:
        assert locked.wait(timeout=5)
        assert gpu_mod.try_release_all_heavy() == (False, [])
        assert freed == []
        assert "Qwen-Image" in gpu_mod._heavy
    finally:
        release_lock.set()
        holder.join(timeout=5)

    assert gpu_mod.try_release_all_heavy() == (True, ["Qwen-Image"])
    assert freed == ["Qwen-Image"]
    assert gpu_mod.heavy_loaded() == []


def test_on_gpu_moves_partially_moved_module_back_to_cpu_and_isolates_errors(monkeypatch):
    gpu_mod, fake_torch = _load_gpu(monkeypatch, cuda_available=True, total_gib=22.5)

    class _FlakyCpuModule:
        def __init__(self, *, fail_cuda=False, fail_cpu=False):
            self.fail_cuda = fail_cuda
            self.fail_cpu = fail_cpu
            self.moves: list[str] = []

        def to(self, dev: str):
            self.moves.append(dev)
            if dev == "cuda" and self.fail_cuda:
                raise _FakeOutOfMemoryError("CUDA out of memory")
            if dev == "cpu" and self.fail_cpu:
                raise RuntimeError("cpu move failed")
            return self

    m1 = _FlakyCpuModule(fail_cpu=True)
    m2 = _FlakyCpuModule(fail_cuda=True)

    with pytest.raises(_FakeOutOfMemoryError), gpu_mod.on_gpu(m1, m2):
        pytest.fail("on_gpu should have raised OOM")

    assert m1.moves == ["cuda", "cpu"]
    assert m2.moves == ["cuda", "cpu"]
    assert fake_torch._calls["empty_cache"] == 1


def test_ideogram_get_pipe_low_vram_does_not_claim_or_evict(monkeypatch):
    ideogram_mod, gpu_mod, _fake_torch, fake_gradio = _load_ideogram(
        monkeypatch, cuda_available=True, total_gib=15.0
    )
    evicted: list[str] = []
    gpu_mod.claim_heavy("Qwen-Image", lambda: evicted.append("Qwen-Image"))
    claim_calls = 0
    orig_claim = gpu_mod.claim_heavy

    def claim_spy(name, release):
        nonlocal claim_calls
        claim_calls += 1
        orig_claim(name, release)

    monkeypatch.setattr(gpu_mod, "claim_heavy", claim_spy)
    monkeypatch.setattr(ideogram_mod, "_pipe", None)
    monkeypatch.delenv("IDEOGRAM_ALLOW_LOW_VRAM", raising=False)

    with pytest.raises(fake_gradio.Error, match="15.0 GiB"):
        ideogram_mod.get_pipe()

    assert claim_calls == 0
    assert evicted == []
    assert gpu_mod.heavy_loaded() == ["Qwen-Image"]


def test_ideogram_get_pipe_non_oom_failure_unclaims_heavy(monkeypatch):
    ideogram_mod, gpu_mod, _fake_torch, _fake_gradio = _load_ideogram(monkeypatch)
    monkeypatch.setattr(ideogram_mod, "_pipe", None)
    monkeypatch.setattr(ideogram_mod, "_upsampler", None)

    def fail_load():
        raise ValueError("missing token")

    monkeypatch.setattr(ideogram_mod, "_load", fail_load)

    with pytest.raises(ValueError, match="missing token"):
        ideogram_mod.get_pipe()
    assert gpu_mod.heavy_loaded() == []


def test_ideogram_run_does_not_double_unload_when_get_pipe_ooms(monkeypatch):
    ideogram_mod, gpu_mod, _fake_torch, _fake_gradio = _load_ideogram(monkeypatch)
    unload_calls = 0

    def unload_spy():
        nonlocal unload_calls
        unload_calls += 1

    monkeypatch.setattr(ideogram_mod, "_pipe", None)
    monkeypatch.setattr(ideogram_mod, "unload", unload_spy)
    monkeypatch.setattr(gpu_mod, "release_all_heavy", list)

    def fail_load():
        raise _FakeOutOfMemoryError("CUDA out of memory during load")

    monkeypatch.setattr(ideogram_mod, "_load", fail_load)

    with pytest.raises(_FakeOutOfMemoryError, match="during load"):
        ideogram_mod._run("a prompt", [], 512, 512, 12, 7, True, False, "Stock")
    assert unload_calls == 1
    assert gpu_mod.heavy_loaded() == []


def test_app_get_pipe_unclaims_on_non_oom_and_cleans_up_on_oom(monkeypatch, tmp_path):
    app_mod, gpu_mod, _fake_torch, _fake_gradio = _load_app(monkeypatch, tmp_path)
    monkeypatch.setattr(app_mod, "_pipe", None)
    monkeypatch.setattr(app_mod, "_pipe_model", None)

    # Non-OOM failure removes stale Qwen-Image claim without calling unload_pipe.
    events: list[str] = []
    monkeypatch.setattr(app_mod, "unload_pipe", lambda: events.append("unload_pipe"))
    monkeypatch.setattr(
        app_mod, "_load", lambda _path: (_ for _ in ()).throw(ValueError("bad cfg"))
    )
    with pytest.raises(ValueError, match="bad cfg"):
        app_mod.get_pipe()
    assert events == []
    assert gpu_mod.heavy_loaded() == []

    # OOM failure unclaims, unloads, and releases all heavy models.
    monkeypatch.setattr(
        gpu_mod, "release_all_heavy", lambda: events.append("release_all_heavy") or []
    )
    monkeypatch.setattr(
        app_mod,
        "_load",
        lambda _path: (_ for _ in ()).throw(
            _FakeOutOfMemoryError("CUDA out of memory during load")
        ),
    )
    with pytest.raises(_FakeOutOfMemoryError, match="during load"):
        app_mod.get_pipe()
    assert events == ["unload_pipe", "release_all_heavy"]
    assert gpu_mod.heavy_loaded() == []


def test_app_generate_cleans_up_on_oom_without_masking_error(monkeypatch, tmp_path):
    app_mod, gpu_mod, _fake_torch, _fake_gradio = _load_app(monkeypatch, tmp_path)
    events: list[str] = []

    class _OomPipe:
        def __call__(self, **_kw):
            raise _FakeOutOfMemoryError("CUDA out of memory during inference")

    def failing_unload():
        events.append("unload_pipe")
        raise RuntimeError("unload broke")

    monkeypatch.setattr(app_mod, "get_pipe", lambda _model: _OomPipe())
    monkeypatch.setattr(app_mod, "apply_text_encoder", lambda *_a: 0.0)
    monkeypatch.setattr(app_mod, "apply_loras", lambda *_a: "")
    monkeypatch.setattr(app_mod, "denoise_steps", lambda _pipe, steps: int(steps))
    monkeypatch.setattr(app_mod, "unload_pipe", failing_unload)
    monkeypatch.setattr(
        gpu_mod, "release_all_heavy", lambda: events.append("release_all_heavy") or []
    )
    gpu_mod.claim_heavy(app_mod.HEAVY_NAME, failing_unload)

    with pytest.raises(_FakeOutOfMemoryError, match="during inference"):
        app_mod.generate(
            "a prompt",
            "",
            [],
            512,
            512,
            8,
            1.0,
            7,
            {},
            "original",
        )
    assert events == ["unload_pipe", "release_all_heavy"]
    assert gpu_mod.heavy_loaded() == []
