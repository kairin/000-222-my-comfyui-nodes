"""Offline unit tests for live_console observability, redaction, and VRAM controls."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

LIVE_CONSOLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "qwen-image-gradio"
    / "tabs"
    / "live_console.py"
)


class _StubError(Exception):
    pass


class _StubContext:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _StubButton:
    def __init__(self, label, **kwargs):
        self.label = label
        self.kwargs = kwargs
        self.clicks = []

    def click(self, fn, **kwargs):
        self.clicks.append((fn, kwargs))
        return self


class _StubTimer:
    def __init__(self, interval):
        self.interval = interval
        self.ticks = []

    def tick(self, fn, **kwargs):
        self.ticks.append((fn, kwargs))
        return self


def _load_live_console(monkeypatch, session_hash: str | None = "sess-1"):
    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = _StubError
    buttons: list[_StubButton] = []
    timers: list[_StubTimer] = []
    rows: list[list[str]] = []
    current_row: list[str] | None = None

    class _StubRow(_StubContext):
        def __enter__(self):
            nonlocal current_row
            current_row = []
            rows.append(current_row)
            return self

        def __exit__(self, exc_type, exc, tb):
            nonlocal current_row
            current_row = None
            return False

    def _make_button(label, **kwargs):
        btn = _StubButton(label, **kwargs)
        buttons.append(btn)
        if current_row is not None:
            current_row.append(label)
        return btn

    def _make_timer(interval):
        timer = _StubTimer(interval)
        timers.append(timer)
        return timer

    gr_stub.Accordion = _StubContext
    gr_stub.Row = _StubRow
    gr_stub.Textbox = lambda *args, **kwargs: object()
    gr_stub.Button = _make_button
    gr_stub.Timer = _make_timer

    context_stub = types.ModuleType("gradio.context")
    req = types.SimpleNamespace(session_hash=session_hash) if session_hash else None
    local_ctx = types.SimpleNamespace(
        request=types.SimpleNamespace(get=lambda default=None: req)
    )
    context_stub.LocalContext = local_ctx

    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    monkeypatch.setitem(sys.modules, "gradio.context", context_stub)

    spec = importlib.util.spec_from_file_location(
        "_vision_lab_live_console_test", LIVE_CONSOLE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, gr_stub, {"buttons": buttons, "timers": timers, "rows": rows}


def test_gr_error_appears_sanitized(monkeypatch):
    console, gr, _ = _load_live_console(monkeypatch)

    def fail():
        raise gr.Error("Enter a single visible folder name.")

    with pytest.raises(gr.Error):
        console.watch(fail, "Rename folder")()

    output = console._read()
    assert "✗ Rename folder · Error · Enter a single visible folder name." in output
    assert console.active_summary() == ""


def test_gr_error_redacts_secrets_collapses_whitespace_and_truncates(monkeypatch):
    console, gr, _ = _load_live_console(monkeypatch)

    hf_token = "hf_" + "secret1234567890"
    ghp_token = "ghp_" + "fake12345678901234567890"
    pat_token = "github_pat_" + "fake1234567890"
    live_url = "https://" + "abc123.gradio" + ".live/api/predict?x=1"

    def fail():
        raise gr.Error(
            f"Bad\n  auth\t{hf_token}   {ghp_token}\n{pat_token} via {live_url} "
            + ("detail " * 40)
        )

    with pytest.raises(gr.Error):
        console.watch(fail, "Upload")()

    output = console._read()
    assert hf_token not in output
    assert ghp_token not in output
    assert pat_token not in output
    assert live_url not in output
    assert "[redacted]" in output

    error_line = next(
        line for line in output.splitlines() if "✗ Upload · Error · " in line
    )
    detail = error_line.split("✗ Upload · Error · ", 1)[1]
    assert "\n" not in detail
    assert "\t" not in detail
    assert "  " not in detail
    assert len(detail) <= 160


def test_non_gradio_exception_hides_sensitive_message(monkeypatch):
    console, _, _ = _load_live_console(monkeypatch)

    def generate(prompt):
        yield "frame"
        raise ValueError(prompt)

    stream = console.watch(generate, "Tool")("private prompt")
    assert next(stream) == "frame"
    with pytest.raises(ValueError):
        next(stream)

    output = console._read()
    assert "✗ Tool · ValueError · see tool error" in output
    assert "private prompt" not in output
    assert console.active_summary() == ""


def test_generator_exit_logs_cancelled_and_clears_active(monkeypatch):
    console, _, _ = _load_live_console(monkeypatch)

    def generate():
        yield 1
        yield 2

    stream = console.watch(generate, "Ideogram")()
    assert next(stream) == 1
    assert "Running: Ideogram (" in console.active_summary()

    stream.close()

    output = console._read()
    assert "⏹ Ideogram · cancelled · " in output
    assert console.active_summary() == ""
    assert "sess-1" not in console._active


def test_active_summary_tracks_running_jobs_and_clears_after_completion(monkeypatch):
    console, _, _ = _load_live_console(monkeypatch)
    clock = [100.0]
    monkeypatch.setattr(console.time, "monotonic", lambda: clock[0])

    assert console.active_summary() == ""
    seen: list[str] = []

    def inner():
        clock[0] = 115.0
        seen.append(console.active_summary())
        return "done"

    def outer():
        clock[0] = 112.0
        seen.append(console.active_summary())
        return console.watch(inner, "Inner")()

    assert console.watch(outer, "Outer")() == "done"
    assert seen == [
        "Running: Outer (12s)",
        "Running: Outer (15s), Inner (3s)",
    ]
    assert console.active_summary() == ""
    assert console.active_summary("other-session") == ""
    assert console._active == {}


def test_friendly_label_mappings(monkeypatch):
    console, _, _ = _load_live_console(monkeypatch)

    assert console.friendly_label(lambda: None, "<lambda>") == "action"
    assert console.friendly_label(lambda: None, "lambda") == "action"
    assert console.friendly_label(lambda: None, "Custom action") == "Custom action"

    def batch():
        return None

    batch.__module__ = "tabs.ideogram"
    assert console.friendly_label(batch, "batch") == "Ideogram 4.6"

    def other():
        return None

    other.__module__ = "tabs.resize"
    assert console.friendly_label(other, "Resize") == "Resize"


def test_free_vram_logs_freed_empty_and_error(monkeypatch):
    console, _, _ = _load_live_console(monkeypatch)

    tabs_pkg = types.ModuleType("tabs")
    gpu_stub = types.ModuleType("tabs.gpu")
    calls = []

    def release_loaded():
        calls.append("loaded")
        return ["Qwen-Image", "Ideogram"]

    gpu_stub.release_all_heavy = release_loaded
    tabs_pkg.gpu = gpu_stub
    monkeypatch.setitem(sys.modules, "tabs", tabs_pkg)
    monkeypatch.setitem(sys.modules, "tabs.gpu", gpu_stub)

    out1 = console._free_vram()
    assert calls == ["loaded"]
    assert "✓ Freed VRAM (Qwen-Image, Ideogram)" in out1

    def release_empty():
        calls.append("empty")
        return []

    gpu_stub.release_all_heavy = release_empty
    out2 = console._free_vram()
    assert calls == ["loaded", "empty"]
    assert "✓ VRAM cache cleared (no heavy models loaded)" in out2

    def release_fail():
        raise RuntimeError("boom")

    gpu_stub.release_all_heavy = release_fail
    out3 = console._free_vram()
    assert "✗ Free VRAM · RuntimeError" in out3
    assert "boom" not in out3


def test_panel_places_buttons_in_row_and_includes_active_summary(monkeypatch):
    console, _, ui = _load_live_console(monkeypatch)
    monkeypatch.setattr(console, "gpu_status", lambda: "GPU 0 · test")
    monkeypatch.setattr(console, "cache_status", lambda _repo: "cache ok")

    demo = types.SimpleNamespace(load=lambda *args, **kwargs: None)
    console.panel(demo, "owner/model", "0 LoRAs")

    assert ui["rows"] == [["Clear console", "Free VRAM"]]
    free_btn = next(btn for btn in ui["buttons"] if btn.label == "Free VRAM")
    assert len(free_btn.clicks) == 1
    fn, kwargs = free_btn.clicks[0]
    assert fn is console._free_vram
    assert kwargs["queue"] is False
    assert kwargs["api_visibility"] == "private"

    refresh_fn = ui["timers"][0].ticks[0][0]
    clock = [50.0]
    monkeypatch.setattr(console.time, "monotonic", lambda: clock[0])

    def job():
        clock[0] = 92.0
        _, status = refresh_fn()
        assert "Running: Ideogram 4.6 (42s)" in status
        assert "cache ok" in status
        assert "GPU 0 · test" in status

    job.__name__ = "batch"
    job.__module__ = "tabs.ideogram"
    console.watch(job, "batch")()


def test_friendly_label_ideogram_variants(monkeypatch):
    console, _, _ = _load_live_console(monkeypatch)

    def batch_with_selection():
        return None

    batch_with_selection.__module__ = "tabs.ideogram"
    assert (
        console.friendly_label(batch_with_selection, "batch with selection")
        == "Ideogram 4.6"
    )

    def compare_batch():
        return None

    compare_batch.__module__ = "tabs.ideogram"
    assert console.friendly_label(compare_batch, "compare batch") == (
        "Ideogram 4.6 compare"
    )


def test_free_vram_skips_when_generation_in_progress(monkeypatch):
    console, _, _ = _load_live_console(monkeypatch)

    tabs_pkg = types.ModuleType("tabs")
    gpu_stub = types.ModuleType("tabs.gpu")
    calls = []

    def try_release_busy():
        calls.append("try_busy")
        return False, []

    def should_not_call_release():
        calls.append("release")
        return ["Qwen-Image"]

    gpu_stub.try_release_all_heavy = try_release_busy
    gpu_stub.release_all_heavy = should_not_call_release
    tabs_pkg.gpu = gpu_stub
    monkeypatch.setitem(sys.modules, "tabs", tabs_pkg)
    monkeypatch.setitem(sys.modules, "tabs.gpu", gpu_stub)

    output = console._free_vram()
    assert calls == ["try_busy"]
    assert "⏳ Free VRAM skipped · generation in progress" in output
    assert "Freed VRAM" not in output


def test_sanitize_error_text_redacts_authenticated_url(monkeypatch):
    console, _, _ = _load_live_console(monkeypatch)

    auth_url = "https://" + "user" + ":" + "pass" + "@example.com/secret"
    sanitized = console._sanitize_error_text(f"Fetch failed at {auth_url} (status 401)")
    assert auth_url not in sanitized
    assert "user" not in sanitized
    assert "pass" not in sanitized
    assert "Fetch failed at [redacted] (status 401)" == sanitized


def test_generator_close_after_request_context_cleared_logs_cancelled(monkeypatch):
    console, _, _ = _load_live_console(monkeypatch)
    current_req = [types.SimpleNamespace(session_hash="sess-1")]
    monkeypatch.setattr(
        sys.modules["gradio.context"].LocalContext,
        "request",
        types.SimpleNamespace(get=lambda default=None: current_req[0]),
    )

    def generate():
        yield "part-1"
        yield "part-2"

    stream = console.watch(generate, "Ideogram")()
    assert next(stream) == "part-1"

    # Simulate Gradio clearing the request context before closing the generator.
    current_req[0] = None
    stream.close()

    assert console._active == {}
    current_req[0] = types.SimpleNamespace(session_hash="sess-1")
    output = console._read()
    assert "▶ Ideogram" in output
    assert "⏹ Ideogram · cancelled · " in output
    assert console.active_summary() == ""
