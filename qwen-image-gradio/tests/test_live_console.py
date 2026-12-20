import asyncio

import gradio as gr
import pytest

import app
from tabs import live_console as console


def test_console_above_tabs_and_session_isolation():
    demo = app.build()
    components = demo.config["components"]
    types = [item["type"] for item in components]
    assert next(
        i
        for i, item in enumerate(components)
        if item["props"].get("elem_id") == "lab-console"
    ) < types.index("tabs")

    async def call(name, session="one", inputs=None):
        event = next(
            i for i, ev in demo.fns.items() if ev.fn and ev.fn.__name__ == name
        )
        result = await demo.process_api(
            event,
            inputs or [],
            request=gr.Request(session_hash=session),
            session_hash=session,
        )
        return result["data"][0]

    async def check():
        await call("do_rescan", inputs=[None])
        assert "✓ Refreshed" in await call("refresh")
        assert not await call("refresh", "two")
        await call("_clear")
        assert not await call("refresh")

    asyncio.run(check())


def test_stream_and_failure_hide_sensitive_data(monkeypatch):
    monkeypatch.setattr(console, "_session", lambda: "stream")

    def generate(prompt):
        yield 1
        raise ValueError(prompt)

    stream = console.watch(generate, "Tool")("private prompt")
    assert next(stream) == 1
    with pytest.raises(ValueError):
        next(stream)
    assert "ValueError" in console._read()
    assert "private prompt" not in console._read()
    console._clear()


def test_colab_pipeline_is_reported_without_cache_lookup(tmp_path):
    pipeline = tmp_path / "pipeline"
    pipeline.mkdir()
    assert console.model_source(str(pipeline)) == f"Local folder · {pipeline}"


def test_remote_server_and_linked_colab_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(console.socket, "gethostname", lambda: "remote-gpu")
    monkeypatch.setattr(console, "gpu_status", lambda: "GPU 0 · test")
    drive = tmp_path / "drive"
    drive.mkdir()
    (tmp_path / "vae").symlink_to(drive)
    (drive / "config.json").write_text("{}")
    (drive / "model.safetensors").write_bytes(b"x")
    report = console.diagnostics(str(tmp_path))
    assert "Gradio server · remote-gpu" in report
    assert "✓ Found (1/1)" in report and str(drive) in report
    assert "No weights" in report


def test_cached_snapshot_checks_each_shard(tmp_path, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--owner--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text("a" * 40)
    root = repo / "snapshots" / ("a" * 40)
    assert console.model_path("owner/model") == root
    root.mkdir(parents=True)
    (root / "model.safetensors.index.json").write_text(
        '{"weight_map":{"a":"1.safetensors","b":"2.safetensors"}}'
    )
    (root / "1.safetensors").write_bytes(b"x")
    assert console.component_status(root) == "Incomplete (1/2)"
