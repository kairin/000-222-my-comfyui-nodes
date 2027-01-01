"""The app's model choice: the standard Qwen-Image-2.1 or a variant such as Turbo (fakes on the CPU, no model)."""
import json

import app
import pytest
import torch
from PIL import Image

TURBO = "Fast (8 steps)"   # a [name] variant of the model list (made-up name)


class FakeTransformer:
    def state_dict(self):
        return {"blocks.0.attn.to_q.weight": None}


class FakePipe:
    """Records what the app asks of a pipeline. config like diffusers: Turbo's model_index.json has sample_sigmas."""

    def __init__(self, path, sigmas=None):
        self.path, self.config, self.transformer = path, {"sample_sigmas": sigmas}, FakeTransformer()
        self.hooks_removed, self.kwargs = False, None

    def remove_all_hooks(self):
        self.hooks_removed = True

    def __call__(self, **kw):
        self.kwargs = kw
        for i in range(len(self.config["sample_sigmas"] or []) or kw["num_inference_steps"]):
            kw["callback_on_step_end"](self, i, None, {})
        return type("Out", (), {"images": [Image.new("RGB", (8, 8))]})()

    def disable_lora(self):
        pass


@pytest.fixture
def variants(monkeypatch):
    loads = []

    def load(path):
        loads.append(path)
        return FakePipe(path, [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3] if path == "/m/pipeline-turbo" else None)

    monkeypatch.setattr(app, "MODEL_DIR", "/m/pipeline")
    monkeypatch.setattr(app, "MODEL_VARIANTS", {TURBO: "/m/pipeline-turbo"})
    monkeypatch.setattr(app, "_load", load)
    monkeypatch.setattr(app, "_pipe", None)
    monkeypatch.setattr(app, "_pipe_model", None)
    monkeypatch.setattr(app, "_loaded", {})
    return loads


def test_choices_list_the_standard_model_first(variants):
    assert app.model_choices() == [app.STANDARD, TURBO]
    assert app.model_dir(TURBO) == "/m/pipeline-turbo" and app.model_dir(app.STANDARD) == "/m/pipeline"


def test_one_pipeline_at_a_time_and_switching_frees_the_old_one(variants):
    standard = app.get_pipe(app.STANDARD)
    assert app.get_pipe(app.STANDARD) is standard and variants == ["/m/pipeline"]   # loaded once
    app._loaded["some lora"] = {}
    turbo = app.get_pipe(TURBO)
    assert turbo.path == "/m/pipeline-turbo" and standard.hooks_removed
    assert app._loaded == {}, "LoRAs of the old pipeline are forgotten; they load again into the new one"
    assert app.get_pipe("a model that is gone").path == "/m/pipeline"   # an unknown name = the standard model
    assert variants == ["/m/pipeline", "/m/pipeline-turbo", "/m/pipeline"]


def test_steps_follow_a_saved_schedule_else_the_setting():
    assert app.denoise_steps(FakePipe("/t", [1.0] * 8), 40) == 8
    assert app.denoise_steps(FakePipe("/s"), "40") == 40
    assert app.denoise_steps(object(), 12) == 12   # a pipeline without a config


@pytest.fixture
def run(variants, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "OUT_DIR", tmp_path)
    cpu_generator = torch.Generator
    monkeypatch.setattr(app.torch, "Generator", lambda *_: cpu_generator())   # the app asks for "cuda"
    seen = []

    def go(model):
        seen.clear()
        _img, status = app.generate("a cat", "", None, 8, 8, 40, 1.0, 7, {}, "original", model,
                                    progress=lambda frac, desc="": seen.append(desc))
        meta = json.loads(max(tmp_path.rglob("*.json")).read_text())
        import shutil
        for p in tmp_path.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        return status, meta, seen

    return go


def test_turbo_runs_its_8_step_schedule_and_says_so(run):
    status, meta, progress = run(TURBO)
    assert meta["model"] == TURBO and meta["steps"] == 8
    assert status.startswith(f"{TURBO} | 8 steps | ")
    assert progress[-1] == "Step 8/8", "the progress bar counts Turbo's real steps, not the Steps setting"


def test_the_standard_model_uses_the_steps_setting(run):
    _status, meta, progress = run(app.STANDARD)
    assert meta["model"] == app.STANDARD and meta["steps"] == 40 and progress[-1] == "Step 40/40"


@pytest.mark.parametrize("variants_env, visible", [({}, False), ({TURBO: "/m/pipeline-turbo"}, True)])
def test_the_model_choice_shows_only_when_there_is_a_variant(monkeypatch, variants_env, visible):
    monkeypatch.setattr(app, "MODEL_VARIANTS", variants_env)
    demo = app.build()
    radios = [b for b in demo.blocks.values() if b.__class__.__name__ == "Radio" and b.label.startswith("Model")]
    assert len(radios) == 1 and radios[0].visible is visible
    assert [c[0] for c in radios[0].choices] == [app.STANDARD, *variants_env]


def test_timing_records_reuse_and_runtime_flags(run):
    _, cold, _ = run(app.STANDARD)
    status, warm, _ = run(app.STANDARD)
    assert "Model loading" in cold["timings_seconds"]
    assert warm["runtime"]["model_reused"] and "Model reuse" in status
    assert "flash_sdp_built" in warm["runtime"]
    assert warm["timings_seconds"]["Generation total"] >= 0


def test_measure_stages_and_restore_on_error(monkeypatch):
    from types import SimpleNamespace

    from tabs import inference_timing

    monkeypatch.setattr(inference_timing, "now", iter(range(20)).__next__)
    timer = inference_timing.Timing()

    def identity(value):
        return value

    pipe = SimpleNamespace(encode_prompt=identity, transformer=SimpleNamespace(forward=identity),
                           vae=SimpleNamespace(decode=identity))
    with pytest.raises(ValueError), timer.observe(pipe):
        assert pipe.encode_prompt(1) == 1
        pipe.encode_prompt(2)
        for step in range(1, 4):
            pipe.transformer.forward(step)
            timer.step(step, 3)
        pipe.vae.decode(0)
        raise ValueError
    assert timer.seconds == {"Prompt encoding": 2, "Denoising": 1, "VAE decoding": 1}
    assert pipe.encode_prompt is pipe.transformer.forward is pipe.vae.decode is identity


def test_qwen_history_keeps_reference_and_resolved_settings(variants, tmp_path, monkeypatch):
    photos = tmp_path / "Photos"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    monkeypatch.setenv("LAB_PHOTO_DIR", str(photos))
    monkeypatch.setattr(app, "OUT_DIR", tmp_path)
    cpu_generator = torch.Generator
    monkeypatch.setattr(app.torch, "Generator", lambda *_: cpu_generator())
    src = tmp_path / "source.png"
    Image.new("RGBA", (8, 8), (255, 0, 0, 128)).save(src)
    app.generate("test", "", [(str(src), None)], 8, 8, 40, 1.0, 7, {}, "original", TURBO,
                 progress=lambda *a, **kw: None)
    receipt, = photos.glob("*/stages/qwen/*/stage.json")
    data = json.loads(receipt.read_text())
    assert data["inputs"] == [data["photo"]]
    assert data["settings"]["steps"] == 8 and data["settings"]["seed"] == 7
    assert (photos / data["photo"] / "original.png").read_bytes() == src.read_bytes()
