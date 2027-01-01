"""The Vision Lab tabs inside the Qwen-Image app: each tool on its own tab, one big image model at a time, small model
files kept in LAB_SMALL_MODELS_DIR (the notebook: a Drive folder), and Ideogram's generate path, all without weights."""
import json
from pathlib import Path
from types import SimpleNamespace

import app
import pytest
import torch
from PIL import Image

import ui_style
from tabs import common, gpu, ideogram

yolo26 = pytest.importorskip("tabs.yolo26")   # needs ultralytics (in the app's packages)


def labels(demo, kind):
    return [b.label for b in demo.blocks.values() if b.__class__.__name__ == kind and getattr(b, "label", None)]


def test_tools_are_tabs_inside_groups_with_qwen_image_first():
    demo = app.build()
    blocks = [b for b in demo.blocks.values() if b.__class__.__name__ == "Tab"]
    groups = [b.label for b in blocks if b.id in {g.id for g in app.TOOL_GROUPS}]
    assert groups == ["Generate", "Detect & segment", "Sort & check", "Dataset & train"]
    tools = [b.label for b in blocks
             if b.id in {"qwen", *(t.TAB_ID for t in app.TOOLS)}]   # tools may have sub-tabs (Image / Video) of their own
    assert tools == ["Qwen-Image 2.1", *(t.TAB_LABEL for t in app.TOOLS)]
    for name in ("Ideogram 4.6", "YOLO26", "SAM 3 concepts", "SAM 3 classes", "Similarity", "Few-shot", "Culling",
                 "Face age", "Content & region check"):
        assert name in tools


def test_every_listed_tab_loads_and_follows_the_contract():
    """None is left out (their packages are in the app's environment), and each has the parts tabs/README.md asks for."""
    assert [t.__name__ for t in app.TOOLS] == app.TOOL_MODULES
    ids = [t.TAB_ID for t in app.TOOLS]
    assert len(set(ids)) == len(ids) and "qwen" not in ids
    takes = {t.TAB_ID for t in app.TOOLS if getattr(t, "TAKES_IMAGE", False)}
    assert takes == {"workbench", "ideogram", "yolo", "sam3_ultra", "sam3_concept", "sam3_multiclass", "relate_anything",
                     "dino_fewshot", "face_age", "nsfw_check", "dataset"}
    assert {tab_id for tab_id, _ in app.send_targets(exclude="qwen")} == takes


def test_the_qwen_result_can_be_sent_to_every_tab_that_takes_an_image():
    demo = app.build()
    buttons = [b.value for b in demo.blocks.values() if b.__class__.__name__ == "Button"]
    assert buttons.count("Ideogram 4.6") >= 1 and buttons.count("YOLO26") >= 2   # under Qwen's and Ideogram's results
    assert ("qwen", "Qwen-Image 2.1") in app.send_targets(exclude="ideogram")
    assert all(tab_id != "yolo" for tab_id, _ in app.send_targets(exclude="yolo"))


def test_a_send_opens_the_group_and_the_tab_and_a_gallery_gets_a_list():
    lay = app.layout.Layout(outer=None, inner={}, parts={}, group_of={"ideogram": "g-make", "yolo": "g-find"})
    image, group, tab = app._sender(lay, "ideogram", as_list=True)("x.png")
    assert image == ["x.png"] and group.selected == "g-make" and tab.selected == "ideogram"
    image, group, tab = app._sender(lay, "yolo", as_list=False)("x.png")
    assert image == "x.png" and group.selected == "g-find" and tab.selected == "yolo"
    with pytest.raises(app.gr.Error):
        app._sender(lay, "yolo", as_list=False)(None)


@pytest.fixture
def no_heavy(monkeypatch):
    monkeypatch.setattr(gpu, "_heavy", {})
    yield


def test_loading_qwen_image_frees_ideogram_and_the_other_way_round(no_heavy, monkeypatch):
    freed = []
    gpu.claim_heavy("Ideogram 4.6", lambda: freed.append("ideogram"))

    class Pipe:
        transformer = torch.nn.Linear(1, 1)

    monkeypatch.setattr(app, "_load", lambda path: Pipe())
    monkeypatch.setattr(app, "_pipe", None)
    monkeypatch.setattr(app, "_pipe_model", None)
    app.get_pipe(app.STANDARD)
    assert freed == ["ideogram"] and gpu.heavy_loaded() == ["Qwen-Image"]
    monkeypatch.setattr(app, "unload_pipe", lambda: freed.append("qwen"))
    gpu.claim_heavy("Qwen-Image", app.unload_pipe)   # what get_pipe registered, with the spy
    gpu.claim_heavy("Ideogram 4.6", lambda: None)
    assert freed == ["ideogram", "qwen"] and gpu.heavy_loaded() == ["Ideogram 4.6"]


@pytest.mark.parametrize("env, expect", [({"IDEOGRAM_OFFLOAD": "1"}, True), ({"IDEOGRAM_OFFLOAD": "0"}, False),
                                         ({"QWEN_OFFLOAD": "1"}, True)])
def test_ideogram_offload_follows_the_settings(monkeypatch, env, expect):
    for name in ("IDEOGRAM_OFFLOAD", "QWEN_OFFLOAD"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert ideogram.offload_wanted() is expect


def test_small_model_files_go_to_the_drive_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_SMALL_MODELS_DIR", str(tmp_path / "small"))
    asked = []
    monkeypatch.setattr(yolo26, "attempt_download_asset", lambda path: asked.append(path) or path)
    monkeypatch.setattr(yolo26, "_files", {})
    path = yolo26.weights(yolo26.model_name("segment", "n"))
    assert path == str(tmp_path / "small" / "yolo26" / "yolo26n-seg.pt") and asked == [path]
    calls = []
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: calls.append((repo, kw)) or "dir")
    sizes = {"config.json": 2_000, "model.safetensors": 3_440_000_000}
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, repo, **kw: SimpleNamespace(
        siblings=[SimpleNamespace(rfilename=name, size=size) for name, size in sizes.items()]))
    common.model_repo("facebook/sam3", allow_patterns=["*.json"], revision="abc123")   # 2 kB: kept on Drive, pinned
    assert calls[-1][1]["local_dir"] == tmp_path / "small" / "hf" / "facebook--sam3"
    assert calls[-1][1]["revision"] == "abc123"


def test_a_model_over_the_drive_limit_goes_to_the_runtime_disk(tmp_path, monkeypatch):
    """LAB_DRIVE_MAX_GB (default 1): a bigger download goes to the Hugging Face cache; files already on Drive stay."""
    import huggingface_hub
    monkeypatch.setenv("LAB_SMALL_MODELS_DIR", str(tmp_path / "small"))
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: calls.append(kw) or "dir")
    sizes = {"config.json": 2_000, "model.safetensors": 3_440_000_000}
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, repo, **kw: SimpleNamespace(
        siblings=[SimpleNamespace(rfilename=name, size=size) for name, size in sizes.items()]))
    common.model_repo("facebook/sam3", allow_patterns=["model.safetensors", "*.json"])
    assert "local_dir" not in calls[-1]                       # 3.4 GB > 1 GB: the runtime's disk
    monkeypatch.setenv("LAB_DRIVE_MAX_GB", "4")
    common.model_repo("facebook/sam3", allow_patterns=["model.safetensors", "*.json"])
    assert calls[-1]["local_dir"] == tmp_path / "small" / "hf" / "facebook--sam3"
    monkeypatch.setenv("LAB_DRIVE_MAX_GB", "1")
    (tmp_path / "small" / "hf" / "facebook--sam3").mkdir(parents=True, exist_ok=True)
    (tmp_path / "small" / "hf" / "facebook--sam3" / "config.json").write_text("{}")
    common.model_repo("facebook/sam3", allow_patterns=["model.safetensors", "*.json"])
    assert calls[-1]["local_dir"] == tmp_path / "small" / "hf" / "facebook--sam3"   # already there: keep using it

    def offline(self, repo, **kw):
        raise OSError("offline")
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", offline)
    common.model_repo("org/other", allow_patterns=["*.onnx"])
    assert "local_dir" not in calls[-1]                       # size unknown: not on Drive


def test_yolo_choices_name_the_model_file_and_reject_unknown_ones():
    assert yolo26.model_name("detect", "x") == "yolo26x.pt" and yolo26.model_name("pose", "s") == "yolo26s-pose.pt"
    assert "yolo26m-obb.pt" in yolo26.model_note("obb", "m")
    with pytest.raises(Exception, match="Pick a task"):
        yolo26.model_name("count", "s")


def test_ideogram_generates_and_saves_like_qwen_image(no_heavy, tmp_path, monkeypatch):
    """A fake pipeline: the tab's whole path (inputs, the big-model slot, the text encoder, saving) without weights."""
    seen = {}

    class FakePipe:
        def __call__(self, **kw):
            seen.update(kw)
            return type("Out", (), {"images": [Image.new("RGB", (kw.get("width", 64), kw.get("height", 64)))]})()

    monkeypatch.setattr(ideogram, "_pipe", None)
    monkeypatch.setattr(ideogram, "_load", lambda: (FakePipe(), None))
    monkeypatch.setattr(ideogram, "prepare_encoder", lambda name: ([], torch.zeros(1)))
    monkeypatch.setattr(ideogram, "_use_encoder", lambda pipe, files, fp: 0.0)
    monkeypatch.setenv("QWEN_OUTPUT_DIR", str(tmp_path))
    path, seed, caption, status, history, _ = ideogram.ideogram_generate(
        "a red bicycle", [], 256, 320, 1024, 12, 7, False, True, True, "Stock", [])
    assert Image.open(path).size == (256, 320) and seed == 7 and caption == ""   # no magic prompt without the upsampler
    assert seen["width"] == 256 and seen["num_inference_steps"] == 12 and "reference_images" not in seen
    assert status.startswith("Stock | 256x320 | seed 7") and history[0][0] == path
    assert gpu.heavy_loaded() == ["Ideogram 4.6"]
    rec_path = next(Path(tmp_path).rglob("*-ideogram-s7.json"))
    assert rec_path.with_suffix(".md").is_file()
    record = json.loads(rec_path.read_text())
    assert record["prompt"] == "a red bicycle" and record["encoder"] == "Stock"
    assert "guidance_scale" not in seen and "negative_prompt" not in seen
    result = list(ideogram.ideogram_compare("a red bicycle", [], 256, 320, 1024, 12, 8, False, True, False,
                                            ["Stock"], [], 2.5, "rain"))
    assert len(result[-1][0]) == 1
    assert seen["guidance_scale"] == 2.5 and seen["negative_prompt"] == "rain"


def test_ideogram_refuses_an_empty_prompt_and_too_many_images():
    with pytest.raises(Exception, match="Write a prompt"):
        ideogram._inputs(" ", [], 1024, 1024, 1024, 0, False)
    with pytest.raises(Exception, match="At most"):
        ideogram._inputs("x", ["a.png"] * (ideogram.MAX_REFS + 1), 1024, 1024, 1024, 0, False)


def test_the_design_has_one_theme_and_the_helpers_the_tabs_use():
    assert ui_style.THEME is not None and ".sl-status" in ui_style.CSS
    for helper in ("brand_bar", "tool_header", "status", "note", "label", "run_button", "send_row"):
        assert callable(getattr(ui_style, helper))
