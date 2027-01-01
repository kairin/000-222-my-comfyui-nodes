"""Offline unit tests for Vision Lab face-transfer fixes and cross-tab wiring."""

from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
import types
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "qwen-image-gradio"
LORA_INPUTS_PATH = APP_DIR / "tabs" / "lora_inputs.py"
PHOTO_HISTORY_PATH = APP_DIR / "tabs" / "photo_history.py"
LIVE_CONSOLE_PATH = APP_DIR / "tabs" / "live_console.py"
IDEOGRAM_PATH = APP_DIR / "tabs" / "ideogram.py"
APP_PATH = APP_DIR / "app.py"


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


class _StubComponent:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def change(self, *args, **kwargs):
        return self

    def click(self, *args, **kwargs):
        return self


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_gradio_stub(monkeypatch, upload_dir: Path):
    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = _StubError
    gr_stub.Progress = lambda *args, **kwargs: lambda *a, **kw: None
    gr_stub.update = lambda **kwargs: dict(kwargs)
    gr_stub.on = lambda *args, **kwargs: None

    groups_seen: list[list[str]] = []
    group_stack: list[list[str]] = []
    accordions: list[tuple[tuple, dict]] = []

    class _StubGroup(_StubContext):
        def __enter__(self):
            items: list[str] = []
            group_stack.append(items)
            groups_seen.append(items)
            return self

        def __exit__(self, exc_type, exc, tb):
            group_stack.pop()
            return False

    class _StubAccordion(_StubContext):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            accordions.append((args, kwargs))

    def _make_markdown(*args, **kwargs):
        if group_stack:
            group_stack[-1].append("Markdown")
        return _StubComponent(*args, **kwargs)

    gr_stub.Group = _StubGroup
    gr_stub.Column = _StubContext
    gr_stub.Row = _StubContext
    gr_stub.Accordion = _StubAccordion
    gr_stub.Markdown = _make_markdown
    gr_stub.Gallery = _StubComponent
    gr_stub.Textbox = _StubComponent
    gr_stub.ImageEditor = _StubComponent
    gr_stub.Image = _StubComponent
    gr_stub.Button = _StubComponent
    gr_stub.Number = _StubComponent
    gr_stub.Brush = _StubComponent
    gr_stub.Timer = lambda *args, **kwargs: types.SimpleNamespace(
        tick=lambda *a, **kw: None
    )

    utils_stub = types.ModuleType("gradio.utils")
    utils_stub.get_upload_folder = lambda: str(upload_dir)

    context_stub = types.ModuleType("gradio.context")
    context_stub.LocalContext = types.SimpleNamespace(
        request=types.SimpleNamespace(get=lambda default=None: None)
    )

    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    monkeypatch.setitem(sys.modules, "gradio.utils", utils_stub)
    monkeypatch.setitem(sys.modules, "gradio.context", context_stub)
    return gr_stub, {"groups": groups_seen, "accordions": accordions}


def _install_tabs_common(monkeypatch):
    tabs_pkg = types.ModuleType("tabs")
    tabs_pkg.__path__ = [str(APP_DIR / "tabs")]
    monkeypatch.setitem(sys.modules, "tabs", tabs_pkg)
    common = _load_module(APP_DIR / "tabs" / "common.py", "tabs.common")
    tabs_pkg.common = common
    monkeypatch.setitem(sys.modules, "tabs.common", common)
    return tabs_pkg, common


def _make_exif_rotated_jpeg(path: Path, size=(20, 10), orientation: int = 6) -> Path:
    img = Image.new("RGB", size, (220, 40, 40))
    exif = Image.Exif()
    exif[274] = orientation
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


def _load_lora_inputs(monkeypatch, tmp_path: Path):
    gr_stub, ui_info = _install_gradio_stub(monkeypatch, tmp_path / "uploads")
    tabs_pkg, _ = _install_tabs_common(monkeypatch)
    photo_history = _load_module(PHOTO_HISTORY_PATH, "tabs.photo_history")
    tabs_pkg.photo_history = photo_history
    monkeypatch.setitem(sys.modules, "tabs.photo_history", photo_history)
    lora_inputs = _load_module(LORA_INPUTS_PATH, "tabs.lora_inputs")
    tabs_pkg.lora_inputs = lora_inputs
    monkeypatch.setitem(sys.modules, "tabs.lora_inputs", lora_inputs)
    return lora_inputs, photo_history, gr_stub, ui_info


def test_lora_inputs_background_transposes_exif_orientation_6(monkeypatch, tmp_path):
    lora_inputs, _, _, _ = _load_lora_inputs(monkeypatch, tmp_path)
    photo_path = _make_exif_rotated_jpeg(
        tmp_path / "rotated.jpg", size=(20, 10), orientation=6
    )

    result = lora_inputs.background([(str(photo_path), "caption")])

    assert result is not None
    assert result.mode == "RGBA"
    assert result.size == (10, 20)


def test_lora_inputs_preview_mask_thresholds_identically_to_prepare(
    monkeypatch, tmp_path
):
    lora_inputs, _, _, _ = _load_lora_inputs(monkeypatch, tmp_path)

    mask_img = Image.new("L", (4, 1))
    mask_img.putdata([0, 127, 128, 255])
    mask_path = tmp_path / "gray_mask.png"
    mask_img.save(mask_path)

    preview = lora_inputs.preview_mask(None, str(mask_path))
    assert preview.mode == "L"
    assert list(preview.get_flattened_data()) == [0, 0, 255, 255]

    base = Image.new("RGB", (4, 1), (0, 0, 0))
    prepared_imgs, _ = lora_inputs.prepare(
        "remove", [base], "remove object", None, str(mask_path), (0, 0, 0, 0), None
    )
    red_pixels = [px[0] > 200 for px in prepared_imgs[0].get_flattened_data()]
    assert [v == 255 for v in preview.get_flattened_data()] == [
        False,
        False,
        True,
        True,
    ]
    assert any(red_pixels)


def test_lora_inputs_controls_keeps_markdown_outside_group_and_contracts(
    monkeypatch, tmp_path
):
    lora_inputs, _, _, ui_info = _load_lora_inputs(monkeypatch, tmp_path)

    result = lora_inputs.controls()
    assert len(result) == 8
    assert all("Markdown" not in items for items in ui_info["groups"])

    fake_catalog = {
        "bfs-head": types.SimpleNamespace(repo="alissonerdx/bfs-best-face-swap")
    }
    upd = lora_inputs.updates([("bfs-head", 1.0)], fake_catalog)
    assert len(upd) == 5


@pytest.mark.parametrize(
    ("mode", "kwargs", "expected_tokens"),
    [
        ("", {"ref_count": 0}, ["Width=0, Height=0"]),
        (
            "head",
            {"ref_count": 1, "has_second": True},
            ["Image 1", "Image 2", "Ready", "Width=0, Height=0"],
        ),
        (
            "selective",
            {"ref_count": 1, "has_second": True, "has_mask": True},
            ["Image 1", "Image 2", "Image 3", "Ready", "Width=0, Height=0"],
        ),
        (
            "selective",
            {"ref_count": 1, "has_second": False, "has_mask": False},
            ["Image 1", "Image 2", "Image 3", "Needs", "Width=0, Height=0"],
        ),
        (
            "viggle",
            {"ref_count": 2, "has_second": False},
            ["Image 1", "last image", "Ready", "Width=0, Height=0"],
        ),
        (
            "outfit",
            {"ref_count": 1, "has_second": True},
            ["Image 1", "Image 2", "Ready", "Width=0, Height=0"],
        ),
        (
            "remove",
            {"ref_count": 1, "has_mask": True},
            ["Image 1", "red outline", "Width=0, Height=0"],
        ),
        ("outpaint", {"ref_count": 1}, ["Image 1", "gray border", "Width=0, Height=0"]),
    ],
)
def test_recipe_summary_guidance_and_ratio_tip(
    monkeypatch, tmp_path, mode, kwargs, expected_tokens
):
    lora_inputs, _, _, _ = _load_lora_inputs(monkeypatch, tmp_path)
    text = lora_inputs.recipe_summary(mode, **kwargs)
    for snippet in expected_tokens:
        assert snippet in text


def test_photo_history_upload_allows_workbench_staging_and_rejects_outside(
    monkeypatch, tmp_path
):
    _, photo_history, gr_stub, _ = _load_lora_inputs(monkeypatch, tmp_path)
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    monkeypatch.setenv("LAB_PHOTO_DIR", str(photo_dir))

    staging = Path(tempfile.gettempdir()) / "vision_lab_workbench"
    staging.mkdir(parents=True, exist_ok=True)
    staged_file = staging / "pytest_wb_sample.png"
    outside_file = tmp_path / "outside.png"
    Image.new("RGB", (8, 8), (10, 120, 200)).save(staged_file)
    Image.new("RGB", (8, 8), (200, 10, 20)).save(outside_file)
    try:
        keys = photo_history.upload([str(staged_file)])
        assert len(keys) == 1
        assert len(keys[0]) == 64

        with pytest.raises(gr_stub.Error):
            photo_history.upload([str(outside_file)])

        traversal = staging / ".." / "outside_traversal.png"
        Image.new("RGB", (4, 4), (0, 0, 0)).save(traversal)
        try:
            with pytest.raises(gr_stub.Error):
                photo_history.upload([str(traversal)])
        finally:
            traversal.unlink(missing_ok=True)
    finally:
        staged_file.unlink(missing_ok=True)


def test_live_console_accordion_defaults_closed(monkeypatch, tmp_path):
    _install_gradio_stub(monkeypatch, tmp_path / "uploads")
    _, ui_info = _install_gradio_stub(monkeypatch, tmp_path / "uploads")
    live_console = _load_module(LIVE_CONSOLE_PATH, "live_console_test")

    demo = types.SimpleNamespace(load=lambda *args, **kwargs: None)
    live_console.panel(demo, "owner/model", "0 LoRAs")

    assert any(
        args and args[0] == "Live console" and kwargs.get("open") is False
        for args, kwargs in ui_info["accordions"]
    )


def test_app_groups_preserve_166_tools_and_register_workbench():
    source = APP_PATH.read_text()
    tree = ast.parse(source)
    groups_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "GROUPS" for t in node.targets
        ):
            groups_node = node.value
            break
    assert groups_node is not None
    groups = ast.literal_eval(groups_node)

    assert [label for _, label, _ in groups] == [
        "Generate",
        "Detect & segment",
        "Sort & check",
        "Dataset & train",
    ]
    by_id = {gid: mods for gid, _, mods in groups}
    assert by_id["g-make"] == ["tabs.workbench", "tabs.ideogram"]
    assert by_id["g-find"] == [
        "tabs.yolo26",
        "tabs.sam3_ultra",
        "tabs.sam3_concept",
        "tabs.sam3_multiclass",
        "tabs.relate_anything",
    ]
    assert by_id["g-sort"] == [
        "tabs.dino_similarity",
        "tabs.dino_fewshot",
        "tabs.photo_cull",
        "tabs.face_age",
        "tabs.nsfw_check",
    ]
    assert by_id["g-data"] == ["tabs.dataset", "tabs.yolo_train"]
    assert 'getattr(event, "api_visibility", None) == "private"' in source


def test_ideogram_includes_reference_guidance_note():
    source = IDEOGRAM_PATH.read_text()
    assert "1–5 clean head-and-shoulders refs on a plain backdrop work best" in source
    assert "Image 1 locks output aspect ratio" in source
    assert "Keep Snapback ON" in source


def test_app_generate_opens_exif_rotated_refs_with_open_rgb(monkeypatch, tmp_path):
    _install_gradio_stub(monkeypatch, tmp_path / "uploads")
    tabs_pkg, common = _install_tabs_common(monkeypatch)

    torch_stub = types.ModuleType("torch")
    torch_stub.no_grad = lambda: lambda fn: fn
    torch_stub.inference_mode = _StubContext
    torch_stub.bfloat16 = "bfloat16"
    torch_stub.Tensor = object
    torch_stub.cuda = types.SimpleNamespace(
        is_available=lambda: False, empty_cache=lambda: None, synchronize=lambda: None
    )
    torch_stub.Generator = lambda device: types.SimpleNamespace(
        manual_seed=lambda seed: ("gen", seed)
    )

    qwen_lora_stub = types.ModuleType("qwen_lora")
    qwen_lora_stub.discover = dict

    ui_stub = types.ModuleType("ui_style")
    ui_stub.BRAND = "Vision Lab"

    drive_loras_stub = types.ModuleType("tabs.drive_loras")
    drive_loras_stub.enabled = lambda: False

    gen_stub = types.ModuleType("tabs.generation")

    gpu_stub = types.ModuleType("tabs.gpu")
    import threading

    gpu_stub.HEAVY_LOCK = threading.Lock()
    gpu_stub.is_oom_error = lambda exc: False

    timing_stub = types.ModuleType("tabs.inference_timing")

    class _FakeTiming:
        def stage(self, _name):
            return _StubContext()

        def observe(self, _pipe):
            return _StubContext()

        def step(self, _i, _total):
            return None

        def finish(self):
            return {"Generation total": 0.1}

    timing_stub.Timing = _FakeTiming
    timing_stub.runtime_info = lambda _pipe: {
        "flash_sdp_built": False,
        "flash_sdp_enabled": False,
        "compiled_transformer": False,
    }

    layout_stub = types.ModuleType("tabs.layout")
    layout_stub.load = lambda groups: []
    layout_stub.tools = lambda groups: []
    layout_stub.senders = lambda groups, exclude=(): []

    console_stub = types.ModuleType("tabs.live_console")
    console_stub.log = lambda msg: None
    console_stub.model_source = lambda source: "test"

    photo_history = _load_module(PHOTO_HISTORY_PATH, "tabs.photo_history")
    lora_inputs = _load_module(LORA_INPUTS_PATH, "tabs.lora_inputs")
    photo_events_stub = types.ModuleType("tabs.photo_events")

    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "qwen_lora", qwen_lora_stub)
    monkeypatch.setitem(sys.modules, "ui_style", ui_stub)
    monkeypatch.setitem(sys.modules, "tabs.drive_loras", drive_loras_stub)
    monkeypatch.setitem(sys.modules, "tabs.generation", gen_stub)
    monkeypatch.setitem(sys.modules, "tabs.gpu", gpu_stub)
    monkeypatch.setitem(sys.modules, "tabs.inference_timing", timing_stub)
    monkeypatch.setitem(sys.modules, "tabs.layout", layout_stub)
    monkeypatch.setitem(sys.modules, "tabs.live_console", console_stub)
    monkeypatch.setitem(sys.modules, "tabs.photo_history", photo_history)
    monkeypatch.setitem(sys.modules, "tabs.lora_inputs", lora_inputs)
    monkeypatch.setitem(sys.modules, "tabs.photo_events", photo_events_stub)
    tabs_pkg.common = common
    tabs_pkg.drive_loras = drive_loras_stub
    tabs_pkg.generation = gen_stub
    tabs_pkg.gpu = gpu_stub
    tabs_pkg.inference_timing = timing_stub
    tabs_pkg.layout = layout_stub
    tabs_pkg.live_console = console_stub
    tabs_pkg.photo_history = photo_history
    tabs_pkg.lora_inputs = lora_inputs
    tabs_pkg.photo_events = photo_events_stub

    monkeypatch.setenv("QWEN_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.delenv("LAB_PHOTO_DIR", raising=False)

    app_mod = _load_module(APP_PATH, "_app_exif_test")
    captured = {}

    class _FakePipe:
        def __call__(self, **kwargs):
            captured["image"] = kwargs.get("image")
            return types.SimpleNamespace(images=[Image.new("RGB", (16, 16), (0, 0, 0))])

    monkeypatch.setattr(app_mod, "get_pipe", lambda model: _FakePipe())
    monkeypatch.setattr(app_mod, "apply_text_encoder", lambda pipe, name, src: 0.0)
    monkeypatch.setattr(app_mod, "apply_loras", lambda pipe, picks: "LoRAs: none")
    monkeypatch.setattr(app_mod, "denoise_steps", lambda pipe, steps: int(steps))

    rotated_path = _make_exif_rotated_jpeg(
        tmp_path / "ref_rot6.jpg", size=(24, 12), orientation=6
    )
    app_mod.generate(
        "test prompt",
        "",
        [str(rotated_path)],
        0,
        0,
        4,
        1.0,
        42,
        {},
        progress=lambda *a, **kw: None,
    )

    assert isinstance(captured["image"], Image.Image)
    assert captured["image"].mode == "RGB"
    assert captured["image"].size == (12, 24)
