"""Offline unit tests for the Batch photo prep tab UI and app.py wiring."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "qwen-image-gradio"
APP_PATH = APP_DIR / "app.py"
TAB_PATH = APP_DIR / "tabs" / "patient_workflow.py"


class _StubError(Exception):
    pass


class _StubComponent:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.events: list[tuple[str, object, dict]] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def _record(self, event_name, fn=None, inputs=None, outputs=None, **kwargs):
        merged = dict(kwargs)
        if inputs is not None:
            merged["inputs"] = inputs
        if outputs is not None:
            merged["outputs"] = outputs
        self.events.append((event_name, fn, merged))
        return self

    def click(self, fn=None, inputs=None, outputs=None, **kwargs):
        return self._record("click", fn, inputs, outputs, **kwargs)

    def change(self, fn=None, inputs=None, outputs=None, **kwargs):
        return self._record("change", fn, inputs, outputs, **kwargs)

    def select(self, fn=None, inputs=None, outputs=None, **kwargs):
        return self._record("select", fn, inputs, outputs, **kwargs)

    def input(self, fn=None, inputs=None, outputs=None, **kwargs):
        return self._record("input", fn, inputs, outputs, **kwargs)

    def success(self, fn=None, inputs=None, outputs=None, **kwargs):
        return self._record("success", fn, inputs, outputs, **kwargs)


def _install_gradio_stubs(monkeypatch):
    """Install lightweight gradio and ui_style stubs for offline tab tests."""
    created_buttons: list[_StubComponent] = []
    created_images: list[_StubComponent] = []
    created_events: list[tuple[str, object, dict]] = []
    group_markdowns: list[_StubComponent] = []
    group_depth = 0

    class _Rec(_StubComponent):
        def _record(self, event_name, fn=None, inputs=None, outputs=None, **kwargs):
            created_events.append((event_name, fn, kwargs))
            return super()._record(event_name, fn, inputs, outputs, **kwargs)

    class _Blocks(_Rec):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.fns = {}
            self.load = _Rec("load")

    class _Group(_Rec):
        def __enter__(self):
            nonlocal group_depth
            group_depth += 1
            return self

        def __exit__(self, exc_type, exc, tb):
            nonlocal group_depth
            group_depth -= 1
            return False

    class _Tabs(_Rec):
        def __init__(self, *args, selected=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.selected = selected

    def _make_button(*args, **kwargs):
        btn = _Rec(*args, **kwargs)
        created_buttons.append(btn)
        return btn

    def _make_image(*args, **kwargs):
        img = _Rec(*args, **kwargs)
        created_images.append(img)
        return img

    def _make_markdown(*args, **kwargs):
        md = _Rec(*args, **kwargs)
        if group_depth > 0:
            group_markdowns.append(md)
        return md

    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = _StubError
    gr_stub.SelectData = type("SelectData", (), {"__init__": lambda self, index=0: setattr(self, "index", index)})
    gr_stub.Accordion = _Rec
    gr_stub.Blocks = _Blocks
    gr_stub.Button = _make_button
    gr_stub.Checkbox = _Rec
    gr_stub.CheckboxGroup = _Rec
    gr_stub.Column = _Rec
    gr_stub.Dataframe = _Rec
    gr_stub.Dropdown = _Rec
    gr_stub.File = _Rec
    gr_stub.Gallery = _Rec
    gr_stub.Group = _Group
    gr_stub.HTML = _Rec
    gr_stub.Image = _make_image
    gr_stub.Markdown = _make_markdown
    gr_stub.Number = _Rec
    gr_stub.Progress = lambda: (lambda *a, **k: None)
    gr_stub.Radio = _Rec
    gr_stub.Row = _Rec
    gr_stub.Slider = _Rec
    gr_stub.State = _Rec
    gr_stub.Tab = _Rec
    gr_stub.Tabs = _Tabs
    gr_stub.Textbox = _Rec
    gr_stub.on = lambda triggers, fn, inputs=None, outputs=None, **kw: created_events.append(("on", fn, kw))
    gr_stub.render = lambda *a, **k: (lambda fn: fn)
    gr_stub.update = lambda **kwargs: kwargs

    ui_stub = types.ModuleType("ui_style")
    ui_stub.BRAND = "Vision Lab"
    ui_stub.brand_bar = lambda *a, **k: _Rec(*a, **k)
    ui_stub.tool_header = lambda *a, **k: _Rec(*a, **k)
    ui_stub.status = lambda value="Ready.": _make_markdown(value, elem_classes=["sl-status"])
    ui_stub.note = lambda value="": _make_markdown(value, elem_classes=["sl-note"])
    ui_stub.label = lambda text="": _Rec(text)
    ui_stub.run_button = lambda text: _make_button(text, variant="primary", elem_classes=["sl-run"])
    ui_stub.send_row = lambda targets: {}
    ui_stub.generation_row = lambda prefix: (_make_button("Generate", variant="primary"), _make_button("Settings"), _Rec())
    ui_stub.bind_settings = lambda *a, **k: None
    ui_stub.guidance_inputs = lambda: (_Rec(), _Rec())

    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    monkeypatch.setitem(sys.modules, "ui_style", ui_stub)
    if str(APP_DIR) not in sys.path:
        monkeypatch.syspath_prepend(str(APP_DIR))

    return types.SimpleNamespace(
        gr=gr_stub,
        ui=ui_stub,
        buttons=created_buttons,
        images=created_images,
        events=created_events,
        group_markdowns=group_markdowns,
    )


def _load_patient_workflow(monkeypatch):
    stubs = _install_gradio_stubs(monkeypatch)
    # Remove any cached module copy so it binds to the stubbed gradio/ui_style.
    sys.modules.pop("tabs.patient_workflow", None)
    import tabs.patient_workflow as pw

    return pw, stubs


def _load_module_from_path(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_stub_backends():
    """Deterministic offline backends: one clean adult photo and one flagged photo."""
    released: list[str] = []

    def detect_people(img: Image.Image):
        w, h = img.size
        return [[int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.95)]]

    def detect_faces_age(img: Image.Image):
        w, h = img.size
        px = img.getpixel((0, 0))
        age = 68.0 if px[0] > 200 else 71.0
        return {
            "faces": [
                {
                    "box": [int(w * 0.3), int(h * 0.12), int(w * 0.35), int(h * 0.28)],
                    "age_years": age,
                }
            ]
        }

    def detect_anatomy(img: Image.Image, threshold: float = 0.30):
        px = img.getpixel((0, 0))
        if px[0] > 200 and threshold <= 0.72:
            w, h = img.size
            return [
                {
                    "class": "MALE_BREAST_EXPOSED",
                    "score": 0.72,
                    "box": [int(w * 0.25), int(h * 0.4), int(w * 0.75), int(h * 0.7)],
                }
            ]
        return []

    def segment_subject(img: Image.Image, target_person_box=None):
        mask = Image.new("L", img.size, 0)
        w, h = img.size
        for y in range(int(h * 0.1), int(h * 0.95)):
            for x in range(int(w * 0.2), int(w * 0.8)):
                mask.putpixel((x, y), 255)
        return mask

    def generate_output(base_img: Image.Image, recipe: dict, mask_image=None, reference_image=None):
        size = tuple(recipe.get("size") or (256, 320))
        return Image.new("RGB", size, (180, 190, 200))

    return {
        "detect_people": detect_people,
        "detect_faces_age": detect_faces_age,
        "detect_anatomy": detect_anatomy,
        "segment_subject": segment_subject,
        "generate_output": generate_output,
        "release_people": lambda: (released.append("people"), ["people_stub"])[1],
        "release_faces_age": lambda: (released.append("faces_age"), ["faces_age_stub"])[1],
        "release_anatomy": lambda: (released.append("anatomy"), ["anatomy_stub"])[1],
        "release_segment": lambda: (released.append("segment"), ["segment_stub"])[1],
        "release_generator": lambda: (released.append("generator"), ["generator_stub"])[1],
        "free_vram": lambda: ["vram"],
    }


def test_module_contract_and_build_hygiene(monkeypatch):
    pw, stubs = _load_patient_workflow(monkeypatch)

    assert pw.TAB_ID == "patient_workflow"
    assert pw.TAB_LABEL == "Batch photo prep"
    assert pw.TAKES_IMAGE is False

    parts = pw.build()
    assert "run_state" in parts
    assert "open_wb_btn" in parts

    primary_buttons = [b for b in stubs.buttons if b.kwargs.get("variant") == "primary"]
    assert len(primary_buttons) == 1
    assert primary_buttons[0].kwargs.get("elem_classes") == ["sl-run"]
    assert all("object_fit" not in img.kwargs for img in stubs.images)
    assert stubs.group_markdowns == []

    # AST hygiene check: never pass object_fit= to gr.Image.
    tree = ast.parse(TAB_PATH.read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "gr"
            and node.func.attr == "Image"
        ):
            assert all(kw.arg != "object_fit" for kw in node.keywords)


def test_patient_batch_pass_fails_closed_without_consent_or_files(monkeypatch, tmp_path):
    pw, stubs = _load_patient_workflow(monkeypatch)
    photo = tmp_path / "patient.png"
    Image.new("RGB", (400, 500), (40, 120, 40)).save(photo)

    with pytest.raises(stubs.gr.Error, match="consent"):
        pw.patient_batch_pass(
            [str(photo)],
            False,
            55,
            "isolate_elderly",
            True,
            0.30,
            ["passport_sg"],
            "plain shirt",
            "dry_run",
            False,
        )

    for empty_files in (None, []):
        with pytest.raises(stubs.gr.Error, match="Upload at least one"):
            pw.patient_batch_pass(
                empty_files,
                True,
                55,
                "isolate_elderly",
                True,
                0.30,
                ["passport_sg"],
                "plain shirt",
                "dry_run",
                False,
            )


def test_patient_generate_approved_fails_closed_on_missing_state_or_consent(monkeypatch):
    pw, stubs = _load_patient_workflow(monkeypatch)

    with pytest.raises(stubs.gr.Error, match="batch pass first"):
        pw.patient_generate_approved(["item-1"], "plain shirt", "dry_run", None)

    with pytest.raises(stubs.gr.Error, match="Consent"):
        pw.patient_generate_approved(
            ["item-1"],
            "plain shirt",
            "dry_run",
            {"run_id": "r1", "output_dir": "/tmp/x", "config": {"consent_confirmed": False}, "items": []},
        )


def test_pass_1_and_pass_2_dry_run_round_trip(monkeypatch, tmp_path):
    pw, _stubs = _load_patient_workflow(monkeypatch)
    import tabs.batch_photo_pipeline as bpp

    stub_backends = _make_stub_backends()
    monkeypatch.setattr(bpp, "default_vision_lab_backends", lambda generator_backend="dry_run": stub_backends)

    clean_photo = tmp_path / "clean.png"
    flagged_photo = tmp_path / "flagged.png"
    Image.new("RGB", (400, 500), (40, 140, 60)).save(clean_photo)
    Image.new("RGB", (400, 500), (240, 40, 40)).save(flagged_photo)

    requested = ["passport_sg", "portrait_upper", "side_left"]
    rows, review_gallery, approve_update, output_gallery, stage_log, status_text, state = pw.patient_batch_pass(
        [str(clean_photo), str(flagged_photo)],
        True,
        55,
        "isolate_elderly",
        True,
        0.30,
        requested,
        "",
        "dry_run",
        False,
    )

    assert len(rows) == 2
    assert all(len(row) == len(pw.TABLE_HEADERS) for row in rows)
    assert any(row[2] == "triage_pass" for row in rows)
    assert any(row[2] == "review_required" for row in rows)
    assert len(review_gallery) >= 2
    assert len(output_gallery) == 2  # both items get non-generative passport_sg in Pass 1
    assert "triage" in stage_log.lower()
    assert "Pass 1 complete" in status_text
    assert state["config"]["consent_confirmed"] is True
    # Ensure run_state is strictly JSON-serializable.
    json.dumps(state)

    approve_choices = approve_update["choices"]
    flagged_id = next(row[0] for row in rows if row[2] == "review_required")
    assert any(val == flagged_id for _, val in approve_choices)

    rows2, _rev2, _app2, output_gallery2, stage_log2, status_text2, state2 = pw.patient_generate_approved(
        [flagged_id],
        "Plain dark collar shirt",
        "dry_run",
        state,
    )

    assert all(row[2] == "completed" for row in rows2)
    assert len(output_gallery2) > len(output_gallery)
    assert "generate_outputs" in stage_log2
    assert "Stage 3 complete" in status_text2
    json.dumps(state2)


def test_app_registers_patient_workflow_and_wires_open_wb_btn(monkeypatch, tmp_path):
    source = APP_PATH.read_text()
    tree = ast.parse(source)
    groups_node = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "GROUPS" for t in node.targets)
    )
    groups = ast.literal_eval(groups_node)
    assert groups[0][0] == "g-make"
    assert "tabs.patient_workflow" in groups[0][2]
    assert groups[0][2].index("tabs.patient_workflow") > groups[0][2].index("tabs.ideogram")

    # Exercise the wired open_wb_btn handler with stubs.
    stubs = _install_gradio_stubs(monkeypatch)
    gr_stub = stubs.gr

    class _FakePathModule:
        @staticmethod
        def path_of(item):
            if isinstance(item, dict):
                return item.get("path") or item.get("name")
            return item

        @staticmethod
        def open_rgb(item):
            return Image.new("RGB", (8, 8))

        @staticmethod
        def save_png(img, prefix="lab_"):
            return str(tmp_path / f"{prefix}.png")

    tabs_pkg = types.ModuleType("tabs")
    tabs_pkg.__path__ = []
    common_stub = types.ModuleType("tabs.common")
    common_stub.path_of = _FakePathModule.path_of
    common_stub.open_rgb = _FakePathModule.open_rgb
    common_stub.save_png = _FakePathModule.save_png

    torch_stub = types.ModuleType("torch")
    torch_stub.no_grad = lambda: (lambda fn: fn)
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)

    qwen_lora_stub = types.ModuleType("qwen_lora")
    qwen_lora_stub.discover = dict

    drive_loras_stub = types.ModuleType("tabs.drive_loras")
    drive_loras_stub.enabled = lambda: False

    gen_mod = types.ModuleType("tabs.generation")
    gen_mod.destination = lambda: _StubComponent()
    gen_mod.size_controls = lambda *a, **k: (_StubComponent(), _StubComponent())
    gen_mod.number = lambda *a, **k: _StubComponent()
    gen_mod.new_selection_state = dict
    gen_mod.selection_summary = lambda s: ""
    gen_mod.gallery = lambda: _StubComponent()
    gen_mod.session_key = lambda scope: scope

    gpu_stub = types.ModuleType("tabs.gpu")
    gpu_stub.HEAVY_LOCK = types.SimpleNamespace(__enter__=lambda s: s, __exit__=lambda s, *a: False)

    timing_stub = types.ModuleType("tabs.inference_timing")
    console_stub = types.ModuleType("tabs.live_console")
    console_stub.panel = lambda *a, **k: _StubComponent()
    console_stub.watch = lambda fn, label="": fn

    photo_history_stub = types.ModuleType("tabs.photo_history")
    photo_history_stub.enabled = lambda: False

    lora_inputs_stub = types.ModuleType("tabs.lora_inputs")
    lora_inputs_stub.controls = lambda: (
        _StubComponent(),
        _StubComponent(),
        _StubComponent(),
        _StubComponent(),
        _StubComponent(),
        tuple(_StubComponent() for _ in range(4)),
        _StubComponent(),
        _StubComponent(),
    )
    lora_inputs_stub.recipe_summary = lambda *a, **k: ""

    photo_events_stub = types.ModuleType("tabs.photo_events")
    photo_events_stub.bind = lambda *a, **k: None

    wb_parts = {"image_in": _StubComponent("wb_in"), "send": {}, "wb_actions": {}}
    pw_btn = _StubComponent("open_flagged_wb")
    pw_state = _StubComponent("pw_state")
    pw_events: list[tuple[object, dict]] = []

    def _record_pw_click(fn=None, **kwargs):
        pw_events.append((fn, kwargs))
        return pw_btn

    pw_btn.click = _record_pw_click
    pw_parts = {"open_wb_btn": pw_btn, "run_state": pw_state}

    fake_layout_obj = types.SimpleNamespace(
        outer=_StubComponent("outer"),
        inner={"g-make": _StubComponent("inner-make")},
        parts={},
        group_of={"qwen": "g-make", "workbench": "g-make", "ideogram": "g-make", "patient_workflow": "g-make"},
        select=lambda tid: (gr_stub.Tabs(selected="g-make"), gr_stub.Tabs(selected=tid)),
        tabs_for=lambda tid: [_StubComponent("outer_tab"), _StubComponent("inner_tab")],
    )

    def _fake_layout_build(groups, inline=None, build_kwargs=None):
        for items in inline.values():
            for tid, _tlabel, fn in items:
                fake_layout_obj.parts[tid] = fn()
        fake_layout_obj.parts["workbench"] = wb_parts
        fake_layout_obj.parts["ideogram"] = {"image_in": _StubComponent(), "send": {}}
        fake_layout_obj.parts["patient_workflow"] = pw_parts
        return fake_layout_obj

    layout_stub = types.ModuleType("tabs.layout")
    layout_stub.load = lambda groups: []
    layout_stub.tools = lambda groups: []
    layout_stub.senders = lambda groups, exclude=(): []
    layout_stub.build = _fake_layout_build

    photo_tray_stub = types.ModuleType("tabs.photo_tray")
    photo_tray_stub.build_tray = lambda targets: None

    for mod_name, mod in (
        ("torch", torch_stub),
        ("qwen_lora", qwen_lora_stub),
        ("tabs", tabs_pkg),
        ("tabs.common", common_stub),
        ("tabs.drive_loras", drive_loras_stub),
        ("tabs.generation", gen_mod),
        ("tabs.gpu", gpu_stub),
        ("tabs.inference_timing", timing_stub),
        ("tabs.layout", layout_stub),
        ("tabs.live_console", console_stub),
        ("tabs.photo_history", photo_history_stub),
        ("tabs.lora_inputs", lora_inputs_stub),
        ("tabs.photo_events", photo_events_stub),
        ("tabs.photo_tray", photo_tray_stub),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)
    tabs_pkg.common = common_stub
    tabs_pkg.drive_loras = drive_loras_stub
    tabs_pkg.generation = gen_mod
    tabs_pkg.gpu = gpu_stub
    tabs_pkg.inference_timing = timing_stub
    tabs_pkg.layout = layout_stub
    tabs_pkg.live_console = console_stub
    tabs_pkg.photo_history = photo_history_stub
    tabs_pkg.lora_inputs = lora_inputs_stub
    tabs_pkg.photo_events = photo_events_stub
    tabs_pkg.photo_tray = photo_tray_stub

    monkeypatch.setenv("QWEN_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.delenv("LAB_PHOTO_DIR", raising=False)

    app_mod = _load_module_from_path(APP_PATH, "_app_patient_wf_wiring_test")
    app_mod.build()

    assert len(pw_events) == 1
    route_fn, route_kw = pw_events[0]
    assert route_kw["inputs"] == [pw_state]
    assert route_kw["outputs"][0] is wb_parts["image_in"]

    with pytest.raises(gr_stub.Error, match="Run a batch pass first"):
        route_fn(None)
    with pytest.raises(gr_stub.Error, match="Run a batch pass first"):
        route_fn({"items": []})

    # Picks first review_required item over earlier clean item.
    chosen, outer_upd, inner_upd = route_fn(
        {
            "items": [
                {"item_id": "a", "status": "triage_pass", "source_path": "/tmp/clean.png"},
                {"item_id": "b", "status": "review_required", "source_path": "/tmp/flagged.png"},
            ]
        }
    )
    assert chosen == "/tmp/flagged.png"
    assert outer_upd.selected == "g-make"
    assert inner_upd.selected == "workbench"

    # Falls back to first item when none are flagged.
    chosen_fallback, _, _ = route_fn(
        {
            "items": [
                {"item_id": "a", "status": "triage_pass", "source_path": "/tmp/first.png"},
                {"item_id": "b", "status": "completed", "source_path": "/tmp/second.png"},
            ]
        }
    )
    assert chosen_fallback == "/tmp/first.png"
