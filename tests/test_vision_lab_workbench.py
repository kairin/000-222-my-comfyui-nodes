"""Offline unit tests for Vision Lab Photo Tray and Prep & Mask Workbench."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
from PIL import Image, ImageChops

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "qwen-image-gradio"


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

    def _record(self, event_name, fn=None, **kwargs):
        self.events.append((event_name, fn, kwargs))
        return self

    def click(self, fn=None, **kwargs):
        return self._record("click", fn, **kwargs)

    def upload(self, fn=None, **kwargs):
        return self._record("upload", fn, **kwargs)

    def select(self, fn=None, **kwargs):
        return self._record("select", fn, **kwargs)

    def change(self, fn=None, **kwargs):
        return self._record("change", fn, **kwargs)


class _StubBrush:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _StubSelectData:
    def __init__(self, index=0):
        self.index = index


def _install_stubs(monkeypatch, tmp_path: Path, session_hash: str | None = "sess-a"):
    """Install lightweight gradio & ui_style stubs so tabs import offline with Pillow only."""
    created_buttons: list[_StubComponent] = []
    created_events: list[tuple[str, object, dict]] = []
    group_markdowns: list[object] = []
    group_depth = 0

    class _RecordingComponent(_StubComponent):
        def _record(self, event_name, fn=None, **kwargs):
            created_events.append((event_name, fn, kwargs))
            return super()._record(event_name, fn, **kwargs)

    class _Group(_RecordingComponent):
        def __enter__(self):
            nonlocal group_depth
            group_depth += 1
            return self

        def __exit__(self, exc_type, exc, tb):
            nonlocal group_depth
            group_depth -= 1
            return False

    def _make_button(*args, **kwargs):
        btn = _RecordingComponent(*args, **kwargs)
        created_buttons.append(btn)
        return btn

    def _make_markdown(*args, **kwargs):
        md = _RecordingComponent(*args, **kwargs)
        if group_depth > 0:
            group_markdowns.append(md)
        return md

    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = _StubError
    gr_stub.SelectData = _StubSelectData
    gr_stub.Brush = _StubBrush
    gr_stub.Accordion = _RecordingComponent
    gr_stub.Row = _RecordingComponent
    gr_stub.Column = _RecordingComponent
    gr_stub.Tabs = _RecordingComponent
    gr_stub.Tab = _RecordingComponent
    gr_stub.Group = _Group
    gr_stub.File = _RecordingComponent
    gr_stub.Gallery = _RecordingComponent
    gr_stub.Dropdown = _RecordingComponent
    gr_stub.Radio = _RecordingComponent
    gr_stub.Checkbox = _RecordingComponent
    gr_stub.Slider = _RecordingComponent
    gr_stub.Number = _RecordingComponent
    gr_stub.Textbox = _RecordingComponent
    gr_stub.Image = _RecordingComponent
    gr_stub.ImageEditor = _RecordingComponent
    gr_stub.State = _RecordingComponent
    gr_stub.HTML = _RecordingComponent
    gr_stub.Button = _make_button
    gr_stub.Markdown = _make_markdown
    gr_stub.update = lambda **kwargs: kwargs

    ctx_stub = types.ModuleType("gradio.context")
    req = types.SimpleNamespace(session_hash=session_hash) if session_hash else None
    ctx_stub.LocalContext = types.SimpleNamespace(
        request=types.SimpleNamespace(get=lambda default=None: req)
    )

    utils_stub = types.ModuleType("gradio.utils")
    utils_stub.get_upload_folder = lambda: str(tmp_path)

    ui_stub = types.ModuleType("ui_style")
    ui_stub.tool_header = lambda *args, **kwargs: None
    ui_stub.label = lambda *args, **kwargs: _RecordingComponent(*args, **kwargs)
    ui_stub.note = lambda value="": _make_markdown(value)
    ui_stub.status = lambda value="Ready.": _make_markdown(value)
    ui_stub.run_button = lambda text: _make_button(text, variant="primary")
    ui_stub.send_row = lambda targets: {
        tid: _make_button(label, size="sm", variant="secondary")
        for tid, label in (targets or [])
    }

    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    monkeypatch.setitem(sys.modules, "gradio.context", ctx_stub)
    monkeypatch.setitem(sys.modules, "gradio.utils", utils_stub)
    monkeypatch.setitem(sys.modules, "ui_style", ui_stub)
    monkeypatch.syspath_prepend(str(APP_DIR))

    # Ensure fresh imports pick up our stubs.
    for mod_name in list(sys.modules):
        if mod_name == "tabs" or mod_name.startswith("tabs."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    photo_tray = importlib.import_module("tabs.photo_tray")
    workbench = importlib.import_module("tabs.workbench")
    return (
        photo_tray,
        workbench,
        {
            "gr": gr_stub,
            "buttons": created_buttons,
            "events": created_events,
            "group_markdowns": group_markdowns,
        },
    )


def _make_exif_rotated_jpeg(path: Path, width: int = 80, height: int = 40) -> Path:
    """Create a JPEG whose raw pixels are W×H with EXIF Orientation=6 (90° CW display -> H×W)."""
    img = Image.new("RGB", (width, height), (20, 120, 220))
    # Mark top-left corner so orientation change is unmistakable too.
    for x in range(10):
        for y in range(10):
            img.putpixel((x, y), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


def test_exif_transpose_load_upright_and_ingest(monkeypatch, tmp_path):
    photo_tray, workbench, _ = _install_stubs(monkeypatch, tmp_path)
    monkeypatch.setattr(photo_tray, "staging_dir", lambda: tmp_path / "stage")
    (tmp_path / "stage").mkdir(exist_ok=True)

    rotated = _make_exif_rotated_jpeg(tmp_path / "rotated.jpg", width=80, height=40)
    upright = workbench.load_upright(str(rotated))
    assert upright.size == (40, 80)
    assert upright.mode == "RGB"
    # Original top-left red block moves to top-right after 90° CW rotation.
    r, g, b = upright.getpixel((38, 2))
    assert r > 200 and g < 60 and b < 60

    res = photo_tray.ingest_files("exif-sess", [str(rotated)], kind="photo")
    assert len(res["added"]) == 1
    entry = res["added"][0]
    assert entry["size"] == (40, 80)
    assert entry["name"] == "rotated.jpg"
    assert entry["kind"] == "photo"
    assert len(entry["sha256"]) == 12
    assert Path(entry["path"]).parent == tmp_path / "stage"
    with Image.open(entry["path"]) as staged:
        assert staged.size == (40, 80)


def test_crop_normalized_valid_and_invalid(monkeypatch, tmp_path):
    _, workbench, _ = _install_stubs(monkeypatch, tmp_path)
    img = Image.new("RGB", (200, 100), (10, 20, 30))

    cropped = workbench.crop_normalized(img, 25, 10, 75, 90)
    assert cropped.size == (100, 80)

    tiny = workbench.crop_normalized(img, 0, 0, 0.1, 0.1)
    assert tiny.width >= 1 and tiny.height >= 1

    with pytest.raises(_StubError):
        workbench.crop_normalized(img, 50, 0, 50, 100)
    with pytest.raises(_StubError):
        workbench.crop_normalized(img, -1, 0, 50, 100)
    with pytest.raises(_StubError):
        workbench.crop_normalized(img, 0, 80, 100, 20)
    with pytest.raises(_StubError):
        workbench.crop_normalized(img, 0, 0, 101, 100)


def test_aspect_pad_and_crop_snapping_and_floor(monkeypatch, tmp_path):
    _, workbench, _ = _install_stubs(monkeypatch, tmp_path)

    tall = Image.new("RGB", (100, 200), (255, 0, 0))
    padded = workbench.aspect_pad_or_fit(
        tall, "1:1", mode="pad", fill="#808080", min_side=256, multiple_of=32
    )
    assert padded.size == (256, 256)
    assert padded.width % 32 == 0 and padded.height % 32 == 0
    # Left border should carry neutral gray fill.
    assert padded.getpixel((2, 128)) == (128, 128, 128)
    # Center should stay red.
    assert padded.getpixel((128, 128))[0] > 200

    wide_pad = workbench.aspect_pad_or_fit(
        Image.new("RGB", (300, 500), (0, 255, 0)),
        "16:9",
        mode="pad",
        min_side=256,
        multiple_of=32,
    )
    assert wide_pad.width % 32 == 0 and wide_pad.height % 32 == 0
    assert min(wide_pad.size) >= 256
    assert wide_pad.width > wide_pad.height

    sq = Image.new("RGB", (600, 600), (0, 0, 255))
    cropped = workbench.aspect_pad_or_fit(
        sq, "4:3", mode="crop", min_side=256, multiple_of=32
    )
    assert cropped.width % 32 == 0 and cropped.height % 32 == 0
    assert min(cropped.size) >= 256
    assert cropped.width > cropped.height

    small_crop = workbench.aspect_pad_or_fit(
        Image.new("RGB", (100, 100), (1, 2, 3)),
        "16:9",
        mode="crop",
        min_side=256,
        multiple_of=32,
    )
    assert min(small_crop.size) >= 256
    assert small_crop.width % 32 == 0 and small_crop.height % 32 == 0

    with pytest.raises(_StubError):
        workbench.aspect_pad_or_fit(sq, "7:5", mode="pad")
    with pytest.raises(_StubError):
        workbench.aspect_pad_or_fit(sq, "1:1", mode="stretch")


def test_pad_borders_and_validation(monkeypatch, tmp_path):
    _, workbench, _ = _install_stubs(monkeypatch, tmp_path)
    img = Image.new("RGB", (64, 48), (10, 200, 30))

    padded = workbench.pad_borders(img, 10, 20, 30, 40, fill="#808080")
    assert padded.size == (104, 108)
    assert padded.getpixel((0, 0)) == (128, 128, 128)
    assert padded.getpixel((10, 20)) == (10, 200, 30)

    with pytest.raises(_StubError):
        workbench.pad_borders(img, -1, 0, 0, 0)
    with pytest.raises(_StubError):
        workbench.pad_borders(img, 0, 2049, 0, 0)


def test_auto_crop_face_with_injected_detector(monkeypatch, tmp_path):
    _, workbench, _ = _install_stubs(monkeypatch, tmp_path)
    img = Image.new("RGB", (400, 300), (40, 40, 40))

    # Small face should be upscaled to >= 256 px and chosen over smaller box.
    boxes = [(10, 10, 20, 20), (160, 100, 40, 40)]
    cropped, summary = workbench.auto_crop_face(
        img, margin=0.45, min_side=256, detector=lambda _: boxes
    )
    assert min(cropped.size) >= 256
    assert "upscaled" in summary
    assert "2 detected" in summary

    with pytest.raises(_StubError, match="No face"):
        workbench.auto_crop_face(img, detector=lambda _: [])


def test_process_mask_binarize_dilate_erode_invert_resize(monkeypatch, tmp_path):
    _, workbench, _ = _install_stubs(monkeypatch, tmp_path)
    base = Image.new("L", (21, 21), 100)  # <=127 -> 0
    for x in range(9, 12):
        for y in range(9, 12):
            base.putpixel((x, y), 180)  # >127 -> 255 (3x3 square)

    binary = workbench.process_mask(base)
    assert set(binary.get_flattened_data()) == {0, 255}
    assert binary.getpixel((0, 0)) == 0
    assert binary.getpixel((10, 10)) == 255

    dilated = workbench.process_mask(base, dilate_px=2)
    assert dilated.histogram()[255] > binary.histogram()[255]

    eroded = workbench.process_mask(base, dilate_px=-1)
    assert eroded.histogram()[255] < binary.histogram()[255]

    inverted = workbench.process_mask(base, invert=True)
    assert inverted.getpixel((0, 0)) == 255
    assert inverted.getpixel((10, 10)) == 0

    resized = workbench.process_mask(base, target_size=(42, 42))
    assert resized.size == (42, 42)
    assert set(resized.get_flattened_data()) == {0, 255}


def test_preview_model_input_modes(monkeypatch, tmp_path):
    _, workbench, _ = _install_stubs(monkeypatch, tmp_path)
    base = Image.new("RGB", (64, 64), (100, 100, 100))
    mask = Image.new("L", (64, 64), 0)
    for x in range(16, 48):
        for y in range(16, 48):
            mask.putpixel((x, y), 255)

    magenta = workbench.preview_model_input(base, mask, "magenta_overlay")
    assert magenta.size == (64, 64)
    # Inside mask: 30% #ff00ff blended onto (100,100,100) -> higher R/B, lower G.
    mr, mg, mb = magenta.getpixel((32, 32))
    assert mr > mg and mb > mg
    assert magenta.getpixel((2, 2)) == (100, 100, 100)

    outline = workbench.preview_model_input(base, mask, "red_outline")
    # Edge pixel of white box turns red; deep interior stays original gray.
    assert outline.getpixel((16, 32)) == (255, 0, 0)
    assert outline.getpixel((32, 32)) == (100, 100, 100)
    assert outline.getpixel((2, 2)) == (100, 100, 100)

    only = workbench.preview_model_input(base, mask, "mask_only")
    assert only.mode == "RGB"
    assert only.getpixel((32, 32)) == (255, 255, 255)
    assert only.getpixel((2, 2)) == (0, 0, 0)

    assert (
        ImageChops.difference(
            workbench.preview_model_input(base, None, "magenta_overlay"), base
        ).getbbox()
        is None
    )
    with pytest.raises(_StubError):
        workbench.preview_model_input(base, mask, "unknown_mode")


def test_compatibility_status_checks(monkeypatch, tmp_path):
    _, workbench, _ = _install_stubs(monkeypatch, tmp_path)

    small_non32 = Image.new("RGB", (100, 250))
    status = workbench.compatibility_status(small_non32)
    assert "100×250" in status
    assert "0×0" in status
    assert "< 256 px" in status

    ultra_wide = Image.new("RGB", (2048, 256))
    status_wide = workbench.compatibility_status(ultra_wide)
    assert "Qwen: OK" in status_wide
    assert "> 6:1 ratio" in status_wide

    good = Image.new("RGB", (512, 512))
    mask = Image.new("L", (512, 512), 0)
    mask.paste(255, (0, 0, 256, 512))  # exactly 50%
    status_good = workbench.compatibility_status(good, mask)
    assert "Qwen: OK" in status_good
    assert "Ideogram: OK" in status_good
    assert "50.0% selected" in status_good


def test_run_sam3_automask_errors_and_mock(monkeypatch, tmp_path):
    _, workbench, _ = _install_stubs(monkeypatch, tmp_path)
    img = Image.new("RGB", (64, 64), (10, 10, 10))

    with pytest.raises(_StubError):
        workbench.run_sam3_automask(img, "   ")

    fake_sam3 = types.ModuleType("tabs.sam3_model")
    fake_sam3.parse_phrases = lambda text, most: [text]
    fake_sam3.check_threshold = lambda value, what: float(value)
    fake_sam3.load = lambda: None
    fake_sam3.check_lengths = lambda phrases: None
    fake_sam3.segment_image = lambda rgb, phrases, thr, mthr, pano: (
        rgb,
        types.SimpleNamespace(labels="mock-labels", scores=[0.9], seconds=0.4),
        "",
    )
    fake_sam3.mask_image = lambda labels: Image.new("L", (32, 32), 255)
    monkeypatch.setitem(sys.modules, "tabs.sam3_model", fake_sam3)

    mask, summary = workbench.run_sam3_automask(img, "person", threshold=0.5)
    assert mask.size == (64, 64)
    assert mask.mode == "L"
    assert set(mask.get_flattened_data()) == {255}
    assert "1 match" in summary


def test_photo_tray_session_store_and_isolation(monkeypatch, tmp_path):
    photo_tray, _, _ = _install_stubs(monkeypatch, tmp_path)
    monkeypatch.setattr(photo_tray, "staging_dir", lambda: tmp_path / "stage")
    (tmp_path / "stage").mkdir(exist_ok=True)

    p1 = tmp_path / "one.png"
    p2 = tmp_path / "two.png"
    Image.new("RGB", (32, 24), (255, 0, 0)).save(p1)
    Image.new("RGB", (48, 36), (0, 255, 0)).save(p2)

    ing = photo_tray.ingest_files("s1", (str(p1), str(p2)), kind="photo")
    assert len(ing["added"]) == 2
    assert ing["count"] == 2
    assert photo_tray.selected_asset("s1")["name"] == "two.png"

    items = photo_tray.gallery_items("s1")
    assert items[0][1] == "one.png · 32×24 · photo"
    assert items[1][1] == "two.png · 48×36 · photo"

    # Session isolation: s2 must stay empty.
    assert photo_tray.gallery_items("s2") == []
    assert photo_tray.selected_asset("s2") is None

    crop = photo_tray.add_pil_asset(
        "s2", Image.new("RGB", (64, 64), (0, 0, 255)), "face.png", kind="crop"
    )
    assert crop["kind"] == "crop"
    assert photo_tray.gallery_items("s2")[0][1] == "face.png · 64×64 · crop"
    assert len(photo_tray.gallery_items("s1")) == 2

    mask_asset = photo_tray.add_pil_asset(
        "s1", Image.new("L", (32, 24), 255), "m.png", kind="mask"
    )
    assert mask_asset["kind"] == "mask"
    with Image.open(mask_asset["path"]) as m_img:
        assert m_img.mode == "L"

    rev_before = photo_tray.session_revision("s1")
    sel = photo_tray.select_asset("s1", 0)
    assert sel["name"] == "one.png"
    assert photo_tray.session_revision("s1") == rev_before + 1

    removed = photo_tray.remove_selected("s1")
    assert removed["name"] == "one.png"
    assert len(photo_tray.gallery_items("s1")) == 2

    cleared = photo_tray.clear_tray("s1")
    assert cleared == 2
    assert photo_tray.gallery_items("s1") == []
    assert photo_tray.selected_asset("s1") is None
    assert len(photo_tray.gallery_items("s2")) == 1


def test_build_contracts_and_design_rules(monkeypatch, tmp_path):
    photo_tray, workbench, env = _install_stubs(monkeypatch, tmp_path)

    tray = photo_tray.build_tray([("yolo", "YOLO26"), ("sam3_concept", "SAM 3")])
    for key in (
        "gallery",
        "status",
        "open_wb_btn",
        "send_qwen_scene_btn",
        "send_qwen_second_btn",
        "send_ideogram_btn",
        "target_dd",
        "send_target_btn",
        "tray_refresh",
    ):
        assert key in tray
    assert tray["send_qwen_scene_btn"].args[0] == "Set Qwen Scene"
    assert tray["send_qwen_second_btn"].args[0] == "Set Qwen Ref #2"
    assert tray["send_ideogram_btn"].args[0] == "Set Ideogram Base"
    assert callable(tray["tray_refresh"])
    # Tray has zero primary buttons and all tray events are queue=False + private.
    assert not any(b.kwargs.get("variant") == "primary" for b in env["buttons"])
    assert env["events"]
    assert all(
        kw.get("queue") is False and kw.get("api_visibility") == "private"
        for _, _, kw in env["events"]
    )

    env["buttons"].clear()
    env["events"].clear()

    wb = workbench.build(send_to=[("sam3_concept", "SAM 3")])
    assert workbench.TAB_ID == "workbench"
    assert workbench.TAB_LABEL == "Prep & Mask"
    assert workbench.TAKES_IMAGE is True
    assert workbench.LIST_INPUT is False
    for key in ("image_in", "image_out", "mask_out", "send", "wb_state", "wb_actions"):
        assert key in wb
    for action_key in (
        "send_qwen_scene_mask",
        "send_qwen_second",
        "send_ideogram_base",
        "add_ideogram_ref",
        "save_tray",
        "auto_match_qwen_size",
    ):
        assert action_key in wb["wb_actions"]
    assert "sam3_concept" in wb["send"]
    # Exactly one primary button per tool and no Markdown inside gr.Group.
    primary = [b for b in env["buttons"] if b.kwargs.get("variant") == "primary"]
    assert len(primary) == 1
    assert env["group_markdowns"] == []


def test_crop_for_refine_and_stitch_refined_state_flow(monkeypatch, tmp_path):
    photo_tray, workbench, _ = _install_stubs(monkeypatch, tmp_path)
    monkeypatch.setattr(photo_tray, "staging_dir", lambda: tmp_path / "stage")
    (tmp_path / "stage").mkdir(exist_ok=True)

    # Seed an active image and mask in workbench state.
    orig_path = tmp_path / "orig.png"
    mask_path = tmp_path / "mask.png"
    Image.new("RGB", (200, 160), (40, 80, 120)).save(orig_path)
    mask = Image.new("L", (200, 160), 0)
    mask.paste(255, (50, 40, 110, 100))
    mask.save(mask_path)

    state_no_mask = workbench._state_dict(
        source=str(orig_path), prepared=str(orig_path), mask=None
    )

    class _FakeRecord:
        def __init__(self, data):
            self._data = dict(data)

        def to_dict(self):
            return dict(self._data)

        @classmethod
        def from_dict(cls, data):
            return cls(data)

    stitch_calls = []
    fake_cs = types.ModuleType("tabs.crop_stitch")
    fake_cs.CropRecord = _FakeRecord

    def _fake_crop(image, mask=None, *, margin_ratio=0.25, part_label="", **kw):
        assert mask is not None
        rec = _FakeRecord(
            {
                "box": (40, 30, 120, 110),
                "margin_ratio": margin_ratio,
                "part_label": part_label,
                "orig_size": image.size,
            }
        )
        return (
            Image.new("RGB", (256, 256), (90, 90, 90)),
            Image.new("L", (256, 256), 255),
            rec,
        )

    def _fake_stitch(
        original,
        refined,
        record,
        *,
        mask=None,
        feather_px=12,
        color_match=True,
        blend_mode="feather",
    ):
        stitch_calls.append(
            {
                "orig_size": original.size,
                "refined_color": refined.getpixel((10, 10)),
                "mask_size": mask.size if mask is not None else None,
                "feather_px": feather_px,
                "color_match": color_match,
                "blend_mode": blend_mode,
                "record_box": record.to_dict()["box"]
                if hasattr(record, "to_dict")
                else record["box"],
            }
        )
        out = original.copy()
        out.paste(refined.resize((80, 80)), (40, 30))
        return out

    fake_cs.crop_for_refinement = _fake_crop
    fake_cs.stitch_refined = _fake_stitch
    monkeypatch.setitem(sys.modules, "tabs.crop_stitch", fake_cs)

    # Missing mask raises gr.Error.
    with pytest.raises(_StubError, match="mask"):
        workbench._on_crop_for_refine(0.25, "left hand", state_no_mask)

    # Valid crop records crop_source and crop_record.
    state_with_mask = workbench._state_dict(
        source=str(orig_path), prepared=str(orig_path), mask=str(mask_path)
    )
    crop_path, crop_mask_path, status_crop, cropped_state = (
        workbench._on_crop_for_refine(0.30, "left hand", state_with_mask)
    )
    assert Path(crop_path).exists()
    assert Path(crop_mask_path).exists()
    assert "256×256" in status_crop
    assert "(40, 30, 120, 110)" in status_crop
    assert cropped_state["crop_source"] == str(orig_path)
    assert cropped_state["crop_record"]["box"] == (40, 30, 120, 110)

    # Missing crop record or missing refined image raises gr.Error.
    cand1 = tmp_path / "cand1.png"
    cand2 = tmp_path / "cand2.png"
    Image.new("RGB", (256, 256), (220, 20, 30)).save(cand1)
    Image.new("RGB", (256, 256), (20, 220, 30)).save(cand2)

    with pytest.raises(_StubError, match="Crop for refinement"):
        workbench._on_stitch_refined(str(cand1), 12, True, "feather", state_with_mask)
    with pytest.raises(_StubError, match="refined patch"):
        workbench._on_stitch_refined(None, 12, True, "feather", cropped_state)

    # Stitching candidate 1 preserves crop_source, crop_record, and crop-sized mask.
    out1_path, out1_mask, status1, state_after_1 = workbench._on_stitch_refined(
        str(cand1), 16, True, "feather", cropped_state
    )
    with Image.open(out1_path) as img1:
        assert img1.size == (200, 160)
    assert "feather 16 px" in status1
    assert state_after_1["crop_source"] == str(orig_path)
    assert state_after_1["crop_record"] == cropped_state["crop_record"]
    assert out1_mask == crop_mask_path

    # Candidate 2 reuses the preserved crop_record & crop-sized mask cleanly.
    out2_path, _, status2, state_after_2 = workbench._on_stitch_refined(
        str(cand2), 8, False, "poisson", state_after_1
    )
    with Image.open(out2_path) as img2:
        assert img2.size == (200, 160)
    assert "poisson" in status2
    assert state_after_2["crop_record"] == cropped_state["crop_record"]
    assert len(stitch_calls) == 2
    assert stitch_calls[0]["mask_size"] == (256, 256)
    assert stitch_calls[1]["mask_size"] == (256, 256)
    assert stitch_calls[0]["refined_color"] == (220, 20, 30)
    assert stitch_calls[1]["refined_color"] == (20, 220, 30)


def test_body_parts_and_gnm_handlers_with_stubs(monkeypatch, tmp_path):
    photo_tray, workbench, _ = _install_stubs(monkeypatch, tmp_path)
    monkeypatch.setattr(photo_tray, "staging_dir", lambda: tmp_path / "stage")
    (tmp_path / "stage").mkdir(exist_ok=True)

    img_path = tmp_path / "portrait.png"
    Image.new("RGB", (128, 128), (100, 100, 100)).save(img_path)
    state = workbench._state_dict(source=str(img_path), prepared=str(img_path))

    bp_stub = types.ModuleType("tabs.body_parts")
    bp_stub.BODY_PART_CHOICES = [
        ("Left hand", "left_hand"),
        ("Right hand", "right_hand"),
    ]
    bp_stub.isolate_body_part = (
        lambda img, part, *, refine_with_sam3=False, threshold=0.4: (
            Image.new("L", img.size, 255),
            (10, 20, 60, 80),
            f"Isolated {part} (sam3={refine_with_sam3})",
        )
    )
    monkeypatch.setitem(sys.modules, "tabs.body_parts", bp_stub)

    _, bp_mask, bp_status, bp_state = workbench._on_isolate_body_part(
        "left_hand", True, state
    )
    assert Path(bp_mask).exists()
    assert "Isolated left_hand (sam3=True)" in bp_status
    assert bp_state["mask"] == bp_mask

    gnm_stub = types.ModuleType("tabs.gnm_adapter")
    gnm_stub.GNM_REGIONS = (
        "face_oval",
        "eyes",
        "eyebrows",
        "nose",
        "lips_mouth",
        "teeth_intraoral",
    )
    gnm_stub.run_gnm_region_mask = lambda img, region="lips_mouth", *, expand_px=4: (
        Image.new("L", img.size, 255),
        (30, 70, 90, 95),
        f"GNM {region}",
    )
    monkeypatch.setitem(sys.modules, "tabs.gnm_adapter", gnm_stub)

    _, gnm_mask, gnm_status, gnm_state = workbench._on_gnm_region_mask(
        "lips_mouth", state
    )
    assert Path(gnm_mask).exists()
    assert "GNM lips_mouth" in gnm_status
    assert gnm_state["mask"] == gnm_mask
