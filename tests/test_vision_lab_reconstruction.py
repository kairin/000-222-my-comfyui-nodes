"""Offline unit and stub-UI tests for release-v-170 reconstruction, Kandinsky upscale, mesh, and passport safeguards."""

from __future__ import annotations

import importlib
import io
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "qwen-image-gradio"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


@pytest.fixture(autouse=True)
def _ensure_gradio_stub(monkeypatch):
    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = RuntimeError
    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    sys.modules.pop("tabs.reconstruction", None)


def _load_reconstruction():
    import tabs

    if hasattr(tabs, "reconstruction"):
        delattr(tabs, "reconstruction")
    sys.modules.pop("tabs.reconstruction", None)
    return importlib.import_module("tabs.reconstruction")


def _load_gnm_adapter():
    from tabs import gnm_adapter

    return gnm_adapter


def test_build_kandinsky_upscale_prompt_valid_and_safe():
    rc = _load_reconstruction()
    prompt = rc.build_kandinsky_upscale_prompt(
        "resident_crop.png", scale=4, creativity=2
    )
    assert prompt["1"]["class_type"] == "LoadImage"
    assert prompt["1"]["inputs"]["image"] == "resident_crop.png"
    assert prompt["2"]["class_type"] == "KandinskyImageSR2Loader"
    assert prompt["2"]["inputs"]["model_name"] == rc.KANDINSKY_DEFAULT_MODEL
    assert prompt["3"]["class_type"] == "VAELoader"
    assert prompt["4"]["class_type"] == "KandinskyImageSR2Upscale"
    assert prompt["4"]["inputs"]["upscale_factor"] == "4"
    assert prompt["4"]["inputs"]["creativity"] == 2
    assert prompt["4"]["inputs"]["overlap"] == 0.25
    assert prompt["5"]["class_type"] == "SaveImage"

    for bad_name in ("", "../secret.png", "sub/a.png", "a\\b.png", "a\x00.png"):
        with pytest.raises(ValueError):
            rc.build_kandinsky_upscale_prompt(bad_name)
    with pytest.raises(ValueError):
        rc.build_kandinsky_upscale_prompt("ok.png", scale=3)
    with pytest.raises(ValueError):
        rc.build_kandinsky_upscale_prompt("ok.png", creativity=9)


def test_upscale_crop_lanczos_cpu_and_clamp():
    rc = _load_reconstruction()
    src = Image.new("RGB", (100, 80), (140, 120, 100))
    out4, meta4 = rc.upscale_crop(src, scale=4, backend="lanczos_cpu")
    assert out4.size == (400, 320)
    assert meta4["backend"] == "lanczos_cpu"
    assert meta4["non_passport_only"] is True
    assert meta4["clamped"] is False

    out2, meta2 = rc.upscale_crop(src, scale=2, backend="lanczos_cpu")
    assert out2.size == (200, 160)
    assert meta2["scale"] == 2

    big = Image.new("RGB", (1200, 900), (120, 120, 120))
    out_c, meta_c = rc.upscale_crop(big, scale=4, backend="lanczos_cpu", max_edge=2048)
    assert max(out_c.size) == 2048
    assert meta_c["clamped"] is True


def test_upscale_crop_kandinsky_comfy_fail_closed_and_mock(monkeypatch):
    import gradio as gr

    rc = _load_reconstruction()
    monkeypatch.delenv("COMFY_URL", raising=False)
    src = Image.new("RGB", (64, 64), (100, 100, 100))

    with pytest.raises(gr.Error, match="COMFY_URL"):
        rc.upscale_crop(src, scale=4, backend="kandinsky_comfy")

    with pytest.raises(gr.Error, match="http:// or https://"):
        rc.upscale_crop(
            src, scale=4, backend="kandinsky_comfy", comfy_url="file:///etc/passwd"
        )

    out_png = io.BytesIO()
    Image.new("RGB", (256, 256), (90, 150, 200)).save(out_png, format="PNG")
    out_bytes = out_png.getvalue()

    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload

        def read(self):
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    seen_urls: list[str] = []

    def _fake_opener(req, timeout=30.0):
        url = req.full_url
        seen_urls.append(url)
        if url.endswith("/upload/image"):
            return _FakeResp(json.dumps({"name": "vl_test.png"}).encode())
        if url.endswith("/prompt"):
            return _FakeResp(json.dumps({"prompt_id": "job-123"}).encode())
        if "/history/job-123" in url:
            hist = {
                "job-123": {
                    "outputs": {
                        "5": {
                            "images": [
                                {
                                    "filename": "out.png",
                                    "subfolder": "",
                                    "type": "output",
                                }
                            ]
                        }
                    }
                }
            }
            return _FakeResp(json.dumps(hist).encode())
        if "/view?" in url:
            return _FakeResp(out_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    result, meta = rc.upscale_crop(
        src,
        scale=4,
        backend="kandinsky_comfy",
        creativity=1,
        comfy_url="https://example.invalid/comfy",
        http_opener=_fake_opener,
    )
    assert result.size == (256, 256)
    assert meta["backend"] == "kandinsky_comfy"
    assert meta["creativity"] == 1
    assert meta["non_passport_only"] is True
    assert len(seen_urls) == 4


def test_apply_donor_patch_strict_mask_zero_drift():
    import gradio as gr

    rc = _load_reconstruction()
    base = Image.new("RGB", (120, 120), (20, 30, 40))
    donor = Image.new("RGB", (80, 80), (220, 180, 140))
    mask = Image.new("L", (120, 120), 0)
    for y in range(40, 80):
        for x in range(40, 80):
            mask.putpixel((x, y), 255)

    out, meta = rc.apply_donor_patch(
        base,
        donor,
        mask,
        scale=1.1,
        offset_x_pct=5.0,
        offset_y_pct=-5.0,
        rotate_deg=10.0,
        flip_horizontal=True,
        feather_px=8,
        color_match=True,
    )
    assert meta["method"] == "donor_patch"
    assert meta["non_passport_only"] is True
    base_arr = np.asarray(base, dtype=np.int16)
    out_arr = np.asarray(out, dtype=np.int16)
    m_arr = np.asarray(mask, dtype=np.uint8) > 127
    assert np.max(np.abs(out_arr[~m_arr] - base_arr[~m_arr])) == 0
    assert np.max(np.abs(out_arr[m_arr] - base_arr[m_arr])) > 0

    with pytest.raises(gr.Error, match="empty"):
        rc.apply_donor_patch(base, donor, Image.new("L", (120, 120), 0))


def test_apply_symmetry_mirror_strict_mask_both_sides():
    rc = _load_reconstruction()
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[:, :50] = (200, 150, 120)
    arr[:, 50:] = (30, 60, 200)
    base = Image.fromarray(arr, mode="RGB")

    mask_r = Image.new("L", (100, 100), 0)
    for y in range(25, 75):
        for x in range(60, 90):
            mask_r.putpixel((x, y), 255)

    out_r, meta_r = rc.apply_symmetry_mirror(
        base,
        mask_r,
        source_side="left",
        midline_x_pct=50.0,
        feather_px=4,
        color_match=False,
    )
    assert meta_r["source_side"] == "left"
    out_arr = np.asarray(out_r, dtype=np.int16)
    m_arr = np.asarray(mask_r, dtype=np.uint8) > 127
    assert np.max(np.abs(out_arr[~m_arr] - arr.astype(np.int16)[~m_arr])) == 0
    # Center of masked right region should match left side (200, 150, 120)
    assert tuple(out_r.getpixel((75, 50))) == (200, 150, 120)

    mask_l = Image.new("L", (100, 100), 0)
    for y in range(25, 75):
        for x in range(10, 40):
            mask_l.putpixel((x, y), 255)
    out_l, meta_l = rc.apply_symmetry_mirror(
        base,
        mask_l,
        source_side="right",
        midline_x_pct=50.0,
        tilt_deg=0.0,
        feather_px=0,
        color_match=False,
    )
    assert meta_l["source_side"] == "right"
    assert tuple(out_l.getpixel((25, 50))) == (30, 60, 200)


def test_gnm_symmetrize_and_scaffold_both_modes():
    gnm = _load_gnm_adapter()
    # Symmetric reliable landmarks keep midline at x=0; index 4 is deformed/occluded
    verts = np.array(
        [
            [-10.0, 0.0, 5.0],
            [-5.0, 0.0, 8.0],
            [0.0, 0.0, 10.0],
            [5.0, 0.0, 8.0],
            [10.0, 0.0, 1.0],  # deformed z (should be mirrored back to 5.0)
            [-10.0, -4.0, 5.0],
            [10.0, -4.0, 5.0],
        ],
        dtype=np.float64,
    )
    sigmas = np.array([0.1, 0.1, 0.1, 0.1, 2.5, 0.1, 0.1], dtype=np.float64)
    rebuilt = gnm.symmetrize_mesh_vertices(
        verts, axis=0, source_side="left", sigmas=sigmas, max_sigma=1.0, blend=1.0
    )
    assert np.allclose(rebuilt[4], [10.0, 0.0, 5.0], atol=1e-6)
    assert np.allclose(rebuilt[:4], verts[:4], atol=1e-6)
    assert np.allclose(rebuilt[5:], verts[5:], atol=1e-6)

    # Canonical 3D fallback scaffold
    img = Image.new("RGB", (200, 200), (180, 160, 140))
    norm, depth, meta = gnm.build_reconstruction_scaffold(
        img, face_box_xywh=(50, 40, 100, 120), source_side="left", blend=0.8
    )
    assert norm.mode == "RGB" and norm.size == (200, 200)
    assert depth.mode == "L" and depth.size == (200, 200)
    assert meta["mode"] == "canonical_3d_fallback"
    assert meta["non_passport_only"] is True
    assert np.asarray(depth).max() > 0

    # Live GNM vertex/face mode
    c_verts, c_faces = gnm.generate_canonical_face_mesh((200, 200), (50, 40, 100, 120))
    norm2, depth2, meta2 = gnm.build_reconstruction_scaffold(
        img, vertices=c_verts, faces=c_faces, source_side="right", blend=1.0
    )
    assert norm2.size == (200, 200) and depth2.size == (200, 200)
    assert meta2["mode"] == "gnm_3d_mesh"


def test_assess_obstruction_and_passport_gate():
    rc = _load_reconstruction()
    from tabs import batch_photo_pipeline as bpp

    # Tiny background face -> low_resolution True
    tiny_img = Image.new("RGB", (400, 400), (200, 160, 130))
    q_tiny = rc.assess_face_obstruction_and_resolution(tiny_img, (250, 200, 60, 72))
    assert q_tiny["low_resolution"] is True
    _, chk_tiny = bpp.make_sg_passport_photo(tiny_img, (250, 200, 60, 72))
    assert chk_tiny["low_resolution_face"] is True
    assert chk_tiny["ica_ready"] is False

    # Simulated surgical/oxygen mask over lower half of warm-skinned 120x160 face
    masked_arr = np.full((300, 300, 3), (205, 160, 130), dtype=np.uint8)
    # Lower face band covered with cool light-blue surgical mask
    masked_arr[180:255, 95:205] = (175, 205, 220)
    masked_img = Image.fromarray(masked_arr, mode="RGB")
    q_mask = rc.assess_face_obstruction_and_resolution(masked_img, (90, 90, 120, 160))
    assert q_mask["low_resolution"] is False
    assert q_mask["obstruction_suspected"] is True
    _, chk_mask = bpp.make_sg_passport_photo(masked_img, (90, 90, 120, 160))
    assert chk_mask["obstruction_suspected"] is True
    assert chk_mask["ica_ready"] is False

    # Clean unobstructed 120x160 synthetic portrait -> not falsely flagged
    clean_img = Image.new("RGB", (400, 400), (205, 160, 130))
    q_clean = rc.assess_face_obstruction_and_resolution(clean_img, (140, 100, 120, 160))
    assert q_clean["low_resolution"] is False
    assert q_clean["obstruction_suspected"] is False


def test_staff_guide_rejects_nul_byte_in_asset_name():
    from tabs import staff_guide

    staff_guide.asset_data_uri.cache_clear()
    assert staff_guide.asset_data_uri("guide_visual_masks.webp\x00.png") is None


def test_workbench_build_includes_reconstruct_and_patch_tab(monkeypatch):
    # Minimal stub Gradio test verifying the 6th sub-tab renders and preserves wb_actions
    tabs_seen: list[str] = []

    class _Ctx:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class _Tab(_Ctx):
        def __init__(self, label=None, *a, **k):
            super().__init__()
            if label:
                tabs_seen.append(str(label))

    def _comp(*a, **k):
        c = MagicMock()
        c.click = MagicMock()
        c.change = MagicMock()
        return c

    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = RuntimeError
    gr_stub.Row = _Ctx
    gr_stub.Column = _Ctx
    gr_stub.Tabs = _Ctx
    gr_stub.Tab = _Tab
    gr_stub.Accordion = _Ctx
    gr_stub.Button = _comp
    gr_stub.Slider = _comp
    gr_stub.Dropdown = _comp
    gr_stub.Radio = _comp
    gr_stub.Number = _comp
    gr_stub.Checkbox = _comp
    gr_stub.Textbox = _comp
    gr_stub.Image = _comp
    gr_stub.ImageEditor = _comp
    gr_stub.Brush = _comp
    gr_stub.State = _comp

    ui_stub = types.ModuleType("ui_style")
    ui_stub.tool_header = lambda *a, **k: None
    ui_stub.label = _comp
    ui_stub.note = _comp
    ui_stub.status = _comp
    ui_stub.run_button = _comp
    ui_stub.send_row = lambda *a, **k: {}

    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    monkeypatch.setitem(sys.modules, "ui_style", ui_stub)
    sys.modules.pop("tabs.workbench", None)
    wb = importlib.import_module("tabs.workbench")
    out = wb.build()
    assert "Reconstruct & Patch" in tabs_seen
    assert "Body Parts & Crop-Stitch" in tabs_seen
    assert {
        "send_qwen_scene_mask",
        "send_qwen_second",
        "send_ideogram_base",
        "add_ideogram_ref",
        "save_tray",
        "auto_match_qwen_size",
    }.issubset(out["wb_actions"].keys())
