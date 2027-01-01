"""Offline unit tests for Vision Lab crop-and-stitch and body-part helpers."""

from __future__ import annotations

import builtins
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "qwen-image-gradio"


class _StubError(Exception):
    pass


def _load_modules(monkeypatch):
    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = _StubError
    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    monkeypatch.syspath_prepend(str(APP_DIR))

    for mod_name in ("tabs.crop_stitch", "tabs.body_parts"):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    crop_stitch = importlib.import_module("tabs.crop_stitch")
    body_parts = importlib.import_module("tabs.body_parts")
    return crop_stitch, body_parts, gr_stub


def _gradient_image(width: int, height: int) -> Image.Image:
    ys = np.linspace(20, 220, height, dtype=np.float32)[:, None]
    xs = np.linspace(10, 240, width, dtype=np.float32)[None, :]
    r = np.broadcast_to(xs, (height, width))
    g = np.broadcast_to(ys, (height, width))
    b = np.clip(255.0 - 0.5 * (r + g), 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _synthetic_facemesh_478(
    cx: float = 128.0, cy: float = 128.0
) -> list[tuple[float, float, float]]:
    """Build 478 synthetic landmarks with distinct oval, eyes, and outer-lip regions."""
    pts = [(cx, cy, 0.0) for _ in range(478)]

    def _place_loop(
        indices: tuple[int, ...], lx: float, ly: float, rx: float, ry: float
    ) -> None:
        n = len(indices)
        for i, idx in enumerate(indices):
            angle = 2.0 * np.pi * i / n
            pts[idx] = (
                lx + rx * float(np.cos(angle)),
                ly + ry * float(np.sin(angle)),
                0.0,
            )

    _place_loop(
        (
            10,
            338,
            297,
            332,
            284,
            251,
            389,
            356,
            454,
            323,
            361,
            288,
            397,
            365,
            379,
            378,
            400,
            377,
            152,
            148,
            176,
            149,
            150,
            136,
            172,
            58,
            132,
            93,
            234,
            127,
            162,
            21,
            54,
            103,
            67,
            109,
        ),
        cx,
        cy,
        48.0,
        62.0,
    )
    _place_loop(
        (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
        cx - 20.0,
        cy - 14.0,
        10.0,
        5.0,
    )
    _place_loop(
        (
            362,
            382,
            381,
            380,
            374,
            373,
            390,
            249,
            263,
            466,
            388,
            387,
            386,
            385,
            384,
            398,
        ),
        cx + 20.0,
        cy - 14.0,
        10.0,
        5.0,
    )
    _place_loop(
        (
            61,
            146,
            91,
            181,
            84,
            17,
            314,
            405,
            321,
            375,
            291,
            409,
            270,
            269,
            267,
            0,
            37,
            39,
            40,
            185,
        ),
        cx,
        cy + 26.0,
        18.0,
        8.0,
    )
    return pts


def _synthetic_pose_17() -> list[tuple[float, float, float]]:
    return [
        (300.0, 100.0, 0.95),  # 0 nose
        (285.0, 90.0, 0.95),  # 1 left_eye
        (315.0, 90.0, 0.95),  # 2 right_eye
        (268.0, 98.0, 0.90),  # 3 left_ear
        (332.0, 98.0, 0.90),  # 4 right_ear
        (240.0, 180.0, 0.95),  # 5 left_shoulder
        (360.0, 180.0, 0.95),  # 6 right_shoulder
        (190.0, 260.0, 0.90),  # 7 left_elbow
        (410.0, 260.0, 0.90),  # 8 right_elbow
        (150.0, 340.0, 0.90),  # 9 left_wrist
        (450.0, 340.0, 0.90),  # 10 right_wrist
        (260.0, 340.0, 0.95),  # 11 left_hip
        (340.0, 340.0, 0.95),  # 12 right_hip
        (250.0, 480.0, 0.90),  # 13 left_knee
        (350.0, 480.0, 0.90),  # 14 right_knee
        (240.0, 620.0, 0.90),  # 15 left_ankle
        (360.0, 620.0, 0.90),  # 16 right_ankle
    ]


def test_crop_record_round_trip_and_validation(monkeypatch):
    cs, _, _ = _load_modules(monkeypatch)
    rec = cs.CropRecord(
        orig_size=(1200, 900),
        crop_box=(100, 150, 420, 390),
        pad_ltrb=(0, 32, 0, 32),
        model_size=(512, 448),
        part_label="face",
        margin_ratio=0.3,
    )
    payload = json.loads(json.dumps(rec.to_dict()))
    restored = cs.CropRecord.from_dict(payload)
    assert restored == rec

    bad_payload = rec.to_dict()
    bad_payload["crop_box"] = [100, 150, 1300, 390]
    with pytest.raises(ValueError, match="out of bounds"):
        cs.CropRecord.from_dict(bad_payload)

    bad_pad = rec.to_dict()
    bad_pad["pad_ltrb"] = [300, 0, 300, 0]
    with pytest.raises(ValueError, match="unpadded"):
        cs.CropRecord.from_dict(bad_pad)


def test_crop_for_refinement_snapping_aspect_and_errors(monkeypatch):
    cs, _, gr_stub = _load_modules(monkeypatch)
    img = _gradient_image(1600, 1200)

    # Small tall mask -> upscaled with min_side=256 and padded symmetrically to x32.
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rectangle((400, 300, 440, 400), fill=255)
    cropped, cropped_mask, rec = cs.crop_for_refinement(
        img,
        mask,
        margin_ratio=0.25,
        min_side=256,
        max_side=1024,
        multiple_of=32,
        part_label="left_hand",
    )
    assert cropped.size == rec.model_size
    assert cropped_mask is not None and cropped_mask.size == rec.model_size
    assert rec.model_size[0] >= 256 and rec.model_size[1] >= 256
    assert rec.model_size[0] % 32 == 0 and rec.model_size[1] % 32 == 0
    assert rec.model_size[0] <= 1024 and rec.model_size[1] <= 1024
    assert rec.part_label == "left_hand"

    # Aspect ratio of unpadded region matches crop_box within 1.5%.
    cw = rec.crop_box[2] - rec.crop_box[0]
    ch = rec.crop_box[3] - rec.crop_box[1]
    pl, pt, pr, pb = rec.pad_ltrb
    uw = rec.model_size[0] - pl - pr
    uh = rec.model_size[1] - pt - pb
    assert (uw / uh) == pytest.approx(cw / ch, rel=0.015)

    # Neutral gray padding when padded.
    if pl > 0:
        assert cropped.getpixel((0, cropped.height // 2)) == (128, 128, 128)
        assert cropped_mask.getpixel((0, cropped.height // 2)) == 0

    # Large wide box -> clamped to max_side=1024 and snapped to x32.
    big_crop, big_mask, big_rec = cs.crop_for_refinement(
        img,
        None,
        box=(0, 200, 1600, 600),
        margin_ratio=0.0,
        min_side=256,
        max_side=1024,
        multiple_of=32,
    )
    assert big_mask is None
    assert big_crop.size == big_rec.model_size
    assert max(big_rec.model_size) <= 1024
    assert big_rec.model_size[0] % 32 == 0 and big_rec.model_size[1] % 32 == 0
    assert min(big_rec.model_size) >= 256

    # Empty mask raises gr.Error.
    empty_mask = Image.new("L", img.size, 0)
    with pytest.raises(gr_stub.Error, match="empty"):
        cs.crop_for_refinement(img, empty_mask)

    # Missing image raises gr.Error.
    with pytest.raises(gr_stub.Error):
        cs.crop_for_refinement(None, mask)


def test_stitch_refined_identity_and_outside_box_invariant(monkeypatch):
    cs, _, _ = _load_modules(monkeypatch)
    orig = _gradient_image(640, 480)
    mask = Image.new("L", orig.size, 0)
    ImageDraw.Draw(mask).rectangle((180, 120, 340, 280), fill=255)

    cropped, cropped_mask, rec = cs.crop_for_refinement(orig, mask, margin_ratio=0.25)
    stitched = cs.stitch_refined(
        orig,
        cropped,
        rec.to_dict(),
        mask=cropped_mask,
        feather_px=12,
        color_match=False,
        blend_mode="feather",
    )
    assert stitched.size == orig.size

    # Identity round-trip stays very close inside crop_box and strictly zero outside.
    orig_arr = np.asarray(orig, dtype=np.int16)
    out_arr = np.asarray(stitched, dtype=np.int16)
    diff = np.abs(out_arr - orig_arr)
    x0, y0, x1, y1 = rec.crop_box
    outside = np.ones(diff.shape[:2], dtype=bool)
    outside[y0:y1, x0:x1] = False
    assert int(diff[outside].max()) == 0
    assert float(diff[y0:y1, x0:x1].mean()) < 1.5


def test_stitch_refined_feather_color_match_poisson_fallback_and_resize(monkeypatch):
    cs, _, _ = _load_modules(monkeypatch)
    orig = Image.new("RGB", (512, 512), (100, 120, 140))
    crop_img, crop_mask, rec = cs.crop_for_refinement(
        orig,
        box=(160, 160, 352, 352),
        margin_ratio=0.2,
        min_side=256,
        max_side=512,
        multiple_of=32,
    )
    assert crop_mask is None

    # Create a brightness-shifted refined image at a different resolution (2x model_size).
    shifted = Image.fromarray(
        np.clip(np.asarray(crop_img, dtype=np.int16) + 55, 0, 255).astype(np.uint8),
        mode="RGB",
    ).resize((rec.model_size[0] * 2, rec.model_size[1] * 2), Image.Resampling.BILINEAR)

    # Color match should pull the shifted ring back near (100, 120, 140).
    x0, y0, x1, y1 = rec.crop_box
    orig_crop = orig.crop(rec.crop_box)
    raw_mask = Image.new("L", orig_crop.size, 0)
    ImageDraw.Draw(raw_mask).rectangle(
        (24, 24, orig_crop.width - 25, orig_crop.height - 25), fill=255
    )
    shifted_crop = Image.new("RGB", orig_crop.size, (155, 175, 195))
    matched = cs.color_match_border(orig_crop, shifted_crop, raw_mask, ring_px=16)
    center_px = matched.getpixel((orig_crop.width // 2, orig_crop.height // 2))
    assert abs(center_px[0] - 100) <= 2
    assert abs(center_px[1] - 120) <= 2
    assert abs(center_px[2] - 140) <= 2

    # Force cv2 import failure to verify clean Poisson -> feather fallback with 2x refined image.
    real_import = builtins.__import__

    def _block_cv2(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("cv2 blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_cv2)

    stitched_poisson = cs.stitch_refined(
        orig, shifted, rec, feather_px=16, color_match=False, blend_mode="poisson"
    )
    stitched_feather = cs.stitch_refined(
        orig, shifted, rec, feather_px=16, color_match=False, blend_mode="feather"
    )
    assert ImageChops.difference(stitched_poisson, stitched_feather).getbbox() is None

    # Pixels outside crop_box remain bit-identical, and border transitions smoothly.
    arr = np.asarray(stitched_feather, dtype=np.int16)
    assert int(arr[y0 - 1, x0:x1, 0].max()) == 100
    edge_val = int(arr[y0 + 1, (x0 + x1) // 2, 0])
    inner_val = int(arr[(y0 + y1) // 2, (x0 + x1) // 2, 0])
    assert 100 <= edge_val < inner_val <= 155


def test_inverse_affine_facemesh_matches_cull_measure_forward(monkeypatch):
    _, bp, _ = _load_modules(monkeypatch)
    # Exact forward affine formula from qwen-image-gradio/tabs/cull_measure.py:101-105.
    crop_box = (120.0, 80.0, 140.0, 160.0)
    x, y, w, h = crop_box
    for roi_scale in (1.5, 1.55):
        mesh_side = 256
        side = roi_scale * max(w, h)
        s = mesh_side / side
        cx, cy = x + w / 2.0, y + h / 2.0
        tx = mesh_side / 2.0 - s * cx
        ty = mesh_side / 2.0 - s * cy

        orig_pts = [(125.5, 92.25), (190.0, 160.0), (245.75, 232.5)]
        pts_256 = [(s * px + tx, s * py + ty, 0.123) for px, py in orig_pts]
        round_trip = bp.inverse_affine_facemesh(
            pts_256, crop_box, mesh_side=mesh_side, roi_scale=roi_scale
        )
        for (ox, oy), (rx, ry) in zip(orig_pts, round_trip, strict=True):
            assert rx == pytest.approx(ox, abs=1e-6)
            assert ry == pytest.approx(oy, abs=1e-6)


def test_facemesh_part_mask_all_parts(monkeypatch):
    _, bp, _ = _load_modules(monkeypatch)
    pts = _synthetic_facemesh_478(cx=200.0, cy=180.0)
    masks = {}
    boxes = {}
    for part in ("face", "eyes", "left_eye", "right_eye", "mouth"):
        mask, bbox = bp.facemesh_part_mask(pts, (400, 400), part, expand_px=4)
        assert mask.size == (400, 400)
        assert mask.mode == "L"
        assert bbox[2] > bbox[0] and bbox[3] > bbox[1]
        masks[part] = np.asarray(mask) > 127
        boxes[part] = bbox

    # Eyes union covers both individual eye masks.
    assert np.array_equal(masks["eyes"], masks["left_eye"] | masks["right_eye"])
    # Left eye is left of right eye (matching cull_measure.EAR_IDS image-left/right convention).
    assert boxes["left_eye"][0] < boxes["right_eye"][0]
    # Mouth is below eyes.
    assert boxes["mouth"][1] > boxes["left_eye"][3]
    # Face area is strictly larger than eyes or mouth.
    assert int(masks["face"].sum()) > int(masks["eyes"].sum())
    assert int(masks["face"].sum()) > int(masks["mouth"].sum())


def test_yolo_pose_part_box_parts_and_low_conf(monkeypatch):
    _, bp, _ = _load_modules(monkeypatch)
    kps = _synthetic_pose_17()
    size = (600, 720)

    head_box = bp.yolo_pose_part_box(kps, size, "head")
    face_box = bp.yolo_pose_part_box(kps, size, "face")
    lh_box = bp.yolo_pose_part_box(kps, size, "left_hand")
    rh_box = bp.yolo_pose_part_box(kps, size, "right_hand")
    lf_box = bp.yolo_pose_part_box(kps, size, "left_foot")
    rf_box = bp.yolo_pose_part_box(kps, size, "right_foot")

    for box in (head_box, face_box, lh_box, rh_box, lf_box, rf_box):
        assert box is not None
        x0, y0, x1, y1 = box
        assert 0 <= x0 < x1 <= size[0]
        assert 0 <= y0 < y1 <= size[1]

    # Head encloses face box.
    assert head_box[0] <= face_box[0] and head_box[1] <= face_box[1]
    assert head_box[2] >= face_box[2] and head_box[3] >= face_box[3]
    # Extrapolated left hand is beyond left wrist (x=150, y=340).
    assert (lh_box[0] + lh_box[2]) / 2.0 < 150.0
    assert (lh_box[1] + lh_box[3]) / 2.0 > 340.0
    # Extrapolated right hand is beyond right wrist (x=450, y=340).
    assert (rh_box[0] + rh_box[2]) / 2.0 > 450.0
    # Left foot is left of right foot.
    assert lf_box[0] < rf_box[0]

    # Low-confidence keypoints are rejected cleanly.
    low_kps = list(kps)
    low_kps[9] = (150.0, 340.0, 0.1)
    assert bp.yolo_pose_part_box(low_kps, size, "left_hand", min_conf=0.25) is None
    low_head = [(px, py, 0.05) for px, py, _ in kps]
    assert bp.yolo_pose_part_box(low_head, size, "head", min_conf=0.25) is None


def test_nudenet_part_boxes_mapping_and_clamping(monkeypatch):
    _, bp, _ = _load_modules(monkeypatch)
    dets_xywh = [
        {"class": "FACE_FEMALE", "box": [-10, 20, 100, 120], "score": 0.92},
        {"class": "FACE_MALE", "box": [200, 30, 80, 90], "score": 0.70},
        {"class": "FEET_EXPOSED", "box": [250, 300, 90, 110], "score": 0.85},
        {"class": "FEET_COVERED", "box": [80, 310, 80, 120], "score": 0.80},
        {"class": "BELLY_EXPOSED", "box": [120, 180, 100, 80], "score": 0.99},
    ]
    size = (320, 400)
    faces = bp.nudenet_part_boxes(dets_xywh, size, "face")
    assert faces == [(0, 20, 90, 140), (200, 30, 280, 120)]

    left_feet = bp.nudenet_part_boxes(dets_xywh, size, "left_foot")
    right_feet = bp.nudenet_part_boxes(dets_xywh, size, "right_foot")
    assert left_feet == [(80, 310, 160, 400)]
    assert right_feet == [(250, 300, 320, 400)]

    # Verify xyxy mode matches tabs/nsfw_check.py output format.
    dets_xyxy = [{"class": "FACE_FEMALE", "box": [10, 20, 110, 140], "score": 0.88}]
    assert bp.nudenet_part_boxes(dets_xyxy, size, "face", box_format="xyxy") == [
        (10, 20, 110, 140)
    ]
    assert bp.nudenet_part_boxes(dets_xywh, size, "left_hand") == []


def test_isolate_body_part_fallback_and_errors(monkeypatch):
    _, bp, gr_stub = _load_modules(monkeypatch)
    img = _gradient_image(400, 400)

    # Stub cull_measure returning no session and nsfw_check returning a face box.
    cull_stub = types.ModuleType("tabs.cull_measure")
    cull_stub.prepare = lambda: None
    nsfw_stub = types.ModuleType("tabs.nsfw_check")
    nsfw_stub.detect = lambda im, key, thr: [
        {"class": "FACE_FEMALE", "box": [100, 80, 240, 220], "score": 0.9}
    ]
    monkeypatch.setitem(sys.modules, "tabs.cull_measure", cull_stub)
    monkeypatch.setitem(sys.modules, "tabs.nsfw_check", nsfw_stub)

    mask, box, source = bp.isolate_body_part(img, "face")
    assert source == "nudenet_v3.4"
    assert box == (100, 80, 240, 220)
    assert mask.size == img.size and mask.getbbox() == box

    # Invalid part raises gr.Error.
    with pytest.raises(gr_stub.Error, match="Unknown body part"):
        bp.isolate_body_part(img, "elbow_tip")

    # When detector finds nothing, raises gr.Error.
    nsfw_stub.detect = lambda im, key, thr: []
    with pytest.raises(gr_stub.Error, match="Could not isolate"):
        bp.isolate_body_part(img, "face")
