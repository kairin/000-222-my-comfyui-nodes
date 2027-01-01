"""Offline unit tests for Vision Lab stage-batched patient photo workflow."""

from __future__ import annotations

import csv
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "qwen-image-gradio"


def _load_pipeline(monkeypatch):
    monkeypatch.syspath_prepend(str(APP_DIR))
    monkeypatch.delitem(sys.modules, "tabs.batch_photo_pipeline", raising=False)
    return importlib.import_module("tabs.batch_photo_pipeline")


def _make_portrait(
    path: Path,
    *,
    size: tuple[int, int] = (400, 600),
    bg_color: tuple[int, int, int] = (40, 140, 60),
    face_color: tuple[int, int, int] = (220, 180, 150),
    face_box_xywh: tuple[int, int, int, int] = (140, 80, 120, 150),
) -> Path:
    img = Image.new("RGB", size, bg_color)
    draw = ImageDraw.Draw(img)
    x, y, w, h = face_box_xywh
    draw.rectangle([x, y, x + w, y + h], fill=face_color)
    draw.rectangle([x - 40, y + h + 10, x + w + 40, size[1] - 20], fill=(70, 90, 130))
    img.save(path)
    return path


def _make_spy_backends(
    events: list[str],
    *,
    people_map: dict[tuple[int, int, int], list[list[int]]] | None = None,
    faces_map: dict[tuple[int, int, int], list[dict]] | None = None,
    anatomy_map: dict[tuple[int, int, int], list[dict]] | None = None,
):
    """Build spy backends keyed by top-left pixel RGB of each synthetic image."""
    people_map = people_map or {}
    faces_map = faces_map or {}
    anatomy_map = anatomy_map or {}
    gen_inputs: list[tuple[str, tuple[int, int, int], bool]] = []

    def _key(img: Image.Image) -> tuple[int, int, int]:
        return tuple(int(c) for c in img.getpixel((0, 0)))

    def detect_people(img: Image.Image) -> list[list[int]]:
        k = _key(img)
        events.append(f"1a_detect_people:{k[0]}")
        return people_map.get(k, [[60, 40, 340, 580]])

    def release_people() -> list[str]:
        events.append("1a_release_people")
        return ["yolo26"]

    def detect_faces_age(img: Image.Image) -> dict:
        k = _key(img)
        events.append(f"1b_detect_faces_age:{k[0]}")
        return {"faces": faces_map.get(k, [])}

    def release_faces_age() -> list[str]:
        events.append("1b_release_faces_age")
        return ["face_age"]

    def detect_anatomy(img: Image.Image, threshold: float) -> list[dict]:
        k = _key(img)
        events.append(f"1c_detect_anatomy:{k[0]}")
        return anatomy_map.get(k, [])

    def release_anatomy() -> list[str]:
        events.append("1c_release_anatomy")
        return ["nudenet"]

    def segment_subject(
        img: Image.Image, target_person_box: list[int] | None
    ) -> Image.Image:
        k = _key(img)
        events.append(f"2_segment_subject:{k[0]}")
        mask = Image.new("L", img.size, 0)
        draw = ImageDraw.Draw(mask)
        box = target_person_box or [80, 60, 320, 580]
        draw.rectangle(box, fill=255)
        return mask

    def release_segment() -> list[str]:
        events.append("2_release_segment")
        return ["sam3"]

    def free_vram() -> list[str]:
        events.append("free_vram")
        return ["heavy"]

    def generate_output(
        base_image: Image.Image,
        recipe: dict,
        *,
        mask_image: Image.Image | None = None,
        reference_image: Image.Image | None = None,
    ) -> Image.Image:
        out_key = recipe["key"]
        base_rgb = _key(base_image)
        events.append(f"3_generate:{out_key}")
        gen_inputs.append((out_key, base_rgb, mask_image is not None))
        if out_key == "attire_prepass":
            # Distinct marker color so downstream calls prove they used prepass output.
            return Image.new("RGB", (512, 640), (11, 222, 33))
        return Image.new("RGB", (512, 640), (200, 210, 220))

    def release_generator() -> list[str]:
        events.append("3_release_generator")
        return ["generator"]

    backends = {
        "detect_people": detect_people,
        "release_people": release_people,
        "detect_faces_age": detect_faces_age,
        "release_faces_age": release_faces_age,
        "detect_anatomy": detect_anatomy,
        "release_anatomy": release_anatomy,
        "segment_subject": segment_subject,
        "release_segment": release_segment,
        "free_vram": free_vram,
        "generate_output": generate_output,
        "release_generator": release_generator,
    }
    return backends, gen_inputs


def test_import_has_no_tab_id_and_no_gpu_imports(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    assert not hasattr(mod, "TAB_ID")
    for heavy in ("torch", "ultralytics", "onnxruntime", "diffusers", "cv2"):
        assert heavy not in sys.modules


def test_consent_fail_closed(monkeypatch, tmp_path):
    mod = _load_pipeline(monkeypatch)
    img_path = _make_portrait(tmp_path / "patient.png")
    config = mod.WorkflowConfig(consent_confirmed=False)
    orch = mod.BatchPhotoOrchestrator(backends={})

    with pytest.raises(ValueError, match="consent"):
        orch.run_pass_1_triage_and_segment([img_path], config, tmp_path / "out")

    dummy_result = mod.BatchRunResult(run_id="r1", output_dir=str(tmp_path / "out"))
    with pytest.raises(ValueError, match="consent"):
        orch.run_pass_2_generate_outputs(dummy_result, config)

    with pytest.raises(ValueError, match="consent"):
        orch.run_one_pass([img_path], config, tmp_path / "out")


def test_age_safety_floor_clamped_to_18(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    faces = [{"face": 1, "box": [10, 10, 50, 60], "age_years": 17.5}]
    res = mod.triage_faces_and_age(faces, min_age=5.0)
    assert res["effective_min_age"] == mod.MIN_AGE_SAFETY_FLOOR == 18.0
    assert res["status"] == "skipped_age"
    assert res["qualifying_count"] == 0
    assert res["faces"][0]["qualifies"] is False

    adult = [{"face": 1, "box": [10, 10, 50, 60], "age_years": 18.0}]
    res_adult = mod.triage_faces_and_age(adult, min_age=5.0)
    assert res_adult["effective_min_age"] == 18.0
    assert res_adult["status"] == "triage_pass"
    assert res_adult["qualifying_count"] == 1


def test_multi_person_and_age_policies(monkeypatch):
    mod = _load_pipeline(monkeypatch)

    # No faces -> skipped_no_face
    r_none = mod.triage_faces_and_age([], people_count=1)
    assert r_none["status"] == "skipped_no_face"

    # All too young -> skipped_age
    r_young = mod.triage_faces_and_age(
        [
            {"face": 1, "box": [10, 10, 40, 40], "age_years": 25.0},
            {"face": 2, "box": [80, 10, 40, 40], "age_years": 40.0},
        ],
        min_age=55.0,
    )
    assert r_young["status"] == "skipped_age"

    # max_age excludes older face
    r_max = mod.triage_faces_and_age(
        [{"face": 1, "box": [10, 10, 40, 40], "age_years": 85.0}],
        min_age=55.0,
        max_age=75.0,
    )
    assert r_max["status"] == "skipped_age"

    # isolate_elderly ignores younger bystander
    mixed = [
        {"face": 1, "box": [20, 20, 50, 60], "age_years": 30.0},
        {"face": 2, "box": [150, 20, 55, 65], "age_years": 72.0},
    ]
    r_iso = mod.triage_faces_and_age(
        mixed, people_count=2, min_age=55.0, multi_person_policy="isolate_elderly"
    )
    assert r_iso["status"] == "triage_pass"
    assert r_iso["qualifying_count"] == 1
    assert r_iso["ignored_count"] == 1
    assert r_iso["target_face"]["face"] == 2
    assert r_iso["faces"][0]["qualifies"] is False
    assert r_iso["faces"][1]["qualifies"] is True

    # isolate_elderly flags multiple qualifying adults as ambiguous
    two_seniors = [
        {"face": 1, "box": [20, 20, 50, 60], "age_years": 65.0},
        {"face": 2, "box": [150, 20, 55, 65], "age_years": 78.0},
    ]
    r_amb = mod.triage_faces_and_age(
        two_seniors,
        people_count=2,
        min_age=55.0,
        multi_person_policy="isolate_elderly",
    )
    assert r_amb["status"] == "review_required"
    assert r_amb["target_face"] is None
    assert r_amb["qualifying_count"] == 2

    # review_all_multi flags multi-person scene even with 1 qualifying adult
    r_rev = mod.triage_faces_and_age(
        mixed, people_count=2, min_age=55.0, multi_person_policy="review_all_multi"
    )
    assert r_rev["status"] == "review_required"

    # skip_multi skips multi-person scene
    r_skip = mod.triage_faces_and_age(
        mixed, people_count=2, min_age=55.0, multi_person_policy="skip_multi"
    )
    assert r_skip["status"] == "skipped_multi"


def test_triage_anatomy_filtering(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    dets = [
        {"class": "FACE_FEMALE", "score": 0.95, "box": [10, 10, 50, 50]},
        {"class": "BELLY_COVERED", "score": 0.88, "box": [20, 60, 80, 120]},
        {"class": "BELLY_EXPOSED", "score": 0.29, "box": [20, 60, 80, 120]},
        {"class": "FEMALE_BREAST_EXPOSED", "score": 0.55, "box": [25, 50, 95, 110]},
    ]
    flagged, matched = mod.triage_anatomy(dets, threshold=0.30)
    assert flagged is True
    assert len(matched) == 1
    assert matched[0]["class"] == "FEMALE_BREAST_EXPOSED"

    flagged_hi, matched_hi = mod.triage_anatomy(dets, threshold=0.80)
    assert flagged_hi is False
    assert matched_hi == []


def test_make_sg_passport_photo_framing_and_background(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    img = Image.new("RGB", (400, 600), (20, 180, 40))
    draw = ImageDraw.Draw(img)
    face_box = (140, 100, 120, 160)
    draw.rectangle([140, 100, 260, 260], fill=(220, 175, 145))

    mask = Image.new("L", (400, 600), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rectangle([110, 70, 290, 500], fill=255)

    passport, check = mod.make_sg_passport_photo(
        img, face_box, subject_mask=mask, bg_color=(255, 255, 255)
    )
    assert passport.size == (400, 514)
    assert check["size"] == [400, 514]
    assert check["generative_face_edit"] is False
    assert check["background_replaced"] is True
    assert check["centered_ok"] is True
    assert 0.50 <= check["face_height_ratio"] <= 0.72
    assert check["ica_ready"] is True
    assert isinstance(check["notes"], list)

    # Corners replaced by solid white background.
    assert passport.getpixel((5, 5)) == (255, 255, 255)
    assert passport.getpixel((394, 5)) == (255, 255, 255)
    # Center of face retains original skin hue.
    cx, cy = 200, 250
    r, g, b = passport.getpixel((cx, cy))
    assert r > 180 and g > 140 and b > 120


def test_build_attire_transfer_mask_protects_face(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    face_box = (140, 80, 120, 140)
    person_box = (90, 50, 310, 540)
    dets = [{"class": "BELLY_EXPOSED", "score": 0.9, "box": [120, 240, 280, 380]}]
    subject = Image.new("L", (400, 600), 0)
    ImageDraw.Draw(subject).rectangle([100, 60, 300, 520], fill=255)

    mask = mod.build_attire_transfer_mask(
        (400, 600),
        person_box,
        face_box,
        dets,
        subject_mask=subject,
    )
    assert mask.mode == "L"
    assert mask.size == (400, 600)
    arr = np.asarray(mask)

    # Entire expanded face + head box MUST be strictly 0.
    fx, fy, fw, fh = face_box
    ex1 = max(0, round(fx - 0.25 * fw))
    ey1 = max(0, round(fy - 0.35 * fh))
    ex2 = min(399, round(fx + fw + 0.25 * fw))
    ey2 = min(599, round(fy + fh + 0.15 * fh))
    assert np.all(arr[ey1 : ey2 + 1, ex1 : ex2 + 1] == 0)

    # Clothing / exposed torso inside subject mask MUST be 255.
    assert arr[300, 200] == 255
    # Outside subject mask MUST be 0.
    assert arr[300, 20] == 0


def test_build_generation_prompts_prepass_and_hints(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    config = mod.WorkflowConfig(consent_confirmed=True)
    clean_item = mod.PatientItemState(
        item_id="item_001",
        source_name="clean.png",
        source_path="/tmp/clean.png",
        needs_attire_prepass=False,
    )
    clean_recipes = mod.build_generation_prompts(config, clean_item)
    assert "attire_prepass" not in clean_recipes
    assert "passport_sg" not in clean_recipes
    assert "portrait_upper" in clean_recipes
    assert "side_left" in clean_recipes
    assert "full_back" in clean_recipes
    for recipe in clean_recipes.values():
        assert "<mva>" in recipe["prompt"]
        assert "tattoos" in recipe["prompt"].lower()
        assert "jewelry" in recipe["prompt"].lower()

    flagged_item = mod.PatientItemState(
        item_id="item_002",
        source_name="flagged.png",
        source_path="/tmp/flagged.png",
        needs_attire_prepass=True,
    )
    flagged_recipes = mod.build_generation_prompts(config, flagged_item)
    assert next(iter(flagged_recipes.keys())) == "attire_prepass"
    assert flagged_recipes["attire_prepass"]["uses_mask"] is True


def test_stage_batched_call_order_and_quarantine_gate(monkeypatch, tmp_path):
    mod = _load_pipeline(monkeypatch)

    # 3 distinct images identified by their top-left RGB red channel.
    p1 = _make_portrait(tmp_path / "clean_a.png", bg_color=(10, 120, 60))
    p2 = _make_portrait(tmp_path / "clean_b.png", bg_color=(20, 120, 60))
    p3 = _make_portrait(tmp_path / "flagged.png", bg_color=(30, 120, 60))

    events: list[str] = []
    backends, gen_inputs = _make_spy_backends(
        events,
        faces_map={
            (10, 120, 60): [{"face": 1, "box": [140, 80, 120, 150], "age_years": 68.0}],
            (20, 120, 60): [{"face": 1, "box": [140, 80, 120, 150], "age_years": 74.0}],
            (30, 120, 60): [{"face": 1, "box": [140, 80, 120, 150], "age_years": 70.0}],
        },
        anatomy_map={
            (10, 120, 60): [],
            (20, 120, 60): [],
            (30, 120, 60): [
                {
                    "class": "MALE_BREAST_EXPOSED",
                    "score": 0.85,
                    "box": [120, 260, 280, 380],
                }
            ],
        },
    )

    config = mod.WorkflowConfig(
        consent_confirmed=True,
        auto_generate_clean=True,
        outputs_requested=("passport_sg", "portrait_upper", "side_left"),
    )
    orch = mod.BatchPhotoOrchestrator(backends=backends)
    out_dir = tmp_path / "batch_out"
    result = orch.run_one_pass([p1, p2, p3], config, out_dir)

    # Verify strict stage ordering: ALL items finish stage N before release N.
    idx_1a_last = max(
        i for i, e in enumerate(events) if e.startswith("1a_detect_people:")
    )
    idx_1a_rel = events.index("1a_release_people")
    idx_1b_first = min(
        i for i, e in enumerate(events) if e.startswith("1b_detect_faces_age:")
    )
    idx_1b_last = max(
        i for i, e in enumerate(events) if e.startswith("1b_detect_faces_age:")
    )
    idx_1b_rel = events.index("1b_release_faces_age")
    idx_1c_first = min(
        i for i, e in enumerate(events) if e.startswith("1c_detect_anatomy:")
    )
    idx_1c_last = max(
        i for i, e in enumerate(events) if e.startswith("1c_detect_anatomy:")
    )
    idx_1c_rel = events.index("1c_release_anatomy")
    idx_2_first = min(
        i for i, e in enumerate(events) if e.startswith("2_segment_subject:")
    )
    idx_2_last = max(
        i for i, e in enumerate(events) if e.startswith("2_segment_subject:")
    )
    idx_2_rel = events.index("2_release_segment")
    idx_2_free = events.index("free_vram", idx_2_rel)
    idx_3_first = min(i for i, e in enumerate(events) if e.startswith("3_generate:"))
    idx_3_last = max(i for i, e in enumerate(events) if e.startswith("3_generate:"))
    idx_3_rel = events.index("3_release_generator")
    idx_3_free = events.index("free_vram", idx_3_rel)

    assert idx_1a_last < idx_1a_rel < idx_1b_first
    assert idx_1b_last < idx_1b_rel < idx_1c_first
    assert idx_1c_last < idx_1c_rel < idx_2_first
    assert idx_2_last < idx_2_rel < idx_2_free < idx_3_first
    assert idx_3_last < idx_3_rel < idx_3_free

    # Clean items completed; flagged item stayed quarantined (no prepass/gen yet).
    by_id = {item.item_id: item for item in result.items}
    assert by_id["item_001"].status == "completed"
    assert by_id["item_002"].status == "completed"
    assert by_id["item_003"].status == "review_required"
    assert by_id["item_003"].needs_attire_prepass is True
    assert by_id["item_003"].approved is False
    assert "attire_prepass" not in by_id["item_003"].outputs
    assert "portrait_upper" not in by_id["item_003"].outputs
    assert Path(by_id["item_003"].review_boxed_path).is_file()
    assert Path(by_id["item_003"].review_blurred_path).is_file()
    assert Path(by_id["item_003"].outputs["passport_sg"]).is_file()

    # Now explicitly approve item_003 -> attire_prepass MUST run FIRST and feed downstream.
    events.clear()
    gen_inputs.clear()
    result = orch.run_pass_2_generate_outputs(result, config, approved_ids=["item_003"])
    by_id = {item.item_id: item for item in result.items}
    assert by_id["item_003"].status == "completed"
    assert by_id["item_003"].approved is True
    assert "attire_prepass" in by_id["item_003"].outputs
    assert gen_inputs[0] == ("attire_prepass", (30, 120, 60), True)
    assert gen_inputs[1] == ("portrait_upper", (11, 222, 33), False)
    assert gen_inputs[2] == ("side_left", (11, 222, 33), False)
    assert events[-2:] == ["3_release_generator", "free_vram"]


def test_rejected_manifest_csv_and_round_trip(monkeypatch, tmp_path):
    mod = _load_pipeline(monkeypatch)
    p1 = _make_portrait(tmp_path / "patient_a.png", bg_color=(40, 100, 50))
    events: list[str] = []
    backends, _ = _make_spy_backends(
        events,
        faces_map={
            (40, 100, 50): [{"face": 1, "box": [140, 80, 120, 150], "age_years": 66.0}]
        },
        anatomy_map={
            (40, 100, 50): [
                {"class": "BUTTOCKS_EXPOSED", "score": 0.9, "box": [120, 300, 280, 440]}
            ]
        },
    )
    config = mod.WorkflowConfig(consent_confirmed=True)
    orch = mod.BatchPhotoOrchestrator(backends=backends)
    result = orch.run_pass_1_triage_and_segment([p1], config, tmp_path / "out")

    # Reject flagged item -> must never enter generation.
    events.clear()
    result = orch.run_pass_2_generate_outputs(result, config, rejected_ids=["item_001"])
    assert result.items[0].status == "rejected"
    assert not any(e.startswith("3_generate:") for e in events)

    # Manifest and CSV exist and match state.
    manifest_file = Path(result.manifest_path)
    csv_file = Path(result.summary_csv_path)
    assert manifest_file.is_file()
    assert csv_file.is_file()

    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    restored = mod.BatchRunResult.from_dict(manifest_data)
    assert restored.to_dict() == result.to_dict()

    with csv_file.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["item_id"] == "item_001"
    assert rows[0]["status"] == "rejected"


def test_default_dry_run_generator_backend_offline(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    backends = mod.default_vision_lab_backends("dry_run")
    base = Image.new("RGB", (300, 400), (120, 130, 140))
    item = mod.PatientItemState(
        item_id="item_001",
        source_name="p.png",
        source_path="/tmp/p.png",
        needs_attire_prepass=False,
    )
    recipe = mod.build_generation_prompts(
        mod.WorkflowConfig(consent_confirmed=True), item
    )["portrait_upper"]
    card = backends["generate_output"](base, recipe)
    assert isinstance(card, Image.Image)
    assert card.size == tuple(recipe["aspect_size"])
    assert backends["release_generator"]() == []


def test_live_qwen_backend_passes_temp_path_and_composites_mask(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    seen: dict = {}

    def _fake_generate(prompt, negative, refs, w, h, steps, cfg, seed, lora_state):
        seen["refs"] = list(refs)
        assert len(refs) == 1
        assert isinstance(refs[0], str)
        assert Path(refs[0]).is_file()
        with Image.open(refs[0]) as opened:
            assert opened.size == (80, 100)
        # Return a solid green PIL image (matching live app.generate contract).
        return Image.new("RGB", (w, h), (0, 220, 0)), "ok"

    app_stub = types.ModuleType("app")
    app_stub.generate = _fake_generate
    monkeypatch.setitem(sys.modules, "app", app_stub)

    base = Image.new("RGB", (80, 100), (200, 10, 10))
    mask = Image.new("L", (80, 100), 0)
    ImageDraw.Draw(mask).rectangle([10, 50, 70, 95], fill=255)
    backends = mod.default_vision_lab_backends("qwen")
    recipe = {
        "prompt": "clean shirt",
        "negative_prompt": "",
        "aspect_size": (64, 80),
        "uses_mask": True,
    }

    with pytest.raises(ValueError, match="mask_image"):
        backends["generate_output"](base, recipe, mask_image=None, reference_image=base)

    out = backends["generate_output"](
        base, recipe, mask_image=mask, reference_image=base
    )
    assert out.size == base.size
    # Protected upper/face pixel stays bit-identical to base.
    assert out.getpixel((40, 20)) == (200, 10, 10)
    # Masked lower/attire pixel reflects edited image.
    assert out.getpixel((40, 70)) == (0, 220, 0)
    # Temp ref file was removed in finally.
    assert not Path(seen["refs"][0]).exists()


def test_live_ideogram_backend_enforces_face_protected_mask(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    ideogram_stub = types.ModuleType("tabs.ideogram")
    ideogram_stub._run = lambda *args, **kwargs: (
        Image.new("RGB", (64, 80), (0, 0, 230)),
        "ok",
    )
    monkeypatch.setitem(sys.modules, "tabs.ideogram", ideogram_stub)

    base = Image.new("RGB", (80, 100), (180, 40, 40))
    mask = Image.new("L", (80, 100), 0)
    ImageDraw.Draw(mask).rectangle([15, 55, 65, 95], fill=255)
    backends = mod.default_vision_lab_backends("ideogram")
    recipe = {"prompt": "clean shirt", "aspect_size": (64, 80), "uses_mask": True}

    with pytest.raises(ValueError, match="mask_image"):
        backends["generate_output"](base, recipe, mask_image=None, reference_image=base)

    out = backends["generate_output"](
        base, recipe, mask_image=mask, reference_image=base
    )
    assert out.size == base.size
    assert out.getpixel((40, 20)) == (180, 40, 40)
    assert out.getpixel((40, 75)) == (0, 0, 230)


def test_segment_subject_scales_target_person_box_for_downscaled_sam3(monkeypatch):
    mod = _load_pipeline(monkeypatch)
    drawn = Image.new("RGB", (200, 100), (0, 0, 0))
    labels = np.zeros((100, 200), dtype=np.int32)
    labels[:, :80] = 1
    labels[:, 120:] = 2
    found = types.SimpleNamespace(
        labels=labels,
        boxes=[[0, 0, 80, 100], [120, 0, 200, 100]],
    )
    sam_stub = types.ModuleType("tabs.sam3_model")
    sam_stub.load = lambda: None
    sam_stub.segment_image = lambda *a, **kw: (drawn, found, "")
    sam_stub.mask_image = lambda lbl: Image.fromarray(
        np.where(lbl > 0, 255, 0).astype(np.uint8), mode="L"
    )
    monkeypatch.setitem(sys.modules, "tabs.sam3_model", sam_stub)

    # Original image is 2x wider/taller than SAM3 drawn output.
    big_img = Image.new("RGB", (400, 200), (10, 10, 10))
    # Target box in original coordinates maps to [130, 10, 190, 90] in drawn space (label 2).
    mask = mod.default_vision_lab_backends("dry_run")["segment_subject"](
        big_img, [260, 20, 380, 180]
    )
    assert mask is not None
    assert mask.getpixel((40, 50)) == 0
    assert mask.getpixel((150, 50)) == 255
