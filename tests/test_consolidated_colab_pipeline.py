"""Offline tests for the consolidated Colab stage pipeline and notebook generator."""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.machinery
import io
import json
import os
import re
import shutil
import subprocess
import sys
import types
import urllib.request
from collections.abc import Callable
from pathlib import Path

import nbformat
import pytest
from PIL import Image

from scripts import build_consolidated_colab as builder
from scripts import colab_release
from scripts import colab_stage_pipeline as csp

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "consolidated_comfy_colab.ipynb"

SRC_SHA = "a" * 64
OUT_SHA_1 = "1" * 64
OUT_SHA_2 = "2" * 64
OUT_SHA_3 = "3" * 64
OUT_SHA_4 = "4" * 64


def _execute_notebook_cells(
    nb: nbformat.NotebookNode,
    param_overrides: dict[str, object],
    *,
    after_cell_hooks: dict[str, Callable[[dict[str, object]], None]] | None = None,
    stop_after: str | None = None,
    initial_ns: dict[str, object] | None = None,
    start_after: str | None = None,
    cleanup: bool = True,
) -> dict[str, object]:
    saved_path = list(sys.path)
    saved_modules = {
        name: sys.modules.get(name)
        for name in (fname[:-3] for fname in builder.PINNED_MODULES)
    }
    ns: dict[str, object] = {} if initial_ns is None else initial_ns
    started = start_after is None
    try:
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            if not started:
                if cell.id == start_after:
                    started = True
                continue
            exec(compile(cell.source, f"cell:{cell.id}", "exec"), ns)  # noqa: S102
            if cell.id == "parameters":
                ns.update(param_overrides)
            if after_cell_hooks and cell.id in after_cell_hooks:
                after_cell_hooks[cell.id](ns)
            if stop_after is not None and cell.id == stop_after:
                break
        return ns
    finally:
        sys.path[:] = saved_path
        for name, mod in saved_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        if cleanup:
            for key in ("WORK", "MODULES_DIR"):
                created = ns.get(key)
                if isinstance(created, Path) and created.exists():
                    shutil.rmtree(created, ignore_errors=True)


def _sample_object_info(
    *,
    model_name: str = "kandinsky_imagesr2_bf16.safetensors",
    vae_name: str = "z_image_vae.safetensors",
    include_krea: bool = True,
) -> dict[str, object]:
    info: dict[str, object] = {
        "LoadImage": {},
        "SaveImage": {},
        "diffusion_models": [model_name],
        "KandinskyImageSR2Loader": {
            "input": {"required": {"model_name": [[model_name]]}}
        },
        "KandinskyImageSR2Upscale": {},
        "VAELoader": {"input": {"required": {"vae_name": [[vae_name]]}}},
        "SAM3_Detect": {},
        "MaskToImage": {},
        "UNETLoader": {},
        "ReferenceMultiLatent": {},
        "SamplerCustomAdvanced": {},
        "VAEEncodeForInpaint": {},
        "ImagePadForOutpaint": {},
    }
    if include_krea:
        info["UnetLoaderGGUF"] = {}
    return info


def test_deterministic_notebook_regeneration_and_validation(tmp_path):
    out_a = tmp_path / "run_a.ipynb"
    out_b = tmp_path / "run_b.ipynb"
    subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "build_consolidated_colab.py"), str(out_a)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "build_consolidated_colab.py"), str(out_b)],
        check=True,
    )
    bytes_a = out_a.read_bytes()
    bytes_b = out_b.read_bytes()
    assert bytes_a == bytes_b
    assert NOTEBOOK_PATH.is_file()
    assert NOTEBOOK_PATH.read_bytes() == bytes_a

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    raw_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "BUNDLED" not in raw_text and "base64" not in raw_text
    assert "qwen-loras" not in raw_text
    assert "qwen-models" not in raw_text
    assert csp.PINNED_KANDINSKY_NODE_REV in raw_text


def test_notebook_executes_offline_check_phase():
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    ns = _execute_notebook_cells(
        nb,
        {
            "phase": "check",
            "module_source_dir": str(SCRIPTS_DIR),
            "stage_order": ["subject_extract", "super_resolution"],
        },
    )
    assert ns["gnm_status"] == "held-unverified"
    assert [s["tool"] for s in ns["run_cfg"]["stages"]] == [
        "subject_extract",
        "super_resolution",
    ]
    sr_prompt = ns["sr_prompt"]
    upscale_node = next(
        n for n in sr_prompt.values() if n["class_type"] == "KandinskyImageSR2Upscale"
    )
    assert upscale_node["inputs"]["upscale_factor"] == "2"
    assert upscale_node["inputs"]["creativity"] == 2
    assert upscale_node["_meta"]["node_revision"] == csp.PINNED_KANDINSKY_NODE_REV
    assert ns["sample_manifest"]["node_revision"] == csp.PINNED_KANDINSKY_NODE_REV


def test_notebook_rejects_invalid_parameters_offline():
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    with pytest.raises(SystemExit, match="Parameter check failed"):
        _execute_notebook_cells(
            nb,
            {"phase": "check", "sr_scale": True, "module_source_dir": str(SCRIPTS_DIR)},
        )
    with pytest.raises(SystemExit, match="execute phase requires"):
        _execute_notebook_cells(
            nb,
            {"phase": "execute", "module_source_dir": str(SCRIPTS_DIR)},
        )


def test_notebook_fails_clearly_when_pinned_module_is_tampered(tmp_path):
    staged = tmp_path / "mods"
    staged.mkdir()
    for fname in builder.PINNED_MODULES:
        shutil.copy2(SCRIPTS_DIR / fname, staged / fname)
    tampered = staged / "kandinsky_graph.py"
    tampered.write_text(tampered.read_text(encoding="utf-8") + "\n# tampered\n")

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    with pytest.raises(SystemExit) as exc_info:
        _execute_notebook_cells(
            nb,
            {"phase": "check", "module_source_dir": str(staged)},
        )
    msg = str(exc_info.value)
    assert "Module SHA-256 mismatch" in msg
    assert "kandinsky_graph.py" in msg


def test_notebook_fails_clearly_when_pinned_module_is_missing(tmp_path):
    staged = tmp_path / "mods"
    staged.mkdir()
    for fname in builder.PINNED_MODULES:
        if fname != "krea_edit.py":
            shutil.copy2(SCRIPTS_DIR / fname, staged / fname)

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    with pytest.raises(SystemExit) as exc_info:
        _execute_notebook_cells(
            nb,
            {"phase": "check", "module_source_dir": str(staged)},
        )
    assert "Missing pinned module" in str(exc_info.value)
    assert "krea_edit.py" in str(exc_info.value)


def test_repeat_reorder_reject_edit_and_clear_invalidate_downstream():
    cfg = csp.build_run_config(
        "Inputs/source.png", SRC_SHA, "/content/drive/MyDrive/colab-data"
    )
    s1 = csp.add_stage(cfg, "subject_extract", {"query": "person:16"})
    s2 = csp.add_stage(
        cfg,
        "super_resolution",
        {"model_name": "m.safetensors", "vae_name": "v.safetensors", "scale": 2},
    )
    s3 = csp.add_stage(
        cfg,
        "super_resolution",
        {"model_name": "m.safetensors", "vae_name": "v.safetensors", "scale": 4},
    )
    assert s2["stage_id"] != s3["stage_id"]
    assert s2["settings"]["scale"] == 2
    assert s3["settings"]["scale"] == 4

    csp.approve_stage(
        cfg,
        s1["stage_id"],
        output_path="out/s1.png",
        output_sha256=OUT_SHA_1,
        dimensions=(96, 64),
        input_sha256=SRC_SHA,
    )
    csp.approve_stage(
        cfg,
        s2["stage_id"],
        output_path="out/s2.png",
        output_sha256=OUT_SHA_2,
        dimensions=(192, 128),
        input_sha256=OUT_SHA_1,
        runtime_revision=csp.PINNED_KANDINSKY_NODE_REV,
    )
    csp.approve_stage(
        cfg,
        s3["stage_id"],
        output_path="out/s3.png",
        output_sha256=OUT_SHA_3,
        dimensions=(768, 512),
        input_sha256=OUT_SHA_2,
    )

    # Reordering s2 and s3 keeps s1 approved and invalidates s3 and s2.
    invalidated = csp.reorder_stages(
        cfg, [s1["stage_id"], s3["stage_id"], s2["stage_id"]]
    )
    assert invalidated == [s3["stage_id"], s2["stage_id"]]
    assert cfg["stages"][0]["approved"] is True
    assert cfg["stages"][1]["approved"] is False
    assert cfg["stages"][2]["approved"] is False

    with pytest.raises(csp.StageValidationError):
        csp.reorder_stages(cfg, [s1["stage_id"], s2["stage_id"]])
    with pytest.raises(csp.StageValidationError):
        csp.reorder_stages(cfg, [s1["stage_id"], s2["stage_id"], s2["stage_id"]])

    # Re-approve all, then update middle stage settings.
    csp.approve_stage(
        cfg,
        s3["stage_id"],
        output_path="out/s3b.png",
        output_sha256=OUT_SHA_3,
        dimensions=(384, 256),
        input_sha256=OUT_SHA_1,
    )
    csp.approve_stage(
        cfg,
        s2["stage_id"],
        output_path="out/s2b.png",
        output_sha256=OUT_SHA_4,
        dimensions=(768, 512),
        input_sha256=OUT_SHA_3,
    )
    prior_history_len = len(cfg["stages"][1]["history"])
    csp.update_stage_settings(cfg, s3["stage_id"], {"creativity": 5})
    assert cfg["stages"][0]["approved"] is True
    assert cfg["stages"][1]["approved"] is False
    assert cfg["stages"][2]["approved"] is False
    assert cfg["stages"][1]["settings"]["scale"] == 4
    assert cfg["stages"][1]["settings"]["creativity"] == 5
    assert len(cfg["stages"][1]["history"]) > prior_history_len

    # Re-approve and test rejection invalidates downstream.
    csp.approve_stage(
        cfg,
        s3["stage_id"],
        output_path="out/s3c.png",
        output_sha256=OUT_SHA_3,
        dimensions=(384, 256),
        input_sha256=OUT_SHA_1,
    )
    csp.approve_stage(
        cfg,
        s2["stage_id"],
        output_path="out/s2c.png",
        output_sha256=OUT_SHA_4,
        dimensions=(768, 512),
        input_sha256=OUT_SHA_3,
    )
    csp.reject_stage(cfg, s3["stage_id"], "face detail softened")
    assert cfg["stages"][1]["status"] == "rejected"
    assert cfg["stages"][1]["rejection_reason"] == "face detail softened"
    assert cfg["stages"][2]["approved"] is False

    # Re-approve and test clear_stage_selection preserves history and invalidates downstream.
    csp.approve_stage(
        cfg,
        s3["stage_id"],
        output_path="out/s3d.png",
        output_sha256=OUT_SHA_3,
        dimensions=(384, 256),
        input_sha256=OUT_SHA_1,
    )
    csp.approve_stage(
        cfg,
        s2["stage_id"],
        output_path="out/s2d.png",
        output_sha256=OUT_SHA_4,
        dimensions=(768, 512),
        input_sha256=OUT_SHA_3,
    )
    s1_history_before = len(cfg["stages"][0]["history"])
    csp.clear_stage_selection(cfg, s1["stage_id"])
    assert cfg["stages"][0]["approved"] is False
    assert cfg["stages"][0]["output_path"] is None
    assert cfg["stages"][0]["output_sha256"] is None
    assert len(cfg["stages"][0]["history"]) > s1_history_before
    assert cfg["stages"][1]["approved"] is False
    assert cfg["stages"][2]["approved"] is False


def test_can_resume_stage_and_checkpoint_pause():
    cfg = csp.build_run_config(
        "Inputs/source.png",
        SRC_SHA,
        "/content/drive/MyDrive/colab-data",
        approval_policy="interactive",
    )
    stage = csp.add_stage(cfg, "super_resolution", {"scale": 2, "creativity": 2})

    assert csp.requires_checkpoint_pause(cfg, stage["stage_id"], headless=False) is True
    assert csp.requires_checkpoint_pause(cfg, stage["stage_id"], headless=True) is True

    pre_cfg = csp.build_run_config(
        "Inputs/source.png",
        SRC_SHA,
        "/content/drive/MyDrive/colab-data",
        approval_policy="preapproved",
    )
    pre_stage = csp.add_stage(pre_cfg, "super_resolution", {"scale": 2})
    assert (
        csp.requires_checkpoint_pause(pre_cfg, pre_stage["stage_id"], headless=False)
        is True
    )
    assert (
        csp.requires_checkpoint_pause(pre_cfg, pre_stage["stage_id"], headless=True)
        is False
    )

    assert (
        csp.can_resume_stage(
            stage,
            expected_input_sha256=SRC_SHA,
            expected_settings={"scale": 2, "creativity": 2},
            verify_output_fn=lambda _p, _h: True,
        )
        is False
    )

    csp.approve_stage(
        cfg,
        stage["stage_id"],
        output_path="vm/out.png",
        output_sha256=OUT_SHA_1,
        dimensions=(192, 128),
        input_sha256=SRC_SHA,
        verification_status="verified",
    )
    assert (
        csp.requires_checkpoint_pause(cfg, stage["stage_id"], headless=False) is False
    )

    assert (
        csp.can_resume_stage(
            stage,
            expected_input_sha256=SRC_SHA,
            expected_settings={"scale": 2, "creativity": 2},
            verify_output_fn=lambda p, h: p == "vm/out.png" and h == OUT_SHA_1,
        )
        is True
    )
    # Mismatches must block resume.
    assert (
        csp.can_resume_stage(
            stage,
            expected_input_sha256=OUT_SHA_2,
            expected_settings={"scale": 2, "creativity": 2},
            verify_output_fn=lambda _p, _h: True,
        )
        is False
    )
    assert (
        csp.can_resume_stage(
            stage,
            expected_input_sha256=SRC_SHA,
            expected_settings={"scale": 4, "creativity": 2},
            verify_output_fn=lambda _p, _h: True,
        )
        is False
    )
    assert (
        csp.can_resume_stage(
            stage,
            expected_input_sha256=SRC_SHA,
            expected_settings={"scale": 2, "creativity": 2},
            verify_output_fn=lambda _p, _h: False,
        )
        is False
    )
    # Bool vs int mismatch must not match.
    stage_one = csp.add_stage(cfg, "super_resolution", {"scale": 1})
    csp.approve_stage(
        cfg,
        stage_one["stage_id"],
        output_path="vm/out1.png",
        output_sha256=OUT_SHA_2,
        dimensions=(96, 64),
        input_sha256=SRC_SHA,
        verification_status="verified",
    )
    assert (
        csp.can_resume_stage(
            stage_one,
            expected_input_sha256=SRC_SHA,
            expected_settings={"scale": True},
            verify_output_fn=lambda _p, _h: True,
        )
        is False
    )
    # Unverified approval must not resume.
    stage_unver = csp.add_stage(cfg, "super_resolution", {"scale": 2})
    csp.approve_stage(
        cfg,
        stage_unver["stage_id"],
        output_path="vm/out2.png",
        output_sha256=OUT_SHA_3,
        dimensions=(192, 128),
        input_sha256=SRC_SHA,
        verification_status="unverified",
    )
    assert (
        csp.can_resume_stage(
            stage_unver,
            expected_input_sha256=SRC_SHA,
            expected_settings={"scale": 2},
            verify_output_fn=lambda _p, _h: True,
        )
        is False
    )


def test_spatial_reference_transforms_and_stale_marking():
    cfg = csp.build_run_config(
        "Inputs/source.png", SRC_SHA, "/content/drive/MyDrive/colab-data"
    )
    img_ref = csp.register_spatial_ref(
        cfg,
        "image",
        "src",
        image_sha256=SRC_SHA,
        coord_system="pixel",
        width=96,
        height=64,
        payload={"path": "Inputs/source.png"},
    )
    mask_ref = csp.register_spatial_ref(
        cfg,
        "mask",
        "face-mask",
        image_sha256=SRC_SHA,
        coord_system="pixel",
        width=96,
        height=64,
        payload={"path": "Masks/face.png"},
    )
    roi_ref = csp.register_spatial_ref(
        cfg,
        "roi",
        "head-roi",
        image_sha256=SRC_SHA,
        coord_system="pixel",
        width=96,
        height=64,
        payload=[20, 10, 60, 50],
    )
    lm_ref = csp.register_spatial_ref(
        cfg,
        "landmarks",
        "face-pts",
        image_sha256=SRC_SHA,
        coord_system="pixel",
        width=96,
        height=64,
        payload=[(30, 20), (50, 40)],
    )
    assert set(cfg["spatial_refs"]) == {"image", "mask", "landmarks", "roi"}
    assert img_ref["status"] == "valid"

    # Crop transform
    cropped_roi = csp.transform_spatial_ref(
        roi_ref,
        "crop",
        {"x": 10, "y": 5, "width": 60, "height": 50},
        new_image_sha256=OUT_SHA_1,
    )
    assert cropped_roi["status"] == "valid"
    assert cropped_roi["payload"] == [10, 5, 50, 45]
    assert (cropped_roi["width"], cropped_roi["height"]) == (60, 50)
    assert cropped_roi["image_sha256"] == OUT_SHA_1

    cropped_lm = csp.transform_spatial_ref(
        lm_ref,
        "crop",
        {"x": 10, "y": 5, "width": 60, "height": 50},
        new_image_sha256=OUT_SHA_1,
    )
    assert cropped_lm["status"] == "valid"
    assert cropped_lm["payload"] == [(20, 15), (40, 35)]

    # Crop excluding a landmark marks it stale.
    oob_lm = csp.transform_spatial_ref(
        lm_ref,
        "crop",
        {"x": 40, "y": 0, "width": 50, "height": 64},
        new_image_sha256=OUT_SHA_1,
    )
    assert oob_lm["status"] == "stale"

    # Resize transform (2x upscale: 96x64 -> 192x128)
    resized_roi = csp.transform_spatial_ref(
        roi_ref, "resize", {"width": 192, "height": 128}, new_image_sha256=OUT_SHA_2
    )
    assert resized_roi["status"] == "valid"
    assert resized_roi["payload"] == [40.0, 20.0, 120.0, 100.0]

    resized_lm = csp.transform_spatial_ref(
        lm_ref, "resize", {"width": 192, "height": 128}, new_image_sha256=OUT_SHA_2
    )
    assert resized_lm["status"] == "valid"
    assert resized_lm["payload"] == [(60.0, 40.0), (100.0, 80.0)]

    # Outpaint transform
    outpainted_roi = csp.transform_spatial_ref(
        roi_ref,
        "outpaint",
        {"left": 16, "top": 8, "right": 16, "bottom": 8},
        new_image_sha256=OUT_SHA_3,
    )
    assert outpainted_roi["status"] == "valid"
    assert outpainted_roi["payload"] == [36, 18, 76, 58]
    assert (outpainted_roi["width"], outpainted_roi["height"]) == (128, 80)

    outpainted_lm = csp.transform_spatial_ref(
        lm_ref,
        "outpaint",
        {"left": 16, "top": 8, "right": 0, "bottom": 0},
        new_image_sha256=OUT_SHA_3,
    )
    assert outpainted_lm["status"] == "valid"
    assert outpainted_lm["payload"] == [(46, 28), (66, 48)]

    # Unsupported op, unverified transform, and raster mask all mark stale.
    rotated = csp.transform_spatial_ref(
        roi_ref, "rotate", {"angle": 15}, new_image_sha256=OUT_SHA_4
    )
    assert rotated["status"] == "stale"
    assert rotated["needs_regeneration"] is True

    unverified = csp.transform_spatial_ref(
        roi_ref,
        "resize",
        {"width": 192, "height": 128, "verified": False},
        new_image_sha256=OUT_SHA_4,
    )
    assert unverified["status"] == "stale"

    stale_mask = csp.transform_spatial_ref(
        mask_ref, "resize", {"width": 192, "height": 128}, new_image_sha256=OUT_SHA_2
    )
    assert stale_mask["status"] == "stale"
    assert stale_mask["needs_regeneration"] is True


def test_kandinsky_composition_input_immutability_and_alias_validation(tmp_path):
    img_path = tmp_path / "synthetic_96x64.png"
    Image.new("RGB", (96, 64), (10, 20, 30)).save(img_path, "PNG")
    expected_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    assert csp.verify_immutable_source(img_path, expected_sha) is True

    obj_info = _sample_object_info()
    resolved = csp.resolve_kandinsky_aliases(
        obj_info,
        "kandinsky_imagesr2_bf16.safetensors",
        "z_image_vae.safetensors",
    )
    assert resolved["node_revision"] == csp.PINNED_KANDINSKY_NODE_REV

    with pytest.raises(csp.StageValidationError):
        csp.resolve_kandinsky_aliases(
            obj_info, "missing_model.safetensors", "z_image_vae.safetensors"
        )
    with pytest.raises(csp.StageValidationError):
        csp.resolve_kandinsky_aliases(
            obj_info, "kandinsky_imagesr2_bf16.safetensors", "missing_vae.safetensors"
        )

    cfg = csp.build_run_config(
        img_path, expected_sha, "/content/drive/MyDrive/colab-data"
    )
    sr_stage = csp.add_stage(
        cfg,
        "super_resolution",
        {
            "model_name": "kandinsky_imagesr2_bf16.safetensors",
            "vae_name": "z_image_vae.safetensors",
            "scale": 2,
            "creativity": 2,
        },
    )
    prompt = csp.build_stage_prompt(sr_stage, img_path.name, object_info=obj_info)
    assert prompt["1"]["class_type"] == "LoadImage"
    assert prompt["1"]["inputs"]["image"] == img_path.name
    upscale = next(
        n for n in prompt.values() if n["class_type"] == "KandinskyImageSR2Upscale"
    )
    assert upscale["inputs"]["upscale_factor"] == "2"
    assert upscale["inputs"]["creativity"] == 2
    assert upscale["_meta"]["node_revision"] == csp.PINNED_KANDINSKY_NODE_REV
    assert any(n["class_type"] == "SaveImage" for n in prompt.values())
    assert csp.verify_immutable_source(img_path, expected_sha) is True

    # Boolean output index on image link must fail validation.
    from scripts import kandinsky_graph

    with pytest.raises(ValueError):
        kandinsky_graph.add_upscale(
            {"1": {}},
            ["1", True],
            model_name="kandinsky_imagesr2_bf16.safetensors",
            vae_name="z_image_vae.safetensors",
        )

    # Unpinned revision must be rejected.
    bad_rev = copy.deepcopy(sr_stage)
    bad_rev["settings"]["node_revision"] = "deadbeef"
    with pytest.raises(csp.StageValidationError):
        csp.build_stage_prompt(bad_rev, img_path.name, object_info=obj_info)

    # Mutated source fails immutable verification.
    img_path.write_bytes(img_path.read_bytes() + b"x")
    with pytest.raises(csp.StageValidationError):
        csp.verify_immutable_source(img_path, expected_sha)


def test_missing_optional_tool_isolation_and_other_stage_prompts():
    partial_info = _sample_object_info(include_krea=False)
    krea_status = csp.check_optional_tool_availability("krea_edit", partial_info)
    assert krea_status["available"] is False
    assert krea_status["missing"] == ["UnetLoaderGGUF"]

    sr_status = csp.check_optional_tool_availability("super_resolution", partial_info)
    assert sr_status["available"] is True
    assert sr_status["missing"] == []

    full_info = _sample_object_info(include_krea=True)
    cfg = csp.build_run_config(
        "Inputs/source.png", SRC_SHA, "/content/drive/MyDrive/colab-data"
    )
    tool_cases = [
        ("subject_extract", {"query": "person:16"}, "SAM3_Detect"),
        ("krea_edit", {"instruction": "Change jacket.", "seed": 42}, "UnetLoaderGGUF"),
        (
            "inpaint",
            {"mask_image": "m.png", "prompt": "clean edge"},
            "VAEEncodeForInpaint",
        ),
        (
            "outpaint",
            {"left": 32, "top": 0, "right": 32, "bottom": 0},
            "ImagePadForOutpaint",
        ),
        ("face_landmarks", {"max_faces": 2}, "FaceLandmarksDetect"),
        (
            "ideogram_edit",
            {"reference_image": "ref.png", "mask_image": "m.png"},
            "ReferenceMultiLatent",
        ),
    ]
    for tool, settings, expected_class in tool_cases:
        rec = csp.add_stage(cfg, tool, settings)
        prompt = csp.build_stage_prompt(rec, "input.png", object_info=full_info)
        classes = {node["class_type"] for node in prompt.values()}
        assert "LoadImage" in classes
        assert "SaveImage" in classes
        assert expected_class in classes


def test_gnm_hold_by_default_and_verified_paired_comparison():
    cfg = csp.build_run_config(
        "Inputs/crop.png", SRC_SHA, "/content/drive/MyDrive/colab-data"
    )
    gnm = csp.add_stage(
        cfg,
        "gnm_reconstruct",
        {
            "baseline_image": "crop_96x64.png",
            "upscaled_image": "crop_192x128.png",
            "baseline_roi": [10, 12, 50, 52],
            "scale": 2,
            "reconstruction_settings": {
                "seed": 7,
                "iterations": 120,
                "camera_fov": 45.0,
            },
        },
        optional=True,
    )

    with pytest.raises(
        csp.StageHoldError, match="GNM compatibility remains unverified"
    ):
        csp.build_stage_prompt(gnm, "crop_96x64.png")

    with pytest.raises(csp.StageHoldError):
        csp.build_stage_prompt(
            gnm, "crop_96x64.png", gnm_verified=True, gnm_compat={"source": "repo"}
        )

    compat = {
        "source": "https://example.invalid/gnm@abcdef123456",
        "model": "gnm_head_v1.safetensors",
        "node": "GNMReconstruct",
    }
    paired = csp.build_stage_prompt(
        gnm,
        "crop_96x64.png",
        object_info={"GNMReconstruct": {}},
        gnm_verified=True,
        gnm_compat=compat,
    )
    assert paired["mode"] == "paired_comparison"
    base_spec = paired["baseline_crop"]
    up_spec = paired["kandinsky_upscaled"]
    assert base_spec["image"] == "crop_96x64.png"
    assert up_spec["image"] == "crop_192x128.png"
    assert base_spec["roi"] == [10, 12, 50, 52]
    assert up_spec["roi"] == [20, 24, 100, 104]
    assert base_spec["reconstruction_settings"] == up_spec["reconstruction_settings"]
    assert base_spec["prompt"]["2"]["class_type"] == "GNMReconstruct"
    assert up_spec["prompt"]["2"]["class_type"] == "GNMReconstruct"
    assert (
        base_spec["prompt"]["3"]["inputs"]["filename_prefix"]
        != up_spec["prompt"]["3"]["inputs"]["filename_prefix"]
    )


def test_resolve_drive_layout_legacy_colab_data_unified_and_ambiguity(tmp_path):
    # 1. Legacy MyDrive root (with ComfyUI/models/loras inside ComfyUI)
    legacy_mount = tmp_path / "legacy_drive"
    md_legacy = legacy_mount / "MyDrive"
    for rel in (
        "qwen-loras",
        "qwen-models",
        "Ideogram/Results",
        "ComfyUI/models/loras",
    ):
        (md_legacy / rel).mkdir(parents=True)
    res_legacy = csp.resolve_drive_layout(legacy_mount)
    assert res_legacy["layout"] == "legacy"
    assert res_legacy["qwen_loras"] == str(md_legacy / "qwen-loras")
    assert res_legacy["qwen_models"] == str(md_legacy / "qwen-models")
    assert res_legacy["ideogram"] == str(md_legacy / "Ideogram")
    assert res_legacy["comfyui"] == str(md_legacy / "ComfyUI")

    # 2. Proposed colab-data/* root
    proposed_mount = tmp_path / "proposed_drive"
    md_prop = proposed_mount / "MyDrive" / "colab-data"
    for rel in ("qwen-loras", "qwen-models", "Ideogram", "ComfyUI"):
        (md_prop / rel).mkdir(parents=True)
    res_prop = csp.resolve_drive_layout(proposed_mount)
    assert res_prop["layout"] == "colab-data"
    assert res_prop["qwen_loras"] == str(md_prop / "qwen-loras")
    assert res_prop["ideogram"] == str(md_prop / "Ideogram")

    # 3. Unified MyDrive/ComfyUI/* root
    unified_mount = tmp_path / "unified_drive"
    md_uni = unified_mount / "MyDrive" / "ComfyUI"
    for rel in ("models/loras", "Ideogram"):
        (md_uni / rel).mkdir(parents=True)
    res_uni = csp.resolve_drive_layout(unified_mount)
    assert res_uni["layout"] == "unified"
    assert res_uni["qwen_loras"] == str(md_uni / "models" / "loras")
    assert res_uni["qwen_models"] == str(md_uni / "models")
    assert res_uni["ideogram"] == str(md_uni / "Ideogram")
    assert res_uni["comfyui"] == str(md_uni)

    # 4. Ambiguous duplicate unmarked collections inside one root must hold.
    dup_unmarked = tmp_path / "dup_unmarked"
    md_du = dup_unmarked / "MyDrive" / "colab-data"
    (md_du / "qwen-loras").mkdir(parents=True)
    (md_du / "loras").mkdir(parents=True)
    with pytest.raises(csp.StageHoldError, match="Ambiguous duplicate unmarked"):
        csp.resolve_drive_layout(dup_unmarked)

    # 5. Duplicate marker collections must hold.
    dup_marked = tmp_path / "dup_marked"
    md_dm = dup_marked / "MyDrive" / "colab-data"
    for folder in ("loras-a", "loras-b"):
        (md_dm / folder).mkdir(parents=True)
        (md_dm / folder / "lora_urls.txt").write_text("# list\n", encoding="utf-8")
    with pytest.raises(csp.StageHoldError, match="Ambiguous duplicate marked"):
        csp.resolve_drive_layout(dup_marked)

    # 6. Cross-layout duplicate without layout_hint holds; layout_hint resolves it.
    both_mount = tmp_path / "both_drive"
    (both_mount / "MyDrive" / "Ideogram").mkdir(parents=True)
    (both_mount / "MyDrive" / "colab-data" / "Ideogram").mkdir(parents=True)
    with pytest.raises(csp.StageHoldError):
        csp.resolve_drive_layout(both_mount)
    explicit = csp.resolve_drive_layout(both_mount, layout_hint="colab-data")
    assert explicit["layout"] == "colab-data"
    assert explicit["ideogram"] == str(
        both_mount / "MyDrive" / "colab-data" / "Ideogram"
    )


def test_run_manifest_and_secret_redaction():
    cfg = csp.build_run_config(
        "Inputs/source.png",
        SRC_SHA,
        "/content/drive/MyDrive/colab-data",
        run_name="run_42",
    )
    sr = csp.add_stage(
        cfg,
        "super_resolution",
        {
            "model_name": "kandinsky_imagesr2_bf16.safetensors",
            "vae_name": "z_image_vae.safetensors",
            "scale": 2,
            "creativity": 2,
        },
    )
    csp.approve_stage(
        cfg,
        sr["stage_id"],
        output_path="vm/sr_2x.png",
        output_sha256=OUT_SHA_1,
        dimensions=(192, 128),
        input_sha256=SRC_SHA,
        runtime_revision=csp.PINNED_KANDINSKY_NODE_REV,
        model_revisions={"kandinsky": "rev-abc", "vae": "rev-vae"},
    )
    manifest = csp.build_run_manifest(
        cfg,
        outputs=[
            {
                "stage_id": sr["stage_id"],
                "output_path": "sr_2x.png",
                "output_sha256": OUT_SHA_1,
                "size": 12345,
                "dimensions": [192, 128],
            }
        ],
    )
    roundtrip = json.loads(json.dumps(manifest))
    assert roundtrip["schema_version"] == csp.SCHEMA_VERSION
    assert roundtrip["run_name"] == "run_42"
    assert roundtrip["results_subpath"] == "Results/run_42"
    assert roundtrip["node_revision"] == csp.PINNED_KANDINSKY_NODE_REV
    assert roundtrip["source"]["sha256"] == SRC_SHA
    assert roundtrip["outputs"][0]["sha256"] == OUT_SHA_1
    assert roundtrip["models"][0]["model_name"] == "kandinsky_imagesr2_bf16.safetensors"
    assert roundtrip["models"][0]["vae_name"] == "z_image_vae.safetensors"

    # Secret redaction must mask sensitive keys and patterns without mutating input.
    fake_hf = "hf_" + "example" + "0" * 16
    fake_api = "sk-" + "example" + "0" * 16
    fake_jwt_head = "eyJ" + "hbGciOiJIUzI1NiJ9"
    fake_jwt = fake_jwt_head + ".examplepayload.examplesig"
    fake_pw = "example" + "-db-pass"
    fake_secret = "example" + "-secret-val"
    raw_log = {
        "stage_id": "super_resolution-1",
        "authorized": True,
        "output_sha256": OUT_SHA_1,
        "hf_token": fake_hf,
        "password": fake_pw,
        "api_key": fake_api,
        "dsn": f"postgresql://admin:{fake_secret}@db.internal:5432/prod",
        "client_secret": fake_secret,
        "nested": [
            {"message": f"Authorization: Bearer {fake_jwt}"},
            {"url": f"postgresql://user:{fake_pw}@localhost:5432/app"},
            {"note": f"token={fake_secret}"},
        ],
    }
    snapshot = copy.deepcopy(raw_log)
    redacted = csp.redact_event_log(raw_log)
    assert raw_log == snapshot
    assert redacted["stage_id"] == "super_resolution-1"
    assert redacted["authorized"] is True
    assert redacted["output_sha256"] == OUT_SHA_1
    assert redacted["hf_token"] == "[REDACTED]"
    assert redacted["password"] == "[REDACTED]"
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["dsn"] == "[REDACTED]"
    assert redacted["client_secret"] == "[REDACTED]"
    dumped = json.dumps(redacted)
    for leaked in (
        fake_hf,
        fake_pw,
        fake_api,
        fake_secret,
        fake_jwt_head,
    ):
        assert leaked not in dumped
    assert "Bearer [REDACTED]" in redacted["nested"][0]["message"]
    assert "postgresql://[REDACTED]@localhost:5432/app" in redacted["nested"][1]["url"]


def _install_fake_colab(monkeypatch: pytest.MonkeyPatch, *, opened=None, corrupt=None):
    colab_pkg = types.ModuleType("google.colab")
    colab_pkg.__path__ = []  # type: ignore[attr-defined]
    colab_pkg.__spec__ = importlib.machinery.ModuleSpec(
        "google.colab", loader=None, is_package=True
    )
    drive_mod = types.ModuleType("google.colab.drive")
    drive_mod.__spec__ = importlib.machinery.ModuleSpec(
        "google.colab.drive", loader=None
    )
    drive_mod.mount = lambda _path: None  # type: ignore[attr-defined]
    google_pkg = sys.modules.get("google") or types.ModuleType("google")
    if not hasattr(google_pkg, "__path__"):
        google_pkg.__path__ = []  # type: ignore[attr-defined]
    if getattr(google_pkg, "__spec__", None) is None:
        google_pkg.__spec__ = importlib.machinery.ModuleSpec(
            "google", loader=None, is_package=True
        )
    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.colab", colab_pkg)
    monkeypatch.setitem(sys.modules, "google.colab.drive", drive_mod)
    colab_pkg._message = types.SimpleNamespace(
        blocking_request=lambda *args, **kwargs: {
            "ipynb": opened if opened is not None else json.loads(NOTEBOOK_PATH.read_text())
        }
    )
    requests = []
    ref = "abcdef01" * 5
    prefix = f"https://raw.githubusercontent.com/{builder.MODULE_REPO}/{ref}/"
    original = subprocess.check_output

    def lookup(args, **kwargs):
        if args[:2] != ["git", "ls-remote"]:
            return original(args, **kwargs)
        requests.append(args[-2])
        return f"{ref}\t{args[-2]}\n"

    def download(url, timeout):
        if url.startswith("https://api.github.com/"):
            release = {"tag_name": "release-v-1.0.007", "draft": False, "prerelease": False, "published_at": "test"}
            return io.BytesIO(json.dumps([release]).encode())
        assert url.startswith(prefix)
        path = url.removeprefix(prefix)
        requests.append(path)
        return io.BytesIO(b"# damaged" if path == corrupt else (REPO_ROOT / path).read_bytes())

    monkeypatch.setattr(subprocess, "check_output", lookup)
    monkeypatch.setattr(urllib.request, "urlopen", download)
    return requests


@pytest.mark.parametrize("channel,ref", [
    ("release-v-*", "refs/tags/release-v-1.0.007"),
    ("release-v-1.0.007", "refs/tags/release-v-1.0.007"),
    ("preview", f"refs/heads/{colab_release.PREVIEW_BRANCH}"),
])
def test_release_check_resolves_once_and_all_downloads_use_one_sha(monkeypatch, channel, ref):
    nb = nbformat.read(NOTEBOOK_PATH, 4)
    opened = copy.deepcopy(nb)
    params = next(c for c in opened.cells if c.id == "parameters")
    params.source = params.source.replace('phase = "check"', 'phase = "launch"')
    params.outputs = [{"output_type": "stream", "text": "ignored"}]
    tool = next(c for c in opened.cells if c.id == "session-tools")
    tool.source = tool.source.replace('image_path = ""', 'image_path = "/content/sample.png"')
    requests = _install_fake_colab(monkeypatch, opened=opened)
    ns = _execute_notebook_cells(
        nb, {"phase": "launch", "approved": True, "release_channel": channel},
        stop_after="modules-verify",
    )
    assert requests == [
        ref,
        "notebooks/consolidated_comfy_colab.ipynb",
        *(f"scripts/{name}" for name in sorted(builder.PINNED_MODULES)),
        builder.SPARK_FILE, builder.REQUIREMENTS_FILE,
    ]
    assert ns["VERIFIED_SESSION"] == ("launch", channel)
    assert ns["SPARK_SOURCE"] == (REPO_ROOT / builder.SPARK_FILE).read_text()
    assert ns["REQUIREMENTS"] == (REPO_ROOT / builder.REQUIREMENTS_FILE).read_text()


@pytest.mark.parametrize("edited", ["modules-verify", "parameters", "session-tools"])
def test_stale_or_edited_notebook_stops_before_runtime_and_blocks_manual_launch(monkeypatch, edited):
    nb = nbformat.read(NOTEBOOK_PATH, 4)
    opened = copy.deepcopy(nb)
    next(c for c in opened.cells if c.id == edited).source += "\nprint('unexpected')"
    requests = _install_fake_colab(monkeypatch, opened=opened)
    ns = {"VERIFIED_SESSION": ("launch", "release-v-*")}
    with pytest.raises(SystemExit, match="differs from release-v-1.0.007.*colab.research.google.com"):
        _execute_notebook_cells(nb, {"phase": "launch", "approved": True}, initial_ns=ns)
    assert len(requests) == 2
    assert ns["VERIFIED_SESSION"] is None
    with pytest.raises(SystemExit, match="verify the notebook"):
        _execute_notebook_cells(nb, {}, start_after="offline-plan-smoke", initial_ns=ns)


@pytest.mark.parametrize("path", ["scripts/launch.py", builder.SPARK_FILE, builder.REQUIREMENTS_FILE])
def test_damaged_download_never_reaches_import(monkeypatch, path):
    _install_fake_colab(monkeypatch, corrupt=path)
    ns = {}
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        _execute_notebook_cells(nbformat.read(NOTEBOOK_PATH, 4), {}, initial_ns=ns)
    assert ns["VERIFIED_SESSION"] is None and "LOADED_MODULES" not in ns


def test_release_lookup_failure_stops_without_switching_branches(monkeypatch):
    requests = _install_fake_colab(monkeypatch)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "main")
    with pytest.raises(SystemExit, match="STOP"):
        _execute_notebook_cells(nbformat.read(NOTEBOOK_PATH, 4), {})
    assert not requests


def _setup_execute_fixture(tmp_path: Path, run_name: str = "run-exec"):
    drive_mount = tmp_path / "drive"
    comfy_root = drive_mount / "MyDrive" / "ComfyUI"
    ideogram = comfy_root / "Ideogram"
    for rel in (
        "Ideogram/Inputs",
        f"Ideogram/Results/{run_name}/Raw",
    ):
        (comfy_root / rel).mkdir(parents=True, exist_ok=True)
    worker = tmp_path / "worker"
    (worker / "ComfyUI" / "input").mkdir(parents=True, exist_ok=True)
    src_path = ideogram / "Inputs" / "portrait.png"
    Image.new("RGB", (96, 64), (30, 60, 90)).save(src_path, "PNG")
    src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    return drive_mount, ideogram, worker, src_path, src_sha


def test_launch_runtime_modules_all_pinned_and_import_in_isolated_dir(tmp_path):
    script_stems = {p.stem for p in SCRIPTS_DIR.glob("*.py")}
    pinned_stems = {fname[:-3] for fname in builder.PINNED_MODULES}

    # Walk transitive local script imports starting from launch and notebook modules.
    queue = ["launch", "colab_stage_pipeline", "kandinsky_graph", "krea_edit"]
    visited: set[str] = set()
    while queue:
        stem = queue.pop()
        if stem in visited:
            continue
        visited.add(stem)
        src = (SCRIPTS_DIR / f"{stem}.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in script_stems:
                        deps.add(top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in script_stems:
                    deps.add(top)
        for cand in script_stems:
            if cand != stem and re.search(
                rf"[\"\']{re.escape(cand)}(?:\.py)?[\"\']", src
            ):
                deps.add(cand)
        if stem == "launch":
            deps.update({"env_stage", "models_stage", "batch_stage"})
        for dep in deps:
            if dep not in visited:
                queue.append(dep)

    assert visited <= pinned_stems

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    mod_cell = next(c for c in nb.cells if c.id == "modules-verify")
    for fname in builder.PINNED_MODULES:
        assert fname in mod_cell.source

    isolated = tmp_path / "isolated_mods"
    isolated.mkdir()
    digests = builder.compute_module_sha256(SCRIPTS_DIR)
    for fname, expected in digests.items():
        data = (SCRIPTS_DIR / fname).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        (isolated / fname).write_bytes(data)

    probe = (
        "import importlib, pathlib, sys\n"
        f"mod_dir = pathlib.Path({str(isolated)!r}).resolve()\n"
        "sys.path.insert(0, str(mod_dir))\n"
        f"names = {sorted(pinned_stems)!r}\n"
        "for name in names:\n"
        "    m = importlib.import_module(name)\n"
        "    assert pathlib.Path(m.__file__).resolve().parent == mod_dir, name\n"
        "for st in ('env', 'models', 'batch'):\n"
        "    sm = importlib.import_module(st + '_stage')\n"
        "    assert callable(getattr(sm, 'run', None))\n"
        "env_stage = importlib.import_module('env_stage')\n"
        "models_stage = importlib.import_module('models_stage')\n"
        "prep = env_stage._load_script_module(mod_dir, 'colab_prepare')\n"
        "assert callable(getattr(prep, 'prepare', None))\n"
        "cm = models_stage._load_colab_models(mod_dir)\n"
        "assert callable(getattr(cm, 'install', None))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=env,
        check=True,
    )


def test_execute_mode_requires_source_params_and_stages_inputs_and_raw_outputs(
    tmp_path, monkeypatch
):
    _install_fake_colab(monkeypatch)
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    base_exec_params: dict[str, object] = {
        "phase": "execute",
        "approved": True,
        "inventory_sha256": "1" * 64,
        "extras_sha256": "2" * 64,
        "models_sha256": "3" * 64,
        "results_id": "drive_results_123",
        "module_source_dir": str(SCRIPTS_DIR),
    }

    with pytest.raises(SystemExit, match="source_image_path"):
        _execute_notebook_cells(
            nb,
            {**base_exec_params, "source_image_path": "", "source_sha256": SRC_SHA},
            stop_after="params-validate",
        )
    with pytest.raises(SystemExit, match="source_sha256"):
        _execute_notebook_cells(
            nb,
            {
                **base_exec_params,
                "source_image_path": "/content/drive/MyDrive/Ideogram/Inputs/a.png",
                "source_sha256": "",
            },
            stop_after="params-validate",
        )

    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-exec"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    submitted_prompts: list[dict[str, object]] = []
    verified_calls: list[tuple[Path, str]] = []
    raw_dir = ideogram / "Results" / "run-exec" / "Raw"
    comfy_input_dir = worker / "ComfyUI" / "input"
    expected_stage_input_shas = [src_sha]

    def hook_after_modules(ns: dict[str, object]) -> None:
        launch_mod = ns["launch"]
        krea_mod = ns["krea_edit"]
        persist_mod = ns["colab_persistence"]
        launch_mod.stage = lambda _c, _name: None  # type: ignore[attr-defined]
        launch_mod.start = lambda _c: None  # type: ignore[attr-defined]
        launch_mod.request = lambda _route: _sample_object_info()  # type: ignore[attr-defined]
        persist_mod.guard = lambda _run: None  # type: ignore[attr-defined]

        def fake_verify(run_dir: Path, res_id: str) -> None:
            verified_calls.append((run_dir, res_id))

        persist_mod.verify = fake_verify  # type: ignore[attr-defined]

        def fake_submit(prompt: dict[str, object]) -> dict[str, object]:
            idx = len(submitted_prompts)
            submitted_prompts.append(prompt)
            load_node = next(
                n for n in prompt.values() if n["class_type"] == "LoadImage"
            )
            staged_name = load_node["inputs"]["image"]
            staged_file = comfy_input_dir / staged_name
            assert staged_file.is_file()
            got_sha = hashlib.sha256(staged_file.read_bytes()).hexdigest()
            assert got_sha == expected_stage_input_shas[idx]

            out_name = f"stage_{idx + 1}_out.png"
            out_file = raw_dir / out_name
            size = (96, 64) if idx == 0 else (192, 128)
            Image.new("RGB", size, (20 + idx * 40, 80, 120)).save(out_file, "PNG")
            expected_stage_input_shas.append(
                hashlib.sha256(out_file.read_bytes()).hexdigest()
            )
            return {
                "status": {"status_str": "success"},
                "outputs": {
                    "72": {"images": [{"filename": out_name, "subfolder": ""}]}
                },
            }

        krea_mod.submit_and_wait = fake_submit  # type: ignore[attr-defined]

    ns = _execute_notebook_cells(
        nb,
        {
            **base_exec_params,
            "run_name": "run-exec",
            "approval_policy": "preapproved",
            "stage_order": ["subject_extract", "super_resolution"],
            "source_image_path": str(src_path),
            "source_sha256": src_sha,
        },
        after_cell_hooks={"modules-verify": hook_after_modules},
    )
    assert ns["fixture_path"] is None
    assert len(submitted_prompts) == 2
    assert ns["EXECUTION_STATE"] == "completed"
    assert ns["COMPLETED_REQUIRED_STAGES"] == [
        "subject_extract-1",
        "super_resolution-1",
    ]
    assert not (worker / "ComfyUI" / "output").exists()
    run_dir = ideogram / "Results" / "run-exec"
    assert (run_dir / "run-manifest.json").is_file()
    assert not (run_dir / "held-state.json").exists()
    assert verified_calls == [(run_dir, "drive_results_123")]
    manifest = json.loads((run_dir / "run-manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["outputs"]) == 2
    assert manifest["source"]["sha256"] == src_sha

    # Symlinked source file must fail closed into held-state.json before queueing any prompt.
    sym_src = ideogram / "Inputs" / "linked.png"
    sym_src.symlink_to(src_path)
    sym_ns: dict[str, object] = {}
    try:
        with pytest.raises(
            SystemExit, match=r"HOLD Runtime setup halted \(StageValidationError\)"
        ):
            _execute_notebook_cells(
                nb,
                {
                    **base_exec_params,
                    "run_name": "run-exec-sym",
                    "approval_policy": "preapproved",
                    "source_image_path": str(sym_src),
                    "source_sha256": src_sha,
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-setup",
                initial_ns=sym_ns,
                cleanup=False,
            )
        assert sym_ns["EXECUTION_STATE"] == "held"
        sym_held = ideogram / "Results" / "run-exec-sym" / "held-state.json"
        assert sym_held.is_file()
        assert json.loads(sym_held.read_text(encoding="utf-8"))["stage_error"] == (
            "StageValidationError"
        )
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = sym_ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def test_execute_mode_honors_explicit_output_dir_override(tmp_path, monkeypatch):
    import socket

    _install_fake_colab(monkeypatch)
    drive_mount, _ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-custom-out"
    )
    custom_out = tmp_path / "custom_comfy_out"
    custom_out.mkdir()
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    # Prepare valid env/models stage records matching this host boot_id for real launch.start().
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    state_dir = worker / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (worker / "ComfyUI").mkdir(parents=True, exist_ok=True)
    (state_dir / "env.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "nonce": boot_id,
                "inventory_sha256": "1" * 64,
                "extras_sha256": "2" * 64,
            }
        ),
        encoding="utf-8",
    )
    (state_dir / "models.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "nonce": boot_id,
                "manifest_sha256": "3" * 64,
            }
        ),
        encoding="utf-8",
    )

    captured_cmd: list[str] = []
    fake_pid = 987654
    orig_read_bytes = Path.read_bytes

    def fake_read_bytes(self: Path) -> bytes:
        if self == Path("/proc", str(fake_pid), "cmdline"):
            return b"\x00".join(arg.encode() for arg in captured_cmd)
        return orig_read_bytes(self)

    class FakeProc:
        pid = fake_pid

        def poll(self):
            return None

    def fake_popen(cmd, **_kwargs):
        captured_cmd[:] = list(cmd)
        return FakeProc()

    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(socket.socket, "connect_ex", lambda _self, _addr: 1)

    full_nodes = _sample_object_info()
    full_nodes.update(
        {
            "CheckpointLoaderSimple": {},
            "CLIPTextEncode": {},
            "CLIPLoader": {},
            "LoadImageMask": {},
            "BasicGuider": {},
            "GetImageSize": {},
            "Ideogram4Scheduler": {},
            "KSamplerSelect": {},
            "RandomNoise": {},
            "VAEDecode": {},
            "ImageCompositeMasked": {},
            "CropMask": {},
            "ImageCrop": {},
            "ImageToMask": {},
        }
    )

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)

    def hook_after_modules(ns: dict[str, object]) -> None:
        launch_mod = ns["launch"]
        launch_mod.stage = lambda _c, _name: None  # type: ignore[attr-defined]
        launch_mod.verify_runtime = lambda _c: None  # type: ignore[attr-defined]
        launch_mod.request = (  # type: ignore[attr-defined]
            lambda route: (
                {"queue_running": [], "queue_pending": []}
                if route == "queue"
                else full_nodes
            )
        )
        ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]
        ns["colab_persistence"].verify = lambda _run, _rid: None  # type: ignore[attr-defined]

        def fake_submit(_prompt: dict[str, object]) -> dict[str, object]:
            # Write ONLY into the --output-directory passed to subprocess.Popen by launch.start().
            out_flag_idx = captured_cmd.index("--output-directory")
            server_out_dir = Path(captured_cmd[out_flag_idx + 1])
            out_file = server_out_dir / "override_out.png"
            Image.new("RGB", (192, 128), (12, 34, 56)).save(out_file, "PNG")
            return {
                "status": {"status_str": "success"},
                "outputs": {
                    "5": {"images": [{"filename": "override_out.png", "subfolder": ""}]}
                },
            }

        ns["krea_edit"].submit_and_wait = fake_submit  # type: ignore[attr-defined]

    ns = _execute_notebook_cells(
        nb,
        {
            "run_name": "run-custom-out",
            "phase": "execute",
            "approved": True,
            "approval_policy": "preapproved",
            "stage_order": ["super_resolution"],
            "inventory_sha256": "1" * 64,
            "extras_sha256": "2" * 64,
            "models_sha256": "3" * 64,
            "results_id": "drive_results_override",
            "source_image_path": str(src_path),
            "source_sha256": src_sha,
            "output_dir": str(custom_out),
            "module_source_dir": str(SCRIPTS_DIR),
        },
        after_cell_hooks={"modules-verify": hook_after_modules},
    )
    assert "--output-directory" in captured_cmd
    out_flag_idx = captured_cmd.index("--output-directory")
    assert captured_cmd[out_flag_idx + 1] == str(custom_out.resolve())
    assert ns["EXECUTION_STATE"] == "completed"
    assert ns["approved_outputs"][0]["path"] == str(
        (custom_out / "override_out.png").resolve()
    )

    # Mismatched --output-directory in running server cmdline must fail check_server.
    mismatched_cfg = dict(ns["runtime_cfg"])
    mismatched_cfg["output_dir"] = str((tmp_path / "other_out").resolve())
    with pytest.raises(RuntimeError, match="Output directory mismatch"):
        ns["launch"].check_server(mismatched_cfg)


def test_checkpoint_pause_writes_held_state_and_blocks_pass_and_manifest(
    tmp_path, monkeypatch, capsys
):
    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-held"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    submit_called = False
    verify_called = False

    def hook_after_modules(ns: dict[str, object]) -> None:
        ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        ns["launch"].start = lambda _c: None  # type: ignore[attr-defined]
        ns["launch"].request = lambda _route: _sample_object_info()  # type: ignore[attr-defined]
        ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]

        def fail_if_verify(_run: Path, _rid: str) -> None:
            nonlocal verify_called
            verify_called = True

        def fail_if_submit(_prompt: dict[str, object]) -> dict[str, object]:
            nonlocal submit_called
            submit_called = True
            return {}

        ns["colab_persistence"].verify = fail_if_verify  # type: ignore[attr-defined]
        ns["krea_edit"].submit_and_wait = fail_if_submit  # type: ignore[attr-defined]

    ns = _execute_notebook_cells(
        nb,
        {
            "run_name": "run-held",
            "phase": "execute",
            "approved": True,
            "approval_policy": "interactive",
            "stage_order": ["super_resolution"],
            "inventory_sha256": "1" * 64,
            "extras_sha256": "2" * 64,
            "models_sha256": "3" * 64,
            "results_id": "drive_results_held",
            "source_image_path": str(src_path),
            "source_sha256": src_sha,
            "module_source_dir": str(SCRIPTS_DIR),
        },
        after_cell_hooks={"modules-verify": hook_after_modules},
        stop_after="execute-run",
        cleanup=False,
    )
    try:
        assert submit_called is False
        assert ns["EXECUTION_STATE"] == "held"
        assert ns["COMPLETED_REQUIRED_STAGES"] == []
        assert "super_resolution-1" in str(ns["HELD_REASON"])
        run_dir = ideogram / "Results" / "run-held"
        held_file = run_dir / "held-state.json"
        assert held_file.is_file()
        held_data = json.loads(held_file.read_text(encoding="utf-8"))
        assert held_data["execution_state"] == "held"
        assert held_data["paused_stage_id"] == "super_resolution-1"
        assert not (run_dir / "run-manifest.json").exists()

        capsys.readouterr()
        with pytest.raises(SystemExit, match="HOLD"):
            _execute_notebook_cells(
                nb,
                {},
                initial_ns=ns,
                start_after="execute-run",
                cleanup=False,
            )
        captured = capsys.readouterr()
        assert "PASS" not in captured.out
        assert verify_called is False
        assert not (run_dir / "run-manifest.json").exists()
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def test_partial_resume_then_checkpoint_pause_stays_held_and_blocks_pass(
    tmp_path, monkeypatch, capsys
):
    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-partial-held"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    stage1_out = ideogram / "Results" / "run-partial-held" / "Raw" / "stage1.png"
    Image.new("RGB", (96, 64), (70, 80, 90)).save(stage1_out, "PNG")
    stage1_sha = hashlib.sha256(stage1_out.read_bytes()).hexdigest()

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    verify_called = False

    def hook_after_modules(ns: dict[str, object]) -> None:
        ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        ns["launch"].start = lambda _c: None  # type: ignore[attr-defined]
        ns["launch"].request = lambda _route: _sample_object_info()  # type: ignore[attr-defined]
        ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]

        def fail_if_verify(_run: Path, _rid: str) -> None:
            nonlocal verify_called
            verify_called = True

        ns["colab_persistence"].verify = fail_if_verify  # type: ignore[attr-defined]

    def hook_after_plan(ns: dict[str, object]) -> None:
        ns["colab_stage_pipeline"].approve_stage(
            ns["run_cfg"],
            "subject_extract-1",
            output_path=str(stage1_out),
            output_sha256=stage1_sha,
            dimensions=(96, 64),
            input_sha256=src_sha,
            verification_status="verified",
        )

    ns = _execute_notebook_cells(
        nb,
        {
            "run_name": "run-partial-held",
            "phase": "execute",
            "approved": True,
            "approval_policy": "interactive",
            "stage_order": ["subject_extract", "super_resolution"],
            "inventory_sha256": "1" * 64,
            "extras_sha256": "2" * 64,
            "models_sha256": "3" * 64,
            "results_id": "drive_results_partial",
            "source_image_path": str(src_path),
            "source_sha256": src_sha,
            "module_source_dir": str(SCRIPTS_DIR),
        },
        after_cell_hooks={
            "modules-verify": hook_after_modules,
            "offline-plan-smoke": hook_after_plan,
        },
        stop_after="execute-run",
        cleanup=False,
    )
    try:
        assert ns["EXECUTION_STATE"] == "held"
        assert ns["COMPLETED_REQUIRED_STAGES"] == ["subject_extract-1"]
        run_dir = ideogram / "Results" / "run-partial-held"
        held_file = run_dir / "held-state.json"
        assert held_file.is_file()
        held_data = json.loads(held_file.read_text(encoding="utf-8"))
        assert held_data["paused_stage_id"] == "super_resolution-1"
        assert held_data["completed_required_stages"] == ["subject_extract-1"]
        assert not (run_dir / "run-manifest.json").exists()

        capsys.readouterr()
        with pytest.raises(SystemExit, match="HOLD"):
            _execute_notebook_cells(
                nb,
                {},
                initial_ns=ns,
                start_after="execute-run",
                cleanup=False,
            )
        captured = capsys.readouterr()
        assert "PASS" not in captured.out
        assert verify_called is False
        assert not (run_dir / "run-manifest.json").exists()
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def test_missing_required_nodes_writes_held_state_and_blocks_pass_and_manifest(
    tmp_path, monkeypatch, capsys
):
    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-missing-nodes"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    verify_called = False
    ns: dict[str, object] = {}

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        cell_ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        cell_ns["launch"].start = lambda _c: None  # type: ignore[attr-defined]
        # Omit SAM3_Detect and MaskToImage so required subject_extract cannot run.
        cell_ns["launch"].request = lambda _route: {"LoadImage": {}, "SaveImage": {}}  # type: ignore[attr-defined]
        cell_ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]

        def fail_if_verify(_run: Path, _rid: str) -> None:
            nonlocal verify_called
            verify_called = True

        cell_ns["colab_persistence"].verify = fail_if_verify  # type: ignore[attr-defined]

    try:
        with pytest.raises(SystemExit, match="missing nodes"):
            _execute_notebook_cells(
                nb,
                {
                    "run_name": "run-missing-nodes",
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["subject_extract"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_missing",
                    "source_image_path": str(src_path),
                    "source_sha256": src_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-run",
                initial_ns=ns,
                cleanup=False,
            )

        assert ns["EXECUTION_STATE"] == "held"
        run_dir = ideogram / "Results" / "run-missing-nodes"
        held_file = run_dir / "held-state.json"
        assert held_file.is_file()
        held_data = json.loads(held_file.read_text(encoding="utf-8"))
        assert held_data["state"] == "held"
        assert held_data["execution_state"] == "held"
        assert held_data["incomplete_stage"] == "subject_extract-1"
        assert held_data["missing_nodes"] == ["SAM3_Detect", "MaskToImage"]
        assert held_data["completed_stages"] == []
        assert not (run_dir / "run-manifest.json").exists()

        capsys.readouterr()
        with pytest.raises(SystemExit, match="HOLD"):
            _execute_notebook_cells(
                nb,
                {},
                initial_ns=ns,
                start_after="execute-run",
                cleanup=False,
            )
        captured = capsys.readouterr()
        assert "PASS" not in captured.out
        assert verify_called is False
        assert not (run_dir / "run-manifest.json").exists()
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def test_required_stage_empty_outputs_writes_held_state_and_blocks_pass_and_manifest(
    tmp_path, monkeypatch, capsys
):
    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-empty-out"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    verify_called = False
    ns: dict[str, object] = {}

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        cell_ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        cell_ns["launch"].start = lambda _c: None  # type: ignore[attr-defined]
        cell_ns["launch"].request = lambda _route: _sample_object_info()  # type: ignore[attr-defined]
        cell_ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]

        def fail_if_verify(_run: Path, _rid: str) -> None:
            nonlocal verify_called
            verify_called = True

        cell_ns["colab_persistence"].verify = fail_if_verify  # type: ignore[attr-defined]
        cell_ns["krea_edit"].submit_and_wait = lambda _prompt: {  # type: ignore[attr-defined]
            "status": {"status_str": "success"},
            "outputs": {},
        }

    try:
        with pytest.raises(SystemExit, match="No output images"):
            _execute_notebook_cells(
                nb,
                {
                    "run_name": "run-empty-out",
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["super_resolution"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_empty",
                    "source_image_path": str(src_path),
                    "source_sha256": src_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-run",
                initial_ns=ns,
                cleanup=False,
            )

        assert ns["EXECUTION_STATE"] == "held"
        run_dir = ideogram / "Results" / "run-empty-out"
        held_file = run_dir / "held-state.json"
        assert held_file.is_file()
        held_data = json.loads(held_file.read_text(encoding="utf-8"))
        assert held_data["state"] == "held"
        assert held_data["execution_state"] == "held"
        assert held_data["incomplete_stage"] == "super_resolution-1"
        assert held_data["stage_error"] == "empty_stage_outputs"
        assert held_data["completed_stages"] == []
        assert not (run_dir / "run-manifest.json").exists()

        capsys.readouterr()
        with pytest.raises(SystemExit, match="HOLD"):
            _execute_notebook_cells(
                nb,
                {},
                initial_ns=ns,
                start_after="execute-run",
                cleanup=False,
            )
        captured = capsys.readouterr()
        assert "PASS" not in captured.out
        assert verify_called is False
        assert not (run_dir / "run-manifest.json").exists()
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def _prepare_worker_stage_state(worker: Path) -> str:
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    state_dir = worker / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (worker / "ComfyUI").mkdir(parents=True, exist_ok=True)
    (state_dir / "env.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "nonce": boot_id,
                "inventory_sha256": "1" * 64,
                "extras_sha256": "2" * 64,
            }
        ),
        encoding="utf-8",
    )
    (state_dir / "models.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "nonce": boot_id,
                "manifest_sha256": "3" * 64,
            }
        ),
        encoding="utf-8",
    )
    return boot_id


def test_real_check_server_missing_nodes_persists_held_state_and_blocks_pass(
    tmp_path, monkeypatch, capsys
):
    import socket

    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-server-missing"
    )
    _prepare_worker_stage_state(worker)
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    captured_cmd: list[str] = []
    fake_pid = 987655
    orig_read_bytes = Path.read_bytes

    def fake_read_bytes(self: Path) -> bytes:
        if self == Path("/proc", str(fake_pid), "cmdline"):
            return b"\x00".join(arg.encode() for arg in captured_cmd)
        return orig_read_bytes(self)

    class FakeProc:
        pid = fake_pid

        def poll(self):
            return None

    def fake_popen(cmd, **_kwargs):
        captured_cmd[:] = list(cmd)
        return FakeProc()

    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(socket.socket, "connect_ex", lambda _self, _addr: 1)

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    verify_called = False
    ns: dict[str, object] = {}

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        launch_mod = cell_ns["launch"]
        launch_mod.stage = lambda _c, _name: None  # type: ignore[attr-defined]
        launch_mod.verify_runtime = lambda _c: None  # type: ignore[attr-defined]
        # Real launch.start() calls real launch.check_server(), which fails on missing SAM3_Detect / MaskToImage.
        launch_mod.request = (  # type: ignore[attr-defined]
            lambda route: (
                {"queue_running": [], "queue_pending": []}
                if route == "queue"
                else {"LoadImage": {}, "SaveImage": {}}
            )
        )
        cell_ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]

        def fail_if_verify(_run: Path, _rid: str) -> None:
            nonlocal verify_called
            verify_called = True

        cell_ns["colab_persistence"].verify = fail_if_verify  # type: ignore[attr-defined]

    try:
        with pytest.raises(
            SystemExit, match="HOLD ComfyUI server missing required nodes"
        ):
            _execute_notebook_cells(
                nb,
                {
                    "run_name": "run-server-missing",
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["subject_extract"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_srv_missing",
                    "source_image_path": str(src_path),
                    "source_sha256": src_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-setup",
                initial_ns=ns,
                cleanup=False,
            )

        assert captured_cmd
        assert ns["EXECUTION_STATE"] == "held"
        run_dir = ideogram / "Results" / "run-server-missing"
        held_file = run_dir / "held-state.json"
        assert held_file.is_file()
        held_data = json.loads(held_file.read_text(encoding="utf-8"))
        assert held_data["state"] == "held"
        assert held_data["execution_state"] == "held"
        assert held_data["stage_error"] == "server_missing_required_nodes"
        assert "SAM3_Detect" in held_data["missing_nodes"]
        assert "MaskToImage" in held_data["missing_nodes"]
        assert not (run_dir / "run-manifest.json").exists()

        capsys.readouterr()
        with pytest.raises(SystemExit, match="HOLD"):
            _execute_notebook_cells(
                nb,
                {},
                initial_ns=ns,
                start_after="execute-run",
                cleanup=False,
            )
        captured = capsys.readouterr()
        assert "PASS" not in captured.out
        assert verify_called is False
        assert not (run_dir / "run-manifest.json").exists()
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


@pytest.mark.parametrize(
    ("case_name", "object_info", "expected_error", "expected_missing"),
    [
        (
            "missing_loader",
            {
                "LoadImage": {},
                "SaveImage": {},
                "VAELoader": {
                    "input": {"required": {"vae_name": [["z_image_vae.safetensors"]]}}
                },
            },
            "kandinsky_missing_required_nodes",
            ["KandinskyImageSR2Loader", "KandinskyImageSR2Upscale"],
        ),
        (
            "missing_vae_alias",
            {
                "LoadImage": {},
                "SaveImage": {},
                "diffusion_models": ["kandinsky_imagesr2_bf16.safetensors"],
                "KandinskyImageSR2Loader": {
                    "input": {
                        "required": {
                            "model_name": [["kandinsky_imagesr2_bf16.safetensors"]]
                        }
                    }
                },
                "KandinskyImageSR2Upscale": {},
                "VAELoader": {
                    "input": {"required": {"vae_name": [["other_vae.safetensors"]]}}
                },
            },
            "kandinsky_alias_validation_failed",
            None,
        ),
        (
            "missing_model_alias",
            {
                "LoadImage": {},
                "SaveImage": {},
                "diffusion_models": ["other_model.safetensors"],
                "KandinskyImageSR2Loader": {
                    "input": {"required": {"model_name": [["other_model.safetensors"]]}}
                },
                "KandinskyImageSR2Upscale": {},
                "VAELoader": {
                    "input": {"required": {"vae_name": [["z_image_vae.safetensors"]]}}
                },
            },
            "kandinsky_alias_validation_failed",
            None,
        ),
        (
            "missing_vae_loader",
            {
                "LoadImage": {},
                "SaveImage": {},
                "diffusion_models": ["kandinsky_imagesr2_bf16.safetensors"],
                "KandinskyImageSR2Loader": {
                    "input": {
                        "required": {
                            "model_name": [["kandinsky_imagesr2_bf16.safetensors"]]
                        }
                    }
                },
                "KandinskyImageSR2Upscale": {},
            },
            "kandinsky_missing_required_nodes",
            ["VAELoader"],
        ),
    ],
)
def test_setup_missing_kandinsky_loader_or_aliases_persists_held_state_and_blocks_pass(
    tmp_path,
    monkeypatch,
    capsys,
    case_name,
    object_info,
    expected_error,
    expected_missing,
):
    _install_fake_colab(monkeypatch)
    run_name = f"run-kand-{case_name}"
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name=run_name
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    verify_called = False
    ns: dict[str, object] = {}

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        cell_ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        cell_ns["launch"].start = lambda _c: None  # type: ignore[attr-defined]
        cell_ns["launch"].request = lambda _route: object_info  # type: ignore[attr-defined]
        cell_ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]

        def fail_if_verify(_run: Path, _rid: str) -> None:
            nonlocal verify_called
            verify_called = True

        cell_ns["colab_persistence"].verify = fail_if_verify  # type: ignore[attr-defined]

    try:
        with pytest.raises(SystemExit, match="HOLD Kandinsky"):
            _execute_notebook_cells(
                nb,
                {
                    "run_name": run_name,
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["super_resolution"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_kand",
                    "source_image_path": str(src_path),
                    "source_sha256": src_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-setup",
                initial_ns=ns,
                cleanup=False,
            )

        assert ns["EXECUTION_STATE"] == "held"
        run_dir = ideogram / "Results" / run_name
        held_file = run_dir / "held-state.json"
        assert held_file.is_file()
        held_data = json.loads(held_file.read_text(encoding="utf-8"))
        assert held_data["state"] == "held"
        assert held_data["execution_state"] == "held"
        assert held_data["incomplete_stage"] == "super_resolution-1"
        assert held_data["stage_error"] == expected_error
        if expected_missing is not None:
            assert held_data["missing_nodes"] == expected_missing
        assert not (run_dir / "run-manifest.json").exists()

        capsys.readouterr()
        with pytest.raises(SystemExit, match="HOLD"):
            _execute_notebook_cells(
                nb,
                {},
                initial_ns=ns,
                start_after="execute-run",
                cleanup=False,
            )
        captured = capsys.readouterr()
        assert "PASS" not in captured.out
        assert verify_called is False
        assert not (run_dir / "run-manifest.json").exists()
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def test_held_state_sanitizes_unexpected_exception_secrets_and_paths(
    tmp_path, monkeypatch
):
    fake_bearer = "example" + "BearerTok999"
    fake_pass = "example" + "DbPass999"
    fake_path = "/home/private/vault/keyfile.pem"
    cleaned = csp.sanitize_held_text(
        f"Failure Bearer {fake_bearer}\npostgresql://admin:{fake_pass}@host/db at {fake_path}"
    )
    assert fake_bearer not in cleaned
    assert fake_pass not in cleaned
    assert fake_path not in cleaned
    assert "[REDACTED]" in cleaned
    assert "[PATH]" in cleaned
    assert "\n" not in cleaned

    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-sanitized-err"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    ns: dict[str, object] = {}

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        cell_ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        cell_ns["launch"].start = lambda _c: None  # type: ignore[attr-defined]
        cell_ns["launch"].request = lambda _route: _sample_object_info()  # type: ignore[attr-defined]
        cell_ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]

        def raise_sensitive(_prompt: dict[str, object]) -> dict[str, object]:
            raise RuntimeError(
                f"Backend failed with Bearer {fake_bearer} "
                f"postgresql://admin:{fake_pass}@db/prod reading {fake_path}"
            )

        cell_ns["krea_edit"].submit_and_wait = raise_sensitive  # type: ignore[attr-defined]

    try:
        with pytest.raises(
            SystemExit, match=r"HOLD Stage execution interrupted \(RuntimeError\)"
        ) as exc_info:
            _execute_notebook_cells(
                nb,
                {
                    "run_name": "run-sanitized-err",
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["super_resolution"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_sanitize",
                    "source_image_path": str(src_path),
                    "source_sha256": src_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-run",
                initial_ns=ns,
                cleanup=False,
            )

        assert fake_bearer not in str(exc_info.value)
        assert fake_pass not in str(exc_info.value)
        assert fake_path not in str(exc_info.value)
        run_dir = ideogram / "Results" / "run-sanitized-err"
        held_file = run_dir / "held-state.json"
        assert held_file.is_file()
        raw_held = held_file.read_text(encoding="utf-8")
        assert fake_bearer not in raw_held
        assert fake_pass not in raw_held
        assert fake_path not in raw_held
        assert str(tmp_path) not in raw_held
        held_data = json.loads(raw_held)
        assert held_data["state"] == "held"
        assert held_data["stage_error"] == "RuntimeError"
        assert not (run_dir / "run-manifest.json").exists()
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


@pytest.mark.parametrize(
    "failure_point", ["source_mismatch", "disk_usage", "launch_config"]
)
def test_fresh_drive_without_results_dir_writes_held_state_to_drive_not_work(
    tmp_path, monkeypatch, failure_point
):
    _install_fake_colab(monkeypatch)
    run_name = f"run-fresh-{failure_point}"
    drive_mount = tmp_path / "fresh_drive"
    comfy_root = drive_mount / "MyDrive" / "ComfyUI"
    ideogram = comfy_root / "Ideogram"
    # Fresh Drive layout: Ideogram/Results does NOT exist yet.
    (ideogram / "Inputs").mkdir(parents=True)
    assert not (ideogram / "Results").exists()

    worker = tmp_path / "worker"
    worker.mkdir()
    src_path = ideogram / "Inputs" / "portrait.png"
    Image.new("RGB", (96, 64), (15, 25, 35)).save(src_path, "PNG")
    src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()

    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    ns: dict[str, object] = {}

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        if failure_point == "launch_config":

            def fail_config(*_args, **_kwargs):
                raise RuntimeError("config failure")

            cell_ns["launch"].config = fail_config  # type: ignore[attr-defined]
        elif failure_point == "disk_usage":

            def fail_disk(_path):
                raise OSError("disk probe failed")

            monkeypatch.setattr(shutil, "disk_usage", fail_disk)

    expected_sha = "f" * 64 if failure_point == "source_mismatch" else src_sha
    try:
        with pytest.raises(SystemExit, match="HOLD Runtime setup halted"):
            _execute_notebook_cells(
                nb,
                {
                    "run_name": run_name,
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["super_resolution"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_fresh",
                    "source_image_path": str(src_path),
                    "source_sha256": expected_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-setup",
                initial_ns=ns,
                cleanup=False,
            )

        assert ns["EXECUTION_STATE"] == "held"
        expected_held = ideogram / "Results" / run_name / "held-state.json"
        assert expected_held.is_file()
        assert ns["HELD_STATE_PATH"] == expected_held
        assert not (Path(ns["WORK"]) / "held-state.json").exists()
        assert not (ideogram / "Results" / run_name / "run-manifest.json").exists()
        held_data = json.loads(expected_held.read_text(encoding="utf-8"))
        assert held_data["state"] == "held"
        assert held_data["execution_state"] == "held"
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def test_execute_run_init_failure_persists_held_state_and_blocks_pass(
    tmp_path, monkeypatch, capsys
):
    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-init-fail"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    verify_called = False
    ns: dict[str, object] = {}

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        cell_ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        cell_ns["launch"].start = lambda _c: None  # type: ignore[attr-defined]
        cell_ns["launch"].request = lambda _route: _sample_object_info()  # type: ignore[attr-defined]
        cell_ns["launch"].resolve_output_dir = lambda _c: (_ for _ in ()).throw(  # type: ignore[attr-defined]
            RuntimeError("Linked output directory")
        )
        cell_ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]

        def fail_if_verify(_run: Path, _rid: str) -> None:
            nonlocal verify_called
            verify_called = True

        cell_ns["colab_persistence"].verify = fail_if_verify  # type: ignore[attr-defined]

    try:
        with pytest.raises(
            SystemExit, match=r"HOLD Stage execution interrupted \(RuntimeError\)"
        ):
            _execute_notebook_cells(
                nb,
                {
                    "run_name": "run-init-fail",
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["super_resolution"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_init_fail",
                    "source_image_path": str(src_path),
                    "source_sha256": src_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-run",
                initial_ns=ns,
                cleanup=False,
            )

        assert ns["EXECUTION_STATE"] == "held"
        run_dir = ideogram / "Results" / "run-init-fail"
        held_file = run_dir / "held-state.json"
        assert held_file.is_file()
        held_data = json.loads(held_file.read_text(encoding="utf-8"))
        assert held_data["state"] == "held"
        assert held_data["stage_error"] == "RuntimeError"
        assert not (run_dir / "run-manifest.json").exists()

        capsys.readouterr()
        with pytest.raises(SystemExit, match="HOLD"):
            _execute_notebook_cells(
                nb,
                {},
                initial_ns=ns,
                start_after="execute-run",
                cleanup=False,
            )
        captured = capsys.readouterr()
        assert "PASS" not in captured.out
        assert verify_called is False
        assert not (run_dir / "run-manifest.json").exists()
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def test_execute_run_directly_blocks_when_setup_left_held_state(
    tmp_path, monkeypatch, capsys
):
    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-setup-held"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    submit_called = False
    verify_called = False
    ns: dict[str, object] = {}

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        cell_ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        # Raise Missing nodes with a real node plus an unknown token to verify allowlist filtering.
        cell_ns["launch"].start = lambda _c: (_ for _ in ()).throw(  # type: ignore[attr-defined]
            RuntimeError("HOLD — Missing nodes ['SAM3_Detect', 'ArbitraryLeakyToken']")
        )
        cell_ns["colab_persistence"].guard = lambda _run: None  # type: ignore[attr-defined]

        def fail_if_submit(_prompt: dict[str, object]) -> dict[str, object]:
            nonlocal submit_called
            submit_called = True
            return {}

        def fail_if_verify(_run: Path, _rid: str) -> None:
            nonlocal verify_called
            verify_called = True

        cell_ns["krea_edit"].submit_and_wait = fail_if_submit  # type: ignore[attr-defined]
        cell_ns["colab_persistence"].verify = fail_if_verify  # type: ignore[attr-defined]

    try:
        with pytest.raises(
            SystemExit, match="HOLD ComfyUI server missing required nodes"
        ):
            _execute_notebook_cells(
                nb,
                {
                    "run_name": "run-setup-held",
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["subject_extract"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_setup_held",
                    "source_image_path": str(src_path),
                    "source_sha256": src_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-setup",
                initial_ns=ns,
                cleanup=False,
            )

        run_dir = ideogram / "Results" / "run-setup-held"
        held_file = run_dir / "held-state.json"
        assert held_file.is_file()
        held_data = json.loads(held_file.read_text(encoding="utf-8"))
        # Only known required node names are persisted; arbitrary tokens are filtered out.
        assert held_data["missing_nodes"] == ["SAM3_Detect"]
        assert "ArbitraryLeakyToken" not in held_file.read_text(encoding="utf-8")

        # Execute execute-run directly without skipping it; must block immediately.
        with pytest.raises(SystemExit, match="HOLD execution blocked after setup hold"):
            _execute_notebook_cells(
                nb,
                {},
                initial_ns=ns,
                start_after="execute-setup",
                stop_after="execute-run",
                cleanup=False,
            )
        assert submit_called is False
        assert ns["EXECUTION_STATE"] == "held"
        assert ns["HELD_STATE_PATH"] == held_file

        capsys.readouterr()
        with pytest.raises(SystemExit, match="HOLD"):
            _execute_notebook_cells(
                nb,
                {},
                initial_ns=ns,
                start_after="execute-run",
                cleanup=False,
            )
        captured = capsys.readouterr()
        assert "PASS" not in captured.out
        assert verify_called is False
        assert not (run_dir / "run-manifest.json").exists()
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def test_write_held_state_falls_back_to_work_on_drive_probe_oserror(
    tmp_path, monkeypatch
):
    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-drive-probe-err"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    ns: dict[str, object] = {}
    orig_is_dir = Path.is_dir
    probe_broken = False

    def flaky_is_dir(self: Path) -> bool:
        if probe_broken and str(drive_mount) in str(self):
            raise OSError("Transport endpoint is not connected")
        return orig_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", flaky_is_dir)

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        cell_ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]

        def disconnect_then_fail(_c):
            nonlocal probe_broken
            probe_broken = True
            raise RuntimeError("Drive disconnected during startup")

        cell_ns["launch"].start = disconnect_then_fail  # type: ignore[attr-defined]

    try:
        with pytest.raises(
            SystemExit, match=r"HOLD Runtime setup halted \(RuntimeError\)"
        ):
            _execute_notebook_cells(
                nb,
                {
                    "run_name": "run-drive-probe-err",
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["super_resolution"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_probe_err",
                    "source_image_path": str(src_path),
                    "source_sha256": src_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-setup",
                initial_ns=ns,
                cleanup=False,
            )

        probe_broken = False
        work_held = Path(ns["WORK"]) / "held-state.json"
        assert ns["EXECUTION_STATE"] == "held"
        assert ns["HELD_STATE_PATH"] == work_held
        assert work_held.is_file()
        held_data = json.loads(work_held.read_text(encoding="utf-8"))
        assert held_data["state"] == "held"
        assert held_data["stage_error"] == "RuntimeError"
        assert not (
            ideogram / "Results" / "run-drive-probe-err" / "held-state.json"
        ).exists()
    finally:
        probe_broken = False
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


@pytest.mark.parametrize("fail_op", ["write_bytes", "replace"])
def test_write_held_state_falls_back_to_work_on_drive_write_and_replace_oserror(
    tmp_path, monkeypatch, fail_op
):
    _install_fake_colab(monkeypatch)
    run_name = f"run-drive-{fail_op}-err"
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name=run_name
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    ns: dict[str, object] = {}
    run_dir = ideogram / "Results" / run_name
    orig_write_bytes = Path.write_bytes
    orig_replace = Path.replace

    def fail_drive_write(self: Path, data: bytes) -> int:
        if fail_op == "write_bytes" and str(run_dir) in str(self):
            raise OSError("No space left on device")
        return orig_write_bytes(self, data)

    def fail_drive_replace(self: Path, target: Path) -> Path:
        if fail_op == "replace" and str(run_dir) in str(self):
            raise OSError("Read-only file system")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "write_bytes", fail_drive_write)
    monkeypatch.setattr(Path, "replace", fail_drive_replace)

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        cell_ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        cell_ns["launch"].start = lambda _c: None  # type: ignore[attr-defined]
        cell_ns["launch"].request = lambda _route: _sample_object_info()  # type: ignore[attr-defined]

    try:
        _execute_notebook_cells(
            nb,
            {
                "run_name": run_name,
                "phase": "execute",
                "approved": True,
                "approval_policy": "interactive",
                "stage_order": ["super_resolution"],
                "inventory_sha256": "1" * 64,
                "extras_sha256": "2" * 64,
                "models_sha256": "3" * 64,
                "results_id": "drive_results_write_err",
                "source_image_path": str(src_path),
                "source_sha256": src_sha,
                "module_source_dir": str(SCRIPTS_DIR),
            },
            after_cell_hooks={"modules-verify": hook_after_modules},
            stop_after="execute-run",
            initial_ns=ns,
            cleanup=False,
        )

        work_held = Path(ns["WORK"]) / "held-state.json"
        assert ns["EXECUTION_STATE"] == "held"
        assert ns["HELD_STATE_PATH"] == work_held
        assert work_held.is_file()
        assert not (run_dir / "held-state.json").exists()
        assert not (run_dir / ".held-state.json.tmp").exists()
        held_data = json.loads(work_held.read_text(encoding="utf-8"))
        assert held_data["state"] == "held"
        assert held_data["paused_stage_id"] == "super_resolution-1"
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)


def test_unexpected_dependency_system_exit_sanitized_into_held_state(
    tmp_path, monkeypatch
):
    _install_fake_colab(monkeypatch)
    drive_mount, ideogram, worker, src_path, src_sha = _setup_execute_fixture(
        tmp_path, run_name="run-dep-sysexit"
    )
    monkeypatch.setenv("COLAB_DRIVE_MOUNT", str(drive_mount))
    monkeypatch.setenv("COLAB_WORKER_DIR", str(worker))

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    ns: dict[str, object] = {}
    leaked_marker = "private" + "InternalDetail999"

    def hook_after_modules(cell_ns: dict[str, object]) -> None:
        cell_ns["launch"].stage = lambda _c, _name: None  # type: ignore[attr-defined]
        cell_ns["launch"].start = lambda _c: (_ for _ in ()).throw(  # type: ignore[attr-defined]
            SystemExit(f"unhandled exit /home/secret/{leaked_marker}")
        )

    try:
        with pytest.raises(
            SystemExit, match="^HOLD unexpected_system_exit$"
        ) as exc_info:
            _execute_notebook_cells(
                nb,
                {
                    "run_name": "run-dep-sysexit",
                    "phase": "execute",
                    "approved": True,
                    "approval_policy": "preapproved",
                    "stage_order": ["super_resolution"],
                    "inventory_sha256": "1" * 64,
                    "extras_sha256": "2" * 64,
                    "models_sha256": "3" * 64,
                    "results_id": "drive_results_sysexit",
                    "source_image_path": str(src_path),
                    "source_sha256": src_sha,
                    "module_source_dir": str(SCRIPTS_DIR),
                },
                after_cell_hooks={"modules-verify": hook_after_modules},
                stop_after="execute-setup",
                initial_ns=ns,
                cleanup=False,
            )

        assert leaked_marker not in str(exc_info.value)
        held_file = ideogram / "Results" / "run-dep-sysexit" / "held-state.json"
        assert held_file.is_file()
        raw_text = held_file.read_text(encoding="utf-8")
        assert leaked_marker not in raw_text
        held_data = json.loads(raw_text)
        assert held_data["state"] == "held"
        assert held_data["reason"] == "unexpected_system_exit"
        assert held_data["stage_error"] == "unexpected_system_exit"
    finally:
        for key in ("WORK", "MODULES_DIR"):
            created = ns.get(key)
            if isinstance(created, Path) and created.exists():
                shutil.rmtree(created, ignore_errors=True)
