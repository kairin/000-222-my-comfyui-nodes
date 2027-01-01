"""Offline tests for Apache-2.0 Google GNM adapter, ComfyUI node, and registry."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import colab_stage_pipeline as csp

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "qwen-image-gradio"
GNM_NODE_DIR = ROOT / "node_library" / "geometry" / "spark_gnm_reconstruct"


def _load_gnm_adapter():
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from tabs import gnm_adapter

    return gnm_adapter


def _install_comfy_api_stub(monkeypatch):
    comfy_api = types.ModuleType("comfy_api")
    latest = types.ModuleType("comfy_api.latest")

    class ComfyExtension:
        pass

    class _InputSpec:
        def __init__(self, kind: str, name: str, **kwargs):
            self.kind = kind
            self.name = name
            self.kwargs = kwargs

    class _OutputSpec:
        def __init__(self, kind: str, **kwargs):
            self.kind = kind
            self.kwargs = kwargs

    class _PortFactory:
        def __init__(self, kind: str):
            self.kind = kind

        def Input(self, name: str, **kwargs):
            return _InputSpec(self.kind, name, **kwargs)

        def Output(self, **kwargs):
            return _OutputSpec(self.kind, **kwargs)

    class Schema:
        def __init__(self, **kwargs):
            self.node_id = kwargs["node_id"]
            self.display_name = kwargs["display_name"]
            self.category = kwargs["category"]
            self.inputs = kwargs["inputs"]
            self.outputs = kwargs["outputs"]

    class ComfyNode:
        pass

    class NodeOutput:
        def __init__(self, *args):
            self.args = args

    io_mod = types.SimpleNamespace(
        ComfyNode=ComfyNode,
        Schema=Schema,
        NodeOutput=NodeOutput,
        Image=_PortFactory("IMAGE"),
        String=_PortFactory("STRING"),
        Int=_PortFactory("INT"),
        Float=_PortFactory("FLOAT"),
    )

    latest.ComfyExtension = ComfyExtension
    latest.io = io_mod
    comfy_api.latest = latest

    monkeypatch.setitem(sys.modules, "comfy_api", comfy_api)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", latest)


def _load_gnm_node_package(monkeypatch):
    _install_comfy_api_stub(monkeypatch)
    pkg_name = "_test_spark_gnm_reconstruct"
    nodes_name = f"{pkg_name}.nodes"

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(GNM_NODE_DIR)]
    monkeypatch.setitem(sys.modules, pkg_name, pkg)

    nodes_spec = importlib.util.spec_from_file_location(
        nodes_name, GNM_NODE_DIR / "nodes.py"
    )
    assert nodes_spec is not None and nodes_spec.loader is not None
    nodes_mod = importlib.util.module_from_spec(nodes_spec)
    monkeypatch.setitem(sys.modules, nodes_name, nodes_mod)
    nodes_spec.loader.exec_module(nodes_mod)

    init_spec = importlib.util.spec_from_file_location(
        pkg_name, GNM_NODE_DIR / "__init__.py"
    )
    assert init_spec is not None and init_spec.loader is not None
    init_mod = importlib.util.module_from_spec(init_spec)
    init_mod.__path__ = [str(GNM_NODE_DIR)]
    monkeypatch.setitem(sys.modules, pkg_name, init_mod)
    init_spec.loader.exec_module(init_mod)
    return init_mod, nodes_mod


def _make_synthetic_landmarks(normalized: bool = True) -> np.ndarray:
    gnm_adapter = _load_gnm_adapter()
    rng = np.random.default_rng(1234)
    pts = np.zeros((gnm_adapter.GNM_LANDMARK_COUNT, 2), dtype=np.float64)
    for i, region in enumerate(gnm_adapter.GNM_REGIONS):
        idxs = gnm_adapter.PROVISIONAL_REGION_INDICES[region]
        cx = 0.25 + (i % 3) * 0.25
        cy = 0.30 + (i // 3) * 0.35
        angles = np.linspace(0.0, 2.0 * np.pi, len(idxs), endpoint=False)
        radii = 0.08 + rng.uniform(-0.01, 0.01, size=len(idxs))
        xs = cx + radii * np.cos(angles)
        ys = cy + radii * np.sin(angles)
        pts[list(idxs), 0] = xs if normalized else xs * 200.0
        pts[list(idxs), 1] = ys if normalized else ys * 160.0
    return pts


def test_gnm_available_fails_closed_when_absent(monkeypatch):
    gnm_adapter = _load_gnm_adapter()
    monkeypatch.setattr(gnm_adapter.importlib.util, "find_spec", lambda _name: None)

    status = gnm_adapter.gnm_available()
    assert status["available"] is False
    assert status["has_shape"] is False
    assert status["has_tflite"] is False
    assert status["license"] == "Apache-2.0"
    assert status["commit"] == "aa3c115"
    assert status["weights_repo"] == "google/gnm-v4"
    assert "google/GNM" in status["install_hint"]
    assert "google/gnm-v4" in status["install_hint"]


def test_gnm_available_handles_missing_parent_package(monkeypatch):
    gnm_adapter = _load_gnm_adapter()

    def _raise_missing(name: str):
        if name.startswith("gnm."):
            raise ModuleNotFoundError("No module named 'gnm'")

    monkeypatch.setattr(gnm_adapter.importlib.util, "find_spec", _raise_missing)
    status = gnm_adapter.gnm_available()
    assert status["available"] is False
    assert status["has_shape"] is False


def test_gnm_storage_plan_routes_small_and_large_models(monkeypatch, tmp_path):
    gnm_adapter = _load_gnm_adapter()
    drive_dir = tmp_path / "drive_small"
    local_dir = tmp_path / "local_ephemeral"
    monkeypatch.setenv("LAB_SMALL_MODELS_DIR", str(drive_dir))

    plan = gnm_adapter.gnm_storage_plan(local_models_dir=str(local_dir))
    assert plan["license"] == "Apache-2.0"
    assert plan["weights_repo"] == "google/gnm-v4"
    assert plan["small_models_dir"] == str(drive_dir)
    assert plan["local_models_dir"] == str(local_dir)

    models = plan["models"]
    assert Path(models["glr_edge_xxs"]["path"]).is_relative_to(drive_dir)
    assert models["glr_edge_xxs"]["persistent"] is True
    assert models["glr_edge_xxs"]["approx_mb"] == 33

    for large_name in ("gmr_vit_large", "glr_vit_large"):
        assert Path(models[large_name]["path"]).is_relative_to(local_dir)
        assert models[large_name]["persistent"] is False


def test_landmarks_to_region_mask_all_regions_and_modes():
    gnm_adapter = _load_gnm_adapter()
    norm_pts = _make_synthetic_landmarks(normalized=True)
    pix_pts = _make_synthetic_landmarks(normalized=False)

    for region in gnm_adapter.GNM_REGIONS:
        mask_n, bbox_n = gnm_adapter.landmarks_to_region_mask(
            norm_pts, (200, 160), region, expand_px=4
        )
        assert mask_n.mode == "L"
        assert mask_n.size == (200, 160)
        assert bbox_n[2] > bbox_n[0] and bbox_n[3] > bbox_n[1]
        assert np.asarray(mask_n).max() == 255

        mask_p, bbox_p = gnm_adapter.landmarks_to_region_mask(
            pix_pts, (200, 160), region, expand_px=2
        )
        assert mask_p.mode == "L"
        assert mask_p.size == (200, 160)
        assert bbox_p[2] > bbox_p[0] and bbox_p[3] > bbox_p[1]


def test_landmarks_to_region_mask_sigma_filter_and_validation():
    gnm_adapter = _load_gnm_adapter()
    pts = _make_synthetic_landmarks(normalized=True)
    sigmas = np.full(gnm_adapter.GNM_LANDMARK_COUNT, 0.1, dtype=np.float64)
    lips_idxs = list(gnm_adapter.PROVISIONAL_REGION_INDICES["lips_mouth"])
    sigmas[lips_idxs] = 2.0

    empty_mask, empty_bbox = gnm_adapter.landmarks_to_region_mask(
        pts, (128, 128), "lips_mouth", sigmas=sigmas, max_sigma=0.5, expand_px=4
    )
    assert empty_bbox == (0, 0, 0, 0)
    assert int(np.asarray(empty_mask).sum()) == 0

    sigmas[lips_idxs[:5]] = 0.2
    partial_mask, partial_bbox = gnm_adapter.landmarks_to_region_mask(
        pts, (128, 128), "lips_mouth", sigmas=sigmas, max_sigma=0.5, expand_px=2
    )
    assert partial_bbox[2] > partial_bbox[0]
    assert np.asarray(partial_mask).max() == 255

    with pytest.raises(ValueError, match="Unknown GNM region"):
        gnm_adapter.landmarks_to_region_mask(pts, (64, 64), "ear_lobe")
    with pytest.raises(ValueError, match="Expected 729 landmarks"):
        gnm_adapter.landmarks_to_region_mask(pts[:10], (64, 64), "eyes")
    with pytest.raises(ValueError, match="Expected 729 sigmas"):
        gnm_adapter.landmarks_to_region_mask(
            pts, (64, 64), "eyes", sigmas=np.zeros(5), max_sigma=1.0
        )


def test_project_mesh_normals_and_depth_synthetic_mesh():
    gnm_adapter = _load_gnm_adapter()
    vertices = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.5],
            [-0.5, 0.0, 1.0],
            [0.5, 0.0, 1.0],
            [0.0, 0.8, 1.2],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)

    normal_img, depth_img = gnm_adapter.project_mesh_normals_and_depth(
        vertices, faces, (96, 80)
    )
    assert normal_img.mode == "RGB"
    assert normal_img.size == (96, 80)
    assert depth_img.mode == "L"
    assert depth_img.size == (96, 80)

    n_arr = np.asarray(normal_img)
    d_arr = np.asarray(depth_img)
    assert int(d_arr.max()) > 0
    assert int(d_arr.min()) == 0
    assert int((n_arr.sum(axis=-1) > 0).sum()) == int((d_arr > 0).sum())


def test_run_gnm_region_mask_raises_gradio_error_when_absent(monkeypatch):
    gnm_adapter = _load_gnm_adapter()

    class _FakeGradioError(Exception):
        pass

    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = _FakeGradioError
    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    monkeypatch.setattr(gnm_adapter.importlib.util, "find_spec", lambda _name: None)

    sample = Image.new("RGB", (64, 64), (120, 100, 90))
    with pytest.raises(_FakeGradioError) as exc_info:
        gnm_adapter.run_gnm_region_mask(sample, region="lips_mouth")
    msg = str(exc_info.value)
    assert "google/GNM@aa3c115" in msg
    assert "google/gnm-v4" in msg


def test_gnm_node_schema_parity_roi_and_fail_closed(monkeypatch):
    init_mod, nodes_mod = _load_gnm_node_package(monkeypatch)
    ext = asyncio.run(init_mod.comfy_entrypoint())
    node_list = asyncio.run(ext.get_node_list())
    assert node_list == [nodes_mod.GNMReconstruct]

    schema = nodes_mod.GNMReconstruct.define_schema()
    assert schema.node_id == "GNMReconstruct"
    assert schema.category == "Spark/Geometry/GNM"
    input_names = [inp.name for inp in schema.inputs]

    # Verify parity with scripts/colab_stage_pipeline.py's build_stage_prompt inputs.
    stage = {
        "stage_id": "gnm_parity",
        "tool": "gnm_reconstruct",
        "settings": {
            "baseline_roi": [10, 20, 110, 120],
            "scale": 2,
            "seed": 42,
            "iterations": 80,
            "camera_fov": 45.0,
        },
    }
    verified_compat = dict(nodes_mod.DEFAULT_GNM_COMPAT, verified=True)
    built = csp.build_stage_prompt(
        stage,
        "crop.png",
        object_info={"GNMReconstruct": {}},
        gnm_verified=True,
        gnm_compat=verified_compat,
    )
    pipeline_input_keys = set(built["baseline_crop"]["prompt"]["2"]["inputs"].keys())
    assert pipeline_input_keys <= set(input_names)

    assert nodes_mod.parse_roi("") is None
    assert nodes_mod.parse_roi("[10, 20, 110, 120]") == [10.0, 20.0, 110.0, 120.0]
    with pytest.raises(ValueError):
        nodes_mod.parse_roi("[10, 20, 10, 120]")
    with pytest.raises(ValueError):
        nodes_mod.parse_roi("[1, 2, 3]")
    with pytest.raises(ValueError):
        nodes_mod.parse_roi("not-json")

    monkeypatch.setattr(nodes_mod.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="Apache-2.0"):
        nodes_mod.GNMReconstruct.execute(image=None, roi="[10, 20, 110, 120]")


def test_default_gnm_compat_remains_unverified_and_held(monkeypatch):
    _, nodes_mod = _load_gnm_node_package(monkeypatch)
    compat = nodes_mod.DEFAULT_GNM_COMPAT
    assert compat["source"] == "https://github.com/google/GNM@aa3c115"
    assert compat["model"] == "google/gnm-v4"
    assert compat["node"] == "GNMReconstruct"
    assert compat["package"] == "node_library/geometry/spark_gnm_reconstruct"
    assert compat["license"] == "Apache-2.0"
    assert compat["verified"] is False

    stage = {"stage_id": "gnm_hold", "tool": "gnm_reconstruct", "settings": {}}
    with pytest.raises(
        csp.StageHoldError, match="GNM compatibility remains unverified"
    ):
        csp.build_stage_prompt(stage, "crop.png", gnm_compat=compat)
    with pytest.raises(
        csp.StageHoldError, match="GNM compatibility remains unverified"
    ):
        csp.build_stage_prompt(stage, "crop.png", gnm_verified=False, gnm_compat=compat)
    with pytest.raises(
        csp.StageHoldError, match="GNM compatibility remains unverified"
    ):
        csp.build_stage_prompt(stage, "crop.png", gnm_verified=True, gnm_compat=compat)


def test_registry_registers_gnm_reconstruct():
    inventory = json.loads((ROOT / "node_library" / "inventory.json").read_text())
    assert inventory["spark_gnm_reconstruct"] == {
        "group": "geometry",
        "sources": ["node_library/geometry/spark_gnm_reconstruct"],
        "nodes": {"GNMReconstruct": 0},
    }
    js = (
        ROOT / "custom_nodes" / "spark_node_details" / "web" / "catalog.js"
    ).read_text()
    catalog = json.loads(
        js.removeprefix("export const catalog = ").strip().removesuffix(";")
    )
    assert catalog["GNMReconstruct"] == ["geometry", "spark_gnm_reconstruct"]
