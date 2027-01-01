"""Offline tests for Colab Step 2 consent, dated/UUID per-image folders, and .md/.json sidecars."""

from __future__ import annotations

import datetime as dt
import importlib
import json
import os
import re
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "qwen-image-gradio"
CONSENT_MARKER = "# --- Consent confirmation (recorded right after Drive mount) ---"
FOLDER_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}_\d{6}_[A-Z][a-z]{2}_[a-z0-9._-]+_[0-9a-f]{8}$"
)


def _load_gradio_notebook() -> dict:
    nb_name = (
        (REPO_ROOT / "LATEST_GRADIO_NOTEBOOK.txt").read_text(encoding="utf-8").strip()
    )
    return json.loads((REPO_ROOT / nb_name).read_text(encoding="utf-8"))


def _cell_text(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def _load_consent_output(monkeypatch):
    monkeypatch.syspath_prepend(str(APP_DIR))
    sys.modules.pop("tabs.consent_output", None)
    return importlib.import_module("tabs.consent_output")


def _clear_consent_env(monkeypatch, keys):
    for key in keys:
        monkeypatch.delenv(key, raising=False)


def test_consent_helper_has_no_tab_id_and_creates_unique_dated_folders(
    monkeypatch, tmp_path
):
    co = _load_consent_output(monkeypatch)
    assert not hasattr(co, "TAB_ID")

    fixed = dt.datetime(2027, 1, 1, 18, 5, 12, tzinfo=dt.UTC)
    f1, u1, ts1 = co.make_image_output_dir(tmp_path, "Qwen-Image 2.1", now=fixed)
    f2, u2, ts2 = co.make_image_output_dir(tmp_path, "Qwen-Image 2.1", now=fixed)

    assert f1 != f2 and u1 != u2
    assert f1.is_dir() and f2.is_dir()
    assert f1.parent == tmp_path.resolve() and f2.parent == tmp_path.resolve()
    assert FOLDER_RE.match(f1.name), f1.name
    assert FOLDER_RE.match(f2.name), f2.name
    assert ts1 == ts2 == "2027-01-01T18:05:12Z (Fri)"

    # Explicit colliding UUID still produces a unique directory under base_dir.
    f3, u3, _ = co.make_image_output_dir(
        tmp_path, "qwen", now=fixed, output_uuid="deadbeef"
    )
    f4, u4, _ = co.make_image_output_dir(
        tmp_path, "qwen", now=fixed, output_uuid="deadbeef"
    )
    assert f3 != f4 and u3 != u4

    # Path traversal characters in tool label stay sanitized inside base_dir.
    f5, _, _ = co.make_image_output_dir(tmp_path, "../../etc/passwd", now=fixed)
    assert f5.resolve().is_relative_to(tmp_path.resolve())
    assert ".." not in f5.name and "/" not in f5.name


def test_write_image_sidecars_and_banner_escaping(monkeypatch, tmp_path):
    co = _load_consent_output(monkeypatch)
    _clear_consent_env(monkeypatch, co.CONSENT_ENV_KEYS)

    pending_html = co.consent_banner_html()
    assert "sl-consent-pending" in pending_html
    assert "Colab Step 2" in pending_html

    monkeypatch.setenv(co.ENV_CONFIRMED, "1")
    monkeypatch.setenv(co.ENV_ID, "2027-01-01_180512_Fri_abc12345")
    monkeypatch.setenv(co.ENV_TIMESTAMP, "2027-01-01T18:05:12Z (Fri)")
    monkeypatch.setenv(co.ENV_OPERATOR, 'Nurse <A> & "B"')
    monkeypatch.setenv(co.ENV_NOTE, "Form #42 signed")
    monkeypatch.setenv(co.ENV_SOURCE, "colab_step2_drive_mount")
    monkeypatch.setenv(
        co.ENV_RECORD_PATH, "MyDrive/ComfyUI/outputs/_consent/consent.md"
    )

    ok_html = co.consent_banner_html()
    assert "sl-consent-ok" in ok_html
    assert "2027-01-01_180512_Fri_abc12345" in ok_html
    assert "Nurse &lt;A&gt; &amp; &quot;B&quot;" in ok_html
    assert "<A>" not in ok_html

    item_dir, out_uuid, created_at = co.make_image_output_dir(tmp_path, "passport_sg")
    img_path = item_dir / "01_passport_ica_400x514.png"
    Image.new("RGB", (16, 16), (120, 130, 140)).save(img_path)

    md_path, json_path = co.write_image_sidecars(
        img_path,
        output_uuid=out_uuid,
        created_at=created_at,
        tool="Batch photo prep · passport_sg",
        metadata={"generative_face_edit": False, "ica_ready": True, "prompt": "unused"},
        extra_files=("extra.png",),
    )
    assert md_path.is_file() and json_path is not None and json_path.is_file()

    md_text = md_path.read_text(encoding="utf-8")
    assert out_uuid in md_text
    assert item_dir.name in md_text
    assert "2027-01-01_180512_Fri_abc12345" in md_text
    assert "Consent Confirmed | **Yes**" in md_text
    assert "generative_face_edit: False" in md_text
    assert "AS IS" in md_text and "not legally binding" in md_text.lower()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["output_uuid"] == out_uuid
    assert payload["output_folder"] == item_dir.name
    assert payload["sidecar_md"] == md_path.name
    assert len(payload["image_sha256"]) == 64
    assert payload["consent"]["confirmed"] is True
    assert payload["consent"]["consent_id"] == "2027-01-01_180512_Fri_abc12345"
    assert payload["extra_files"] == ["extra.png"]


def test_colab_step2_consent_block_and_step9_forwarding(monkeypatch, tmp_path):
    nb = _load_gradio_notebook()
    step2 = next(
        _cell_text(c)
        for c in nb["cells"]
        if c["cell_type"] == "code"
        and _cell_text(c).startswith("#@title 2) Mount Google Drive")
    )
    assert CONSENT_MARKER in step2
    block = step2[step2.index(CONSENT_MARKER) :]

    # 1) CONSENT_OBTAINED = False -> non-blocking, no folder created.
    g_false = {"os": os, "COMFYUI_ROOT": str(tmp_path / "ComfyUI")}
    exec(compile(block, "step2_consent_false", "exec"), g_false)  # noqa: S102
    assert g_false["CONSENT_CONFIRMED"] is False
    assert g_false["CONSENT_SOURCE"] == "not_submitted"
    assert not (tmp_path / "ComfyUI" / "outputs").exists()

    # 2) CONSENT_OBTAINED = True -> writes dated/UUID consent.md + consent.json.
    block_true = block.replace("CONSENT_OBTAINED = False", "CONSENT_OBTAINED = True", 1)
    block_true = block_true.replace(
        'CONSENT_OPERATOR = ""', 'CONSENT_OPERATOR = "Staff A"', 1
    )
    block_true = block_true.replace(
        'CONSENT_NOTE = ""', 'CONSENT_NOTE = "Written consent filed"', 1
    )
    g_true = {"os": os, "COMFYUI_ROOT": str(tmp_path / "ComfyUI")}
    exec(compile(block_true, "step2_consent_true", "exec"), g_true)  # noqa: S102
    assert g_true["CONSENT_CONFIRMED"] is True
    assert g_true["CONSENT_ID"]
    md_file = Path(g_true["CONSENT_RECORD_PATH"])
    assert md_file.is_file() and md_file.with_suffix(".json").is_file()
    assert "Staff A" in md_file.read_text(encoding="utf-8")
    rec = json.loads(md_file.with_suffix(".json").read_text(encoding="utf-8"))
    assert rec["confirmed"] is True and rec["note"] == "Written consent filed"

    # 3) Symlinked outputs folder fails closed.
    outside = tmp_path / "outside"
    outside.mkdir()
    comfy_link = tmp_path / "ComfyLinked"
    comfy_link.mkdir()
    (comfy_link / "outputs").symlink_to(outside)
    with pytest.raises(SystemExit, match="unlinked ComfyUI outputs"):
        exec(  # noqa: S102
            compile(block_true, "step2_consent_symlink", "exec"),
            {"os": os, "COMFYUI_ROOT": str(comfy_link)},
        )

    # 4) Step 9 forwards all LAB_CONSENT_* env vars cleanly.
    step9 = next(
        _cell_text(c)
        for c in nb["cells"]
        if c["cell_type"] == "code"
        and _cell_text(c).startswith("#@title 9) Launch the Gradio app")
    )
    head = step9.split("os.chdir(APP)")[0]
    for env_key in (
        "QWEN_SHARE",
        "QWEN_MODEL_DIR",
        "QWEN_OFFLOAD",
        "QWEN_LORA_GLOBS",
        "QWEN_LORA_MANIFEST",
        "GRADIO_SERVER_NAME",
        "GRADIO_SERVER_PORT",
        "PYTHONUNBUFFERED",
        "QWEN_EXTRA_VAES",
        "QWEN_MODEL_VARIANTS",
        "QWEN_OUTPUT_DIR",
        "LAB_PHOTO_DIR",
        "LAB_DATA_DIR",
        "LAB_DRIVE_MAX_GB",
        "LAB_SMALL_MODELS_DIR",
        "LAB_CONSENT_CONFIRMED",
        "LAB_CONSENT_ID",
        "LAB_CONSENT_TIMESTAMP",
        "LAB_CONSENT_OPERATOR",
        "LAB_CONSENT_NOTE",
        "LAB_CONSENT_SOURCE",
        "LAB_CONSENT_RECORD_PATH",
    ):
        monkeypatch.setenv(env_key, "")
    monkeypatch.delenv("QWEN_ACCESS", raising=False)
    g9 = {
        "OFFLOAD": True,
        "OFFLOAD_WHY": "test",
        "MODEL_DIR": "/m",
        "LORA_DIR": "/l",
        "MANIFEST": "/l/lora_manifest.json",
        "EXTRA_VAES": {},
        "DRIVE_MODELS_DIR": "/d/ComfyUI/colab-data/models",
        "COMFYUI_ROOT": "/d/ComfyUI",
        "CONSENT_CONFIRMED": g_true["CONSENT_CONFIRMED"],
        "CONSENT_ID": g_true["CONSENT_ID"],
        "CONSENT_TIMESTAMP": g_true["CONSENT_TIMESTAMP"],
        "CONSENT_OPERATOR_CLEAN": g_true["CONSENT_OPERATOR_CLEAN"],
        "CONSENT_NOTE_CLEAN": g_true["CONSENT_NOTE_CLEAN"],
        "CONSENT_SOURCE": g_true["CONSENT_SOURCE"],
        "CONSENT_RECORD_PATH": g_true["CONSENT_RECORD_PATH"],
    }
    exec(compile(head, "step9_consent_env", "exec"), g9)  # noqa: S102
    assert os.environ["LAB_CONSENT_CONFIRMED"] == "1"
    assert os.environ["LAB_CONSENT_ID"] == g_true["CONSENT_ID"]
    assert os.environ["LAB_CONSENT_OPERATOR"] == "Staff A"
    assert os.environ["LAB_CONSENT_SOURCE"] == "colab_step2_drive_mount"


def test_batch_orchestrator_isolates_every_output_with_sidecars(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(APP_DIR))
    sys.modules.pop("tabs.batch_photo_pipeline", None)
    bpp = importlib.import_module("tabs.batch_photo_pipeline")

    src = tmp_path / "portrait.png"
    Image.new("RGB", (600, 800), (180, 160, 150)).save(src)

    backends = {
        "detect_people": lambda img: [[100, 80, 500, 780]],
        "release_people": lambda: ["yolo26"],
        "detect_faces_age": lambda img: {
            "faces": [{"face": 1, "box": [200, 140, 200, 200], "age_years": 68.0}]
        },
        "release_faces_age": list,
        "detect_anatomy": lambda img, thr: [
            {"class": "BELLY_EXPOSED", "score": 0.9, "box": [200, 420, 380, 560]}
        ],
        "release_anatomy": list,
        "segment_subject": lambda img, box: Image.new("L", img.size, 255),
        "release_segment": lambda: ["sam3"],
        "free_vram": list,
        "generate_output": lambda base, recipe, **kw: Image.new(
            "RGB", recipe["aspect_size"], (90, 100, 110)
        ),
        "release_generator": list,
    }
    config = bpp.WorkflowConfig(
        consent_confirmed=True,
        consent_id="2027-01-01_180512_Fri_cafe1234",
        consent_timestamp="2027-01-01T18:05:12Z (Fri)",
        consent_source="colab_step2_drive_mount",
        consent_operator="Staff B",
        consent_note="Approved",
        outputs_requested=("passport_sg", "portrait_upper", "side_left"),
        generator_backend="dry_run",
    )
    orch = bpp.BatchPhotoOrchestrator(backends=backends)
    out_dir = tmp_path / "batch_out"
    res = orch.run_pass_1_triage_and_segment([src], config, out_dir)
    res = orch.run_pass_2_generate_outputs(
        res, config, approved_ids=[res.items[0].item_id]
    )

    outputs = res.items[0].outputs
    assert {"passport_sg", "attire_prepass", "portrait_upper", "side_left"} <= set(
        outputs
    )
    parent_dirs = set()
    for key, raw_path in outputs.items():
        p = Path(raw_path)
        assert p.is_file()
        assert p.parent not in parent_dirs, f"Expected isolated folder for {key}"
        parent_dirs.add(p.parent)
        assert FOLDER_RE.match(p.parent.name), p.parent.name
        md_p = p.with_suffix(".md")
        js_p = p.with_suffix(".json")
        assert md_p.is_file() and js_p.is_file()
        meta = json.loads(js_p.read_text(encoding="utf-8"))
        assert meta["consent"]["consent_id"] == "2027-01-01_180512_Fri_cafe1234"
        assert meta["consent"]["confirmed"] is True
        if key == "passport_sg":
            assert meta["generative_face_edit"] is False
        else:
            assert meta["generative_face_edit"] is True


def test_patient_workflow_ui_prefills_consent_and_uses_qwen_output_dir(
    monkeypatch, tmp_path
):
    created_checkboxes = []

    class _Comp:
        def __init__(self, *a, **k):
            self.args = a
            self.kwargs = k

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def click(self, *a, **k):
            return self

    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = type("StubError", (Exception,), {})
    for name in (
        "Row",
        "Column",
        "File",
        "Slider",
        "Dropdown",
        "CheckboxGroup",
        "Textbox",
        "Radio",
        "Dataframe",
        "Gallery",
        "Button",
        "State",
    ):
        setattr(gr_stub, name, _Comp)

    def _checkbox(*a, **k):
        c = _Comp(*a, **k)
        created_checkboxes.append(c)
        return c

    gr_stub.Checkbox = _checkbox
    gr_stub.update = lambda **k: k

    ui_stub = types.ModuleType("ui_style")
    ui_stub.tool_header = lambda *a, **k: _Comp(*a, **k)
    ui_stub.note = lambda *a, **k: _Comp(*a, **k)
    ui_stub.status = lambda *a, **k: _Comp(*a, **k)
    ui_stub.run_button = lambda *a, **k: _Comp(*a, **k)

    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    monkeypatch.setitem(sys.modules, "ui_style", ui_stub)
    monkeypatch.syspath_prepend(str(APP_DIR))
    sys.modules.pop("tabs.patient_workflow", None)
    sys.modules.pop("tabs.consent_output", None)

    co = importlib.import_module("tabs.consent_output")
    _clear_consent_env(monkeypatch, co.CONSENT_ENV_KEYS)
    pw = importlib.import_module("tabs.patient_workflow")

    # Default (unset): consent checkbox starts False.
    pw.build()
    consent_boxes = [
        c
        for c in created_checkboxes
        if "Patient consent" in str(c.kwargs.get("label", ""))
    ]
    assert consent_boxes[-1].kwargs["value"] is False

    # With Colab Step 2 consent set: checkbox starts True.
    monkeypatch.setenv(co.ENV_CONFIRMED, "1")
    monkeypatch.setenv(co.ENV_ID, "2027-01-01_180512_Fri_1234abcd")
    monkeypatch.setenv(co.ENV_SOURCE, "colab_step2_drive_mount")
    pw.build()
    consent_boxes = [
        c
        for c in created_checkboxes
        if "Patient consent" in str(c.kwargs.get("label", ""))
    ]
    assert consent_boxes[-1].kwargs["value"] is True

    # Unchecked still fails closed even when Colab env var is set.
    src = tmp_path / "photo.png"
    Image.new("RGB", (64, 64), (200, 180, 160)).save(src)
    with pytest.raises(gr_stub.Error, match="consent"):
        pw.patient_batch_pass(
            [str(src)],
            False,
            55,
            "isolate_elderly",
            True,
            0.3,
            ["passport_sg"],
            "",
            "dry_run",
            False,
        )

    # With QWEN_OUTPUT_DIR set, batch output lands inside QWEN_OUTPUT_DIR/batch_photo_prep/<dated_uuid>.
    sys.modules.pop("tabs.batch_photo_pipeline", None)
    bpp = importlib.import_module("tabs.batch_photo_pipeline")
    monkeypatch.setattr(
        bpp,
        "default_vision_lab_backends",
        lambda generator_backend="dry_run": {
            "detect_people": lambda img: [],
            "release_people": list,
            "detect_faces_age": lambda img: {"faces": []},
            "release_faces_age": list,
            "detect_anatomy": lambda img, thr: [],
            "release_anatomy": list,
            "segment_subject": lambda img, box: None,
            "release_segment": list,
            "free_vram": list,
            "generate_output": lambda base, recipe, **kw: base,
            "release_generator": list,
        },
    )
    out_root = tmp_path / "drive_outputs"
    monkeypatch.setenv("QWEN_OUTPUT_DIR", str(out_root))
    *_rest, state = pw.patient_batch_pass(
        [str(src)],
        True,
        55,
        "isolate_elderly",
        False,
        0.3,
        ["passport_sg"],
        "",
        "dry_run",
        False,
    )
    run_dir = Path(state["output_dir"]).resolve()
    assert run_dir.is_relative_to((out_root / "batch_photo_prep").resolve())
    assert state["config"]["consent_id"] == "2027-01-01_180512_Fri_1234abcd"
