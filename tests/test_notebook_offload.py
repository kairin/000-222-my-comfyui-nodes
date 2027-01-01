"""OFFLOAD in the Gradio notebook: a step 1 setting (True by default) that step 9 uses.

A live Colab L4 run (22.5 GiB) found the old way failing: step 9 had `OFFLOAD = False` written in its code, a "Run all"
queued step 9 before it could be edited, and the app ran out of GPU memory on the first Generate. Now step 1, which
measures the GPU, decides, and step 9 only reads the decision. A live Colab A100 40 GB run then showed the whole model
too big for 40 GB: both images ran out of GPU memory at the VAE decode (39.2 GiB in use). So offload is now the
default, and 'auto' offloads under 48 GiB. These tests run the notebook's own cell text.
"""

import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
END = "# --- end tool check ---"
GRADIO = json.loads((ROOT / (ROOT / "LATEST_GRADIO_NOTEBOOK.txt").read_text().strip()).read_text())


def text(c: dict) -> str:
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def cell(start: str) -> str:
    hits = [text(c) for c in GRADIO["cells"] if text(c).startswith(start)]
    assert len(hits) == 1, start
    return hits[0]


STEP1, STEP9 = cell("#@title 1) Check the tools and the GPU"), cell("#@title 9) Launch the Gradio app")
A100 = {"name": "NVIDIA A100-SXM4-40GB", "memory_gib": 40.0}


def step1_head(**settings) -> dict:
    """Step 1's own settings (the lines before the tool check), with some replaced as a user would edit them."""
    head = STEP1.split("# --- tool check")[0]
    for name, value in settings.items():
        line = re.search(rf"^{name} = .*$", head, re.MULTILINE)
        assert line, name
        head = head.replace(line.group(0), f"{name} = {value!r}")
    g: dict = {}
    exec(compile(head, "step 1 settings", "exec"), g)  # noqa: S102 -- the notebook's own text
    return g


def step1_decides(gpu, **settings) -> dict:
    """Step 1 after the tool check, with GPU_INFO as the tool check returns it."""
    g = step1_head(**settings)
    g["GPU_INFO"] = gpu
    exec(compile(STEP1.split(END)[1], "step 1 end", "exec"), g)  # noqa: S102
    return g


def test_offload_is_the_default_at_the_start_of_step_1(capsys):
    assert step1_head()["OFFLOAD"] is True
    assert "\nOFFLOAD = True  " in STEP1.split("# --- tool check")[0]
    for gpu in (A100, {"name": "NVIDIA L4", "memory_gib": 22.5}, {"name": "NVIDIA H100 80GB HBM3", "memory_gib": 79.6}):
        g = step1_decides(gpu)
        assert g["OFFLOAD"] is True and g["OFFLOAD_WHY"] == "the default in step 1"
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.parametrize(("gpu", "offload", "why"), [
    ({"name": "NVIDIA L4", "memory_gib": 22.5}, True, "auto: GPU memory 22.5 GiB"),
    (A100, True, "auto: GPU memory 40.0 GiB"),          # a live A100 40 GB run ran out of GPU memory without it
    ({"name": "NVIDIA A100-SXM4-80GB", "memory_gib": 79.2}, False, "auto: GPU memory 79.2 GiB"),
    ({"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "memory_gib": 95.6}, False, "auto: GPU memory 95.6 GiB"),
    ({"name": "NVIDIA H100 80GB HBM3", "memory_gib": 79.6}, False, "auto: GPU memory 79.6 GiB"),
    ({"name": "NVIDIA GB10", "memory_gib": None}, False, "auto: GPU memory not reported"),
    (None, False, "auto: no GPU"),
])
def test_auto_follows_the_gpu_memory(gpu, offload, why, capsys):
    g = step1_decides(gpu, OFFLOAD="auto")
    assert g["OFFLOAD"] is offload and g["OFFLOAD_WHY"] == why
    out = capsys.readouterr().out
    assert f"OFFLOAD = {offload} ({why})" in out and "WARNING" not in out


def test_set_by_hand_wins_over_auto(capsys):
    assert step1_decides(A100, OFFLOAD=True)["OFFLOAD"] is True
    g = step1_decides({"name": "NVIDIA L4", "memory_gib": 22.5}, OFFLOAD=False)
    assert g["OFFLOAD"] is False and g["OFFLOAD_WHY"] == "set by hand in step 1"
    assert "WARNING: OFFLOAD = False on a 22.5 GiB GPU: the app will run out of GPU memory" in capsys.readouterr().out
    step1_decides(A100, OFFLOAD=False)
    assert "WARNING: OFFLOAD = False on a 40.0 GiB GPU" in capsys.readouterr().out


def test_a_gpu_too_small_even_with_offload_is_named(capsys):
    assert step1_decides({"name": "Tesla T4", "memory_gib": 15.0})["OFFLOAD"] is True
    assert "WARNING: 15.0 GiB is too small even with OFFLOAD" in capsys.readouterr().out


@pytest.mark.parametrize(("gpu", "setting", "download_only", "says"), [
    (None, "auto", True, "No GPU (a CPU runtime), so this is a download-only run: go on with steps 2-8."),
    (A100, "auto", False, None),
    (A100, True, True, "DOWNLOAD_ONLY = True: a download-only run: go on with steps 2-8."),
    (None, True, True, "No GPU (a CPU runtime), so this is a download-only run"),
])
def test_no_gpu_makes_a_download_only_run_instead_of_a_stop(gpu, setting, download_only, says, capsys):
    g = step1_decides(gpu, DOWNLOAD_ONLY=setting)
    assert g["DOWNLOAD_ONLY"] is download_only
    out = capsys.readouterr().out
    if says:
        assert says in out and "the model files that are kept on your Drive (the VAEs)" in out
        assert "not used: step 9 does not start the app on a download-only run" in out
    else:
        assert "download-only" not in out


def test_a_wrong_value_stops_step_1():
    with pytest.raises(SystemExit, match=r"OFFLOAD \(step 1\) must be 'auto', True or False, not 'yes'"):
        step1_decides(A100, OFFLOAD="yes")


ENV = ("QWEN_SHARE", "QWEN_MODEL_DIR", "QWEN_OFFLOAD", "QWEN_LORA_GLOBS", "QWEN_LORA_MANIFEST", "GRADIO_SERVER_NAME",
       "GRADIO_SERVER_PORT", "PYTHONUNBUFFERED", "QWEN_EXTRA_VAES", "QWEN_MODEL_VARIANTS", "QWEN_OUTPUT_DIR",
       "LAB_PHOTO_DIR", "LAB_DATA_DIR", "LAB_DRIVE_MAX_GB", "LAB_SMALL_MODELS_DIR",
       "LAB_CONSENT_CONFIRMED", "LAB_CONSENT_ID", "LAB_CONSENT_TIMESTAMP", "LAB_CONSENT_OPERATOR",
       "LAB_CONSENT_NOTE", "LAB_CONSENT_SOURCE", "LAB_CONSENT_RECORD_PATH")


@pytest.mark.parametrize("offload", [True, False])
def test_step_9_passes_step_1s_decision_to_the_app(offload, monkeypatch, capsys):
    for name in ENV:                 # restored after the test: step 9 writes them into os.environ
        monkeypatch.setenv(name, "")
    monkeypatch.delenv("QWEN_ACCESS", raising=False)
    head = STEP9.split("os.chdir(APP)")[0]
    g = {"OFFLOAD": offload, "OFFLOAD_WHY": "auto: GPU memory 22.5 GiB", "MODEL_DIR": "/m", "LORA_DIR": "/l",
         "MANIFEST": "/l/lora_manifest.json", "EXTRA_VAES": {}, "DRIVE_MODELS_DIR": "/d/ComfyUI/colab-data/models", "COMFYUI_ROOT": "/d/ComfyUI"}
    exec(compile(head, "step 9 start", "exec"), g)  # noqa: S102
    assert os.environ["QWEN_OFFLOAD"] == ("1" if offload else "0")
    assert os.environ["QWEN_OUTPUT_DIR"] == "/d/ComfyUI/outputs"
    assert os.environ["LAB_PHOTO_DIR"] == "/d/ComfyUI/Photos"
    assert os.environ["LAB_DATA_DIR"] == "/d/ComfyUI/lab-data"
    assert os.environ["LAB_SMALL_MODELS_DIR"] == "/d/ComfyUI/colab-data/models/lab-models"
    assert f"OFFLOAD = {offload} (from step 1: auto: GPU memory 22.5 GiB)" in capsys.readouterr().out


def test_step_9_has_no_offload_value_of_its_own():
    assert not re.search(r"^OFFLOAD = (True|False)\b", STEP9, re.MULTILINE)
    assert "OFFLOAD = globals().get('OFFLOAD') is True" in STEP9


def test_the_texts_point_to_step_1():
    md = [text(c) for c in GRADIO["cells"] if c["cell_type"] == "markdown"]
    assert "in step 9" not in md[0].split("**Runtime:**")[1].split("\n")[0]
    assert any(m.startswith("## 1) ") and "`OFFLOAD = True` (the default)" in m for m in md)
    assert any(m.startswith("## 9) ") and "`OFFLOAD` comes from step 1" in m and "MyDrive/ComfyUI/outputs/" in m for m in md)
    assert "`outputs/`" in md[0].split("**Drive writes:**")[1].split("\n")[0]
