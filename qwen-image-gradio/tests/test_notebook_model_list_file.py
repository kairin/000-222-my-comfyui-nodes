"""Step 7: every download URL comes from the list file on Drive (MyDrive/ComfyUI/colab-data/models/model_urls.txt); the notebook
and the app name no model, so a model that is taken down later is not named in them. A [name] section in the list is a
model variant. These tests run the notebook's own step 7 text with a folder as Drive (made-up repo names)."""
import json
import re
from pathlib import Path

import model_list as ml
import pytest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
NB = json.loads((ROOT / (ROOT / "LATEST_GRADIO_NOTEBOOK.txt").read_text().strip()).read_text())
CELLS = [c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in NB["cells"]]
STEP7 = next(s for s in CELLS if s.startswith("#@title 7)"))
LIST = """# my models
https://huggingface.co/owner/model
[Fast (8 steps)]
https://huggingface.co/owner/model-fast/tree/main/transformer
https://huggingface.co/owner/model-fast/tree/main/vae
https://huggingface.co/owner/model-fast/blob/main/model_index.json
"""


@pytest.fixture
def step7(tmp_path):
    drive = tmp_path / "models"
    line = next(x for x in STEP7.splitlines() if x.startswith("DRIVE_MODELS_DIR = "))
    src = STEP7.replace(line, f"DRIVE_MODELS_DIR = {str(drive)!r}")

    def run(text=None):
        if text is not None:
            drive.mkdir(parents=True, exist_ok=True)
            (drive / "model_urls.txt").write_text(text)
        g = {"NOTEBOOK_VERIFIED": True, "APP": str(APP)}
        exec(compile(src, "step 7", "exec"), g)  # noqa: S102 -- the notebook's own text
        return g

    run.list_file = drive / "model_urls.txt"
    return run


def test_the_notebook_and_the_app_code_name_no_model():
    # (this test names no model either: it allows only the OWNER/REPO placeholder and a generic LoRA glob)
    for text in [*CELLS, (APP / "model_list.py").read_text(), (APP / "qwen_lora.py").read_text()]:
        urls = re.findall(r"huggingface\.co/([\w.-]+/[\w.-]+)", text)
        assert set(urls) <= {"OWNER/REPO"}, urls
    import qwen_lora
    assert qwen_lora.DEFAULT_PATTERNS == ["~/Apps/*[Ll][Oo][Rr][Aa]*/**/*.safetensors"]


def test_a_missing_list_is_made_with_instructions_only_and_the_step_stops(step7, capsys):
    with pytest.raises(SystemExit, match="The list has no URL for the standard model"):
        step7()
    assert step7.list_file.read_text() == ml.DEFAULT_LIST
    assert "created the list file (instructions only, no URL yet)" in capsys.readouterr().out


def test_the_list_gives_the_standard_model_and_its_variants(step7, capsys):
    g = step7(LIST)
    assert [t["url"] for t in g["TARGETS"]] == ["https://huggingface.co/owner/model"]
    assert [t["path"] for t in g["VARIANTS"]["Fast (8 steps)"]] == ["transformer", "vae", "model_index.json"]
    assert step7.list_file.read_text() == LIST                       # the notebook never writes to an existing list
    out = capsys.readouterr().out
    assert "1 URL(s) for the standard model" in out and "variant [Fast (8 steps)]" in out


def test_a_variant_with_every_line_commented_is_off(step7):
    off = "".join(("# " + x if x.startswith(("[", "https://huggingface.co/owner/model-fast")) else x)
                  for x in LIST.splitlines(keepends=True))
    assert step7(off)["VARIANTS"] == {}
