"""A CPU runtime: a download-only run saves only the model files kept on Drive (the VAEs), checked by SHA-256, and the
GPU run after it skips them (the Drive ledger) and gets only the rest. These tests run the notebook's own step 8 text
with a fake hf CLI (no network, no Colab)."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import model_list as ml
import pytest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
NB = json.loads((ROOT / (ROOT / "LATEST_GRADIO_NOTEBOOK.txt").read_text().strip()).read_text())
STEP8, STEP9 = (next(c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                     for c in NB["cells"] if c["cell_type"] == "code"
                     and "".join(c["source"]).startswith(title)) for title in ("#@title 8)", "#@title 9)"))


def sib(path, data):
    return {"path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "_data": data}


def repo(name, paths):
    return [sib(p, f"{name}:{p}".encode()) for p in paths]


INDEX = b'{"_class_name": "QwenImage21Pipeline"}'
PARTS = ["scheduler/scheduler_config.json", "processor/processor_config.json", "transformer/config.json",
         "transformer/w-1.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]
HUB = {   # made-up repos: the standard model and an 8-step variant with its own VAE
    "owner/model": [sib("model_index.json", INDEX), *repo("std", PARTS + ["text_encoder/config.json",
                                                                        "text_encoder/model.safetensors"])],
    "owner/model-fast": [sib("model_index.json", INDEX), *repo("fast", PARTS + ["text_encoder/model.safetensors"])],
}
FAST = "Fast (8 steps)"
LIST = f"""https://huggingface.co/owner/model
[{FAST}]
https://huggingface.co/owner/model-fast/tree/main/transformer
https://huggingface.co/owner/model-fast/tree/main/vae
https://huggingface.co/owner/model-fast/tree/main/scheduler
https://huggingface.co/owner/model-fast/tree/main/processor
https://huggingface.co/owner/model-fast/blob/main/model_index.json
"""


@pytest.fixture
def colab(tmp_path, monkeypatch):
    """Step 8's inputs from steps 1-7, with Drive and the Colab disk as folders and hf replaced by HUB."""
    fetched = []

    def hf_download(f, _hf=None):
        fetched.append(f["local_path"])
        os.makedirs(os.path.dirname(f["local_path"]), exist_ok=True)
        data = next(s["_data"] for s in HUB[f["repo"]] if s["path"] == f["path"])
        Path(f["local_path"]).write_bytes(data)

    monkeypatch.setattr(ml, "hf_list", lambda r, _hf=None: [{k: v for k, v in s.items() if k != "_data"} for s in HUB[r]])
    monkeypatch.setattr(ml, "hf_download", hf_download)
    monkeypatch.setattr(ml, "hf_version", lambda _hf=None: "9.9.9")
    app = tmp_path / "app"
    app.mkdir()
    (app / "tools").mkdir()
    (app / "tools" / "convert_comfy_vae.py").write_text("# the converter (not run: the list has no single-file VAE)\n")
    drive, local = tmp_path / "drive", tmp_path / "local"

    def run(download_only, **settings):
        fetched.clear()
        src = STEP8
        for name, value in settings.items():
            old = next(line for line in src.splitlines() if line.startswith(f"{name} = "))
            src = src.replace(old, f"{name} = {value!r}")
        g = {"NOTEBOOK_VERIFIED": True, "ml": ml, "os": os, "json": json, "TARGETS": ml.read_sections(LIST)[0],
                 "VARIANTS": ml.read_sections(LIST)[1], "DRIVE_MODELS_DIR": str(drive),
                 "LOCAL_MODELS_DIR": str(local), "DRIVE_COMPONENTS": ("vae",), "MAX_GB": 80, "ALLOW_BIG": False,
                 "drive_room": lambda need: (True, f"Drive: room for {need} B"), "DOWNLOAD_ONLY": download_only,
                 "APP": str(app), "UV_APP": ["false"], "HF_CLI": ["hf"],
                 "shutil": SimpleNamespace(disk_usage=lambda _p: SimpleNamespace(free=10**12))}
        exec(compile(src, "step 8", "exec"), g)  # noqa: S102 -- the notebook's own text
        return g, list(fetched)

    run.drive, run.local = drive, local
    return run


VAES = {"model/vae/config.json", "model/vae/diffusion_pytorch_model.safetensors",
        "model-fast/vae/config.json", "model-fast/vae/diffusion_pytorch_model.safetensors"}


def under(root, paths):
    return {os.path.relpath(p, root) for p in paths}


def test_a_download_only_run_saves_only_the_vaes_each_in_its_models_folder_on_drive(colab, capsys):
    g, fetched = colab(download_only=True)
    assert under(colab.drive, fetched) == VAES
    assert not colab.local.exists() or not any(p.is_file() for p in colab.local.rglob("*") if "_logs" not in p.parts)
    ledger = json.loads((colab.drive / "_logs" / "verified.json").read_text())
    assert len(ledger) == 4 and all(e["sha256"] for e in ledger.values())   # each checked against HF's SHA-256
    assert g["MODEL_VARIANTS"] == {} and g["EXTRA_VAES"] == {} and "MODEL_DIR" not in g   # no pipeline folder
    out = capsys.readouterr().out
    assert "Download-only run: the 4 file(s) kept on your Drive. Not the 12 file(s) for the Colab disk" in out
    assert "Download-only run done" in out


def test_the_gpu_run_after_it_skips_the_vaes_and_gets_only_the_rest(colab, capsys):
    colab(download_only=True)
    capsys.readouterr()
    g, fetched = colab(download_only=False)
    assert not under(colab.drive, fetched) & VAES   # verified on Drive before: not downloaded again
    assert len(fetched) == 12 and all(p.startswith(str(colab.local)) for p in fetched)
    assert "16 files: 4 already verified (skipped, nothing downloaded or hashed), 12 verified now (12 downloaded), 0 failed" \
        in capsys.readouterr().out
    # each pipeline links the VAE of its own model
    assert os.readlink(colab.local / "pipeline" / "vae") == str(colab.drive / "model" / "vae")
    fast = Path(g["MODEL_VARIANTS"][FAST])
    assert os.readlink(fast / "vae") == str(colab.drive / "model-fast" / "vae")
    assert os.readlink(fast / "text_encoder") == str(colab.local / "model" / "text_encoder")
    assert g["EXTRA_VAES"] == {f"{FAST} VAE": str(colab.drive / "model-fast" / "vae")}


def test_a_second_download_only_run_downloads_nothing(colab, capsys):
    colab(download_only=True)
    capsys.readouterr()
    _g, fetched = colab(download_only=True)
    assert fetched == []
    assert "4 files: 4 already verified (skipped, nothing downloaded or hashed), 0 verified now (0 downloaded), 0 failed" in \
        capsys.readouterr().out


def test_full_download_gets_the_colab_disk_files_on_a_download_only_run_too(colab):
    _g, fetched = colab(download_only=True, FULL_DOWNLOAD=True)
    assert len(fetched) == 16 and under(colab.drive, [p for p in fetched if p.startswith(str(colab.drive))]) == VAES


@pytest.mark.parametrize(("gpu", "hint"), [(None, "A100 GPU"), ({"name": "A100"}, "DOWNLOAD_ONLY = 'auto'")])
def test_step_9_stops_a_download_only_run_before_it_needs_the_pipeline(gpu, hint):
    # Only what steps 0-8 define on a download-only run: no MODEL_DIR, no LORA_DIR, no UV_APP (live run 2026-12-20: a
    # NameError for MODEL_DIR, because the stop came after the app's settings)
    g = {"NOTEBOOK_VERIFIED": True, "DOWNLOAD_ONLY": True, "GPU_INFO": gpu}
    with pytest.raises(SystemExit, match="Download-only run \\(step 1\\): the app is not started") as stop:
        exec(compile(STEP9, "step 9", "exec"), g)  # noqa: S102 -- the notebook's own text
    assert hint in str(stop.value)
