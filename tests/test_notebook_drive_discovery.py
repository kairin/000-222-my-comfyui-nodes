"""Generic Drive folder defaults and clean folder/subfolder discovery in both released notebooks."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "qwen-image-gradio"


def load_nb(pointer):
    name = (ROOT / pointer).read_text().strip()
    return json.loads((ROOT / name).read_text())


GRADIO = load_nb("LATEST_GRADIO_NOTEBOOK.txt")
DOWNLOADER = load_nb("LATEST_NOTEBOOK.txt")
NOTEBOOKS = {"gradio": GRADIO, "downloader": DOWNLOADER}
START = "# --- Drive folder discovery (same rules in both notebooks) ---"


def text(cell):
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def discovery_block(nb):
    cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and START in text(c))
    s = text(cell)
    i = s.index(START)
    j = s.index("\nLORA_DIR = ", i)
    return s[i:j] + "\n"


def discovery_ns(nb, drive_root):
    g = {"os": os, "DRIVE_ROOT": str(drive_root)}
    exec(discovery_block(nb), g)  # noqa: S102 -- run the notebook's own discovery code
    return g


def test_notebooks_name_no_personal_drive_folders():
    for nb in NOTEBOOKS.values():
        raw = json.dumps(nb)
        assert "qwen-loras" not in raw and "qwen-models" not in raw
        assert "MyDrive/colab-data" in raw


def test_discovery_code_is_identical_in_both_notebooks():
    assert discovery_block(GRADIO) == discovery_block(DOWNLOADER)


@pytest.mark.parametrize("which", ["gradio", "downloader"])
def test_defaults_to_generic_subfolders(tmp_path, which):
    root = tmp_path / "MyDrive" / "colab-data"
    g = discovery_ns(NOTEBOOKS[which], root)
    lora = g["discover_drive_dir"]("loras", ("lora_urls.txt", "lora_manifest.json"))
    models = g["discover_drive_dir"]("models", ("model_urls.txt", "vae"))
    assert lora == str(root / "loras") and os.path.isdir(lora)
    assert models == str(root / "models") and os.path.isdir(models)


@pytest.mark.parametrize("which", ["gradio", "downloader"])
def test_finds_marker_subfolder_and_ignores_hidden_and_logs(tmp_path, which):
    root = tmp_path / "colab-data"
    chosen = root / "my-lora-collection"
    chosen.mkdir(parents=True)
    (chosen / "lora_urls.txt").write_text("# list\n")
    for ignored in (".hidden", ".cache", "_logs"):
        d = root / ignored
        d.mkdir(parents=True)
        (d / "lora_urls.txt").write_text("# decoy\n")
    g = discovery_ns(NOTEBOOKS[which], root)
    assert g["drive_subdirs"](str(root)) == [str(chosen)]
    assert g["discover_drive_dir"]("loras", ("lora_urls.txt", "lora_manifest.json")) == str(chosen)
    assert not (root / "loras").exists()


def test_default_folder_with_marker_wins_over_other_matches(tmp_path):
    root = tmp_path / "colab-data"
    default = root / "models"
    other = root / "my-models"
    default.mkdir(parents=True)
    other.mkdir(parents=True)
    (default / "model_urls.txt").write_text("# default\n")
    (other / "model_urls.txt").write_text("# other\n")
    g = discovery_ns(GRADIO, root)
    assert g["discover_drive_dir"]("models", ("model_urls.txt", "vae")) == str(default)


def test_gradio_step3_skips_safetensors_in_dot_folders(tmp_path):
    lora_dir = tmp_path / "loras"
    (lora_dir / "repo").mkdir(parents=True)
    (lora_dir / ".cache").mkdir()
    (lora_dir / "repo" / "ok.safetensors").write_bytes(b"x")
    (lora_dir / ".cache" / "cached.safetensors").write_bytes(b"x")
    (lora_dir / ".hidden.safetensors").write_bytes(b"x")
    step3 = text(next(c for c in GRADIO["cells"] if c["cell_type"] == "code" and text(c).startswith("#@title 3)")))
    g = {"LORA_DIR": str(lora_dir)}
    exec(compile(step3, "step 3", "exec"), g)  # noqa: S102
    assert g["files"] == [str(lora_dir / "repo" / "ok.safetensors")]


def test_app_qwen_lora_glob_skips_dot_cache(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")  # noqa: F841
    pytest.importorskip("safetensors")
    monkeypatch.delenv("QWEN_LORA_MANIFEST", raising=False)
    spec = importlib.util.spec_from_file_location("qwen_lora_test_mod", APP / "qwen_lora.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    root = tmp_path / ".my-loras"
    (root / "repo").mkdir(parents=True)
    (root / ".cache").mkdir()
    (root / "repo" / "a.safetensors").write_bytes(b"x")
    (root / ".cache" / "b.safetensors").write_bytes(b"x")
    found = mod.discover(patterns=[str(root / "**/*.safetensors")])
    assert [i.path for i in found.values()] == [str(root / "repo" / "a.safetensors")]
