"""Where the app saves each image and its .json record: QWEN_OUTPUT_DIR (the notebook's step 9 sets it to
MyDrive/colab-data/models/outputs, so the images are kept after the Colab runtime is deleted), else outputs/ next to app.py.
A live Colab run had no copy anywhere but the runtime's own disk."""
import importlib.util
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app.py"


def load_app(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("QWEN_OUTPUT_DIR", raising=False)
    else:
        monkeypatch.setenv("QWEN_OUTPUT_DIR", value)
    spec = importlib.util.spec_from_file_location("app_output_dir_copy", APP)   # a separate copy: `import app` is untouched
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_qwen_output_dir_sets_the_folder_and_makes_it(monkeypatch, tmp_path):
    out = tmp_path / "drive" / "colab-data" / "models" / "outputs"          # parents do not exist yet
    assert load_app(monkeypatch, str(out)).OUT_DIR == out and out.is_dir()


def test_without_it_the_images_go_next_to_the_app(monkeypatch):
    assert load_app(monkeypatch, None).OUT_DIR == APP.parent / "outputs"
    assert load_app(monkeypatch, "").OUT_DIR == APP.parent / "outputs"
