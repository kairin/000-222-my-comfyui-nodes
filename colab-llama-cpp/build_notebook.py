"""Embed the Colab launcher source in its runnable notebook."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_SOURCE = (ROOT / "llama_colab.py").read_text(encoding="utf-8")
OUTPUT = ROOT / "llama-cpp-colab.ipynb"
CODE_CELL_INDEX = 0


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code(source: str) -> dict:
    global CODE_CELL_INDEX
    CODE_CELL_INDEX += 1
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"id": f"llama-colab-{CODE_CELL_INDEX}"},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


setup = f"""# Colab GPU setup. No Drive mount and no model files are written to Drive.
from pathlib import Path
import os, secrets, shutil, subprocess, sys

def run(argv, **kwargs):
    print("$", " ".join(map(str, argv)), flush=True)
    subprocess.run(list(map(str, argv)), check=True, **kwargs)

if not shutil.which("nvidia-smi") or not shutil.which("nvcc"):
    raise RuntimeError("Select a Colab GPU runtime first; this launcher builds llama.cpp with CUDA.")
run(["nvidia-smi"])

uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
if not Path(uv).is_file():
    run(["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    uv = str(Path.home() / ".local" / "bin" / "uv")

env_dir = Path("/content/llama-colab-env")
env_python = env_dir / "bin" / "python"
if not env_python.exists():
    run([uv, "venv", env_dir, "--python", sys.executable])
run([uv, "pip", "install", "--python", env_python, "gradio>=5,<6", "huggingface_hub", "requests"])

# Install the official HF CLI. It uses the Colab-secret token set below; no token is written to Drive.
run(["bash", "-lc", "curl -LsSf https://hf.co/cli/install.sh | bash -s"])
hf = Path.home() / ".local" / "bin" / "hf"
if not hf.is_file():
    raise RuntimeError("The Hugging Face CLI installer completed without creating ~/.local/bin/hf.")
run([hf, "version"])
subprocess.run([str(hf), "download", "--help"], check=True, capture_output=True, text=True)

# Build the upstream llama.cpp server once in this runtime. The build uses CUDA and the selected Colab GPU.
llama_repo = Path("/content/llama.cpp")
if (llama_repo / ".git").exists():
    current = subprocess.check_output(["git", "-C", llama_repo, "describe", "--tags", "--exact-match"], text=True).strip()
    if current != "v1.3.0":
        shutil.rmtree(llama_repo)
if not (llama_repo / ".git").exists():
    run(["git", "clone", "--depth", "1", "--branch", "v1.3.0", "https://github.com/ggml-org/llama.cpp", llama_repo])
server = llama_repo / "build" / "bin" / "llama-server"
if not server.is_file():
    run(["cmake", "-S", llama_repo, "-B", llama_repo / "build", "-DGGML_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release"])
    run(["cmake", "--build", llama_repo / "build", "--target", "llama-server", "--config", "Release", "--parallel", "2"])
run([server, "--version"])

APP_SOURCE = {json.dumps(APP_SOURCE, ensure_ascii=False)}
app_path = Path("/content/llama_colab.py")
app_path.write_text(APP_SOURCE, encoding="utf-8")
os.environ["LLAMA_SERVER"] = str(server)
os.environ["LLAMA_MODEL_ROOT"] = "/content/llama-gguf"

try:
    from google.colab import userdata
    token = userdata.get("HF_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
        print("HF_TOKEN Colab secret found; its value is hidden.")
    else:
        print("HF_TOKEN secret is empty; public Hugging Face repositories can still be used.")
    password = userdata.get("LLAMA_APP_PASSWORD") or userdata.get("QWEN_APP_PASSWORD")
except Exception:
    password = None
if not password:
    password = secrets.token_urlsafe(16)
    print("Temporary Gradio login: username colab, password", password)
else:
    print("Using LLAMA_APP_PASSWORD or QWEN_APP_PASSWORD Colab secret for the Gradio login.")
os.environ["LLAMA_UI_PASSWORD"] = password
print("Setup complete. Model files will stay in /content/llama-gguf for this runtime only.")
"""

launch = """# Keep this cell running while the Gradio link is in use.
import subprocess, sys, os
subprocess.run(["/content/llama-colab-env/bin/python", "/content/llama_colab.py"], env=os.environ.copy(), check=True)
"""

notebook = {
    "cells": [
        markdown(
            """# llama.cpp on Google Colab

Select a **GPU runtime** (L4, A100, H100, or another CUDA GPU), then run the setup cell and launch cell. The setup builds upstream `llama-server` with CUDA and installs the Hugging Face CLI.

The Gradio page accepts a Hugging Face model, folder, or GGUF file URL. It lists the repository's `.gguf` files, downloads the selected file into `/content/llama-gguf`, starts llama.cpp with GPU offload, and provides a prompt editor/chat test. It reuses a complete download already in the current VM. A fresh Colab runtime downloads it again. **No model files are synced to Google Drive.**

Private or gated models need an `HF_TOKEN` Colab secret with access to the repository. Store `LLAMA_APP_PASSWORD` (or the existing `QWEN_APP_PASSWORD`) as a Colab secret to choose the Gradio password; otherwise setup prints a random temporary password. Keep the notebook output private.

llama.cpp requires **GGUF** weights. A repository containing only `.safetensors` files will be rejected. Larger models need enough Colab disk, system RAM, and GPU memory; lower the GPU-layer slider if needed.
"""
        ),
        code(setup),
        code(launch),
    ],
    "metadata": {
        "colab": {"name": "llama.cpp on Colab.ipynb", "provenance": []},
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUTPUT.write_text(
    json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(f"Wrote {OUTPUT}")
