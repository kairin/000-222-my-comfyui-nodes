"""Embed the Colab launcher source in its runnable notebook."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_SOURCE = (ROOT / "llama_colab.py").read_text(encoding="utf-8")
PROMPT_PRESETS_JSON = (ROOT / "prompt_presets.json").read_text(encoding="utf-8")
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


setup = f"""# Mount Drive for image prompts. Keep model weights on the Colab VM.
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

from google.colab import drive, userdata


def run(argv, **kwargs):
    print("$", " ".join(map(str, argv)), flush=True)
    subprocess.run(list(map(str, argv)), check=True, **kwargs)


if not shutil.which("nvidia-smi") or not shutil.which("nvcc"):
    raise RuntimeError(
        "Select a Colab GPU runtime first; this launcher builds llama.cpp with CUDA."
    )
run(["nvidia-smi"])

# Match Vision Lab's Drive mount and qwen-models output location.
if not os.path.isdir("/content/drive/MyDrive"):
    drive.mount("/content/drive")
if not os.path.isdir("/content/drive/MyDrive"):
    raise RuntimeError(
        "Mount Google Drive to continue; prompt outputs are saved there."
    )
DRIVE_ROOT = "/content/drive/MyDrive/colab-data"


def library(folder, marker):
    for base in (DRIVE_ROOT, "/content/drive/MyDrive"):
        candidate = os.path.join(base, folder)
        if os.path.isfile(os.path.join(candidate, marker)):
            return candidate
    return os.path.join(DRIVE_ROOT, folder)


DRIVE_MODELS_DIR = library("qwen-models", "model_urls.txt")
QWEN_OUTPUT_DIR = os.path.join(DRIVE_MODELS_DIR, "outputs")
Path(QWEN_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
os.environ["QWEN_OUTPUT_DIR"] = QWEN_OUTPUT_DIR
prompt_presets_path = Path("/content/llama_prompt_presets.json")
prompt_presets_path.write_text(
    {PROMPT_PRESETS_JSON!r},
    encoding="utf-8",
)
os.environ["LLAMA_PROMPT_PRESETS"] = str(prompt_presets_path)
print("Prompt outputs and input images will be saved to", QWEN_OUTPUT_DIR)

uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
if not Path(uv).is_file():
    run(["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    uv = str(Path.home() / ".local" / "bin" / "uv")

env_dir = Path("/content/llama-colab-env")
env_python = env_dir / "bin" / "python"
if not env_python.exists():
    run([uv, "venv", env_dir, "--python", sys.executable])
run(
    [
        uv,
        "pip",
        "install",
        "--python",
        env_python,
        "gradio>=5,<6",
        "huggingface_hub",
        "requests",
        "pillow",
    ]
)

# Install the official HF CLI. It uses the Colab-secret token set below; no token is written to Drive.
run(["bash", "-lc", "curl -LsSf https://hf.co/cli/install.sh | bash -s"])
hf = Path.home() / ".local" / "bin" / "hf"
if not hf.is_file():
    raise RuntimeError(
        "The Hugging Face CLI installer completed without creating ~/.local/bin/hf."
    )
run([hf, "version"])
subprocess.run(
    [str(hf), "download", "--help"], check=True, capture_output=True, text=True
)

# Build the upstream llama.cpp server once in this runtime. The build uses CUDA and the selected Colab GPU.
llama_repo = Path("/content/llama.cpp")
if (llama_repo / ".git").exists():
    current = subprocess.check_output(
        ["git", "-C", llama_repo, "describe", "--tags", "--exact-match"], text=True
    ).strip()
    if current != "v1.3.0":
        shutil.rmtree(llama_repo)
if not (llama_repo / ".git").exists():
    run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            "v1.3.0",
            "https://github.com/ggml-org/llama.cpp",
            llama_repo,
        ]
    )
server = llama_repo / "build" / "bin" / "llama-server"
if not server.is_file():
    run(
        [
            "cmake",
            "-S",
            llama_repo,
            "-B",
            llama_repo / "build",
            "-DGGML_CUDA=ON",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
    )
    run(
        [
            "cmake",
            "--build",
            llama_repo / "build",
            "--target",
            "llama-server",
            "--config",
            "Release",
            "--parallel",
            "2",
        ]
    )
run([server, "--version"])

APP_SOURCE = {APP_SOURCE!r}
app_path = Path("/content/llama_colab.py")
app_path.write_text(APP_SOURCE, encoding="utf-8")
os.environ["LLAMA_SERVER"] = str(server)
os.environ["LLAMA_MODEL_ROOT"] = "/content/llama-gguf"


def optional_secret(name):
    try:
        return userdata.get(name)
    except (
        userdata.SecretNotFoundError,
        userdata.NotebookAccessError,
        userdata.TimeoutException,
    ):
        return None


token = optional_secret("HF_TOKEN")
if token:
    os.environ["HF_TOKEN"] = token
    print("HF_TOKEN Colab secret found. Its value is hidden.")
else:
    print(
        "HF_TOKEN is unavailable. Public Hugging Face repositories can still be used."
    )
password = optional_secret("LLAMA_APP_PASSWORD") or optional_secret("QWEN_APP_PASSWORD")
if not password:
    password = secrets.token_urlsafe(16)
    print("Temporary Gradio login: username colab, password", password)
else:
    print(
        "Using LLAMA_APP_PASSWORD or QWEN_APP_PASSWORD Colab secret for the Gradio login."
    )
os.environ["LLAMA_UI_PASSWORD"] = password
print(
    "Setup complete. Model files will stay in /content/llama-gguf for this runtime only."
)"""

launch = """# Keep this cell running while the Gradio link is in use.
import os
import subprocess

subprocess.run(
    ["/content/llama-colab-env/bin/python", "/content/llama_colab.py"],
    env=os.environ.copy(),
    check=True,
)"""

notebook = {
    "cells": [
        markdown(
            """# llama.cpp on Google Colab

Select a **GPU runtime** (L4, A100, H100, or another CUDA GPU), then run the setup cell and launch cell. The setup builds upstream `llama-server` with CUDA and installs the Hugging Face CLI.

Setup mounts Google Drive using the same `qwen-models` output location as Vision Lab: `MyDrive/colab-data/qwen-models/outputs` (or the existing folder discovered by its `model_urls.txt` marker). Input images, generated prompts, and metadata are automatically saved there in dated per-image folders. Model weights stay on the Colab VM.

The Gradio page accepts a Hugging Face model repository or folder URL. It lists model GGUFs and matching `mmproj` vision projectors, downloads the selected files into `/content/llama-gguf`, and starts llama.cpp with GPU offload. Text models support prompt editing. A vision model plus its matching projector enables up to 100 uploaded images per batch, with one thorough, copy-ready image-generation prompt returned for each image. A complete download is reused in the current VM. A fresh runtime downloads it again.

Private or gated models need an `HF_TOKEN` Colab secret with access to the repository. Store `LLAMA_APP_PASSWORD` (or the existing `QWEN_APP_PASSWORD`) as a Colab secret to choose the Gradio password; otherwise setup prints a random temporary password. Keep the notebook output private.

llama.cpp requires **GGUF** weights. A repository containing only `.safetensors` files will be rejected. Image batches need a vision-capable model and its matching `mmproj` GGUF. Larger models need enough Colab disk, system RAM, and GPU memory; lower the GPU-layer slider if needed.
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
