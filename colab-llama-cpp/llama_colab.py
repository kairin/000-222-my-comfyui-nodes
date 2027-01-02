"""Colab-hosted llama.cpp model downloader, server controller and prompt UI."""

from __future__ import annotations

import atexit
import hashlib
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

import gradio as gr
import requests
from huggingface_hub import HfApi

MODEL_ROOT = Path(os.environ.get("LLAMA_MODEL_ROOT", "/content/llama-gguf")).resolve()
SERVER = Path(
    os.environ.get("LLAMA_SERVER", "/content/llama.cpp/build/bin/llama-server")
)
SERVER_URL = "http://127.0.0.1:8000"
SERVER_LOG = Path("/content/llama-server.log")
SERVER_PROCESS: subprocess.Popen | None = None
SERVER_MODEL: Path | None = None
SERVER_LOCK = threading.RLock()


@dataclass(frozen=True)
class HuggingFaceTarget:
    repo: str
    revision: str
    prefix: str = ""
    exact_file: str = ""


def _safe_component(value: str, *, maximum: int = 128) -> bool:
    return bool(
        value
        and len(value) <= maximum
        and value[0].isascii()
        and value[0].isalnum()
        and all(char.isascii() and (char.isalnum() or char in "._+-") for char in value)
    )


def _safe_repo_id(value: str) -> bool:
    parts = value.split("/")
    return len(parts) == 2 and all(_safe_component(part, maximum=96) for part in parts)


def _safe_relative_path(value: str) -> bool:
    parts = value.split("/")
    return len(value) <= 1024 and all(
        _safe_component(part) and part not in {".", ".."} for part in parts
    )


def _safe_relative_file(value: str) -> bool:
    return _safe_relative_path(value) and value.lower().endswith(".gguf")


def _safe_revision(value: str) -> bool:
    parts = value.split("/")
    return len(value) <= 256 and all(
        _safe_component(part) and part not in {".", ".."} for part in parts
    )


def parse_huggingface_url(value: str) -> HuggingFaceTarget:
    if not isinstance(value, str) or len(value) > 4096:
        raise ValueError("Paste a Hugging Face model URL shorter than 4096 characters.")
    parsed = urlparse((value or "").strip())
    if parsed.scheme != "https" or parsed.hostname not in {
        "huggingface.co",
        "www.huggingface.co",
        "hf.co",
    }:
        raise ValueError("Paste an https://huggingface.co/<owner>/<repo> URL.")
    parts = [unquote(part) for part in parsed.path.split("/") if part]
    repo = "/".join(parts[:2]) if len(parts) >= 2 else ""
    if len(parts) < 2 or not _safe_repo_id(repo):
        raise ValueError("The URL must identify a Hugging Face model repository.")
    if len(parts) == 2:
        return HuggingFaceTarget(repo, "main")
    if parts[2] not in {"tree", "blob", "resolve"} or len(parts) < 4:
        raise ValueError("Use a model page, folder URL, or file URL from Hugging Face.")
    revision = parts[3]
    relative = "/".join(parts[4:])
    if parts[2] in {"blob", "resolve"} and not relative:
        raise ValueError("The file URL must include a GGUF filename.")
    if not _safe_revision(revision) or (relative and not _safe_relative_path(relative)):
        raise ValueError("The URL contains an invalid revision or file path.")
    if parts[2] in {"blob", "resolve"}:
        if not relative.lower().endswith(".gguf"):
            raise ValueError(
                "llama.cpp needs a GGUF model file. This file URL does not end in .gguf."
            )
        return HuggingFaceTarget(repo, revision, exact_file=relative)
    return HuggingFaceTarget(repo, revision, prefix=relative.rstrip("/"))


def inspect_model(url: str):
    target = parse_huggingface_url(url)
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    info = api.model_info(target.repo, revision=target.revision, files_metadata=True)
    rows = []
    for sibling in info.siblings or []:
        path = sibling.rfilename
        if not path.lower().endswith(".gguf"):
            continue
        if target.exact_file and path != target.exact_file:
            continue
        if target.prefix and not (
            path == target.prefix or path.startswith(target.prefix + "/")
        ):
            continue
        size = getattr(sibling, "size", None)
        if size is None and getattr(sibling, "lfs", None):
            size = getattr(sibling.lfs, "size", None)
        rows.append({"path": path, "size": int(size) if size else 0})
    if not rows:
        raise ValueError(
            "No GGUF files found at that URL. llama.cpp needs GGUF weights, not safetensors."
        )
    rows.sort(key=lambda row: (row["size"] or 2**63, row["path"]))
    choices = [
        (
            f"{row['path']} · {row['size'] / 1_000_000_000:.2f} GB"
            if row["size"]
            else row["path"],
            row["path"],
        )
        for row in rows
    ]
    state = {"repo": target.repo, "revision": target.revision, "files": rows}
    return (
        gr.update(choices=choices, value=rows[0]["path"]),
        state,
        f"Found {len(rows)} GGUF file(s) in {target.repo}@{target.revision}. Choose one, then download and start.",
    )


def _safe_model_path(repo: str, revision: str, relative: str) -> Path:
    if (
        not _safe_repo_id(repo)
        or not _safe_revision(revision)
        or not _safe_relative_file(relative)
    ):
        raise ValueError("Invalid model repository name.")
    repo_key = hashlib.sha256(repo.encode("utf-8")).hexdigest()
    revision_key = hashlib.sha256(revision.encode("utf-8")).hexdigest()
    file_key = hashlib.sha256(relative.encode("utf-8")).hexdigest()
    return MODEL_ROOT / repo_key / revision_key / f"{file_key}.gguf"


def _hf_cli() -> str:
    found = shutil.which("hf") or str(Path.home() / ".local" / "bin" / "hf")
    if not Path(found).is_file():
        raise RuntimeError(
            "Hugging Face CLI is not installed. Rerun the notebook setup cell."
        )
    return found


def _download(state: dict, relative: str, status):
    if not state or not relative:
        raise ValueError("Inspect a Hugging Face URL and select a GGUF file first.")
    row = next((item for item in state["files"] if item["path"] == relative), None)
    if row is None:
        raise ValueError("That GGUF file was not in the inspected repository listing.")
    repo = state.get("repo", "")
    revision = state.get("revision", "")
    if (
        not _safe_repo_id(repo)
        or not _safe_revision(revision)
        or not _safe_relative_file(relative)
    ):
        raise ValueError(
            "The inspected Hugging Face repository or GGUF path is invalid."
        )
    target = _safe_model_path(repo, revision, relative)
    expected = row.get("size", 0)
    if not isinstance(expected, int) or expected < 0:
        raise ValueError("The Hugging Face file metadata is invalid.")
    if target.is_file() and expected and target.stat().st_size == expected:
        status(f"Reusing the complete GGUF already in this Colab VM: {target.name}")
        return target
    free = shutil.disk_usage(
        MODEL_ROOT if MODEL_ROOT.exists() else MODEL_ROOT.parent
    ).free
    if expected and free < expected + 1_000_000_000:
        raise RuntimeError(
            f"Not enough Colab disk space. Need about {expected / 1e9:.1f} GB plus 1 GB temporary space."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    download_root = target.parent / "download"
    download_root.mkdir(parents=True, exist_ok=True)
    downloaded = download_root.joinpath(*relative.split("/"))
    if not downloaded.resolve().is_relative_to(download_root.resolve()):
        raise ValueError("The GGUF path escapes the temporary download directory.")
    command = [
        _hf_cli(),
        "download",
        repo,
        relative,
        "--revision",
        revision,
        "--local-dir",
        str(download_root),
    ]
    env = os.environ.copy()
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    status(
        f"Downloading {relative} into Colab local storage. The file is not written to Google Drive."
    )
    # codeql[py/command-line-injection] Repo, revision and file values are allowlisted above; argv is passed without a shell.
    result = subprocess.run(
        command, check=False, env=env, text=True, capture_output=True, timeout=7200
    )
    if result.returncode:
        raise RuntimeError(
            "Hugging Face download failed. Check the model URL, HF_TOKEN secret, repository access, and Colab disk space."
        )
    if not downloaded.is_file() or (expected and downloaded.stat().st_size != expected):
        raise RuntimeError(
            "Download finished without the expected complete GGUF file. The server was not started."
        )
    downloaded.replace(target)
    status(
        f"Downloaded and verified {target.name} ({target.stat().st_size / 1e9:.2f} GB)."
    )
    return target


def _stop_owned_server():
    global SERVER_PROCESS, SERVER_MODEL
    if SERVER_PROCESS and SERVER_PROCESS.poll() is None:
        SERVER_PROCESS.terminate()
        try:
            SERVER_PROCESS.wait(timeout=10)
        except subprocess.TimeoutExpired:
            SERVER_PROCESS.kill()
            SERVER_PROCESS.wait(timeout=5)
    SERVER_PROCESS = None
    SERVER_MODEL = None


def download_and_start(state: dict, relative: str, gpu_layers: int, context_size: int):
    global SERVER_PROCESS, SERVER_MODEL
    messages = []

    def status(message):
        messages.append(message)

    gpu_layers = int(gpu_layers)
    context_size = int(context_size)
    if not 0 <= gpu_layers <= 200 or context_size not in {
        2048,
        4096,
        8192,
        16384,
        32768,
    }:
        raise ValueError("Choose a supported GPU layer count and context size.")
    model = _download(state, relative, status)
    if not SERVER.is_file():
        raise RuntimeError(
            f"llama-server binary not found at {SERVER}. Rerun notebook setup."
        )
    with SERVER_LOCK:
        if SERVER_PROCESS and SERVER_PROCESS.poll() is None and SERVER_MODEL == model:
            return "\n".join(
                messages
                + ["This model is already running.", f"Local API: {SERVER_URL}/v1"]
            )
        _stop_owned_server()
        SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
        log_stream = SERVER_LOG.open("a", encoding="utf-8")
        SERVER_PROCESS = subprocess.Popen(
            [
                str(SERVER),
                "-m",
                str(model),
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "-ngl",
                str(int(gpu_layers)),
                "-c",
                str(int(context_size)),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_stream.close()
        SERVER_MODEL = model
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if SERVER_PROCESS.poll() is not None:
                tail = SERVER_LOG.read_text(errors="replace")[-2000:]
                raise RuntimeError(
                    f"llama-server stopped during model load. Recent server log:\n{tail}"
                )
            try:
                response = requests.get(f"{SERVER_URL}/health", timeout=2)
                if response.ok:
                    return "\n".join(
                        messages
                        + [
                            f"Model loaded and ready: {model.name}",
                            f"OpenAI-compatible API: {SERVER_URL}/v1",
                            "The API listens on Colab loopback only; the Gradio page is password protected.",
                        ]
                    )
            except requests.RequestException:
                pass
            time.sleep(1)
        _stop_owned_server()
        raise RuntimeError(
            "llama-server did not become ready within five minutes. Check the Colab GPU and model size."
        )


def stop_server():
    with SERVER_LOCK:
        _stop_owned_server()
    return "Stopped the llama-server process started by this Gradio app. The downloaded file remains in this Colab VM."


def generate(prompt: str, system_prompt: str, temperature: float, max_tokens: int):
    if not prompt.strip():
        raise gr.Error("Enter a prompt first.")
    try:
        response = requests.post(
            f"{SERVER_URL}/v1/chat/completions",
            json={
                "model": "colab-gguf",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
            },
            timeout=600,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except requests.RequestException as exc:
        raise gr.Error(
            "The model is not ready or the local llama-server request failed. Start a GGUF model above, then retry."
        ) from exc


def build_app():
    password = os.environ.get("LLAMA_UI_PASSWORD")
    if not password:
        raise RuntimeError(
            "LLAMA_UI_PASSWORD must be set before launching the public Gradio link."
        )
    with gr.Blocks(title="llama.cpp on Colab") as demo:
        gr.Markdown(
            "# llama.cpp on Google Colab\nPaste a Hugging Face model or GGUF file URL. This app downloads GGUF weights to this VM only, starts llama-server with GPU offload, and keeps the API on loopback."
        )
        state = gr.State(None)
        with gr.Row():
            url = gr.Textbox(
                label="Hugging Face model, folder, or GGUF URL",
                placeholder="https://huggingface.co/owner/repo/tree/main/GGUF",
            )
            inspect = gr.Button("Find GGUF files", variant="secondary")
        files = gr.Dropdown(label="GGUF file", choices=[], interactive=True)
        with gr.Row():
            gpu_layers = gr.Slider(0, 200, value=99, step=1, label="GPU layers (-ngl)")
            context_size = gr.Dropdown(
                [2048, 4096, 8192, 16384, 32768], value=4096, label="Context size"
            )
        start = gr.Button("Download once and start model", variant="primary")
        stop = gr.Button("Stop model")
        status = gr.Textbox(label="Runtime status", lines=4, interactive=False)
        inspect.click(inspect_model, [url], [files, state, status])
        start.click(
            download_and_start, [state, files, gpu_layers, context_size], [status]
        )
        stop.click(stop_server, outputs=[status])
        gr.Markdown("## Prompt test / prompt enhancer")
        system_prompt = gr.Textbox(
            label="System instruction",
            value="You are a helpful prompt editor. Improve the user's prompt while preserving its intent. Return only the improved prompt.",
            lines=3,
        )
        prompt = gr.Textbox(
            label="Prompt",
            lines=5,
            placeholder="Describe what you want the model to improve...",
        )
        with gr.Row():
            temperature = gr.Slider(0, 2, value=0.7, step=0.05, label="Temperature")
            max_tokens = gr.Slider(
                64, 4096, value=512, step=64, label="Maximum response tokens"
            )
        run = gr.Button("Generate", variant="primary")
        answer = gr.Textbox(label="Model response", lines=8)
        run.click(generate, [prompt, system_prompt, temperature, max_tokens], [answer])
    return demo


if __name__ == "__main__":
    atexit.register(stop_server)
    try:
        build_app().launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=True,
            auth=("colab", os.environ["LLAMA_UI_PASSWORD"]),
        )
    finally:
        stop_server()
