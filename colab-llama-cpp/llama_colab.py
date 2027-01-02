"""Colab-hosted llama.cpp model downloader, server controller and prompt UI."""

from __future__ import annotations

import atexit
import base64
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlparse

import gradio as gr
import requests
from gradio.utils import get_upload_folder
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps

MODEL_ROOT = Path(os.environ.get("LLAMA_MODEL_ROOT", "/content/llama-gguf")).resolve()
SERVER = Path(
    os.environ.get("LLAMA_SERVER", "/content/llama.cpp/build/bin/llama-server")
)
SERVER_URL = "http://127.0.0.1:8000"
SERVER_LOG = Path("/content/llama-server.log")
OUTPUT_DIR = Path(
    os.environ.get(
        "QWEN_OUTPUT_DIR",
        "/content/drive/MyDrive/colab-data/qwen-models/outputs",
    )
)
SERVER_PROCESS: subprocess.Popen | None = None
SERVER_MODEL: Path | None = None
SERVER_PROJECTOR: Path | None = None
SERVER_LOCK = threading.RLock()
BATCH_PROGRESS = gr.Progress(track_tqdm=False)
MAX_BATCH_IMAGES = 100
PROMPT_FORMATS = {
    "Detailed paragraph": "Return one polished, image-generation-ready paragraph.",
    "Structured prompt sections": "Return labeled sections for subject, scene, composition, camera, lighting, color, materials, mood, and style.",
    "Prompt tags": "Return a thorough comma-separated list of image-generation tags, with no explanatory prose.",
    "JSON prompt profile": "Return valid JSON with keys subject, details, scene, composition, camera, lighting, palette, materials, mood, style, and final_prompt.",
}


def _load_prompt_presets() -> dict[str, str]:
    candidates = [
        Path(os.environ.get("LLAMA_PROMPT_PRESETS", "")),
        Path(__file__).with_name("prompt_presets.json"),
    ]
    for candidate in candidates:
        if str(candidate) and candidate.is_file():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict) and all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in data.items()
            ):
                return data
    return {}


PROMPT_PRESETS = _load_prompt_presets()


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
    model_rows = [row for row in rows if "mmproj" not in row["path"].lower()]
    projector_rows = [row for row in rows if "mmproj" in row["path"].lower()]
    if not model_rows:
        raise ValueError(
            "No model GGUF files found at that URL. Choose a repository or folder containing model weights."
        )
    model_rows.sort(key=lambda row: (row["size"] or 2**63, row["path"]))
    projector_rows.sort(key=lambda row: (row["size"] or 2**63, row["path"]))
    model_choices = [
        (
            f"{row['path']} · {row['size'] / 1_000_000_000:.2f} GB"
            if row["size"]
            else row["path"],
            row["path"],
        )
        for row in model_rows
    ]
    projector_choices = [("No vision projector (text only)", "")] + [
        (
            f"{row['path']} · {row['size'] / 1_000_000_000:.2f} GB"
            if row["size"]
            else row["path"],
            row["path"],
        )
        for row in projector_rows
    ]
    projector_default = projector_rows[0]["path"] if len(projector_rows) == 1 else ""
    state = {"repo": target.repo, "revision": target.revision, "files": rows}
    return (
        gr.update(choices=model_choices, value=model_rows[0]["path"]),
        state,
        gr.update(choices=projector_choices, value=projector_default),
        f"Found {len(model_rows)} model GGUF(s) and {len(projector_rows)} vision projector(s) in {target.repo}@{target.revision}. Choose a matching projector for image prompts.",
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
    status(
        f"Downloading {relative} into Colab local storage. The file is not written to Google Drive."
    )
    try:
        downloaded = Path(
            hf_hub_download(
                repo_id=repo,
                filename=relative,
                revision=revision,
                token=os.environ.get("HF_TOKEN") or None,
                local_dir=str(download_root),
            )
        )
    except Exception as exc:
        raise RuntimeError(
            "Hugging Face download failed. Check the model URL, HF_TOKEN secret, repository access, and Colab disk space."
        ) from exc
    downloaded = downloaded.resolve()
    if not downloaded.is_relative_to(download_root.resolve()):
        raise RuntimeError(
            "The Hugging Face client returned a file outside the temporary download directory."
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
    global SERVER_PROCESS, SERVER_MODEL, SERVER_PROJECTOR
    if SERVER_PROCESS and SERVER_PROCESS.poll() is None:
        SERVER_PROCESS.terminate()
        try:
            SERVER_PROCESS.wait(timeout=10)
        except subprocess.TimeoutExpired:
            SERVER_PROCESS.kill()
            SERVER_PROCESS.wait(timeout=5)
    SERVER_PROCESS = None
    SERVER_MODEL = None
    SERVER_PROJECTOR = None


def download_and_start(
    state: dict,
    relative: str,
    projector_relative: str,
    gpu_layers: int,
    context_size: int,
):
    global SERVER_PROCESS, SERVER_MODEL, SERVER_PROJECTOR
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
    projector = None
    if projector_relative:
        if "mmproj" not in projector_relative.lower():
            raise ValueError("Choose a GGUF file named as a vision projector (mmproj).")
        projector = _download(state, projector_relative, status)
    if not SERVER.is_file():
        raise RuntimeError(
            f"llama-server binary not found at {SERVER}. Rerun notebook setup."
        )
    with SERVER_LOCK:
        if (
            SERVER_PROCESS
            and SERVER_PROCESS.poll() is None
            and SERVER_MODEL == model
            and SERVER_PROJECTOR == projector
        ):
            return "\n".join(
                messages
                + ["This model is already running.", f"Local API: {SERVER_URL}/v1"]
            )
        _stop_owned_server()
        SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
        log_stream = SERVER_LOG.open("a", encoding="utf-8")
        server_command = [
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
        ]
        if projector:
            server_command.extend(["--mmproj", str(projector)])
        SERVER_PROCESS = subprocess.Popen(
            server_command,
            stdin=subprocess.DEVNULL,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_stream.close()
        SERVER_MODEL = model
        SERVER_PROJECTOR = projector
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


def _uploaded_image(filename: str) -> Path:
    root = os.path.realpath(get_upload_folder())
    path = os.path.realpath(filename, strict=True)
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        raise ValueError("Choose an image uploaded through the batch form.")
    return Path(path)


def _image_data_uri(filename: Path) -> str:
    with Image.open(filename) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        encoded_image = BytesIO()
        image.save(encoded_image, format="JPEG", quality=90, optimize=True)
    encoded = base64.b64encode(encoded_image.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _sha256_file(filename: Path) -> str:
    digest = hashlib.sha256()
    with filename.open("rb") as source:
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_prompt_output(prompt_text: str, output_format: str) -> str:
    """Keep structured output copyable and make JSON mode valid JSON."""
    prompt_text = prompt_text.strip()
    if output_format != "JSON prompt profile":
        return prompt_text
    candidate = prompt_text
    if candidate.startswith("```") and candidate.endswith("```"):
        candidate = candidate[3:-3].strip()
        if candidate.lower().startswith("json"):
            candidate = candidate[4:].lstrip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "The model did not return valid JSON for the selected format."
        ) from exc
    return json.dumps(parsed, indent=2, ensure_ascii=False)


def _save_prompt_output(
    source: Path,
    prompt_text: str,
    *,
    selected_presets: list[str],
    output_format: str,
    freeform_instruction: str,
    temperature: float,
    max_tokens: int,
) -> Path:
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError(
            "Google Drive is not mounted. Run the notebook setup cell again."
        )
    base = OUTPUT_DIR.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.UTC)
    stamp = now.strftime("%Y-%m-%d_%H%M%S_%a")
    folder = None
    for _ in range(8):
        candidate = (base / f"{stamp}_llama-prompt_{uuid.uuid4().hex[:8]}").resolve()
        if not candidate.is_relative_to(base):
            raise ValueError(
                "The output folder escapes the Vision Lab Drive output directory."
            )
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            folder = candidate
            break
        except FileExistsError:
            continue
    if folder is None:
        raise RuntimeError(
            "Could not create a unique prompt output folder in Google Drive."
        )

    safe_stem = (
        re.sub(r"[^A-Za-z0-9._-]+", "-", source.stem).strip(".-_")[:80] or "image"
    )
    suffix = source.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        suffix = ".img"
    image_path = folder / f"{safe_stem}{suffix}"
    shutil.copy2(source, image_path)
    created_at = now.isoformat(timespec="seconds").replace("+00:00", "Z")
    metadata = {
        "tool": "llama.cpp batch image prompt writer",
        "created_at_utc": created_at,
        "source_filename": source.name,
        "image_file": image_path.name,
        "image_sha256": _sha256_file(image_path),
        "model_gguf": SERVER_MODEL.name if SERVER_MODEL else None,
        "vision_projector_gguf": SERVER_PROJECTOR.name if SERVER_PROJECTOR else None,
        "selected_prompt_presets": selected_presets,
        "output_format": output_format,
        "freeform_instruction": freeform_instruction,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "prompt": prompt_text,
        "output_folder": folder.name,
    }
    md_path = image_path.with_suffix(".md")
    md_text = (
        f"# Image prompt: {source.name}\n\n"
        f"Created (UTC): {created_at}\n\n"
        f"Model: {metadata['model_gguf']}\n\n"
        f"Vision projector: {metadata['vision_projector_gguf']}\n\n"
        "## Generated prompt\n\n"
        f"{prompt_text}\n"
    )
    md_temp = md_path.with_name(md_path.name + ".partial")
    md_temp.write_text(md_text, encoding="utf-8")
    md_temp.replace(md_path)
    json_path = image_path.with_suffix(".json")
    json_temp = json_path.with_name(json_path.name + ".partial")
    json_temp.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    json_temp.replace(json_path)
    return folder


def generate_image_prompts(
    image_files: list[str] | None,
    selected_presets: list[str] | None,
    output_format: str,
    freeform_instruction: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    progress=BATCH_PROGRESS,
):
    if not image_files:
        raise gr.Error("Upload one or more images first.")
    if len(image_files) > MAX_BATCH_IMAGES:
        raise gr.Error(f"Upload at most {MAX_BATCH_IMAGES} images in one batch.")
    selected_presets = selected_presets or []
    if len(selected_presets) > 4:
        raise gr.Error("Choose up to four prompt approaches for each image.")
    if output_format not in PROMPT_FORMATS:
        raise gr.Error("Choose one of the available output formats.")
    if any(item not in PROMPT_PRESETS for item in selected_presets):
        raise gr.Error(
            "One selected prompt approach is unavailable. Refresh the preset list and retry."
        )
    if (
        SERVER_PROCESS is None
        or SERVER_PROCESS.poll() is not None
        or SERVER_PROJECTOR is None
    ):
        raise gr.Error(
            "Start a vision model with its matching mmproj file before processing images."
        )
    if not Path("/content/drive/MyDrive").is_dir():
        raise gr.Error(
            "Google Drive is not mounted. Run the notebook setup cell again."
        )
    try:
        output_dir = OUTPUT_DIR.expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        descriptor, probe_name = tempfile.mkstemp(
            prefix=".llama-prompt-write-check-", dir=output_dir
        )
        os.close(descriptor)
        Path(probe_name).unlink()
    except OSError as exc:
        raise gr.Error(
            "The Vision Lab Google Drive output folder is not writable. Check the Drive mount and folder permissions."
        ) from exc

    results = []
    preset_instructions = (
        "\n".join(f"- {PROMPT_PRESETS[item]}" for item in selected_presets)
        or "- Use balanced, faithful full-scene reconstruction."
    )
    task = (
        "Write an extremely thorough, production-ready image-generation prompt from the image. "
        "Cover the subjects and their count, appearance, pose, expression, clothing, objects, environment, "
        "composition, placement, camera angle, framing, depth of field, lighting, palette, materials, textures, "
        "mood, and visual style. Be precise and stay grounded in visible evidence. Do not invent text, identities, "
        "brands, or facts that cannot be seen.\n\n"
        f"Selected prompt approaches:\n{preset_instructions}\n\n"
        f"Output format: {PROMPT_FORMATS[output_format]}\n"
        f"Additional user instruction: {freeform_instruction.strip() or 'None'}\n\n"
        "Return only the final prompt in the requested format."
    )
    # Keep the selected model alive for the whole batch. Otherwise a concurrent
    # start/stop click could switch the server between two images.
    with SERVER_LOCK:
        if (
            SERVER_PROCESS is None
            or SERVER_PROCESS.poll() is not None
            or SERVER_PROJECTOR is None
        ):
            raise gr.Error("The vision model stopped before the batch could start.")
        for index, filename in enumerate(image_files, start=1):
            name = Path(filename).name
            progress(
                (index - 1, len(image_files)),
                desc=f"Analyzing {index}/{len(image_files)}: {name}",
            )
            try:
                source = _uploaded_image(filename)
                image_url = _image_data_uri(source)
                response = requests.post(
                    f"{SERVER_URL}/v1/chat/completions",
                    json={
                        "model": "colab-vision-gguf",
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": task},
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": image_url},
                                    },
                                ],
                            },
                        ],
                        "temperature": float(temperature),
                        "max_tokens": int(max_tokens),
                    },
                    timeout=600,
                )
                response.raise_for_status()
                prompt_text = response.json()["choices"][0]["message"]["content"]
                if not isinstance(prompt_text, str):
                    raise TypeError("The model did not return a text prompt.")
                prompt_text = _normalize_prompt_output(prompt_text, output_format)
                if not prompt_text:
                    raise RuntimeError("The model returned an empty prompt.")
            except (
                OSError,
                ValueError,
                RuntimeError,
                requests.RequestException,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                results.append(f"### {name}\nCould not generate a prompt: {exc}")
            else:
                try:
                    saved_folder = _save_prompt_output(
                        source,
                        prompt_text,
                        selected_presets=selected_presets,
                        output_format=output_format,
                        freeform_instruction=freeform_instruction,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    save_notice = f"Saved to Google Drive: `{saved_folder}`"
                except (OSError, RuntimeError, ValueError) as exc:
                    save_notice = (
                        f"WARNING: Drive save failed ({exc}); copy this prompt now."
                    )
                results.append(f"### {name}\n{prompt_text}\n\n{save_notice}")
            progress(
                (index, len(image_files)),
                desc=f"Finished {index}/{len(image_files)}: {name}",
            )
    return "\n\n".join(results)


def build_app():
    password = os.environ.get("LLAMA_UI_PASSWORD")
    if not password:
        raise RuntimeError(
            "LLAMA_UI_PASSWORD must be set before launching the public Gradio link."
        )
    with gr.Blocks(title="llama.cpp on Colab") as demo:
        gr.Markdown(
            "# llama.cpp on Google Colab\nPaste a Hugging Face model repository or folder URL. Choose its model GGUF and, for image prompts, the matching mmproj GGUF. Model weights stay in this Colab VM. Image batches save images and prompts to Google Drive."
        )
        state = gr.State(None)
        with gr.Row():
            url = gr.Textbox(
                label="Hugging Face model, folder, or GGUF URL",
                placeholder="https://huggingface.co/owner/repo/tree/main/GGUF",
            )
            inspect = gr.Button("Find GGUF files", variant="secondary")
        files = gr.Dropdown(label="Model GGUF", choices=[], interactive=True)
        projector = gr.Dropdown(
            label="Vision projector (mmproj; needed for image batches)",
            choices=[("No vision projector (text only)", "")],
            value="",
            interactive=True,
        )
        with gr.Row():
            gpu_layers = gr.Slider(0, 200, value=99, step=1, label="GPU layers (-ngl)")
            context_size = gr.Dropdown(
                [2048, 4096, 8192, 16384, 32768], value=8192, label="Context size"
            )
        start = gr.Button("Download once and start model", variant="primary")
        stop = gr.Button("Stop model")
        status = gr.Textbox(label="Runtime status", lines=4, interactive=False)
        inspect.click(inspect_model, [url], [files, state, projector, status])
        start.click(
            download_and_start,
            [state, files, projector, gpu_layers, context_size],
            [status],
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
        gr.Markdown(
            "## Batch images → detailed copyable prompts\nChoose a vision model and its matching mmproj above, then upload up to 100 images. Select up to four of the 105 prompt approaches, choose an output format, and add optional free-form instructions. Each image gets its own copyable prompt and a dated Drive folder containing the input image plus `.md` and `.json` sidecars."
        )
        image_files = gr.File(
            label="Images to describe",
            file_count="multiple",
            file_types=["image"],
            type="filepath",
        )
        selected_presets = gr.Dropdown(
            label="Prompt approaches (choose up to four)",
            choices=list(PROMPT_PRESETS),
            value=["General / Faithful full-scene reconstruction"],
            multiselect=True,
            filterable=True,
        )
        output_format = gr.Dropdown(
            label="Output format",
            choices=list(PROMPT_FORMATS),
            value="Detailed paragraph",
            interactive=True,
        )
        freeform_instruction = gr.Textbox(
            label="Free-form instruction (optional)",
            placeholder="For example: emphasize the clothing and keep the background brief.",
            lines=3,
        )
        vision_prompt_style = gr.Textbox(
            label="Model behavior instruction",
            value="You are a meticulous visual analyst and image-generation prompt writer. Be comprehensive, precise, and grounded in visible evidence.",
            lines=2,
        )
        with gr.Row():
            vision_temperature = gr.Slider(
                0, 1.5, value=0.2, step=0.05, label="Prompt detail temperature"
            )
            vision_max_tokens = gr.Slider(
                256,
                4096,
                value=2048,
                step=128,
                label="Maximum tokens per image",
            )
        describe = gr.Button("Generate a prompt for each image", variant="primary")
        image_prompts = gr.Textbox(
            label="Copy-ready image prompts",
            lines=24,
            interactive=False,
            show_copy_button=True,
        )
        describe.click(
            generate_image_prompts,
            [
                image_files,
                selected_presets,
                output_format,
                freeform_instruction,
                vision_prompt_style,
                vision_temperature,
                vision_max_tokens,
            ],
            [image_prompts],
        )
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
