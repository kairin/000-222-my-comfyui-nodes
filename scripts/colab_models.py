"""Run from the trusted Colab kernel before starting any third-party nodes."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SETTINGS = "MODEL_MANIFEST=models.json\nHF_SECRET_NAME=HF_TOKEN\n"
CATEGORIES = {
    "checkpoints",
    "diffusion_models",
    "text_encoders",
    "vae",
    "loras",
    "clip_vision",
    "llm",
    "unet",
    "clip",
}


def configure(drive):
    drive = Path(drive)
    drive.mkdir(parents=True, exist_ok=True)
    path = drive / ".env"
    if path.is_symlink():
        raise ValueError("BLOCKED unsafe settings path")
    if not path.exists():
        with path.open("x") as stream:
            stream.write(SETTINGS)
    if path.read_text() != SETTINGS:
        raise ValueError(
            "BLOCKED unexpected .env settings. Use a separate project directory."
        )
    print("PASS Drive configuration")
    return drive / "models.json"


def validate(row):
    if not isinstance(row, dict) or set(row) != {
        "repo",
        "revision",
        "file",
        "target",
        "bytes",
        "sha256",
    }:
        raise ValueError("BLOCKED invalid manifest fields")
    if not all(isinstance(row[k], str) for k in row if k != "bytes"):
        raise ValueError("BLOCKED invalid model metadata")
    if not re.fullmatch(r"[\w-]+/[\w.-]+", row["repo"]) or not re.fullmatch(
        "[0-9a-f]{40}", row["revision"]
    ):
        raise ValueError("BLOCKED use owner/repository and exact commit")
    if (
        not isinstance(row["bytes"], int)
        or isinstance(row["bytes"], bool)
        or row["bytes"] <= 0
        or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
    ):
        raise ValueError("BLOCKED expected file size and SHA-256")
    for path in (row["file"], row["target"]):
        if any(
            not re.fullmatch(r"[\w-][\w .()+-]*", s) for s in path.split("/")
        ) or not path.endswith((".safetensors", ".gguf")):
            raise ValueError("BLOCKED unsafe weight path or format")
    if (
        Path(row["target"]).parts[0] not in CATEGORIES
        or Path(row["file"]).suffix != Path(row["target"]).suffix
    ):
        raise ValueError("BLOCKED unsupported model location")


def check(path, row):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != row["bytes"]:
        raise ValueError("BLOCKED model size or path mismatch")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("BLOCKED model SHA-256 mismatch")


def read_hf_secret():
    """Read only the requested Colab secret, without importing it into os.environ."""
    try:
        from google.colab import userdata

        value = userdata.get("HF_TOKEN")
    except Exception:  # noqa: BLE001 - hide Colab credential errors
        value = None
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(
            "Allow Notebook access to HF_TOKEN in Colab Secrets and retry."
        )
    return value.strip()


def download(row, stage):
    executable = shutil.which("hf")
    if not executable:
        raise FileNotFoundError("hf CLI unavailable")
    token = read_hf_secret()
    subprocess.run(
        [
            executable,
            "download",
            row["repo"],
            row["file"],
            "--revision",
            row["revision"],
            "--local-dir",
            str(stage),
        ],
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(stage),
            "HF_TOKEN": token,
            "HF_ENDPOINT": "https://huggingface.co",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        },
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        timeout=7200,
    )


def install(drive, comfy, manifest_sha256, fetch=download):
    raw = configure(drive).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("BLOCKED manifest differs from approved digest")
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("BLOCKED expected model list")
    root = Path(comfy).resolve() / "models"
    seen = set()
    for row in rows:
        validate(row)
        target = root / row["target"]
        if target in seen or any(p.is_symlink() for p in (target, *target.parents)):
            raise ValueError("BLOCKED duplicate or linked target")
        seen.add(target)
    for i, row in enumerate(rows, 1):
        label = f"model {i}/{len(rows)}"
        target = root / row["target"]
        if target.exists():
            check(target, row)
            print("PASS", label, "verified existing file")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(target.parent).free < row["bytes"]:
            raise OSError("BLOCKED insufficient local space")
        print("START", label, "download", flush=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            try:
                fetch(row, Path(temp))
            except Exception:  # noqa: BLE001 - redact all provider diagnostics
                raise RuntimeError(
                    "BLOCKED download. Check HF_TOKEN notebook access, repository authorization, gated terms, revision and network."
                ) from None
            source = Path(temp) / row["file"]
            check(source, row)
            os.link(source, target)
        print("PASS", label, "size and SHA-256")
    print("PASS all requested weights verified")


def check_cuda(torch):
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("BLOCKED CUDA-enabled PyTorch required")
    sample = torch.ones((4, 4), device="cuda")
    if (sample @ sample).sum().item() != 64:
        raise RuntimeError("BLOCKED CUDA operation failed")
    torch.cuda.synchronize()
    print("PASS CUDA", torch.cuda.get_device_name(0), torch.version.cuda)


def launch(session, digest):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", session) or not re.fullmatch(
        "[a-f0-9]{64}", digest
    ):
        raise ValueError("Provide named session and approved manifest SHA-256")
    cli = shutil.which("colab")
    if not cli:
        raise FileNotFoundError("Install Colab CLI on the workstation")
    subprocess.run([cli, "status", "-s", session], check=True)
    print("PASS session status checked", flush=True)
    probe = [cli, "ssh", "-s", session, "--", "cat", "/proc/sys/kernel/random/boot_id"]

    def boot_id():
        value = subprocess.run(
            probe,
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
            stdin=subprocess.DEVNULL,
        ).stdout.strip()
        if not re.fullmatch("[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", value):
            raise RuntimeError("BLOCKED invalid SSH runtime identity")
        return value

    expected = boot_id()
    if boot_id() != expected:
        raise RuntimeError("BLOCKED SSH runtime changed during reconnect")
    print("PASS SSH command and reconnect", flush=True)
    kernel = Path(__file__).read_text().split("\ndef launch(")[0]
    kernel += f"\nif Path('/proc/sys/kernel/random/boot_id').read_text().strip() != '{expected}':\n    raise RuntimeError('BLOCKED kernel differs from SSH runtime')\n"
    kernel += """
import torch
check_cuda(torch)
if not Path('/content/drive/MyDrive').is_dir():
    raise RuntimeError("BLOCKED mount your Drive first")
if not Path('/content/worker/ComfyUI/main.py').is_file():
    raise RuntimeError("BLOCKED prepare ComfyUI first")
if not shutil.which('hf'):
    raise RuntimeError("BLOCKED install the official hf CLI in the runtime")
print('PASS Drive, ComfyUI files and hf CLI present')
"""
    kernel += f"install('/content/drive/MyDrive/ComfyUI/Ideogram','/content/worker/ComfyUI','{digest}')\n"
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "weights.py"
        script.write_text(kernel)
        subprocess.run(
            [cli, "exec", "-s", session, "--timeout", "7500", "-f", str(script)],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare model weights in an existing Colab session"
    )
    parser.add_argument("session")
    parser.add_argument("manifest_sha256")
    args = parser.parse_args()
    launch(args.session, args.manifest_sha256)
