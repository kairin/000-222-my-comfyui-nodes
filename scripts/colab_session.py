"""Interactive Colab workspace, separate from the Drive-backed batch worker."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

COMFY_REV = "6fe8a34635f29664a0e2b12cc135c4426fe24dda"
PORT = 8188
SPARK = "SparkDownscaleLongestSide1536"
# The file names in the VM are the aliases used by the existing graph builder.
PUBLIC_FILES = (
    (
        "NidAll/Kandinsky-ImageSR-2.0-ComfyUI",
        "kandinsky-imagesr-2.0-bf16.safetensors",
        "diffusion_models/kandinsky_imagesr2_bf16.safetensors",
    ),
    (
        "Comfy-Org/Z-Image-Turbo",
        "split_files/vae/ae.safetensors",
        "vae/z_image_vae.safetensors",
    ),
)


def _checkout(repo, revision, directory):
    """Fetch just the reviewed commit into a new VM-only directory."""
    git = shutil.which("git")
    if not git:
        raise RuntimeError("Git is missing. Use a standard hosted Colab runtime.")
    directory.mkdir()
    for args in (
        ["init", "-q"],
        ["fetch", "-q", "--depth=1", f"https://github.com/{repo}.git", revision],
        ["checkout", "-q", "--detach", revision],
    ):
        subprocess.run([git, *args], cwd=directory, check=True, timeout=300)
    actual = subprocess.check_output([git, "rev-parse", "HEAD"], cwd=directory)
    if actual.decode().strip() != revision:
        raise RuntimeError(f"Unexpected Git revision for {repo}")


def prepare(root, node_rev, spark_source, requirements):
    """Install into a server-only directory. Never replace Colab's torch stack."""
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv is missing. Use a current hosted Colab runtime with uv.")
    if shutil.disk_usage(root).free < 4 * 1024**3:
        raise RuntimeError("Free at least 4 GiB on the runtime before setup.")
    comfy = root / "ComfyUI"
    print("Fetching ComfyUI and the Kandinsky extension at pinned commits.", flush=True)
    _checkout("Comfy-Org/ComfyUI", COMFY_REV, comfy)
    custom = comfy / "custom_nodes"
    _checkout("NidAll/ComfyUI-Kandinsky-ImageSR2", node_rev, custom / "KandinskySR2")
    (custom / "spark_downscale_1536.py").write_text(spark_source, encoding="utf-8")
    req = root / "requirements.txt"
    req.write_text(requirements, encoding="utf-8")
    print("Installing server dependencies in VM scratch space.", flush=True)
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--only-binary",
            ":all:",
            "--no-deps",
            "--target",
            str(root / "packages"),
            "-r",
            str(req),
        ],
        check=True,
        timeout=900,
    )


def _hub_request(endpoint, token):
    # Signed redirects to the file CDN must never receive the Hub credential.
    req = urllib.request.Request("https://huggingface.co/" + endpoint)
    req.add_unredirected_header("Authorization", "Bearer " + token)
    return req


def public_manifest(token):
    """Freeze the two selected Hub files before any weight transfer."""
    import colab_models

    rows = []
    for repo, filename, target in PUBLIC_FILES:
        req = _hub_request(f"api/models/{repo}?blobs=true", token)
        with urllib.request.urlopen(req, timeout=30) as response:
            info = json.load(response)
        files = [f for f in info["siblings"] if f["rfilename"] == filename]
        if len(files) != 1 or not files[0].get("lfs"):
            raise ValueError(f"Missing Hub file metadata for {repo}/{filename}")
        meta = files[0]["lfs"]
        row = {
            "repo": repo,
            "revision": info["sha"],
            "file": filename,
            "target": target,
            "bytes": meta["size"],
            "sha256": meta["sha256"],
        }
        colab_models.validate(row)
        rows.append(row)
    return rows


def _fetch_public(row, stage, token):
    url = _hub_request(f"{row['repo']}/resolve/{row['revision']}/{row['file']}", token)
    dst = stage / row["file"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, dst.open("xb") as out:
        remaining = row["bytes"]
        while chunk := response.read(8 * 1024 * 1024):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("Model exceeds the approved size")
            out.write(chunk)


def install_models(root, rows, token):
    """Reuse the shared manifest, size, hash, and atomic installation checks."""
    import colab_models

    raw = json.dumps(rows, sort_keys=True, indent=2).encode()
    manifest = root / "models.json"
    if manifest.exists() and manifest.read_bytes() != raw:
        raise RuntimeError("Model selection changed. Start a fresh runtime.")
    if not manifest.exists():
        with manifest.open("xb") as out:
            out.write(raw)
    comfy = root / "ComfyUI"
    needed = sum(
        r["bytes"] for r in rows if not (comfy / "models" / r["target"]).exists()
    )
    if shutil.disk_usage(root).free < needed + 2 * 1024**3:
        raise RuntimeError("Insufficient VM space for both models and 2 GiB scratch.")
    colab_models.install(
        root,
        comfy,
        hashlib.sha256(raw).hexdigest(),
        fetch=lambda row, stage: _fetch_public(row, stage, token),
    )


def _server_info(process):
    import launch

    if process.poll() is not None:
        raise RuntimeError("ComfyUI exited. Inspect server.log in the VM workspace.")
    stats = launch.request("system_stats")
    if not stats.get("devices"):
        raise RuntimeError("ComfyUI is missing device information.")
    if any(launch.request("queue").values()):
        raise RuntimeError("ComfyUI is busy. Wait for the queue to empty.")
    return launch.request("object_info")


def start(root, *, cpu):
    """Own one private subprocess and leave every other listener alone."""
    import launch

    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(
                "Port 8188 is already in use. Stop the old session first."
            )
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "PATH",
            "HOME",
            "LANG",
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "CUDA_HOME",
            "TMPDIR",
        }
    }
    env.update(
        PYTHONPATH=str(root / "packages"),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        HF_HOME=str(root / "hf"),
    )
    cmd = [
        sys.executable,
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--disable-auto-launch",
        "--disable-partner-nodes",
    ]
    if cpu:
        cmd.append("--cpu")
    print("Starting ComfyUI. Private log:", root / "server.log", flush=True)
    with (root / "server.log").open("ab") as log:
        proc = subprocess.Popen(
            cmd, cwd=root / "ComfyUI", env=env, stdout=log, stderr=subprocess.STDOUT
        )
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError("ComfyUI failed to start. Check server.log.")
            try:
                launch.request("queue")
            except OSError:
                time.sleep(1)
            else:
                return proc, _server_info(proc)
        raise TimeoutError("ComfyUI was not ready in four minutes. Check server.log.")
    except BaseException:
        stop(proc)
        raise


def stop(proc):
    """Stop only the child started by this kernel."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def open_session(previous, *, parent, spark_source, requirements, with_models):
    import colab_models
    import colab_stage_pipeline as pipeline
    import torch

    if with_models:
        colab_models.check_cuda(torch)
    if previous and previous["process"].poll() is None:
        if previous["with_models"] != with_models:
            raise RuntimeError(
                "Stop the current server before changing model selection."
            )
        info = _server_info(previous["process"])
        session = previous
    else:
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", PORT)) == 0:
                raise RuntimeError("Port 8188 is busy. No session was started.")
        rows = []
        if with_models:
            token = colab_models.read_hf_secret()
            try:
                rows = public_manifest(token)
            except (OSError, ValueError, KeyError, TypeError):
                raise RuntimeError(
                    "Hub metadata unavailable. Check the Hugging Face read token, network and published files."
                ) from None
            print(json.dumps(rows, indent=2))
            if (
                input(
                    "Review the two public files above. Type DOWNLOAD to accept: "
                ).strip()
                != "DOWNLOAD"
            ):
                raise RuntimeError("Model download declined. No server was started.")
        root = Path(tempfile.mkdtemp(prefix="comfy-session-", dir=parent))
        print("VM workspace:", root)
        prepare(root, pipeline.PINNED_KANDINSKY_NODE_REV, spark_source, requirements)
        if rows:
            install_models(root, rows, token)
            del token
        proc, info = start(root, cpu=not torch.cuda.is_available())
        session = {"root": root, "process": proc, "with_models": with_models}
    try:
        missing = {"LoadImage", "SaveImage", SPARK} - set(info)
        if missing:
            raise RuntimeError(
                f"ComfyUI is missing {sorted(missing)}. Check server.log."
            )
        if with_models:
            if not pipeline.check_optional_tool_availability("super_resolution", info)[
                "available"
            ]:
                raise RuntimeError("Kandinsky failed to load. Check server.log.")
            pipeline.resolve_kandinsky_aliases(
                info, *(Path(target).name for _, _, target in PUBLIC_FILES)
            )
    except BaseException:
        if session is not previous:
            stop(session["process"])
        raise
    session["info"] = info
    return session


def run_tool(session, tool, source, *, scale=2, creativity=2):
    """Run one user-selected graph, only from the explicit notebook tool control."""
    import colab_stage_pipeline as pipeline
    import krea_edit
    from PIL import Image, ImageOps

    if tool not in {"Downscale", "Pad canvas", "Kandinsky"}:
        raise ValueError("Select a tool from the notebook form.")
    if tool == "Kandinsky" and not session["with_models"]:
        raise RuntimeError("Start the GPU session with load_kandinsky enabled.")
    info = _server_info(session["process"])
    comfy = session["root"] / "ComfyUI"
    with tempfile.NamedTemporaryFile(
        dir=comfy / "input", suffix=".png", delete=False
    ) as f:
        path = Path(f.name)
        if source:
            with Image.open(source) as src:
                image = ImageOps.exif_transpose(src).convert("RGB")
        else:
            image = Image.linear_gradient("L").resize((96, 64)).convert("RGB")
        image.save(f, format="PNG")
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if tool == "Kandinsky":
        model, vae = (Path(target).name for _, _, target in PUBLIC_FILES)
        graph = pipeline.build_stage_prompt(
            {
                "tool": "super_resolution",
                "settings": {
                    "model_name": model,
                    "vae_name": vae,
                    "scale": scale,
                    "creativity": creativity,
                },
            },
            path.name,
            object_info=info,
        )
    else:
        operation = {"class_type": SPARK, "inputs": {"image": ["1", 0]}}
        if tool == "Pad canvas":
            operation["class_type"] = "ImagePadForOutpaint"
            operation["inputs"].update(
                left=64, right=64, top=64, bottom=64, feathering=40
            )
        graph = {
            "1": {"class_type": "LoadImage", "inputs": {"image": path.name}},
            "2": operation,
            "3": {
                "class_type": "SaveImage",
                "inputs": {"images": ["2", 0], "filename_prefix": "preview"},
            },
        }
    missing = {n["class_type"] for n in graph.values()} - set(info)
    if missing:
        raise RuntimeError(f"Missing ComfyUI nodes: {sorted(missing)}")
    entry = krea_edit.submit_and_wait(graph)
    outputs = krea_edit.output_paths(entry, comfy)
    if len(outputs) != 1:
        raise RuntimeError("Expected one ComfyUI output. Check server.log.")
    pipeline.verify_immutable_source(path, source_hash)
    with Image.open(outputs[0]) as result:
        result.load()
        if tool == "Kandinsky" and result.size != tuple(v * scale for v in image.size):
            raise RuntimeError("Unexpected Kandinsky output dimensions.")
        print(
            f"Input {image.width} × {image.height} → output {result.width} × {result.height}"
        )
    return outputs[0]
