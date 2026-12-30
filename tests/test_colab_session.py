"""No GPU, server, real credentials, Drive, or network calls."""

import hashlib
import io
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from scripts import colab_session as session
from scripts import colab_stage_pipeline as pipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))


def test_legacy_and_v3_model_lists():
    info = {
        "KandinskyImageSR2Loader": {
            "input": {"required": {"model_name": ["COMBO", {"options": ["model"]}]}}
        },
        "VAELoader": {"input": {"required": {"vae_name": [["vae"]]}}},
    }
    assert (
        pipeline.resolve_kandinsky_aliases(info, "model", "vae")["model_name"]
        == "model"
    )
    with pytest.raises(pipeline.StageValidationError):
        pipeline.resolve_kandinsky_aliases(info, "unlisted", "vae")


def test_only_requested_loader_files_needed(monkeypatch, tmp_path):
    import colab_models
    import colab_preflight
    import launch

    root = tmp_path / "root"
    worker = tmp_path / "worker"
    root.mkdir()
    worker.mkdir()
    inventory = root / "inventory.json"
    inventory.write_text('{"files":[]}')
    (worker / "SHA256SUMS.json").write_bytes(inventory.read_bytes())
    models = root / "models.json"
    rows = [{"target": target} for _, _, target in session.PUBLIC_FILES]
    models.write_text(json.dumps(rows))
    model, vae = (Path(r["target"]).name for r in rows)
    cfg = {
        "required_stages": [
            {
                "tool": "super_resolution",
                "settings": {"model_name": model, "vae_name": vae},
            }
        ],
        "root": root,
        "worker": worker,
        "inventory_sha256": launch.digest(inventory),
        "manifest_sha256": launch.digest(models),
        "extras_sha256": "a" * 64,
    }
    monkeypatch.setattr(colab_preflight, "verify", lambda *_: None)
    monkeypatch.setattr(colab_models, "check", lambda *_: None)
    launch.verify_runtime(cfg)
    graphs = launch._runtime_graphs(cfg)
    assert len(graphs) == 1
    assert {n["class_type"] for n in graphs[0].values()} == {
        "LoadImage",
        "KandinskyImageSR2Loader",
        "KandinskyImageSR2Upscale",
        "VAELoader",
        "SaveImage",
    }
    with pytest.raises(RuntimeError, match="Missing verified loader"):
        launch.verify_runtime({k: v for k, v in cfg.items() if k != "required_stages"})
    models.write_text(json.dumps(rows[:1]))
    cfg["manifest_sha256"] = launch.digest(models)
    with pytest.raises(RuntimeError, match="Missing verified loader"):
        launch.verify_runtime(cfg)


@pytest.mark.parametrize("missing", [True, False])
def test_colab_secret_access_stays_local(monkeypatch, capsys, missing):
    import colab_models

    secret = "synthetic-" + "hub-value"
    get = Mock(return_value=secret)
    if missing:
        get.side_effect = RuntimeError(secret)
    colab = types.ModuleType("google.colab")
    colab.userdata = types.SimpleNamespace(get=get)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    if missing:
        with pytest.raises(RuntimeError, match="Notebook access") as exc:
            colab_models.read_hf_secret()
        assert secret not in str(exc.value)
    else:
        assert colab_models.read_hf_secret() == secret
    get.assert_called_once_with("HF_TOKEN")
    assert secret not in str(capsys.readouterr())
    assert "HF_TOKEN" not in os.environ


def test_pinned_hub_download_and_no_cross_site_credentials(monkeypatch, tmp_path):
    import urllib.request

    token = "test" + "-only"
    content = b"synthetic model"
    digest = hashlib.sha256(content).hexdigest()
    revision = "b" * 40
    calls = []

    def urlopen(req, timeout):
        assert req.host == "huggingface.co"
        assert req.get_header("Authorization") == "Bearer " + token
        assert "Authorization" not in req.headers
        calls.append(req.full_url)
        if "/api/models/" in req.full_url:
            filename = next(
                f for repo, f, _ in session.PUBLIC_FILES if repo in req.full_url
            )
            lfs = {"sha256": digest, "size": len(content)}
            return io.BytesIO(
                json.dumps(
                    {"sha": revision, "siblings": [{"rfilename": filename, "lfs": lfs}]}
                ).encode()
            )
        assert f"/resolve/{revision}/" in req.full_url
        return io.BytesIO(content)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    rows = session.public_manifest(token)
    session.install_models(tmp_path, rows, token)
    session.install_models(tmp_path, rows, token)
    assert len(calls) == 4
    for file in tmp_path.rglob("*"):
        if file.is_file():
            assert token.encode() not in file.read_bytes()
    target = tmp_path / "ComfyUI/models" / rows[0]["target"]
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="mismatch"):
        session.install_models(tmp_path, rows, token)


def test_launch_binds_loopback_and_excludes_both_secrets(monkeypatch, tmp_path):
    import launch

    proc = Mock()
    proc.poll.return_value = None
    popen = Mock(return_value=proc)
    monkeypatch.setattr(session.subprocess, "Popen", popen)
    monkeypatch.setattr(session.socket.socket, "connect_ex", lambda *_: 1)
    monkeypatch.setenv("HF_TOKEN", "test")
    monkeypatch.setenv("QWEN_APP_PASSWORD", "test")
    monkeypatch.setattr(
        launch,
        "request",
        lambda route: {
            "queue": {},
            "system_stats": {"devices": [{}]},
            "object_info": {"LoadImage": {}},
        }[route],
    )
    assert session.start(tmp_path, cpu=True)[0] is proc
    cmd = popen.call_args.args[0]
    assert cmd[cmd.index("--listen") + 1] == "127.0.0.1" and "--cpu" in cmd
    assert not {"HF_TOKEN", "QWEN_APP_PASSWORD"} & popen.call_args.kwargs["env"].keys()
    session.stop(proc)
    proc.terminate.assert_called_once()


@pytest.mark.parametrize("tool", ["Downscale", "Pad canvas", "Kandinsky"])
def test_one_explicit_action_uses_single_graph(tool, tmp_path, monkeypatch):
    import krea_edit

    comfy = tmp_path / "ComfyUI"
    (comfy / "input").mkdir(parents=True)
    (comfy / "output").mkdir()
    model, vae = (Path(t).name for _, _, t in session.PUBLIC_FILES)
    info = {
        "KandinskyImageSR2Loader": {
            "input": {"required": {"model_name": ["COMBO", {"options": [model]}]}}
        },
        "VAELoader": {"input": {"required": {"vae_name": [[vae]]}}},
        "KandinskyImageSR2Upscale": {},
        "LoadImage": {},
        "SaveImage": {},
        session.SPARK: {},
        "ImagePadForOutpaint": {},
    }
    monkeypatch.setattr(session, "_server_info", lambda _: info)

    def submit(graph):
        assert (comfy / "input" / graph["1"]["inputs"]["image"]).is_file()
        assert list(graph.values())[-1]["class_type"] == "SaveImage"
        dims = {
            "Downscale": (96, 64),
            "Pad canvas": (224, 192),
            "Kandinsky": (192, 128),
        }
        Image.new("RGB", dims[tool]).save(comfy / "output/out.png")
        return {"outputs": {"5": {"images": [{"filename": "out.png"}]}}}

    submit_once = Mock(side_effect=submit)
    monkeypatch.setattr(krea_edit, "submit_and_wait", submit_once)
    active = {"root": tmp_path, "process": None, "with_models": tool == "Kandinsky"}
    assert session.run_tool(active, tool, "") == comfy / "output/out.png"
    submit_once.assert_called_once()
