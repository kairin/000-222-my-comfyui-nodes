import hashlib
import json
import subprocess
from pathlib import Path

import gradio as gr
import pytest

from tabs import drive_loras as drive


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(drive, "CACHE", tmp_path)
    entry = {
        "repo": "owner/style",
        "path_in_repo": "sub/model.safetensors",
        "sha256": hashlib.sha256(b"test").hexdigest(),
        "size": 4,
    }

    def read_manifest(args, **kwargs):
        assert args[2] == "gdrive:ComfyUI/colab-data/loras/lora_manifest.json"
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps([entry]).encode())

    monkeypatch.setattr(drive.subprocess, "run", read_manifest)
    return entry


def test_only_manifest_then_selected_and_offline(catalog, monkeypatch):
    rows, source = drive.discover()
    assert source == "Google Drive" and list(rows) == ["model"]
    info = rows["model"]
    assert info.remote == "style/sub/model.safetensors"
    assert not drive.cached(info)
    monkeypatch.setattr(drive, "_fetch", lambda info, tmp: tmp.write(b"test"))
    assert Path(drive.local_path(info)).read_bytes() == b"test"

    def offline(*args, **kwargs):
        raise OSError

    monkeypatch.setattr(drive.subprocess, "run", offline)
    monkeypatch.setattr(drive, "_fetch", offline)
    saved, source = drive.discover()
    assert source.startswith("Saved Drive catalog") and saved == rows
    assert drive.local_path(info) == info.path
    Path(info.path).write_bytes(b"fake")
    with pytest.raises(gr.Error):
        drive.local_path(info)


@pytest.mark.parametrize("bad", [b"oops", b"te"])
def test_invalid_weight_not_installed(catalog, monkeypatch, bad):
    info = drive.discover()[0]["model"]
    monkeypatch.setattr(drive, "_fetch", lambda info, tmp: tmp.write(bad))
    with pytest.raises(gr.Error):
        drive.local_path(info)
    assert not Path(info.path).exists()
    assert list(drive.CACHE.iterdir()) == [drive.CACHE / drive.MANIFEST]


def test_invalid_catalog_keeps_last_good_and_colab_wins(catalog, monkeypatch):
    rows, _ = drive.discover()
    catalog["path_in_repo"] = "../outside.safetensors"
    assert drive.discover()[0] == rows
    monkeypatch.setenv("QWEN_DRIVE_LORAS", "1")
    monkeypatch.setenv(
        "QWEN_LORA_GLOBS", "/content/drive/MyDrive/ComfyUI/colab-data/loras/**/*.safetensors"
    )
    assert not drive.enabled()


def test_rate_limit_keeps_catalog_without_exposing_diagnostics(catalog, monkeypatch):
    rows, _ = drive.discover()

    def limited(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1, "rclone", stderr=b"403 rateLimitExceeded private text"
        )

    monkeypatch.setattr(drive.subprocess, "run", limited)
    saved, message = drive.discover()
    assert saved == rows and "rate limit" in message and "private" not in message
