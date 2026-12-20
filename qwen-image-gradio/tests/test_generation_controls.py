import json
from pathlib import Path

import gradio as gr
import pytest
from PIL import Image

import app
from tabs import cull_ingest, generation, ideogram


def test_sizes():
    assert generation.dimensions("16:9", "2K") == (2048, 1152)
    assert generation.dimensions("9:16", "1.5K") == (864, 1536)
    for ratio in generation.RATIOS:
        for key, edge in generation.SIZES.items():
            w, h = generation.dimensions(ratio, key)
            assert max(w, h) == edge and min(w, h) >= 256
            assert w % 32 == h % 32 == 0


def test_destination_rejects_escape(tmp_path):
    root = tmp_path / "outputs"
    assert generation.output_dir(root, "one/two") == root / "one/two"
    (root / "link").symlink_to(tmp_path)
    for folder in ("../other", "link/other", str(tmp_path)):
        with pytest.raises(gr.Error):
            generation.output_dir(root, folder)
    assert not (tmp_path / "other").exists()


def test_qwen_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "OUT_DIR", tmp_path)

    updates = []

    def fake(*args, target, **kwargs):
        assert target == tmp_path / "project"
        kwargs["progress"](1, desc="Done")
        return f"{args[7]}.png", "ok"

    monkeypatch.setattr(app, "generate", fake)
    outputs = list(
        app.qwen_batch(
            4,
            "project",
            "test",
            "",
            [],
            1024,
            1024,
            40,
            1,
            7,
            {},
            "original",
            "standard",
            None,
            None,
            0,
            0,
            0,
            0,
            None,
            progress=lambda value, desc: updates.append((value, desc)),
        )
    )
    assert [item[0] for item in outputs] == ["7.png", "8.png", "9.png", "10.png"]
    assert [len(item[2]["value"]) for item in outputs] == [1, 2, 3, 4]
    assert updates == [(i / 4, f"Image {i}/4 · Done") for i in range(1, 5)]
    for bad in (0, 17, 1.1):
        with pytest.raises(gr.Error):
            generation.seeds(bad, 1, False, 100)


def test_ideogram_batches_and_comparisons(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(
        ideogram, "_run", lambda *a: (Image.new("RGB", (32, 32)), "", {"image": 1.0})
    )
    monkeypatch.setattr(
        ideogram, "save_png", lambda img, prefix: str(tmp_path / "example.png")
    )
    args = (2, "examples", "test", [], 512, 512, 1024, 12, 7, False, True, False)
    outputs = list(ideogram.batch(*args, "Stock", [], 1.0, ""))
    assert [r[1] for r in outputs] == [7, 8]
    compare = list(
        ideogram.compare_batch(*args, list(ideogram.ENCODERS)[:2], [], 1.0, "")
    )
    assert len(compare[-1][0]) == 4
    files = list((tmp_path / "examples").glob("*.png"))
    assert len(files) == 6
    assert (
        sorted(
            json.loads(Path(f).with_suffix(".json").read_text())["seed"] for f in files
        )
        == [7] * 3 + [8] * 3
    )


def test_folder_picker_lists_only_output_folders(tmp_path):
    root = tmp_path / "outputs"
    generation.output_dir(root, "one/two")
    (root / "outside").symlink_to(tmp_path)
    (root / "ignore.png").touch()
    assert generation.folder_choices(root) == ["one"]
    assert generation.folder_choices(root / "one") == ["two"]


def test_private_home_browser_and_public_boundary(tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / "outputs"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GRADIO_SERVER_NAME", "127.0.0.1")
    monkeypatch.setenv("QWEN_SHARE", "0")
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("HOSTED", raising=False)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    pictures = home / "Pictures" / "My project"
    assert generation.output_dir(root, str(pictures)) == pictures
    (pictures / "example.jpg").touch()
    assert cull_ingest.collect([], str(pictures)) == ([str(pictures / "example.jpg")], "folder")
    assert generation.folder_choices(home) == ["Pictures"]
    with pytest.raises(gr.Error):
        generation.allowed_folder(root, str(home / ".config"))
    monkeypatch.setenv("QWEN_SHARE", "1")
    with pytest.raises(gr.Error):
        generation.allowed_folder(root, str(pictures))
    assert generation.output_dir(root, "project") == root / "project"


@pytest.mark.parametrize(
    ("setting", "value"),
    [("QWEN_SHARE", "1"), ("GRADIO_SERVER_NAME", "0.0.0.0"), ("SPACE_ID", "owner/app"), ("HOSTED", "1")],
)
def test_shared_servers_reject_local_folders(tmp_path, monkeypatch, setting, value):
    for name in ("QWEN_SHARE", "GRADIO_SERVER_NAME", "SPACE_ID", "HOSTED", "COLAB_RELEASE_TAG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(setting, value)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert not generation.home_enabled()
    with pytest.raises(gr.Error):
        generation.allowed_folder(tmp_path / "outputs", str(tmp_path / "Pictures"))
    assert not cull_ingest.folder_allowed()
    with pytest.raises(gr.Error, match="upload the photos"):
        cull_ingest.collect([], str(tmp_path))
    assert cull_ingest.collect(["photo.jpg"]) == (["photo.jpg"], "upload")


def test_frame_preview_tracks_actual_pixel_dimensions():
    assert "3:4 · Portrait" in generation.frame_preview(768, 1024)
    assert "width:84.00px;height:112.00px" in generation.frame_preview(768, 1024)
    assert "4:3 · Landscape" in generation.frame_preview(1024, 768)
    assert "1:1 · Square" in generation.frame_preview(2048, 2048)
    assert "reference" in generation.frame_preview(0, 0)
