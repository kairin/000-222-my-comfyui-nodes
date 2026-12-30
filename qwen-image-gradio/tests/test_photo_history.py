"""The Colab history contract, with local files, CPU fixtures and actual Gradio event bindings."""

import asyncio
import hashlib
import json
from pathlib import Path

import app
import gradio as gr
import pytest
from PIL import Image
from tabs import generation, ideogram, photo_events
from tabs import photo_history as history


@pytest.fixture
def photos(tmp_path, monkeypatch):
    folder = tmp_path / "ComfyUI" / "Photos"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    monkeypatch.setenv("LAB_PHOTO_DIR", str(folder))
    monkeypatch.setenv("QWEN_OUTPUT_DIR", str(tmp_path / "ComfyUI" / "outputs"))
    return folder


def image(path, color="red"):
    Image.new("RGBA", (256, 256), color).save(path)
    return str(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("LAB_PHOTO_DIR", raising=False)
    assert history.upload("absent.png") == []
    assert history.record("test", [], {}, {}) is None
    assert not list(tmp_path.iterdir())


def test_upload_identity_and_immutable_original(photos, tmp_path):
    first = image(tmp_path / "a.png", (60, 100, 125, 30))
    key = digest(first)
    copy = tmp_path / "renamed.png"
    copy.write_bytes(Path(first).read_bytes())
    assert history.upload([(first, "a"), (str(copy), None)]) == [key, key]
    assert (photos / key / "original.png").read_bytes() == copy.read_bytes()
    image(tmp_path / "a.png", "blue")
    assert history.upload(first) == [digest(first)]
    assert digest(first) != key and len(list(photos.iterdir())) == 2
    assert history.upload([str(tmp_path / "dataset.zip")]) == []
    (photos / key / "original.png").write_bytes(b"changed")
    with pytest.raises(gr.Error, match="not saved"):
        history.upload(str(copy))
    assert (photos / key / "original.png").read_bytes() == b"changed"


def test_revisions_retries_references_and_followup(photos, tmp_path):
    src, ref, result = [
        image(tmp_path / f"{c}.png", c) for c in ("red", "green", "blue")
    ]
    args = ("edit", [(src, "a"), (ref, None)], {"result.png": result})
    stage = history.record(*args, {"seed": 11})
    assert stage == history.record(*args, {"seed": 11})
    assert stage != history.record(*args, {"seed": 12})
    assert stage.parts[:3] == (digest(src), "stages", "edit")
    manifest = photos / stage / "stage.json"
    assert digest(manifest) == stage.name
    assert str(tmp_path) not in manifest.read_text()
    record = json.loads(manifest.read_text())
    assert record["inputs"] == [digest(src), digest(ref)]
    assert record["files"]["result.png"]["sha256"] == digest(result)
    assert (photos / digest(ref) / "related" / f"{stage.name}.json").exists()
    again = history.record("detect", [result], {"mask.png": ref}, {})
    assert again.parts[0] == digest(src)
    # Equal output bytes from unrelated sources give no unique origin.
    other = history.record("another", [ref], {"result.png": result}, {})
    assert other.parts[0] == digest(
        ref
    )  # a later mask cannot take ownership of a reference
    assert history.record("inspect", [result], {"mask.png": ref}, {}).parts[
        0
    ] == digest(result)


def test_new_generation_and_write_interruption(photos, tmp_path, monkeypatch):
    result = image(tmp_path / "gen.png")
    stage = history.record("qwen", [], {"result.png": result}, {"seed": 123})
    assert stage.parts[0] == digest(result)
    assert (photos / stage / "result.png").is_file()
    edited = image(tmp_path / "edit.png", "green")
    write = history._write

    def interrupted(path, data):
        if path.name == "stage.json":
            raise OSError("full")
        write(path, data)

    monkeypatch.setattr(history, "_write", interrupted)
    with pytest.raises(gr.Error, match="incomplete"):
        history.record("edit", [result], {"result.png": edited}, {})
    assert not list(photos.glob("*/stages/edit/*/stage.json"))
    assert history._owner(photos, digest(edited)) == digest(edited)
    monkeypatch.setattr(history, "_write", write)
    history.record("edit", [result], {"result.png": edited}, {})
    assert history._owner(photos, digest(edited)) == digest(result)


def test_reject_links_bad_paths_and_missing_drive(photos, tmp_path, monkeypatch):
    src = image(tmp_path / "sample.png")
    photos.mkdir(parents=True)
    (photos / digest(src)).symlink_to(tmp_path)
    with pytest.raises(gr.Error, match="not saved"):
        history.upload(src)
    assert not (tmp_path / "original.png").exists()
    with pytest.raises(gr.Error):
        history.record("../tool", [], {"image.png": src}, {})
    with pytest.raises(gr.Error):
        history.record("tool", [], {"../outside.png": src}, {})
    assert not generation.home_enabled()
    monkeypatch.setenv("LAB_PHOTO_DIR", "/content/drive/MyDrive/ComfyUI/Photos")
    monkeypatch.setattr(history.os.path, "ismount", lambda path: False)
    with pytest.raises(gr.Error, match="not saved"):
        history.upload(src)


def test_ideogram_per_seed_and_comparisons(photos, tmp_path, monkeypatch):
    src = image(tmp_path / "source.png")
    monkeypatch.setattr(
        ideogram, "_run", lambda *a: (Image.new("RGB", (32, 32)), "", {"image": 1.0})
    )
    args = (
        2,
        "edits",
        "test",
        [(src, None)],
        512,
        512,
        1024,
        12,
        7,
        False,
        True,
        False,
    )
    list(ideogram.batch(*args, "Stock", [], 1.0, ""))
    list(ideogram.compare_batch(*args, list(ideogram.ENCODERS)[:2], [], 1.0, ""))
    records = [
        json.loads(p.read_text())
        for p in (photos / digest(src)).glob("stages/ideogram/*/stage.json")
    ]
    assert {r["settings"]["seed"] for r in records} == {7, 8}
    assert len(records) == 4  # two identical stock comparisons reuse existing revisions


def test_actual_uploads_and_analysis_callback(photos, tmp_path, monkeypatch):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    demo = app.build()
    events = [e for e in demo.fns.values() if e.fn]
    uploads = [e for e in events if e.fn.__name__ == "_on_upload"]
    assert uploads and all(e.api_visibility == "private" for e in uploads)
    expected = {
        c._id
        for e in events
        if e not in uploads
        for c in e.inputs
        if photo_events._input(c)
    }
    assert {e.inputs[0]._id for e in uploads} == expected
    assert len(uploads) == len(expected)
    assert any(isinstance(e.inputs[0], gr.Gallery) for e in uploads)
    src = image(tmp_path / "alpha.png", (40, 50, 60, 70))
    for e in uploads:
        if isinstance(e.inputs[0], gr.Image):
            assert e.inputs[0].image_mode is None and e.inputs[0].type == "filepath"
    monkeypatch.setattr(gr, "Info", lambda *_: None)

    # Include Gradio's validation and preprocessing. A filepath image must not be recoded to RGB.
    async def simulate_uploads():
        for kind in (gr.Image, gr.Gallery, gr.File):
            event = next((e for e in uploads if isinstance(e.inputs[0], kind)), None)
            if not event:
                continue
            path = image(
                tmp_path / f"{kind.__name__}.png", (40, 50, 60, len(kind.__name__))
            )
            item = gr.FileData(
                path=path, orig_name=Path(path).name, mime_type="image/png"
            ).model_dump()
            value = (
                [{"image": item, "caption": None}]
                if kind == gr.Gallery
                else [item]
                if kind == gr.File
                else item
            )
            await demo.process_api(event, [value], session_hash="upload-test")
            assert digest(photos / digest(path) / "original.png") == digest(path)

    asyncio.run(simulate_uploads())
    if "face_age" in {t.TAB_ID for t in app.TOOLS}:
        from tabs import face_age

        monkeypatch.setattr(face_age, "detect_faces", lambda *_: [])
        event = next(e for e in events if e.fn.__name__ == "face_age")
        path, data, status = event.fn(src, 0.5, False)
        (receipt,) = (photos / digest(src)).glob("stages/face_age/*/stage.json")
        assert digest(receipt.parent / "result.png") == digest(path)
        assert json.loads((receipt.parent / "result-1.json").read_text()) == data
        assert "no face" in status

def test_upload_rejects_paths_outside_gradio_cache(photos, tmp_path, monkeypatch):
    cache = tmp_path / "gradio"
    cache.mkdir()
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(cache))
    outside = image(tmp_path / "outside.png")
    linked = cache / "linked.png"
    linked.symlink_to(outside)
    for source in (outside, str(linked)):
        with pytest.raises(gr.Error, match="Photo not saved"):
            history.upload(source)
    assert not photos.exists()
