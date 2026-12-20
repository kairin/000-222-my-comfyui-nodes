from types import SimpleNamespace

import gradio as gr
import pytest
from PIL import Image

from tabs import lora_inputs as inputs


def test_selective_mask_builds_ordered_references():
    name = "bfs_body_swap_selective_magenta"
    catalog = {name: SimpleNamespace(repo="Alissonerdx/BFS-Best-Face-Swap")}
    picks = [(name, 0.75)]
    assert inputs.profile(picks, catalog) == "selective"
    _, note, second, mask, padding = inputs.updates(picks, catalog)
    assert (
        "0.75" in note["value"]
        and second["visible"]
        and mask["visible"]
        and not padding["visible"]
    )
    scene = Image.new("RGB", (2, 2))
    person = Image.new("RGB", (2, 2), "blue")
    area = Image.new("L", (2, 2))
    area.putpixel((0, 0), 255)
    images, _ = inputs.prepare("selective", [scene], "swap", person, area, ())
    assert images[0] == scene and images[2] == person
    assert images[1].getpixel((0, 0)) == (76, 0, 76)
    assert images[1].getpixel((1, 1)) == (0, 0, 0)


def test_reference_roles_and_padding():
    photo = Image.new("RGB", (4, 4))
    with pytest.raises(gr.Error):
        inputs.prepare("outfit", [photo], "dress", None, None, ())
    images, prompt = inputs.prepare(
        "outpaint", [photo], "clouds", None, None, (2, 3, 4, 5)
    )
    assert images[0].size == (10, 12)
    assert images[0].getpixel((0, 0)) == (128, 128, 128)
    assert prompt.startswith("Outpaint")
    assert inputs.prepare("angles", [photo], "side", None, None, ())[1] == "<mva> side"
    assert inputs.prepare("", [], "test", photo, photo, ()) == ([], "test")


def test_deselect_hides_special_inputs():
    _, note, second, mask, padding = inputs.updates([], {})
    assert not any(item["visible"] for item in (note, second, mask, padding))


def test_paint_uses_layer_alpha_and_keeps_clean_scene():
    scene = Image.new("RGB", (12, 12), "white")
    layer = Image.new("RGBA", scene.size)
    editor = {"background": scene, "layers": [layer], "composite": scene}
    assert inputs.painted_mask(editor) is None
    layer.putpixel((3, 4), (255, 0, 255, 255))
    preview = inputs.preview_mask(editor, None)
    assert preview.getbbox() == (3, 4, 4, 5)
    images, _ = inputs.prepare("selective", [scene], "swap", scene, None, (), editor)
    assert images[0] == scene and images[1].getpixel((3, 4)) != (255, 255, 255)
    assert images[1].getpixel((0, 0)) == (255, 255, 255)
    edited, _ = inputs.prepare("remove", [scene], "remove", None, None, (), editor)
    assert edited[0].getpixel((3, 4)) == (255, 0, 0)
    with pytest.raises(gr.Error):
        inputs.prepare("remove", [scene], "remove", None, preview, (), editor)
