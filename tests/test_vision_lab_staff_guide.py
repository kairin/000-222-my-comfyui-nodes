"""Offline unit and stub-UI tests for tabs/staff_guide.py and ui_style.tool_header wiring."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "qwen-image-gradio"
GUIDE_ASSETS_DIR = APP_DIR / "tabs" / "guide_assets"

EXPECTED_WEBP_FILES = (
    "guide_visual_masks.webp",
    "guide_visual_crop_stitch.webp",
    "guide_visual_passport_attire.webp",
    "guide_visual_reconstruct_dummy.webp",
)

ALL_TAB_TITLES = (
    "Prep & Mask",
    "Batch photo prep",
    "Qwen-Image 2.1",
    "Ideogram 4.6 dev",
    "YOLO26",
    "SAM 3 · Ultralytics",
    "Concept segmentation",
    "Multiclass segmentation",
    "Relations",
    "Image similarity",
    "Few-shot classify",
    "Photo culling",
    "Face age",
    "Content & region check",
    "Dataset",
    "Train",
)


def _install_stub_gradio(monkeypatch):
    events: list[tuple] = []

    class _Ctx:
        def __init__(self, kind: str, *args, **kwargs):
            self.kind = kind
            self.args = args
            self.kwargs = kwargs
            events.append(("enter", kind, args, kwargs))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            events.append(("exit", self.kind))
            return False

    def _rec(kind: str):
        def _factory(*args, **kwargs):
            events.append((kind, args, kwargs))
            return types.SimpleNamespace(kind=kind, args=args, kwargs=kwargs)

        return _factory

    gr_stub = types.ModuleType("gradio")
    gr_stub.Accordion = lambda *a, **k: _Ctx("Accordion", *a, **k)
    gr_stub.HTML = _rec("HTML")
    gr_stub.Markdown = _rec("Markdown")
    gr_stub.Button = _rec("Button")
    gr_stub.Number = _rec("Number")
    gr_stub.Row = lambda *a, **k: _Ctx("Row", *a, **k)
    gr_stub.Group = lambda *a, **k: _Ctx("Group", *a, **k)
    gr_stub.Textbox = _rec("Textbox")
    gr_stub.State = _rec("State")
    gr_stub.on = lambda *a, **k: None
    gr_stub.update = lambda **k: k

    class _Color:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _Base:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def set(self, **kwargs):
            return self

    gr_stub.themes = types.SimpleNamespace(
        Color=_Color,
        Base=_Base,
        GoogleFont=lambda *a, **k: "font",
        colors=types.SimpleNamespace(teal="teal"),
        sizes=types.SimpleNamespace(radius_sm="sm", spacing_md="md", text_md="md"),
    )

    monkeypatch.setitem(sys.modules, "gradio", gr_stub)
    monkeypatch.syspath_prepend(str(APP_DIR))
    sys.modules.pop("tabs.staff_guide", None)
    sys.modules.pop("ui_style", None)
    return events


def _load_staff_guide(monkeypatch):
    events = _install_stub_gradio(monkeypatch)
    # Minimal stub for tabs.generation imported at module level by ui_style
    gen_stub = types.ModuleType("tabs.generation")
    gen_stub.MAX_BATCH = 8
    gen_stub.number = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "tabs.generation", gen_stub)
    staff_guide = importlib.import_module("tabs.staff_guide")
    staff_guide.asset_data_uri.cache_clear()
    return staff_guide, events


def test_guide_webp_assets_valid_and_compact():
    assert GUIDE_ASSETS_DIR.is_dir()
    total_bytes = 0
    for name in EXPECTED_WEBP_FILES:
        path = GUIDE_ASSETS_DIR / name
        assert path.is_file(), f"Missing {path}"
        with Image.open(path) as img:
            assert img.format == "WEBP", f"{name} expected WEBP, got {img.format}"
            assert img.width > 0 and img.height > 0
        total_bytes += path.stat().st_size
    assert total_bytes < 300 * 1024, f"WebP assets exceed 300 KiB: {total_bytes}"


def test_as_is_wording_and_passport_rule(monkeypatch):
    sg, _ = _load_staff_guide(monkeypatch)
    for text in (sg.AS_IS_SUMMARY, sg.AS_IS_FULL_MD):
        low = text.lower()
        assert "as is" in low
        assert "not legally binding" in low
        assert "consent" in low
        assert "400×514" in text or "400x514" in low
        assert "non-generative" in low
    assert "pdpa" in sg.AS_IS_FULL_MD.lower()
    assert "warranty" in sg.AS_IS_FULL_MD.lower()
    assert "at their own risk" in sg.AS_IS_FULL_MD.lower()
    assert not hasattr(sg, "TAB_ID")


def test_tab_guides_cover_all_16_vision_lab_tabs(monkeypatch):
    sg, _ = _load_staff_guide(monkeypatch)
    missing = [title for title in ALL_TAB_TITLES if title not in sg.TAB_GUIDES]
    assert not missing, f"Missing TAB_GUIDES entries: {missing}"
    for title in ALL_TAB_TITLES:
        entry = sg.TAB_GUIDES[title]
        steps_md = str(entry.get("steps_md") or "").strip()
        assert steps_md, f"Empty steps_md for {title}"
        assert "**When to use:**" in steps_md, f"Missing 'When to use' for {title}"
        assert "1. " in steps_md, f"Missing numbered steps for {title}"
        assert str(entry.get("errors_md") or "").strip(), f"Empty errors_md for {title}"
        for filename, alt, caption in entry.get("images", ()):
            assert (GUIDE_ASSETS_DIR / filename).is_file(), (
                f"Missing image {filename} for {title}"
            )
            assert alt.strip()
            assert caption.strip()
    assert sg.guide_for_title("NSFW check") is sg.TAB_GUIDES["Content & region check"]
    assert sg.TAB_GUIDES["Prep & Mask"]["images"]
    assert sg.TAB_GUIDES["Batch photo prep"]["images"]
    assert sg.TAB_GUIDES["Qwen-Image 2.1"]["images"]


def test_full_width_css_and_gradio_fill_width(monkeypatch):
    _load_staff_guide(monkeypatch)
    ui_style = importlib.import_module("ui_style")
    for selector in (
        ".gradio-container",
        ".gradio-container .main",
        ".gradio-container .main > .wrap",
        ".gradio-container .app",
        ".gradio-container .contain",
        "main.fillable",
    ):
        assert selector in ui_style.CSS, f"Missing full-width selector {selector}"
    assert "max-width: 100%" in ui_style.CSS
    app_src = (APP_DIR / "app.py").read_text(encoding="utf-8")
    assert "fill_width=True" in app_src


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "../app.py",
        "guide_assets/guide_visual_masks.webp",
        "sub\\file.webp",
        "nonexistent.webp",
    ],
)
def test_embed_webp_html_rejects_traversal_and_missing(monkeypatch, bad_name):
    sg, _ = _load_staff_guide(monkeypatch)
    assert sg.asset_data_uri(bad_name) is None
    rendered = sg.embed_webp_html(bad_name, "<alt>", "<cap>")
    assert "sl-guide-missing" in rendered
    assert "<script>" not in rendered
    assert "&lt;cap&gt;" in rendered


def test_embed_webp_html_inlines_escaped_data_uri(monkeypatch):
    sg, _ = _load_staff_guide(monkeypatch)
    rendered = sg.embed_webp_html(
        "guide_visual_masks.webp",
        'Mask "example" <1>',
        "Caption & note",
    )
    assert '<img src="data:image/webp;base64,' in rendered
    assert 'alt="Mask &quot;example&quot; &lt;1&gt;"' in rendered
    assert "<figcaption>Caption &amp; note</figcaption>" in rendered


def test_render_as_is_banner_and_tool_header_integration(monkeypatch):
    sg, events = _load_staff_guide(monkeypatch)
    sg.render_as_is_banner()
    html_calls = [e[1][0] for e in events if e[0] == "HTML"]
    assert any("sl-as-is" in chunk and "AS IS" in chunk for chunk in html_calls)
    acc_calls = [e[2][0] for e in events if e[0] == "enter" and e[1] == "Accordion"]
    assert any(
        "AS IS" in label and "Not Legally Binding" in label for label in acc_calls
    )

    ui_style = importlib.import_module("ui_style")
    assert ".sl-as-is" in ui_style.CSS
    assert ".sl-guide-fig" in ui_style.CSS

    for title in ALL_TAB_TITLES:
        events.clear()
        ui_style.tool_header(title, "Summary", chips=["chip"], details="Extra details.")
        acc_titles = [
            e[2][0] for e in events if e[0] == "enter" and e[1] == "Accordion"
        ]
        assert "How to use this page · Guide & troubleshooting" in acc_titles
        acc_open = [
            e[3].get("open") for e in events if e[0] == "enter" and e[1] == "Accordion"
        ]
        assert acc_open == [False]
        md_chunks = "\n".join(str(e[1][0]) for e in events if e[0] == "Markdown")
        assert "Extra details." in md_chunks
        assert "AS IS" in md_chunks
        html_chunks = "\n".join(str(e[1][0]) for e in events if e[0] == "HTML")
        if title in ("Prep & Mask", "Batch photo prep", "Qwen-Image 2.1"):
            assert "data:image/webp;base64," in html_chunks


def test_staff_guide_zip_images_and_lists_valid():
    import re
    import zipfile

    zip_path = REPO_ROOT / "docs" / "home-staff-photo-guide.zip"
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert len(names) == 12
        assert "home-staff-photo-guide/DISCLAIMER.txt" in names
        assert "home-staff-photo-guide/vision-lab-tools-slides.html" in names
        html_doc = zf.read("home-staff-photo-guide/home-staff-photo-guide.html").decode(
            "utf-8"
        )
        md_doc = zf.read("home-staff-photo-guide/home-staff-photo-guide.md").decode(
            "utf-8"
        )
        slides_doc = zf.read(
            "home-staff-photo-guide/vision-lab-tools-slides.html"
        ).decode("utf-8")
    html_imgs = re.findall(r'<img\s+src="([^"]+)"', html_doc)
    md_imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_doc)
    slides_imgs = re.findall(r'<img\s+src="([^"]+)"', slides_doc)
    assert len(html_imgs) == 8
    assert len(md_imgs) == 8
    assert len(slides_imgs) >= 5
    assert slides_doc.count('<section class="slide') == 12
    for ref in set(html_imgs + md_imgs + slides_imgs):
        assert ref.startswith("images/")
        assert "home-staff-guide/" not in ref
        assert f"home-staff-photo-guide/{ref}" in names
    assert html_doc.count("<ol>") >= 5


def test_readme_and_docs_hub_links_and_neutral_wording():
    import re

    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for doc in (REPO_ROOT / "README.md", REPO_ROOT / "docs" / "README.md"):
        assert doc.is_file(), f"Missing {doc}"
        text = doc.read_text(encoding="utf-8")
        missing = []
        for raw_target in link_re.findall(text):
            target = raw_target.strip()
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            rel = target.split("#", 1)[0]
            if rel and not (doc.parent / rel).resolve().exists():
                missing.append(target)
        assert not missing, f"Broken links in {doc.name}: {missing}"

    disallowed = (
        "care home",
        "care-home",
        "will, estate",
        "will/estate",
        "hospitalised",
        "hospitalized",
        "medical imagery",
        "healthcare confidentiality",
        "trauma",
        "immobile",
        "funeral",
        "deceased",
    )
    checked_files = (
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "README.md",
        REPO_ROOT / "docs" / "vision-lab.md",
        REPO_ROOT / "docs" / "vision-lab-tools-slides.html",
        REPO_ROOT / "docs" / "home-staff-photo-guide.md",
        REPO_ROOT / "docs" / "reconstruction-alternatives.md",
        REPO_ROOT / "qwen-image-gradio" / "tabs" / "staff_guide.py",
        REPO_ROOT / "qwen-image-gradio" / "tabs" / "consent_output.py",
    )
    hits = []
    for path in checked_files:
        low = path.read_text(encoding="utf-8").lower()
        for phrase in disallowed:
            if phrase in low:
                hits.append((path.name, phrase))
    assert not hits, f"Unexpected sensitive wording found: {hits}"
