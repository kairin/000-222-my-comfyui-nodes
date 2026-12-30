"""Step 0 of both notebooks: one shared GitHub version check, run from the released notebooks' own text.

The owner wants the same checks in both notebooks. Step 0 compares the open notebook with the version on GitHub (named by a
pointer file) and stops when they differ. On a runtime made by the colab CLI there is no browser to read the open notebook
from, so the check reads the uploaded notebook file named in QWEN_NOTEBOOK_FILE instead.
"""
import copy
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import types
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
START = "# --- GitHub version check (same in both notebooks) ---"
END = "# --- end GitHub version check ---"
POINTERS = {"gradio": "LATEST_GRADIO_NOTEBOOK.txt", "downloader": "LATEST_NOTEBOOK.txt"}


def released(kind: str) -> tuple[str, dict]:
    name = (ROOT / POINTERS[kind]).read_text().strip()
    return name, json.loads((ROOT / name).read_text())


def text(c: dict) -> str:
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def step0(nb: dict) -> str:
    hits = [text(c) for c in nb["cells"] if c["cell_type"] == "code" and text(c).startswith("#@title 0) ")]
    assert len(hits) == 1
    return hits[0]


def block(nb: dict) -> str:
    s = step0(nb)
    return s[s.index(START): s.index(END) + len(END)]


def runnable(nb: dict) -> str:
    """The settings (from the GITHUB_REF line on) and the shared block, without anything above them."""
    s = step0(nb)
    return s[s.index("GITHUB_REF ="): s.index(END) + len(END)]


def version_script():
    spec = importlib.util.spec_from_file_location("notebook_version", ROOT / "scripts" / "notebook_version.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_both_notebooks_carry_the_same_check():
    assert block(released("gradio")[1]) == block(released("downloader")[1])


@pytest.mark.parametrize("kind", list(POINTERS))
def test_settings_name_this_notebooks_pointer_and_files(kind):
    name, nb = released(kind)
    settings = step0(nb)[: step0(nb).index(START)]
    prefix = version_script().NOTEBOOKS[kind]["prefix"]
    assert f"VERSION_POINTER = '{POINTERS[kind]}'" in settings
    assert f"NOTEBOOK_NAME = '{prefix}_<date>-<time>_<version>.ipynb'" in settings
    assert name.startswith(prefix + "_")


@pytest.mark.parametrize("kind", list(POINTERS))
def test_notebook_is_pinned_to_the_version_in_its_name(kind):
    """The check in step 0, the release script and the file name agree: what GitHub serves is this exact text."""
    name, nb = released(kind)
    g = {"hashlib": hashlib}
    exec(compile(re.search(r"def notebook_version\(nb\):\n(?:    .*\n)+", runnable(nb)).group(0), kind, "exec"), g)  # noqa: S102
    assert g["notebook_version"](nb) == version_script().notebook_version(nb) == name.rsplit("_", 1)[1].removesuffix(".ipynb")


class Run:
    """Runs the released step 0 text with a fake Colab, a fake IPython display and a fake GitHub."""

    def __init__(self, monkeypatch, kind, browser, github):
        self.banners, self.kind = [], kind
        name, _ = released(kind)
        served = {POINTERS[kind]: name.encode(), name: json.dumps(github).encode()}

        tag = "release-v-1.0.001"
        sha = "a" * 40
        def urlopen(url, timeout=None):
            if url.startswith("https://api.github.com/"):
                items = [{"tag_name": tag, "draft": False, "prerelease": False, "published_at": "test"}]
                return io.BytesIO(json.dumps(items).encode())
            assert "/" + sha + "/" in url
            return io.BytesIO(served[urllib.request.unquote(url.rsplit("/", 1)[1])])

        monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: f"{sha}\trefs/tags/{tag}\n")
        message = types.ModuleType("google.colab._message")

        def blocking_request(kind_, timeout_sec=None):
            if browser is None:
                raise RuntimeError("no browser")
            return {"ipynb": browser}

        message.blocking_request = blocking_request
        colab = types.ModuleType("google.colab")
        colab._message = message
        google = types.ModuleType("google")
        google.colab = colab
        display = types.ModuleType("IPython.display")
        display.HTML = lambda h: h
        display.display = self.banners.append
        ipython = types.ModuleType("IPython")
        ipython.display = display
        for k, v in {"google": google, "google.colab": colab, "google.colab._message": message,
                     "IPython": ipython, "IPython.display": display}.items():
            monkeypatch.setitem(sys.modules, k, v)
        monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    def __call__(self):
        g = {"__name__": "__main__"}
        exec(compile(runnable(released(self.kind)[1]), "step0", "exec"), g)  # noqa: S102 -- the notebook's own text
        return g


def changed(nb):
    nb = copy.deepcopy(nb)
    nb["cells"][-1]["source"] = text(nb["cells"][-1]) + "\nprint('edited in the browser')"
    return nb


@pytest.mark.parametrize("kind", list(POINTERS))
def test_browser_copy_same_as_github_passes(kind, monkeypatch):
    nb = released(kind)[1]
    g = Run(monkeypatch, kind, browser=nb, github=nb)()
    assert g["NOTEBOOK_VERIFIED"] is True
    assert g["GITHUB_REF"] == "a" * 40
    assert g["RELEASE_NAME"] == "release-v-1.0.001"


@pytest.mark.parametrize("kind", list(POINTERS))
def test_browser_copy_that_differs_stops(kind, monkeypatch):
    nb = released(kind)[1]
    run = Run(monkeypatch, kind, browser=changed(nb), github=nb)
    with pytest.raises(SystemExit, match="Reload it from GitHub"):
        run()
    assert "STOP: THIS NOTEBOOK IS NOT THE GITHUB VERSION" in run.banners[0]
    assert re.search(r"qwen-(image-gradio|lora-downloader)_&lt;date&gt;|qwen-(image-gradio|lora-downloader)_<date>", run.banners[0])


@pytest.mark.parametrize("kind", list(POINTERS))
def test_without_a_browser_the_uploaded_file_is_checked(kind, monkeypatch, tmp_path):
    nb = released(kind)[1]
    path = tmp_path / "uploaded.ipynb"
    path.write_text(json.dumps(nb))
    monkeypatch.setenv("QWEN_NOTEBOOK_FILE", str(path))
    assert Run(monkeypatch, kind, browser=None, github=nb)()["NOTEBOOK_VERIFIED"] is True
    path.write_text(json.dumps(changed(nb)))
    with pytest.raises(SystemExit):
        Run(monkeypatch, kind, browser=None, github=nb)()


@pytest.mark.parametrize("kind", list(POINTERS))
def test_without_a_browser_or_a_file_it_stops_before_drive(kind, monkeypatch):
    monkeypatch.delenv("QWEN_NOTEBOOK_FILE", raising=False)
    nb = released(kind)[1]
    run = Run(monkeypatch, kind, browser=None, github=nb)
    with pytest.raises(SystemExit, match="STOP"):
        run()
    assert "COULD NOT CHECK THE VERSION" in run.banners[0]


@pytest.mark.parametrize("kind", list(POINTERS))
def test_empty_release_list_stops_before_reading_a_pointer(kind, monkeypatch):
    nb = released(kind)[1]
    run = Run(monkeypatch, kind, browser=nb, github=nb)
    calls = []

    def no_releases(url, timeout):
        calls.append(url)
        return io.BytesIO(b"[]")

    monkeypatch.setattr(urllib.request, "urlopen", no_releases)
    with pytest.raises(SystemExit, match="No published stable release"):
        run()
    assert len(calls) == 1 and "/releases?" in calls[0]


@pytest.mark.parametrize("kind", list(POINTERS))
def test_step_one_cannot_skip_release_verification(kind):
    source = next(text(c) for c in released(kind)[1]["cells"] if text(c).startswith("#@title 1)"))
    with pytest.raises(SystemExit, match="STOP"):
        exec(compile(source, "step1", "exec"), {})  # noqa: S102
