"""scripts/notebook_version.py: the version rules shared by the downloader and the Gradio notebook."""
import importlib.util
import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("notebook_version", os.path.join(ROOT, "scripts", "notebook_version.py"))
nv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nv)


def nb(*sources):
    return {"cells": [{"cell_type": "code", "source": s} for s in sources]}


def test_version_ignores_the_github_ref_line():
    a = nb("GITHUB_REF = 'main'\nprint(1)\n")
    b = nb("GITHUB_REF = 'abc123'\nprint(1)\n")
    assert nv.notebook_version(a) == nv.notebook_version(b)


def test_version_changes_when_any_other_line_changes():
    assert nv.notebook_version(nb("print(1)\n")) != nv.notebook_version(nb("print(2)\n"))


def test_app_hashes_line_is_one_sorted_json_line(tmp_path):
    (tmp_path / "a.py").write_bytes(b"x")
    (tmp_path / "b.py").write_bytes(b"y")
    line = nv.app_hashes(str(tmp_path), ("b.py", "a.py"))
    assert line.startswith("APP_SHA256 = ") and line.endswith("\n") and line.count("\n") == 1
    parsed = json.loads(line.split("=", 1)[1])
    assert list(parsed) == ["a.py", "b.py"]
    assert parsed["a.py"] == "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"  # sha256 of b"x"


def test_refresh_replaces_exactly_one_line_and_reports_change():
    n = nb("import os\nAPP_SHA256 = {}\nprint(1)\n")
    assert nv.refresh_app_hashes(n, 'APP_SHA256 = {"f": "1"}\n') is True
    assert 'APP_SHA256 = {"f": "1"}\n' in "".join(n["cells"][0]["source"])
    assert nv.refresh_app_hashes(n, 'APP_SHA256 = {"f": "1"}\n') is False  # same again: no change


def test_version_covers_the_app_hashes():
    a, b = nb("APP_SHA256 = {}\n"), nb("APP_SHA256 = {}\n")
    nv.refresh_app_hashes(a, 'APP_SHA256 = {"f": "1"}\n')
    nv.refresh_app_hashes(b, 'APP_SHA256 = {"f": "2"}\n')
    assert nv.notebook_version(a) != nv.notebook_version(b)


@pytest.mark.parametrize("cells", [(), ("APP_SHA256 = {}\n", "APP_SHA256 = {}\n")])
def test_refresh_exits_unless_exactly_one_line(cells):
    with pytest.raises(SystemExit):
        nv.refresh_app_hashes(nb(*cells) if cells else nb("print(1)\n"), "APP_SHA256 = {}\n")


def test_vision_lab_release_matches_all_shipped_files():
    """A merge can leave a valid notebook version with obsolete app hashes."""
    cfg = nv.NOTEBOOKS["gradio"]
    files = cfg["app_files"] + nv.tracked_files(ROOT, cfg["app_dirs"])
    with open(os.path.join(ROOT, cfg["pointer"])) as handle:
        name = handle.read().strip()
    with open(os.path.join(ROOT, name)) as handle:
        app = json.load(handle)
    assert not nv.refresh_app_hashes(app, nv.app_hashes(ROOT, files)), (
        "Regenerate the Vision Lab notebook with notebook_version.py --notebook gradio --release"
    )
