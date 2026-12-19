"""Drive free space and the Gradio venv's torch, checked on the released notebooks themselves (text and test cannot drift).

1. On Colab, the free space of /content/drive (shutil.disk_usage, df) is the Colab machine's own disk, not the user's
   Drive. Both notebooks read the real free space from the Drive API (about.get storageQuota) instead, and ask for
   access only when a run writes to Drive.
2. uv does not count packages that the venv sees only through system site-packages as installed (uv issue #4466), so a
   package that requires torch makes it download a second torch. Gradio step 6 installs the torch users without their
   dependencies and leaves torch to Colab.
"""
import ast
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GiB = 2**30


def notebook(pointer: str) -> dict:
    return json.loads((ROOT / (ROOT / pointer).read_text().strip()).read_text())


def code_cells(nb: dict) -> list[str]:
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == "code"]


def cell(nb: dict, title: str) -> str:
    hits = [s for s in code_cells(nb) if s.startswith(title)]
    assert len(hits) == 1, title
    return hits[0]


GRADIO = notebook("LATEST_GRADIO_NOTEBOOK.txt")
DOWNLOADER = notebook("LATEST_NOTEBOOK.txt")
SETTINGS = {"gradio": (GRADIO, "#@title 7)"), "downloader": (DOWNLOADER, "#@title 2)")}
HELPER_NAMES = ("MIN_FREE_GB", "CHECK_DRIVE_SPACE", "drive_space", "drive_room")


def helper_nodes(which: str) -> list[ast.stmt]:
    nb, title = SETTINGS[which]
    nodes = [n for n in ast.parse(cell(nb, title)).body
             if (isinstance(n, ast.Assign) and n.targets[0].id in HELPER_NAMES) or
             (isinstance(n, ast.FunctionDef) and n.name in HELPER_NAMES)]
    assert sorted(getattr(n, "name", None) or n.targets[0].id for n in nodes) == sorted(HELPER_NAMES)
    return nodes


class FakeDrive:
    """google.colab.auth + googleapiclient.discovery, counting sign-ins and quota reads."""

    def __init__(self, monkeypatch, quota):
        self.quota, self.sign_ins, self.reads = quota, 0, 0
        auth = types.ModuleType("google.colab.auth")
        auth.authenticate_user = self._sign_in
        colab = types.ModuleType("google.colab")
        colab.auth = auth
        google = types.ModuleType("google")
        google.colab = colab
        discovery = types.ModuleType("googleapiclient.discovery")
        discovery.build = self._build
        api = types.ModuleType("googleapiclient")
        api.discovery = discovery
        for name, mod in {"google": google, "google.colab": colab, "google.colab.auth": auth,
                          "googleapiclient": api, "googleapiclient.discovery": discovery}.items():
            monkeypatch.setitem(sys.modules, name, mod)

    def _sign_in(self):
        self.sign_ins += 1

    def _build(self, name, version, cache_discovery=True):
        assert (name, version) == ("drive", "v3")
        fake = self

        class Request:
            def execute(self):
                fake.reads += 1
                return {"storageQuota": dict(fake.quota)}

        return types.SimpleNamespace(about=lambda: types.SimpleNamespace(get=lambda fields: (
            fields == "storageQuota" or pytest.fail(fields)) and Request()))


def load_helpers(which: str, check: bool = True) -> dict:
    g: dict = {}
    exec(compile(ast.Module(helper_nodes(which), []), which, "exec"), g)  # noqa: S102 -- the notebook's own text
    g["CHECK_DRIVE_SPACE"] = check
    return g


@pytest.mark.parametrize("which", list(SETTINGS))
def test_room_is_read_from_the_drive_api_and_access_is_asked_once(which, monkeypatch):
    drive = FakeDrive(monkeypatch, {"limit": str(200 * GiB), "usage": str(50 * GiB)})
    g = load_helpers(which)
    assert g["MIN_FREE_GB"] == 20
    ok, note = g["drive_room"](10 * GiB)
    assert ok and "150.0 GiB free of 200.0 GiB" in note and "leaving about 140.0 GiB" in note
    assert g["drive_room"](125 * GiB)[0] is True       # 25 GiB left
    assert g["drive_room"](131 * GiB)[0] is False      # 19 GiB left < MIN_FREE_GB
    assert (drive.sign_ins, drive.reads) == (1, 3)     # one sign-in per session, a fresh quota read per check


@pytest.mark.parametrize("which", list(SETTINGS))
def test_nothing_to_write_asks_for_nothing(which, monkeypatch):
    drive = FakeDrive(monkeypatch, {"limit": str(30 * GiB), "usage": str(29 * GiB)})
    assert load_helpers(which)["drive_room"](0) == (True, "Drive: nothing to write")
    assert (drive.sign_ins, drive.reads) == (0, 0)


@pytest.mark.parametrize("which", list(SETTINGS))
def test_check_off_and_no_limit(which, monkeypatch):
    drive = FakeDrive(monkeypatch, {"usage": str(500 * GiB)})       # an account with no storage limit
    ok, note = load_helpers(which, check=False)["drive_room"](GiB)
    assert ok and "NOT checked" in note and drive.sign_ins == 0
    ok, note = load_helpers(which)["drive_room"](GiB)
    assert ok and "no storage limit" in note
    assert load_helpers(which)["drive_space"]() == {"limit": None, "usage": 500 * GiB, "free": None}


def test_both_notebooks_carry_the_same_helper():
    assert [ast.dump(n) for n in helper_nodes("gradio")] == [ast.dump(n) for n in helper_nodes("downloader")]


@pytest.mark.parametrize("nb", [GRADIO, DOWNLOADER], ids=["gradio", "downloader"])
def test_no_cell_reads_drive_space_from_the_mount(nb):
    text = "\n".join(code_cells(nb))
    assert not re.search(r"disk_usage\(\s*['\"]/content/drive", text)
    assert not re.search(r"\bdf\b[^\n]*/content/drive", text)


def test_gradio_writes_to_drive_only_after_drive_room():
    s8 = cell(GRADIO, "#@title 8)")
    assert s8.index("drive_room(nd)") < s8.index("ml.sync(")
    assert re.search(r"drive_room\(\d[^)]*\) if ml\.vae_conversions_needed\(", s8)


def install_lines(src: str) -> list[str]:
    """The cell's `!uv pip install` commands, continuation lines joined."""
    return [m.replace("\\\n", " ") for m in re.findall(r"!uv pip install(?:[^\n]*\\\n)*[^\n]*", src)]


def test_step6_leaves_torch_to_colab():
    s6 = cell(GRADIO, "#@title 6) Install the packages")
    assert "--python {sys.executable} --system-site-packages" in s6
    lines = install_lines(s6)
    main = [l for l in lines if "torch torchvision" not in l]
    fallback = [l for l in lines if "torch torchvision" in l]
    assert len(main) == 2 and len(fallback) == 1
    assert not any(re.search(r"\btorch(vision)?\b", l) for l in main)
    deps = [l for l in main if "--no-deps" not in l]
    no_deps = [l for l in main if "--no-deps" in l]
    assert len(deps) == len(no_deps) == 1
    assert re.search(r"\baccelerate\b", no_deps[0]) and re.search(r"\bpeft\b", no_deps[0])
    assert not re.search(r"\b(accelerate|peft)\b", deps[0])
    # the fallback runs only when torch is not importable in the venv, and the cell stops if the pipeline does not load
    assert re.search(r"if subprocess\.run\(\[[^\n]*'import torch, torchvision'\][^\n]*\)\.returncode:\n[^\n]*\n *!uv pip install[^\n]*torch torchvision", s6)
    assert "from diffusers import QwenImage21Pipeline" in s6 and "if r.returncode: raise SystemExit(" in s6
