"""Exercise the direct link with Colab and GitHub responses supplied locally."""

import copy
import io
import json
import subprocess
import sys
import types
import urllib.request
from pathlib import Path

import pytest

from scripts import colab_release, notebook_version

ROOT = Path(__file__).resolve().parents[1]
DIRECT = json.loads((ROOT / "notebooks/Vision_Lab.ipynb").read_text())
POINTER = "LATEST_GRADIO_NOTEBOOK.txt"
NAME = (ROOT / POINTER).read_text().strip()
VERSIONED = json.loads((ROOT / NAME).read_text())


def step(n):
    return next(
        "".join(c["source"])
        for c in DIRECT["cells"]
        if "".join(c["source"]).startswith(f"#@title {n}) ")
    )


def test_direct_link_is_the_checked_notebook_without_a_form():
    assert DIRECT == notebook_version.vision_lab_launcher(VERSIONED)
    assert notebook_version.notebook_version(
        DIRECT
    ) == notebook_version.notebook_version(VERSIONED)
    assert "GITHUB_REF = 'auto'" in step(0)
    assert DIRECT["metadata"]["accelerator"] == "GPU"
    assert all("#@param" not in "".join(c["source"]) for c in DIRECT["cells"])
    assert "".join(DIRECT["cells"][-1]["source"]).startswith("## Changelog")


@pytest.fixture
def session(monkeypatch):
    state = types.SimpleNamespace(
        browser=copy.deepcopy(DIRECT),
        remote=VERSIONED,
        releases=[],
        branch_calls=[],
        scope={},
        notebook_name=NAME,
        banner=[],
        commit="8" * 40,
        requests=[],
    )
    monkeypatch.delenv("QWEN_NOTEBOOK_FILE", raising=False)
    message = types.SimpleNamespace(
        blocking_request=lambda *a, **kw: {"ipynb": state.browser}
    )
    google = types.ModuleType("google")
    colab = types.ModuleType("google.colab")
    google.colab = colab
    colab._message = message
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    import IPython.display

    monkeypatch.setattr(
        IPython.display, "display", lambda item: state.banner.append(item.data)
    )

    def lookup(args, **kw):
        state.branch_calls.append(args[-2])
        return f"{state.commit}\t{args[-2]}\n"

    def get(url, timeout):
        state.requests.append(url)
        if url.startswith("https://api.github.com/"):
            if isinstance(state.releases, Exception):
                raise state.releases
            return io.BytesIO(json.dumps(state.releases).encode())
        assert f"/{state.commit}/" in url
        if url.endswith("/" + POINTER):
            return io.BytesIO(state.notebook_name.encode())
        if url.endswith("/" + NAME):
            return io.BytesIO(json.dumps(state.remote).encode())
        raise AssertionError(url)

    monkeypatch.setattr(subprocess, "check_output", lookup)
    monkeypatch.setattr(urllib.request, "urlopen", get)
    return state


def run(state):
    source = step(0)
    exec(source[source.index("GITHUB_REF =") :], state.scope)  # noqa: S102


def release(tag, **extra):
    return {
        "tag_name": tag,
        "published_at": "today",
        "draft": False,
        "prerelease": False,
        **extra,
    }


def test_new_published_release_is_seen_on_next_run(session, capsys):
    run(session)
    assert session.scope["NOTEBOOK_VERIFIED"] is True
    assert session.branch_calls == ["refs/heads/" + colab_release.PREVIEW_BRANCH]
    assert "review build" in capsys.readouterr().out
    session.releases = [
        release("release-v-1.0.9"),
        release("release-v-2.0.0", prerelease=True),
        release("release-v-1.0.10"),
        release("release-v-9.0.0", draft=True),
    ]
    session.commit = "9" * 40
    run(session)
    assert session.scope["NOTEBOOK_VERIFIED"] is True
    assert session.branch_calls[-1] == "refs/tags/release-v-1.0.10"
    assert session.scope["GITHUB_REF"] == session.commit
    assert "review build" not in capsys.readouterr().out
    session.releases.append(release("release-v-2.0.0"))
    session.commit = "a" * 40
    run(session)
    assert session.branch_calls[-1] == "refs/tags/release-v-2.0.0"
    assert session.scope["GITHUB_REF"] == session.commit


@pytest.mark.parametrize(
    "error",
    [
        OSError(),
        {"message": "rate limited"},
        [release("release-v-1.0.001"), release("release-v-1.0.1")],
    ],
)
def test_failed_release_query_never_switches_to_preview(session, error):
    session.releases = error
    session.scope.update(NOTEBOOK_VERIFIED=True, APP_VERIFIED_AT=session.commit)
    with pytest.raises(SystemExit, match="looking up the release"):
        run(session)
    assert session.scope["NOTEBOOK_VERIFIED"] is False
    assert session.scope["APP_VERIFIED_AT"] is None
    assert session.branch_calls == []


def test_stale_copy_gets_a_direct_link_to_the_release(session):
    session.releases = [release("release-v-1.0.1")]
    session.browser["cells"][0]["source"] = "edited"
    with pytest.raises(SystemExit, match="Reload it from GitHub"):
        run(session)
    assert "/" + session.commit + "/notebooks/Vision_Lab.ipynb" in session.banner[0]
    assert session.scope["NOTEBOOK_VERIFIED"] is False


def test_extra_assignment_cannot_be_ignored_as_a_form_change(session):
    session.browser["cells"][3]["source"] = step(0).replace(
        "GITHUB_REF = 'auto'", "GITHUB_REF = 'auto'; x = 1"
    )
    with pytest.raises(SystemExit, match="invalid version setting"):
        run(session)
    assert session.scope["NOTEBOOK_VERIFIED"] is False


def test_bad_release_filename_stops_before_download(session):
    session.notebook_name = "../other.ipynb"
    with pytest.raises(SystemExit, match="invalid notebook filename"):
        run(session)
    assert len(session.requests) == 2


def test_auto_drive_inputs_are_read_only_and_unambiguous(tmp_path):
    library = tmp_path / "old models"
    library.mkdir()
    (library / "model_urls.txt").write_text("test")
    scope = {
        "NOTEBOOK_VERIFIED": True,
        "AUTO_LAUNCH": True,
        "input": lambda *_: pytest.fail("unexpected prompt"),
    }
    code = step(2).replace("/content/drive/MyDrive", str(tmp_path))
    exec(code, scope)  # noqa: S102
    assert scope["READ_MODEL_DIR"] == str(library)
    assert Path(scope["DRIVE_MODELS_DIR"]).is_relative_to(tmp_path / "ComfyUI")
    assert (library / "model_urls.txt").read_text() == "test"
    other = tmp_path / "other models"
    other.mkdir()
    (other / "model_urls.txt").write_text("another")
    with pytest.raises(SystemExit, match="multiple model list"):
        exec(code, scope)  # noqa: S102


def test_gpu_and_secrets_checked_before_downloads(session, capsys):
    calls = []
    colab = sys.modules["google.colab"]
    colab.userdata = types.SimpleNamespace(
        get=lambda name: calls.append(name) or "fake-private-value"
    )
    tail = step(1).split("# --- end tool check ---")[1]
    scope = {
        "AUTO_LAUNCH": True,
        "GPU_INFO": None,
        "DOWNLOAD_ONLY": "auto",
        "OFFLOAD": True,
    }
    for gpu in (None, {"memory_gib": 15}):
        scope["GPU_INFO"] = gpu
        with pytest.raises(SystemExit, match="GPU"):
            exec(tail, scope)  # noqa: S102
    assert not calls
    scope["GPU_INFO"] = {"memory_gib": 40}
    exec(tail, scope)  # noqa: S102
    assert calls == ["HF_TOKEN", "QWEN_APP_PASSWORD"]
    assert "fake-private-value" not in capsys.readouterr().out
    colab.userdata.get = lambda key: None if key == "QWEN_APP_PASSWORD" else "test"
    with pytest.raises(SystemExit, match="Notebook access for QWEN_APP_PASSWORD"):
        exec(tail, scope)  # noqa: S102


def test_failed_file_download_and_post_download_edits_block_launch(
    session, tmp_path, monkeypatch
):
    run(session)
    app = tmp_path / "app"
    code = step(5).replace("APP = '/content/app'", f"APP = {str(app)!r}")
    prefix = f"https://raw.githubusercontent.com/{session.scope['REPOSITORY']}/{session.commit}/"

    def read(url, timeout):
        assert url.startswith(prefix)
        return io.BytesIO((ROOT / url.removeprefix(prefix)).read_bytes())

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"wrong")
    )
    with pytest.raises(SystemExit, match="does not match"):
        exec(code, session.scope)  # noqa: S102
    assert session.scope["APP_VERIFIED_AT"] is None
    with pytest.raises(SystemExit, match="not been verified"):
        exec(step(9), session.scope)  # noqa: S102
    monkeypatch.setattr(urllib.request, "urlopen", read)
    exec(code, session.scope)  # noqa: S102
    assert session.scope["APP_VERIFIED_AT"] == session.commit
    (app / "app.py").write_text("changed")
    with pytest.raises(SystemExit, match="changed app file"):
        exec(step(9), session.scope)  # noqa: S102
