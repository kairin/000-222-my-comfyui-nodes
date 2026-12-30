"""Exercise publication policy without GitHub access, credentials or a runtime."""

import io
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import colab_release as release

ROOT = Path(__file__).resolve().parents[1]
REPO = "example/test"


def entry(tag, **flags):
    return dict(
        {"tag_name": tag, "draft": False, "prerelease": False, "published_at": "test"},
        **flags,
    )


def pages(monkeypatch, *lists):
    requests = Mock(
        side_effect=[io.BytesIO(json.dumps(items).encode()) for items in lists]
    )
    monkeypatch.setattr(release.urllib.request, "urlopen", requests)
    return requests


def test_latest_stable_is_numeric_and_scans_all_pages(monkeypatch):
    first = [entry("release-v-1.0.9")] + [entry("other-v3.0.0")] * 99
    second = [
        entry("release-v-1.0.010"),
        entry("release-v-1.0.200", draft=True),
        entry("release-v-1.0.300", prerelease=True),
        entry("release-v-1.0.400", published_at=None),
        entry("release-v-1.0.500-rc"),
    ]
    requests = pages(monkeypatch, first, second)
    assert release.published_tag(REPO, "release-v-*") == "release-v-1.0.010"
    assert requests.call_count == 2
    assert requests.call_args.args[0].endswith("page=2")


def test_exact_release_and_annotated_tag_use_peeled_commit(monkeypatch):
    tag = "release-v-1.0.001"
    pages(monkeypatch, [entry(tag), entry("release-v-2.0.0")])
    git = Mock(
        return_value=f"{'1' * 40}\trefs/tags/{tag}\n{'2' * 40}\trefs/tags/{tag}^{{}}\n"
    )
    monkeypatch.setattr(subprocess, "check_output", git)
    assert release.resolve_release(REPO, tag) == (tag, "2" * 40)
    assert git.call_args.args[0][-2:] == [f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"]


@pytest.mark.parametrize(
    "selection", ["main", "release-v-*", "release-v-1.0.1", "any-branch"]
)
def test_no_fallback_to_a_branch_or_unpublished_version(monkeypatch, selection):
    pages(monkeypatch, [entry("release-v-1.0.1", draft=True)])
    git = Mock(side_effect=AssertionError("must not read a branch"))
    monkeypatch.setattr(subprocess, "check_output", git)
    with pytest.raises(ValueError):
        release.resolve_release(REPO, selection)
    git.assert_not_called()


def test_ambiguous_versions_require_an_explicit_tag(monkeypatch):
    pages(monkeypatch, [entry("release-v-1.0.01"), entry("release-v-1.0.1")])
    with pytest.raises(ValueError, match="Ambiguous"):
        release.published_tag(REPO, "release-v-*")


def test_notebooks_end_with_a_changelog():
    paths = [ROOT / "notebooks/consolidated_comfy_colab.ipynb"]
    paths.extend(
        ROOT / (ROOT / p).read_text().strip()
        for p in ("LATEST_NOTEBOOK.txt", "LATEST_GRADIO_NOTEBOOK.txt")
    )
    for path in paths:
        cells = json.loads(path.read_text())["cells"]
        assert cells[-1]["cell_type"] == "markdown"
        text = "".join(cells[-1]["source"])
        assert text.startswith("## Changelog") and "CHANGELOG.md" in text


def test_every_notebook_uses_the_same_release_selector():
    resolver = Path(release.__file__).read_text()
    paths = [ROOT / "notebooks/consolidated_comfy_colab.ipynb"]
    paths.extend(
        ROOT / (ROOT / p).read_text().strip()
        for p in ("LATEST_NOTEBOOK.txt", "LATEST_GRADIO_NOTEBOOK.txt")
    )
    for path in paths:
        sources = [
            "".join(cell["source"]) for cell in json.loads(path.read_text())["cells"]
        ]
        assert sum(resolver in source for source in sources) == 1
        assert any(
            "release-v-*" in source and "#@param" in source for source in sources
        )
