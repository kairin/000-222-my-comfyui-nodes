"""Both notebooks use the same step layout: one title line, then the details folded away.

The owner asked for the same header in every step of both notebooks: one line of title text, followed by detailed
information that can be collapsed. So each step is a markdown cell `## N) <title>` (the same text as the code cell's
`#@title`, so Colab's form view and the table of contents agree) followed by a `<details>` block, and then the code
cell. The intro is its bold title line followed by a `<details>` block. Every step after step 0 also starts with the
same guard line, so a notebook that step 0 found to be out of date stops in every step (the owner asked for the same
checks in both notebooks).
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POINTERS = {"gradio": "LATEST_GRADIO_NOTEBOOK.txt", "downloader": "LATEST_NOTEBOOK.txt"}
OPEN = "<details><summary>Details</summary>"
CLOSE = "</details>"
TITLE = re.compile(r'#@title (.+?) \{ display-mode: "form" \}$')
GUARD = ("if globals().get('NOTEBOOK_VERIFIED', True) is False: raise SystemExit('STOP: step 0 found that this notebook "
         "is not the GitHub version. Reload it from GitHub.')   # (no step 0 in the notebook = no check)")


def released(kind: str) -> dict:
    return json.loads((ROOT / (ROOT / POINTERS[kind]).read_text().strip()).read_text())


def text(c: dict) -> str:
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def steps(nb: dict) -> list[tuple[str, str, str]]:
    """(title, markdown text, code text) for every code cell, in order."""
    out = []
    cells = nb["cells"]
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            m = TITLE.match(text(c).split("\n", 1)[0])
            assert m, f"code cell {i} has no #@title line: {text(c)[:80]!r}"
            assert cells[i - 1]["cell_type"] == "markdown", f"code cell {i} ({m[1]}) has no heading cell before it"
            out.append((m[1], text(cells[i - 1]), text(c)))
    return out


@pytest.mark.parametrize("kind", POINTERS)
def test_every_step_is_one_title_line_then_folded_details(kind):
    for title, md, _ in steps(released(kind)):
        lines = md.split("\n")
        assert lines[0] == f"## {title}", (lines[0], title)          # the heading says what the code cell's title says
        assert lines[1] == OPEN and lines[-1] == CLOSE, title
        body = [ln for ln in lines[2:-1] if ln.strip()]
        assert body and all(ln.startswith("- ") for ln in body), title
        assert OPEN not in "\n".join(lines[2:]) and md.count(CLOSE) == 1, title


@pytest.mark.parametrize("kind", POINTERS)
def test_the_steps_are_numbered_from_0_without_gaps_and_end_with_the_version(kind):
    titles = [t for t, _, _ in steps(released(kind))]
    assert titles[-1] == "Notebook version"
    numbers = [int(re.match(r"(\d+)\) ", t)[1]) for t in titles[:-1]]
    assert numbers == list(range(len(numbers)))
    assert titles[0].endswith("(run this first)")


@pytest.mark.parametrize("kind", POINTERS)
def test_the_intro_is_its_title_line_then_folded_details(kind):
    lines = text(released(kind)["cells"][0]).split("\n")
    assert re.fullmatch(r"\*\*.+\*\*", lines[0]) and lines[1] == OPEN and lines[-1] == CLOSE


@pytest.mark.parametrize("kind", POINTERS)
def test_every_step_after_step_0_stops_when_step_0_found_an_old_notebook(kind):
    for title, _, code in steps(released(kind)):
        if title[0].isdigit() and not title.startswith("0) "):
            assert code.split("\n")[1] == GUARD, title


def test_the_shared_steps_have_the_same_titles_in_both_notebooks():
    g = [t for t, _, _ in steps(released("gradio"))]
    d = [t for t, _, _ in steps(released("downloader"))]
    assert g[0] == d[0] and g[2] == d[2] == "2) Mount Google Drive" and g[-1] == d[-1]
    assert g[1].startswith("1) Check the tools") and d[1].startswith("1) Check the tools")
