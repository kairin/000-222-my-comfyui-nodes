import hashlib
import json
from pathlib import Path

import pytest

from scripts.check_platform_sources import audit, registrations


@pytest.fixture
def sample(tmp_path):
    feature = "specs/008-example"
    directory = tmp_path / feature
    directory.mkdir(parents=True)
    (tmp_path / ".specify").mkdir()
    (tmp_path / ".specify/feature.json").write_text(
        json.dumps({"feature_directory": feature})
    )
    (tmp_path / "AGENTS.md").write_text(
        f"<!-- SPECKIT START -->\nat {feature}/plan.md\n<!-- SPECKIT END -->"
    )
    tasks = directory / "tasks.md"
    tasks.write_text("- [X] T001 done\n- [ ] T002 open\n")
    digest = hashlib.sha256(tasks.read_bytes()).hexdigest()
    base = "a" * 40
    block = f"Base `{base}`\nChecked in source — T001\nOpen in source — T002\n```text\n{digest}  {feature}/tasks.md\n```"
    return tmp_path, base, block


def test_source(sample):
    root, base, block = sample
    assert audit((root, base), block, "008", 2, 1) == "match"
    assert audit(None, block, "008", 2, 1) == "unavailable"


@pytest.mark.parametrize(
    "change",
    [
        "digest",
        "duplicate",
        "state",
        "pointer",
        "context",
        "revision",
        "traversal",
        "missing",
    ],
)
def test_drift(sample, change):
    root, base, block = sample
    if change == "digest":
        (root / "specs/008-example/tasks.md").write_text("private input")
    elif change == "duplicate":
        block = block.replace("T002", "T002 T002")
    elif change == "state":
        block = block.replace("T002", "T001")
    elif change == "pointer":
        (root / ".specify/feature.json").write_text("{}")
    elif change == "context":
        (root / "AGENTS.md").write_text("at specs/008-example/plan.md")
    elif change == "revision":
        base = "b" * 40
    elif change == "traversal":
        block = block.replace("008-example", "008-example/../008-example")
    else:
        (root / "specs/008-example/tasks.md").unlink()
    assert audit((root, base), block, "008", 2, 1) == "changed"


def test_paths():
    data = "worktree /example with space\0HEAD abc\0branch refs/heads/branch\0\0worktree /other\0HEAD def\0detached\0\0"
    assert registrations(data) == {"branch": (Path("/example with space"), "abc")}


@pytest.mark.parametrize("alias", ["./tasks.md", "/tasks.md"])
def test_repeated_artifact_alias(sample, alias):
    root, base, block = sample
    row = block.splitlines()[-2]
    duplicate = row.replace("/tasks.md", "/" + alias)
    block = block.replace(row, row + "\n" + duplicate)
    assert audit((root, base), block, "008", 2, 2) == "changed"
