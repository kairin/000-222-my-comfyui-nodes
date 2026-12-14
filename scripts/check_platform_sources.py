"""Compare the dated 011 source inventory with registered local worktrees."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "specs/011-comfyui-platform/sources.md"
# Feature, expected task count and artifact count at consolidation.
SOURCES = (("008", 49, 16), ("009", 90, 9), ("010", 34, 7))


def registrations(data):
    result = {}
    for entry in data.split("\0\0"):
        fields = dict(item.split(" ", 1) for item in entry.split("\0") if " " in item)
        if "branch" in fields:
            result[fields["branch"].removeprefix("refs/heads/")] = (
                Path(fields["worktree"]),
                fields["HEAD"],
            )
    return result


def matches(root, base, block, number, count, total):
    if re.findall(r"^Base `([0-9a-f]{40})`$", block, re.MULTILINE) != [base]:
        return False
    feature = json.loads((root / ".specify/feature.json").read_text())[
        "feature_directory"
    ]
    if not re.fullmatch(rf"specs/{number}-[a-z0-9-]+", feature):
        return False
    context = (root / "AGENTS.md").read_text()
    sections = re.findall(
        r"<!-- SPECKIT START -->(.*?)<!-- SPECKIT END -->", context, re.DOTALL
    )
    if len(sections) != 1 or sections[0].strip().splitlines()[-1:] != [
        f"at {feature}/plan.md"
    ]:
        return False
    rows = re.findall(r"^([a-f0-9]{64})  (.+)$", block, re.MULTILINE)
    if len(rows) != total or len({name for _, name in rows}) != total:
        return False
    tasks = []
    for digest, name in rows:
        path = root / name
        if (
            not name.startswith(feature + "/")
            or Path(name).as_posix() != name
            or path.resolve() != path
            or ".." in path.parts
        ):
            return False
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            return False
        if name == feature + "/tasks.md":
            tasks = re.findall(r"^- \[([ xX])\] (T\d{3})\b", raw.decode(), re.MULTILINE)
    if sorted(task for _, task in tasks) != [f"T{i:03}" for i in range(1, count + 1)]:
        return False
    for label, done in (("Checked", True), ("Open", False)):
        lines = re.findall(rf"^{label} in source — (.+)$", block, re.MULTILINE)
        expected = sorted(task for status, task in tasks if (status != " ") == done)
        if len(lines) != 1 or sorted(lines[0].split()) != (expected or ["none"]):
            return False
    return True


def audit(checkout, block, number, count, total):
    if checkout is None:
        return "unavailable"
    try:
        if matches(*checkout, block, number, count, total):
            return "match"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass
    return "changed"


def main():
    try:
        data = subprocess.check_output(
            ["git", "worktree", "list", "--porcelain", "-z"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        trees = registrations(data)
        blocks = INDEX.read_text().split("\n## ")[1:]
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("Source inventory unavailable")
        return 1
    failed = len(blocks) != len(SOURCES)
    for number, count, total in SOURCES:
        candidates = [block for block in blocks if f"  specs/{number}-" in block]
        status = "changed"
        if len(candidates) == 1:
            branch, _, body = candidates[0].partition("\n")
            status = audit(trees.get(branch), body, number, count, total)
        print(f"{number} {status} (snapshot {count} tasks, {total} files)")
        failed |= status != "match"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
