"""Offline checks for docs/requirements-ledger.md links, statuses, and privacy."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = REPO_ROOT / "docs" / "requirements-ledger.md"

ALLOWED_STATUSES = frozenset(
    {
        "Published / Frozen",
        "Live verified",
        "Partially live-verified",
        "Built (offline verified)",
        "Not started",
        "Blocked / Waiting",
    }
)

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
REQ_ID_RE = re.compile(r"^(?:VL|COLAB|PLATFORM|SECURITY)-[A-Z0-9-]+$")
FORBIDDEN_PATTERNS = (
    ("private IP", re.compile(r"\b192\.168\.\d+\.\d+\b|192\.168\.")),
    ("local /mnt/ path", re.compile(r"/mnt/")),
    ("local /fast/ path", re.compile(r"/fast/")),
    ("local hostname r5090", re.compile(r"\br5090\b", re.IGNORECASE)),
    ("local hostname kkk-rhel", re.compile(r"\bkkk-rhel\b", re.IGNORECASE)),
    ("Hugging Face token prefix", re.compile(r"\bhf_[A-Za-z0-9]{12,}")),
    ("GitHub classic PAT prefix", re.compile(r"\bghp_")),
    ("GitHub fine-grained PAT prefix", re.compile(r"\bgithub_pat_")),
)


def _ledger_text() -> str:
    return LEDGER_PATH.read_text(encoding="utf-8")


def test_ledger_exists():
    assert LEDGER_PATH.is_file()


def test_relative_markdown_links_exist():
    text = _ledger_text()
    missing = []
    for raw_target in LINK_RE.findall(text):
        target = raw_target.strip()
        if not target or target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        rel_path = target.split("#", 1)[0]
        if not rel_path:
            continue
        resolved = (LEDGER_PATH.parent / rel_path).resolve()
        if not resolved.exists():
            missing.append(target)
    assert not missing, f"Broken relative links in {LEDGER_PATH.name}: {missing}"


def test_requirement_rows_use_allowed_statuses():
    text = _ledger_text()
    checked = 0
    invalid = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        req_id = cells[0].strip("`")
        if not REQ_ID_RE.fullmatch(req_id):
            continue
        checked += 1
        status = cells[2].strip("`")
        if status not in ALLOWED_STATUSES:
            invalid.append((req_id, status))
    assert checked >= 10, f"Expected >= 10 requirement rows, found {checked}"
    assert not invalid, f"Disallowed status labels: {invalid}"


def test_ledger_contains_no_private_or_secret_patterns():
    text = _ledger_text()
    hits = [label for label, pattern in FORBIDDEN_PATTERNS if pattern.search(text)]
    assert not hits, f"Forbidden patterns in {LEDGER_PATH.name}: {hits}"
