"""The LoRA downloader's step 7 manifest rule, run from the released notebook cell itself (so text and test cannot drift).

A .safetensors file goes in lora_manifest.json when its own step-6 record says ok, or, when it has no record this run,
when the ledger vouches for it. One failed file must not remove the verified files of the same URL from the app.
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def manifest_block() -> str:
    nb = json.loads((ROOT / (ROOT / "LATEST_NOTEBOOK.txt").read_text().strip()).read_text())
    cell = next(c for c in nb["cells"] if c.get("id") == "cell-12")
    src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
    return src[src.index("# --- manifest"): src.index("# --- end manifest ---")]


def item(repo, paths, status="ok", records=None):
    t = {"repo": repo, "url": f"https://huggingface.co/{repo}", "dest": f"/drive/qwen-loras/{repo.split('/')[-1]}",
         "status": status, "files": [{"path": p, "sha256": "a" * 64, "size": 1} for p in paths]}
    if records is not None:
        t["records"] = [{"path": p, "status": s} for p, s in records.items()]
    return t


def run(targets, vouched=(), show=".", hide="$^"):
    g = {"TARGETS": targets, "APP_SHOW": show, "APP_HIDE": hide, "re": re, "os": os,
         "in_ledger": lambda t, f: (t["repo"], f["path"]) in set(vouched)}
    exec(manifest_block(), g)  # noqa: S102 -- runs the notebook cell's own text, from this repo, on purpose
    return [(m["repo"], m["path_in_repo"]) for m in g["manifest"]]


def test_one_failed_file_keeps_the_verified_files_of_its_url():
    t = item("o/A", ["good.safetensors", "bad.safetensors"], status="VERIFY FAILED: ['bad.safetensors']",
             records={"good.safetensors": "ok", "bad.safetensors": "HASH MISMATCH"})
    assert run([t]) == [("o/A", "good.safetensors")]


def test_a_failed_download_keeps_the_files_the_ledger_vouches_for():
    t = item("o/A", ["old.safetensors", "new.safetensors"], status="download failed (exit 1)")  # no records this run
    assert run([t], vouched={("o/A", "old.safetensors")}) == [("o/A", "old.safetensors")]


def test_a_failed_record_wins_over_the_ledger():
    t = item("o/A", ["x.safetensors"], status="VERIFY FAILED", records={"x.safetensors": "HASH MISMATCH"})
    assert run([t], vouched={("o/A", "x.safetensors")}) == []


def test_a_skipped_url_counts_through_the_ledger_and_a_fully_failed_one_adds_nothing():
    skipped = item("o/A", ["a.safetensors"])                      # all in the ledger: step 6 skips it, no records
    failed = item("o/B", ["b.safetensors"], status="download failed (exit 1)")
    assert run([skipped, failed], vouched={("o/A", "a.safetensors")}) == [("o/A", "a.safetensors")]


def test_show_hide_and_file_type_still_apply():
    t = item("o/A", ["lora.safetensors", "checkpoint-500/lora.safetensors", "README.md"],
             records={"lora.safetensors": "ok", "checkpoint-500/lora.safetensors": "ok", "README.md": "ok"})
    assert run([t], hide="checkpoint") == [("o/A", "lora.safetensors")]
