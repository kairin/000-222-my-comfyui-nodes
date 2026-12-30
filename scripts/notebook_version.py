#!/usr/bin/env -S uv run python
"""Version of the LoRA downloader notebook, computed from what is shipped: a hash of every cell's type and text, in order.

Outputs, outputs metadata and cell ids are ignored. The last code cell computes the same value at run time,
so a run log shows exactly which shipped version produced it. No number to bump: any edit changes the hash.

The notebook file is named after its version: qwen-lora-downloader_<date>-<time>_<hash>.ipynb. Only one such file
exists at a time. The file LATEST_NOTEBOOK.txt holds its current name; step 0 of the notebook reads it to find
the GitHub version to compare with.

  uv run python scripts/notebook_version.py            -> print the version of the current notebook
  uv run python scripts/notebook_version.py --release  -> after editing: rename the notebook to its new version
                                                          name (git mv) and update LATEST_NOTEBOOK.txt

A second notebook, the Gradio app (qwen-image-gradio_<date>-<time>_<hash>.ipynb, pointer LATEST_GRADIO_NOTEBOOK.txt), uses
the same rules. Select it with --notebook gradio (the default is the downloader). That notebook downloads its app files
from GitHub at run time, so a cell holds their SHA-256 hashes (the line starting 'APP_SHA256 ='). --release refreshes
that line from the files before it computes the version, so the version covers the app code too:

  uv run python scripts/notebook_version.py --notebook gradio --release
"""

import copy
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

NOTEBOOKS = {
    "downloader": {
        "prefix": "qwen-lora-downloader",
        "pointer": "LATEST_NOTEBOOK.txt",
        "app_files": (),
    },
    "gradio": {
        "prefix": "qwen-image-gradio",
        "pointer": "LATEST_GRADIO_NOTEBOOK.txt",
        "app_files": (
            "qwen-image-gradio/app.py",
            "qwen-image-gradio/qwen_lora.py",
            "qwen-image-gradio/model_list.py",
            "qwen-image-gradio/tools/convert_comfy_vae.py",
            "qwen-image-gradio/ui_style.py",
        ),
        "app_dirs": ("qwen-image-gradio/tabs",),
    },  # every file git tracks there (a new tool ships once git-added)
}
APP_HASH_LINE = "APP_SHA256 ="


def vision_lab_launcher(notebook):
    """Generate the direct Colab link from the same checked cells as the release."""
    launcher = copy.deepcopy(notebook)
    step = next(
        c for c in launcher["cells"] if "".join(c["source"]).startswith("#@title 0)")
    )
    lines = "".join(step["source"]).splitlines(True)
    settings = [i for i, line in enumerate(lines) if line.startswith("GITHUB_REF =")]
    if len(settings) != 1 or not lines[settings[0]].startswith(
        "GITHUB_REF = 'release-v-*'"
    ):
        raise ValueError("Expected one release setting in Vision Lab step 0")
    lines[settings[0]] = "GITHUB_REF = 'auto'\n"
    step["source"] = lines
    return launcher


def tracked_files(root, dirs):
    """The files git tracks (committed or staged) under dirs, sorted; caches and untracked files are left out."""
    if not dirs:
        return ()
    out = subprocess.run(
        ["git", "-C", root, "ls-files", "--", *dirs],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return tuple(
        sorted(path for path in out.splitlines() if path and "__pycache__" not in path)
    )


def notebook_version(nb):
    # also ignores the one setting line of step 0 (GITHUB_REF), so pinning a commit does not change the version
    h = hashlib.sha256()
    for c in nb["cells"]:
        src = (
            c["source"].splitlines(True)
            if isinstance(c["source"], str)
            else c["source"]
        )
        text = "".join(line for line in src if not line.startswith("GITHUB_REF ="))
        h.update((c["cell_type"] + "\n" + text + "\n\0").encode())
    return h.hexdigest()[:12]


def current_notebook(root, prefix):
    found = glob.glob(os.path.join(root, prefix + "*.ipynb"))
    if len(found) != 1:
        sys.exit(f"expected exactly one {prefix}*.ipynb in {root}, found {len(found)}")
    return found[0]


def app_hashes(root, app_files):
    """SHA-256 of each app file, as the one-line dict stored in the notebook."""
    out = {}
    for f in app_files:
        with open(os.path.join(root, f), "rb") as fh:
            out[f] = hashlib.sha256(fh.read()).hexdigest()
    return APP_HASH_LINE + " " + json.dumps(out, sort_keys=True) + "\n"


def refresh_app_hashes(nb, line):
    """Replace the APP_SHA256 line in the notebook (exactly one cell must hold it). Returns True if it changed."""
    hits = [
        (c, i)
        for c in nb["cells"]
        if c["cell_type"] == "code"
        for i, source_line in enumerate(
            c["source"]
            if isinstance(c["source"], list)
            else c["source"].splitlines(True)
        )
        if source_line.startswith(APP_HASH_LINE)
    ]
    if len(hits) != 1:
        sys.exit(
            f"expected exactly one line starting {APP_HASH_LINE!r} in the notebook, found {len(hits)}"
        )
    cell, i = hits[0]
    src = (
        cell["source"]
        if isinstance(cell["source"], list)
        else cell["source"].splitlines(True)
    )
    changed = src[i] != line
    src[i] = line
    cell["source"] = src
    return changed


def sync_release_check(nb, root):
    """Keep the readable release resolver identical in all three notebooks."""
    start = "# --- start release selector ---\n"
    end = "# --- end release selector ---"
    template = Path(root, "scripts", "colab_release.py").read_text(encoding="utf-8")
    step = next(c for c in nb["cells"] if "".join(c["source"]).startswith("#@title 0)"))
    src = "".join(step["source"])
    if src.count(start) != 1 or src.count(end) != 1:
        sys.exit("Expected one release selector in step 0")
    updated = src.split(start)[0] + start + template + end + src.split(end)[1]
    if updated != src:
        step["source"] = updated.splitlines(True)
        return True
    return False


if __name__ == "__main__":
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    which = (
        sys.argv[sys.argv.index("--notebook") + 1]
        if "--notebook" in sys.argv
        else "downloader"
    )
    if which not in NOTEBOOKS:
        sys.exit(f"--notebook must be one of {sorted(NOTEBOOKS)}")
    PREFIX, POINTER, APP_FILES = (
        NOTEBOOKS[which][k] for k in ("prefix", "pointer", "app_files")
    )
    APP_FILES = APP_FILES + tracked_files(root, NOTEBOOKS[which].get("app_dirs", ()))
    path = current_notebook(root, PREFIX)
    with open(path) as fh:
        nb = json.load(fh)
    changed = sync_release_check(nb, root)
    if APP_FILES:
        changed |= refresh_app_hashes(nb, app_hashes(root, APP_FILES))
    if changed and "--release" in sys.argv:
        with open(path, "w") as fh:
            json.dump(nb, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
    elif changed:
        print(
            "WARNING: release selector or app hashes changed. Run with --release.",
            file=sys.stderr,
        )
    v = notebook_version(nb)
    if "--release" not in sys.argv:
        print(v)
        sys.exit()
    name = f"{PREFIX}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}_{v}.ipynb"
    if os.path.basename(path).endswith(f"_{v}.ipynb"):
        name = os.path.basename(path)  # unchanged content: keep the name
    elif os.path.basename(path) != name:
        subprocess.run(
            ["git", "-C", root, "mv", os.path.basename(path), name], check=True
        )
    with open(os.path.join(root, POINTER), "w") as fh:
        fh.write(name + "\n")
    if which == "gradio":
        shortcut = Path(root, "notebooks", "Vision_Lab.ipynb")
        shortcut.write_text(
            json.dumps(vision_lab_launcher(nb), indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", root, "add", str(shortcut)], check=True)
    subprocess.run(["git", "-C", root, "add", POINTER], check=True)
    print(name)
