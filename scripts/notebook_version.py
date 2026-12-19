#!/usr/bin/env -S uv run python
"""Version of the LoRA downloader notebook, computed from what is shipped: a hash of every cell's type and text, in order.

Outputs, outputs metadata and cell ids are ignored. The notebook's last cell computes the same value at run time,
so a run log shows exactly which shipped version produced it. No number to bump: any edit changes the hash.

The notebook file is named after its version: qwen-lora-downloader_<date>-<time>_<hash>.ipynb. Only one such file
exists at a time. The file LATEST_NOTEBOOK.txt holds its current name; step 0 of the notebook reads it to find
the GitHub version to compare with.

  uv run python scripts/notebook_version.py            -> print the version of the current notebook
  uv run python scripts/notebook_version.py --release  -> after editing: rename the notebook to its new version
                                                          name (git mv) and update LATEST_NOTEBOOK.txt
"""
import datetime, glob, hashlib, json, os, subprocess, sys

PREFIX = 'qwen-lora-downloader'
POINTER = 'LATEST_NOTEBOOK.txt'


def notebook_version(nb):
    # also ignores the one setting line of step 0 (GITHUB_REF), so pinning a commit does not change the version
    h = hashlib.sha256()
    for c in nb['cells']:
        src = c['source'].splitlines(True) if isinstance(c['source'], str) else c['source']
        text = ''.join(l for l in src if not l.startswith('GITHUB_REF ='))
        h.update((c['cell_type'] + '\n' + text + '\n\0').encode())
    return h.hexdigest()[:12]


def current_notebook(root):
    found = glob.glob(os.path.join(root, PREFIX + '*.ipynb'))
    if len(found) != 1:
        sys.exit(f'expected exactly one {PREFIX}*.ipynb in {root}, found {len(found)}')
    return found[0]


if __name__ == '__main__':
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    path = current_notebook(root)
    v = notebook_version(json.load(open(path)))
    if '--release' not in sys.argv:
        print(v)
        sys.exit()
    name = f"{PREFIX}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}_{v}.ipynb"
    if os.path.basename(path).endswith(f'_{v}.ipynb'):
        name = os.path.basename(path)           # unchanged content: keep the name
    elif os.path.basename(path) != name:
        subprocess.run(['git', '-C', root, 'mv', os.path.basename(path), name], check=True)
    open(os.path.join(root, POINTER), 'w').write(name + '\n')
    subprocess.run(['git', '-C', root, 'add', POINTER], check=True)
    print(name)
