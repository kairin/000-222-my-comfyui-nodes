#!/usr/bin/env -S uv run python
"""Version of qwen-lora-downloader.ipynb, computed from what is shipped: a hash of every cell's type and text, in order.

Outputs, outputs metadata and cell ids are ignored. The notebook's last cell computes the same value at run time,
so a run log shows exactly which shipped version produced it. No number to bump: any edit changes the hash.

  uv run python scripts/notebook_version.py [notebook.ipynb]          -> 12-hex content hash
  uv run python scripts/notebook_version.py --name [notebook.ipynb]   -> <date>-<time>-<hash>, for naming a release or tag
"""
import datetime, hashlib, json, sys


def notebook_version(nb):
    h = hashlib.sha256()
    for c in nb['cells']:
        h.update((c['cell_type'] + '\n' + ''.join(c['source']) + '\n\0').encode())
    return h.hexdigest()[:12]


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--name']
    path = args[0] if args else 'qwen-lora-downloader.ipynb'
    v = notebook_version(json.load(open(path)))
    print(f"{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{v}" if '--name' in sys.argv else v)
