"""Expand explicitly requested character sets. Accessory images are never identities."""

import hashlib
from pathlib import Path

CHARACTERS = (
    "Character-01.jpeg",
    "Character-02.jpeg",
    "Character-03.jpg",
    "Character-04.jpg",
    "Character-05.jpg",
)
RING = "References/gold-hoop-cross-reference.png"


def expand(root, jobs, names=None):
    output = []
    for item in jobs:
        if item.get("reference_set") != "all-five":
            if "reference_set" in item or not item.get("reference"):
                raise ValueError("Specify one reference or reference_set all-five")
            output.append(item)
            continue
        if "reference" in item:
            raise ValueError("Ambiguous character selection")
        job = dict(item)
        del job["reference_set"]
        folder = Path(root) / "References"
        if folder.is_symlink():
            raise ValueError("Linked reference folder")
        seen = set()
        for name in names or CHARACTERS:
            f = folder / name
            if f.is_symlink() or not f.is_file():
                raise ValueError("Missing character " + name)
            with f.open("rb") as stream:
                h = hashlib.file_digest(stream, "sha256").hexdigest()
            if h in seen:
                raise ValueError("Duplicate character file")
            seen.add(h)
            output.append(dict(job, reference="References/" + name, character_sha256=h))
    return output
