"""Read-only discovery of approved DINOv3 TensorRT engine variants."""

from dataclasses import dataclass
import hashlib
from pathlib import Path


# (serialized byte count, sha256, known usable batch capacity).  The digest,
# rather than a filename or tensor dimensions, identifies the Meta CLS export.
APPROVED_RECORDS = (
    (13447283868, "8280849e34328ba0be647df84a552b5578cbd6ee68562a7ea93fcd1263d23750", 1),
    (13448774012, "9ba415489c98c36c037e1b26703cc16158527a6ac2630277e630c94169588225", 4),
    (13448771212, "1fe69bd257aa0fc20bfed44350f5305c51251ec6662c48e4d2fd2aad5b19c356", 8),
    (13448770740, "3ff19ec3a23637dbdcefb5a1313ee6948eb8a5748613cc50407133ca5ce27ff3", 16),
    (13448771012, "36e3bdfd6a24fe1c5c51fa88906d925ba9d5b5cb0f181eea459bc568ee85ec3c", 32),
)


@dataclass(frozen=True)
class Variant:
    filename: str
    path: Path
    identity: str
    capacity: int
    file_key: tuple


def approved_variants(records=APPROVED_RECORDS):
    """Return approved records indexed by digest, preserving their size hint."""
    return {digest: (size, capacity) for size, digest, capacity in records}


_facts = {}


def _stat_key(path):
    info = path.stat()
    return (path.resolve(), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _digest(path, key):
    cached = _facts.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    # A candidate that changed while it was read is not safe to bind.
    if _stat_key(path) != key:
        return None
    return digest.hexdigest()


def discover_variants(entries, records=None):
    """Return stable, approved variants ordered by usable capacity and name.

    ``entries`` holds (registered filename, resolved path) pairs.  It permits
    the ComfyUI registry to retain aliases while this selector binds each file
    only once.  No TensorRT or GPU work occurs here.
    """
    return list(iter_variants(entries, records))


def has_potential_variant(entries, records=None):
    """Check byte-count hints only; this intentionally does not hash engines."""
    records = approved_variants() if records is None else records
    sizes = {size for size, _capacity in records.values()}
    for _filename, value in entries:
        try:
            if Path(value).stat().st_size in sizes:
                return True
        except OSError:
            continue
    return False


def iter_variants(entries, records=None):
    """Yield approved variants lazily, hashing only candidates reached by probing."""
    records = approved_variants() if records is None else records
    capacities_by_size = {}
    for size, capacity in records.values():
        capacities_by_size.setdefault(size, set()).add(capacity)
    candidates = []
    for filename, value in entries:
        path = Path(value)
        try:
            key = _stat_key(path)
        except OSError:
            continue
        if key[3] in capacities_by_size:
            candidates.append((str(filename), path, key))
    candidates.sort(key=lambda item: (item[0].casefold(), item[0]))
    seen = set()
    for capacity in sorted({capacity for _, capacity in records.values()}, reverse=True):
        for filename, path, key in candidates:
            if key[1:] in seen or capacity not in capacities_by_size[key[3]]:
                continue
            try:
                digest = _digest(path, key)
            except OSError:
                continue
            approved = records.get(digest)
            if approved is None:
                continue
            _facts[key] = digest
            if approved == (key[3], capacity):
                seen.add(key[1:])
                yield Variant(filename, key[0], digest, capacity, key)
