"""Prepare pinned extra dependencies before allocation. Never install on a GPU VM."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def abi():
    return [
        sys.implementation.cache_tag,
        platform.machine(),
        platform.libc_ver()[1],
        metadata.version("torch"),
    ]


def inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unsupported package symlink")
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(root).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return files


def build(lock, root):
    if shutil.which("nvidia-smi") or Path("/dev/nvidia0").exists():
        raise RuntimeError("Use a matching CPU-only staging environment")
    root.mkdir()
    packages = root / "packages"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--require-hashes",
            "--only-binary=:all:",
            "--no-compile",
            "--no-deps",
            "--target",
            str(packages),
            "-r",
            str(lock.resolve()),
        ],
        check=True,
    )
    if (packages / "torch").exists():
        raise ValueError("Keep the platform CUDA-enabled torch installation")
    manifest = json.dumps(
        {"abi": abi(), "files": inventory(packages)}, sort_keys=True
    ).encode()
    (root / "runtime.json").write_bytes(manifest)
    print(
        "PASS prepared extras. Retain this digest outside Drive",
        hashlib.sha256(manifest).hexdigest(),
    )


def verify(root, digest):
    raw = (root / "runtime.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("BLOCKED runtime manifest mismatch")
    approved = json.loads(raw)
    if (
        approved["abi"] != abi()
        or not approved["files"]
        or inventory(root / "packages") != approved["files"]
    ):
        raise ValueError("BLOCKED rebuild dependencies offline for this base runtime")
    print("PASS compatible staged packages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "value",
        help="fully pinned extras lock file for build or trusted digest for verify",
    )
    args = parser.parse_args()
    if args.action == "build":
        build(Path(args.value), args.root)
    else:
        verify(args.root, args.value)
