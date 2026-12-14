#!/usr/bin/env python3
"""Offline inventory and verified staging for a user-provided Colab Drive bundle.

This tool never mounts Drive, installs packages, starts ComfyUI, or downloads
anything.  The operator supplies a locally mounted/copied bundle and separately
performs the generated dependency instructions in Colab after review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

CHUNK_SIZE = 1024 * 1024
REQUIRED_RUNTIME_PATH = "ComfyUI/main.py"
MODEL_PREFIX = "ComfyUI/models/"
NODE_PREFIX = "ComfyUI/custom_nodes/"


class BundleError(ValueError):
    """The supplied bundle or manifest is unsafe or cannot be reproduced."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_path(value: str) -> Path:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts or path == Path("."):
        raise BundleError(f"unsafe bundle path: {value!r}")
    return path


def _assert_no_symlink(path: Path, boundary: Path) -> None:
    """Reject links in a path or between it and the trusted bundle boundary."""
    current = path
    while True:
        if current.is_symlink():
            raise BundleError(f"symlinks are not permitted: {current}")
        if current == boundary:
            return
        if boundary not in current.parents:
            raise BundleError(f"path escapes bundle boundary: {path}")
        current = current.parent


def _reject_weights(relative: str) -> None:
    name = Path(relative)
    placeholder = name.name.startswith("put_") or name.name in {".gitkeep", "README.md"}
    if name.suffix.lower() in {
        ".gguf",
        ".safetensors",
        ".pt",
        ".pth",
        ".bin",
        ".ckpt",
        ".onnx",
    } or (relative.startswith(MODEL_PREFIX) and not placeholder):
        raise BundleError(
            "Drive bundle must exclude model weights. Download from Hugging Face on each new runtime."
        )


def inventory(bundle: Path) -> dict[str, Any]:
    """Create a reproducible file inventory without following symlinks."""
    if bundle.is_symlink():
        raise BundleError("bundle must not be a symlink")
    bundle = bundle.resolve()
    if not bundle.is_dir():
        raise BundleError("bundle must be a real directory")
    files: list[dict[str, object]] = []
    for root, dirs, names in os.walk(bundle, followlinks=False):
        root_path = Path(root)
        for directory in list(dirs):
            if (root_path / directory).is_symlink():
                raise BundleError(
                    f"symlinks are not permitted: {root_path / directory}"
                )
        for name in names:
            file_path = root_path / name
            if file_path.is_symlink():
                raise BundleError(f"symlinks are not permitted: {file_path}")
            if not file_path.is_file():
                raise BundleError(f"only regular files are permitted: {file_path}")
            relative = file_path.relative_to(bundle).as_posix()
            _reject_weights(relative)
            files.append(
                {
                    "path": relative,
                    "size": file_path.stat().st_size,
                    "sha256": _sha256(file_path),
                }
            )
    return {"version": 1, "files": sorted(files, key=lambda entry: str(entry["path"]))}


def _manifest_files(
    manifest: object, *, external_models=True
) -> list[dict[str, object]]:
    if not isinstance(manifest, dict) or set(manifest) != {"version", "files"}:
        raise BundleError("manifest must contain only version and files")
    if manifest["version"] != 1 or not isinstance(manifest["files"], list):
        raise BundleError("unsupported manifest")
    files: list[dict[str, object]] = []
    seen: set[str] = set()
    for entry in manifest["files"]:
        if not isinstance(entry, dict) or set(entry) != {"path", "size", "sha256"}:
            raise BundleError("each manifest file requires path, size, and sha256")
        path = entry["path"]
        size = entry["size"]
        sha256 = entry["sha256"]
        if (
            not isinstance(path, str)
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
        ):
            raise BundleError("invalid manifest path or size")
        if (
            not isinstance(sha256, str)
            or len(sha256) != 64
            or any(c not in "0123456789abcdef" for c in sha256)
        ):
            raise BundleError("invalid manifest SHA-256")
        relative = _relative_path(path).as_posix()
        _reject_weights(relative)
        if relative in seen:
            raise BundleError(f"duplicate manifest path: {relative}")
        seen.add(relative)
        files.append({"path": relative, "size": size, "sha256": sha256})
    paths = {str(entry["path"]) for entry in files}
    if REQUIRED_RUNTIME_PATH not in paths:
        raise BundleError(f"manifest is missing {REQUIRED_RUNTIME_PATH}")
    if not external_models:
        raise BundleError("Only external Hugging Face weights are supported")
    if not any(path.startswith(NODE_PREFIX) for path in paths):
        raise BundleError("manifest must include at least one custom node file")
    return files


def _write_json_no_overwrite(path: Path, payload: object) -> None:
    if path.exists() or path.is_symlink():
        raise BundleError(f"refusing to overwrite existing path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _setup_instructions(manifest_sha256: str) -> str:
    return "\n".join(
        (
            "# Colab ComfyUI setup (operator-reviewed)",
            "",
            f"Pinned manifest SHA-256: `{manifest_sha256}`",
            "",
            "This directory was assembled locally with SHA-256 verification.",
            "It did not install dependencies, access Google Drive, or start ComfyUI.",
            "In a reviewed Colab session, mount the approved Drive location manually, then:",
            "",
            "1. Review requirements.txt and prepare all extra dependencies on a matching CPU runtime using colab_preflight.py build.",
            "2. Run colab_preflight.py verify on staged packages. Stop on mismatch. Never install packages on the GPU VM.",
            "3. Record exact Python, CUDA, torch, ComfyUI, and custom-node revisions.",
            "4. Verify SHA256SUMS.json. Run colab_models.py from the workstation to fetch pinned Hugging Face weights on every new VM before startup.",
            "5. Run only approved synthetic jobs and shut down the runtime when complete.",
            "",
            "No credentials, prompt data, or Drive paths are recorded here.",
            "",
        )
    )


def prepare(
    bundle: Path, manifest_path: Path, destination: Path, *, external_models=True
) -> dict[str, Any]:
    """Copy exactly the manifest files and prove their hashes without overwriting."""
    if destination.exists() or destination.is_symlink():
        raise BundleError(f"destination already exists: {destination}")
    if bundle.is_symlink():
        raise BundleError("bundle must not be a symlink")
    bundle = bundle.resolve()
    if not bundle.is_dir():
        raise BundleError("bundle must be a real directory")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleError(f"cannot read manifest: {exc}") from exc
    files = _manifest_files(manifest, external_models=external_models)
    manifest_sha256 = _sha256(manifest_path)
    destination.mkdir(parents=True)
    copied: list[str] = []
    for entry in files:
        relative = _relative_path(str(entry["path"]))
        source = bundle / relative
        _assert_no_symlink(source, bundle)
        if not source.is_file() or source.stat().st_size != entry["size"]:
            raise BundleError(
                f"source size or SHA-256 differs from manifest: {relative}"
            )
        if _sha256(source) != entry["sha256"]:
            raise BundleError(f"source SHA-256 differs from manifest: {relative}")
        target = destination / relative
        if target.exists() or target.is_symlink():
            raise BundleError(f"refusing to overwrite target: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target, follow_symlinks=False)
        if target.stat().st_size != entry["size"] or _sha256(target) != entry["sha256"]:
            raise BundleError(f"copied SHA-256 verification failed: {relative}")
        copied.append(relative.as_posix())
    _write_json_no_overwrite(destination / "SHA256SUMS.json", manifest)
    instructions = destination / "COLAB_SETUP.md"
    if instructions.exists() or instructions.is_symlink():
        raise BundleError(f"refusing to overwrite existing path: {instructions}")
    instructions.write_text(_setup_instructions(manifest_sha256), encoding="utf-8")
    return {
        "copied": copied,
        "manifest_sha256": manifest_sha256,
        "destination": str(destination),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inventory_parser = subparsers.add_parser(
        "inventory", help="create an offline SHA-256 inventory"
    )
    inventory_parser.add_argument("bundle", type=Path)
    inventory_parser.add_argument("--output", type=Path, required=True)
    prepare_parser = subparsers.add_parser(
        "prepare", help="copy and verify a pinned bundle"
    )
    prepare_parser.add_argument("bundle", type=Path)
    prepare_parser.add_argument("manifest", type=Path)
    prepare_parser.add_argument("destination", type=Path)
    prepare_parser.add_argument(
        "--external-models",
        action="store_true",
        default=True,
        help="Stage runtime only. Verify external weights before launch.",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            result = inventory(args.bundle)
            _write_json_no_overwrite(args.output, result)
            print(
                json.dumps(
                    {"inventory": str(args.output), "files": len(result["files"])},
                    sort_keys=True,
                )
            )
        else:
            print(
                json.dumps(
                    prepare(
                        args.bundle,
                        args.manifest,
                        args.destination,
                        external_models=args.external_models,
                    ),
                    sort_keys=True,
                )
            )
    except BundleError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
