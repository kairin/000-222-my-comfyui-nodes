"""Packet A (Environment) stage runner for Colab v3."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

sys.dont_write_bytecode = True

EXIT_OK = 0
EXIT_HOLD = 10
EXIT_FAIL = 20

DEFAULT_SCRIPTS_DIR = Path(__file__).resolve().parent


def _load_script_module(scripts_dir: Path, name: str) -> ModuleType:
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        path = scripts_dir / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"_g38_{name}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_state_atomic(state_path: Path, payload: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{state_path.name}.",
        suffix=".tmp",
        dir=str(state_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, state_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _maybe_write_fail(
    state_path: Path,
    *,
    nonce: str,
    runtime_type: str | None,
    inventory_sha256: str,
    extras_sha256: str,
) -> None:
    if state_path.exists() and not state_path.is_symlink():
        _write_state_atomic(
            state_path,
            {
                "nonce": nonce,
                "status": "fail",
                "runtime_type": runtime_type,
                "gpu": None,
                "cuda": None,
                "torch": None,
                "inventory_sha256": inventory_sha256,
                "extras_sha256": extras_sha256,
                "bundle_files": [],
            },
        )


def _bundle_files_from_sums(sums_path: Path) -> list[str]:
    try:
        data = json.loads(sums_path.read_text(encoding="utf-8"))
        files = data.get("files", [])
        return [str(entry["path"]) for entry in files if isinstance(entry, dict)]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return []


def _verify_existing_stage(worker: Path, sums_path: Path, inventory: Path) -> list[str]:
    """Verify previously staged bundle files against inventory before retrying CUDA gate (no re-copy)."""
    sums = json.loads(sums_path.read_text(encoding="utf-8"))
    inv = json.loads(inventory.read_text(encoding="utf-8"))
    if not isinstance(sums, dict) or sums != inv or sums_path.is_symlink():
        raise ValueError("SHA256SUMS differs from pinned inventory")
    entries = sums.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Empty staged manifest")
    out = []
    for entry in entries:
        rel_s = entry["path"]
        rel = Path(rel_s)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Unsafe staged path")
        target = worker / rel
        resolved = target.resolve()
        if (
            not resolved.is_relative_to(worker.resolve())
            or target.is_symlink()
            or not target.is_file()
        ):
            raise ValueError("Staged file missing or linked")
        if "size" in entry and target.stat().st_size != entry["size"]:
            raise ValueError("Staged size mismatch")
        if _sha256_file(target) != entry["sha256"]:
            raise ValueError("Staged hash mismatch")
        out.append(str(rel_s))
    return out


def run(config: dict[str, Any], **hooks: Any) -> int:
    """Run CPU staging/preflight first, then CUDA gate last."""
    root = Path(config["root"])
    worker = Path(config["worker"])
    nonce = str(config["nonce"])
    inventory_sha256 = str(config["inventory_sha256"])
    extras_sha256 = str(config["extras_sha256"])
    scripts_dir = Path(config.get("scripts_dir") or DEFAULT_SCRIPTS_DIR)

    bundle = root / "bundle"
    inventory = root / "inventory.json"
    extras = root / "Runtime" / "extras"
    state_path = worker / "state" / "env.json"

    colab_prepare = _load_script_module(scripts_dir, "colab_prepare")
    colab_preflight = _load_script_module(scripts_dir, "colab_preflight")
    colab_models = _load_script_module(scripts_dir, "colab_models")

    # 1. Verify inventory.json is a regular non-symlink file with expected SHA-256.
    try:
        if inventory.is_symlink() or not inventory.is_file():
            raise ValueError("inventory.json missing or symlink")
        if _sha256_file(inventory) != inventory_sha256:
            raise ValueError("inventory.json SHA-256 mismatch")
    except (OSError, ValueError):
        _maybe_write_fail(
            state_path,
            nonce=nonce,
            runtime_type=hooks.get("runtime_type"),
            inventory_sha256=inventory_sha256,
            extras_sha256=extras_sha256,
        )
        return EXIT_FAIL

    # 2. Verify staged extras BEFORE prepare (CPU gate first).
    try:
        colab_preflight.verify(extras, extras_sha256)
    except (ValueError, OSError, json.JSONDecodeError):
        _maybe_write_fail(
            state_path,
            nonce=nonce,
            runtime_type=hooks.get("runtime_type"),
            inventory_sha256=inventory_sha256,
            extras_sha256=extras_sha256,
        )
        return EXIT_FAIL

    # 3. Same-nonce reuse check BEFORE calling prepare.
    reused = False
    bundle_files: list[str] = []
    sums_path = worker / "SHA256SUMS.json"
    comfy_main = worker / "ComfyUI" / "main.py"
    if (
        state_path.is_file()
        and not state_path.is_symlink()
        and sums_path.is_file()
        and comfy_main.is_file()
    ):
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev = None
        if (
            isinstance(prev, dict)
            and prev.get("status") == "ok"
            and prev.get("nonce") == nonce
            and prev.get("inventory_sha256") == inventory_sha256
            and prev.get("extras_sha256") == extras_sha256
        ):
            try:
                bundle_files = _verify_existing_stage(worker, sums_path, inventory)
            except (OSError, ValueError, KeyError, TypeError):
                _maybe_write_fail(
                    state_path,
                    nonce=nonce,
                    runtime_type=hooks.get("runtime_type"),
                    inventory_sha256=inventory_sha256,
                    extras_sha256=extras_sha256,
                )
                return EXIT_FAIL
            reused = True

    # 4. Fresh staging via colab_prepare.prepare (before creating worker/state).
    if not reused:
        try:
            if sums_path.is_file() and comfy_main.is_file():
                bundle_files = _verify_existing_stage(worker, sums_path, inventory)
            else:
                prep = colab_prepare.prepare(
                    bundle, inventory, worker, external_models=True
                )
                bundle_files = list(prep["copied"])
        except (colab_prepare.BundleError, OSError, ValueError, KeyError, TypeError):
            _maybe_write_fail(
                state_path,
                nonce=nonce,
                runtime_type=hooks.get("runtime_type"),
                inventory_sha256=inventory_sha256,
                extras_sha256=extras_sha256,
            )
            return EXIT_FAIL

    # 5. CUDA gate LAST.
    torch_mod = hooks.get("torch_mod")
    if torch_mod is None:
        import torch as torch_mod

    cuda_checker = hooks.get("cuda_checker") or colab_models.check_cuda
    torch_ver = getattr(torch_mod, "__version__", None)
    cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)

    try:
        cuda_checker(torch_mod)
    except Exception:  # noqa: BLE001
        _write_state_atomic(
            state_path,
            {
                "nonce": nonce,
                "status": "hold",
                "runtime_type": hooks.get("runtime_type") or "cpu",
                "gpu": None,
                "cuda": cuda_ver,
                "torch": torch_ver,
                "inventory_sha256": inventory_sha256,
                "extras_sha256": extras_sha256,
                "bundle_files": bundle_files,
            },
        )
        return EXIT_HOLD

    gpu_name = torch_mod.cuda.get_device_name(0)
    _write_state_atomic(
        state_path,
        {
            "nonce": nonce,
            "status": "ok",
            "runtime_type": hooks.get("runtime_type") or "gpu",
            "gpu": gpu_name,
            "cuda": cuda_ver,
            "torch": torch_ver,
            "inventory_sha256": inventory_sha256,
            "extras_sha256": extras_sha256,
            "bundle_files": bundle_files,
        },
    )
    return EXIT_OK
