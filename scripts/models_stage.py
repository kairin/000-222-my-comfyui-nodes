"""Colab models stage for verified Hugging Face weight staging."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_SCRIPTS_DIR = Path(__file__).resolve().parent
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _load_colab_models(scripts_dir: str | Path) -> Any:
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod_path = Path(scripts_dir) / "colab_models.py"
        spec = importlib.util.spec_from_file_location("_colab_models_stage", mod_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load colab_models.py from {mod_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = prev


def _has_symlink(path: Path) -> bool:
    return path.is_symlink()


def _path_or_parents_symlinked(path: Path, boundary: Path) -> bool:
    cur = path
    while True:
        if cur.is_symlink():
            return True
        if cur == boundary:
            return False
        if boundary not in cur.parents:
            return True
        cur = cur.parent


def _write_json_atomic(state_dir: Path, target: Path, payload: dict[str, Any]) -> None:
    if (
        _has_symlink(state_dir.parent)
        or _has_symlink(state_dir)
        or _has_symlink(target)
    ):
        raise ValueError("Unsafe symlink in state path")
    state_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".models_", suffix=".tmp", dir=str(state_dir)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _map_models(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "repository": row["repo"],
            "revision": row["revision"],
            "size": row["bytes"],
            "sha256": row["sha256"],
            "target": row["target"],
        }
        for row in rows
    ]


def _make_default_fetch(token: str):
    def _fetch(row: dict[str, Any], stage: Path) -> None:
        executable = shutil.which("hf")
        if not executable:
            raise FileNotFoundError("hf CLI unavailable")
        subprocess.run(  # nosec B603
            [
                executable,
                "download",
                row["repo"],
                row["file"],
                "--revision",
                row["revision"],
                "--local-dir",
                str(stage),
            ],
            env={
                "PATH": os.environ.get("PATH", ""),
                "HOME": str(stage),
                "HF_TOKEN": token,
                "HF_ENDPOINT": "https://huggingface.co",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            },
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            timeout=7200,
        )

    return _fetch


def _cleanup_targets(models_root: Path, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        target = models_root / row["target"]
        if not target.is_symlink() and target.is_file():
            with contextlib.suppress(OSError):
                target.unlink()


def _fail_state(
    state_dir: Path,
    models_state_path: Path,
    nonce: str,
    manifest_sha256: str,
    *,
    require_existing_dir: bool = False,
) -> int:
    payload = {
        "nonce": nonce,
        "status": "fail",
        "manifest_sha256": manifest_sha256,
        "models": [],
        "pulled_fresh": False,
    }
    if require_existing_dir and (not state_dir.is_dir() or _has_symlink(state_dir)):
        return 20
    with contextlib.suppress(Exception):
        _write_json_atomic(state_dir, models_state_path, payload)
    return 20


def run(config: dict[str, Any], **hooks: Any) -> int:
    """Execute the Colab models stage and return 0 (ok), 10 (hold), or 20 (fail)."""
    nonce = str(config.get("nonce") or "")
    manifest_sha256 = str(config.get("manifest_sha256") or "")
    worker_dir = Path(config["worker"])
    state_dir = worker_dir / "state"
    env_state_path = state_dir / "env.json"
    models_state_path = state_dir / "models.json"
    root_dir = Path(config["root"])
    comfy_dir = worker_dir / "ComfyUI"
    models_root = comfy_dir / "models"

    # 1. Predecessor gate (check env.json BEFORE anything else)
    if (
        not nonce
        or _has_symlink(worker_dir)
        or _has_symlink(state_dir)
        or _has_symlink(env_state_path)
        or _has_symlink(models_state_path)
    ):
        return _fail_state(
            state_dir,
            models_state_path,
            nonce,
            manifest_sha256,
            require_existing_dir=True,
        )

    try:
        env_data = json.loads(env_state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _fail_state(
            state_dir,
            models_state_path,
            nonce,
            manifest_sha256,
            require_existing_dir=True,
        )

    if (
        not isinstance(env_data, dict)
        or env_data.get("status") != "ok"
        or env_data.get("nonce") != nonce
    ):
        return _fail_state(
            state_dir,
            models_state_path,
            nonce,
            manifest_sha256,
            require_existing_dir=True,
        )

    # 2. Load colab_models and validate manifest + paths + symlinks
    try:
        colab_models = _load_colab_models(
            config.get("scripts_dir") or DEFAULT_SCRIPTS_DIR
        )
    except Exception:  # noqa: BLE001 - fail closed on loader error
        return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)

    if not _HEX64_RE.fullmatch(manifest_sha256):
        return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)

    if (
        _has_symlink(root_dir)
        or _has_symlink(root_dir / ".env")
        or _has_symlink(root_dir / "models.json")
        or _has_symlink(comfy_dir)
        or _has_symlink(models_root)
    ):
        return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            manifest_path = colab_models.configure(root_dir)
        if _has_symlink(manifest_path):
            return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)
        raw_manifest = manifest_path.read_bytes()
        if hashlib.sha256(raw_manifest).hexdigest() != manifest_sha256:
            return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)
        rows = json.loads(raw_manifest)
        if not isinstance(rows, list) or not rows:
            return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)
        seen_targets: set[Path] = set()
        for row in rows:
            colab_models.validate(row)
            target = models_root / row["target"]
            if target in seen_targets:
                return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)
            if _path_or_parents_symlinked(target, models_root):
                return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)
            seen_targets.add(target)
    except Exception:  # noqa: BLE001 - fail closed on manifest validation error
        return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)

    active_checker = hooks.get("checker") or colab_models.check
    mapped_models = _map_models(rows)

    # 3. Same-nonce vs new-nonce check
    existing_state: dict[str, Any] | None = None
    if models_state_path.exists():
        try:
            loaded = json.loads(models_state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_state = loaded
        except (OSError, json.JSONDecodeError):
            existing_state = None

    if (
        existing_state is not None
        and existing_state.get("status") == "ok"
        and existing_state.get("nonce") == nonce
        and existing_state.get("manifest_sha256") == manifest_sha256
    ):
        try:
            for row in rows:
                target = models_root / row["target"]
                if _has_symlink(target):
                    raise ValueError("Symlink target rejected")
                active_checker(target, row)
        except Exception:  # noqa: BLE001 - fail closed on same-nonce check failure
            return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)

        _write_json_atomic(
            state_dir,
            models_state_path,
            {
                "nonce": nonce,
                "status": "ok",
                "manifest_sha256": manifest_sha256,
                "models": mapped_models,
                "pulled_fresh": False,
            },
        )
        return 0

    # 4. New nonce: obtain HF_TOKEN BEFORE removing weights or calling fetch
    secret_getter = hooks.get("secret_getter")
    try:
        if secret_getter is not None:
            token = secret_getter()
        else:
            from google.colab import userdata  # type: ignore[import-not-found]

            token = userdata.get("HF_TOKEN")
    except Exception:  # noqa: BLE001 - treat missing/errored secret as hold
        token = None

    if not isinstance(token, str) or not token.strip():
        _write_json_atomic(
            state_dir,
            models_state_path,
            {
                "nonce": nonce,
                "status": "hold",
                "manifest_sha256": manifest_sha256,
                "models": [],
                "pulled_fresh": False,
            },
        )
        return 10

    # Force a fresh pull on new nonce by removing existing regular target files
    for row in rows:
        target = models_root / row["target"]
        if _has_symlink(target):
            return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)
        if target.is_file():
            target.unlink()

    custom_fetch = hooks.get("fetch")
    active_fetch = (
        custom_fetch if custom_fetch is not None else _make_default_fetch(token)
    )

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            colab_models.install(
                root_dir,
                comfy_dir,
                manifest_sha256,
                fetch=active_fetch,
            )
        for row in rows:
            target = models_root / row["target"]
            if _has_symlink(target):
                raise ValueError("Symlink target rejected")
            active_checker(target, row)
    except Exception:  # noqa: BLE001 - fail closed and redact provider errors
        _cleanup_targets(models_root, rows)
        return _fail_state(state_dir, models_state_path, nonce, manifest_sha256)

    _write_json_atomic(
        state_dir,
        models_state_path,
        {
            "nonce": nonce,
            "status": "ok",
            "manifest_sha256": manifest_sha256,
            "models": mapped_models,
            "pulled_fresh": True,
        },
    )
    return 0
