"""Batch execution, crash-hold ledger, and persistence gate for Colab worker."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_HOLD = 10
EXIT_FAIL = 20

DEFAULT_SCRIPTS_DIR = Path(__file__).resolve().parent
REQUIRED_CONFIG_KEYS = (
    "root",
    "worker",
    "nonce",
    "inventory_sha256",
    "extras_sha256",
    "manifest_sha256",
    "results_id",
    "run_name",
    "approved",
)
TRANSIENT_JOB_KEYS = frozenset(
    {"assets", "comfy", "raw", "timestamp", "run_name", "nonce", "request_id"}
)
VARIANT_NAMES = frozenset({"training", "comparison", "jewellery"})


class StageError(RuntimeError):
    """Raised when configuration, state, or persistence validation fails."""


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value.strip()) > 0


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    if path.is_symlink():
        raise StageError(f"Refusing to write symlinked path: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _read_json_file(path: Path, *, required: bool) -> dict[str, Any] | None:
    if path.is_symlink():
        raise StageError(f"Symlinked state file is not allowed: {path.name}")
    if not path.exists():
        if required:
            raise StageError(f"Missing required file: {path.name}")
        return None
    if not path.is_file():
        raise StageError(f"Expected regular file: {path.name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StageError(f"Unreadable or invalid JSON in {path.name}") from exc
    if not isinstance(data, dict):
        raise StageError(f"Expected JSON object in {path.name}")
    return data


def _validate_config(config: Any) -> tuple[Path, Path]:
    if not isinstance(config, dict):
        raise StageError("config must be a dict")
    for key in REQUIRED_CONFIG_KEYS:
        if key not in config:
            raise StageError(f"Missing required config key: {key}")
    for key in (
        "root",
        "worker",
        "nonce",
        "inventory_sha256",
        "extras_sha256",
        "manifest_sha256",
        "run_name",
    ):
        if not _is_non_empty_str(config[key]):
            raise StageError(f"Invalid config value for {key}")
    if config["results_id"] is not None and not _is_non_empty_str(config["results_id"]):
        raise StageError("Invalid config value for results_id")
    if config.get("drive_root") is not None and (
        not _is_non_empty_str(config["drive_root"])
        or not Path(config["drive_root"]).is_absolute()
    ):
        raise StageError("Invalid config value for drive_root")
    if not isinstance(config["approved"], bool):
        raise StageError("config['approved'] must be a bool")

    root = Path(config["root"])
    worker = Path(config["worker"])
    if not root.is_absolute() or not worker.is_absolute():
        raise StageError("root and worker must be absolute paths")

    run_name = config["run_name"]
    if (
        "/" in run_name
        or "\\" in run_name
        or ".." in run_name
        or run_name in (".", "..")
    ):
        raise StageError("Unsafe run_name")
    return root, worker


def _verify_predecessor_state(worker: Path, config: dict[str, Any]) -> None:
    state_dir = worker / "state"
    for filename in ("env.json", "models.json"):
        state = _read_json_file(state_dir / filename, required=True)
        assert state is not None
        if state.get("status") != "ok":
            raise StageError(f"{filename} status is not ok")
        if state.get("nonce") != config["nonce"]:
            raise StageError(f"{filename} nonce mismatch")
        for hash_key in ("inventory_sha256", "extras_sha256", "manifest_sha256"):
            if hash_key in state and state[hash_key] != config[hash_key]:
                raise StageError(f"{filename} {hash_key} mismatch")


def _load_jobs(jobs_path: Path) -> list[dict[str, Any]]:
    if jobs_path.is_symlink():
        raise StageError("jobs.json must not be a symlink")
    if not jobs_path.is_file():
        raise StageError("jobs.json is missing")
    try:
        raw = json.loads(jobs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StageError("jobs.json is unreadable or invalid JSON") from exc
    if not isinstance(raw, list):
        raise StageError("jobs.json must contain a JSON list")
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise StageError(f"jobs.json[{idx}] must be a JSON object")
    return raw


def _is_reviewed(job_key: str, reviewed: Any) -> bool:
    if isinstance(reviewed, bool):
        return reviewed
    if isinstance(reviewed, (list, tuple, set, frozenset)):
        return job_key in reviewed
    return False


def _prepare_job(
    raw_job: dict[str, Any], enabled_variants: set[str]
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    """Apply variant gating and return (payload, active_variant, skipped_variants)."""
    job = copy.deepcopy(raw_job)
    skipped: list[str] = []

    variation_mode = job.get("variation_mode")
    explicit_variant = job.get("variant")
    active_variant: str | None = None

    if variation_mode in ("training", "comparison"):
        if variation_mode not in enabled_variants:
            skipped.append(str(variation_mode))
            return None, None, skipped
        active_variant = str(variation_mode)
    elif explicit_variant in VARIANT_NAMES:
        if explicit_variant not in enabled_variants:
            skipped.append(str(explicit_variant))
            return None, None, skipped
        active_variant = str(explicit_variant)

    has_jewellery = "jewellery_reference" in job or bool(job.get("jewellery"))
    if has_jewellery:
        if "jewellery" not in enabled_variants:
            job.pop("jewellery_reference", None)
            job.pop("jewellery_sha256", None)
            job.pop("jewellery", None)
            skipped.append("jewellery")
        elif active_variant is None:
            active_variant = "jewellery"

    return job, active_variant, skipped


def _compute_job_key(job: dict[str, Any], active_variant: str | None) -> str:
    cleaned = {k: v for k, v in job.items() if k not in TRANSIENT_JOB_KEYS}
    canonical = json.dumps(
        {"job": cleaned, "variant": active_variant},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _has_incomplete_dir(
    run_dir: Path, job_key: str, entry: dict[str, Any] | None
) -> bool:
    candidates = [run_dir / job_key]
    if entry and isinstance(entry.get("dest_dir"), str):
        candidates.append(Path(entry["dest_dir"]))
    for cand in candidates:
        if cand.exists() and not (cand / "done").is_file():
            return True
    return False


def _default_runner(
    scripts_dir: str,
) -> Callable[[dict[str, Any], Path, str | None, str], Any]:
    def _run_job(
        job_payload: dict[str, Any],
        run_dir: Path,
        active_variant: str | None,
        _job_key: str,
    ) -> Any:
        sys.dont_write_bytecode = True
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        character_batch = importlib.import_module("character_batch")
        if active_variant in ("training", "comparison"):
            return character_batch.variations(job_payload, run_dir)
        return character_batch.process(
            job_payload["source"], job_payload["reference"], job_payload, run_dir
        )

    return _run_job


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_local_drive_stub(run_dir: Path, drive_root: Path, run_name: str) -> int:
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise StageError("Local run_dir missing or symlinked")
    remote_dir = drive_root / "Results" / run_name
    flat_dir = drive_root / run_name
    if not remote_dir.is_dir() and flat_dir.is_dir():
        remote_dir = flat_dir
    if remote_dir.is_symlink() or not remote_dir.is_dir():
        raise StageError("Remote Drive run directory missing or symlinked")

    verified_count = 0
    for root, dirs, files in os.walk(run_dir, followlinks=False):
        root_path = Path(root)
        for d in dirs:
            if (root_path / d).is_symlink():
                raise StageError("Symlink directory in run_dir")
        for f in files:
            local_file = root_path / f
            if local_file.is_symlink() or not local_file.is_file():
                raise StageError("Symlink or non-regular file in run_dir")
            rel = local_file.relative_to(run_dir)
            remote_file = remote_dir / rel
            if remote_file.is_symlink() or not remote_file.is_file():
                raise StageError(f"Missing remote file: {rel.as_posix()}")
            if local_file.stat().st_size != remote_file.stat().st_size:
                raise StageError(f"Size mismatch on remote file: {rel.as_posix()}")
            if _sha256_file(local_file) != _sha256_file(remote_file):
                raise StageError(f"SHA-256 mismatch on remote file: {rel.as_posix()}")
            verified_count += 1

    if verified_count == 0:
        raise StageError("No output files verified in run_dir")
    return verified_count


def _list_files(root: Path) -> set[str]:
    found = set()
    if not root.is_dir():
        return found
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in files:
            found.add(str((Path(base) / name).relative_to(root)))
    return found


def _hash_rel_files(root: Path, rels: set[str]) -> dict[str, str]:
    if not rels:
        raise StageError("Job produced no output files")
    out = {}
    for rel in sorted(rels):
        p = root / rel
        if p.is_symlink() or not p.is_file():
            raise StageError(f"Output file missing or linked: {rel}")
        out[rel] = _sha256_file(p)
    return out


def _read_output_manifest(state_dir: Path) -> dict[str, str]:
    raw = _read_json_file(state_dir / "output-manifest.json", required=False) or {}
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in raw.items()
    ):
        raise StageError("Invalid output manifest")
    return dict(raw)


def _is_job_artifact(rel: str) -> bool:
    p = Path(rel)
    if len(p.parts) == 1:
        n = p.name
        if n in ("run-pins.json", "output-manifest.json"):
            return False
        for pat in ("plan-", "held-", "ledger-", "sync-"):
            if n.startswith(pat) and n.endswith(".json"):
                return False
    return True


def _verify_manifest_covers_done(
    manifest: dict[str, str], jobs: dict[str, Any]
) -> None:
    for key, entry in jobs.items():
        if isinstance(entry, dict) and entry.get("state") == "done":
            ofiles = entry.get("output_files")
            if (
                not isinstance(ofiles, list)
                or not ofiles
                or not all(isinstance(x, str) for x in ofiles)
            ):
                raise StageError(f"Done job {key} has no recorded output file list")
            missing = [rel for rel in ofiles if rel not in manifest]
            if missing:
                raise StageError(
                    f"Manifest missing entries for done job {key}: {missing[:3]}"
                )


def _verify_local_manifest(run_dir: Path, manifest: dict[str, str]) -> None:
    for rel, sha in manifest.items():
        p = run_dir / rel
        if (
            Path(rel).is_absolute()
            or ".." in Path(rel).parts
            or p.is_symlink()
            or not p.is_file()
        ):
            raise StageError(f"Recorded output missing or unsafe: {rel}")
        if _sha256_file(p) != sha:
            raise StageError(f"Recorded output content changed: {rel}")


def _verify_persistence(
    run_dir: Path,
    config: dict[str, Any],
    ledger: dict[str, Any],
    sync_verifier: Callable[[Path, str, dict[str, Any]], Any] | None,
    scripts_dir: str,
) -> None:
    if config.get("worker"):
        state_dir = Path(config["worker"]) / "state"
        on_disk_ledger = _read_json_file(state_dir / "ledger.json", required=False)
        if not isinstance(on_disk_ledger, dict) or not isinstance(
            on_disk_ledger.get("jobs"), dict
        ):
            raise StageError("Worker state ledger.json missing or invalid")
        jobs = on_disk_ledger["jobs"]
        has_done = any(
            isinstance(v, dict) and v.get("state") == "done" for v in jobs.values()
        )
        manifest_file = state_dir / "output-manifest.json"
        manifest = _read_output_manifest(state_dir)
        if has_done and (not manifest_file.is_file() or not manifest):
            raise StageError("Output manifest missing or empty for completed jobs")
        if has_done:
            _verify_manifest_covers_done(manifest, jobs)
        _verify_local_manifest(run_dir, manifest)
    if callable(sync_verifier):
        sync_verifier(run_dir, config.get("results_id"), ledger)
        return
    sys.dont_write_bytecode = True
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    if _is_non_empty_str(config.get("results_id")):
        colab_persistence = importlib.import_module("colab_persistence")
        colab_persistence.verify(run_dir, config["results_id"])
        return
    if _is_non_empty_str(config.get("drive_root")):
        _verify_local_drive_stub(
            run_dir, Path(config["drive_root"]), config["run_name"]
        )
        return
    raise StageError(
        "results_id is required for Drive API persistence checks (or set drive_root for a local stub)"
    )


def _resolve_verified_reuse(
    run_dir: Path, outcome: Any, output_manifest: dict[str, str]
) -> list[str]:
    if not isinstance(outcome, dict):
        return []
    reused = outcome.get("verified_reuse")
    if not isinstance(reused, (list, tuple, set)) or not reused:
        return []
    run_root = run_dir.resolve()
    verified: set[str] = set()
    for rel in reused:
        if not isinstance(rel, str) or not rel:
            raise StageError("Invalid verified_reuse path")
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise StageError(f"Unsafe verified_reuse path: {rel}")
        if rel not in output_manifest:
            raise StageError(f"Reused output not in manifest: {rel}")
        target = run_dir / rel
        if (
            target.is_symlink()
            or not target.is_file()
            or not target.resolve().is_relative_to(run_root)
        ):
            raise StageError(f"Reused output missing or non-regular: {rel}")
        if _sha256_file(target) != output_manifest[rel]:
            raise StageError(f"Reused output SHA-256 mismatch: {rel}")
        verified.add(rel)
    return sorted(verified)


def _is_complete_outcome(outcome: Any) -> bool:
    if outcome is True or outcome == "complete":
        return True
    return bool(isinstance(outcome, dict) and outcome.get("status") == "complete")


def run(config: dict[str, Any], **hooks: Any) -> int:
    """Execute batch stage with crash-hold ledger and persistence verification."""
    try:
        root, worker = _validate_config(config)
        if (
            not callable(hooks.get("sync_verifier"))
            and not _is_non_empty_str(config.get("drive_root"))
            and not _is_non_empty_str(config.get("results_id"))
        ):
            raise StageError(
                "persistence verification (results_id, drive_root, or sync_verifier) is required before running jobs"
            )
        _verify_predecessor_state(worker, config)
    except StageError:
        return EXIT_FAIL

    scripts_dir = str(config.get("scripts_dir") or DEFAULT_SCRIPTS_DIR)
    enabled_variants = {
        str(v) for v in (config.get("variants") or []) if _is_non_empty_str(v)
    }
    reviewed = config.get("reviewed", False)
    runner_hook: Callable[..., Any] | None = hooks.get("runner")
    sync_verifier: Callable[..., Any] | None = hooks.get("sync_verifier")
    active_runner = (
        runner_hook if runner_hook is not None else _default_runner(scripts_dir)
    )

    jobs_path = Path(config.get("jobs_path", root / "jobs.json"))
    run_dir = root / "Results" / config["run_name"]
    ledger_path = worker / "state" / "ledger.json"
    sync_path = worker / "state" / "sync.json"

    try:
        raw_jobs = _load_jobs(jobs_path)
        if "expanded_digest" in config:
            from reference_set import expand

            raw_jobs = expand(root, raw_jobs)
            if (
                hashlib.sha256(
                    json.dumps(raw_jobs, sort_keys=True).encode()
                ).hexdigest()
                != config["expanded_digest"]
            ):
                return EXIT_FAIL
        existing_ledger = _read_json_file(ledger_path, required=False)
    except StageError:
        return EXIT_FAIL

    ledger_jobs: dict[str, dict[str, Any]] = {}
    if existing_ledger is not None:
        raw_existing_jobs = existing_ledger.get("jobs")
        if raw_existing_jobs is not None:
            if not isinstance(raw_existing_jobs, dict):
                return EXIT_FAIL
            ledger_jobs = {
                str(k): dict(v)
                for k, v in raw_existing_jobs.items()
                if isinstance(v, dict)
            }

    manifest_path = worker / "state" / "output-manifest.json"
    try:
        prior_sync = (
            _read_json_file(sync_path, required=False) if sync_path.exists() else None
        )
        sync_completed = isinstance(prior_sync, dict) and prior_sync.get("status") in (
            "ok",
            "fail",
        )
        if existing_ledger is None and (manifest_path.exists() or sync_completed):
            raise StageError("Orphan prior-run state files without worker ledger")
        output_manifest = _read_output_manifest(worker / "state")
        has_prior_done = any(
            isinstance(v, dict) and v.get("state") == "done"
            for v in ledger_jobs.values()
        )
        if has_prior_done and (not manifest_path.is_file() or not output_manifest):
            raise StageError("Prior manifest missing for done jobs")
        if has_prior_done:
            _verify_manifest_covers_done(output_manifest, ledger_jobs)
        _verify_local_manifest(run_dir, output_manifest)
    except StageError:
        _write_json_atomic(
            sync_path,
            {
                "nonce": config["nonce"],
                "run_name": config["run_name"],
                "status": "fail",
                "shutdown_ready": False,
            },
        )
        return EXIT_FAIL

    skipped_variants: list[dict[str, Any]] = []
    dedup_jobs: list[tuple[str, dict[str, Any], str | None]] = []
    seen_keys: set[str] = set()
    for raw_job in raw_jobs:
        payload, active_variant, skipped = _prepare_job(raw_job, enabled_variants)
        if skipped:
            skipped_variants.append({"skipped": skipped})
        if payload is None:
            continue
        job_key = _compute_job_key(payload, active_variant)
        if job_key in seen_keys:
            continue
        seen_keys.add(job_key)
        dedup_jobs.append((job_key, payload, active_variant))

    ledger: dict[str, Any] = {
        "nonce": config["nonce"],
        "run_name": config["run_name"],
        "status": "hold",
        "jobs": ledger_jobs,
        "skipped_variants": skipped_variants,
    }

    if not config["approved"]:
        for job_key, _payload, active_variant in dedup_jobs:
            if job_key not in ledger_jobs:
                ledger_jobs[job_key] = {
                    "state": "planned",
                    "variant": active_variant,
                    "review_status": "held",
                }
        _write_json_atomic(ledger_path, ledger)
        _write_json_atomic(
            sync_path,
            {
                "nonce": config["nonce"],
                "run_name": config["run_name"],
                "status": "hold",
                "shutdown_ready": False,
                "held_jobs": sorted(ledger_jobs.keys()),
            },
        )
        return EXIT_HOLD

    for job_key, payload, active_variant in dedup_jobs:
        prev = ledger_jobs.get(job_key)
        if prev is not None and prev.get("state") == "done":
            prev["review_status"] = (
                "approved"
                if (
                    prev.get("review_status") == "approved"
                    or _is_reviewed(job_key, reviewed)
                )
                else "held"
            )
            _write_json_atomic(ledger_path, ledger)
            continue

        if prev is not None and prev.get("state") == "held":
            continue

        if (prev is not None and prev.get("state") == "running") or _has_incomplete_dir(
            run_dir, job_key, prev
        ):
            ledger_jobs[job_key] = {
                "state": "held",
                "variant": active_variant,
                "review_status": "held",
                "reason": "interrupted_or_incomplete",
            }
            _write_json_atomic(ledger_path, ledger)
            continue

        ledger_jobs[job_key] = {
            "state": "running",
            "variant": active_variant,
            "review_status": "held",
        }
        _write_json_atomic(ledger_path, ledger)

        try:
            before_rels = {rel for rel in _list_files(run_dir) if _is_job_artifact(rel)}
            before_files = _hash_rel_files(run_dir, before_rels) if before_rels else {}
        except StageError:
            ledger_jobs[job_key] = {
                "state": "held",
                "variant": active_variant,
                "review_status": "held",
                "reason": "output_manifest_failed",
            }
            _write_json_atomic(ledger_path, ledger)
            continue

        try:
            outcome = active_runner(payload, run_dir, active_variant, job_key)
        except Exception:  # noqa: BLE001 — any runner failure must hold the job
            ledger_jobs[job_key] = {
                "state": "held",
                "variant": active_variant,
                "review_status": "held",
                "reason": "runner_exception",
            }
            _write_json_atomic(ledger_path, ledger)
            continue

        if _is_complete_outcome(outcome):
            try:
                all_now = {rel for rel in _list_files(run_dir) if _is_job_artifact(rel)}
                for rel, prior_sha in before_files.items():
                    if rel in output_manifest:
                        prior_path = run_dir / rel
                        if (
                            prior_path.is_symlink()
                            or not prior_path.is_file()
                            or _sha256_file(prior_path) != prior_sha
                        ):
                            raise StageError(
                                f"Tracked output modified during job: {rel}"
                            )
                created_now = all_now - set(before_files)
                if created_now & set(output_manifest):
                    raise StageError("Job output collides with output manifest")
                if created_now:
                    output_manifest.update(_hash_rel_files(run_dir, created_now))
                    _write_json_atomic(manifest_path, output_manifest)
                    job_files = sorted(created_now)
                else:
                    job_files = _resolve_verified_reuse(
                        run_dir, outcome, output_manifest
                    )
                if not job_files:
                    raise StageError(
                        "Job reported complete without producing output files"
                    )
            except StageError:
                ledger_jobs[job_key] = {
                    "state": "held",
                    "variant": active_variant,
                    "review_status": "held",
                    "reason": "output_manifest_failed",
                }
                _write_json_atomic(ledger_path, ledger)
                continue
            ledger_jobs[job_key] = {
                "state": "done",
                "variant": active_variant,
                "review_status": "approved"
                if _is_reviewed(job_key, reviewed)
                else "held",
                "output_files": job_files,
            }
        else:
            ledger_jobs[job_key] = {
                "state": "held",
                "variant": active_variant,
                "review_status": "held",
                "reason": "runner_incomplete",
            }
        _write_json_atomic(ledger_path, ledger)

    current_keys = {k for k, _payload, _variant in dedup_jobs}
    done_jobs = [
        k for k in sorted(current_keys) if ledger_jobs.get(k, {}).get("state") == "done"
    ]
    held_jobs = sorted(
        k
        for k in current_keys
        if not (
            ledger_jobs.get(k, {}).get("state") == "done"
            and ledger_jobs.get(k, {}).get("review_status") == "approved"
        )
    )
    if not done_jobs:
        ledger["status"] = "fail" if not held_jobs else "hold"
        _write_json_atomic(ledger_path, ledger)
        _write_json_atomic(
            sync_path,
            {
                "nonce": config["nonce"],
                "run_name": config["run_name"],
                "status": ledger["status"],
                "shutdown_ready": False,
                "error": "No jobs completed",
                "held_jobs": held_jobs,
            },
        )
        return EXIT_FAIL if not held_jobs else EXIT_HOLD

    if done_jobs or not held_jobs:
        try:
            _verify_persistence(run_dir, config, ledger, sync_verifier, scripts_dir)
        except Exception as exc:  # noqa: BLE001 — fail closed on any verify error
            ledger["status"] = "fail"
            _write_json_atomic(ledger_path, ledger)
            _write_json_atomic(
                sync_path,
                {
                    "nonce": config["nonce"],
                    "run_name": config["run_name"],
                    "status": "fail",
                    "shutdown_ready": False,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            return EXIT_FAIL

    if held_jobs:
        ledger["status"] = "hold"
        _write_json_atomic(ledger_path, ledger)
        _write_json_atomic(
            sync_path,
            {
                "nonce": config["nonce"],
                "run_name": config["run_name"],
                "status": "hold",
                "shutdown_ready": False,
                "held_jobs": held_jobs,
            },
        )
        return EXIT_HOLD

    ledger["status"] = "ok"
    _write_json_atomic(ledger_path, ledger)
    _write_json_atomic(
        sync_path,
        {
            "nonce": config["nonce"],
            "run_name": config["run_name"],
            "status": "ok",
            "shutdown_ready": False,
            "held_jobs": [],
        },
    )
    return EXIT_OK
