#!/usr/bin/env python3
"""Self-hosted Tier 1 DBOS operator workflows for 000-222-my-comfyui-nodes.

Uses local PostgreSQL or SQLite through DBOS Transact 3.9.0.
Does not connect to DBOS Cloud, DBOS Conductor, or hosted dbos-mcp.
Does not accept raw database URLs as workflow parameters or log credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from dbos import DBOS, DBOSConfig, Queue, SetWorkflowID

APP_NAME = "comfyui_nodes_ops"
APP_VERSION = "comfyui-nodes-ops-1.0.0"
GPU_BENCHMARK_QUEUE_NAME = "gpu_benchmark_queue"
DRY_RUN_MODE = "dry_run_simulation"
LIVE_MODE = "live"
_DRY_RUN_WF_SUFFIX = ":dry-run"
_LIVE_WF_SUFFIX = ":live"

FLEETD_ROOT = Path.home() / "Apps" / "000-0-ai" / "fleetd"
LOCAL_DB_ENV_PATH = Path.home() / ".config" / "000-222-my-comfyui-nodes" / "db.env"

CANONICAL_DRIVE_TREES = ("qwen-loras", "qwen-models", "Ideogram", "ComfyUI")
REQUIRED_SPARK_ROLES = (
    "lifecycle",
    "structured_planning",
    "vision",
    "diffusion_conditioning",
    "local_agents",
    "operations",
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_STAGE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_QUEUE_POLL_INTERVAL_S = 0.05


class OperatorHoldError(Exception):
    """Picklable exception raised when an operator workflow must hold."""

    def __init__(self, reason: str, details: dict[str, Any] | None = None) -> None:
        self.reason = reason
        self.details = dict(details or {})
        super().__init__(reason)

    def __reduce__(
        self,
    ) -> tuple[type[OperatorHoldError], tuple[str, dict[str, Any]]]:
        return (self.__class__, (self.reason, self.details))


def _read_env_file_value(env_var: str, env_path: Path) -> str | None:
    if env_path.is_symlink():
        raise RuntimeError(f"Refusing symlink at {env_path}.")
    if not env_path.is_file():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        if key.strip() != env_var:
            continue
        cleaned = val.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1].strip()
        if cleaned:
            return cleaned
    return None


def load_operator_db_url(
    dsn_env: str = "DBOS_SYSTEM_DATABASE_URL",
    *,
    env_path: Path | None = None,
) -> str:
    """Load the DBOS system database URL from env, local db.env, or fleetd."""
    value = os.environ.get(dsn_env, "").strip()
    if value:
        return value

    local_path = env_path if env_path is not None else LOCAL_DB_ENV_PATH
    value = _read_env_file_value(dsn_env, local_path)
    if value:
        return value

    if FLEETD_ROOT.is_dir() and str(FLEETD_ROOT) not in sys.path:
        sys.path.insert(0, str(FLEETD_ROOT))
    try:
        from fleetd.db import load_db_url
    except ImportError as err:
        raise RuntimeError(
            f"{dsn_env} is not set and was not found in {local_path}."
        ) from err

    try:
        return load_db_url(dsn_env)
    except RuntimeError as err:
        raise RuntimeError(
            f"{dsn_env} is not set and was not found in {local_path} or fleetd db.env."
        ) from err


def build_dbos_config(
    system_database_url: str,
    *,
    log_level: str = "WARNING",
) -> DBOSConfig:
    """Build an isolated self-hosted DBOSConfig for this repository."""
    return {
        "name": APP_NAME,
        "system_database_url": system_database_url,
        "application_version": APP_VERSION,
        "executor_id": APP_VERSION,
        "log_level": log_level,
    }


def ensure_gpu_benchmark_queue(
    polling_interval_sec: float = _QUEUE_POLL_INTERVAL_S,
) -> Queue:
    """Retrieve or register the single-concurrency GPU benchmark queue.

    DBOS 3.9.0 forbids direct Queue() construction and requires registration
    through DBOS.register_queue() after DBOS.launch().
    """
    existing = DBOS.retrieve_queue(GPU_BENCHMARK_QUEUE_NAME)
    if existing is not None:
        return existing
    return DBOS.register_queue(
        GPU_BENCHMARK_QUEUE_NAME,
        concurrency=1,
        polling_interval_sec=polling_interval_sec,
    )


def launch_operator_dbos(
    system_database_url: str,
    *,
    log_level: str = "WARNING",
    queue_polling_interval_sec: float = _QUEUE_POLL_INTERVAL_S,
) -> Queue:
    """Initialize DBOS, launch the runtime, and register the GPU queue."""
    DBOS(config=build_dbos_config(system_database_url, log_level=log_level))
    DBOS.launch()
    return ensure_gpu_benchmark_queue(polling_interval_sec=queue_polling_interval_sec)


def _is_safe_rel_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
        return False
    if value.startswith("/"):
        return False
    parts = PurePosixPath(value).parts
    return bool(parts) and all(part not in ("", ".", "..") for part in parts)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _mode_meta(dry_run: bool) -> dict[str, Any]:
    return {
        "mode": DRY_RUN_MODE if dry_run else LIVE_MODE,
        "dry_run": dry_run,
        "live_evidence": False,
    }


def scope_workflow_id(workflow_id: str, *, dry_run: bool) -> str:
    """Bind a DBOS workflow ID to the requested execution mode."""
    cleaned = workflow_id.strip() if isinstance(workflow_id, str) else ""
    if not cleaned:
        raise ValueError("workflow_id must be a non-empty string.")
    expected_suffix = _DRY_RUN_WF_SUFFIX if dry_run else _LIVE_WF_SUFFIX
    opposite_suffix = _LIVE_WF_SUFFIX if dry_run else _DRY_RUN_WF_SUFFIX
    if cleaned.endswith(opposite_suffix):
        raise ValueError(
            f"Workflow ID {cleaned!r} targets {opposite_suffix} and cannot run as {expected_suffix}."
        )
    if cleaned.endswith(expected_suffix):
        return cleaned
    return f"{cleaned}{expected_suffix}"


def validate_workflow_result_mode(
    result: Any,
    *,
    dry_run: bool,
    command: str | None = None,
) -> dict[str, Any]:
    """Reject workflow results whose recorded mode disagrees with requested mode."""
    expected_mode = DRY_RUN_MODE if dry_run else LIVE_MODE
    if (
        isinstance(result, dict)
        and result.get("mode") == expected_mode
        and result.get("dry_run") is dry_run
    ):
        return dict(result)

    mismatch: dict[str, Any] = {
        "status": "held",
        "reason": "result_mode_mismatch",
        "requested_mode": expected_mode,
        "returned_mode": result.get("mode") if isinstance(result, dict) else None,
        **_mode_meta(dry_run),
    }
    if command == "drive-migration":
        mismatch["cutover_ready"] = False
    elif command == "spark-benchmark":
        mismatch["decision"] = "retain_hybrid"
        mismatch["reasons"] = ["result_mode_mismatch"]
    return mismatch


def is_workflow_result_success(
    command: str,
    result: dict[str, Any],
    *,
    dry_run: bool,
) -> bool:
    """Check command status together with execution mode and live evidence."""
    expected_mode = DRY_RUN_MODE if dry_run else LIVE_MODE
    if result.get("mode") != expected_mode or result.get("dry_run") is not dry_run:
        return False
    if not dry_run and result.get("live_evidence") is not True:
        return False
    if command == "colab-stage":
        return result.get("status") == "completed"
    if command == "drive-migration":
        return (
            result.get("status") == "ready_for_cutover"
            and result.get("cutover_ready") is True
        )
    if command == "live-window":
        return result.get("status") == "save_approved"
    if command == "spark-benchmark":
        return result.get("status") == "completed"
    return False


def run_scoped_workflow(
    workflow_fn: Any,
    workflow_id: str,
    *args: Any,
    dry_run: bool = True,
    command: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run a workflow under a mode-scoped DBOS ID and verify its result mode."""
    scoped_id = scope_workflow_id(workflow_id, dry_run=dry_run)
    with SetWorkflowID(scoped_id):
        raw_result = workflow_fn(*args, dry_run=dry_run, **kwargs)
    result = validate_workflow_result_mode(raw_result, dry_run=dry_run, command=command)
    result["workflow_id"] = scoped_id
    return result


def _freeze_expected_inventory_impl(
    run_id: str,
    expected_artifacts: dict[str, str],
) -> dict[str, Any]:
    if not isinstance(run_id, str) or not _SAFE_ID_RE.fullmatch(run_id):
        return {
            "ok": False,
            "reason": "invalid_run_id",
            "error": "run_id must match [A-Za-z0-9_-]+.",
        }
    if not isinstance(expected_artifacts, dict) or not expected_artifacts:
        return {
            "ok": False,
            "reason": "invalid_expected_inventory",
            "error": "expected_artifacts must be a non-empty mapping.",
        }

    normalized: dict[str, str] = {}
    for rel_path, digest in expected_artifacts.items():
        if not _is_safe_rel_path(rel_path):
            return {
                "ok": False,
                "reason": "invalid_expected_inventory",
                "error": f"Invalid relative path: {rel_path!r}.",
            }
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            return {
                "ok": False,
                "reason": "invalid_expected_inventory",
                "error": f"Invalid SHA-256 digest for {rel_path}.",
            }
        normalized[rel_path] = digest.lower()

    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    manifest_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "ok": True,
        "run_id": run_id,
        "frozen_expected": normalized,
        "manifest_digest": manifest_digest,
        "artifact_count": len(normalized),
    }


def _preflight_colab_stages_impl(
    run_id: str,
    stages: list[dict[str, Any]],
    results_id: str,
    dry_run: bool,
) -> dict[str, Any]:
    if not isinstance(stages, list) or not stages:
        return {
            "ok": False,
            "reason": "invalid_stages",
            "error": "stages must be a non-empty list.",
        }
    if not isinstance(results_id, str):
        return {
            "ok": False,
            "reason": "invalid_results_id",
            "error": "results_id must be a string.",
        }
    if results_id and not _SAFE_ID_RE.fullmatch(results_id):
        return {
            "ok": False,
            "reason": "invalid_results_id",
            "error": "results_id must match [A-Za-z0-9_-]+.",
        }
    if not dry_run and not results_id:
        return {
            "ok": False,
            "reason": "missing_results_id",
            "error": "results_id is required when dry_run is False.",
        }

    stage_ids: list[str] = []
    seen: set[str] = set()
    for stage in stages:
        if not isinstance(stage, dict):
            return {
                "ok": False,
                "reason": "invalid_stages",
                "error": "Each stage must be a dict.",
            }
        stage_id = stage.get("stage_id")
        if not isinstance(stage_id, str) or not _STAGE_ID_RE.fullmatch(stage_id):
            return {
                "ok": False,
                "reason": "invalid_stages",
                "error": f"Invalid stage_id: {stage_id!r}.",
            }
        if stage_id in seen:
            return {
                "ok": False,
                "reason": "duplicate_stage_id",
                "error": f"Duplicate stage_id: {stage_id}.",
            }
        seen.add(stage_id)
        stage_ids.append(stage_id)

    return {
        "ok": True,
        "run_id": run_id,
        "results_id": results_id,
        "stage_ids": stage_ids,
        "dry_run": dry_run,
    }


def _execute_colab_stage_impl(
    run_id: str,
    stage: dict[str, Any],
    dry_run: bool,
) -> dict[str, Any]:
    stage_id = str(stage["stage_id"])
    action = str(stage.get("action", "stage"))
    if not dry_run:
        return {
            "ok": False,
            "run_id": run_id,
            "stage_id": stage_id,
            "action": action,
            "status": "held",
            "reason": "live_colab_executor_unconfigured",
            "simulated": False,
            "dry_run": False,
        }
    if stage.get("simulate_failure"):
        return {
            "ok": False,
            "run_id": run_id,
            "stage_id": stage_id,
            "action": action,
            "status": "failed",
            "reason": "stage_execution_failed",
            "simulated": True,
            "dry_run": True,
        }
    return {
        "ok": True,
        "run_id": run_id,
        "stage_id": stage_id,
        "action": action,
        "status": "dry_run_completed",
        "reason": "ok",
        "simulated": True,
        "dry_run": True,
    }


def _verify_drive_inventory_impl(
    run_id: str,
    frozen_expected: dict[str, str],
    observed_remote_artifacts: dict[str, dict[str, Any]] | None,
    dry_run: bool,
) -> dict[str, Any]:
    if observed_remote_artifacts is None:
        if dry_run:
            return {
                "verified": True,
                "reason": "ok",
                "run_id": run_id,
                "missing": [],
                "mismatched": [],
                "checked_count": len(frozen_expected),
                "simulated": True,
                "dry_run_simulated": True,
            }
        return {
            "verified": False,
            "reason": "missing_expected_artifact",
            "run_id": run_id,
            "missing": sorted(frozen_expected),
            "mismatched": [],
            "checked_count": len(frozen_expected),
            "simulated": False,
            "dry_run_simulated": False,
        }

    missing: list[str] = []
    mismatched: list[str] = []
    invalid_size: list[str] = []

    for rel_path, expected_sha in sorted(frozen_expected.items()):
        entry = observed_remote_artifacts.get(rel_path)
        if not isinstance(entry, dict):
            missing.append(rel_path)
            continue
        observed_sha = entry.get("sha256")
        if not isinstance(observed_sha, str) or observed_sha.lower() != expected_sha:
            mismatched.append(rel_path)
            continue
        if "size" in entry and (not _is_strict_int(entry["size"]) or entry["size"] < 0):
            invalid_size.append(rel_path)

    if missing:
        return {
            "verified": False,
            "reason": "missing_expected_artifact",
            "run_id": run_id,
            "missing": missing,
            "mismatched": mismatched,
            "checked_count": len(frozen_expected),
            "simulated": dry_run,
            "dry_run_simulated": False,
        }
    if mismatched:
        return {
            "verified": False,
            "reason": "sha256_mismatch",
            "run_id": run_id,
            "missing": [],
            "mismatched": mismatched,
            "checked_count": len(frozen_expected),
            "simulated": dry_run,
            "dry_run_simulated": False,
        }
    if invalid_size:
        return {
            "verified": False,
            "reason": "invalid_artifact_size",
            "run_id": run_id,
            "missing": [],
            "mismatched": [],
            "invalid_size": invalid_size,
            "checked_count": len(frozen_expected),
            "simulated": dry_run,
            "dry_run_simulated": False,
        }
    return {
        "verified": True,
        "reason": "ok",
        "run_id": run_id,
        "missing": [],
        "mismatched": [],
        "checked_count": len(frozen_expected),
        "simulated": dry_run,
        "dry_run_simulated": False,
    }


@DBOS.step()
def freeze_expected_inventory_step(
    run_id: str,
    expected_artifacts: dict[str, str],
) -> dict[str, Any]:
    """Validate expected artifacts and compute a deterministic manifest digest."""
    return _freeze_expected_inventory_impl(run_id, expected_artifacts)


@DBOS.step()
def preflight_colab_stages_step(
    run_id: str,
    stages: list[dict[str, Any]],
    results_id: str,
    dry_run: bool,
) -> dict[str, Any]:
    """Validate stage definitions and results_id without mutating remote state."""
    return _preflight_colab_stages_impl(run_id, stages, results_id, dry_run)


@DBOS.step()
def execute_colab_stage_step(
    run_id: str,
    stage: dict[str, Any],
    dry_run: bool,
) -> dict[str, Any]:
    """Run one Colab operator stage step and record its status."""
    return _execute_colab_stage_impl(run_id, stage, dry_run)


@DBOS.step()
def verify_drive_inventory_step(
    run_id: str,
    frozen_expected: dict[str, str],
    observed_remote_artifacts: dict[str, dict[str, Any]] | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Check every frozen expected artifact against observed remote metadata."""
    return _verify_drive_inventory_impl(
        run_id,
        frozen_expected,
        observed_remote_artifacts,
        dry_run,
    )


def _is_stage_approved(payload: Any, stage_id: str) -> bool:
    if not isinstance(payload, dict) or payload.get("approved") is not True:
        return False
    target_stage = payload.get("stage_id")
    return target_stage is None or target_stage == stage_id


@DBOS.workflow()
def colab_stage_operator_workflow(
    run_id: str,
    expected_artifacts: dict[str, str],
    stages: list[dict[str, Any]],
    results_id: str = "",
    observed_remote_artifacts: dict[str, dict[str, Any]] | None = None,
    auto_approve: bool = False,
    approval_timeout_s: float = 5.0,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Run freeze, preflight, approval-gated stages, and Drive verification."""
    if not dry_run:
        return {
            "status": "held",
            "reason": "live_colab_executor_unconfigured",
            "run_id": run_id,
            "completed_stages": [],
            **_mode_meta(dry_run),
        }

    frozen = freeze_expected_inventory_step(run_id, expected_artifacts)
    if not frozen["ok"]:
        return {
            "status": "held",
            "reason": frozen["reason"],
            "run_id": run_id,
            "error": frozen.get("error", ""),
            "completed_stages": [],
            **_mode_meta(dry_run),
        }

    preflight = preflight_colab_stages_step(run_id, stages, results_id, dry_run)
    if not preflight["ok"]:
        return {
            "status": "held",
            "reason": preflight["reason"],
            "run_id": run_id,
            "manifest_digest": frozen["manifest_digest"],
            "error": preflight.get("error", ""),
            "completed_stages": [],
            **_mode_meta(dry_run),
        }

    completed_stages: list[dict[str, Any]] = []
    for stage in stages:
        stage_id = str(stage["stage_id"])
        if not auto_approve:
            payload = DBOS.recv("stage_approval", timeout_seconds=approval_timeout_s)
            if not _is_stage_approved(payload, stage_id):
                return {
                    "status": "held",
                    "reason": "stage_approval_denied_or_timeout",
                    "run_id": run_id,
                    "held_stage_id": stage_id,
                    "manifest_digest": frozen["manifest_digest"],
                    "completed_stages": completed_stages,
                    **_mode_meta(dry_run),
                }
        stage_result = execute_colab_stage_step(run_id, stage, dry_run)
        completed_stages.append(stage_result)
        if not stage_result["ok"]:
            return {
                "status": "held",
                "reason": stage_result.get("reason", "stage_execution_failed"),
                "run_id": run_id,
                "held_stage_id": stage_id,
                "manifest_digest": frozen["manifest_digest"],
                "completed_stages": completed_stages,
                **_mode_meta(dry_run),
            }

    verification = verify_drive_inventory_step(
        run_id,
        frozen["frozen_expected"],
        observed_remote_artifacts,
        dry_run,
    )
    if not verification["verified"]:
        return {
            "status": "held",
            "reason": verification["reason"],
            "run_id": run_id,
            "manifest_digest": frozen["manifest_digest"],
            "completed_stages": completed_stages,
            "verification": verification,
            **_mode_meta(dry_run),
        }

    return {
        "status": "completed",
        "reason": "ok",
        "run_id": run_id,
        "manifest_digest": frozen["manifest_digest"],
        "completed_stages": completed_stages,
        "verification": verification,
        **_mode_meta(dry_run),
    }


@DBOS.step()
def inventory_drive_trees_step(
    migration_id: str,
    trees: list[dict[str, Any]],
) -> dict[str, Any]:
    """Inventory source Drive trees and reject empty or duplicate targets."""
    if not isinstance(migration_id, str) or not _SAFE_ID_RE.fullmatch(migration_id):
        return {
            "ok": False,
            "reason": "invalid_migration_id",
            "error": "migration_id must match [A-Za-z0-9_-]+.",
        }
    if not isinstance(trees, list) or not trees:
        return {
            "ok": False,
            "reason": "empty_tree_inventory",
            "error": "trees must be a non-empty list.",
        }

    normalized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_targets: set[str] = set()

    for tree in trees:
        if not isinstance(tree, dict):
            return {
                "ok": False,
                "reason": "invalid_tree_entry",
                "error": "Each tree entry must be a dict.",
            }
        name = str(tree.get("name", "")).strip()
        target = str(tree.get("target", "")).strip()
        if not name:
            return {
                "ok": False,
                "reason": "empty_tree_name",
                "error": "Tree name must be non-empty.",
            }
        if not target:
            return {
                "ok": False,
                "reason": "empty_target_name",
                "error": f"Target name for {name} must be non-empty.",
            }
        if name in seen_names:
            return {
                "ok": False,
                "reason": "duplicate_tree_name",
                "error": f"Duplicate tree name: {name}.",
            }
        if target in seen_targets:
            return {
                "ok": False,
                "reason": "duplicate_target_name",
                "error": f"Duplicate target name: {target}.",
            }

        file_count = tree.get("file_count", 0)
        total_bytes = tree.get("total_bytes", 0)
        if not _is_strict_int(file_count) or file_count < 0:
            return {
                "ok": False,
                "reason": "invalid_tree_metrics",
                "error": f"Invalid file_count for {name}.",
            }
        if not _is_strict_int(total_bytes) or total_bytes < 0:
            return {
                "ok": False,
                "reason": "invalid_tree_metrics",
                "error": f"Invalid total_bytes for {name}.",
            }

        seen_names.add(name)
        seen_targets.add(target)
        normalized.append(
            {
                "name": name,
                "target": target,
                "canonical_tree": name in CANONICAL_DRIVE_TREES,
                "file_count": file_count,
                "total_bytes": total_bytes,
                "manifest_digest": str(tree.get("manifest_digest", "")).strip().lower(),
            }
        )

    return {
        "ok": True,
        "migration_id": migration_id,
        "trees": normalized,
        "tree_count": len(normalized),
    }


@DBOS.step()
def verify_drive_tree_copy_step(
    migration_id: str,
    tree: dict[str, Any],
    verified_copies: dict[str, dict[str, Any]] | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Check copy parity for one Drive tree and report cutover readiness."""
    name = str(tree["name"])
    target = str(tree["target"])
    if not dry_run:
        return {
            "verified": False,
            "cutover_ready": False,
            "migration_id": migration_id,
            "tree": name,
            "target": target,
            "reason": "live_drive_executor_unconfigured",
            "simulated": False,
            "dry_run_simulated": False,
        }
    if verified_copies is None:
        return {
            "verified": True,
            "cutover_ready": True,
            "migration_id": migration_id,
            "tree": name,
            "target": target,
            "reason": "ok",
            "simulated": True,
            "dry_run_simulated": True,
        }

    copy_meta = verified_copies.get(name)
    if copy_meta is None:
        copy_meta = verified_copies.get(target)
    if not isinstance(copy_meta, dict):
        return {
            "verified": False,
            "cutover_ready": False,
            "migration_id": migration_id,
            "tree": name,
            "target": target,
            "reason": "missing_copy_verification",
            "simulated": True,
            "dry_run_simulated": False,
        }

    if copy_meta.get("parity_ok") is False:
        return {
            "verified": False,
            "cutover_ready": False,
            "migration_id": migration_id,
            "tree": name,
            "target": target,
            "reason": "copy_parity_mismatch",
            "simulated": True,
            "dry_run_simulated": False,
        }

    counts_match = (
        copy_meta.get("file_count") == tree["file_count"]
        and copy_meta.get("total_bytes") == tree["total_bytes"]
    )
    expected_digest = tree.get("manifest_digest", "")
    digest_match = (
        not expected_digest
        or str(copy_meta.get("manifest_digest", "")).strip().lower() == expected_digest
    )
    if not (counts_match and digest_match):
        return {
            "verified": False,
            "cutover_ready": False,
            "migration_id": migration_id,
            "tree": name,
            "target": target,
            "reason": "copy_parity_mismatch",
            "simulated": True,
            "dry_run_simulated": False,
        }

    return {
        "verified": True,
        "cutover_ready": True,
        "migration_id": migration_id,
        "tree": name,
        "target": target,
        "reason": "ok",
        "simulated": True,
        "dry_run_simulated": False,
    }


@DBOS.workflow()
def drive_migration_workflow(
    migration_id: str,
    trees: list[dict[str, Any]],
    verified_copies: dict[str, dict[str, Any]] | None = None,
    auto_approve: bool = False,
    approval_timeout_s: float = 5.0,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Inventory Drive trees, wait for copy approval, and verify copy parity."""
    if not dry_run:
        return {
            "status": "held",
            "cutover_ready": False,
            "reason": "live_drive_executor_unconfigured",
            "migration_id": migration_id,
            "tree_results": [],
            **_mode_meta(dry_run),
        }

    inventory = inventory_drive_trees_step(migration_id, trees)
    if not inventory["ok"]:
        return {
            "status": "held",
            "cutover_ready": False,
            "reason": inventory["reason"],
            "migration_id": migration_id,
            "error": inventory.get("error", ""),
            "tree_results": [],
            **_mode_meta(dry_run),
        }

    if not auto_approve:
        payload = DBOS.recv("drive_copy_approval", timeout_seconds=approval_timeout_s)
        if not (isinstance(payload, dict) and payload.get("approved") is True):
            return {
                "status": "held",
                "cutover_ready": False,
                "reason": "drive_copy_approval_denied_or_timeout",
                "migration_id": migration_id,
                "tree_results": [],
                **_mode_meta(dry_run),
            }

    tree_results: list[dict[str, Any]] = []
    first_failure_reason = ""
    for tree in inventory["trees"]:
        result = verify_drive_tree_copy_step(
            migration_id,
            tree,
            verified_copies,
            dry_run,
        )
        tree_results.append(result)
        if not result["verified"] and not first_failure_reason:
            first_failure_reason = str(result["reason"])

    if first_failure_reason:
        return {
            "status": "held",
            "cutover_ready": False,
            "reason": first_failure_reason,
            "migration_id": migration_id,
            "tree_results": tree_results,
            **_mode_meta(dry_run),
        }

    return {
        "status": "ready_for_cutover",
        "cutover_ready": True,
        "reason": "ok",
        "migration_id": migration_id,
        "tree_results": tree_results,
        **_mode_meta(dry_run),
    }


@DBOS.step()
def validate_window_grant_step(
    window_id: str,
    window_open: bool,
    allowed_uploads: list[str],
    foreign_queue_detected: bool,
) -> dict[str, Any]:
    """Validate an authorized live ComfyUI window grant and four upload names."""
    if not isinstance(window_id, str) or not _SAFE_ID_RE.fullmatch(window_id):
        return {
            "ok": False,
            "reason": "invalid_window_id",
            "error": "window_id must match [A-Za-z0-9_-]+.",
        }
    if window_open is not True:
        return {
            "ok": False,
            "reason": "window_not_open",
            "error": "Authorized live window is not open.",
        }
    if foreign_queue_detected is not False:
        return {
            "ok": False,
            "reason": "foreign_queue_detected",
            "error": "Foreign ComfyUI queue activity detected.",
        }
    if not isinstance(allowed_uploads, list):
        return {
            "ok": False,
            "reason": "invalid_allowed_uploads",
            "error": "allowed_uploads must be a list of four unique names.",
        }

    cleaned = [
        item.strip()
        for item in allowed_uploads
        if isinstance(item, str) and item.strip()
    ]
    if len(cleaned) != 4 or len(allowed_uploads) != 4 or len(set(cleaned)) != 4:
        return {
            "ok": False,
            "reason": "invalid_allowed_uploads",
            "error": "Exactly four unique non-empty upload names are required.",
        }

    return {
        "ok": True,
        "window_id": window_id,
        "allowed_uploads": cleaned,
    }


@DBOS.step()
def run_window_case_step(
    window_id: str,
    case: dict[str, Any],
    allowed_uploads: list[str],
    dry_run: bool,
) -> dict[str, Any]:
    """Validate upload scope for one window case and record its serial outcome."""
    case_id = str(case.get("case_id", "")).strip()
    if not dry_run:
        return {
            "ok": False,
            "window_id": window_id,
            "case_id": case_id,
            "status": "held",
            "reason": "live_comfy_executor_unconfigured",
            "simulated": False,
            "dry_run": False,
        }
    if not case_id:
        return {
            "ok": False,
            "window_id": window_id,
            "case_id": "",
            "reason": "invalid_case_id",
            "simulated": True,
            "dry_run": True,
        }
    if case.get("foreign_queue_detected") is True:
        return {
            "ok": False,
            "window_id": window_id,
            "case_id": case_id,
            "reason": "foreign_queue_detected",
            "simulated": True,
            "dry_run": True,
        }

    referenced: list[str] = []
    if "upload" in case and case["upload"] is not None:
        referenced.append(str(case["upload"]).strip())
    if "uploads" in case and case["uploads"] is not None:
        if not isinstance(case["uploads"], list):
            return {
                "ok": False,
                "window_id": window_id,
                "case_id": case_id,
                "reason": "unapproved_upload",
                "simulated": True,
                "dry_run": True,
            }
        referenced.extend(str(item).strip() for item in case["uploads"])

    allowed_set = set(allowed_uploads)
    for upload_name in referenced:
        if not upload_name or upload_name not in allowed_set:
            return {
                "ok": False,
                "window_id": window_id,
                "case_id": case_id,
                "reason": "unapproved_upload",
                "upload": upload_name,
                "simulated": True,
                "dry_run": True,
            }

    return {
        "ok": True,
        "window_id": window_id,
        "case_id": case_id,
        "uploads": referenced,
        "status": "dry_run_passed",
        "reason": "ok",
        "simulated": True,
        "dry_run": True,
    }


@DBOS.workflow()
def live_comfy_window_workflow(
    window_id: str,
    window_open: bool,
    allowed_uploads: list[str],
    cases: list[dict[str, Any]],
    foreign_queue_detected: bool = False,
    auto_approve: bool = False,
    approval_timeout_s: float = 5.0,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Enforce live ComfyUI window grant, serial cases, and save approval."""
    if not dry_run and auto_approve:
        return {
            "status": "held",
            "reason": "live_auto_approve_forbidden",
            "window_id": window_id,
            "case_results": [],
            **_mode_meta(dry_run),
        }

    if not isinstance(cases, list) or not cases:
        return {
            "status": "held",
            "reason": "empty_case_set",
            "window_id": window_id,
            "case_results": [],
            **_mode_meta(dry_run),
        }

    if not dry_run:
        return {
            "status": "held",
            "reason": "live_comfy_executor_unconfigured",
            "window_id": window_id,
            "case_results": [],
            **_mode_meta(dry_run),
        }

    grant = validate_window_grant_step(
        window_id,
        window_open,
        allowed_uploads,
        foreign_queue_detected,
    )
    if not grant["ok"]:
        return {
            "status": "held",
            "reason": grant["reason"],
            "window_id": window_id,
            "error": grant.get("error", ""),
            "case_results": [],
            **_mode_meta(dry_run),
        }

    case_results: list[dict[str, Any]] = []
    for case in cases:
        outcome = run_window_case_step(
            window_id,
            case,
            grant["allowed_uploads"],
            dry_run,
        )
        case_results.append(outcome)
        if not outcome["ok"]:
            return {
                "status": "held",
                "reason": outcome["reason"],
                "window_id": window_id,
                "held_case_id": outcome["case_id"],
                "case_results": case_results,
                **_mode_meta(dry_run),
            }

    if not auto_approve:
        payload = DBOS.recv("window_save_approval", timeout_seconds=approval_timeout_s)
        if not (isinstance(payload, dict) and payload.get("approved") is True):
            return {
                "status": "held",
                "reason": "window_save_approval_denied_or_timeout",
                "window_id": window_id,
                "case_results": case_results,
                **_mode_meta(dry_run),
            }

    return {
        "status": "save_approved",
        "reason": "ok",
        "window_id": window_id,
        "allowed_uploads": grant["allowed_uploads"],
        "case_results": case_results,
        **_mode_meta(dry_run),
    }


@DBOS.step()
def evaluate_spark_role_step(
    trial_id: str,
    role: str,
    metrics: dict[str, Any] | None,
    min_samples: int,
) -> dict[str, Any]:
    """Evaluate one Spark benchmark role against the 011 T033 adoption gate."""
    if not isinstance(metrics, dict):
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": False,
            "reason": "missing_role",
        }
    if metrics.get("safety_failure") is True:
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": True,
            "reason": "safety_failure",
        }
    if "passed" in metrics and metrics["passed"] is not True:
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": False,
            "reason": "role_failed",
        }

    samples = metrics.get("samples")
    if (
        not _is_strict_int(samples)
        or not _is_strict_int(min_samples)
        or min_samples <= 0
    ):
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": False,
            "reason": "invalid_samples",
        }
    if samples < min_samples:
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": False,
            "reason": "insufficient_samples",
            "samples": samples,
        }

    eff_gain = metrics.get("efficiency_gain")
    eff_spread = metrics.get("efficiency_spread")
    rel_gain = metrics.get("reliability_gain")
    rel_spread = metrics.get("reliability_spread")
    if not (
        _is_real_number(eff_gain)
        and _is_real_number(eff_spread)
        and _is_real_number(rel_gain)
        and _is_real_number(rel_spread)
    ):
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": False,
            "reason": "invalid_metrics",
        }
    if eff_spread < 0 or rel_spread < 0:
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": False,
            "reason": "negative_spread",
        }
    if eff_gain <= 0 or rel_gain <= 0:
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": False,
            "reason": "tie_or_regression",
        }
    if not (eff_gain > 2.0 * eff_spread):
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": False,
            "reason": "efficiency_threshold_not_met",
        }
    if not (rel_gain > 2.0 * rel_spread):
        return {
            "trial_id": trial_id,
            "role": role,
            "passed": False,
            "safety_failure": False,
            "reason": "reliability_threshold_not_met",
        }

    return {
        "trial_id": trial_id,
        "role": role,
        "passed": True,
        "safety_failure": False,
        "reason": "ok",
        "samples": samples,
        "efficiency_gain": float(eff_gain),
        "efficiency_spread": float(eff_spread),
        "reliability_gain": float(rel_gain),
        "reliability_spread": float(rel_spread),
    }


@DBOS.workflow()
def _evaluate_spark_role_wf(
    trial_id: str,
    role: str,
    metrics: dict[str, Any] | None,
    min_samples: int,
) -> dict[str, Any]:
    return evaluate_spark_role_step(trial_id, role, metrics, min_samples)


@DBOS.workflow()
def spark_gpu_benchmark_workflow(
    trial_id: str,
    role_results: dict[str, dict[str, Any]],
    min_samples: int = 50,
    rollback_verified: bool = False,
    duplicate_held_job: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Evaluate all six Spark roles on a concurrency-1 queue and decide adoption."""
    if not dry_run:
        return {
            "trial_id": trial_id,
            "decision": "retain_hybrid",
            "status": "held",
            "reason": "live_gpu_benchmark_executor_unconfigured",
            "rollback_verified": rollback_verified is True,
            "duplicate_held_job": duplicate_held_job is True,
            "min_samples": min_samples,
            "reasons": ["live_gpu_benchmark_executor_unconfigured"],
            "role_evaluations": {},
            **_mode_meta(dry_run),
        }

    queue = ensure_gpu_benchmark_queue()
    role_evaluations: dict[str, dict[str, Any]] = {}
    safety_stopped = False

    safe_role_results = role_results if isinstance(role_results, dict) else {}
    for role in REQUIRED_SPARK_ROLES:
        handle = queue.enqueue(
            _evaluate_spark_role_wf,
            trial_id,
            role,
            safe_role_results.get(role),
            min_samples,
        )
        evaluation = handle.get_result(polling_interval_sec=_QUEUE_POLL_INTERVAL_S)
        role_evaluations[role] = evaluation
        if evaluation.get("safety_failure") is True:
            safety_stopped = True
            break

    reasons: list[str] = []
    if safety_stopped:
        reasons.append("safety_failure")
    for role in REQUIRED_SPARK_ROLES:
        if role not in role_evaluations:
            reasons.append(f"not_evaluated:{role}")
        elif not role_evaluations[role]["passed"]:
            reasons.append(f"{role}:{role_evaluations[role]['reason']}")
    if rollback_verified is not True:
        reasons.append("rollback_not_verified")
    if duplicate_held_job is not False:
        reasons.append("duplicate_held_job")

    all_passed = (
        not safety_stopped
        and len(role_evaluations) == len(REQUIRED_SPARK_ROLES)
        and all(item["passed"] for item in role_evaluations.values())
        and rollback_verified is True
        and duplicate_held_job is False
    )
    decision = "adopt_dynamo" if all_passed else "retain_hybrid"

    return {
        "trial_id": trial_id,
        "decision": decision,
        "status": "stopped_on_safety_failure" if safety_stopped else "completed",
        "reason": "ok" if not reasons else reasons[0],
        "rollback_verified": rollback_verified is True,
        "duplicate_held_job": duplicate_held_job is True,
        "min_samples": min_samples,
        "reasons": reasons,
        "role_evaluations": role_evaluations,
        **_mode_meta(dry_run),
    }


def _workflow_id(prefix: str, explicit: str | None, *, dry_run: bool) -> str:
    if explicit is not None:
        return scope_workflow_id(explicit, dry_run=dry_run)
    mode_tag = DRY_RUN_MODE if dry_run else LIVE_MODE
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    digest = hashlib.sha256(f"{prefix}-{mode_tag}-{stamp}".encode()).hexdigest()[:8]
    return scope_workflow_id(f"{prefix}-{stamp}-{digest}", dry_run=dry_run)


def _load_json_arg(raw: str | None, default: Any) -> Any:
    if raw is None:
        return default
    if raw.startswith("@"):
        return json.loads(Path(raw[1:]).read_text(encoding="utf-8"))
    return json.loads(raw)


def _default_expected_artifacts() -> dict[str, str]:
    return {"manifest.json": "0" * 64}


def _default_stages() -> list[dict[str, Any]]:
    return [{"stage_id": "preflight_smoke", "action": "dry_run_stage"}]


def _default_drive_trees() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "target": f"colab-data/{name}",
            "file_count": 0,
            "total_bytes": 0,
        }
        for name in CANONICAL_DRIVE_TREES
    ]


def _default_window_cases() -> list[dict[str, Any]]:
    return [{"case_id": "case_01", "upload": "upload_1.png"}]


def _default_role_results() -> dict[str, dict[str, Any]]:
    return {
        role: {
            "samples": 50,
            "efficiency_gain": 0.0,
            "efficiency_spread": 0.0,
            "reliability_gain": 0.0,
            "reliability_spread": 0.0,
        }
        for role in REQUIRED_SPARK_ROLES
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the four Tier 1 operator workflows."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run offline without external side effects (default: true).",
    )
    common.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip interactive DBOS.recv approval waits.",
    )
    common.add_argument(
        "--workflow-id",
        default=None,
        help="Explicit DBOS workflow ID.",
    )
    common.add_argument(
        "--dsn-env",
        default="DBOS_SYSTEM_DATABASE_URL",
        help="Environment variable name for the DBOS system database URL.",
    )
    common.add_argument(
        "--json",
        action="store_true",
        help="Print JSON output only.",
    )

    parser = argparse.ArgumentParser(
        description="Run self-hosted DBOS operator workflows for 000-222-my-comfyui-nodes."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_colab = sub.add_parser(
        "colab-stage",
        parents=[common],
        help="Run colab_stage_operator_workflow.",
    )
    p_colab.add_argument("--run-id", default="colab_dry_run")
    p_colab.add_argument("--results-id", default="")
    p_colab.add_argument("--expected-json", default=None)
    p_colab.add_argument("--stages-json", default=None)
    p_colab.add_argument("--observed-json", default=None)
    p_colab.add_argument("--approval-timeout", type=float, default=5.0)

    p_drive = sub.add_parser(
        "drive-migration",
        parents=[common],
        help="Run drive_migration_workflow.",
    )
    p_drive.add_argument("--migration-id", default="drive_migration_dry_run")
    p_drive.add_argument("--trees-json", default=None)
    p_drive.add_argument("--verified-copies-json", default=None)
    p_drive.add_argument("--approval-timeout", type=float, default=5.0)

    p_window = sub.add_parser(
        "live-window",
        parents=[common],
        help="Run live_comfy_window_workflow.",
    )
    p_window.add_argument("--window-id", default="live_window_dry_run")
    p_window.add_argument(
        "--window-open",
        action="store_true",
        default=False,
        help="Explicitly declare that an authorized live window is open.",
    )
    p_window.add_argument(
        "--allowed-uploads",
        default="upload_1.png,upload_2.png,upload_3.png,upload_4.png",
    )
    p_window.add_argument("--cases-json", default=None)
    p_window.add_argument("--foreign-queue-detected", action="store_true")
    p_window.add_argument("--approval-timeout", type=float, default=5.0)

    p_spark = sub.add_parser(
        "spark-benchmark",
        parents=[common],
        help="Run spark_gpu_benchmark_workflow.",
    )
    p_spark.add_argument("--trial-id", default="spark_benchmark_dry_run")
    p_spark.add_argument("--role-results-json", default=None)
    p_spark.add_argument("--min-samples", type=int, default=50)
    p_spark.add_argument("--rollback-verified", action="store_true")
    p_spark.add_argument("--duplicate-held-job", action="store_true")

    return parser.parse_args(argv)


def _emit_cli_result(
    command: str,
    result: dict[str, Any],
    *,
    as_json: bool,
) -> None:
    if as_json:
        print(json.dumps(result, indent=2))
    else:
        status = result.get("decision") or result.get("status")
        wf_id = result.get("workflow_id", "unassigned")
        print(f"{command} [{status}] wf={wf_id} reason={result.get('reason', 'ok')}")


def main(argv: list[str] | None = None) -> int:
    """Run one CLI subcommand through self-hosted DBOS."""
    args = parse_args(argv)
    try:
        wf_id = _workflow_id(args.command, args.workflow_id, dry_run=args.dry_run)
    except ValueError as err:
        result: dict[str, Any] = {
            "status": "held",
            "reason": "workflow_id_mode_mismatch",
            "error": str(err),
            "requested_workflow_id": args.workflow_id,
            **_mode_meta(args.dry_run),
        }
        if args.command == "drive-migration":
            result["cutover_ready"] = False
        elif args.command == "spark-benchmark":
            result["decision"] = "retain_hybrid"
            result["reasons"] = ["workflow_id_mode_mismatch"]
        _emit_cli_result(args.command, result, as_json=args.json)
        return 1

    dsn = load_operator_db_url(args.dsn_env)
    launch_operator_dbos(dsn)
    try:
        with SetWorkflowID(wf_id):
            if args.command == "colab-stage":
                raw_result = colab_stage_operator_workflow(
                    args.run_id,
                    _load_json_arg(args.expected_json, _default_expected_artifacts()),
                    _load_json_arg(args.stages_json, _default_stages()),
                    results_id=args.results_id,
                    observed_remote_artifacts=_load_json_arg(args.observed_json, None),
                    auto_approve=args.auto_approve,
                    approval_timeout_s=args.approval_timeout,
                    dry_run=args.dry_run,
                )
            elif args.command == "drive-migration":
                raw_result = drive_migration_workflow(
                    args.migration_id,
                    _load_json_arg(args.trees_json, _default_drive_trees()),
                    verified_copies=_load_json_arg(args.verified_copies_json, None),
                    auto_approve=args.auto_approve,
                    approval_timeout_s=args.approval_timeout,
                    dry_run=args.dry_run,
                )
            elif args.command == "live-window":
                uploads = [
                    item.strip()
                    for item in args.allowed_uploads.split(",")
                    if item.strip()
                ]
                raw_result = live_comfy_window_workflow(
                    args.window_id,
                    args.window_open,
                    uploads,
                    _load_json_arg(args.cases_json, _default_window_cases()),
                    foreign_queue_detected=args.foreign_queue_detected,
                    auto_approve=args.auto_approve,
                    approval_timeout_s=args.approval_timeout,
                    dry_run=args.dry_run,
                )
            else:
                raw_result = spark_gpu_benchmark_workflow(
                    args.trial_id,
                    _load_json_arg(args.role_results_json, _default_role_results()),
                    min_samples=args.min_samples,
                    rollback_verified=args.rollback_verified,
                    duplicate_held_job=args.duplicate_held_job,
                    dry_run=args.dry_run,
                )
        result = validate_workflow_result_mode(
            raw_result,
            dry_run=args.dry_run,
            command=args.command,
        )
        result["workflow_id"] = wf_id
        if args.workflow_id is not None:
            result["requested_workflow_id"] = args.workflow_id
    finally:
        DBOS.destroy()

    ok = is_workflow_result_success(args.command, result, dry_run=args.dry_run)
    _emit_cli_result(args.command, result, as_json=args.json)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
