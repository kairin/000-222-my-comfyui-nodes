"""Tests for self-hosted DBOS operator workflows in scripts/dbos_workflows.py."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from dbos import DBOS, SetWorkflowID

from scripts import dbos_workflows

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _wf_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def _passing_spark_roles() -> dict[str, dict[str, Any]]:
    return {
        role: {
            "samples": 60,
            "efficiency_gain": 5.0,
            "efficiency_spread": 2.0,
            "reliability_gain": 3.0,
            "reliability_spread": 1.0,
        }
        for role in dbos_workflows.REQUIRED_SPARK_ROLES
    }


def _canonical_trees() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "target": f"colab-data/{name}",
            "file_count": index + 1,
            "total_bytes": (index + 1) * 1024,
            "manifest_digest": f"{index + 1:064x}",
        }
        for index, name in enumerate(dbos_workflows.CANONICAL_DRIVE_TREES)
    ]


@pytest.fixture(scope="module", autouse=True)
def dbos_sqlite_runtime(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("dbos_test") / "dbos_test.sqlite"
    dbos_workflows.launch_operator_dbos(f"sqlite:///{db_path}")
    try:
        yield db_path
    finally:
        DBOS.destroy()


def test_operator_hold_error_is_picklable() -> None:
    err = dbos_workflows.OperatorHoldError(
        "missing_expected_artifact",
        {"run_id": "run_01", "missing": ["out.png"]},
    )
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, dbos_workflows.OperatorHoldError)
    assert restored.reason == "missing_expected_artifact"
    assert restored.details == {"run_id": "run_01", "missing": ["out.png"]}
    assert str(restored) == "missing_expected_artifact"


def test_load_operator_db_url_precedence_and_symlink_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_var = "COMFYUI_TEST_DB_URL"
    env_file = tmp_path / "db.env"
    env_file.write_text(f"{env_var}=sqlite:///from-file.sqlite\n", encoding="utf-8")

    monkeypatch.setenv(env_var, "sqlite:///from-env.sqlite")
    assert (
        dbos_workflows.load_operator_db_url(env_var, env_path=env_file)
        == "sqlite:///from-env.sqlite"
    )

    monkeypatch.delenv(env_var, raising=False)
    assert (
        dbos_workflows.load_operator_db_url(env_var, env_path=env_file)
        == "sqlite:///from-file.sqlite"
    )

    link_path = tmp_path / "db_link.env"
    link_path.symlink_to(env_file)
    with pytest.raises(RuntimeError, match="Refusing symlink"):
        dbos_workflows.load_operator_db_url(env_var, env_path=link_path)

    missing_file = tmp_path / "missing.env"
    fake_fleetd = type(sys)("fleetd")
    fake_fleetd_db = type(sys)("fleetd.db")
    fake_fleetd_db.load_db_url = lambda name: f"sqlite:///from-fleetd-{name}.sqlite"
    monkeypatch.setitem(sys.modules, "fleetd", fake_fleetd)
    monkeypatch.setitem(sys.modules, "fleetd.db", fake_fleetd_db)
    assert (
        dbos_workflows.load_operator_db_url(env_var, env_path=missing_file)
        == f"sqlite:///from-fleetd-{env_var}.sqlite"
    )


def test_gpu_benchmark_queue_has_concurrency_one() -> None:
    queue = DBOS.retrieve_queue(dbos_workflows.GPU_BENCHMARK_QUEUE_NAME)
    assert queue is not None
    assert queue.name == "gpu_benchmark_queue"
    assert queue._concurrency == 1


def test_all_four_workflows_end_to_end_dry_run_auto_approve() -> None:
    expected = {"a.png": SHA_A, "b.png": SHA_B}
    stages = [
        {"stage_id": "stage_extract", "action": "extract"},
        {"stage_id": "stage_upscale", "action": "kandinsky"},
    ]
    with SetWorkflowID(_wf_id("colab-e2e")):
        colab_res = dbos_workflows.colab_stage_operator_workflow(
            "run_e2e_01",
            expected,
            stages,
            results_id="drive_folder_01",
            auto_approve=True,
            dry_run=True,
        )
    assert colab_res["status"] == "completed"
    assert colab_res["mode"] == "dry_run_simulation"
    assert colab_res["live_evidence"] is False
    assert colab_res["verification"]["verified"] is True
    assert colab_res["verification"]["simulated"] is True
    assert len(colab_res["completed_stages"]) == 2
    assert all(stage["simulated"] is True for stage in colab_res["completed_stages"])
    assert len(colab_res["manifest_digest"]) == 64

    with SetWorkflowID(_wf_id("drive-e2e")):
        drive_res = dbos_workflows.drive_migration_workflow(
            "mig_e2e_01",
            _canonical_trees(),
            auto_approve=True,
            dry_run=True,
        )
    assert drive_res["status"] == "ready_for_cutover"
    assert drive_res["mode"] == "dry_run_simulation"
    assert drive_res["live_evidence"] is False
    assert drive_res["cutover_ready"] is True
    assert len(drive_res["tree_results"]) == 4
    assert all(item["simulated"] is True for item in drive_res["tree_results"])

    uploads = ["u1.png", "u2.png", "u3.png", "u4.png"]
    cases = [
        {"case_id": "c1", "upload": "u1.png"},
        {"case_id": "c2", "uploads": ["u2.png", "u4.png"]},
    ]
    with SetWorkflowID(_wf_id("window-e2e")):
        window_res = dbos_workflows.live_comfy_window_workflow(
            "win_e2e_01",
            True,
            uploads,
            cases,
            auto_approve=True,
            dry_run=True,
        )
    assert window_res["status"] == "save_approved"
    assert window_res["mode"] == "dry_run_simulation"
    assert window_res["live_evidence"] is False
    assert len(window_res["case_results"]) == 2
    assert all(item["simulated"] is True for item in window_res["case_results"])

    with SetWorkflowID(_wf_id("spark-e2e")):
        spark_res = dbos_workflows.spark_gpu_benchmark_workflow(
            "trial_e2e_01",
            _passing_spark_roles(),
            min_samples=50,
            rollback_verified=True,
            duplicate_held_job=False,
            dry_run=True,
        )
    assert spark_res["status"] == "completed"
    assert spark_res["mode"] == "dry_run_simulation"
    assert spark_res["live_evidence"] is False
    assert spark_res["decision"] == "adopt_dynamo"
    assert spark_res["reasons"] == []
    assert set(spark_res["role_evaluations"]) == set(
        dbos_workflows.REQUIRED_SPARK_ROLES
    )


def test_colab_stage_approval_send_vs_rejection_and_timeout() -> None:
    expected = {"out.png": SHA_A}
    stages = [{"stage_id": "stage_1", "action": "upscale"}]
    observed = {"out.png": {"sha256": SHA_A, "size": 2048}}

    approved_id = _wf_id("colab-approve")
    with SetWorkflowID(approved_id):
        handle = DBOS.start_workflow(
            dbos_workflows.colab_stage_operator_workflow,
            "run_approve",
            expected,
            stages,
            observed_remote_artifacts=observed,
            auto_approve=False,
            approval_timeout_s=3.0,
            dry_run=True,
        )
    DBOS.send(
        approved_id,
        message={"approved": True, "stage_id": "stage_1"},
        topic="stage_approval",
    )
    approved_res = handle.get_result(polling_interval_sec=0.05)
    assert approved_res["status"] == "completed"
    assert approved_res["verification"]["verified"] is True

    rejected_id = _wf_id("colab-reject")
    with SetWorkflowID(rejected_id):
        reject_handle = DBOS.start_workflow(
            dbos_workflows.colab_stage_operator_workflow,
            "run_reject",
            expected,
            stages,
            observed_remote_artifacts=observed,
            auto_approve=False,
            approval_timeout_s=3.0,
            dry_run=True,
        )
    DBOS.send(
        rejected_id,
        message={"approved": False, "stage_id": "stage_1"},
        topic="stage_approval",
    )
    rejected_res = reject_handle.get_result(polling_interval_sec=0.05)
    assert rejected_res["status"] == "held"
    assert rejected_res["reason"] == "stage_approval_denied_or_timeout"
    assert rejected_res["completed_stages"] == []

    timeout_id = _wf_id("colab-timeout")
    with SetWorkflowID(timeout_id):
        timeout_res = dbos_workflows.colab_stage_operator_workflow(
            "run_timeout",
            expected,
            stages,
            observed_remote_artifacts=observed,
            auto_approve=False,
            approval_timeout_s=0.1,
            dry_run=True,
        )
    assert timeout_res["status"] == "held"
    assert timeout_res["reason"] == "stage_approval_denied_or_timeout"
    assert timeout_res["completed_stages"] == []

    generic_ok_id = _wf_id("colab-generic-ok")
    with SetWorkflowID(generic_ok_id):
        generic_handle = DBOS.start_workflow(
            dbos_workflows.colab_stage_operator_workflow,
            "run_generic_ok",
            expected,
            stages,
            observed_remote_artifacts=observed,
            auto_approve=False,
            approval_timeout_s=3.0,
            dry_run=True,
        )
    DBOS.send(generic_ok_id, message={"approved": True}, topic="stage_approval")
    generic_res = generic_handle.get_result(polling_interval_sec=0.05)
    assert generic_res["status"] == "completed"

    wrong_stage_id = _wf_id("colab-wrong-stage")
    with SetWorkflowID(wrong_stage_id):
        wrong_handle = DBOS.start_workflow(
            dbos_workflows.colab_stage_operator_workflow,
            "run_wrong_stage",
            expected,
            stages,
            observed_remote_artifacts=observed,
            auto_approve=False,
            approval_timeout_s=3.0,
            dry_run=True,
        )
    DBOS.send(
        wrong_stage_id,
        message={"approved": True, "stage_id": "other_stage"},
        topic="stage_approval",
    )
    wrong_res = wrong_handle.get_result(polling_interval_sec=0.05)
    assert wrong_res["status"] == "held"
    assert wrong_res["reason"] == "stage_approval_denied_or_timeout"


def test_colab_idempotent_recovery_with_repeated_workflow_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = {"freeze": 0, "preflight": 0, "execute": 0, "verify": 0}

    orig_freeze = dbos_workflows._freeze_expected_inventory_impl
    orig_preflight = dbos_workflows._preflight_colab_stages_impl
    orig_execute = dbos_workflows._execute_colab_stage_impl
    orig_verify = dbos_workflows._verify_drive_inventory_impl

    def wrapped_freeze(*args: Any, **kwargs: Any) -> dict[str, Any]:
        counts["freeze"] += 1
        return orig_freeze(*args, **kwargs)

    def wrapped_preflight(*args: Any, **kwargs: Any) -> dict[str, Any]:
        counts["preflight"] += 1
        return orig_preflight(*args, **kwargs)

    def wrapped_execute(*args: Any, **kwargs: Any) -> dict[str, Any]:
        counts["execute"] += 1
        return orig_execute(*args, **kwargs)

    def wrapped_verify(*args: Any, **kwargs: Any) -> dict[str, Any]:
        counts["verify"] += 1
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(
        dbos_workflows, "_freeze_expected_inventory_impl", wrapped_freeze
    )
    monkeypatch.setattr(
        dbos_workflows, "_preflight_colab_stages_impl", wrapped_preflight
    )
    monkeypatch.setattr(dbos_workflows, "_execute_colab_stage_impl", wrapped_execute)
    monkeypatch.setattr(dbos_workflows, "_verify_drive_inventory_impl", wrapped_verify)

    wf_id = _wf_id("colab-idempotent")
    expected = {"item_1.png": SHA_A, "item_2.png": SHA_B}
    stages = [{"stage_id": "s1", "action": "render"}]
    observed = {
        "item_1.png": {"sha256": SHA_A, "size": 512},
        "item_2.png": {"sha256": SHA_B, "size": 1024},
    }

    with SetWorkflowID(wf_id):
        first = dbos_workflows.colab_stage_operator_workflow(
            "run_idem",
            expected,
            stages,
            observed_remote_artifacts=observed,
            auto_approve=True,
            dry_run=True,
        )
    assert first["status"] == "completed"
    assert counts == {"freeze": 1, "preflight": 1, "execute": 1, "verify": 1}

    with SetWorkflowID(wf_id):
        second = dbos_workflows.colab_stage_operator_workflow(
            "run_idem",
            expected,
            stages,
            observed_remote_artifacts=observed,
            auto_approve=True,
            dry_run=True,
        )
    assert second == first
    assert counts == {"freeze": 1, "preflight": 1, "execute": 1, "verify": 1}


def test_t035_negative_control_missing_artifact_and_sha256_mismatch() -> None:
    expected = {"a.png": SHA_A, "b.png": SHA_B, "c.png": SHA_C}
    stages = [{"stage_id": "s1", "action": "render"}]

    observed_missing_one = {
        "a.png": {"sha256": SHA_A, "size": 100},
        "b.png": {"sha256": SHA_B, "size": 200},
    }
    with SetWorkflowID(_wf_id("t035-missing")):
        missing_res = dbos_workflows.colab_stage_operator_workflow(
            "run_t035_missing",
            expected,
            stages,
            observed_remote_artifacts=observed_missing_one,
            auto_approve=True,
            dry_run=True,
        )
    assert missing_res["status"] == "held"
    assert missing_res["reason"] == "missing_expected_artifact"
    assert missing_res["verification"]["verified"] is False
    assert missing_res["verification"]["missing"] == ["c.png"]

    observed_bad_hash = {
        "a.png": {"sha256": SHA_A, "size": 100},
        "b.png": {"sha256": SHA_B, "size": 200},
        "c.png": {"sha256": "f" * 64, "size": 300},
    }
    with SetWorkflowID(_wf_id("t035-mismatch")):
        mismatch_res = dbos_workflows.colab_stage_operator_workflow(
            "run_t035_mismatch",
            expected,
            stages,
            observed_remote_artifacts=observed_bad_hash,
            auto_approve=True,
            dry_run=True,
        )
    assert mismatch_res["status"] == "held"
    assert mismatch_res["reason"] == "sha256_mismatch"
    assert mismatch_res["verification"]["mismatched"] == ["c.png"]


def test_drive_migration_rejects_duplicate_target_and_supports_send_approval() -> None:
    dup_trees = [
        {"name": "qwen-loras", "target": "colab-data/shared"},
        {"name": "qwen-models", "target": "colab-data/shared"},
    ]
    with SetWorkflowID(_wf_id("drive-dup")):
        dup_res = dbos_workflows.drive_migration_workflow(
            "mig_dup",
            dup_trees,
            auto_approve=True,
            dry_run=True,
        )
    assert dup_res["status"] == "held"
    assert dup_res["reason"] == "duplicate_target_name"
    assert dup_res["cutover_ready"] is False

    empty_target_trees = [{"name": "qwen-loras", "target": ""}]
    with SetWorkflowID(_wf_id("drive-empty-target")):
        empty_res = dbos_workflows.drive_migration_workflow(
            "mig_empty_target",
            empty_target_trees,
            auto_approve=True,
            dry_run=True,
        )
    assert empty_res["status"] == "held"
    assert empty_res["reason"] == "empty_target_name"

    trees = _canonical_trees()
    verified_copies = {
        tree["name"]: {
            "file_count": tree["file_count"],
            "total_bytes": tree["total_bytes"],
            "manifest_digest": tree["manifest_digest"],
        }
        for tree in trees
    }
    bad_copies = {
        **verified_copies,
        "Ideogram": {
            "file_count": 999,
            "total_bytes": 123,
            "manifest_digest": "0" * 64,
        },
    }
    with SetWorkflowID(_wf_id("drive-parity-mismatch")):
        mismatch_res = dbos_workflows.drive_migration_workflow(
            "mig_parity_mismatch",
            trees,
            verified_copies=bad_copies,
            auto_approve=True,
            dry_run=True,
        )
    assert mismatch_res["status"] == "held"
    assert mismatch_res["reason"] == "copy_parity_mismatch"
    assert mismatch_res["cutover_ready"] is False
    assert mismatch_res["mode"] == "dry_run_simulation"
    assert mismatch_res["live_evidence"] is False
    wf_id = _wf_id("drive-send")
    with SetWorkflowID(wf_id):
        handle = DBOS.start_workflow(
            dbos_workflows.drive_migration_workflow,
            "mig_send",
            trees,
            verified_copies=verified_copies,
            auto_approve=False,
            approval_timeout_s=3.0,
            dry_run=True,
        )
    DBOS.send(wf_id, message={"approved": True}, topic="drive_copy_approval")
    res = handle.get_result(polling_interval_sec=0.05)
    assert res["status"] == "ready_for_cutover"
    assert res["cutover_ready"] is True
    assert res["mode"] == "dry_run_simulation"
    assert res["live_evidence"] is False


def test_t022_live_window_enforcement_holds_on_foreign_queue_and_fifth_upload() -> None:
    uploads = ["u1.png", "u2.png", "u3.png", "u4.png"]
    valid_cases = [{"case_id": "c1", "upload": "u1.png"}]

    with SetWorkflowID(_wf_id("t022-foreign")):
        foreign_res = dbos_workflows.live_comfy_window_workflow(
            "win_foreign",
            True,
            uploads,
            valid_cases,
            foreign_queue_detected=True,
            auto_approve=True,
            dry_run=True,
        )
    assert foreign_res["status"] == "held"
    assert foreign_res["reason"] == "foreign_queue_detected"
    assert foreign_res["case_results"] == []

    with SetWorkflowID(_wf_id("t022-five-allowed")):
        five_allowed_res = dbos_workflows.live_comfy_window_workflow(
            "win_five_allowed",
            True,
            [*uploads, "u5.png"],
            valid_cases,
            auto_approve=True,
            dry_run=True,
        )
    assert five_allowed_res["status"] == "held"
    assert five_allowed_res["reason"] == "invalid_allowed_uploads"
    assert five_allowed_res["case_results"] == []

    cases_with_fifth = [
        {"case_id": "c1", "upload": "u1.png"},
        {"case_id": "c2", "upload": "u5_unapproved.png"},
        {"case_id": "c3", "upload": "u2.png"},
    ]
    with SetWorkflowID(_wf_id("t022-fifth-case")):
        fifth_case_res = dbos_workflows.live_comfy_window_workflow(
            "win_fifth_case",
            True,
            uploads,
            cases_with_fifth,
            auto_approve=True,
            dry_run=True,
        )
    assert fifth_case_res["status"] == "held"
    assert fifth_case_res["reason"] == "unapproved_upload"
    assert fifth_case_res["held_case_id"] == "c2"
    assert len(fifth_case_res["case_results"]) == 2

    save_wf_id = _wf_id("t022-save-send")
    with SetWorkflowID(save_wf_id):
        handle = DBOS.start_workflow(
            dbos_workflows.live_comfy_window_workflow,
            "win_save_send",
            True,
            uploads,
            valid_cases,
            auto_approve=False,
            approval_timeout_s=3.0,
            dry_run=True,
        )
    DBOS.send(save_wf_id, message={"approved": True}, topic="window_save_approval")
    save_res = handle.get_result(polling_interval_sec=0.05)
    assert save_res["status"] == "save_approved"

    with SetWorkflowID(_wf_id("t022-closed")):
        closed_res = dbos_workflows.live_comfy_window_workflow(
            "win_closed",
            False,
            uploads,
            valid_cases,
            auto_approve=True,
            dry_run=True,
        )
    assert closed_res["status"] == "held"
    assert closed_res["reason"] == "window_not_open"


def test_cli_parse_args_all_subcommands() -> None:
    for subcmd in ("colab-stage", "drive-migration", "live-window", "spark-benchmark"):
        parsed = dbos_workflows.parse_args(
            [subcmd, "--dry-run", "--auto-approve", "--workflow-id", "wf-1", "--json"]
        )
        assert parsed.command == subcmd
        assert parsed.dry_run is True
        assert parsed.auto_approve is True
        assert parsed.workflow_id == "wf-1"
        assert parsed.json is True

    default_window = dbos_workflows.parse_args(["live-window"])
    assert default_window.window_open is False
    assert default_window.dry_run is True

    open_window = dbos_workflows.parse_args(["live-window", "--window-open"])
    assert open_window.window_open is True


def test_all_four_workflows_fail_closed_when_live_executor_unconfigured() -> None:
    expected = {"a.png": SHA_A}
    stages = [{"stage_id": "stage_1", "action": "upscale"}]
    with SetWorkflowID(_wf_id("live-colab-hold")):
        colab_res = dbos_workflows.colab_stage_operator_workflow(
            "run_live_01",
            expected,
            stages,
            results_id="drive_folder_01",
            observed_remote_artifacts={"a.png": {"sha256": SHA_A, "size": 128}},
            auto_approve=True,
            dry_run=False,
        )
    assert colab_res["status"] == "held"
    assert colab_res["reason"] == "live_colab_executor_unconfigured"
    assert colab_res["mode"] == "live"
    assert colab_res["dry_run"] is False
    assert colab_res["live_evidence"] is False
    assert colab_res["completed_stages"] == []

    trees = _canonical_trees()
    verified_copies = {
        tree["name"]: {
            "file_count": tree["file_count"],
            "total_bytes": tree["total_bytes"],
            "manifest_digest": tree["manifest_digest"],
        }
        for tree in trees
    }
    with SetWorkflowID(_wf_id("live-drive-hold")):
        drive_res = dbos_workflows.drive_migration_workflow(
            "mig_live_01",
            trees,
            verified_copies=verified_copies,
            auto_approve=True,
            dry_run=False,
        )
    assert drive_res["status"] == "held"
    assert drive_res["reason"] == "live_drive_executor_unconfigured"
    assert drive_res["cutover_ready"] is False
    assert drive_res["mode"] == "live"
    assert drive_res["dry_run"] is False
    assert drive_res["live_evidence"] is False
    assert drive_res["tree_results"] == []

    uploads = ["u1.png", "u2.png", "u3.png", "u4.png"]
    cases = [{"case_id": "c1", "upload": "u1.png"}]
    with SetWorkflowID(_wf_id("live-window-hold")):
        window_res = dbos_workflows.live_comfy_window_workflow(
            "win_live_01",
            True,
            uploads,
            cases,
            auto_approve=False,
            dry_run=False,
        )
    assert window_res["status"] == "held"
    assert window_res["reason"] == "live_comfy_executor_unconfigured"
    assert window_res["mode"] == "live"
    assert window_res["dry_run"] is False
    assert window_res["live_evidence"] is False
    assert window_res["case_results"] == []

    with SetWorkflowID(_wf_id("live-spark-hold")):
        spark_res = dbos_workflows.spark_gpu_benchmark_workflow(
            "trial_live_01",
            _passing_spark_roles(),
            min_samples=50,
            rollback_verified=True,
            duplicate_held_job=False,
            dry_run=False,
        )
    assert spark_res["status"] == "held"
    assert spark_res["decision"] == "retain_hybrid"
    assert spark_res["reason"] == "live_gpu_benchmark_executor_unconfigured"
    assert spark_res["mode"] == "live"
    assert spark_res["dry_run"] is False
    assert spark_res["live_evidence"] is False
    assert spark_res["role_evaluations"] == {}


def test_live_window_rejects_empty_cases_and_live_auto_approve() -> None:
    uploads = ["u1.png", "u2.png", "u3.png", "u4.png"]
    cases = [{"case_id": "c1", "upload": "u1.png"}]

    with SetWorkflowID(_wf_id("window-empty-dry")):
        empty_dry = dbos_workflows.live_comfy_window_workflow(
            "win_empty_dry",
            True,
            uploads,
            [],
            auto_approve=True,
            dry_run=True,
        )
    assert empty_dry["status"] == "held"
    assert empty_dry["reason"] == "empty_case_set"
    assert empty_dry["mode"] == "dry_run_simulation"
    assert empty_dry["live_evidence"] is False

    with SetWorkflowID(_wf_id("window-empty-live")):
        empty_live = dbos_workflows.live_comfy_window_workflow(
            "win_empty_live",
            True,
            uploads,
            [],
            auto_approve=False,
            dry_run=False,
        )
    assert empty_live["status"] == "held"
    assert empty_live["reason"] == "empty_case_set"
    assert empty_live["mode"] == "live"
    assert empty_live["live_evidence"] is False

    with SetWorkflowID(_wf_id("window-live-auto-approve")):
        live_auto = dbos_workflows.live_comfy_window_workflow(
            "win_live_auto",
            True,
            uploads,
            cases,
            auto_approve=True,
            dry_run=False,
        )
    assert live_auto["status"] == "held"
    assert live_auto["reason"] == "live_auto_approve_forbidden"
    assert live_auto["mode"] == "live"
    assert live_auto["live_evidence"] is False
    assert live_auto["case_results"] == []


@pytest.mark.parametrize(
    ("mutation_name", "mutate_fn"),
    [
        (
            "missing_role",
            lambda roles, kw: roles.pop("operations"),
        ),
        (
            "tied_efficiency_metric",
            lambda roles, kw: roles["vision"].update(
                {"efficiency_gain": 0.0, "efficiency_spread": 0.0}
            ),
        ),
        (
            "exact_threshold_efficiency_gain",
            lambda roles, kw: roles["lifecycle"].update(
                {"efficiency_gain": 4.0, "efficiency_spread": 2.0}
            ),
        ),
        (
            "exact_threshold_reliability_gain",
            lambda roles, kw: roles["local_agents"].update(
                {"reliability_gain": 2.0, "reliability_spread": 1.0}
            ),
        ),
        (
            "insufficient_samples",
            lambda roles, kw: roles["diffusion_conditioning"].update({"samples": 49}),
        ),
        (
            "rollback_not_verified",
            lambda roles, kw: kw.update({"rollback_verified": False}),
        ),
        (
            "duplicate_held_job",
            lambda roles, kw: kw.update({"duplicate_held_job": True}),
        ),
    ],
)
def test_t033_spark_benchmark_mutation_matrix_retains_hybrid(
    mutation_name: str,
    mutate_fn: Any,
) -> None:
    roles = _passing_spark_roles()
    kwargs = {
        "min_samples": 50,
        "rollback_verified": True,
        "duplicate_held_job": False,
        "dry_run": True,
    }
    mutate_fn(roles, kwargs)

    with SetWorkflowID(_wf_id(f"t033-{mutation_name}")):
        res = dbos_workflows.spark_gpu_benchmark_workflow(
            f"trial_{mutation_name}",
            roles,
            **kwargs,
        )
    assert res["decision"] == "retain_hybrid"
    assert res["reasons"]


def test_t033_spark_benchmark_stops_on_first_safety_failure() -> None:
    roles = _passing_spark_roles()
    roles["structured_planning"]["safety_failure"] = True

    with SetWorkflowID(_wf_id("t033-safety-stop")):
        res = dbos_workflows.spark_gpu_benchmark_workflow(
            "trial_safety_stop",
            roles,
            min_samples=50,
            rollback_verified=True,
            duplicate_held_job=False,
            dry_run=True,
        )
    assert res["decision"] == "retain_hybrid"
    assert res["status"] == "stopped_on_safety_failure"
    assert list(res["role_evaluations"]) == ["lifecycle", "structured_planning"]


def test_cli_colab_stage_dry_run_subprocess(tmp_path: Path) -> None:
    db_path = tmp_path / "cli_dbos.sqlite"
    env = os.environ.copy()
    env["TEST_DBOS_CLI_URL"] = f"sqlite:///{db_path}"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/dbos_workflows.py",
            "colab-stage",
            "--dry-run",
            "--auto-approve",
            "--workflow-id",
            _wf_id("cli-colab"),
            "--dsn-env",
            "TEST_DBOS_CLI_URL",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "completed"
    assert payload["dry_run"] is True
    assert payload["mode"] == "dry_run_simulation"
    assert payload["live_evidence"] is False

    live_proc = subprocess.run(
        [
            sys.executable,
            "scripts/dbos_workflows.py",
            "colab-stage",
            "--no-dry-run",
            "--auto-approve",
            "--workflow-id",
            _wf_id("cli-colab-live"),
            "--dsn-env",
            "TEST_DBOS_CLI_URL",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert live_proc.returncode == 1
    live_payload = json.loads(live_proc.stdout)
    assert live_payload["status"] == "held"
    assert live_payload["reason"] == "live_colab_executor_unconfigured"
    assert live_payload["mode"] == "live"
    assert live_payload["live_evidence"] is False


def test_dry_run_to_live_same_workflow_id_replay_regression_cli(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "replay_guard.sqlite"
    env = os.environ.copy()
    env["TEST_DBOS_REPLAY_URL"] = f"sqlite:///{db_path}"

    cases = [
        (
            "colab-stage",
            ["--auto-approve"],
            "completed",
            "live_colab_executor_unconfigured",
        ),
        (
            "drive-migration",
            ["--auto-approve"],
            "ready_for_cutover",
            "live_drive_executor_unconfigured",
        ),
        (
            "live-window",
            ["--window-open", "--auto-approve"],
            "save_approved",
            "live_auto_approve_forbidden",
        ),
        (
            "live-window",
            ["--window-open"],
            None,
            "live_comfy_executor_unconfigured",
        ),
        (
            "spark-benchmark",
            [],
            "completed",
            "live_gpu_benchmark_executor_unconfigured",
        ),
    ]

    for index, (subcmd, extra_flags, dry_status, live_reason) in enumerate(cases):
        shared_id = f"shared-wf-{index}"
        if dry_status is not None:
            dry_proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/dbos_workflows.py",
                    subcmd,
                    "--dry-run",
                    *extra_flags,
                    "--workflow-id",
                    shared_id,
                    "--dsn-env",
                    "TEST_DBOS_REPLAY_URL",
                    "--json",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            assert dry_proc.returncode == 0, dry_proc.stderr
            dry_payload = json.loads(dry_proc.stdout)
            assert dry_payload["status"] == dry_status
            assert dry_payload["mode"] == "dry_run_simulation"
            assert dry_payload["live_evidence"] is False
            assert dry_payload["workflow_id"] == f"{shared_id}:dry-run"
            assert dry_payload["requested_workflow_id"] == shared_id

        live_proc = subprocess.run(
            [
                sys.executable,
                "scripts/dbos_workflows.py",
                subcmd,
                "--no-dry-run",
                *extra_flags,
                "--workflow-id",
                shared_id,
                "--dsn-env",
                "TEST_DBOS_REPLAY_URL",
                "--json",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert live_proc.returncode == 1
        live_payload = json.loads(live_proc.stdout)
        assert live_payload["status"] == "held"
        assert live_payload["reason"] == live_reason
        assert live_payload["mode"] == "live"
        assert live_payload["dry_run"] is False
        assert live_payload["live_evidence"] is False
        assert live_payload["workflow_id"] == f"{shared_id}:live"
        assert live_payload["requested_workflow_id"] == shared_id

    explicit_mismatch = subprocess.run(
        [
            sys.executable,
            "scripts/dbos_workflows.py",
            "colab-stage",
            "--no-dry-run",
            "--workflow-id",
            "shared-wf-0:dry-run",
            "--dsn-env",
            "TEST_DBOS_REPLAY_URL",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert explicit_mismatch.returncode == 1
    mismatch_payload = json.loads(explicit_mismatch.stdout)
    assert mismatch_payload["status"] == "held"
    assert mismatch_payload["reason"] == "workflow_id_mode_mismatch"
    assert mismatch_payload["mode"] == "live"
    assert mismatch_payload["live_evidence"] is False


def test_run_scoped_workflow_prevents_dry_run_to_live_replay() -> None:
    shared_id = _wf_id("py-shared")
    expected = {"a.png": SHA_A}
    stages = [{"stage_id": "s1", "action": "render"}]

    dry_res = dbos_workflows.run_scoped_workflow(
        dbos_workflows.colab_stage_operator_workflow,
        shared_id,
        "run_py_shared",
        expected,
        stages,
        auto_approve=True,
        dry_run=True,
        command="colab-stage",
    )
    assert dry_res["status"] == "completed"
    assert dry_res["mode"] == "dry_run_simulation"
    assert dry_res["live_evidence"] is False
    assert dry_res["workflow_id"] == f"{shared_id}:dry-run"

    live_res = dbos_workflows.run_scoped_workflow(
        dbos_workflows.colab_stage_operator_workflow,
        shared_id,
        "run_py_shared",
        expected,
        stages,
        auto_approve=True,
        dry_run=False,
        command="colab-stage",
    )
    assert live_res["status"] == "held"
    assert live_res["reason"] == "live_colab_executor_unconfigured"
    assert live_res["mode"] == "live"
    assert live_res["dry_run"] is False
    assert live_res["live_evidence"] is False
    assert live_res["workflow_id"] == f"{shared_id}:live"

    with pytest.raises(ValueError, match="cannot run as :live"):
        dbos_workflows.scope_workflow_id(f"{shared_id}:dry-run", dry_run=False)
    with pytest.raises(ValueError, match="cannot run as :dry-run"):
        dbos_workflows.scope_workflow_id(f"{shared_id}:live", dry_run=True)


def test_cli_and_validator_reject_replayed_simulation_result_on_live_request(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    replayed_sim = {
        "status": "completed",
        "reason": "ok",
        "mode": "dry_run_simulation",
        "dry_run": True,
        "live_evidence": False,
    }
    checked = dbos_workflows.validate_workflow_result_mode(
        replayed_sim,
        dry_run=False,
        command="colab-stage",
    )
    assert checked["status"] == "held"
    assert checked["reason"] == "result_mode_mismatch"
    assert checked["requested_mode"] == "live"
    assert checked["returned_mode"] == "dry_run_simulation"
    assert checked["mode"] == "live"
    assert checked["live_evidence"] is False
    assert (
        dbos_workflows.is_workflow_result_success(
            "colab-stage",
            replayed_sim,
            dry_run=False,
        )
        is False
    )
    assert (
        dbos_workflows.is_workflow_result_success(
            "colab-stage",
            {
                "status": "completed",
                "mode": "live",
                "dry_run": False,
                "live_evidence": False,
            },
            dry_run=False,
        )
        is False
    )

    monkeypatch.setattr(
        dbos_workflows, "load_operator_db_url", lambda _env: "sqlite:///unused.sqlite"
    )
    monkeypatch.setattr(dbos_workflows, "launch_operator_dbos", lambda _dsn: None)
    monkeypatch.setattr(dbos_workflows.DBOS, "destroy", staticmethod(lambda: None))
    monkeypatch.setattr(
        dbos_workflows,
        "colab_stage_operator_workflow",
        lambda *_a, **_kw: dict(replayed_sim),
    )

    rc = dbos_workflows.main(
        [
            "colab-stage",
            "--no-dry-run",
            "--workflow-id",
            "mocked-replay-id",
            "--json",
        ]
    )
    assert rc == 1
    out_payload = json.loads(capsys.readouterr().out)
    assert out_payload["status"] == "held"
    assert out_payload["reason"] == "result_mode_mismatch"
    assert out_payload["mode"] == "live"
    assert out_payload["dry_run"] is False
    assert out_payload["live_evidence"] is False
    assert out_payload["workflow_id"] == "mocked-replay-id:live"
