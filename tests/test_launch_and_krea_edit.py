"""Offline tests for canonical launch/folder_batch/reference_set and krea_edit modules."""

import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import folder_batch
import krea_edit
import launch
import reference_set

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64


def _img_bytes(color):
    im = Image.new("RGB", (16, 16), color)
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def test_no_personal_ids_or_fixed_review_pins_in_canonical_scripts():
    import ast

    tree = ast.parse((SCRIPTS / "launch.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "results_id"
                    and isinstance(v, ast.Constant)
                ):
                    assert v.value is None, (
                        "results_id must not have a hardcoded Drive ID default"
                    )
    for name in ("launch.py", "folder_batch.py", "reference_set.py", "krea_edit.py"):
        src = (SCRIPTS / name).read_text()
        assert "REVIEW_SHA" not in src
        assert "RING_SHA" not in src


def test_launch_config_parameters_and_guards():
    c = launch.config(HEX_A, HEX_B, HEX_C, "run-01")
    assert c["results_id"] is None and c["approved"] is False
    assert c["review_zip"] == "Review/target-review.zip"
    c2 = launch.config(
        HEX_A, HEX_B, HEX_C, "run_2", approved=True, results_id="Folder_123-ab"
    )
    assert c2["results_id"] == "Folder_123-ab" and c2["approved"] is True
    with pytest.raises(RuntimeError, match="trusted digests"):
        launch.config("bad", HEX_B, HEX_C, "run-01")
    with pytest.raises(RuntimeError, match="simple run name"):
        launch.config(HEX_A, HEX_B, HEX_C, "../escape")
    with pytest.raises(RuntimeError, match="review_zip"):
        launch.config(HEX_A, HEX_B, HEX_C, "ok", review_zip="../outside.zip")
    with pytest.raises(RuntimeError, match="Drive folder ID"):
        launch.config(HEX_A, HEX_B, HEX_C, "ok", results_id="bad id with spaces")


def test_reference_set_expand_default_and_custom_names(tmp_path):
    ref = tmp_path / "References"
    ref.mkdir()
    (ref / "a.png").write_bytes(b"one")
    (ref / "b.png").write_bytes(b"two")
    jobs = [{"source": "Inputs/x.png", "reference_set": "all-five", "authorized": True}]
    with pytest.raises(ValueError, match="Missing character"):
        reference_set.expand(tmp_path, jobs)
    out = reference_set.expand(tmp_path, jobs, names=["a.png", "b.png"])
    assert len(out) == 2 and out[0]["reference"] == "References/a.png"
    assert "reference_set" not in out[0]


def test_folder_batch_scan_skips_hidden_and_duplicates(tmp_path):
    folder = tmp_path / "Inputs"
    (folder / ".hidden").mkdir(parents=True)
    (folder / "sub").mkdir()
    (folder / "a.png").write_bytes(_img_bytes((1, 2, 3)))
    (folder / "sub" / "copy.png").write_bytes(_img_bytes((1, 2, 3)))
    (folder / "sub" / "other.png").write_bytes(_img_bytes((9, 9, 9)))
    (folder / ".hidden" / "h.png").write_bytes(_img_bytes((4, 4, 4)))
    (folder / "notes.txt").write_text("skip")
    seen = folder_batch.scan(folder)
    assert len(seen) == 2


def test_batch_stage_persistence_requires_results_id_or_drive_root(tmp_path):
    import batch_stage

    with pytest.raises(batch_stage.StageError, match="results_id is required"):
        batch_stage._verify_persistence(
            tmp_path, {"results_id": None}, {}, None, str(SCRIPTS)
        )


# ---------------- krea_edit ----------------


def test_krea_build_graph_defaults_and_second_image_and_lora():
    g = krea_edit.build_graph(seed=42)
    assert g["55"]["class_type"] == "UnetLoaderGGUF"
    assert "71" in g and g["53"]["inputs"]["seed"] == 42
    assert "source_latent_b" not in g["79"]["inputs"]

    g2 = krea_edit.build_graph(
        second_image="b.png", lora_strength=0, seed=5, width=768, height=768
    )
    assert "71" not in g2 and g2["53"]["inputs"]["model"] == ["79", 0]
    assert g2["79"]["inputs"]["source_latent_b"] == ["92", 0]
    assert g2["84"]["inputs"]["image_b"] == ["90", 0]


def test_krea_build_graph_rejects_bad_params():
    with pytest.raises(ValueError, match="width"):
        krea_edit.build_graph(width=True)
    with pytest.raises(ValueError, match="sampler"):
        krea_edit.build_graph(sampler_name="not-a-sampler")
    with pytest.raises(ValueError, match="fit_mode"):
        krea_edit.build_graph(fit_mode="stretch")


def test_krea_download_file_path_safety_and_cache(tmp_path):
    cached = tmp_path / "model.safetensors"
    cached.write_bytes(b"x" * 200)
    (tmp_path / "model.safetensors.source-url").write_text("https://example.com/m")
    assert (
        krea_edit.download_file(
            "https://example.com/m", tmp_path, "model.safetensors", min_bytes=100
        )
        == cached
    )
    with pytest.raises(ValueError, match="Invalid download filename"):
        krea_edit.download_file(
            "https://example.com/m",
            tmp_path,
            "../evil.safetensors",
            run=lambda *a, **k: None,
        )


def test_krea_fetch_assets_creates_symlink_and_extra_lora(tmp_path):
    calls = []

    def fake_run(cmd, check=True, **kw):
        calls.append(cmd)
        # simulate aria2c writing -o file into -d dir
        out_name = cmd[cmd.index("-o") + 1]
        out_dir = cmd[cmd.index("-d") + 1]
        (Path(out_dir) / out_name).write_bytes(b"x" * 2_000_000)

    class FakeCompleted:
        pass

    active = krea_edit.fetch_assets(
        tmp_path,
        extra_lora_url="https://huggingface.co/a/b/resolve/main/custom.safetensors",
        lora_source="url",
        run=fake_run,
    )
    assert active == "custom.safetensors"
    assert (
        tmp_path / "models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"
    ).is_symlink()


def test_krea_submit_and_wait_and_outputs_and_copy(tmp_path):
    class Resp:
        def __init__(self, data):
            self.data = json.dumps(data).encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self.data

    responses = [
        {"prompt_id": "abc"},
        {
            "abc": {
                "status": {"status_str": "success"},
                "outputs": {"29": {"images": [{"filename": "out.png"}]}},
            }
        },
    ]

    def fake_opener(req, **kw):
        return Resp(responses.pop(0))

    entry = krea_edit.submit_and_wait(
        {"1": {}}, opener=fake_opener, sleep=lambda s: None
    )
    out_root = tmp_path / "output"
    out_root.mkdir()
    (out_root / "out.png").write_bytes(b"png-bytes")
    paths = krea_edit.output_paths(entry, tmp_path)
    assert paths == [out_root / "out.png"]
    dest = krea_edit.copy_verified(paths[0], tmp_path / "drive-dest")
    assert dest.read_bytes() == b"png-bytes"


def test_krea_output_paths_rejects_traversal(tmp_path):
    entry = {
        "outputs": {"29": {"images": [{"filename": "..", "subfolder": "../../etc"}]}}
    }
    with pytest.raises(ValueError):
        krea_edit.output_paths(entry, tmp_path)


def test_batch_stage_accepts_none_results_id_with_drive_root_or_sync_verifier(tmp_path):
    import batch_stage

    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    # _validate_config must accept results_id=None
    batch_stage._validate_config(c)
    run_dir = tmp_path / "worker" / "Results" / "run1"
    drive_root = tmp_path / "drive"
    remote_dir = drive_root / "Results" / "run1"
    run_dir.mkdir(parents=True)
    remote_dir.mkdir(parents=True)
    (run_dir / "a.txt").write_bytes(b"hello")
    (remote_dir / "a.txt").write_bytes(b"hello")
    state_dir = tmp_path / "worker" / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "ledger.json").write_text(json.dumps({"jobs": {}}))
    (state_dir / "output-manifest.json").write_text("{}")
    wcfg = {**c, "worker": str(tmp_path / "worker")}
    batch_stage._verify_persistence(
        run_dir, {**wcfg, "drive_root": str(drive_root)}, {}, None, str(SCRIPTS)
    )
    seen = []
    batch_stage._verify_persistence(
        run_dir, wcfg, {}, lambda r, rid, led: seen.append(rid), str(SCRIPTS)
    )
    assert seen == [None]


def test_archive_completed_refuses_without_results_id_and_keeps_original(tmp_path):
    src = tmp_path / "Inputs" / "a.png"
    src.parent.mkdir()
    src.write_bytes(b"original")
    c = {"root": str(tmp_path), "run_name": "r1", "results_id": None}
    with pytest.raises(RuntimeError, match="results_id is required"):
        folder_batch.archive_completed(c, {"jobs": {}}, verify=lambda *a: None)
    assert src.read_bytes() == b"original"


def test_copy_verified_never_overwrites_three_same_name_files(tmp_path):
    outs = []
    for idx, payload in enumerate(
        (b"first-content", b"second-content", b"third-content")
    ):
        d = tmp_path / f"in{idx}"
        d.mkdir()
        f = d / "same.png"
        f.write_bytes(payload)
        outs.append(krea_edit.copy_verified(f, tmp_path / "dest"))
    assert len(set(outs)) == 3
    contents = sorted(p.read_bytes() for p in outs)
    assert contents == sorted([b"first-content", b"second-content", b"third-content"])


def test_batch_stage_refuses_jobs_without_any_persistence_verifier(tmp_path):
    import batch_stage

    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c["worker"] = str(tmp_path / "worker")
    c["root"] = str(tmp_path / "root")
    called = []
    code = batch_stage.run(c, runner=lambda *a: called.append(a))
    assert code == batch_stage.EXIT_FAIL
    assert called == []


def test_batch_stage_empty_run_fails_persistence_and_sets_shutdown_false(tmp_path):
    import batch_stage

    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    worker = tmp_path / "worker"
    root = tmp_path / "root"
    (worker / "state").mkdir(parents=True)
    root.mkdir()
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    (root / "jobs.json").write_text("[]")
    drive = tmp_path / "drive"
    (drive / "Results" / "run1").mkdir(parents=True)
    (root / "Results" / "run1").mkdir(parents=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive))
    code = batch_stage.run(c, runner=lambda *a: "complete")
    assert code == batch_stage.EXIT_FAIL
    sync = json.loads((worker / "state" / "sync.json").read_text())
    assert sync["shutdown_ready"] is False and sync["status"] == "fail"


def test_copy_verified_exclusive_create_blocks_race(tmp_path, monkeypatch):
    src = tmp_path / "src.png"
    src.write_bytes(b"real-content")
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    target = dest_dir / "src.png"
    orig_open = Path.open
    injected = []

    def racing_open(self, mode="r", *args, **kwargs):
        if self == target and mode == "xb" and not injected:
            injected.append(True)
            target.write_bytes(b"concurrent-writer-bytes")
        return orig_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", racing_open)
    with pytest.raises(RuntimeError, match="conflicting bytes"):
        krea_edit.copy_verified(src, dest_dir)
    assert target.read_bytes() == b"concurrent-writer-bytes"


def test_batch_stage_rejects_falsy_verifier_and_empty_drive_root(tmp_path):
    import batch_stage

    def fail_runner(*a):
        raise AssertionError("runner must not be called")

    for extra in ({"drive_root": ""}, {"drive_root": "relative/path"}):
        c = {**launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True), **extra}
        assert batch_stage.run(c, runner=fail_runner) == batch_stage.EXIT_FAIL

    # falsy non-callable sync_verifier must not satisfy pre-gate when results_id/drive_root absent
    c2 = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    assert (
        batch_stage.run(c2, sync_verifier=False, runner=lambda *a: None)
        == batch_stage.EXIT_FAIL
    )


def test_batch_stage_manifest_catches_missing_done_output(tmp_path):
    import batch_stage

    worker = tmp_path / "worker"
    root = tmp_path / "root"
    drive = tmp_path / "drive"
    run_dir = root / "Results" / "run1"
    remote_dir = drive / "Results" / "run1"
    for d in (worker / "state", root, run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive))
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    job = {"source": "s.png", "reference": "r.png", "seed": 1, "authorized": True}
    (root / "jobs.json").write_text(json.dumps([job]))
    c["jobs_path"] = str(root / "jobs.json")
    c["jobs_digest"] = launch.digest(root / "jobs.json")
    c["reviewed"] = True

    def runner(payload, rdir, variant, key):
        (rdir / f"{key}.png").write_bytes(b"output-bytes")
        (remote_dir / f"{key}.png").write_bytes(b"output-bytes")
        return "complete"

    code1 = batch_stage.run(c, runner=runner)
    assert code1 == batch_stage.EXIT_OK, "first run should pass with mirrored output"
    produced = next(iter(run_dir.glob("*.png")))
    produced.unlink()
    (remote_dir / produced.name).unlink()
    code2 = batch_stage.run(c, runner=runner)
    assert code2 == batch_stage.EXIT_FAIL
    sync = json.loads((worker / "state" / "sync.json").read_text())
    assert sync["shutdown_ready"] is False


def test_missing_manifest_with_done_job_fails_closed(tmp_path):
    import batch_stage

    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "ledger.json").write_text(
        json.dumps({"jobs": {"k": {"state": "done", "outputs": {"x.png": "a" * 64}}}})
    )
    with pytest.raises(batch_stage.StageError, match="manifest missing"):
        batch_stage._verify_persistence(
            tmp_path / "run",
            {
                "worker": str(tmp_path),
                "results_id": None,
                "drive_root": str(tmp_path / "drive"),
            },
            {"jobs": {"k": {"state": "done", "outputs": {"x.png": "a" * 64}}}},
            None,
            str(SCRIPTS),
        )


def test_verify_persistence_uses_disk_ledger_even_when_caller_passes_sync_dict(
    tmp_path,
):
    import batch_stage

    state_dir = tmp_path / "worker" / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "ledger.json").write_text(
        json.dumps({"jobs": {"k": {"state": "done", "outputs": {"x.png": "a" * 64}}}})
    )
    with pytest.raises(batch_stage.StageError, match="manifest missing"):
        batch_stage._verify_persistence(
            tmp_path / "run",
            {
                "worker": str(tmp_path / "worker"),
                "results_id": None,
                "drive_root": str(tmp_path / "drive"),
            },
            {"status": "ok", "shutdown_ready": True},
            None,
            str(SCRIPTS),
        )


def test_resume_with_deleted_manifest_stops_before_new_job(tmp_path):
    import batch_stage

    worker = tmp_path / "worker"
    root = tmp_path / "root"
    drive = tmp_path / "drive"
    run_dir = root / "Results" / "run1"
    remote_dir = drive / "Results" / "run1"
    for d in (worker / "state", root, run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive))
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    c["reviewed"] = True
    c["jobs_path"] = str(root / "jobs.json")

    job1 = {"source": "s1.png", "reference": "r1.png", "seed": 1, "authorized": True}
    (root / "jobs.json").write_text(json.dumps([job1]))
    c["jobs_digest"] = launch.digest(root / "jobs.json")
    calls = []

    def runner1(payload, rdir, variant, key):
        calls.append(key)
        (rdir / f"{key}.png").write_bytes(b"one")
        (remote_dir / f"{key}.png").write_bytes(b"one")
        return "complete"

    assert batch_stage.run(c, runner=runner1) == batch_stage.EXIT_OK
    # lose manifest and job1 output on both local and remote, then add job2
    (worker / "state" / "output-manifest.json").unlink()
    for f in run_dir.glob("*.png"):
        f.unlink()
    for f in remote_dir.glob("*.png"):
        f.unlink()
    jobs2 = [
        job1,
        {"source": "s2.png", "reference": "r2.png", "seed": 2, "authorized": True},
    ]
    (root / "jobs.json").write_text(json.dumps(jobs2))
    c["jobs_digest"] = launch.digest(root / "jobs.json")
    code = batch_stage.run(c, runner=runner1)
    assert code == batch_stage.EXIT_FAIL
    assert len(calls) == 1  # job2 never ran


def test_results_id_takes_priority_over_local_stub(tmp_path, monkeypatch):
    import batch_stage

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "f.bin").write_bytes(b"data")
    stub = tmp_path / "stub"
    (stub / "Results" / "run1").mkdir(parents=True)  # stub missing f.bin on purpose
    state_dir = tmp_path / "worker" / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "output-manifest.json").write_text("{}")
    (state_dir / "ledger.json").write_text(json.dumps({"jobs": {}}))
    c = {
        "worker": str(tmp_path / "worker"),
        "results_id": "Folder_123",
        "drive_root": str(stub),
        "run_name": "run1",
    }
    called = []
    fake_cp = type(sys)("colab_persistence")
    fake_cp.verify = lambda r, rid: called.append((r, rid))
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)
    batch_stage._verify_persistence(run_dir, c, {}, None, str(SCRIPTS))
    assert called == [(run_dir, "Folder_123")]


def test_resume_with_replaced_empty_manifest_fails_closed(tmp_path):
    import batch_stage

    worker, root, drive = tmp_path / "w", tmp_path / "r", tmp_path / "d"
    run_dir, remote_dir = root / "Results" / "run1", drive / "Results" / "run1"
    for d in (worker / "state", run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive), reviewed=True)
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    (root / "jobs.json").write_text(
        json.dumps([{"source": "a.png", "seed": 1, "authorized": True}])
    )
    c["jobs_digest"] = launch.digest(root / "jobs.json")
    calls = []

    def runner(payload, rdir, variant, key):
        calls.append(key)
        (rdir / f"{key}.png").write_bytes(b"bytes")
        (remote_dir / f"{key}.png").write_bytes(b"bytes")
        return "complete"

    assert batch_stage.run(c, runner=runner) == batch_stage.EXIT_OK
    (worker / "state" / "output-manifest.json").write_text("{}")
    for f in run_dir.glob("*.png"):
        f.unlink()
    for f in remote_dir.glob("*.png"):
        f.unlink()
    code = batch_stage.run(c, runner=runner)
    assert code == batch_stage.EXIT_FAIL and len(calls) == 1


def test_download_file_does_not_treat_partial_aria2_file_as_cached(tmp_path):
    dest = tmp_path / "model.gguf"
    dest.write_bytes(b"x" * 2_000_000)
    (tmp_path / "model.gguf.aria2").write_bytes(b"ctrl")
    (tmp_path / "model.gguf.partial-url").write_text("https://example.com/m.gguf")
    called = []

    def fake_run(cmd, check=True, **kw):
        called.append(cmd)
        out_name = cmd[cmd.index("-o") + 1]
        (
            tmp_path / (out_name + ".aria2")
        ).unlink()  # aria2 removes control file when done

    out = krea_edit.download_file(
        "https://example.com/m.gguf",
        tmp_path,
        "model.gguf",
        min_bytes=1_000_000,
        run=fake_run,
    )
    assert len(called) == 1 and out == dest  # resumed partial in place


def test_verify_persistence_fails_closed_when_worker_ledger_deleted(tmp_path):
    import batch_stage

    state_dir = tmp_path / "worker" / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "sync.json").write_text(
        json.dumps({"status": "ok", "shutdown_ready": True})
    )
    with pytest.raises(batch_stage.StageError, match="ledger.json missing"):
        batch_stage._verify_persistence(
            tmp_path / "run",
            {
                "worker": str(tmp_path / "worker"),
                "results_id": None,
                "drive_root": str(tmp_path / "drive"),
            },
            {"status": "ok"},
            None,
            str(SCRIPTS),
        )


def test_reused_job_with_no_new_files_resumes_cleanly(tmp_path):
    import batch_stage

    worker, root, drive = tmp_path / "w", tmp_path / "r", tmp_path / "d"
    run_dir, remote_dir = root / "Results" / "run1", drive / "Results" / "run1"
    for d in (worker / "state", run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive), reviewed=True)
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    jobs = [
        {"source": "a.png", "seed": 1, "authorized": True},
        {"source": "b.png", "seed": 1, "authorized": True},
    ]
    (root / "jobs.json").write_text(json.dumps(jobs))
    c["jobs_digest"] = launch.digest(root / "jobs.json")

    def runner(payload, rdir, variant, key):
        shared = run_dir / "shared-result.png"
        if not shared.exists():
            shared.write_bytes(b"same-pixels")
            (remote_dir / "shared-result.png").write_bytes(b"same-pixels")
            return "complete"
        return {"status": "complete", "verified_reuse": ["shared-result.png"]}

    assert batch_stage.run(c, runner=runner) == batch_stage.EXIT_OK
    assert batch_stage.run(c, runner=runner) == batch_stage.EXIT_OK


def test_orphan_sync_without_ledger_blocks_reexecution(tmp_path):
    import batch_stage

    worker, root, drive = tmp_path / "w", tmp_path / "r", tmp_path / "d"
    run_dir, remote_dir = root / "Results" / "run1", drive / "Results" / "run1"
    for d in (worker / "state", run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive), reviewed=True)
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    (root / "jobs.json").write_text(
        json.dumps([{"source": "a.png", "seed": 1, "authorized": True}])
    )
    c["jobs_digest"] = launch.digest(root / "jobs.json")
    calls = []

    def runner(payload, rdir, variant, key):
        calls.append(key)
        (rdir / f"{key}.png").write_bytes(b"data")
        (remote_dir / f"{key}.png").write_bytes(b"data")
        return "complete"

    assert batch_stage.run(c, runner=runner) == batch_stage.EXIT_OK
    # delete ledger, manifest, and outputs, leaving sync.json with shutdown_ready True
    (worker / "state" / "ledger.json").unlink()
    (worker / "state" / "output-manifest.json").unlink()
    for f in run_dir.glob("*.png"):
        f.unlink()
    for f in remote_dir.glob("*.png"):
        f.unlink()
    assert batch_stage.run(c, runner=runner) == batch_stage.EXIT_FAIL
    assert len(calls) == 1


def test_full_snapshot_manifest_catches_missing_result_beside_report(tmp_path):
    import batch_stage

    state_dir = tmp_path / "worker" / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "ledger.json").write_text(
        json.dumps({"jobs": {"k": {"state": "done"}}})
    )
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "result.png").write_bytes(b"png")
    (tmp_path / "run" / "report.json").write_text("{}")
    manifest = {
        "result.png": hashlib.sha256(b"png").hexdigest(),
        "report.json": hashlib.sha256(b"{}").hexdigest(),
    }
    (state_dir / "output-manifest.json").write_text(json.dumps(manifest))
    # delete result.png, report stays -> must fail
    (tmp_path / "run" / "result.png").unlink()
    with pytest.raises(batch_stage.StageError):
        batch_stage._verify_persistence(
            tmp_path / "run",
            {
                "worker": str(tmp_path / "worker"),
                "results_id": None,
                "drive_root": str(tmp_path / "stub"),
            },
            {"jobs": {"k": {"state": "done"}}},
            None,
            str(SCRIPTS),
        )


def test_models_stage_failed_fresh_fetch_preserves_verified_weight(tmp_path):
    import hashlib as hl

    import models_stage

    worker = tmp_path / "worker"
    root = tmp_path / "project"
    state_dir = worker / "state"
    models_root = worker / "ComfyUI" / "models"
    for d in (state_dir, models_root, root):
        d.mkdir(parents=True, exist_ok=True)
    nonce = "boot-nonce-1"
    (state_dir / "env.json").write_text(json.dumps({"status": "ok", "nonce": nonce}))
    data1 = b"existing-verified-weight-bytes"
    row1 = {
        "repo": "owner/repo",
        "revision": "1" * 40,
        "file": "w1.safetensors",
        "target": "checkpoints/w1.safetensors",
        "bytes": len(data1),
        "sha256": hl.sha256(data1).hexdigest(),
    }
    row2 = {
        "repo": "owner/repo",
        "revision": "1" * 40,
        "file": "w2.safetensors",
        "target": "checkpoints/w2.safetensors",
        "bytes": 100,
        "sha256": "b" * 64,
    }
    mbytes = json.dumps([row1, row2]).encode()
    (root / "models.json").write_bytes(mbytes)
    t1 = models_root / row1["target"]
    t1.parent.mkdir(parents=True, exist_ok=True)
    t1.write_bytes(data1)
    cfg = {
        "worker": str(worker),
        "root": str(root),
        "nonce": nonce,
        "manifest_sha256": hl.sha256(mbytes).hexdigest(),
        "scripts_dir": str(SCRIPTS),
    }

    def bad_fetch(row, stage):
        raise RuntimeError("simulated network failure")

    rc = models_stage.run(cfg, secret_getter=lambda: "hf_dummy_token", fetch=bad_fetch)
    assert rc == 20
    assert t1.is_file() and t1.read_bytes() == data1


import hashlib


def test_download_file_same_basename_different_urls_never_collides(tmp_path):
    files = {}

    def fake_aria(cmd, check=True, **kw):
        out_name = cmd[cmd.index("-o") + 1]
        out_dir = cmd[cmd.index("-d") + 1]
        url = cmd[cmd.index("-d") - 1]
        data = f"weights-from-{url}".encode() * 100
        (Path(out_dir) / out_name).write_bytes(data)
        files[url] = data

    p1 = krea_edit.download_file(
        "https://example.com/a/lora.safetensors", tmp_path, min_bytes=100, run=fake_aria
    )
    p2 = krea_edit.download_file(
        "https://example.com/b/lora.safetensors", tmp_path, min_bytes=100, run=fake_aria
    )
    assert p1 != p2
    assert p1.read_bytes() == files["https://example.com/a/lora.safetensors"]
    assert p2.read_bytes() == files["https://example.com/b/lora.safetensors"]
    p1b = krea_edit.download_file(
        "https://example.com/a/lora.safetensors", tmp_path, min_bytes=100, run=fake_aria
    )
    assert p1b == p1 and len(files) == 2


def test_launch_run_jobs_rejects_mismatched_drive_pin(tmp_path, monkeypatch):
    root = tmp_path / "drive-ideogram"
    worker = tmp_path / "worker"
    run = root / "Results" / "run1"
    run.mkdir(parents=True)
    (worker / "state").mkdir(parents=True)
    (run / "run-pins.json").write_text('{"different": true}')
    jobs_file = root / "jobs.json"
    jobs_file.write_text("[]")
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
        results_id="Folder_1",
    )
    c["jobs_digest"] = launch.digest(jobs_file)
    fake_cp = type(sys)("colab_persistence")
    fake_cp.guard = lambda p: None
    fake_cp.verify = lambda *a: None
    fake_cp.has_sync_receipts = lambda *a, **kw: False
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)
    with pytest.raises(RuntimeError, match="Changed jobs or model pins"):
        launch.run_jobs(c)


def test_crash_after_manifest_before_ledger_never_completes_on_missing_output(
    tmp_path, monkeypatch
):
    import batch_stage

    worker, root, drive = tmp_path / "w", tmp_path / "r", tmp_path / "d"
    run_dir, remote_dir = root / "Results" / "run1", drive / "Results" / "run1"
    for d in (worker / "state", run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive), reviewed=True)
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    jobs = [
        {"source": "a.png", "seed": 1, "authorized": True},
        {"source": "b.png", "seed": 2, "authorized": True},
    ]
    (root / "jobs.json").write_text(json.dumps(jobs))
    c["jobs_digest"] = launch.digest(root / "jobs.json")

    orig_write = batch_stage._write_json_atomic
    state = {"crashed": False}

    def flaky_write(path, data):
        jobs_in = (data.get("jobs") or {}).values() if isinstance(data, dict) else []
        done_count = sum(
            1 for v in jobs_in if isinstance(v, dict) and v.get("state") == "done"
        )
        if path.name == "ledger.json" and done_count == 2 and not state["crashed"]:
            state["crashed"] = True
            raise RuntimeError("power loss before ledger write")
        return orig_write(path, data)

    def runner(payload, rdir, variant, key):
        (rdir / f"{key}.png").write_bytes(f"bytes-{key}".encode())
        (remote_dir / f"{key}.png").write_bytes(f"bytes-{key}".encode())
        return "complete"

    monkeypatch.setattr(batch_stage, "_write_json_atomic", flaky_write)
    with pytest.raises(RuntimeError, match="power loss"):
        batch_stage.run(c, runner=runner)
    manifest = json.loads((worker / "state" / "output-manifest.json").read_text())
    assert len(manifest) >= 1
    monkeypatch.setattr(batch_stage, "_write_json_atomic", orig_write)

    for f in run_dir.glob("*.png"):
        f.unlink()
    for f in remote_dir.glob("*.png"):
        f.unlink()
    rc = batch_stage.run(c, runner=runner)
    assert rc != batch_stage.EXIT_OK


def test_fresh_pin_without_ledger_or_outputs_allows_first_attempt(
    tmp_path, monkeypatch
):
    import batch_stage

    root = tmp_path / "drive-ideogram"
    worker = tmp_path / "worker"
    run = root / "Results" / "run1"
    (run / "Raw").mkdir(parents=True)  # Raw dir from launch.start, no output files yet
    (worker / "state").mkdir(parents=True)
    jobs_file = root / "jobs.json"
    jobs_file.write_text("[]")
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
        results_id="Folder_1",
    )
    c["jobs_digest"] = launch.digest(jobs_file)
    frozen_keys = (
        "inventory_sha256",
        "extras_sha256",
        "manifest_sha256",
        "jobs_digest",
        "run_name",
    )
    (run / "run-pins.json").write_text(json.dumps({k: c[k] for k in frozen_keys}))

    fake_cp = type(sys)("colab_persistence")
    fake_cp.guard = lambda p: None
    fake_cp.verify = lambda *a: None
    fake_cp.has_sync_receipts = lambda *a, **kw: False
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)
    monkeypatch.setattr(batch_stage, "run", lambda *a, **kw: 10)
    assert launch.run_jobs(c) == 10  # reached batch_stage without HOLD pin error


def test_tampered_prior_output_during_next_job_fails_and_preserves_manifest_hash(
    tmp_path,
):
    import batch_stage

    worker, root, drive = tmp_path / "w", tmp_path / "r", tmp_path / "d"
    run_dir, remote_dir = root / "Results" / "run1", drive / "Results" / "run1"
    for d in (worker / "state", run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive), reviewed=True)
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    jobs = [
        {"source": "a.png", "seed": 1, "authorized": True},
        {"source": "b.png", "seed": 2, "authorized": True},
    ]
    (root / "jobs.json").write_text(json.dumps(jobs))
    c["jobs_digest"] = launch.digest(root / "jobs.json")
    seen_keys = []

    def runner(payload, rdir, variant, key):
        seen_keys.append(key)
        if len(seen_keys) == 2:
            # job 2 tampers job 1's output and mirrors the tamper to the drive stub
            first = next(p for p in rdir.glob("*.png"))
            first.write_bytes(b"tampered")
            (remote_dir / first.name).write_bytes(b"tampered")
            return "complete"
        (rdir / f"{key}.png").write_bytes(b"original-1")
        (remote_dir / f"{key}.png").write_bytes(b"original-1")
        return "complete"

    rc = batch_stage.run(c, runner=runner)
    assert rc == batch_stage.EXIT_FAIL
    sync = json.loads((worker / "state" / "sync.json").read_text())
    assert sync["shutdown_ready"] is False


def test_fetch_assets_replaces_unknown_legacy_encoder_file(tmp_path):
    old_data = b"OLD-legacy-encoder-bytes" * 100
    enc_dir = tmp_path / "models" / "clip"
    enc_dir.mkdir(parents=True)
    (enc_dir / "qwen3vl_4b_fp8_scaled.safetensors").write_bytes(
        old_data
    )  # no .source-url sidecar

    def fake_aria(cmd, check=True, **kw):
        out_name = cmd[cmd.index("-o") + 1]
        out_dir = cmd[cmd.index("-d") + 1]
        (Path(out_dir) / out_name).write_bytes(b"NEW-downloaded-bytes" * 100000)

    krea_edit.fetch_assets(tmp_path, run=fake_aria)
    expected = tmp_path / "models" / "clip" / "qwen3vl_4b_fp8_scaled.safetensors"
    assert expected.read_bytes() == b"NEW-downloaded-bytes" * 100000
    link = tmp_path / "models" / "text_encoders" / "qwen3vl_4b_fp8_scaled.safetensors"
    assert link.is_symlink() and link.read_bytes() == expected.read_bytes()


def test_undersized_download_rejected_and_legacy_kept(tmp_path):
    enc_dir = tmp_path / "clip"
    enc_dir.mkdir()
    legacy = enc_dir / "qwen3vl_4b_fp8_scaled.safetensors"
    legacy.write_bytes(b"LEGACY-INTACT")

    def tiny_aria(cmd, check=True, **kw):
        out_name = cmd[cmd.index("-o") + 1]
        out_dir = cmd[cmd.index("-d") + 1]
        (Path(out_dir) / out_name).write_bytes(b"abc")  # 3 bytes, below min_bytes

    with pytest.raises(RuntimeError, match="complete target file"):
        krea_edit.download_file(
            krea_edit.TEXT_ENCODER_URL, enc_dir, min_bytes=1_000_000, run=tiny_aria
        )
    assert legacy.read_bytes() == b"LEGACY-INTACT"


def test_backup_path_collision_does_not_overwrite_unrelated_backup(tmp_path):
    enc_dir = tmp_path / "clip"
    enc_dir.mkdir()
    target = enc_dir / "expected.safetensors"
    target.write_bytes(b"legacy-good-bytes")
    fresh = enc_dir / "expected-other.safetensors"
    fresh.write_bytes(b"new-bytes")
    # occupy backup path with corrupt bytes
    bpath = (
        enc_dir
        / f"expected.safetensors.replaced-{hashlib.sha256(b'legacy-good-bytes').hexdigest()[:10]}"
    )
    bpath.write_bytes(b"corrupt-backup")

    out = krea_edit._bind_fixed_name(fresh, "expected.safetensors")
    assert out == target and target.read_bytes() == b"new-bytes"
    assert bpath.read_bytes() == b"corrupt-backup"  # original backup untouched
    # another backup exists with legacy-good-bytes
    backups = list(enc_dir.glob("expected.safetensors.replaced-*"))
    assert any(p.read_bytes() == b"legacy-good-bytes" for p in backups)


def test_launch_run_jobs_with_real_batch_stage_and_plan_files_succeeds(
    tmp_path, monkeypatch
):
    import batch_stage

    root = tmp_path / "drive-ideogram"
    worker = tmp_path / "worker"
    run = root / "Results" / "run1"
    run.mkdir(parents=True)
    (worker / "state").mkdir(parents=True)
    # pre-generation files from launch/folder_batch.plan already present in run dir, no ledger yet
    (run / "plan-abc.json").write_text("[]")
    (run / "held-abc.json").write_text("[]")
    (run / "Analysis").mkdir()
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": None})
        )
    jobs_file = root / "jobs.json"
    jobs_file.write_text(
        json.dumps([{"source": "a.png", "seed": 1, "authorized": True}])
    )
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
        results_id="Folder_1",
    )
    c.update(jobs_digest=launch.digest(jobs_file), variants=["training"], reviewed=True)
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )

    fake_cp = type(sys)("colab_persistence")
    fake_cp.guard = lambda p: None
    fake_cp.verify = lambda r, rid: None
    fake_cp.has_sync_receipts = lambda *a, **kw: False
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)

    orig_runner_hook = batch_stage.run

    def batch_with_local_runner(cfg, **hooks):
        hooks["runner"] = lambda job, folder, variant, key: (
            (run / f"{key}.png").write_bytes(b"job-output"),
            "complete",
        )[1]
        return orig_runner_hook(cfg, **hooks)

    monkeypatch.setattr(batch_stage, "run", batch_with_local_runner)
    # launch.run_jobs calls batch_stage.run imported inside run_jobs -> patch sys.modules attribute works
    rc = launch.run_jobs(c)
    assert rc == batch_stage.EXIT_OK
    sync = json.loads((worker / "state" / "sync.json").read_text())
    assert sync["shutdown_ready"] is True


def test_launch_run_jobs_refuses_prior_drive_receipts_on_fresh_worker(
    tmp_path, monkeypatch
):
    root = tmp_path / "drive-ideogram"
    worker = tmp_path / "worker"
    run = root / "Results" / "run1"
    run.mkdir(parents=True)
    (worker / "state").mkdir(parents=True)  # no ledger.json in fresh worker
    (run / ("sync-" + "a" * 64 + ".json")).write_text('{"status": "ok"}')
    jobs_file = root / "jobs.json"
    jobs_file.write_text("[]")
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
        results_id="Folder_1",
    )
    c["jobs_digest"] = launch.digest(jobs_file)
    fake_cp = type(sys)("colab_persistence")
    fake_cp.guard = lambda p: None
    fake_cp.verify = lambda *a: None
    fake_cp.has_sync_receipts = lambda *a, **kw: False
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)
    with pytest.raises(RuntimeError, match="sync receipts exist on Drive"):
        launch.run_jobs(c)


def test_jewellery_plan_pins_ring_digest_and_process_enforces_it(tmp_path, monkeypatch):
    # 1. process enforces jewellery_sha256 mismatch before running
    root = tmp_path / "assets"
    root.mkdir()
    src = root / "s.png"
    ref = root / "r.png"
    ring = root / "ring.png"
    src.write_bytes(_img_bytes((10, 20, 30)))
    ref.write_bytes(_img_bytes((50, 60, 70)))
    ring.write_bytes(_img_bytes((200, 180, 20)))
    wrong = "0" * 64
    job = {
        "assets": root,
        "comfy": tmp_path / "comfy",
        "authorized": True,
        "seed": 1,
        "jewellery_reference": "ring.png",
        "jewellery_sha256": wrong,
        "all_visible_men_are_adults": True,
    }
    with pytest.raises(ValueError, match="jewellery reference hash mismatch"):
        import character_batch

        character_batch.process("s.png", "r.png", job, tmp_path / "out")

    # 2. folder_batch.plan embeds jewellery_sha256 for ring reference (run offline with fake guard & preexisting scan record)
    mydrive = tmp_path / "MyDrive"
    rroot = mydrive / "Ideogram"
    targets = rroot / "Inputs" / "batch1"
    refs_dir = rroot / "References"
    targets.mkdir(parents=True)
    refs_dir.mkdir()
    (targets / "t.png").write_bytes(_img_bytes((11, 22, 33)))
    rbytes = _img_bytes((201, 181, 21))
    (refs_dir / "char.png").write_bytes(_img_bytes((90, 80, 70)))
    ring_path = refs_dir / "ring.png"
    ring_path.write_bytes(rbytes)
    ring_sha = hashlib.sha256(rbytes).hexdigest()
    # also compute target sha and pre-populate Analysis/<sha>/boxes.json so detect_new is never needed
    t_bytes = (targets / "t.png").read_bytes()
    t_sha = hashlib.sha256(t_bytes).hexdigest()
    c = {
        "approved": True,
        "root": str(rroot),
        "run_name": "run-j",
        "generate": True,
        "ring_sha256": ring_sha,
    }
    run_dir = rroot / "Results" / "run-j"
    analysis = run_dir / "Analysis" / t_sha
    analysis.mkdir(parents=True)
    # mask image file for box
    (analysis / "m0.png").write_bytes(_img_bytes((0, 0, 0)))
    boxes_rec = {
        "source": "t.png",
        "sha256": t_sha,
        "source_size": [16, 16],
        "grid": [16, 16],
        "largest": 0,
        "nearest": {},
        "boxes": [{"id": 0, "mask": "m0.png", "eligible": True}],
        "proposed": 0,
    }
    (analysis / "boxes.json").write_text(json.dumps(boxes_rec))

    fake_cp = type(sys)("colab_persistence")
    fake_cp.guard = lambda p: None
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)
    folder_batch.plan(
        c, "Inputs/batch1", "References", jewellery=True, mode="training", seed=3510
    )
    jobs_path = Path(c["jobs_path"])
    planned = json.loads(jobs_path.read_text())
    jew_jobs = [j for j in planned if j.get("jewellery_reference")]
    assert jew_jobs and all(j["jewellery_sha256"] == ring_sha for j in jew_jobs)
    assert planned and all(
        j.get("selected_mask_sha256")
        == hashlib.sha256((analysis / "m0.png").read_bytes()).hexdigest()
        for j in planned
    )


def test_jpeg_ring_raw_sha256_matches_process_verification(tmp_path):
    import character_batch as cb

    root = tmp_path / "assets"
    root.mkdir()
    src_bytes = _img_bytes((10, 20, 30))
    ref_bytes = _img_bytes((40, 50, 60))
    (root / "s.png").write_bytes(src_bytes)
    (root / "r.png").write_bytes(ref_bytes)
    # ring saved as JPEG
    im = Image.new("RGB", (24, 24), (210, 170, 40))
    jb = io.BytesIO()
    im.save(jb, "JPEG", quality=88)
    jbytes = jb.getvalue()
    (root / "ring.jpg").write_bytes(jbytes)
    raw_sha = hashlib.sha256(jbytes).hexdigest()

    job = {
        "assets": root,
        "comfy": tmp_path / "comfy",
        "authorized": True,
        "seed": 3,
        "jewellery_reference": "ring.jpg",
        "jewellery_sha256": raw_sha,
        "all_visible_men_are_adults": True,
        "single_person": True,
    }
    fake_submit = lambda g, o: [src_bytes]
    (tmp_path / "out").mkdir(exist_ok=True)
    (tmp_path / "comfy" / "input").mkdir(parents=True, exist_ok=True)
    res = cb.process("s.png", "r.png", job, tmp_path / "out", submit=fake_submit)
    assert res in (
        "complete",
        "review",
    )  # did not raise jewellery reference hash mismatch


def test_prepare_job_strips_jewellery_sha256_when_disabled():
    import batch_stage

    payload, _active, _skipped = batch_stage._prepare_job(
        {
            "source": "a.png",
            "jewellery_reference": "r.png",
            "jewellery_sha256": "a" * 64,
            "all_visible_men_are_adults": True,
        },
        set(),  # jewellery not enabled
    )
    assert "jewellery_reference" not in payload and "jewellery_sha256" not in payload


def test_launch_guard_checks_server_side_receipts_via_api(tmp_path, monkeypatch):
    root = tmp_path / "drive-ideogram"
    worker = tmp_path / "worker"
    run = root / "Results" / "run1"
    run.mkdir(parents=True)  # FUSE mount has NO receipt files locally
    (worker / "state").mkdir(parents=True)
    jobs_file = root / "jobs.json"
    jobs_file.write_text("[]")
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
        results_id="Folder_1",
    )
    c["jobs_digest"] = launch.digest(jobs_file)
    fake_cp = type(sys)("colab_persistence")
    fake_cp.guard = lambda p: None
    fake_cp.verify = lambda *a: None
    fake_cp.has_sync_receipts = lambda results_id, run_name: (
        True
    )  # server-side API sees sync-<sha>.json
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)
    with pytest.raises(RuntimeError, match="sync receipts exist on Drive"):
        launch.run_jobs(c)


def test_colab_persistence_has_sync_receipts_with_fake_drive_session():
    import colab_persistence as cp

    class Resp:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    def fake_get(self, url, params=None, timeout=None):
        q = params.get("q", "")
        if q.startswith("'ROOT'"):
            return Resp(
                {
                    "files": [
                        {
                            "id": "RUNID",
                            "name": "run1",
                            "mimeType": "application/vnd.google-apps.folder",
                        }
                    ]
                }
            )
        return Resp(
            {
                "files": [
                    {
                        "id": "F1",
                        "name": "sync-" + "b" * 64 + ".json",
                        "mimeType": "application/json",
                    }
                ]
            }
        )

    sess = type("S", (), {"get": fake_get})()
    assert cp.has_sync_receipts("ROOT", "run1", session=sess) is True
    assert cp.has_sync_receipts("ROOT", "other-run", session=sess) is False


def test_variations_enforces_selected_mask_sha256_for_auto_choice(tmp_path):
    import character_batch as cb

    root = tmp_path / "assets"
    run = tmp_path / "run"
    d = root / "boxes"
    d.mkdir(parents=True)
    run.mkdir()
    src = root / "s.png"
    src.write_bytes(_img_bytes((10, 20, 30)))
    mask_data = _img_bytes((255, 255, 255))  # 16x16 valid PNG bytes
    (d / "m0.png").write_bytes(mask_data)
    rec = {
        "source": "s.png",
        "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "source_size": [16, 16],
        "grid": [16, 16],
        "largest": 0,
        "nearest": {},
        "boxes": [{"id": 0, "mask": "m0.png", "eligible": True}],
    }
    (d / "boxes.json").write_text(json.dumps(rec))
    job = {
        "variation_mode": "training",
        "seed": 1,
        "authorized": True,
        "assets": root,
        "boxes": "boxes/boxes.json",
        "source": "s.png",
        "reference": "s.png",
        "approved_ids": [0],
        "selected_mask_sha256": "0" * 64,
    }
    with (
        patch.object(cb, "process") as proc,
        pytest.raises(ValueError, match="selected mask differs from plan"),
    ):
        cb.variations(job, run)
    proc.assert_not_called()


def test_fresh_worker_detects_local_submission_receipts_in_subfolders(
    tmp_path, monkeypatch
):
    root = tmp_path / "drive-ideogram"
    worker = tmp_path / "worker"
    run = root / "Results" / "run1"
    hex_sub = run / ("c" * 64)
    hex_sub.mkdir(parents=True)
    (hex_sub / "submission-0001.json").write_text("{}")
    (worker / "state").mkdir(parents=True)  # no ledger.json
    jobs_file = root / "jobs.json"
    jobs_file.write_text("[]")
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
        results_id="Folder_1",
    )
    c["jobs_digest"] = launch.digest(jobs_file)
    fake_cp = type(sys)("colab_persistence")
    fake_cp.guard = lambda p: None
    fake_cp.verify = lambda *a: None
    fake_cp.has_sync_receipts = lambda *a: False
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)
    with pytest.raises(RuntimeError, match="sync receipts exist on Drive"):
        launch.run_jobs(c)


def test_has_sync_receipts_finds_api_submission_receipt_in_hex_subfolder():
    import colab_persistence as cp

    hexname = "d" * 64

    class Resp:
        def __init__(self, p):
            self.p = p

        def raise_for_status(self):
            return None

        def json(self):
            return self.p

    def fake_get(self, url, params=None, timeout=None):
        q = params["q"]
        if q.startswith("'ROOT'"):
            return Resp(
                {
                    "files": [
                        {
                            "id": "RUN1",
                            "name": "run1",
                            "mimeType": "application/vnd.google-apps.folder",
                        }
                    ]
                }
            )
        if q.startswith("'RUN1'"):
            return Resp(
                {
                    "files": [
                        {
                            "id": "SUB1",
                            "name": hexname,
                            "mimeType": "application/vnd.google-apps.folder",
                        }
                    ]
                }
            )
        return Resp(
            {
                "files": [
                    {
                        "id": "S1",
                        "name": "submission-0001.json",
                        "mimeType": "application/json",
                    }
                ]
            }
        )

    sess = type("S", (), {"get": fake_get})()
    assert cp.has_sync_receipts("ROOT", "run1", session=sess) is True


def test_variations_rejects_source_and_record_swap_against_plan_target_sha(tmp_path):
    import character_batch as cb

    root = tmp_path / "assets"
    run = tmp_path / "run"
    d = root / "boxes"
    d.mkdir(parents=True)
    run.mkdir()
    orig_src = _img_bytes((1, 2, 3))
    new_src = _img_bytes((200, 100, 50))
    (root / "s.png").write_bytes(new_src)  # replaced target bytes
    mask_data = _img_bytes((255, 255, 255))
    (d / "m0.png").write_bytes(mask_data)
    rec = {
        "source": "s.png",
        "sha256": hashlib.sha256(
            new_src
        ).hexdigest(),  # attacker also updated record hash
        "source_size": [16, 16],
        "grid": [16, 16],
        "largest": 0,
        "nearest": {},
        "boxes": [{"id": 0, "mask": "m0.png", "eligible": True}],
    }
    (d / "boxes.json").write_text(json.dumps(rec))
    job = {
        "variation_mode": "training",
        "seed": 1,
        "authorized": True,
        "assets": root,
        "boxes": "boxes/boxes.json",
        "source": "s.png",
        "reference": "s.png",
        "approved_ids": [0],
        "target_sha256": hashlib.sha256(
            orig_src
        ).hexdigest(),  # approved plan hash unchanged
    }
    with (
        patch.object(cb, "process") as proc,
        pytest.raises(ValueError, match="target differs from plan"),
    ):
        cb.variations(job, run)
    proc.assert_not_called()


def test_final_check_refuses_when_receipts_missing_even_if_worker_flag_true(
    tmp_path, monkeypatch
):
    worker = tmp_path / "worker"
    root = tmp_path / "drive"
    run_dir = root / "Results" / "run1"
    run_dir.mkdir(parents=True)
    (worker / "state").mkdir(parents=True)
    jobs_file = root / "jobs.json"
    jobs_file.write_text("[]")
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
        results_id="Folder_1",
    )
    c["jobs_digest"] = launch.digest(jobs_file)
    (worker / "state" / "sync.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "nonce": c["nonce"],
                "run_name": "run1",
                "shutdown_ready": True,
            }
        )
    )
    (worker / "state" / "ledger.json").write_text('{"jobs": {}}')
    (run_dir / "run-pins.json").write_text(
        json.dumps({"jobs_digest": c["jobs_digest"]})
    )
    monkeypatch.setattr(launch, "check_server", lambda cfg: None)
    with pytest.raises(RuntimeError, match="(?i)receipts missing"):
        launch.final_check(c)


def test_final_check_rejects_stale_or_shutdown_false_receipts(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    root = tmp_path / "drive"
    run_dir = root / "Results" / "run1"
    run_dir.mkdir(parents=True)
    (worker / "state").mkdir(parents=True)
    jobs_file = root / "jobs.json"
    jobs_file.write_text("[]")
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
        results_id="Folder_1",
    )
    c["jobs_digest"] = launch.digest(jobs_file)
    cur_ledger = json.dumps({"jobs": {"k": {"state": "done"}}}).encode()
    cur_sync = json.dumps(
        {
            "status": "ok",
            "nonce": c["nonce"],
            "run_name": "run1",
            "shutdown_ready": True,
        }
    ).encode()
    (worker / "state" / "ledger.json").write_bytes(cur_ledger)
    (worker / "state" / "sync.json").write_bytes(cur_sync)
    (run_dir / "run-pins.json").write_text(
        json.dumps({"jobs_digest": c["jobs_digest"]})
    )
    # write OLD receipts where sync receipt had shutdown_ready False
    old_sync = b'{"status":"ok","shutdown_ready":false}'
    (run_dir / f"ledger-{hashlib.sha256(b'old-ledger').hexdigest()}.json").write_bytes(
        b"old-ledger"
    )
    (run_dir / f"sync-{hashlib.sha256(old_sync).hexdigest()}.json").write_bytes(
        old_sync
    )

    monkeypatch.setattr(launch, "check_server", lambda cfg: None)
    with pytest.raises(
        RuntimeError, match="Current worker ledger/sync receipts missing"
    ):
        launch.final_check(c)


def test_variations_passes_pinned_source_sha_to_each_branch(tmp_path):
    import character_batch as cb

    root = tmp_path / "assets"
    run = tmp_path / "run"
    d = root / "boxes"
    d.mkdir(parents=True)
    run.mkdir()
    src_bytes = _img_bytes((10, 20, 30))
    src = root / "s.png"
    src.write_bytes(src_bytes)
    mask_bytes = _img_bytes((255, 255, 255))
    (d / "m0.png").write_bytes(mask_bytes)
    # two-tone mask so variations loop continues
    im_m = Image.new("L", (16, 16), 0)
    for y in range(16):
        for x in range(8, 16):
            im_m.putpixel((x, y), 255)
    mb = io.BytesIO()
    im_m.save(mb, "PNG")
    (d / "m0.png").write_bytes(mb.getvalue())
    rec = {
        "source": "s.png",
        "sha256": hashlib.sha256(src_bytes).hexdigest(),
        "source_size": [16, 16],
        "grid": [16, 16],
        "largest": 0,
        "nearest": {},
        "boxes": [{"id": 0, "mask": "m0.png", "eligible": True}],
    }
    (d / "boxes.json").write_text(json.dumps(rec))
    job = {
        "variation_mode": "training",
        "seed": 1,
        "authorized": True,
        "assets": root,
        "boxes": "boxes/boxes.json",
        "source": "s.png",
        "reference": "s.png",
        "approved_ids": [0],
        "manual_mask_sha256": hashlib.sha256(mb.getvalue()).hexdigest(),
    }
    calls = []

    def fake_process(source, reference, j, r, submit, override=None, receipt=None):
        calls.append(j.get("expected_source_sha256"))
        if (
            hashlib.sha256((j["assets"] / source).read_bytes()).hexdigest()
            != j["expected_source_sha256"]
        ):
            raise ValueError("source changed during variations")
        if len(calls) == 1:
            src.write_bytes(_img_bytes((99, 99, 99)))
        out_d = r / f"d{len(calls)}"
        out_d.mkdir()
        (out_d / "result.png").write_bytes(src_bytes)
        if receipt is not None:
            receipt["id"] = out_d.name
        return "complete"

    with (
        patch.object(cb, "process", side_effect=fake_process),
        pytest.raises(ValueError, match="source changed during variations"),
    ):
        cb.variations(job, run)
    assert len(calls) == 2 and calls[0] == calls[1]


def test_real_process_rejects_expected_source_sha_mismatch(tmp_path):
    import character_batch as cb

    root = tmp_path / "assets"
    root.mkdir()
    (root / "s.png").write_bytes(_img_bytes((1, 2, 3)))
    job = {
        "assets": root,
        "authorized": True,
        "seed": 1,
        "expected_source_sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="source changed during variations"):
        cb.process("s.png", "s.png", job, tmp_path / "out")


def test_has_sync_receipts_scans_beyond_256_folders():
    import colab_persistence as cp

    names_hex = [f"{i:064x}" for i in range(270)]

    class Resp:
        def __init__(self, p):
            self.p = p

        def raise_for_status(self):
            return None

        def json(self):
            return self.p

    def fake_get(self, url, params=None, timeout=None):
        q = params["q"]
        if q.startswith("'ROOT'"):
            return Resp(
                {
                    "files": [
                        {
                            "id": "RUN1",
                            "name": "run1",
                            "mimeType": "application/vnd.google-apps.folder",
                        }
                    ]
                }
            )
        if q.startswith("'RUN1'"):
            return Resp(
                {
                    "files": [
                        {
                            "id": f"ID{i}",
                            "name": n,
                            "mimeType": "application/vnd.google-apps.folder",
                        }
                        for i, n in enumerate(names_hex)
                    ]
                }
            )
        if q.startswith("'ID269'"):
            return Resp(
                {
                    "files": [
                        {
                            "id": "S1",
                            "name": "submission-0001.json",
                            "mimeType": "application/json",
                        }
                    ]
                }
            )
        return Resp({"files": []})

    sess = type("S", (), {"get": fake_get})()
    assert cp.has_sync_receipts("ROOT", "run1", session=sess) is True


def test_process_reads_source_raw_bytes_only_once(tmp_path, monkeypatch):
    import character_batch as cb

    root = tmp_path / "assets"
    root.mkdir(parents=True)
    src_path = root / "s.png"
    src_bytes = _img_bytes((10, 20, 30))
    src_path.write_bytes(src_bytes)
    (root / "r.png").write_bytes(_img_bytes((40, 50, 60)))
    (tmp_path / "out").mkdir()
    (tmp_path / "comfy" / "input").mkdir(parents=True)
    (tmp_path / "comfy" / "output").mkdir()

    orig_rb = Path.read_bytes
    src_reads = []

    def counting_rb(self):
        if self.resolve() == src_path.resolve():
            src_reads.append(1)
            # on any second read return different bytes
            return orig_rb(self) if len(src_reads) == 1 else _img_bytes((255, 0, 0))
        return orig_rb(self)

    monkeypatch.setattr(Path, "read_bytes", counting_rb)
    job = {
        "assets": root,
        "comfy": tmp_path / "comfy",
        "authorized": True,
        "seed": 1,
        "single_person": True,
        "expected_source_sha256": hashlib.sha256(src_bytes).hexdigest(),
    }
    res = cb.process(
        "s.png", "r.png", job, tmp_path / "out", submit=lambda g, o: [src_bytes]
    )
    assert res in ("complete", "review")
    assert len(src_reads) == 1  # never reopened for rendering after hash check


def test_variations_reads_each_mask_file_once(tmp_path):
    import character_batch as cb

    root = tmp_path / "assets"
    run = tmp_path / "run"
    d = root / "boxes"
    d.mkdir(parents=True)
    run.mkdir()
    src = root / "s.png"
    src_bytes = _img_bytes((10, 20, 30))
    src.write_bytes(src_bytes)
    im_m = Image.new("L", (16, 16), 0)
    for y in range(16):
        for x in range(8, 16):
            im_m.putpixel((x, y), 255)
    mb = io.BytesIO()
    im_m.save(mb, "PNG")
    mbytes = mb.getvalue()
    mpath = d / "m0.png"
    mpath.write_bytes(mbytes)
    rec = {
        "source": "s.png",
        "sha256": hashlib.sha256(src_bytes).hexdigest(),
        "source_size": [16, 16],
        "grid": [16, 16],
        "largest": 0,
        "nearest": {},
        "boxes": [{"id": 0, "mask": "m0.png", "eligible": True}],
    }
    (d / "boxes.json").write_text(json.dumps(rec))
    job = {
        "variation_mode": "training",
        "seed": 1,
        "authorized": True,
        "assets": root,
        "boxes": "boxes/boxes.json",
        "source": "s.png",
        "reference": "s.png",
        "approved_ids": [0],
        "manual_mask_sha256": hashlib.sha256(mbytes).hexdigest(),
    }
    orig_rb = Path.read_bytes
    mreads = []

    def spy_rb(self):
        if self.resolve() == mpath.resolve():
            mreads.append(1)
        return orig_rb(self)

    counter = [0]

    def fake_process(source, reference, j, r, submit, override=None, receipt=None):
        assert override is not None
        counter[0] += 1
        dd = r / f"o{counter[0]}"
        dd.mkdir(exist_ok=True)
        (dd / "result.png").write_bytes(src_bytes)
        if receipt is not None:
            receipt["id"] = dd.name
        return "complete"

    mreads.clear()
    with (
        patch.object(Path, "read_bytes", spy_rb),
        patch.object(cb, "process", side_effect=fake_process),
    ):
        cb.variations(job, run)
    assert len(mreads) == 1


def test_env_stage_retries_cuda_after_hold_without_restaging(tmp_path, monkeypatch):
    import types

    import env_stage

    root = tmp_path / "drive"
    worker = tmp_path / "worker"
    root.mkdir()
    (worker / "state").mkdir(parents=True)
    (root / "Runtime" / "extras").mkdir(parents=True)

    # fake inventory manifest matching staged files
    main_bytes = b"main.py contents"
    inv = {
        "files": [
            {
                "path": "ComfyUI/main.py",
                "size": len(main_bytes),
                "sha256": hashlib.sha256(main_bytes).hexdigest(),
            }
        ]
    }
    inv_bytes = json.dumps(inv).encode()
    (root / "inventory.json").write_bytes(inv_bytes)
    inv_sha = hashlib.sha256(inv_bytes).hexdigest()

    prep_calls = []

    fake_prepare = types.ModuleType("colab_prepare")

    class BundleError(Exception):
        pass

    fake_prepare.BundleError = BundleError

    def fake_prep(bundle, inv_p, dest, external_models=True):
        prep_calls.append(1)
        (dest / "ComfyUI").mkdir(parents=True, exist_ok=True)
        (dest / "ComfyUI" / "main.py").write_bytes(main_bytes)
        (dest / "SHA256SUMS.json").write_bytes(json.dumps(inv).encode())
        return {"copied": ["ComfyUI/main.py"]}

    fake_prepare.prepare = fake_prep
    fake_preflight = types.ModuleType("colab_preflight")
    fake_preflight.verify = lambda e, s: None
    fake_models = types.ModuleType("colab_models")

    def fake_loader(sd, name):
        return {
            "colab_prepare": fake_prepare,
            "colab_preflight": fake_preflight,
            "colab_models": fake_models,
        }[name]

    monkeypatch.setattr(env_stage, "_load_script_module", fake_loader)

    cuda_ok = {"ok": False}

    def cuda_checker(tm):
        if not cuda_ok["ok"]:
            raise RuntimeError("transient CUDA failure")

    fake_torch = types.SimpleNamespace(
        __version__="2.10",
        version=types.SimpleNamespace(cuda="13.0"),
        cuda=types.SimpleNamespace(get_device_name=lambda i: "FakeGPU"),
    )
    cfg = {
        "root": str(root),
        "worker": str(worker),
        "nonce": "nonce-1",
        "inventory_sha256": inv_sha,
        "extras_sha256": "e" * 64,
        "scripts_dir": str(SCRIPTS),
    }
    rc1 = env_stage.run(
        cfg, torch_mod=fake_torch, cuda_checker=cuda_checker, runtime_type="gpu"
    )
    assert rc1 == env_stage.EXIT_HOLD and len(prep_calls) == 1
    cuda_ok["ok"] = True
    rc2 = env_stage.run(
        cfg, torch_mod=fake_torch, cuda_checker=cuda_checker, runtime_type="gpu"
    )
    assert rc2 == env_stage.EXIT_OK and len(prep_calls) == 1  # no second prepare
    st = json.loads((worker / "state" / "env.json").read_text())
    assert st["status"] == "ok" and st["gpu"] == "FakeGPU"


def test_process_rejects_tampered_reference_against_character_sha256(tmp_path):
    import character_batch as cb

    root = tmp_path / "assets"
    root.mkdir()
    src_bytes = _img_bytes((10, 20, 30))
    good_ref = _img_bytes((40, 50, 60))
    bad_ref = _img_bytes((200, 10, 10))
    (root / "s.png").write_bytes(src_bytes)
    (root / "r.png").write_bytes(bad_ref)
    called = []
    job = {
        "assets": root,
        "comfy": tmp_path / "comfy",
        "authorized": True,
        "seed": 1,
        "character_sha256": hashlib.sha256(good_ref).hexdigest(),
    }
    with pytest.raises(ValueError, match="reference changed before render"):
        cb.process(
            "s.png",
            "r.png",
            job,
            tmp_path / "out",
            submit=lambda g, o: called.append(1) or [],
        )
    assert called == []


def test_env_stage_same_nonce_ok_rejects_tampered_staged_file(tmp_path, monkeypatch):
    import types

    import env_stage

    root = tmp_path / "drive"
    worker = tmp_path / "worker"
    root.mkdir()
    (worker / "state").mkdir(parents=True)
    (root / "Runtime" / "extras").mkdir(parents=True)
    main_bytes = b"main.py contents"
    inv = {
        "files": [
            {
                "path": "ComfyUI/main.py",
                "size": len(main_bytes),
                "sha256": hashlib.sha256(main_bytes).hexdigest(),
            }
        ]
    }
    inv_bytes = json.dumps(inv).encode()
    (root / "inventory.json").write_bytes(inv_bytes)
    inv_sha = hashlib.sha256(inv_bytes).hexdigest()

    import types as _t

    fake_prepare = _t.ModuleType("colab_prepare")
    fake_prepare.BundleError = Exception

    def fake_prep(bundle, inv_p, dest, external_models=True):
        (dest / "ComfyUI").mkdir(parents=True, exist_ok=True)
        (dest / "ComfyUI" / "main.py").write_bytes(main_bytes)
        (dest / "SHA256SUMS.json").write_bytes(inv_bytes)
        return {"copied": ["ComfyUI/main.py"]}

    fake_prepare.prepare = fake_prep
    fake_preflight = _t.ModuleType("colab_preflight")
    fake_preflight.verify = lambda e, s: None
    fake_models = _t.ModuleType("colab_models")

    monkeypatch.setattr(
        env_stage,
        "_load_script_module",
        lambda sd, n: {
            "colab_prepare": fake_prepare,
            "colab_preflight": fake_preflight,
            "colab_models": fake_models,
        }[n],
    )
    fake_torch = types.SimpleNamespace(
        __version__="2.10",
        version=types.SimpleNamespace(cuda="13.0"),
        cuda=types.SimpleNamespace(get_device_name=lambda i: "FakeGPU"),
    )
    cfg = {
        "root": str(root),
        "worker": str(worker),
        "nonce": "nonce-1",
        "inventory_sha256": inv_sha,
        "extras_sha256": "e" * 64,
        "scripts_dir": str(SCRIPTS),
    }
    assert (
        env_stage.run(
            cfg, torch_mod=fake_torch, cuda_checker=lambda t: None, runtime_type="gpu"
        )
        == env_stage.EXIT_OK
    )
    # tamper staged file and run again with same nonce
    (worker / "ComfyUI" / "main.py").write_bytes(b"TAMPERED")
    rc = env_stage.run(
        cfg, torch_mod=fake_torch, cuda_checker=lambda t: None, runtime_type="gpu"
    )
    assert rc == env_stage.EXIT_FAIL


def test_two_job_resume_rejects_removed_manifest_entry_and_output(tmp_path):
    import batch_stage

    worker, root, drive = tmp_path / "w", tmp_path / "r", tmp_path / "d"
    run_dir, remote_dir = root / "Results" / "run1", drive / "Results" / "run1"
    for d in (worker / "state", run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive), reviewed=True)
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    jobs = [
        {"source": "a.png", "seed": 1, "authorized": True},
        {"source": "b.png", "seed": 2, "authorized": True},
    ]
    (root / "jobs.json").write_text(json.dumps(jobs))
    c["jobs_digest"] = launch.digest(root / "jobs.json")

    def runner(payload, rdir, variant, key):
        (rdir / f"{key}.png").write_bytes(f"data-{key}".encode())
        (remote_dir / f"{key}.png").write_bytes(f"data-{key}".encode())
        return "complete"

    assert batch_stage.run(c, runner=runner) == batch_stage.EXIT_OK
    # remove second job's file locally+remotely and remove its manifest entry
    manifest = json.loads((worker / "state" / "output-manifest.json").read_text())
    ledger = json.loads((worker / "state" / "ledger.json").read_text())
    done_entries = [v for v in ledger["jobs"].values() if v.get("state") == "done"]
    target_rel = done_entries[-1]["output_files"][0]
    del manifest[target_rel]
    (worker / "state" / "output-manifest.json").write_text(json.dumps(manifest))
    (run_dir / target_rel).unlink()
    (remote_dir / target_rel).unlink()
    assert batch_stage.run(c, runner=runner) == batch_stage.EXIT_FAIL


def test_all_jobs_skipped_never_returns_ok_or_shutdown_ready(tmp_path):
    import batch_stage

    worker, root, drive = tmp_path / "w2", tmp_path / "r2", tmp_path / "d2"
    for d in (worker / "state", root, drive):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(
        worker=str(worker),
        root=str(root),
        drive_root=str(drive),
        variants=[],
        reviewed=True,
    )  # no enabled variants -> job skipped
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    (root / "jobs.json").write_text(
        json.dumps(
            [
                {
                    "source": "a.png",
                    "variation_mode": "training",
                    "seed": 1,
                    "authorized": True,
                }
            ]
        )
    )
    rc1 = batch_stage.run(c, runner=lambda *a: "complete")
    rc2 = batch_stage.run(c, runner=lambda *a: "complete")
    assert rc1 != batch_stage.EXIT_OK and rc2 != batch_stage.EXIT_OK
    sync = json.loads((worker / "state" / "sync.json").read_text())
    assert sync["shutdown_ready"] is False


def test_fetch_assets_relative_workspace_symlink_valid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def fake_aria(cmd, check=True, **kw):
        out_name = cmd[cmd.index("-o") + 1]
        out_dir = cmd[cmd.index("-d") + 1]
        (Path(out_dir) / out_name).write_bytes(b"z" * 2_000_000)

    krea_edit.fetch_assets("relws", run=fake_aria)
    link = (
        tmp_path
        / "relws"
        / "models"
        / "text_encoders"
        / "qwen3vl_4b_fp8_scaled.safetensors"
    )
    assert link.is_symlink() and link.exists()
    assert (
        link.read_bytes()
        == (
            tmp_path / "relws" / "models" / "clip" / "qwen3vl_4b_fp8_scaled.safetensors"
        ).read_bytes()
    )


def test_prior_done_jobs_in_ledger_do_not_make_skipped_run_exit_ok(tmp_path):
    import batch_stage

    worker, root, drive = tmp_path / "w", tmp_path / "r", tmp_path / "d"
    run_dir, remote_dir = root / "Results" / "run1", drive / "Results" / "run1"
    for d in (worker / "state", run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(
        worker=str(worker),
        root=str(root),
        drive_root=str(drive),
        reviewed=True,
        variants=["training"],
    )
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    (root / "jobs.json").write_text(
        json.dumps(
            [
                {
                    "source": "a.png",
                    "variation_mode": "training",
                    "seed": 1,
                    "authorized": True,
                }
            ]
        )
    )

    def runner(payload, rdir, variant, key):
        (rdir / f"{key}.png").write_bytes(b"ok")
        (remote_dir / f"{key}.png").write_bytes(b"ok")
        return "complete"

    assert batch_stage.run(c, runner=runner) == batch_stage.EXIT_OK
    # disable training and resume -> no job executed in current invocation, must NOT report EXIT_OK/shutdown_ready
    c2 = {**c, "variants": []}
    rc2 = batch_stage.run(c2, runner=runner)
    assert rc2 != batch_stage.EXIT_OK
    sync = json.loads((worker / "state" / "sync.json").read_text())
    assert sync["shutdown_ready"] is False


def test_flat_stub_layout_receives_receipts_without_creating_nested_dir(
    tmp_path, monkeypatch
):
    import batch_stage

    root = tmp_path / "drive-ideogram"
    worker = tmp_path / "worker"
    stub_base = tmp_path / "stub-drive"
    flat_stub = stub_base / "run1"  # flat layout (not Results/run1)
    run_dir = root / "Results" / "run1"
    for d in (worker / "state", run_dir, flat_stub):
        d.mkdir(parents=True, exist_ok=True)
    jobs_file = root / "jobs.json"
    jobs_file.write_text(
        json.dumps([{"source": "a.png", "seed": 1, "authorized": True}])
    )
    c = launch.config(
        HEX_A, HEX_B, HEX_C, "run1", approved=True, root=str(root), worker=str(worker)
    )
    c.update(
        jobs_digest=launch.digest(jobs_file),
        variants=["training"],
        reviewed=True,
        drive_root=str(stub_base),
    )
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )

    fake_cp = type(sys)("colab_persistence")
    fake_cp.guard = lambda p: None
    fake_cp.verify = lambda *a: None
    fake_cp.has_sync_receipts = lambda *a: False
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)

    orig_run = batch_stage.run

    def wrapped(cfg, **hooks):
        hooks["runner"] = lambda job, folder, variant, key: (
            (run_dir / f"{key}.png").write_bytes(b"pixels"),
            (flat_stub / f"{key}.png").write_bytes(b"pixels"),
            "complete",
        )[2]
        return orig_run(cfg, **hooks)

    monkeypatch.setattr(batch_stage, "run", wrapped)

    rc = launch.run_jobs(c)
    assert rc == batch_stage.EXIT_OK
    assert not (stub_base / "Results").exists()  # no bogus nested dir created
    assert list(flat_stub.glob("ledger-*.json")) and list(flat_stub.glob("sync-*.json"))


def test_partial_download_retries_same_filename_and_aria2_state(tmp_path):
    calls = []
    filenames_used = []

    def flaky_aria(cmd, check=True, **kw):
        out_name = cmd[cmd.index("-o") + 1]
        out_dir = cmd[cmd.index("-d") + 1]
        filenames_used.append(out_name)
        calls.append(1)
        if len(calls) == 1:
            (Path(out_dir) / out_name).write_bytes(b"p" * 500_000)  # partial data
            (Path(out_dir) / (out_name + ".aria2")).write_bytes(b"ctrl")
            raise RuntimeError("interrupted connection")
        # resume succeeds: write full data and remove aria2 control
        (Path(out_dir) / out_name).write_bytes(b"f" * 2_000_000)
        ctl = Path(out_dir) / (out_name + ".aria2")
        if ctl.exists():
            ctl.unlink()

    with pytest.raises(RuntimeError, match="interrupted"):
        krea_edit.download_file(
            "https://example.com/weights.bin", tmp_path, min_bytes=100, run=flaky_aria
        )
    out = krea_edit.download_file(
        "https://example.com/weights.bin", tmp_path, min_bytes=100, run=flaky_aria
    )
    assert out == tmp_path / "weights.bin"
    assert filenames_used == [
        "weights.bin",
        "weights.bin",
    ]  # resumed same partial, no second filename


def test_stub_layout_consistent_when_nested_is_regular_file():
    # unit check of layout predicate via _verify_local_drive_stub on flat dir when nested path is a regular file
    import tempfile

    import batch_stage

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        drive = d / "drive"
        run_local = d / "local"
        flat = drive / "run1"
        run_local.mkdir()
        flat.mkdir(parents=True)
        (drive / "Results").mkdir()
        (drive / "Results" / "run1").write_bytes(b"regular-file-not-dir")
        (run_local / "a.bin").write_bytes(b"bytes")
        (flat / "a.bin").write_bytes(b"bytes")
        # must not raise because flat layout matches
        batch_stage._verify_local_drive_stub(run_local, drive, "run1")


def test_preallocated_failed_download_never_passes_cache(tmp_path):
    big = tmp_path / "m.bin"
    big.write_bytes(b"x" * 3_000_000)  # large preallocated file, no .aria2
    runs = []

    def fake_run(cmd, check=True, **kw):
        runs.append(1)
        out_name = cmd[cmd.index("-o") + 1]
        out_dir = cmd[cmd.index("-d") + 1]
        (Path(out_dir) / out_name).write_bytes(b"f" * 3_000_000)

    out = krea_edit.download_file(
        "https://example.com/m.bin", tmp_path, min_bytes=1_000_000, run=fake_run
    )
    assert len(runs) == 1  # downloader invoked, not served from cache
    assert (target := Path(out)).is_file() and (
        target.with_name(target.name + ".source-url")
    ).is_file()


def test_partial_of_url_a_not_resumed_for_url_b(tmp_path):
    part = tmp_path / "lora.safetensors"
    part.write_bytes(b"a" * 1_500_000)
    (tmp_path / "lora.safetensors.aria2").write_bytes(b"ctrl")
    (tmp_path / "lora.safetensors.partial-url").write_text(
        "https://example.com/A/lora.safetensors"
    )
    seen = []

    def fake_aria(cmd, check=True, **kw):
        seen.append((cmd[cmd.index("-o") + 1], cmd[cmd.index("-d") - 1]))
        out_name = cmd[cmd.index("-o") + 1]
        (tmp_path / out_name).write_bytes(b"b" * 2_000_000)
        ctl = tmp_path / (out_name + ".aria2")
        if ctl.exists():
            ctl.unlink()

    out = krea_edit.download_file(
        "https://example.com/B/lora.safetensors",
        tmp_path,
        min_bytes=1_000_000,
        run=fake_aria,
    )
    assert out != part  # different target file
    assert part.read_bytes() == b"a" * 1_500_000  # A partial untouched
    assert seen[0][1] == "https://example.com/B/lora.safetensors"


def test_fallback_candidate_loop_skips_foreign_partial_on_hashed_name(tmp_path):
    # place a foreign partial exactly at the URL-hash fallback name
    clean = "https://example.com/lo/lora.safetensors"
    tag = hashlib.sha256(clean.encode()).hexdigest()[:10]
    (tmp_path / "lora.safetensors").write_bytes(
        b"x" * 1_500_000
    )  # occupied by original URL
    (tmp_path / "lora.safetensors.partial-url").write_text(
        "https://other.com/orig/lora.safetensors"
    )
    foreign = tmp_path / f"lora-{tag}.safetensors"
    foreign.write_bytes(b"y" * 1_500_000)
    (tmp_path / f"lora-{tag}.safetensors.aria2").write_bytes(b"ctrl")
    (tmp_path / f"lora-{tag}.safetensors.partial-url").write_text(
        "https://third.com/lo/lora.safetensors"
    )

    def fake_aria(cmd, check=True, **kw):
        out_name = cmd[cmd.index("-o") + 1]
        (tmp_path / out_name).write_bytes(b"z" * 2_000_000)
        ctl = tmp_path / (out_name + ".aria2")
        if ctl.exists():
            ctl.unlink()

    out = krea_edit.download_file(clean, tmp_path, min_bytes=1_000_000, run=fake_aria)
    assert out != foreign
    assert foreign.read_bytes() == b"y" * 1_500_000  # foreign partial untouched
    assert (
        tmp_path / f"lora-{tag}.safetensors.partial-url"
    ).read_text() == "https://third.com/lo/lora.safetensors"


def test_runner_returning_complete_without_outputs_never_done_or_ok(tmp_path):
    import batch_stage

    worker, root, drive = tmp_path / "w", tmp_path / "r", tmp_path / "d"
    run_dir, remote_dir = root / "Results" / "run1", drive / "Results" / "run1"
    for d in (worker / "state", run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    (run_dir / "run-pins.json").write_bytes(
        b'{"jobs_digest": "x"}'
    )  # non-job file present only
    (remote_dir / "run-pins.json").write_bytes(b'{"jobs_digest": "x"}')
    c = launch.config(HEX_A, HEX_B, HEX_C, "run1", approved=True)
    c.update(worker=str(worker), root=str(root), drive_root=str(drive), reviewed=True)
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": c["nonce"]})
        )
    (root / "jobs.json").write_text(
        json.dumps([{"source": "a.png", "seed": 1, "authorized": True}])
    )
    rc = batch_stage.run(c, runner=lambda *a: "complete")
    assert rc != batch_stage.EXIT_OK
    sync = json.loads((worker / "state" / "sync.json").read_text())
    assert sync["shutdown_ready"] is False
    ledger = json.loads((worker / "state" / "ledger.json").read_text())
    assert all(v.get("state") != "done" for v in ledger["jobs"].values())


def test_stub_only_prior_receipt_blocks_fresh_worker(tmp_path, monkeypatch):
    root = tmp_path / "drive-ideogram"
    worker = tmp_path / "worker"
    run = root / "Results" / "run1"
    stub_run = tmp_path / "stub" / "Results" / "run1"
    run.mkdir(parents=True)
    stub_run.mkdir(parents=True)
    (stub_run / ("sync-" + "d" * 64 + ".json")).write_text(
        "{}"
    )  # receipt ONLY in local stub
    (worker / "state").mkdir(parents=True)
    jobs_file = root / "jobs.json"
    jobs_file.write_text("[]")
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
    )
    c["jobs_digest"] = launch.digest(jobs_file)
    c["drive_root"] = str(tmp_path / "stub")
    fake_cp = type(sys)("colab_persistence")
    fake_cp.guard = lambda p: None
    fake_cp.verify = lambda *a: None
    fake_cp.has_sync_receipts = lambda *a: False
    monkeypatch.setitem(sys.modules, "colab_persistence", fake_cp)
    with pytest.raises(RuntimeError, match="sync receipts exist"):
        launch.run_jobs(c)


def test_final_check_rejects_jobs_digest_changed_after_materialize(
    tmp_path, monkeypatch
):
    worker = tmp_path / "worker"
    root = tmp_path / "drive"
    run_dir = root / "Results" / "run1"
    run_dir.mkdir(parents=True)
    (worker / "state").mkdir(parents=True)
    jobs_file = root / "jobs.json"
    jobs_file.write_text('[{"new": 1}]')
    c = launch.config(
        HEX_A,
        HEX_B,
        HEX_C,
        "run1",
        approved=True,
        root=str(root),
        worker=str(worker),
        results_id="Folder_1",
    )
    c["jobs_digest"] = launch.digest(jobs_file)  # materialize updated c["jobs_digest"]
    (worker / "state" / "sync.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "nonce": c["nonce"],
                "run_name": "run1",
                "shutdown_ready": True,
            }
        )
    )
    run_dir.joinpath("run-pins.json").write_text(
        json.dumps({"jobs_digest": "0" * 64})
    )  # batch pinned OLD jobs_digest
    monkeypatch.setattr(launch, "check_server", lambda cfg: None)
    with pytest.raises(RuntimeError, match="jobs_digest does not match"):
        launch.final_check(c)
