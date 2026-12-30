"""Unit tests for merged character_batch review gates and submission ledger (offline, CPU only)."""

import hashlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import character_batch as batch


def _png(color=(10, 20, 30), size=(32, 32), mode="RGB"):
    im = Image.new(mode, size, color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def review_job(tmp_path):
    root = tmp_path / "assets"
    run = tmp_path / "run"
    masks = root / "Review" / "Target-0001"
    masks.mkdir(parents=True)
    run.mkdir()
    src = root / "source.png"
    ref = root / "ref.png"
    src.write_bytes(_png((10, 20, 30)))
    ref.write_bytes(_png((200, 100, 50)))
    im_mask = Image.new("L", (32, 32), 0)
    for y in range(32):
        for x in range(16, 32):
            im_mask.putpixel((x, y), 255)
    import io as _io

    _buf = _io.BytesIO()
    im_mask.save(_buf, "PNG")
    mask_data = _buf.getvalue()
    (masks / "m0.png").write_bytes(mask_data)
    record = {
        "source": "source.png",
        "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "source_size": [32, 32],
        "grid": [32, 32],
        "largest": 0,
        "nearest": {},
        "boxes": [{"id": 0, "mask": "m0.png", "eligible": True}],
    }
    (masks / "boxes.json").write_text(json.dumps(record))
    job = {
        "variation_mode": "training",
        "seed": 7,
        "authorized": True,
        "assets": root,
        "boxes": "Review/Target-0001/boxes.json",
        "source": "source.png",
        "reference": "ref.png",
        "approved_ids": [0],
        "comfy": tmp_path / "comfy",
    }
    return job, run, masks, mask_data, ref.read_bytes()


def _fake_process_ok(source, reference, job, run, submit, override=None, receipt=None):
    dest = run / f"job-{job['seed']}-{len(list(run.iterdir()))}"
    dest.mkdir()
    (dest / "result.png").write_bytes(_png((50, 60, 70)))
    if receipt is not None:
        receipt["id"] = dest.name
    return "complete"


def test_manual_mask_sha256_selects_target_across_branches_and_writes_report_file(
    review_job,
):
    job, run, _masks, mask_data, _ = review_job
    receipt_path = run / "receipts" / "one.json"
    receipt_path.parent.mkdir()
    job["manual_mask_sha256"] = hashlib.sha256(mask_data).hexdigest()
    job["report_file"] = receipt_path
    with patch.object(batch, "process", side_effect=_fake_process_ok):
        assert batch.variations(job, run) == "complete"
    data = json.loads(receipt_path.read_text())
    assert [r["branch"] for r in data["branches"]] == list(batch.BRANCHES)
    assert all(r["candidate"] == 0 for r in data["branches"])


def test_manual_mask_sha256_rejects_changed_mask_before_running(review_job):
    job, run, _, _, _ = review_job
    job["manual_mask_sha256"] = "0" * 64
    with (
        patch.object(batch, "process") as proc,
        pytest.raises(ValueError, match="reviewed mask differs"),
    ):
        batch.variations(job, run)
    proc.assert_not_called()


def test_report_file_conflict_stops(review_job):
    job, run, _, _, _ = review_job
    receipt_path = run / "existing.json"
    receipt_path.write_bytes(b'{"other": true}')
    job["report_file"] = receipt_path
    with (
        patch.object(batch, "process", side_effect=_fake_process_ok),
        pytest.raises(ValueError, match="changed receipt"),
    ):
        batch.variations(job, run)


def test_queue_default_on_accepted_optional(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "r.png").write_bytes(b"image-bytes")

    class FakeResp:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self.payload).encode()

    def fake_urlopen(req, timeout=30):
        url = req.full_url if hasattr(req, "full_url") else req
        if url.endswith("/prompt"):
            return FakeResp({"prompt_id": "p123"})
        return FakeResp(
            {
                "p123": {
                    "status": {"status_str": "success"},
                    "outputs": {
                        "72": {
                            "images": [
                                {"filename": "r.png", "subfolder": "", "type": "output"}
                            ]
                        }
                    },
                }
            }
        )

    graph = {"72": {"class_type": "SaveImage", "inputs": {}}}
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert batch.queue(graph, out) == [b"image-bytes"]
        accepted = []
        assert batch.queue(graph, out, on_accepted=accepted.append) == [b"image-bytes"]
        assert accepted == ["p123"]


def _make_batch_stage_fixture(base_dir: Path, jobs: list[dict]):
    import batch_stage

    worker = base_dir / "worker"
    root = base_dir / "root"
    drive = base_dir / "drive"
    run_dir = root / "Results" / "run1"
    remote_dir = drive / "Results" / "run1"
    for d in (worker / "state", root, run_dir, remote_dir):
        d.mkdir(parents=True, exist_ok=True)
    nonce = "nonce-1"
    for name in ("env.json", "models.json"):
        (worker / "state" / name).write_text(
            json.dumps({"status": "ok", "nonce": nonce}), encoding="utf-8"
        )
    jobs_path = root / "jobs.json"
    jobs_path.write_text(json.dumps(jobs), encoding="utf-8")
    config = {
        "root": str(root),
        "worker": str(worker),
        "drive_root": str(drive),
        "nonce": nonce,
        "inventory_sha256": "a" * 64,
        "extras_sha256": "b" * 64,
        "manifest_sha256": "c" * 64,
        "results_id": None,
        "run_name": "run1",
        "approved": True,
        "reviewed": True,
        "jobs_path": str(jobs_path),
    }
    return batch_stage, config, worker, run_dir, remote_dir


def test_batch_stage_holds_job_without_new_output_files(tmp_path):
    job1 = {"source": "a.png", "reference": "r.png", "seed": 1, "authorized": True}
    job2 = {"source": "b.png", "reference": "r.png", "seed": 2, "authorized": True}
    batch_stage, config, worker, _run_dir, remote_dir = _make_batch_stage_fixture(
        tmp_path, [job1, job2]
    )

    def runner(payload, rdir, _variant, _key):
        if payload["source"] == "a.png":
            (rdir / "job1.png").write_bytes(b"job1-artifact")
            (remote_dir / "job1.png").write_bytes(b"job1-artifact")
        return "complete"

    rc = batch_stage.run(config, runner=runner)
    assert rc == batch_stage.EXIT_HOLD

    ledger = json.loads((worker / "state" / "ledger.json").read_text(encoding="utf-8"))
    k1 = batch_stage._compute_job_key(job1, None)
    k2 = batch_stage._compute_job_key(job2, None)
    assert ledger["jobs"][k1]["state"] == "done"
    assert ledger["jobs"][k1]["output_files"] == ["job1.png"]
    assert ledger["jobs"][k2]["state"] == "held"
    assert ledger["jobs"][k2]["reason"] == "output_manifest_failed"
    assert "output_files" not in ledger["jobs"][k2]


def test_batch_stage_verified_reuse_requires_matching_manifest_sha256(tmp_path):
    job1 = {"source": "a.png", "reference": "r.png", "seed": 1, "authorized": True}
    job2 = {"source": "b.png", "reference": "r.png", "seed": 2, "authorized": True}

    batch_stage, cfg_ok, worker_ok, _run_ok, remote_ok = _make_batch_stage_fixture(
        tmp_path / "ok", [job1, job2]
    )

    def runner_ok(payload, rdir, _variant, _key):
        if payload["source"] == "a.png":
            (rdir / "shared.png").write_bytes(b"shared-artifact")
            (remote_ok / "shared.png").write_bytes(b"shared-artifact")
            return "complete"
        return {"status": "complete", "verified_reuse": ["shared.png"]}

    assert batch_stage.run(cfg_ok, runner=runner_ok) == batch_stage.EXIT_OK
    ledger_ok = json.loads(
        (worker_ok / "state" / "ledger.json").read_text(encoding="utf-8")
    )
    k1 = batch_stage._compute_job_key(job1, None)
    k2 = batch_stage._compute_job_key(job2, None)
    assert ledger_ok["jobs"][k1]["state"] == "done"
    assert ledger_ok["jobs"][k1]["output_files"] == ["shared.png"]
    assert ledger_ok["jobs"][k2]["state"] == "done"
    assert ledger_ok["jobs"][k2]["output_files"] == ["shared.png"]

    _, cfg_missing, worker_missing, _run_missing, remote_missing = (
        _make_batch_stage_fixture(tmp_path / "missing", [job1, job2])
    )

    def runner_missing(payload, rdir, _variant, _key):
        if payload["source"] == "a.png":
            (rdir / "shared.png").write_bytes(b"shared-artifact")
            (remote_missing / "shared.png").write_bytes(b"shared-artifact")
            return "complete"
        return {"status": "complete", "verified_reuse": ["missing.png"]}

    assert batch_stage.run(cfg_missing, runner=runner_missing) == batch_stage.EXIT_HOLD
    ledger_missing = json.loads(
        (worker_missing / "state" / "ledger.json").read_text(encoding="utf-8")
    )
    assert ledger_missing["jobs"][k1]["state"] == "done"
    assert ledger_missing["jobs"][k2]["state"] == "held"
    assert ledger_missing["jobs"][k2]["reason"] == "output_manifest_failed"
    assert "output_files" not in ledger_missing["jobs"][k2]

    _, cfg_tampered, worker_tampered, _run_tampered, remote_tampered = (
        _make_batch_stage_fixture(tmp_path / "tampered", [job1, job2])
    )

    def runner_tampered(payload, rdir, _variant, _key):
        if payload["source"] == "a.png":
            (rdir / "shared.png").write_bytes(b"shared-artifact")
            (remote_tampered / "shared.png").write_bytes(b"shared-artifact")
            return "complete"
        (rdir / "shared.png").write_bytes(b"tampered-artifact")
        return {"status": "complete", "verified_reuse": ["shared.png"]}

    assert (
        batch_stage.run(cfg_tampered, runner=runner_tampered) == batch_stage.EXIT_FAIL
    )
    ledger_tampered = json.loads(
        (worker_tampered / "state" / "ledger.json").read_text(encoding="utf-8")
    )
    assert ledger_tampered["jobs"][k2]["state"] == "held"
    assert ledger_tampered["jobs"][k2]["reason"] == "output_manifest_failed"
    assert "output_files" not in ledger_tampered["jobs"][k2]


def test_batch_stage_rejects_preexisting_untracked_file_attribution(tmp_path):
    job = {"source": "a.png", "reference": "r.png", "seed": 1, "authorized": True}
    batch_stage, config, worker, run_dir, _remote_dir = _make_batch_stage_fixture(
        tmp_path, [job]
    )
    (run_dir / "preexisting.png").write_bytes(b"unrelated-file")

    rc = batch_stage.run(config, runner=lambda *_args: "complete")
    assert rc == batch_stage.EXIT_HOLD

    ledger = json.loads((worker / "state" / "ledger.json").read_text(encoding="utf-8"))
    k = batch_stage._compute_job_key(job, None)
    assert ledger["jobs"][k]["state"] == "held"
    assert ledger["jobs"][k]["reason"] == "output_manifest_failed"
    assert "output_files" not in ledger["jobs"][k]

    manifest_path = worker / "state" / "output-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert "preexisting.png" not in manifest


@pytest.mark.parametrize("fail_mode", ["exception", "incomplete"])
def test_batch_stage_does_not_attribute_failed_job_leftover_to_next_job(
    tmp_path, fail_mode
):
    job1 = {"source": "a.png", "reference": "r.png", "seed": 1, "authorized": True}
    job2 = {"source": "b.png", "reference": "r.png", "seed": 2, "authorized": True}
    batch_stage, config, worker, _run_dir, _remote_dir = _make_batch_stage_fixture(
        tmp_path / fail_mode, [job1, job2]
    )

    def runner(payload, rdir, _variant, _key):
        if payload["source"] == "a.png":
            (rdir / "partial.png").write_bytes(b"partial-output")
            if fail_mode == "exception":
                raise RuntimeError("runner crashed mid-write")
            return "incomplete"
        return "complete"

    rc = batch_stage.run(config, runner=runner)
    assert rc == batch_stage.EXIT_HOLD

    ledger = json.loads((worker / "state" / "ledger.json").read_text(encoding="utf-8"))
    k1 = batch_stage._compute_job_key(job1, None)
    k2 = batch_stage._compute_job_key(job2, None)
    assert ledger["jobs"][k1]["state"] == "held"
    assert ledger["jobs"][k1]["reason"] == (
        "runner_exception" if fail_mode == "exception" else "runner_incomplete"
    )
    assert ledger["jobs"][k2]["state"] == "held"
    assert ledger["jobs"][k2]["reason"] == "output_manifest_failed"
    assert "output_files" not in ledger["jobs"][k2]

    manifest_path = worker / "state" / "output-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert "partial.png" not in manifest
