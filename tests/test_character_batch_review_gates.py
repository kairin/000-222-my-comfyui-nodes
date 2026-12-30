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

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert batch.queue({"1": {}}, out) == [b"image-bytes"]
        accepted = []
        assert batch.queue({"1": {}}, out, on_accepted=accepted.append) == [
            b"image-bytes"
        ]
        assert accepted == ["p123"]
