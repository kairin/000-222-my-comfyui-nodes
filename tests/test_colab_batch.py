import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import character_batch as batch


def square(x=None):
    im = Image.new("RGB", (64, 64))
    if x is not None:
        im.putpixel((x, 1), (255, 255, 255))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


class TestBatch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.run_dir = root / "results"
        self.run_dir.mkdir()
        (root / "input").mkdir()
        (root / "a.png").write_bytes(square())
        (root / "b.png").write_bytes(square(4))
        self.job = {
            "assets": root,
            "comfy": root,
            "authorized": True,
            "single_person": True,
        }
        self.calls = []

    def test_receipts_precede_polling_and_survive_interruption(self):
        output = self.job["comfy"] / "output"
        output.mkdir()
        (output / "mask.png").write_bytes(square(1))
        calls = []

        def fake_response(request, timeout):
            endpoint = request.full_url.split("8188/")[1]
            calls.append(endpoint)
            folder = next(self.run_dir.iterdir())
            if endpoint == "prompt":
                return io.BytesIO(
                    json.dumps({"prompt_id": f"p{calls.count('prompt')}"}).encode()
                )
            index = calls.count("prompt")
            self.assertEqual(endpoint, f"history/p{index}")
            self.assertEqual(
                json.loads((folder / f"submission-{index:04d}.json").read_bytes()),
                {"job_id": folder.name, "prompt_id": f"p{index}", "submission": index},
            )
            if index == 2:
                raise TimeoutError
            image = {"type": "output", "subfolder": "", "filename": "mask.png"}
            entry = {
                "status": {"status_str": "success"},
                "outputs": {"72": {"images": [image]}},
            }
            return io.BytesIO(json.dumps({"p1": entry}).encode())

        with patch.object(batch.urllib.request, "urlopen", side_effect=fake_response):
            with self.assertRaises(TimeoutError):
                batch.process("a.png", "b.png", self.job, self.run_dir)
            self.assertEqual(
                batch.process("a.png", "b.png", self.job, self.run_dir), "held"
            )
        self.assertEqual(calls, ["prompt", "history/p1", "prompt", "history/p2"])
        receipts = sorted(self.run_dir.glob("*/submission-*.json"))
        self.assertEqual(
            [json.loads(p.read_bytes())["prompt_id"] for p in receipts], ["p1", "p2"]
        )
        self.assertFalse(list(self.run_dir.glob("*/done")))

    def test_receipt_collision_stops_before_polling(self):
        def collide(request, timeout):
            self.assertEqual(request.get_method(), "POST")
            folder = next(self.run_dir.iterdir())
            (folder / "submission-0001.json").write_bytes(b"prior")
            return io.BytesIO(b'{"prompt_id":"accepted"}')

        with patch.object(batch.urllib.request, "urlopen", side_effect=collide) as call:
            with self.assertRaises(FileExistsError):
                batch.process("a.png", "b.png", self.job, self.run_dir)
            self.assertEqual(
                batch.process("a.png", "b.png", self.job, self.run_dir), "held"
            )
            call.assert_called_once()
        self.assertEqual(
            next(self.run_dir.glob("*/submission-0001.json")).read_bytes(), b"prior"
        )

    def test_invalid_acknowledgement_stays_held_without_receipt(self):
        with patch.object(
            batch.urllib.request,
            "urlopen",
            return_value=io.BytesIO(b'{"prompt_id":""}'),
        ) as call:
            with self.assertRaises(ValueError):
                batch.process("a.png", "b.png", self.job, self.run_dir)
            self.assertEqual(
                batch.process("a.png", "b.png", self.job, self.run_dir), "held"
            )
            call.assert_called_once()
        self.assertFalse(list(self.run_dir.glob("*/submission-*.json")))

    def test_lost_acknowledgement_stays_held_without_receipt(self):
        with patch.object(
            batch.urllib.request, "urlopen", side_effect=TimeoutError
        ) as call:
            with self.assertRaises(TimeoutError):
                batch.process("a.png", "b.png", self.job, self.run_dir)
            self.assertEqual(
                batch.process("a.png", "b.png", self.job, self.run_dir), "held"
            )
            call.assert_called_once()
        self.assertFalse(list(self.run_dir.glob("*/submission-*.json")))

    def go(self, *answers):
        def submit(graph, output):
            self.calls.append(graph)
            answer = answers[len(self.calls) - 1]
            if answer is None:
                raise TimeoutError
            return answer

        return batch.process("a.png", "b.png", self.job, self.run_dir, submit)

    def test_complete_once(self):
        self.assertEqual(self.go([square(1)], [square(1)]), "complete")
        self.assertEqual(self.go(), "complete")
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(self.calls[0]["40"]["inputs"]["individual_masks"])
        self.assertEqual(self.calls[0]["38"]["inputs"]["text"], "person:16")

    def test_renaming_does_not_replay(self):
        self.assertEqual(self.go([square(1)], [square(1)]), "complete")
        (self.job["assets"] / "a.png").rename(self.job["assets"] / "renamed.png")
        self.assertEqual(
            batch.process(
                "renamed.png",
                "b.png",
                self.job,
                self.run_dir,
                lambda *_: self.fail("duplicate"),
            ),
            "complete",
        )

    def test_multiple(self):
        self.assertEqual(self.go([square(1), square(2)]), "review")

    def test_no_detection(self):
        self.assertEqual(self.go([]), "review")

    def test_spill(self):
        self.assertEqual(self.go([square(1)], [square(3)]), "review")

    def test_lost(self):
        with self.assertRaises(TimeoutError):
            self.go(None)
        self.assertEqual(self.go(), "held")

    def test_explicit_mask(self):
        self.job["mask"] = "b.png"
        self.assertEqual(self.go([square(4)]), "complete")

    def test_unauthorized(self):
        self.job["authorized"] = False
        with self.assertRaises(ValueError):
            self.go()
        self.assertFalse(self.calls)

    def jewellery(self, extra=()):
        self.job.update(
            mask="b.png", jewellery_reference="b.png", all_visible_men_are_adults=True
        )

        def fixture(points):
            im = Image.new("RGB", (64, 64))
            for pt in points:
                im.putpixel(pt, (255, 255, 255))
            buf = io.BytesIO()
            im.save(buf, "PNG")
            return buf.getvalue()

        body = fixture([(x, y) for x in range(5, 55) for y in range(5, 19)])
        anchors = [fixture([pt]) for pt in ((15, 15), (35, 15))]
        piece = [(15, y) for y in range(15, 28)] + [(14, 24), (16, 24)]
        final = fixture([(4, 1), *piece, *[(x + 20, y) for x, y in piece], *extra])
        return (
            [square(4)],
            [body],
            anchors,
            [fixture([*piece, (50, 50)])],
            [fixture(piece)],
            [final],
        )

    def test_pair_and_replay(self):
        self.assertEqual(self.go(*self.jewellery()), "complete")
        folder = next(self.run_dir.iterdir())
        self.assertTrue((folder / "jewellery-0-mask.png").exists())
        self.assertEqual((folder / "result.png").read_bytes(), self.jewellery()[-1][0])
        self.assertEqual(self.go(), "complete")
        self.assertEqual(len(self.calls), 6)
        self.assertIn("jewellery", self.calls[3]["5"]["inputs"]["image"])

    def test_unpaired(self):
        base, people, anchors, *_ = self.jewellery()
        self.assertEqual(self.go(base, people, anchors[:1]), "review")

    def test_overlap(self):
        _, people, anchors, *_ = self.jewellery()
        self.assertEqual(batch.placement_masks(people * 2, anchors * 2, (64, 64)), [])

    def test_leak(self):
        self.assertEqual(self.go(*self.jewellery([(60, 60)])), "review")
        self.assertFalse(list(self.run_dir.glob("*/done")))

    def test_missing_confirmation(self):
        self.job.update(jewellery_reference="b.png")
        with self.assertRaises(ValueError):
            self.go()
        self.assertFalse(self.calls)

    def test_no_gold(self):
        self.assertEqual(self.go(*self.jewellery()[:4], []), "review")

    def test_wrong_copy(self):
        self.assertEqual(self.go(*self.jewellery()[:-1], [square(4)]), "review")

    def test_template_rgb_and_right_side(self):
        _, _, _, _, masks, _ = self.jewellery()
        im = Image.open(io.BytesIO(masks[0])).convert("L")
        self.assertEqual(Image.open(io.BytesIO(batch.mask_png(im))).mode, "RGB")
        chosen = batch.choose_template(masks, [(0, 15), (15, 15)], (64, 64))
        self.assertIsNone(chosen)
        shifted = Image.new("L", im.size)
        shifted.paste(im, (20, 0))
        right = batch.choose_template(
            [batch.mask_png(shifted)], [(15, 15), (35, 15)], (64, 64)
        )
        self.assertEqual(right[3], 1)
        self.assertEqual(right[5], [(14, 15), (34, 15)])

    def variant_job(self, mode):
        import hashlib
        import json

        root = self.job["assets"]
        record = {
            "source": "a.png",
            "sha256": hashlib.sha256(square()).hexdigest(),
            "source_size": [64, 64],
            "grid": [64, 64],
            "largest": 1,
            "nearest": {b: [1] for b in batch.BRANCHES[:-1]},
            "boxes": [{"id": 1, "eligible": True, "mask": "b.png"}],
        }
        (root / "boxes.json").write_text(json.dumps(record))
        return dict(
            self.job,
            variation_mode=mode,
            boxes="boxes.json",
            source="a.png",
            reference="b.png",
            approved_ids=[1],
        )

    def test_training_replay(self):
        import json

        job = self.variant_job("training")

        def submit(graph, _):
            self.calls.append(graph["13"]["inputs"]["noise_seed"])
            return [square(4)]

        for _ in range(2):
            self.assertEqual(batch.variations(job, self.run_dir, submit), "complete")
        self.assertEqual(self.calls, list(range(6)))
        rows = json.loads(next(self.run_dir.glob("variants-*.json")).read_text())[
            "branches"
        ]
        self.assertEqual([r["duplicate_of"] for r in rows], [None] + ["apple-h"] * 5)

    def test_comparison_shares_render(self):
        def submit(graph, _):
            self.calls.append(graph)
            return [square(4)]

        job = self.variant_job("comparison")
        self.assertEqual(batch.variations(job, self.run_dir, submit), "complete")
        self.assertEqual(len(self.calls), 1)
        job["approved_ids"] = []
        self.assertEqual(batch.variations(job, self.run_dir, submit), "review")
        self.assertEqual(len(self.calls), 1)

    def test_boolean_seeds_and_subject_ids_are_rejected(self):
        self.job["seed"] = True
        with self.assertRaises(ValueError):
            self.go()
        job = self.variant_job("training")
        with self.assertRaises(ValueError):
            batch.variations(
                job, self.run_dir, lambda *_: self.fail("unexpected submission")
            )
        job.update(seed=0, approved_ids=[True])
        with self.assertRaises(ValueError):
            batch.variations(
                job, self.run_dir, lambda *_: self.fail("unexpected submission")
            )

    def test_source_mismatch(self):
        job = self.variant_job("training")
        (job["assets"] / "a.png").write_bytes(square(2))
        with self.assertRaises(ValueError):
            batch.variations(job, self.run_dir)

    def test_queue_discovers_krea_edit_save_image_node_29(self):
        import krea_edit

        graph = krea_edit.build_graph(seed=11)
        self.assertEqual(graph["72"]["class_type"], "LoadImage")
        self.assertEqual(graph["29"]["class_type"], "SaveImage")

        output = self.job["comfy"] / "output"
        output.mkdir()
        expected = square(5)
        (output / "krea-edit.png").write_bytes(expected)

        def fake_response(request, timeout):
            endpoint = request.full_url.split("8188/")[1]
            if endpoint == "prompt":
                return io.BytesIO(json.dumps({"prompt_id": "pkrea"}).encode())
            self.assertEqual(endpoint, "history/pkrea")
            entry = {
                "status": {"status_str": "success"},
                "outputs": {
                    "29": {
                        "images": [
                            {
                                "type": "output",
                                "subfolder": "",
                                "filename": "krea-edit.png",
                            }
                        ]
                    }
                },
            }
            return io.BytesIO(json.dumps({"pkrea": entry}).encode())

        with patch.object(batch.urllib.request, "urlopen", side_effect=fake_response):
            self.assertEqual(batch.queue(graph, output), [expected])
            self.assertEqual(
                batch.queue(
                    {"72": {"class_type": "LoadImage"}}, output, output_node="29"
                ),
                [expected],
            )
            with self.assertRaisesRegex(
                ValueError, "graph has no SaveImage output node"
            ):
                batch.queue({"72": {"class_type": "LoadImage"}}, output)
            with self.assertRaises(KeyError):
                batch.queue(graph, output, output_node="99")
