import unittest

from PIL import Image

from scripts.subject_depth import graph, select


class Selection(unittest.TestCase):
    def setUp(self):
        self.a = Image.new("L", (100, 60))
        self.a.paste(255, (2, 2, 48, 58))
        self.b = Image.new("L", (100, 60))
        self.b.paste(255, (56, 3, 88, 50))

    def test_branches(self):
        for key in ["apple-h", "apple-l", "v2", "nested", "mono"]:
            self.assertEqual(
                graph("source.png", key)["9"]["class_type"], "PreviewImage"
            )

    def test_cases(self):
        self.assertIsNone(select([], [])[0])
        self.assertEqual(select([self.a], [])[0], 0)
        masks = [self.a, self.b]
        self.assertEqual(select(masks, [self.a, self.a])[0], 0)
        self.assertIsNone(select(masks, [self.a, self.b])[0])
        self.assertIsNone(select(masks, [self.b])[0])
        self.assertIsNone(select(masks, [])[0])

    def test_explicit_focal_defaults(self):
        for backend in ("apple-h", "apple-l"):
            opts = graph("test.png", backend)["3"]["inputs"]
            self.assertEqual((opts["focal_length_mm"], opts["focal_length_px"]), (0, 0))

    def test_detection_cap_requires_review(self):
        self.assertEqual(
            select([self.a] * 16, [self.a]), (None, "candidate cap reached")
        )
