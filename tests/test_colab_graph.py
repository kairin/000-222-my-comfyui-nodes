import unittest

from scripts.character_graph import build


class TestCharacterGraph(unittest.TestCase):
    def test_explicit_source_reference_mask_and_save_output(self):
        graph = build(
            "source.png",
            "character.png",
            "edit-mask.png",
            "replace with the chosen character",
            42,
            "Character/Edit",
        )
        self.assertEqual(
            graph["72"],
            {
                "class_type": "SaveImage",
                "inputs": {"images": ["16", 0], "filename_prefix": "Character/Edit"},
            },
        )
        self.assertEqual(graph["8"]["class_type"], "ReferenceMultiLatent")
        self.assertEqual(graph["8"]["inputs"]["images.image0"], ["4", 0])
        self.assertEqual(graph["8"]["inputs"]["images.image1"], ["5", 0])
        self.assertEqual(graph["8"]["inputs"]["resolution"], "keep resolution")
        self.assertEqual(
            graph["6"]["inputs"], {"image": "edit-mask.png", "channel": "red"}
        )

    def test_composite_keeps_source_resolution_outside_mask(self):
        graph = build(
            "source.png", "character.png", "mask.png", "a character", 1, "out"
        )
        composite = graph["16"]
        self.assertEqual(composite["class_type"], "ImageCompositeMasked")
        self.assertEqual(composite["inputs"]["destination"], ["4", 0])
        self.assertEqual(composite["inputs"]["source"], ["15", 0])
        self.assertEqual(composite["inputs"]["mask"], ["6", 0])
        self.assertTrue(composite["inputs"]["resize_source"])
        self.assertEqual(graph["11"]["inputs"]["width"], ["10", 0])
        self.assertEqual(graph["11"]["inputs"]["height"], ["10", 1])

    def test_rejects_paths_empty_caption_and_invalid_seed(self):
        with self.assertRaises(ValueError):
            build("../source.png", "reference.png", "mask.png", "x", 1, "out")
        with self.assertRaises(ValueError):
            build("source.png", "reference.png", "mask.png", " ", 1, "out")
        with self.assertRaises(ValueError):
            build("source.png", "reference.png", "mask.png", "x", -1, "out")
