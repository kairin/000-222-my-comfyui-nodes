import unittest

from custom_nodes.spark_reference_sheet import ReferenceSheet, directions, plan


class ReferenceTests(unittest.TestCase):
    def test_repeat_character(self):
        inputs = {f"image_{i}": [i] for i in range(1, 11)}
        inputs.update({f"role_{i}": "Character identity" for i in range(1, 11)})
        refs = plan(inputs)
        self.assertEqual(len(refs), 10)
        self.assertEqual(directions(refs, range(10), "").count("Character identity"), 10)

    def test_sparse_slots(self):
        refs = plan(dict(image_1=[1], role_1="Skip", image_8=[8], role_8="Custom"))
        self.assertIn("R1C1 (slot 8)", directions(refs, ["R1C1"], "slot 8 as prop"))
        with self.assertRaises(ValueError):
            directions(refs, ["R1C1"], "")

    def test_invalid(self):
        for inputs in ({}, {"image_1": [1, 2]}, {"image_3": [3], "role_3": "Skip"}):
            with self.assertRaises(ValueError):
                plan(inputs)

    def test_lazy_inputs(self):
        check = ReferenceSheet().check_lazy_status
        self.assertEqual(check(image_1=None, image_2=None, role_1="Skip"), ["image_2"])
        self.assertEqual(check(folder_b=None, image_1=None), ["folder_b"])
        self.assertEqual(check(folder_b={"files": ["one"]}, image_1=None), [])

    def test_distinct_people(self):
        refs = [(i, "Character identity", None) for i in (1, 3, 9)]
        labels = ["A01", "A03", "A09"]
        prompt = directions(refs, labels, "", "1,3;9")
        self.assertIn("Character 1: use A01, A03", prompt)
        self.assertIn("Character 2: use A09", prompt)
        for bad in ("1,1", "1;2", "1;"):
            with self.assertRaises(ValueError):
                directions(refs, labels, "", bad)

    def test_replacement(self):
        from custom_nodes.spark_reference_sheet import replacement_target, replace_prompt

        refs = [(2, "Character identity", None), (7, "Base image", None)]
        self.assertEqual(replacement_target(refs, "1,2,300,400", ""), (1, 2, 300, 400))
        prompt = replace_prompt(refs, ["source", "base"], "", "target")
        self.assertIn("base photograph at base", prompt)
        self.assertIn("person inside target", prompt)
        self.assertIn("identity shown in source", prompt)
        for invalid in ("0 0 1000 999", "0 1 2", "90 0 80 10"):
            with self.assertRaises(ValueError):
                replacement_target(refs, invalid, "")
        with self.assertRaises(ValueError):
            replacement_target(refs[:1], "", "")
