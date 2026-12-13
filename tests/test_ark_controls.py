"""Check outgoing fields without credentials or provider calls."""

import unittest
from unittest.mock import patch


class ArkControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from custom_nodes import spark_ark_image
        cls.ark = spark_ark_image

    def test_presets_and_seed(self):
        node = self.ark.ArkImageGenerate()
        with patch.object(self.ark, "read_api_key", return_value="offline"), patch.object(
            self.ark, "generate_image", side_effect=lambda body, key: body
        ):
            for preset in self.ark.PRESETS:
                for forward in (False, True):
                    with self.subTest(preset=preset, forward=forward):
                        body = node.generate(
                            "mock", "test", "1K", "auto", False, seed=51,
                            size_preset=preset, width=1408, height=1696, send_seed=forward,
                        )
                        if preset == "Custom":
                            expected = "1408x1696"
                        elif preset.endswith("Auto"):
                            expected = preset.split()[0].strip("()")
                        else:
                            expected = preset.split()[1]
                        self.assertEqual(body["size"], expected)
                        self.assertEqual(body.get("seed"), 51 if forward else None)

    def test_linked_size_and_invalid_custom(self):
        self.assertEqual(self.ark.resolve_size("1056x1056", "Linked size", 0, 0), "1056x1056")
        with self.assertRaises(ValueError):
            self.ark.resolve_size("1K", "Custom", 512, 512)
