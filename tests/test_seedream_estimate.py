import unittest

from custom_nodes.spark_reference_sheet.estimate import payload, price


class EstimateTests(unittest.TestCase):
    def test_only_placeholders(self):
        self.assertIsInstance(payload("2K", 1)["image"], str)
        refs = payload("1536x1536", 10)["image"]
        self.assertEqual(len(set(refs)), 10)
        self.assertTrue(all(i.startswith("https://example.invalid/") for i in refs))

    def test_reject_invalid_input(self):
        for size, count in [("2K", 0), ("2K", 11), ("2K", True), ("4K", 1),
                            ("9000x9000", 1), ("100x10000", 2), ("example.org", 3)]:
            with self.assertRaises(ValueError):
                payload(size, count)

    def test_no_unknown_as_free(self):
        sample = dict(currency="USD", source="estimated", min_amount="0.043", max_amount="0.043")
        self.assertEqual(price(sample)["low"], 0.043)
        for key, value in [("currency", "EUR"), ("source", "unknown"), ("min_amount", "nan"),
                           ("max_amount", "inf"), ("max_amount", "0.01")]:
            with self.assertRaises(ValueError):
                price({**sample, key: value})
