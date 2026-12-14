"""Offline checks for the quickstart Parts 3–7 rehearsal."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.auto_remove_replace import rehearse


class RehearsalTests(unittest.TestCase):
    def test_complete_public_rehearsal_without_network(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch(
                "socket.socket.connect", side_effect=AssertionError("network access")
            ),
        ):
            root = Path(temp)
            rehearse.prepare(root)
            paths = sorted((root / "api").glob("*.json"))
            self.assertEqual(len(paths), 48)
            rows = (root / "window.md").read_text().splitlines()
            commands = [line for line in rows if "--dry-run" in line]
            self.assertEqual(len(commands), 48)
            self.assertFalse(any("--live" in line for line in commands))
            self.assertEqual(
                [line.split()[1] for line in commands],
                [
                    "image-b",
                    "image-c",
                    "image-r",
                    "probe-2a",
                    "probe-2b",
                    "probe-3",
                    *(f"P{i}-{j}" for i in range(1, 5) for j in range(1, 6)),
                    "S1-1",
                    "S1-2",
                    "S1-3",
                    "S2",
                    "S3",
                    "S4",
                    "S5",
                    "S6",
                    "G1-1",
                    "G1-2",
                    "G1-3",
                    *(f"C{i}" for i in range(1, 8)),
                    *(f"A{i}" for i in range(1, 5)),
                ],
            )
            for path in paths:
                nodes = json.loads(path.read_text())
                values = {
                    n["_meta"]["title"]: n["inputs"]
                    for n in nodes.values()
                    if "_meta" in n
                }
                case = path.stem
                if case.startswith(("S", "A", "G", "C")) or case == "probe-3":
                    self.assertEqual(values["Prefix: edited"]["value"], rehearse.PREFIX)
                    self.assertEqual(
                        values["Prefix: not edited"]["value"],
                        rehearse.PREFIX + "_NOT_EDITED",
                    )
                if case.startswith("A"):
                    self.assertEqual(values[rehearse.REMOVE]["value"], "")
                    self.assertEqual(values[rehearse.REPLACE]["value"], "")
                    self.assertEqual(
                        values[rehearse.PAINT]["value"], case in {"A3", "A4"}
                    )
                if case == "S3":
                    self.assertNotIn("MEASURE phrase 1", values)
                if case in {"C1", "C2", "C3", "C4"}:
                    lines = values[rehearse.REMOVE]["value"].splitlines()
                    self.assertEqual(len(lines), 6)
                    self.assertEqual(
                        lines[0],
                        {
                            "C1": "pair of sunglasses",
                            "C2": "pairs of sunglasses",
                            "C3": "green glass bottle",
                            "C4": "green glass bottles",
                        }[case],
                    )
                    self.assertIn("MEASURE phrase 6", values)
                if case.startswith("G"):
                    self.assertEqual(
                        values["Fast fill targets"]["on_true"], "sunglasses"
                    )
            with self.assertRaises(FileExistsError):
                rehearse.prepare(root)

    def test_unknown_input_rejected(self):
        with self.assertRaisesRegex(ValueError, "input"):
            rehearse.override(
                {"1": {"_meta": {"title": "Photo"}, "inputs": {"image": "a"}}},
                {"Photo.typo": "b"},
            )
