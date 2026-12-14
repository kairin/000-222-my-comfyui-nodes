"""Offline safety tests for the redacted Spark stage-timing collector."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "encoder_timing.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "encoder_timing_under_test", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


timing = _load_module()


class TestEncoderTiming(unittest.TestCase):
    def test_known_durations_units_and_cache_label(self) -> None:
        result = timing.summarize(
            {
                "host": "spark-gb10",
                "cache_state": "warm",
                "events": [
                    {"stage": "queue", "start_ns": 10, "end_ns": 30},
                    {"stage": "encode", "start_ns": 30, "end_ns": 130},
                    {"stage": "serialization", "start_ns": 130, "end_ns": 150},
                ],
            }
        )
        self.assertEqual(result["units"], "ns")
        self.assertEqual(result["cache_state"], "warm")
        self.assertEqual(result["stages"]["queue"], 20)
        self.assertEqual(result["stages"]["encode"], 100)
        self.assertEqual(result["wall_ns"], 140)

    def test_missing_stage_is_unknown_never_zero(self) -> None:
        result = timing.summarize(
            {
                "host": "spark",
                "cache_state": "cold",
                "events": [{"stage": "encode", "start_ns": 2, "end_ns": 7}],
            }
        )
        self.assertEqual(result["stages"]["encode"], 5)
        self.assertIsNone(result["stages"]["transfer"])
        self.assertNotIn("transfer", result["observed_stages"])

    def test_overlapping_spans_do_not_inflate_wall_time(self) -> None:
        result = timing.summarize(
            {
                "host": "spark",
                "cache_state": "unknown",
                "events": [
                    {"stage": "encode", "start_ns": 100, "end_ns": 400},
                    {"stage": "serialization", "start_ns": 200, "end_ns": 500},
                ],
            }
        )
        self.assertEqual(result["stages"]["encode"], 300)
        self.assertEqual(result["stages"]["serialization"], 300)
        self.assertEqual(result["wall_ns"], 400)

    def test_rejects_clock_order_and_sensitive_payloads(self) -> None:
        bad_records = (
            {
                "host": "spark",
                "cache_state": "warm",
                "events": [{"stage": "encode", "start_ns": 5, "end_ns": 4}],
            },
            {
                "host": "spark",
                "cache_state": "warm",
                "events": [],
                "prompt": "do not log me",
            },
        )
        for record in bad_records:
            with (
                self.subTest(record=record),
                self.assertRaises(timing.TimingValidationError),
            ):
                timing.summarize(record)

    def test_cli_emits_redacted_json(self) -> None:
        record = {"host": "spark", "cache_state": "warm", "events": []}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "timing.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                result = timing.main([str(path)])
        self.assertEqual(result, 0)
        self.assertNotIn("prompt", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
