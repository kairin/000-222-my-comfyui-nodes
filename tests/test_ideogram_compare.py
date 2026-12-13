"""Offline unit tests and negative controls for scripts/compare_ideogram.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMPARE_PATH = ROOT / "scripts" / "compare_ideogram.py"


def _load_compare_module():
    spec = importlib.util.spec_from_file_location(
        "compare_ideogram_under_test", COMPARE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compare_ideogram = _load_compare_module()


def _make_reference(num_tokens: int = 4, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Distinct scales and patterns per tap and token so shifts/permutations are obvious.
    base = rng.normal(loc=0.0, scale=1.0, size=(1, 13, num_tokens, 4096)).astype(
        np.float32
    )
    tap_offsets = np.arange(1, 14, dtype=np.float32)[None, :, None, None] * 0.25
    tok_offsets = (
        np.arange(1, num_tokens + 1, dtype=np.float32)[None, None, :, None] * 0.1
    )
    return (base + tap_offsets + tok_offsets).astype(np.float32)


def _interleave(ref: np.ndarray) -> np.ndarray:
    num_tokens = ref.shape[2]
    return ref.transpose(0, 2, 3, 1).reshape(1, num_tokens, 13 * 4096).copy()


def _run_cli(
    tmp: Path,
    cand: np.ndarray,
    ref: np.ndarray,
    extra_args: list[str] | None = None,
    cand_tokens: np.ndarray | None = None,
    ref_tokens: np.ndarray | None = None,
) -> tuple[int, str, str]:
    cand_path = tmp / "cand.npy"
    ref_path = tmp / "ref.npy"
    np.save(cand_path, cand)
    np.save(ref_path, ref)

    args = [str(cand_path), str(ref_path)]
    if cand_tokens is not None and ref_tokens is not None:
        ct_path = tmp / "cand_tok.npy"
        rt_path = tmp / "ref_tok.npy"
        np.save(ct_path, cand_tokens)
        np.save(rt_path, ref_tokens)
        args.extend(
            ["--candidate-tokens", str(ct_path), "--reference-tokens", str(rt_path)]
        )
    if extra_args:
        args.extend(extra_args)

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with (
        contextlib.redirect_stdout(stdout_buf),
        contextlib.redirect_stderr(stderr_buf),
    ):
        rc = compare_ideogram.main(args)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestCompareIdeogram(unittest.TestCase):
    def test_profiles_pass_and_fail_behavior(self) -> None:
        ref = _make_reference(num_tokens=4)
        cand_exact = _interleave(ref)

        # Exact match passes strict and same-weights.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc, out, _ = _run_cli(tmp, cand_exact, ref, ["--profile", "strict"])
            self.assertEqual(rc, 0)
            self.assertIn("PASS", out)
            self.assertIn("profile=strict", out)

            rc_st_json, out_st_json, _ = _run_cli(
                tmp, cand_exact, ref, ["--profile", "strict", "--json"]
            )
            self.assertEqual(rc_st_json, 0)
            self.assertFalse(json.loads(out_st_json)["provisional_thresholds"])

            rc_sw_json, out_sw_json, _ = _run_cli(
                tmp, cand_exact, ref, ["--profile", "same-weights", "--json"]
            )
            self.assertEqual(rc_sw_json, 0)
            self.assertFalse(json.loads(out_sw_json)["provisional_thresholds"])

        # 0.0025 max_abs perturbation passes same-weights (atol=5e-3) but fails strict (atol=1e-4).
        cand_f16_kv = cand_exact.copy()
        cand_f16_kv[0, 0, 0] += 0.0025
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc_sw, _, _ = _run_cli(tmp, cand_f16_kv, ref, ["--profile", "same-weights"])
            self.assertEqual(rc_sw, 0)
            rc_st, _, _ = _run_cli(tmp, cand_f16_kv, ref, ["--profile", "strict"])
            self.assertEqual(rc_st, 1)

        # Real-weights passes when max_abs > 5e-3 (e.g. 0.1) as long as min_cosine >= 0.98 and rel_l2 <= 0.25.
        cand_real = (cand_exact * 1.05 + 0.08).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rc_sw_fail, _, _ = _run_cli(
                tmp, cand_real, ref, ["--profile", "same-weights"]
            )
            self.assertEqual(rc_sw_fail, 1)

            rc_rw_txt, out_txt, _ = _run_cli(
                tmp, cand_real, ref, ["--profile", "real-weights"]
            )
            self.assertEqual(rc_rw_txt, 0)
            self.assertIn("provisional", out_txt)
            self.assertIn("paired Ideogram 4.6 image check", out_txt)

            rc_rw_json, out_json, _ = _run_cli(
                tmp, cand_real, ref, ["--profile", "real-weights", "--json"]
            )
            self.assertEqual(rc_rw_json, 0)
            payload = json.loads(out_json)
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["profile"], "real-weights")
            self.assertTrue(payload["provisional_thresholds"])
            self.assertFalse(payload["tolerances"]["allclose_enabled"])
            self.assertIsNone(payload["tolerances"]["atol"])
            self.assertIn("provisional", payload["note"])
            self.assertIn("paired Ideogram 4.6 image check", payload["note"])

            # Explicit --atol override re-enables allclose in real-weights mode.
            rc_override, _, _ = _run_cli(
                tmp, cand_real, ref, ["--profile", "real-weights", "--atol", "1e-4"]
            )
            self.assertEqual(rc_override, 1)

    def test_negative_control_1_concatenated_layout(self) -> None:
        ref = _make_reference(num_tokens=4)
        # Tap-major reshape instead of interleaved h * 13 + tap.
        cand_concat = ref.reshape(1, 4, 13 * 4096).copy()

        for profile in ("same-weights", "real-weights"):
            with tempfile.TemporaryDirectory() as td:
                rc, out, _ = _run_cli(
                    Path(td), cand_concat, ref, ["--profile", profile, "--json"]
                )
                self.assertEqual(rc, 1, msg=f"Expected FAIL for {profile}")
                payload = json.loads(out)
                self.assertFalse(payload["passed"])
                self.assertIsNotNone(payload["layout_hint"])
                self.assertIn("non-interleaved", payload["layout_hint"])

    def test_negative_control_2_taps_shifted_by_one(self) -> None:
        ref = _make_reference(num_tokens=4)
        shifted_ref = np.roll(ref, shift=1, axis=1)
        cand_shifted = _interleave(shifted_ref)

        for profile in ("same-weights", "real-weights"):
            with tempfile.TemporaryDirectory() as td:
                rc, out, _ = _run_cli(
                    Path(td), cand_shifted, ref, ["--profile", profile, "--json"]
                )
                self.assertEqual(rc, 1, msg=f"Expected FAIL for {profile}")
                payload = json.loads(out)
                self.assertFalse(payload["passed"])

    def test_negative_control_3_changed_token_id_and_perturbed_token(self) -> None:
        ref = _make_reference(num_tokens=4)
        cand_ok = _interleave(ref)
        ref_tokens = np.array([151644, 872, 198, 151645], dtype=np.int64)
        cand_tokens_bad = np.array([151644, 999, 198, 151645], dtype=np.int64)

        # (a) Paired token IDs differ by one token -> must FAIL under both profiles.
        for profile in ("same-weights", "real-weights"):
            with tempfile.TemporaryDirectory() as td:
                rc, out, _ = _run_cli(
                    Path(td),
                    cand_ok,
                    ref,
                    ["--profile", profile, "--json"],
                    cand_tokens=cand_tokens_bad,
                    ref_tokens=ref_tokens,
                )
                self.assertEqual(rc, 1, msg=f"Expected token FAIL for {profile}")
                payload = json.loads(out)
                self.assertFalse(payload["passed"])
                self.assertFalse(payload["token_match"])

        # (b) Perturbed token activations on one token -> must FAIL under both profiles.
        cand_tok_perturbed = cand_ok.copy()
        cand_tok_perturbed[0, 1, :] = -cand_tok_perturbed[0, 1, :]
        for profile in ("same-weights", "real-weights"):
            with tempfile.TemporaryDirectory() as td:
                rc, out, _ = _run_cli(
                    Path(td), cand_tok_perturbed, ref, ["--profile", profile, "--json"]
                )
                self.assertEqual(rc, 1, msg=f"Expected activation FAIL for {profile}")
                payload = json.loads(out)
                self.assertFalse(payload["passed"])

    def test_nonfinite_and_invalid_inputs_exit_codes(self) -> None:
        ref = _make_reference(num_tokens=2)
        cand = _interleave(ref)

        for bad_val in (np.nan, np.inf, -np.inf):
            cand_bad = cand.copy()
            cand_bad[0, 0, 5] = bad_val
            with tempfile.TemporaryDirectory() as td:
                rc, out, _ = _run_cli(Path(td), cand_bad, ref, ["--json"])
                self.assertEqual(rc, 1)
                payload = json.loads(out)
                self.assertFalse(payload["passed"])
                self.assertIsNone(payload["overall"])

        # Invalid shape -> exit 2
        with tempfile.TemporaryDirectory() as td:
            bad_shape = np.zeros((1, 2, 100), dtype=np.float32)
            rc, _, err = _run_cli(Path(td), bad_shape, ref)
            self.assertEqual(rc, 2)
            self.assertIn("Error:", err)

        # Invalid dtype -> exit 2
        with tempfile.TemporaryDirectory() as td:
            bad_dtype = np.zeros((1, 2, 13 * 4096), dtype=np.int32)
            rc, _, err = _run_cli(Path(td), bad_dtype, ref)
            self.assertEqual(rc, 2)
            self.assertIn("Error:", err)


if __name__ == "__main__":
    unittest.main()
