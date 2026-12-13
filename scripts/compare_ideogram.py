#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Offline independent numerical comparison for Ideogram 4.6 text encodings.

Compares a candidate interleaved conditioning array of shape ``[1, T, 53248]``
against a raw tap-major reference array of shape ``[1, 13, T, 4096]`` (the 13
Qwen3-VL-8B Ideogram tap layers ``[1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34,
36]``). Optionally verifies exact token ID equality from separate ``.npy``
arrays.

Layout convention (from ``comfy/text_encoders/ideogram4.py``):
    Reference raw tensor has shape ``(1, 13, T, 4096)`` in ascending tap order.
    ComfyUI interleaves it via ``permute(0, 2, 3, 1).reshape(1, T, 4096 * 13)``,
    so feature index ``h * 13 + tap_idx`` holds hidden dim ``h`` of tap ``tap_idx``.

Documented acceptance profiles:
    - ``same-weights`` (default): ``atol=5e-3``, ``rtol=1e-2``,
      ``min_cosine=0.9999``, ``max_rel_l2=0.01`` (passes identical-weight
      float32 comparisons, and rejects negative controls).
    - ``strict``: ``atol=1e-4``, ``rtol=1e-3``, ``min_cosine=0.99999``,
      ``max_rel_l2=1e-3`` (for exact F32-KV synthetic parity).
    - ``real-weights``: provisional cosine-primary + relative-L2 acceptance rule
      (``min_cosine=0.98``, ``max_rel_l2=0.25``, provisional and uncalibrated
      until measured on real weights; elementwise ``allclose`` disabled unless
      the caller explicitly passes ``--atol`` or ``--rtol``). A numerical pass
      in ``real-weights`` mode still requires a paired Ideogram 4.6 image check
      before acceptance.

Exit codes:
    0: All checks passed.
    1: Numerical mismatch, non-finite values, or token ID mismatch.
    2: Invalid arguments, unreadable file, or invalid array shape/dtype.

Usage:
    uv run --no-project --with numpy python scripts/compare_ideogram.py \\
        candidate.npy reference_raw.npy \\
        --candidate-tokens cand_ids.npy --reference-tokens ref_ids.npy
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

TAP_LAYERS: tuple[int, ...] = (1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36)
NUM_TAPS = len(TAP_LAYERS)  # 13
HIDDEN_SIZE = 4096
INTERLEAVED_SIZE = NUM_TAPS * HIDDEN_SIZE  # 53248

DEFAULT_PROFILE = "same-weights"
PROFILES: dict[str, dict[str, float | None]] = {
    "same-weights": {
        "atol": 5e-3,
        "rtol": 1e-2,
        "min_cosine": 0.9999,
        "max_rel_l2": 0.01,
    },
    "strict": {
        "atol": 1e-4,
        "rtol": 1e-3,
        "min_cosine": 0.99999,
        "max_rel_l2": 1e-3,
    },
    "real-weights": {
        "atol": None,
        "rtol": None,
        "min_cosine": 0.98,
        "max_rel_l2": 0.25,
    },
}

DEFAULT_ATOL = 5e-3
DEFAULT_RTOL = 1e-2
DEFAULT_MIN_COSINE = 0.9999
DEFAULT_MAX_REL_L2 = 0.01
REAL_WEIGHTS_NOTE = (
    "real-weights thresholds are provisional (uncalibrated until measured on real weights); "
    "a numerical pass still requires a paired Ideogram 4.6 image check before acceptance."
)


class InputValidationError(ValueError):
    """Raised when an input file, shape, or dtype is invalid."""


@dataclass(frozen=True)
class SliceMetrics:
    label: str
    max_abs: float
    mean_abs: float
    rmse: float
    rel_l2: float
    min_token_cosine: float
    mean_token_cosine: float
    allclose_pass: bool | None
    cosine_pass: bool
    rel_l2_pass: bool
    passed: bool


def _load_npy(path: Path, role: str) -> np.ndarray:
    if not path.is_file():
        raise InputValidationError(f"{role} file does not exist: {path}")
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise InputValidationError(
            f"Failed to load {role} .npy ({path}): {exc}"
        ) from exc
    if not isinstance(arr, np.ndarray):
        raise InputValidationError(f"{role} did not load as an ndarray: {path}")
    return arr


def _validate_float_array(arr: np.ndarray, role: str) -> None:
    if not np.issubdtype(arr.dtype, np.floating):
        raise InputValidationError(
            f"{role} must have a floating-point dtype, got {arr.dtype}"
        )


def _validate_candidate(arr: np.ndarray) -> int:
    _validate_float_array(arr, "candidate")
    if (
        arr.ndim != 3
        or arr.shape[0] != 1
        or arr.shape[1] < 1
        or arr.shape[2] != INTERLEAVED_SIZE
    ):
        raise InputValidationError(
            f"candidate must have shape (1, T>=1, {INTERLEAVED_SIZE}), got {arr.shape}"
        )
    return int(arr.shape[1])


def _validate_reference(arr: np.ndarray) -> int:
    _validate_float_array(arr, "reference")
    if (
        arr.ndim != 4
        or arr.shape[0] != 1
        or arr.shape[1] != NUM_TAPS
        or arr.shape[2] < 1
        or arr.shape[3] != HIDDEN_SIZE
    ):
        raise InputValidationError(
            f"reference must have shape (1, {NUM_TAPS}, T>=1, {HIDDEN_SIZE}), got {arr.shape}"
        )
    return int(arr.shape[2])


def _load_and_validate_tokens(path: Path, expected_len: int, role: str) -> np.ndarray:
    arr = _load_npy(path, role)
    if not np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_):
        raise InputValidationError(
            f"{role} must have an integer dtype, got {arr.dtype}"
        )
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim != 1:
        raise InputValidationError(
            f"{role} must have shape (T,) or (1, T), got {arr.shape}"
        )
    if arr.shape[0] != expected_len:
        raise InputValidationError(
            f"{role} length {arr.shape[0]} does not match embedding token count T={expected_len}"
        )
    return arr.astype(np.int64, copy=False)


def _check_finite(arr: np.ndarray, role: str) -> str | None:
    finite_mask = np.isfinite(arr)
    if finite_mask.all():
        return None
    bad_count = int(arr.size - int(np.count_nonzero(finite_mask)))
    first_idx = tuple(int(i) for i in np.argwhere(~finite_mask)[0])
    return (
        f"{role} contains {bad_count} non-finite value(s); first at index {first_idx}"
    )


def _per_token_cosine(c: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Compute cosine similarity per token row for arrays of shape (T, D)."""
    c_norm = np.linalg.norm(c, axis=1)
    r_norm = np.linalg.norm(r, axis=1)
    denom = c_norm * r_norm
    dots = np.sum(c * r, axis=1)

    cos = np.empty(c.shape[0], dtype=np.float64)
    nonzero = denom > 0.0
    cos[nonzero] = np.clip(dots[nonzero] / denom[nonzero], -1.0, 1.0)

    both_zero = (c_norm == 0.0) & (r_norm == 0.0)
    cos[both_zero] = 1.0
    cos[~nonzero & ~both_zero] = 0.0
    return cos


def _compute_slice_metrics(
    label: str,
    c: np.ndarray,
    r: np.ndarray,
    *,
    atol: float | None,
    rtol: float | None,
    min_cosine: float,
    max_rel_l2: float,
) -> SliceMetrics:
    diff = c - r
    abs_diff = np.abs(diff)
    max_abs = float(np.max(abs_diff))
    mean_abs = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))

    diff_l2 = float(np.linalg.norm(diff))
    ref_l2 = float(np.linalg.norm(r))
    if ref_l2 == 0.0:
        rel_l2 = 0.0 if diff_l2 == 0.0 else float("inf")
    else:
        rel_l2 = diff_l2 / ref_l2

    token_cos = _per_token_cosine(c, r)
    min_token_cosine = float(np.min(token_cos))
    mean_token_cosine = float(np.mean(token_cos))

    if atol is not None and rtol is not None:
        allclose_pass: bool | None = bool(np.all(abs_diff <= (atol + rtol * np.abs(r))))
    else:
        allclose_pass = None
    cosine_pass = bool(min_token_cosine >= min_cosine)
    rel_l2_pass = bool(rel_l2 <= max_rel_l2)
    passed = (
        (allclose_pass if allclose_pass is not None else True)
        and cosine_pass
        and rel_l2_pass
    )

    return SliceMetrics(
        label=label,
        max_abs=max_abs,
        mean_abs=mean_abs,
        rmse=rmse,
        rel_l2=rel_l2,
        min_token_cosine=min_token_cosine,
        mean_token_cosine=mean_token_cosine,
        allclose_pass=allclose_pass,
        cosine_pass=cosine_pass,
        rel_l2_pass=rel_l2_pass,
        passed=passed,
    )


def _resolve_tolerances(
    profile: str,
    atol: float | None,
    rtol: float | None,
    min_cosine: float | None,
    max_rel_l2: float | None,
) -> tuple[float | None, float | None, float, float, bool]:
    if profile not in PROFILES:
        raise InputValidationError(
            f"Unknown profile {profile!r}; expected one of {sorted(PROFILES)}"
        )
    prof = PROFILES[profile]
    eff_min_cosine = (
        float(min_cosine) if min_cosine is not None else float(prof["min_cosine"])  # type: ignore[arg-type]
    )
    eff_max_rel_l2 = (
        float(max_rel_l2) if max_rel_l2 is not None else float(prof["max_rel_l2"])  # type: ignore[arg-type]
    )

    if profile == "real-weights" and atol is None and rtol is None:
        eff_atol: float | None = None
        eff_rtol: float | None = None
        allclose_enabled = False
    else:
        base_atol = prof["atol"] if prof["atol"] is not None else DEFAULT_ATOL
        base_rtol = prof["rtol"] if prof["rtol"] is not None else DEFAULT_RTOL
        eff_atol = float(atol) if atol is not None else float(base_atol)
        eff_rtol = float(rtol) if rtol is not None else float(base_rtol)
        allclose_enabled = True

    if (
        (eff_atol is not None and eff_atol < 0)
        or (eff_rtol is not None and eff_rtol < 0)
        or eff_max_rel_l2 < 0
        or not (-1.0 <= eff_min_cosine <= 1.0)
    ):
        raise InputValidationError(
            "Tolerances must satisfy atol>=0, rtol>=0, max_rel_l2>=0, -1<=min_cosine<=1"
        )
    return eff_atol, eff_rtol, eff_min_cosine, eff_max_rel_l2, allclose_enabled


def compare_arrays(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    candidate_tokens: np.ndarray | None = None,
    reference_tokens: np.ndarray | None = None,
    profile: str = DEFAULT_PROFILE,
    atol: float | None = None,
    rtol: float | None = None,
    min_cosine: float | None = None,
    max_rel_l2: float | None = None,
) -> dict[str, Any]:
    """Compare candidate [1, T, 53248] against raw reference [1, 13, T, 4096]."""
    eff_atol, eff_rtol, eff_min_cosine, eff_max_rel_l2, allclose_enabled = (
        _resolve_tolerances(profile, atol, rtol, min_cosine, max_rel_l2)
    )
    note = REAL_WEIGHTS_NOTE if profile == "real-weights" else None

    cand_t = _validate_candidate(candidate)
    ref_t = _validate_reference(reference)
    if cand_t != ref_t:
        raise InputValidationError(
            f"Token count mismatch between candidate (T={cand_t}) and reference (T={ref_t})"
        )

    failures: list[str] = []

    if (candidate_tokens is None) != (reference_tokens is None):
        raise InputValidationError(
            "Both --candidate-tokens and --reference-tokens must be provided together"
        )

    token_match: bool | None = None
    if candidate_tokens is not None and reference_tokens is not None:
        if candidate_tokens.shape != (cand_t,) or reference_tokens.shape != (ref_t,):
            raise InputValidationError("Token arrays must be 1D with length matching T")
        if not np.array_equal(candidate_tokens, reference_tokens):
            token_match = False
            mismatch_idx = int(np.argwhere(candidate_tokens != reference_tokens)[0][0])
            failures.append(
                f"token ID mismatch at index {mismatch_idx}: "
                f"candidate={int(candidate_tokens[mismatch_idx])} != "
                f"reference={int(reference_tokens[mismatch_idx])}"
            )
        else:
            token_match = True

    cand_nonfinite = _check_finite(candidate, "candidate")
    if cand_nonfinite is not None:
        failures.append(cand_nonfinite)
    ref_nonfinite = _check_finite(reference, "reference")
    if ref_nonfinite is not None:
        failures.append(ref_nonfinite)

    tol_dict = {
        "profile": profile,
        "allclose_enabled": allclose_enabled,
        "atol": eff_atol,
        "rtol": eff_rtol,
        "min_cosine": eff_min_cosine,
        "max_rel_l2": eff_max_rel_l2,
    }

    if cand_nonfinite is not None or ref_nonfinite is not None:
        return {
            "passed": False,
            "profile": profile,
            "provisional_thresholds": bool(profile == "real-weights"),
            "num_tokens": cand_t,
            "token_match": token_match,
            "tolerances": tol_dict,
            "note": note,
            "failures": failures,
            "layout_hint": None,
            "overall": None,
            "per_tap": [],
        }

    cand_f64 = candidate.astype(np.float64, copy=False)
    ref_f64 = reference.astype(np.float64, copy=False)

    # Interleave reference [1, 13, T, 4096] -> [1, T, 53248] (feature = h * 13 + tap)
    ref_interleaved = ref_f64.transpose(0, 2, 3, 1).reshape(1, cand_t, INTERLEAVED_SIZE)
    # Un-interleave candidate [1, T, 53248] -> [1, 13, T, 4096] for per-tap metrics
    cand_taps = cand_f64.reshape(1, cand_t, HIDDEN_SIZE, NUM_TAPS).transpose(0, 3, 1, 2)

    overall = _compute_slice_metrics(
        "overall",
        cand_f64[0],
        ref_interleaved[0],
        atol=eff_atol,
        rtol=eff_rtol,
        min_cosine=eff_min_cosine,
        max_rel_l2=eff_max_rel_l2,
    )
    if not overall.passed:
        failures.append(
            f"overall failed tolerances (max_abs={overall.max_abs:.6g}, "
            f"rel_l2={overall.rel_l2:.6g}, min_cos={overall.min_token_cosine:.6g})"
        )

    per_tap: list[SliceMetrics] = []
    for tap_idx, layer_id in enumerate(TAP_LAYERS):
        m = _compute_slice_metrics(
            f"tap[{tap_idx}]=layer_{layer_id}",
            cand_taps[0, tap_idx],
            ref_f64[0, tap_idx],
            atol=eff_atol,
            rtol=eff_rtol,
            min_cosine=eff_min_cosine,
            max_rel_l2=eff_max_rel_l2,
        )
        per_tap.append(m)
        if not m.passed:
            failures.append(
                f"{m.label} failed tolerances (max_abs={m.max_abs:.6g}, "
                f"rel_l2={m.rel_l2:.6g}, min_cos={m.min_token_cosine:.6g})"
            )

    layout_hint: str | None = None
    if not overall.passed:
        wrong_tap_major = ref_f64.reshape(1, cand_t, INTERLEAVED_SIZE)
        wrong_rel_l2 = float(np.linalg.norm(cand_f64[0] - wrong_tap_major[0])) / max(
            float(np.linalg.norm(wrong_tap_major[0])), 1e-12
        )
        if wrong_rel_l2 < overall.rel_l2 * 0.25 and wrong_rel_l2 <= eff_max_rel_l2:
            layout_hint = (
                "candidate matches non-interleaved tap-major reshape better than "
                "Ideogram interleaved (H, taps) layout"
            )
            failures.append(layout_hint)

    return {
        "passed": len(failures) == 0,
        "profile": profile,
        "provisional_thresholds": bool(profile == "real-weights"),
        "num_tokens": cand_t,
        "token_match": token_match,
        "tolerances": tol_dict,
        "note": note,
        "failures": failures,
        "layout_hint": layout_hint,
        "overall": asdict(overall),
        "per_tap": [asdict(m) for m in per_tap],
    }


def _format_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    status = "PASS" if report["passed"] else "FAIL"
    tol = report["tolerances"]
    lines.append(
        f"Ideogram 4.6 comparison: {status} | profile={tol['profile']} | "
        f"T={report['num_tokens']} | "
        f"tokens={report['token_match'] if report['token_match'] is not None else 'not_checked'}"
    )
    atol_str = f"{tol['atol']:.3g}" if tol["atol"] is not None else "disabled"
    rtol_str = f"{tol['rtol']:.3g}" if tol["rtol"] is not None else "disabled"
    lines.append(
        f"Tolerances: atol={atol_str}, rtol={rtol_str}, "
        f"min_cosine={tol['min_cosine']:.6g}, max_rel_l2={tol['max_rel_l2']:.3g}"
    )
    if report.get("note"):
        lines.append(f"NOTE: {report['note']}")

    if report["overall"] is not None:
        lines.append("")
        lines.append(
            f"{'Slice':<18} {'Status':<6} {'MaxAbs':>11} {'MeanAbs':>11} "
            f"{'RMSE':>11} {'RelL2':>11} {'MinCos':>10} {'MeanCos':>10}"
        )
        lines.append("-" * 96)
        rows = [report["overall"], *report["per_tap"]]
        for row in rows:
            row_status = "PASS" if row["passed"] else "FAIL"
            lines.append(
                f"{row['label']:<18} {row_status:<6} "
                f"{row['max_abs']:>11.4e} {row['mean_abs']:>11.4e} "
                f"{row['rmse']:>11.4e} {row['rel_l2']:>11.4e} "
                f"{row['min_token_cosine']:>10.6f} {row['mean_token_cosine']:>10.6f}"
            )

    if report["failures"]:
        lines.append("")
        lines.append("Failures:")
        for msg in report["failures"]:
            lines.append(f"  - {msg}")

    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline comparison of Ideogram 4.6 candidate [1,T,53248] vs raw reference [1,13,T,4096].",
    )
    parser.add_argument(
        "candidate", type=Path, help="Path to candidate .npy [1, T, 53248]"
    )
    parser.add_argument(
        "reference", type=Path, help="Path to raw reference .npy [1, 13, T, 4096]"
    )
    parser.add_argument(
        "--candidate-tokens",
        type=Path,
        default=None,
        help="Optional .npy integer token IDs for candidate (shape (T,) or (1, T))",
    )
    parser.add_argument(
        "--reference-tokens",
        type=Path,
        default=None,
        help="Optional .npy integer token IDs for reference (shape (T,) or (1, T))",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default=DEFAULT_PROFILE,
        help=f"Acceptance tolerance profile (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Override profile absolute tolerance (enables allclose in real-weights)",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="Override profile relative tolerance (enables allclose in real-weights)",
    )
    parser.add_argument(
        "--min-cosine",
        type=float,
        default=None,
        help="Override profile minimum per-token cosine similarity",
    )
    parser.add_argument(
        "--max-rel-l2",
        type=float,
        default=None,
        help="Override profile maximum relative L2 error",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit JSON report to stdout"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        cand = _load_npy(args.candidate, "candidate")
        ref = _load_npy(args.reference, "reference")
        cand_t = _validate_candidate(cand)
        ref_t = _validate_reference(ref)
        if cand_t != ref_t:
            raise InputValidationError(
                f"Token count mismatch between candidate (T={cand_t}) and reference (T={ref_t})"
            )

        if (args.candidate_tokens is None) != (args.reference_tokens is None):
            raise InputValidationError(
                "Both --candidate-tokens and --reference-tokens must be provided together"
            )

        cand_tok: np.ndarray | None = None
        ref_tok: np.ndarray | None = None
        if args.candidate_tokens is not None and args.reference_tokens is not None:
            cand_tok = _load_and_validate_tokens(
                args.candidate_tokens, cand_t, "candidate-tokens"
            )
            ref_tok = _load_and_validate_tokens(
                args.reference_tokens, ref_t, "reference-tokens"
            )

        report = compare_arrays(
            cand,
            ref,
            candidate_tokens=cand_tok,
            reference_tokens=ref_tok,
            profile=args.profile,
            atol=args.atol,
            rtol=args.rtol,
            min_cosine=args.min_cosine,
            max_rel_l2=args.max_rel_l2,
        )
    except InputValidationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_report(report))

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
