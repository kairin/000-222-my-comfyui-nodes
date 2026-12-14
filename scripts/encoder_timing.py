#!/usr/bin/env python3
"""Summarise redacted, per-host encoder timing spans offline.

The collector deliberately handles only monotonic timestamps from one host.  It
does not accept prompts, token IDs, addresses, or wall-clock timestamps, and it
never attempts to combine clocks from different machines.  A missing stage is
reported as ``null`` (unknown), never as zero.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Mapping
from typing import Any

STAGES = (
    "queue",
    "planner",
    "encode",
    "serialization",
    "transfer",
    "sampling",
    "decode",
)
CACHE_STATES = ("cold", "warm", "unknown")
_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class TimingValidationError(ValueError):
    """Raised when a redacted timing record is malformed or unsafe to combine."""


def _require_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TimingValidationError(f"{field} must be an integer monotonic timestamp")
    if value < 0:
        raise TimingValidationError(f"{field} must be non-negative")
    return value


def _normalise_event(event: object) -> tuple[str, int, int]:
    if not isinstance(event, Mapping):
        raise TimingValidationError("each event must be an object")
    if set(event) != {"stage", "start_ns", "end_ns"}:
        raise TimingValidationError(
            "each event must contain only stage, start_ns, and end_ns"
        )
    stage = event["stage"]
    if stage not in STAGES:
        raise TimingValidationError(f"unknown stage {stage!r}")
    start_ns = _require_int(event["start_ns"], "start_ns")
    end_ns = _require_int(event["end_ns"], "end_ns")
    if end_ns < start_ns:
        raise TimingValidationError("end_ns must not precede start_ns")
    return stage, start_ns, end_ns


def _union_duration_ns(intervals: Iterable[tuple[int, int]]) -> int | None:
    """Return the interval union, so overlapping spans never inflate wall time."""
    ordered = sorted(intervals)
    if not ordered:
        return None
    start, end = ordered[0]
    total = 0
    for next_start, next_end in ordered[1:]:
        if next_start <= end:
            end = max(end, next_end)
            continue
        total += end - start
        start, end = next_start, next_end
    return total + end - start


def summarize(record: Mapping[str, object]) -> dict[str, Any]:
    """Validate and summarise one redacted host-local timing record.

    ``events`` may contain repeated stage spans; their stage duration is the
    sum of work intervals while ``wall_ns`` is the union of all intervals.
    This makes concurrent work visible without double-counting elapsed time.
    """
    allowed = {"host", "cache_state", "events"}
    if not isinstance(record, Mapping) or set(record) - allowed:
        raise TimingValidationError("record contains unsupported or sensitive fields")
    if set(record) != allowed:
        raise TimingValidationError("record must contain host, cache_state, and events")
    host = record["host"]
    if not isinstance(host, str) or not _HOST_RE.fullmatch(host):
        raise TimingValidationError("host must be a short redacted host label")
    cache_state = record["cache_state"]
    if cache_state not in CACHE_STATES:
        raise TimingValidationError(f"cache_state must be one of {CACHE_STATES}")
    events = record["events"]
    if not isinstance(events, list):
        raise TimingValidationError("events must be a list")

    stage_ns: dict[str, int | None] = {stage: None for stage in STAGES}
    intervals: list[tuple[int, int]] = []
    for raw_event in events:
        stage, start_ns, end_ns = _normalise_event(raw_event)
        duration = end_ns - start_ns
        stage_ns[stage] = (stage_ns[stage] or 0) + duration
        intervals.append((start_ns, end_ns))

    return {
        "host": host,
        "cache_state": cache_state,
        "units": "ns",
        "stages": stage_ns,
        "wall_ns": _union_duration_ns(intervals),
        "observed_stages": [stage for stage in STAGES if stage_ns[stage] is not None],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="redacted JSON timing record, or - for stdin")
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            raw = sys.stdin.read()
        else:
            with open(args.input, encoding="utf-8") as input_file:
                raw = input_file.read()
        parsed = json.loads(raw)
        result = summarize(parsed)
    except (OSError, json.JSONDecodeError, TimingValidationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
