# Implementation Plan — ComfyUI Platform

**Date** 2026-12-15 · **Feature** [011](spec.md) · **Checkout** main, uncommitted planning and verification only

## Summary

Implement FR-001 and FR-007 as a reproducible, read-only comparison of the master inventory with the three registered checkouts. Deliver FR-002–006 independently through their existing source plans. Preserve source task states as a dated baseline and record new observations in [checks.md](checks.md). Follow the [reviewed boundaries](architecture.md) for any change in direction.

## Technical Context

Use uv, Python standard library and local Git worktree metadata. Run synthetic tests with pytest. Source worktrees provide their own Python and browser dependencies. No database, listener, model invocation, paid service or runtime sync. Compare 32 source artifacts and 173 task entries, including the nine inherited tasks once. Missing worktrees block only their own comparison. Passing an inventory comparison establishes provenance only.

## Constitution Check

Before and after design, I–IV pass because implementation remains in the repository, offline and independent of runtime patches or upstream refresh. V–VII pass through redacted results, uv and explicit status. VIII–IX require changelog coverage and normal protected delivery. No deployment or Git delivery is part of this iteration.

## Project Structure

### Documentation

[Research](research.md), [data model](data-model.md), [contract](contracts/audit.md), [quickstart](quickstart.md), [source index](sources.md) and [workstream mapping](workstreams.md) live beside this plan.

### Source code

- Master uses scripts/check_platform_sources.py and tests/test_platform_sources.py for reproducible checks.
- US1 uses 008 scripts/auto_remove_replace and tests/test_auto_remove_replace.py. Check graph and dry-run readiness before the owner window.
- US2 uses 009 scripts/native_equivalence.py and registry tests. Challenge cached results and time the largest copy independently of provider approval.
- US3 uses 010 custom_nodes/spark_text_encoder/web/status.js and offline tests. Hold uncertain delivery and redact diagnostic text.
- US4 and US5 retain separate 010 comparison and batch procedures. Verify negative controls offline. Real measurements, canaries and recovery require their respective grants.

## Complexity Tracking

No constitutional exceptions. Preserve current interfaces. A common runtime would cross the independently reviewed acceptance boundaries.

## Producer verification follow-up · 2026-12-15

The independent fault review found identical 409 refusals before and after encoder entry. It also reproduced invalid auxiliary tensors reaching verified decode. Extend existing R4–R6 controls and the T031 interruption checks without changing routing providers, legacy requests or runtime placement. The [producer contract](contracts/producer.md) records the review decisions. Use synthetic requests, local workers and mocked history only. The original protocol description remains the baseline for comparison. An old server's unmarked 409 gives insufficient evidence to claim non-execution.

## Acceptance work packages · 2026-12-15

The [issue analysis](solutions.md) links each remaining acceptance decision to its source requirements, owner, test conditions and stopping rules. Track implementation in [T019–036](tasks.md#acceptance-work-packages) without counting the parent decisions again. Each team can begin its offline tests independently. Preserve the earlier pass results and rerun affected checks against the changed candidate.

Three gaps need negative controls. Missing execution events cannot prove a branch was skipped. A loosely compared protocol version cannot prove worker compatibility. A listing of files still present cannot prove a complete recovery. For recovery, capture the expected artifacts from approved jobs and closed-file records before the interruption. Compare both inventories against that independent record. An intentionally missing item must block completion even if the remaining checksums agree. Keep standalone and manager storage rules separate.
