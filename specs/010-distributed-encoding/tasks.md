# Implementation ledger

The overall AGY lead dispatches through three AGY leads. Each task has one writer. Assign callsigns only after a fresh availability check. File paths below are relative to custom_nodes/spark_text_encoder unless prefixed by repo/. Tests precede implementation. Parallel tasks never share a writable file. Return revision, scope, commands, exit codes and criterion-level evidence. Unverified work stays open.

## Wave 0 — agreement

- [x] T001 Codex reconciled #721–724 and recorded the decisions in spec.md and plan.md. R1–R7.
- [ ] T002 Overall AGY freezes the verified request/status/reply examples and error matrix in contracts.md here. Check legacy compatibility, refusal versus ambiguous completion and a mismatched weight example. R1–R6.

## Wave 1 — parallel red tests after T002

- [x] T003 Team 1 Pi A owns repo/tests/test_spark_verified_wire.py. Cover legacy and verified envelopes, corruption, oversize headers, NaN, shape, dtype, swapped IDs and a wrong digest. R1,R5.
- [x] T004 Team 2 Pi A owns repo/tests/test_spark_worker_identity.py. Use tiny files and a fake encoder. Check capability fields, changed weights, missing LoRA and two simultaneous requests. Count actual encoder entries. R2,R3.
- [x] T005 Team 3 Pi A owns repo/tests/test_spark_route.py. Use two fake loopback workers. Assert exact call traces for refusal, busy, offline, missing profile, truncated reply, stalled body, duplicate response and legacy operation. R1,R2,R4.

## Wave 2 — implementation

- [x] T006 Team 1 Pi B owns wire.py after T003. Implement additive identity and validation helpers. Pass T003 and unchanged repo/tests/test_spark_text_encoder.py. R1,R5.
- [x] T007 Team 2 Pi B owns service.py after T004,T006. Advertise identity and busy status, enforce checks under lock and return bound replies. No service restart. R2,R3,R5.
- [x] T008 Team 3 Pi B owns routing.py and __init__.py after T005,T006. Add operator-only configuration, ordered checks, bounded failover, no ambiguous replay and sanitized outcomes. R1,R2,R4,R6.
- [ ] T009 Team 1 Pi C owns web/status.js after T007,T008. Show actual route and held outcome without exposing inputs. Test default and configured views. R6.

## Wave 3 — verification and handback

- [x] T010 Team 2 Pi C owns repo/tests/test_spark_route_integration.py after T007,T008. Exercise real loopback handlers with synthetic weights, 100 sequential calls and 20 concurrent submissions. Reconcile accepted, rejected and held counts. Each successful ID executes once. Inject a lost reply and prove no second execution. R1–R5.
- [x] T011 Team 3 Pi C owns README.md after T009. Document operator opt-in, versions, timeout and error policy, explicit rollback and a no-cloud example. R6,R7.
- [ ] T012 Overall AGY assigns independent non-author review after T010,T011. Reproduce fault controls, run checks.md and return gaps to the relevant owner. Obtain Fable adjudication if evidence is insufficient. Do not treat offline success as permission for publication, deployment or GPU use. R1–R7.

## Separate experimental track

- [x] T013 Verification specialist owns repo/tests/test_ideogram_compare_mutations.py. Reject shifted or transposed taps, final normalization, token/template changes and truncation. Verify existing 511/512/513 token behavior without silently clipping input.
- [ ] T014 Independent reviewer assesses repeat variance and same-weight backend errors after T013. Record separate numerical and visual findings. Any live BF16 comparison, image run or Colab trial needs its own scope. R7.

## GPU placement and sharing evaluation

- [x] T015 Codex, R8. Inventory both hosts and compare supported configurations with official guidance. Evidence in gpu-evaluation.md.
- [x] T016 Codex after T015, R8–R9. Reconcile four independent reviews and audit six existing history records. Stage timings remain unknown.
- [x] T017 Team 1 measurement owner after T016, R9. Draft a redacted stage timing collector and verify synthetic clocks, missing and overlapping intervals, units and cache labels offline. No host changes.
- [ ] T018 Team 2 benchmark owner after T017 and explicit approval, R9. Collect paired idle and loaded measurements under checks.md, including the current route and a scheduling-only control. Stop at the first safety failure.
- [ ] T019 Team 3 compatibility owner after T018, R8–R9. Select the smallest eligible candidate or record a no-change decision. Require separate authorization for an isolated trial, record the rollback result and leave unsupported candidates excluded.
- [ ] T020 Non-author Fable reviewer after T019, R8–R9. Audit raw measurements and residual risks against the control. Record adopt, reject, defer or insufficient evidence for each candidate. No automatic promotion.

## Spark backend selection (R10–R11)

- [ ] T021 Team 1 compatibility owner after T016. Populate the Spark replacement matrix in gpu-evaluation.md with pinned providers, model requirements, upstream gaps and patch retirement conditions. Verify the Ideogram patch is optional. R10–R11.
- [ ] T022 Team 2 benchmark owner after T017,T021. Freeze both primary measures and budgets before testing. Compare the hybrid and Dynamo stacks on matched inputs once authorized. Record per-role results, efficiency, reliability, maintenance and rollback evidence in checks.md. R10–R11.
- [ ] T023 Independent Fable reviewer after T020,T022. Apply the adoption gate, reconcile any conflicting evidence and record the backend decision in plan.md. Select Dynamo on all passes, otherwise retain hybrid. No live cutover. R10–R11.

## R12 — independent batch

- [x] T024 Inventory and verify a trusted runtime bundle in scratch. Reject changed files, links and overwrite.
- [x] T025 Build a two-reference Ideogram graph with a source-sized masked composite and explicit target selection.
- [x] T026 Exercise single-person detection, ambiguous holds, supplied masks, spill, interrupted work and resume with offline fixtures.
- [ ] T027 Validate actual models, dependencies and node schemas on MSI, then compare a consented canary using the Drive-backed Colab runtime. Verify Drive sync after shutdown, unit budget and visual acceptance before scaling.

- [x] T028 R13. Reject bundled weights. Prove fresh-VM download and verified same-VM reuse with offline fixtures.
- [ ] T029 Prepare compatible pinned dependencies before allocation. Compare timed setup stages on a fresh VM against a clean install.
- [ ] T030 Verify interactive SSH, command access, reconnect and kernel identity. Missing or changed sessions must stop without allocating a VM.
- [ ] T031 Interrupt before and after submission and Drive persistence. Reconcile held work without duplicate execution or overwrites.
- [ ] T032 After T027 and T029–T031, compare approved matched GPU trials by total billed units per accepted unique image under the G33 plan.
- [x] T033 Offline fixtures for CPU staging, CUDA preflight, renamed inputs, missing mount, remote checksum mismatch and duplicate Drive names.
- [ ] T034 Prove the full Drive path on an approved session. Verify results from a separate client after shutdown, then resume from a fresh VM with no repeated generation.
