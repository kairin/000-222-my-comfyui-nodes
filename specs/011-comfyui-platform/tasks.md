# Platform implementation ledger

IDs below belong to 011. Source numbers refer to [the dated snapshot](sources.md). See [workstreams](workstreams.md) for detailed acceptance tests. Preserve every open source task until separately verified.

## Setup

- [X] T001 Verify selectors and worktree identities against specs/011-comfyui-platform/sources.md.

## Foundation

- [X] T002 Cover changed, malformed and unavailable inputs in tests/test_platform_sources.py.
- [X] T003 Implement scripts/check_platform_sources.py and run the comparison after T002.

## US1 — Safe edits, P1

- [X] T004 [P] [US1] Exercise offline readiness for 008 T031–032 in scripts/auto_remove_replace/ and tests/test_auto_remove_replace_rehearsal.py.
- [ ] T005 [US1] After T004 reconcile 008 T001–032 including local probes and editor checks, then complete authorized T033–049 against specs/008-auto-remove-replace/quickstart.md and SC-001–011.

## US2 — Reversible migration, P1

- [X] T006 [P] [US2] Verify 009 T085 cache and error handling in scripts/native_equivalence.py and T089 largest-copy timing in custom_nodes/comfygo_model_registry/tests/test_workflow_migrate.py.
- [ ] T007 [US2] After T006 reconcile remaining 009 T015–082 and T086–090 against docs/native-migration-record.json and SC-001–008. Apply OPEN-1–5 restrictions per case.

## US3 — Reliable routing, P1

- [X] T008 [P] [US3] Exercise 010 T009 route, hold and redaction controls in custom_nodes/spark_text_encoder/web/status.js and tests/test_spark_status.py.
- [ ] T009 [US3] Reconcile T002 in specs/010-distributed-encoding/contracts.md and reproduce R1–7 faults per checks.md through independent 010 T012 after T008.

## US4 — Backend selection, P2

- [X] T010 [P] [US4] Run offline controls for 010 T013 in tests/test_ideogram_compare_mutations.py and check selection criteria in specs/010-distributed-encoding/gpu-evaluation.md.
- [ ] T011 [US4] After T010 require 010 T014 and T018–023 reviews and authorized measurements per specs/010-distributed-encoding/checks.md. Retain hybrid on any gap.

## US5 — Batch recovery, P2

- [X] T012 [P] [US5] Exercise 010 synthetic interruption, identity and persistence cases in tests/test_colab*.py.
- [ ] T013 [US5] After T012 complete authorized 010 T027, T029–032 and T034 under specs/010-distributed-encoding/character-batch.md.

## Integration

- [X] T014 Run scripts/verify-quality.sh and record this increment, gaps and independent review in specs/011-comfyui-platform/checks.md and CHANGELOG.md.

## Execution order

T001 precedes T002–003. Existing source teams may continue independently during inventory validation. After T003 compare all five parallel results to their source gates. The first deliverable is the inventory plus the US1 offline rehearsal. T014 records each increment without closing pending acceptance. No story depends on another story's live authorization.

## Follow-up from independent review

- [X] T015 [P] [US3] Reproduce 010 R4/R6 early and late 409s in tests/test_spark_route_integration.py, distinguish them in custom_nodes/spark_text_encoder/service.py and routing.py and verify zero replay.
- [X] T016 [P] [US3] Reject malformed auxiliary tensors at both verified boundaries in 010 custom_nodes/spark_text_encoder/wire.py and tests/test_spark_verified_wire.py under R5.
- [X] T017 [P] [US5] Exercise 010 T031 with mocked acknowledgements in tests/test_colab_batch.py and preserve per-submission IDs before polling in scripts/character_batch.py.
- [X] T018 [US3] Reconcile 010 T002 metadata examples, separate vision and storage scopes in specs/011-comfyui-platform/contracts/producer.md and retest T015–017 before reporting remaining T009 gates.

## Acceptance work packages

These are subtasks of the five open decisions above. Count each outcome once. Use [issue analysis and pass conditions](solutions.md) with the source ledger in the named checkout. The coordinator records the verdict in 011 checks.md. No task grants runtime access. A failed control blocks its dependent step only.

### US1 · Editing team · T005

- [ ] T019 [P] [US1] In 008 tests/test_auto_remove_replace.py reproduce delayed history, terminal errors and missing events. In scripts/auto_remove_replace/run.py keep output IDs distinct from execution evidence. Unknown execution must never prove a skipped branch.
- [ ] T020 [US1] After 011 T019 reconcile the two recorded timeouts and obtain conclusive local 1a, 1b and 2c evidence under 008 T012 in specs/008-auto-remove-replace/checks.md. Escalate failed fallback criteria before 011 T021.
- [ ] T021 [US1] Reconcile 008 T001–032 against docs/auto-remove-replace.md and scripts/auto_remove_replace/rehearse.py. Verify the 48-case sequence follows 008 T037 before T038, preserve public fixtures and prepare private inputs only with permission.
- [ ] T022 [US1] After 011 T020–021 require the approved window and four upload names for 008 T033–044. Record measured pre-save criteria and the separate architect verdict in specs/008-auto-remove-replace/checks.md.
- [ ] T023 [US1] After 011 T022 and separate save approval verify 008 T045–049 in specs/008-auto-remove-replace/checks.md. Complete SC-008 after saving and SC-010 with the owner.

### US2 · Migration team · T007

- [ ] T024 [P] [US2] First reconcile 009 T015–027 and T090 in docs/native-migration-record.json per T007.1. Release T025 and T026 after that foundation. In 009 custom_nodes/comfygo_model_registry/tests/test_workflow_migrate.py add a synthetic FR-016 cost regression and exercise the quickstart fixture, original hash, protected paths and checkpoint restoration.
- [ ] T025 [US2] After T024 foundation only, compare scripts/native_equivalence.py builders with docs/native-migration-record.json and verify the 009 editor cases including Leaf 13. Keep provider gates blocked pending OPEN-1.
- [ ] T026 [US2] After T024 foundation only, reconcile 009 T051–078 in docs/native-migration-record.json. Require 009 T052 for full T074 coverage and 009 T059 before using upstream code. Record every unavailable case and retain registrations.
- [ ] T027 [US2] After 011 T024–026 verify 203 unique statuses, SC-006 lookup under one minute, privacy and outstanding decisions against docs/native-migration.md and the 009 quickstart. Keep dependent decisions open.

### US3 · Routing team · T009

- [X] T028 [P] [US3] Under 010 R2 add negative probe tests in tests/test_spark_route.py for boolean and floating protocol versions. Validate the observed identity in custom_nodes/spark_text_encoder/routing.py before comparing pins. Invalid candidates receive zero POSTs.
- [ ] T029 [US3] After 011 T028 reconcile 010 T002 with specs/011-comfyui-platform/contracts/producer.md. Compare legacy and verified frames, admission markers, worker identity, tensor validation and panel outcomes against the same candidate.
- [ ] T030 [US3] After 011 T029 obtain non-author 010 T012 fault reproduction under specs/010-distributed-encoding/checks.md. Record individual R1–7 results and gaps. Refer insufficient evidence to Fable.

### US4 · Evaluation team · T011

- [ ] T031 [P] [US4] Complete the 010 T014 parity review and T021 role inventory in specs/010-distributed-encoding/gpu-evaluation.md. Record numerical failures separately from visual judgments and verify patch-free baseline eligibility.
- [ ] T032 [US4] For 010 T018–020 follow specs/010-distributed-encoding/checks.md with approved matched idle, loaded and scheduling controls. Require separate trial permission, rollback evidence and independent Fable review.
- [ ] T033 [US4] After 011 T031 freeze both 010 T022 measures and budgets in specs/010-distributed-encoding/gpu-evaluation.md before authorized comparison. Require 010 T020 and T022 before Fable adjudicates 010 T023. Retain hybrid on any gap.

### US5 · Batch team · T013

- [ ] T034 [P] [US5] Reconcile 010 T027 and T029 prerequisites in scripts/colab_preflight.py and specs/010-distributed-encoding/character-batch.md. Confirm model identities, dependencies, node schemas and the applicable storage policy before allocation.
- [ ] T035 [US5] After 011 T034 test missing local and remote artifacts against the frozen job inventory, then verify SSH continuity, approved canary and 010 T031 interruption boundaries against scripts/character_batch.py and scripts/colab_persistence.py. Missing acknowledgement or uncertain persistence must hold without replay.
- [ ] T036 [US5] After 011 T035 prove 010 T034 recovery under specs/010-distributed-encoding/character-batch.md using a separate client and fresh session. Record 010 T032 matched costs only after its source prerequisites and trial approval.

### Parallel execution

Start T019, T024, T028, T031 and T034 independently. T019–020 are the smallest editing deliverable. The routing team can finish T028 without a live service. Within each team, serialize changes to shared evidence files. T022–023, T032–033 and T035–036 require their own source-specific permissions. No live acceptance depends on another team's release.

| Team | Work that can proceed in parallel | Join condition |
| --- | --- | --- |
| Editing | Reconcile public builds during T019 diagnosis. | Finish the local probes before accepting dependent behavior. |
| Migration | After the T024 record checks, run fixture, editor and family assessments separately. | T027 requires evidence from all three. |
| Routing | Prepare the T029 comparison fixtures during T028. | Freeze only after testing the corrected candidate. |
| Evaluation | Run the independent parity review alongside the role inventory. | Require both placement and backend reviews for selection. |
| Batch | Check workstation compatibility while preparing CPU dependencies. | Finish both before a canary. |

### Integration and reporting

For each package, append the tested revision, expected result, observation, exit status, reviewer and unresolved decisions to [checks.md](checks.md). A parent can close only when its source acceptance criteria and relevant owner decisions are satisfied. Preserve inconclusive and failed outcomes alongside subsequent results.
