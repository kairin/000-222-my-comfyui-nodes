# Tasks for Spark prompt selection

This ledger is local to the [follow-on](spec.md). It does not renumber platform tasks.

## Phase 1 · Setup

- [x] T001 Inventory hardcoded aliases, wired overrides and dashboard inheritance in `specs/011-comfyui-platform/spark-model-selection/research.md`.

## Phase 2 · Foundation

- [x] T002 Define capability and selection precedence in `specs/011-comfyui-platform/spark-model-selection/contracts/selectors.md`.
- [x] T003 Read and validate advertised model capabilities in `node_library/language/llama_cpp_chat/model_inventory.py`.

## Phase 3 · US1 · Independent stage selection (P1)

Check SC-01 with simulated completions and legacy inputs.

- [x] T004 [P] [US1] Cover default calls, independent choices, override precedence and image placement in `tests/test_spark_krea_selection.py`.
- [x] T005 [US1] Add optional selection to both legacy nodes in `node_library/language/spark_krea_llama/__init__.py`.
- [x] T006 [US1] Resolve three role outputs, validate effective Chat choices and preserve benchmark behavior in `node_library/language/llama_cpp_chat/__init__.py`.

## Phase 4 · US2 · Reliable refresh (P1)

Check SC-02 with a simulated router and persisted widget values.

- [x] T007 [P] [US2] Exercise removal, outage, recovery and saved choices in the offline editor test `tests/spark_model_dropdowns.test.mjs`.
- [x] T008 [US2] Expose a read-only inventory including capability evidence in `node_library/language/llama_cpp_chat/__init__.py`.
- [x] T009 [US2] Refresh dropdowns, retain selections and display stale or incompatible status in `node_library/language/llama_cpp_chat/web/model-dropdowns.js` and `node_library/language/llama_cpp_chat/web/benchmark.js`.

## Phase 5 · Verification and release notes

- [x] T010 Record selector behavior and compatibility in `CHANGELOG.md`.
- [x] T011 Run local baseline, registry and focused checks and record outcomes in `specs/011-comfyui-platform/spark-model-selection/quickstart.md`.
- [ ] T012 When authorized and after T017 passes, record separate live workflow-copy acceptance in `specs/011-comfyui-platform/spark-model-selection/quickstart.md`.

## Phase 6 · US3 · Adversarial corrections (P1)

Check SC-03 before resuming acceptance. Write each regression first and confirm it reproduces the reviewed failure.

- [ ] T013 [P] [US3] Add missing and older validator image regressions plus unchanged legacy text coverage in `tests/test_spark_krea_selection.py`.
- [ ] T014 [US3] Require callable vision validation before Krea image encoding while preserving text-only compatibility in `node_library/language/spark_krea_llama/__init__.py` (depends on T013).
- [ ] T015 [P] [US3] Add null-to-loaded and clock-bounded persistent-unknown status regressions, including one-load assertions, in `tests/test_spark_model_inventory.py`.
- [ ] T016 [US3] Normalize nonempty status for inventory, initial load and polling without weakening the deadline or issuing duplicate loads in `node_library/language/llama_cpp_chat/model_inventory.py` and `node_library/language/llama_cpp_chat/__init__.py` (depends on T015).
- [ ] T017 [US3] Run the focused Spark checks and shared local baseline, then record AR-01 and AR-02 outcomes in `CHANGELOG.md` and `specs/011-comfyui-platform/spark-model-selection/quickstart.md` (depends on T014 and T016).

## Phase 7 · Provisional AR-03 investigation

- [ ] T018 Confirm the installed ComfyUI version supports the converted combo connection, then if supported reproduce it in a saved workflow copy and record displayed, serialized and effective IDs in `specs/011-comfyui-platform/spark-model-selection/quickstart.md` (depends on T012; unsupported synthetic connections create no change; create a correction task only if the mismatch reproduces).

## Dependencies and delivery

T001 → T002 → T003 establishes the shared API. US1 is the smallest usable increment. Pair T004 with T005 and T007 with T008. Serialize T006 and T008 because both touch the Chat module. Integrate both stories before T010 and T011.

T013 and T015 may run in parallel. T014 follows T013 and owns the Krea module. T016 follows T015 and owns the Chat inventory and execution modules. T017 requires both fixes. T012 is a separate live acceptance check gated by T017. T018 follows T012 and creates no implementation authority by itself. AR-01 and AR-02 block acceptance until T013–T017 pass.

T012 retains its established ID even though the newly discovered T013–T017 corrections now precede it operationally. Its explicit T017 dependency is authoritative.

## Issue-to-test traceability

| Review item | Requirement | Regression task | Implementation task | Acceptance gate |
| --- | --- | --- | --- | --- |
| AR-01 | FR-05, SC-03 | T013 | T014 | T017, then T012 |
| AR-02 | FR-06, SC-03 | T015 | T016 | T017, then T012 |
| AR-03 provisional | FR-04 | T018 | None unless reproduced | T018 evidence |
