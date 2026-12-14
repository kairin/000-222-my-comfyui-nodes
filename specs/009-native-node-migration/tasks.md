---

description: "Task list for the native node migration (consolidated master)"
---

# Tasks: Native Node Migration

**Input**: Design documents from `/specs/009-native-node-migration/`

**Prerequisites**: plan.md (required), spec.md (required for user stories), research.md, data-model.md, contracts/, quickstart.md

**Tests**: Included. The spec makes test results the deliverable (FR-002, SC-001 to SC-003), and the plan names the test files.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

## Repository Rules For Generated Tasks

- Run Python through `uv` only. User-facing commands are `comfygo` subcommands.
- Run `./scripts/verify-quality.sh` before every commit. Never skip hooks.
- Tests run only on the separate test installation, with the address given on the command line. Never use the live server without the owner's approval for that run.
- No paid generator node runs in a test. No test signs in to an account.
- A replacement is applied to a copy only. Nothing is written to the live server's folders. No node class is deleted (FR-018).
- Files in Git contain no workflow file name, prompt text, model file name, host name or machine-local path. Test workflows are synthetic (FR-022).
- A task marked **OWNER** needs the owner. An agent prepares it and stops; the agent does not decide, download, sign in or use the live server.
- An owner decision is recorded in `spec.md` with `/speckit-clarify` and in `docs/native-migration-record.json`.

## Active Backlog (consolidated master, 2026-12-13)

**Status**: This file is the master for the native node migration and for the carried work of feature 007.

| Part | Tasks | State |
|---|---|---|
| Carried from 007-workflow-apply | T001 to T009 | 9 of 9 done |
| Setup | T010 to T014 | 2 of 5 done (survey and test script, from pull request 132) |
| Foundational: record and test runner | T015 to T027 | open |
| US1: own logic nodes as built-in layouts (MVP) | T028 to T039 | open |
| US2: apply to a workflow copy | T040 to T050 | open |
| US3: third-party types that built-in nodes cover | T051 to T058 | open |
| US4: own nodes | T059 to T072 | open, waits on OPEN-2 and OPEN-3 |
| US5: a status for every remaining type | T073 to T078 | open |
| Polish | T079 to T082 | open |

**Owner tasks**: T033 (signed-in check), T034 (OPEN-1), T052 (pack downloads), T059 (OPEN-2), T061 (weights download), T063 (OPEN-3).

**Next**: T012 to T014, then the Foundational phase.

---

## Phase 0: Carried From 007-workflow-apply (complete)

**Purpose**: Record of the carried feature. The state comes from `specs/007-workflow-apply/tasks.md`, which is not changed. The 007 task number is in brackets.

- [X] T001 Implement patch ops and `apply_patches` in `custom_nodes/comfygo_model_registry/workflow_apply.py` (007 T001)
- [X] T002 Implement checkpoint save, list and restore in `custom_nodes/comfygo_model_registry/workflow_apply.py` (007 T002)
- [X] T003 Add `custom_nodes/comfygo_model_registry/tests/test_workflow_apply.py` with all four patch ops and a checkpoint round trip (007 T003)
- [X] T004 Extend `custom_nodes/comfygo_model_registry/workflow_cli.py` with `apply`, `checkpoint list` and `checkpoint restore` (007 T004)
- [X] T005 Wire the workflow subcommand dispatch and usage text in `scripts/comfy-local` (007 T005)
- [X] T006 Add `--validate` after apply with `validate_workflow` of `custom_nodes/comfygo_model_registry/workflow_diagnose.py` (007 T006)
- [X] T007 Update the workflow protocol in `AGENTS.md`: diagnose, apply, validate (007 T007)
- [X] T008 Add the entry to `CHANGELOG.md` and update `.specify/feature.json` (007 T008)
- [X] T009 Run `./scripts/verify-quality.sh` and mark the tasks done in `specs/007-workflow-apply/tasks.md` (007 T009)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: The starting documents, the test installation steps and the places that later tasks write to.

- [X] T010 Survey the third-party node types of the saved workflows in `docs/native-node-survey.md` (done in pull request 132)
- [X] T011 Add the equivalence script with the tests `provider-gate` and `provider-lazy` in `scripts/native_equivalence.py` (done in pull request 132)
- [X] T012 Add the section "Test installation" to `docs/development.md`: build steps for ComfyUI 0.48.2 with frontend 1.61.13 on the loopback address, copying node packages with `git archive` from the commit under test, start and stop, and the rules of research.md R4 (no account, no weights, no paid node)
- [X] T013 [P] Create `custom_nodes/comfygo_model_registry/tests/fixtures/native_migration/README.md` that states the fixtures are synthetic and lists what a fixture must not contain (FR-022)
- [X] T014 [P] Put the markers `<!-- native-record:begin NAME -->` and `<!-- native-record:end NAME -->` of contracts/cli.md around each table and count in `docs/native-metadata.md` and `docs/native-node-survey.md`, with no change to the content

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: The record, its checks, the rendered tables and the test runner. Every user story needs them.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [ ] T015 [P] Write failing tests in `custom_nodes/comfygo_model_registry/tests/test_native_record.py`: one test for each rule of data-model.md, one for each exit code of `record check`, `record render` and `record builtins` in contracts/cli.md
- [ ] T016 Implement record loading and the file and decision rules in `custom_nodes/comfygo_model_registry/native_record.py` (data-model.md: `ReplacementRecord.schema_version`, `ReplacementRecord.reference_versions`, `ReplacementRecord.decisions`, `ReplacementRecord.entries`, `OwnerDecision.id`, `OwnerDecision.state`, `OwnerDecision.text`, `OwnerDecision.rule_until_decided`, `OwnerDecision.decided_on`, `OwnerDecision.answer`)
- [ ] T017 Implement the entry rules and the status changes in `custom_nodes/comfygo_model_registry/native_record.py` (data-model.md: `Replacement.class_name`, `Replacement.kind`, `Replacement.pack`, `Replacement.map_verdict`, `Replacement.workflows`, `Replacement.instances`, `Replacement.replacement_type`, `Replacement.layout`, `Replacement.own_node`, `Replacement.builtin_nodes`, `Replacement.behaviours`, `Replacement.tests`, `Replacement.status`, `Replacement.blocked_by`, `Replacement.reason`, `Replacement.licence_note`, `Replacement.updated`)
- [ ] T018 Implement the rules for built-in nodes, behaviours and test results in `custom_nodes/comfygo_model_registry/native_record.py` (data-model.md: `BuiltinNode.name`, `BuiltinNode.flag`, `BuiltinNode.inputs`, `Behaviours.bypass`, `Behaviours.mute`, `Behaviours.missing_input`, `Behaviours.browser_script`, `BehaviourNote.kept`, `BehaviourNote.note`, `TestResult.name`, `TestResult.target`, `TestResult.cases_total`, `TestResult.cases_passed`, `TestResult.comfyui`, `TestResult.frontend`, `TestResult.date`, `TestResult.notes`)
- [ ] T019 Implement the layout rules in `custom_nodes/comfygo_model_registry/native_record.py` (data-model.md: `Layout.nodes`, `Layout.links`, `Layout.inputs`, `Layout.outputs`, `Layout.widgets`, `Layout.bypass`, `LayoutNode.key`, `LayoutNode.class_type`, `LayoutNode.values`, `LayoutLink.from`, `LayoutLink.to`)
- [ ] T020 Implement `render` in `custom_nodes/comfygo_model_registry/native_record.py`: rebuild tables and counts between markers, stop on a missing marker or on a class name with no entry, and support `--check` (contracts/cli.md, FR-006)
- [ ] T021 Implement the built-in node comparison in `custom_nodes/comfygo_model_registry/native_record.py`: `GET /object_info` through the client of `workflow_diagnose.py`, a required host with no default, and the output of contracts/cli.md (FR-005, FR-007)
- [ ] T022 Add the subcommands `record check`, `record render` and `record builtins` to `custom_nodes/comfygo_model_registry/workflow_cli.py` with the exit codes of contracts/cli.md
- [ ] T023 Dispatch `workflow record` and add its usage text in `scripts/comfy-local`
- [ ] T024 Seed `docs/native-migration-record.json`: the five decisions in force and the five open decisions of spec.md; 94 own entries from `docs/native-metadata.md`; 109 third-party entries from the verdict table of `docs/native-node-survey.md`; `blocked_by` `OPEN-1` on the three provider gate types and `OPEN-3` on `BiRefNetRMBG`; `comfygo workflow record check` must pass
- [ ] T025 Run `comfygo workflow record render` so that the tables of `docs/native-metadata.md` and `docs/native-node-survey.md` come from the record; the counts must stay 5, 4, 53, 32 and 12, 60, 35, 2, and `render --check` must exit with code 0
- [ ] T026 Change `scripts/native_equivalence.py` to the contract in contracts/cli.md: `--list`, `--all`, `--json`, `--write-record`; build each test graph from the entry's layout in the record (research.md R2); refuse a graph that holds a paid generator class (FR-008); keep the required `--url` (FR-007) and the failure on a run error or a cached result (FR-009)
- [ ] T027 Create `docs/native-migration.md` with the meaning of each status, how to run the checks and tests, and a status table between markers; add a link to it in `README.md`

**Checkpoint**: `comfygo workflow record check` and `record render --check` pass. User story work can begin.

---

## Phase 3: User Story 1 - Verified built-in layouts for the owner's own logic nodes (Priority: P1) 🎯 MVP

**Goal**: The nine own node types marked built-in node or built-in subgraph each have a layout in the record, a test result and the list of behaviours that the layout does not carry.

**Independent Test**: Run `scripts/native_equivalence.py --all --url <test installation>`. The record shows one result for each of the nine types, and each result names its test.

### Tests and layouts for User Story 1

- [ ] T028 [US1] Copy `node_library/generation/seedream_catalog`, `node_library/captioning/spark_folder_photo_prompts` and `node_library/geometry/spark_downscale_1536.py` into the test installation by the steps in `docs/development.md`, restart it, and confirm with `comfygo workflow record builtins` and `/object_info` that the nine classes are present
- [ ] T029 [US1] Store the provider gate layouts in `docs/native-migration-record.json` for `SeedreamProviderChoice`, `SeedreamProviderImage` and `SeedreamProviderImageRGBA` (`layout`, `builtin_nodes` with `ComfySwitchNode` flagged experimental), and change the tests `provider-gate` and `provider-lazy` in `scripts/native_equivalence.py` to build from them
- [ ] T030 [US1] Add the cases of research.md R7 to `scripts/native_equivalence.py` as tests of the three gate entries: off-switch (4 cases), batch of four (4), unequal sizes (4), fan-out of seven (2), selected input missing, and an invalid node behind the branch that is not selected
- [ ] T031 [US1] Add the contributor script `scripts/native_editor_check.py`: it drives a signed-out headless browser on the test installation and reports, for the gate layout, the six editor results of research.md R7 (partner node behind the other branch does not run, off-switch, bypass forwarding, muted selected generator, image links after reload, Run button state); it needs `--url` and never clicks a sign-in control
- [ ] T032 [US1] Run the gate tests and the editor check on the test installation with `--write-record`, and fill `behaviours` (bypass, mute, missing input, browser script) for the three gate entries in `docs/native-migration-record.json`, naming `web/provider.js` and the cost estimate script as not carried
- [ ] T033 [US1] **OWNER**: with the built-in layout and BytePlus selected, signed in, confirm that no credits are used; record the result as a test result with target `owner_run` on the gate entries in `docs/native-migration-record.json`
- [ ] T034 [US1] **OWNER**: decide OPEN-1; record the answer with `/speckit-clarify` in `specs/009-native-node-migration/spec.md` and in `decisions` of `docs/native-migration-record.json`; remove `OPEN-1` from `blocked_by` only if the answer is the built-in layout
- [ ] T035 [US1] Add layouts and tests for `SparkCaptionCanvasPreview` and `SparkCaptionEffectivePrompt` (to `PreviewAny`) in `docs/native-migration-record.json` and `scripts/native_equivalence.py`; read the package's browser scripts for dashboard links to these viewers and record the result in `behaviours`
- [ ] T036 [US1] Add layouts and tests for `SparkCaptionPlaceholderValues` and `SparkCaptionWordingRules` (to `PrimitiveStringMultiline`, same text out, original text as the default) in `docs/native-migration-record.json` and `scripts/native_equivalence.py`
- [ ] T037 [US1] Add layouts and tests for `SparkAnyPaintWorkingImage` and `SparkDownscaleLongestSide1536` (to `GetImageSize`, `ComfyMathExpression`, `ImageScale`, with `ComfySwitchNode` for images below the limit) in `docs/native-migration-record.json` and `scripts/native_equivalence.py`; cases: rounding, a grayscale image, Lanczos against area; record that Python code calls `SparkDownscaleLongestSide1536` directly, so the class stays registered (FR-018)
- [ ] T038 [US1] Run `scripts/native_equivalence.py --all --write-record`, then `comfygo workflow record check` and `record render`; confirm that all nine entries have a result (SC-001); update the provider gate section of `docs/native-node-survey.md` with the recorded results
- [ ] T039 [US1] Add the entry for this story to `CHANGELOG.md` and run `./scripts/verify-quality.sh`

**Checkpoint**: User Story 1 is complete when SC-001 holds. T033 and T034 can stay open; they block only the use of the gate layout.

---

## Phase 4: User Story 2 - Apply a verified replacement to a copy of a workflow (Priority: P2)

**Goal**: `comfygo workflow migrate` rewrites a copy of a saved workflow with one verified replacement, checks the result and prints a report. The original stays byte-identical.

**Independent Test**: quickstart.md section 4 on a synthetic fixture.

### Tests for User Story 2

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [ ] T040 [P] [US2] Add synthetic editor-format fixtures in `custom_nodes/comfygo_model_registry/tests/fixtures/native_migration/`: `caption_wording_rules.json` (one node in the root graph), `swap_in_subgraph.json` (a node in a subgraph and in a subgraph of a subgraph), `bypassed_and_muted.json`, `layout_with_fanout.json` (one node whose output feeds three nodes), and a small test record `record_fixture.json`
- [ ] T041 [P] [US2] Write failing tests in `custom_nodes/comfygo_model_registry/tests/test_workflow_migrate.py` for the five acceptance scenarios of User Story 2, the refusal cases and exit codes of `migrate` in contracts/cli.md, and every field of the report

### Implementation for User Story 2

- [ ] T042 [US2] Implement reading and writing of the editor format in `custom_nodes/comfygo_model_registry/workflow_migrate.py`: root graph, every entry of `definitions.subgraphs`, both link forms, and new node and link ids (research.md R3)
- [ ] T043 [US2] Implement the rewrite in `custom_nodes/comfygo_model_registry/workflow_migrate.py`: build the nodes of the entry's layout, map inputs, outputs and widget values, reconnect every link that touched the old node, and place the new nodes at the old node's position
- [ ] T044 [US2] Implement the bypass rule of the layout in `custom_nodes/comfygo_model_registry/workflow_migrate.py`: keep the mode for `keep_mode`, leave the node and report it for `skip` (research.md R5)
- [ ] T045 [US2] Implement the refusals, file safety and the report in `custom_nodes/comfygo_model_registry/workflow_migrate.py`: only a verified entry with an empty `blocked_by`, output not equal to input, equal input hash before and after, and a checkpoint through `workflow_apply.py` (FR-010, FR-011, FR-014; data-model.md: `ApplyReport.class_name`, `ApplyReport.input_sha256`, `ApplyReport.output`, `ApplyReport.replaced`, `ApplyReport.skipped`, `ApplyReport.links_reconnected`, `ApplyReport.check`, `ApplyReport.checkpoint_id`, `ApplyReport.dry_run`)
- [ ] T046 [US2] Implement the check of the rebuilt copy in `custom_nodes/comfygo_model_registry/workflow_migrate.py`: structural check always, class and slot types against `/object_info` when a host is given, `GET` requests only (FR-012, FR-013)
- [ ] T047 [US2] Add the `migrate` subcommand with `--dry-run` and the exit codes of contracts/cli.md to `custom_nodes/comfygo_model_registry/workflow_cli.py`
- [ ] T048 [US2] Dispatch `workflow migrate` and add its usage text in `scripts/comfy-local`
- [ ] T049 [US2] Add the apply section to `docs/native-migration.md` (copies only, where copies stay while OPEN-4 is open, how to restore a checkpoint), add one protocol line to `AGENTS.md` (test, then migrate a copy, then the owner loads it), and add the entry to `CHANGELOG.md`
- [ ] T050 [US2] Run quickstart.md sections 4 and 5 on the test installation, correct what fails in `custom_nodes/comfygo_model_registry/workflow_migrate.py`, and run `./scripts/verify-quality.sh`

**Checkpoint**: SC-002 holds on the fixtures.

---

## Phase 5: User Story 3 - Third-party nodes that built-in nodes fully cover (Priority: P3)

**Goal**: Each of the 12 core-only third-party types has a result in the record: verified, failed, or not run with the reason.

**Independent Test**: Run the tests of the 12 types on the test installation. The record shows a result or "not run" for each.

- [ ] T051 [US3] Copy the two vendored packs `custom_nodes/comfyui-kjnodes` and `custom_nodes/ComfyUI_Simple_Qwen3-VL-gguf` into the test installation by the steps in `docs/development.md`; in `docs/native-migration-record.json` set the eight types of the five packs that are not vendored to `not_run` with the reason
- [ ] T052 [US3] **OWNER**: approve or refuse the download of the five packs that are not vendored (ComfyUI-Custom-Scripts, ComfyUI-Impact-Pack, comfyui-krea2-controlnet, ComfyUI-Lora-Auto-Trigger-Words, ComfyUI-Easy-Use) into the test installation only; record the answer in the `reason` of their entries in `docs/native-migration-record.json`
- [ ] T053 [US3] Add layouts and tests for `LazySwitchKJ` (to `ComfySwitchNode`, experimental), `GetImageSizeAndCount` (to `GetImageSize`) and `SomethingToString` (to `PreviewAny`) in `docs/native-migration-record.json` and `scripts/native_equivalence.py`
- [ ] T054 [US3] Add the layout and test for `SimpleRemoveThinkNode` (to `RegexReplace` and `StringReplace`, without the deprecated `TextGenerate`) in `docs/native-migration-record.json` and `scripts/native_equivalence.py`; include a case with a capture reference in the replacement text
- [ ] T055 [US3] After T052 is approved: add layouts and tests for `ShowText|pysssss` (to `PreviewAny`, with a case where its output feeds another node) and `MathExpression|pysssss` (to `ComfyMathExpression`) in `docs/native-migration-record.json` and `scripts/native_equivalence.py`
- [ ] T056 [US3] After T052 is approved: add layouts and tests for `ImpactConditionalBranch` and `easy ifElse` (to `ComfySwitchNode`), `easy float` (to `PrimitiveFloat`) and `easy showAnything` (to `PreviewAny`) in `docs/native-migration-record.json` and `scripts/native_equivalence.py`
- [ ] T057 [US3] After T052 is approved: add layouts and tests for `FusionText` (to `StringConcatenate`) and `Krea2ControlLoRALoader` (to `LoraLoaderModelOnly`) in `docs/native-migration-record.json` and `scripts/native_equivalence.py`; the loader needs a model file, so its result is `owner_run` or `not_run`
- [ ] T058 [US3] Run `scripts/native_equivalence.py --all --write-record`, `comfygo workflow record check` and `record render`; confirm that all 12 entries have a result (SC-003); add the entry to `CHANGELOG.md`; run `./scripts/verify-quality.sh`

**Checkpoint**: SC-003 holds. Types of packs that are not installed are "not run", not verified.

---

## Phase 6: User Story 4 - Own nodes where built-in nodes cannot do the job (Priority: P4)

**Goal**: Third-party node types that built-in nodes cannot replace get nodes of the owner's own, the most-used first. Background removal starts with a comparison.

**Independent Test**: One own node loads in the test installation, passes its test and is in the record with what it replaces and its licence note.

- [ ] T059 [US4] **OWNER**: decide OPEN-2 (licence policy; this repository has no licence file); record the answer with `/speckit-clarify` in `specs/009-native-node-migration/spec.md` and in `decisions` of `docs/native-migration-record.json`
- [ ] T060 [US4] Rank the own-node families of `docs/native-node-survey.md` (detector loader and runner, region detail, LoRA stack with trigger words, GGUF loader, mask helpers, model-specific loaders) by the workflow and instance counts in the record, and write the order and one package name `custom_nodes/spark_<name>/` per family into `docs/native-migration.md`
- [ ] T061 [US4] **OWNER**: approve the download of background removal weights into the test installation, or choose to run the comparison of T062; record the answer in the `reason` of the `BiRefNetRMBG` entry in `docs/native-migration-record.json`
- [ ] T062 [US4] Compare the built-in nodes (`LoadBackgroundRemovalModel`, `RemoveBackground`, `InvertMask`, `JoinImageWithAlpha`) with `BiRefNetRMBG` of `custom_nodes/comfyui-rmbg` on synthetic test images with the settings that the saved workflows use; add the test to `scripts/native_equivalence.py` and the mask difference figures to the `BiRefNetRMBG` entry in `docs/native-migration-record.json` (FR-020)
- [ ] T063 [US4] **OWNER**: decide OPEN-3 after T062; record the answer with `/speckit-clarify` in `specs/009-native-node-migration/spec.md` and in `decisions` of `docs/native-migration-record.json`
- [ ] T064 [US4] Only if the answer to OPEN-3 is an own node: write `custom_nodes/spark_birefnet/__init__.py` based on BiRefNet-V2 that also loads first-version general-use weights, with tests in `tests/test_spark_birefnet.py`; add a row to `UPSTREAMS.tsv` and a licence note if upstream code is used, which needs OPEN-2 decided (OD-3, FR-019, FR-020)
- [ ] T065 [US4] Write the own node of the first family in the order of T060 in `custom_nodes/spark_<name>/__init__.py`, with the logic that needs no ComfyUI import in `custom_nodes/spark_<name>/logic.py`; no code copied from a third-party pack while OPEN-2 is open (FR-019)
- [ ] T066 [US4] Add tests for that own node in `tests/test_spark_<name>.py` and run them with `uv run pytest tests/test_spark_<name>.py`; a path that needs model weights is an owner run
- [ ] T067 [US4] Copy that own node into the test installation, restart it, confirm that it loads, and set `own_node`, `licence_note`, the test result and `behaviours` on the entries it replaces in `docs/native-migration-record.json`
- [ ] T068 [US4] Write the own node of the second family in the order of T060 in `custom_nodes/spark_<name>/`, with tests in `tests/test_spark_<name>.py` and its record entries in `docs/native-migration-record.json`, as T065 to T067
- [ ] T069 [US4] Write the own node of the third family in the order of T060 in `custom_nodes/spark_<name>/`, with tests in `tests/test_spark_<name>.py` and its record entries in `docs/native-migration-record.json`, as T065 to T067
- [ ] T070 [US4] Write the own node of the fourth family in the order of T060 in `custom_nodes/spark_<name>/`, with tests in `tests/test_spark_<name>.py` and its record entries in `docs/native-migration-record.json`, as T065 to T067
- [ ] T071 [US4] Write the own nodes of the fifth and sixth families in the order of T060 in `custom_nodes/spark_<name>/`, only for workflows that stay in use, with tests in `tests/test_spark_<name>.py` and their record entries in `docs/native-migration-record.json`, as T065 to T067
- [ ] T072 [US4] Add the own nodes to `docs/native-migration.md` and `CHANGELOG.md`, add each new package to `node_library/inventory.json` if the selective installer must offer it, and run `./scripts/verify-quality.sh`

**Checkpoint**: One own node is in the record with a test. T064 runs only after T063.

---

## Phase 7: User Story 5 - A decided status for every remaining node type (Priority: P5)

**Goal**: Every node type of the two maps has exactly one status with its evidence.

**Independent Test**: Pick any node type. The record shows one status, the evidence and the date.

- [ ] T073 [US5] Assess the two types that are not assessed (`Ideogram4PromptBuilderKJ`, `PointsEditor`) with a type check against `/object_info` and set `map_verdict`, `status` and `reason` in `docs/native-migration-record.json`
- [ ] T074 [US5] For the 60 core-partial entries in `docs/native-migration-record.json`, compare the inputs and outputs of the node with the built-in nodes named, on a test installation that has the pack; write in `reason` which part built-in nodes cover and which part needs an own node; a pack that is not installed gives `not_run`
- [ ] T075 [US5] Close the open tests 1 to 4 and 7 of `docs/native-node-survey.md` (image batch and list, blocker into a saver, capture references, clamp with a math expression, and editor-only set, get and reroute nodes as plain links): each ends as a test in `scripts/native_equivalence.py` or as a recorded reason in `docs/native-migration-record.json`
- [ ] T076 [US5] For the 53 simplify entries of `docs/native-metadata.md`, package by package, write in `docs/native-migration-record.json` which part built-in nodes cover and which part stays, and set the status to `candidate` with a layout or to `retain` with a reason
- [ ] T077 [US5] Confirm the 32 retain entries of `docs/native-metadata.md` in `docs/native-migration-record.json` with status `retain` and the reason; set video node types to `out_of_scope` (FR-021)
- [ ] T078 [US5] Run `comfygo workflow record check` and `record render`; confirm that each of the 203 entries has exactly one status (SC-004); add the entry to `CHANGELOG.md`; run `./scripts/verify-quality.sh`

**Checkpoint**: SC-004 and SC-006 hold.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Checks that cover all stories.

- [ ] T079 [P] Check every file changed by this feature for a workflow file name, prompt text, model file name, host name or machine-local path, by scan and by hand, starting with `docs/native-migration-record.json` (FR-022, SC-007)
- [ ] T080 Run sections 1 to 6 of `specs/009-native-node-migration/quickstart.md` from a clean checkout and correct what fails in the file that the failing step names
- [ ] T081 Run `./scripts/verify-quality.sh` and `uv run pytest tests/` and record the results in the pull request description
- [ ] T082 Update the Active Backlog table at the top of `specs/009-native-node-migration/tasks.md` and the state of each open decision in `docs/native-migration-record.json` (SC-008)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Carried (Phase 0)**: Complete.
- **Setup (Phase 1)**: T012 to T014 have no dependencies.
- **Foundational (Phase 2)**: Depends on Setup. Blocks all user stories. T016 to T021 change one file and run in order. T024 needs T016 to T019. T025 needs T014, T020 and T024. T026 needs T024.
- **User Stories (Phases 3 to 7)**: All depend on Foundational.
- **Polish (Phase 8)**: After the stories that are delivered.

### User Story Dependencies

- **US1 (P1)**: After Foundational. No dependency on another story.
- **US2 (P2)**: After Foundational. Its tests use fixtures and a test record, so it does not need US1. To use it on a real copy it needs one verified entry that is not blocked, for example from T036.
- **US3 (P3)**: After Foundational. T055 to T057 need the owner's answer in T052.
- **US4 (P4)**: After Foundational. T064 needs T063. Code from upstream needs T059. T068 to T071 need T060.
- **US5 (P5)**: After Foundational. T074 needs the packs of T051 and T052 for a full result.

### Owner gates

| Task | Blocks |
|---|---|
| T033, T034 (OPEN-1) | Applying the provider gate layout to any workflow copy |
| T052 | T055, T056, T057 and the full result of T074 |
| T059 (OPEN-2) | Any own node that uses upstream code |
| T061 | T062, unless the owner runs the comparison |
| T063 (OPEN-3) | T064 |

OPEN-4 and OPEN-5 block no task: their interim rules in spec.md apply.

### Within Each User Story

- Tests and layouts before the run that writes results.
- In US2, T040 and T041 first, and they must fail before T042.
- Record entries change one file, `docs/native-migration-record.json`, so tasks that edit it run one at a time.

### Parallel Opportunities

- T013 and T014 in Setup.
- T015 beside T012 to T014.
- T040 and T041 in US2.
- US1 and US2 can run at the same time after Foundational when two people work: US1 edits the record and the test script, US2 edits `workflow_migrate.py`, its tests and its fixtures.
- T079 beside T080.

---

## Parallel Example: User Story 2

```bash
# Launch the two test tasks of User Story 2 together:
Task: "Add synthetic editor-format fixtures in custom_nodes/comfygo_model_registry/tests/fixtures/native_migration/"
Task: "Write failing tests in custom_nodes/comfygo_model_registry/tests/test_workflow_migrate.py"
```

## Parallel Example: User Story 1 with User Story 2

```bash
# After the Foundational phase, with two people:
Task: "T029 Store the provider gate layouts in docs/native-migration-record.json"
Task: "T042 Implement reading and writing of the editor format in custom_nodes/comfygo_model_registry/workflow_migrate.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup (T012 to T014).
2. Complete Phase 2: Foundational (T015 to T027).
3. Complete Phase 3: User Story 1 (T028 to T039, with T033 and T034 for the owner).
4. **STOP and VALIDATE**: SC-001. Nine own node types have a test result in one table.
5. The owner reads the gate results and decides OPEN-1.

### Incremental Delivery

1. Setup and Foundational: the record is valid and the documents are rendered from it.
2. US1: results for the nine own types (MVP).
3. US2: the apply step on copies.
4. US3: results for the 12 core-only third-party types.
5. US4: the background removal comparison, then own nodes in ranked order.
6. US5: a status for all 203 types.

Each step ends with a `CHANGELOG.md` entry, `./scripts/verify-quality.sh` and a pull request.

---

## Notes

- [P] tasks = different files, no dependencies
- [Story] label maps task to specific user story for traceability
- A task that names `spark_<name>` takes the package name that T060 writes into `docs/native-migration.md`.
- Commit after each task or logical group, on a dated branch, through a pull request.
- Stop at any checkpoint to validate the story on its own.
- The owner has not yet reviewed spec.md, plan.md or this file.

---

## Phase 9: Convergence

- [X] T083 CRITICAL: Add an entry to `CHANGELOG.md` for the native node survey (`docs/native-node-survey.md`) and the equivalence test script (`scripts/native_equivalence.py`) that T010 and T011 mark done per Constitution VIII (missing)
- [X] T084 CRITICAL: Rename the section "Run the equivalence tests" of `docs/native-node-survey.md` to a contributor section ("For contributors: run the equivalence tests"), and do the same for section 3 of `specs/009-native-node-migration/quickstart.md`, because a direct script path belongs in a contributor section only per Constitution III (contradicts)
- [ ] T085 Make the `provider-gate` test in `scripts/native_equivalence.py` use new inputs on each run, fail when a compared result came from the cache, and fail with the error text when the run reports an error; today a second run passes with 52 of 52 nodes answered from the cache per FR-009 (partial)
- [ ] T086 Make `comfygo workflow migrate` in `custom_nodes/comfygo_model_registry/workflow_migrate.py` refuse an input or output path under any folder that an environment variable names as a folder of the live server, document the variable in `docs/native-migration.md`, and test the refusal in `custom_nodes/comfygo_model_registry/tests/test_workflow_migrate.py`, after T045 per FR-015 (missing)
- [ ] T087 In `custom_nodes/comfygo_model_registry/workflow_migrate.py`, leave a node in place and list it as skipped with the reason when it has a saved widget value that the layout does not map, and add the case to `custom_nodes/comfygo_model_registry/tests/test_workflow_migrate.py`, after T044 per spec Edge Cases: saved widget value (missing)
- [ ] T088 Add a table "Approved runs on the live server" (date, what ran, who approved) to `docs/native-migration.md` and refer to it from the section "Test installation" of `docs/development.md`, so that the count of unapproved runs can be checked per SC-005 (missing)
- [ ] T089 Add a test to `custom_nodes/comfygo_model_registry/tests/test_workflow_migrate.py` that one apply on the largest fixture ends in less than 5 seconds, after T046 per plan: performance goal (missing)
- [ ] T090 Review the `--insecure` option of `scripts/native_equivalence.py`, which the command contract does not name: keep it only for runs that the owner approves and document it in `docs/native-migration.md`, or remove it per contracts/cli.md: script options (unrequested)
