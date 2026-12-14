---

description: "Task list for Auto Remove-Replace v2"
---

# Tasks: Auto Remove-Replace v2

**Input**: Design documents from `/specs/008-auto-remove-replace/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: Included. The spec asks for checks without a server (research D17) and for measured checks on the server (FR-025).

**Organization**: Tasks are grouped by user story. The checks on the owner's server are in one phase, because the owner chose one time window for all of them (spec, clarification 5). The section "Orchestration" gives the waves for the coordinator.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: The user story the task belongs to (US1 to US5). In the live-window phase, a check that belongs to one story keeps that story's label for tracing.
- Each task has two more lines: its gate, dependencies and time limit, and its acceptance check.

## Path Conventions

- Tools: `scripts/auto_remove_replace/`. Example workflow and guide: `docs/`. Tests: `tests/`. Feature evidence: `specs/008-auto-remove-replace/`.
- `tmp/auto-remove-replace/` is ignored by git. It holds the v1 scratch copy, the local profile, built files, records and downloaded images. Nothing in it is committed.
- All paths are relative to the repository root of the feature worktree.

## Roles and worker contract (applies to every task)

| Field | Default |
|---|---|
| Coordinator | One coordinator on `claude-sonnet-5-5`. It dispatches the tasks in the waves of "Orchestration", checks each result against its acceptance line, and hands back to the caller at the named points. It edits no file and does no worker's task. |
| Worker | One small-model worker (`claude-haiku-5-5`) for each task. Owner, caller and architect tasks say so. |
| Caller | The main agent session. It starts the coordinator, opens no gate for the owner, views the images that the checks name, and writes the totals. |
| Role | Implementation, unless the task says evidence or verification |
| Allowed | Read the repository and `tmp/auto-remove-replace/`. Read the owner's server with GET. Write only the path that the task names. |
| Protected | The v1 workflow on the server. Every other workflow and input file on the server. The main checkout of this repository and its uncommitted work. `AGENTS.md`, `CLAUDE.md`, the constitution. `spec.md`, `plan.md` and `tasks.md` of every feature. `tmp/auto-remove-replace/v1-scratch/`. |
| Evidence | The files written, their sha256, and the command output behind each acceptance check |
| Stop | A protected path would change. A named input is missing. Two runs fail in a row. The queue holds a job that the task did not submit. |
| Retry | 1 for OFFLINE and LOCAL tasks. 0 for SERVER tasks. |
| Commands | uv-first, as in [contracts/tools.md](contracts/tools.md). The dispatcher gives `COMFYUI_URL` and the path and the start and stop commands of the local test installation. No address or machine path is written to a file in the repository. |

**Gates**: OFFLINE (open). LOCAL (open; the local test installation, stopped at the end of the task). SERVER-RUN (only inside the owner's time window, every `run.py` call with `--live`). SERVER-WRITE (the four check uploads that the owner approved with the window; the save of v2 with its own approval). REPO-COMMIT (only when the owner asks). OWNER, CALLER and ARCHITECT name who does the task.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Keep the v1 sources, and collect the machine values and the node catalogue that the generator needs.

- [ ] T001 [P] Keep the v1 sources as evidence: copy `build.py`, `spec.py`, `sysprompt.txt` and `sysdesc.txt` from `tmp/auto-remove-replace/v1-scratch/` to `specs/008-auto-remove-replace/v1-baseline/` and write `specs/008-auto-remove-replace/v1-baseline/README.md` (research D15)
  - Gate: OFFLINE · Needs: none · Limit: 20 min
  - Accept: Four files and a README. In `spec.py` exactly six values change: the two default image names become `photo.png` and `reference.png`, and the four model values lose their folders. A diff against the scratch copy shows exactly 6 changed lines in all four files. The README gives, for each file, the sha256 of the scratch copy and of the kept copy, and the v1 workflow fingerprint. No address, home path or model folder is in the folder.
- [ ] T002 [P] Write the local profile `tmp/auto-remove-replace/profile.local.json` from the v1 workflow on the server, read with GET
  - Gate: OFFLINE · Needs: none · Limit: 20 min · Role: evidence
  - Fields (data-model.md): `Profile.unet`, `Profile.text_encoder`, `Profile.vae`, `Profile.detector_checkpoint`, `Profile.planner_model`, `Profile.photo`, `Profile.anatomy_reference`, `Profile.remove_example`, `Profile.replace_example`.
  - Accept: The nine fields are present and each equals the value in the v1 workflow. `git check-ignore` confirms that the file is ignored.
- [ ] T003 [P] Write the reduced node catalogue `scripts/auto_remove_replace/catalogue.json` from the server's catalogue, read with GET
  - Gate: OFFLINE · Needs: none · Limit: 30 min · Role: evidence
  - Fields (data-model.md): `Reduced catalogue.type`, `Reduced catalogue.kind`, `Reduced catalogue.inputs`, `Reduced catalogue.outputs`.
  - Node types: every type in `tmp/auto-remove-replace/v1-scratch/Auto_Remove_Replace.json`, with the types inside its subgraph; every built-in type in the Design table of plan.md; and `EmptyFlux2LatentImage`.
  - Accept: Each entry has the four fields. Exactly 4 third-party types and 2 own types (`LlamaCppChat` and `SparkCivitaiExport`). `MarkdownNote` has the kind `frontend`. The subgraph type has no entry. No option lists. No model file name, image name or path from the server is in the file. The file is under 100 KB and is valid JSON.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: The generator, the prompts, the v1 graph as the generator's first input, the two tools, the probe graphs, the base tests and the local probes.

**⚠️ CRITICAL**: No user story work can begin until T011 is complete. T012 decides two fallbacks and must be complete before T021 and T024.

- [ ] T004 Write the generator `scripts/auto_remove_replace/build.py` from `specs/008-auto-remove-replace/v1-baseline/build.py`, to the `build.py` section of contracts/tools.md
  - Gate: OFFLINE · Needs: T001, T003 · Limit: 60 min
  - It reads `graph.py`, `catalogue.json` and a profile. It keeps the v1 declaration function. Row 14 of the Design table in plan.md: node ids, link ids and positions come from the declaration order, nodes are placed by group in columns, and each group frame is computed from its nodes (research D16). It counts the nodes inside subgraphs. This task does not add `--probe`, `--test-image`, `--planner-only` or `--with-check-outputs`.
  - Accept: With a three-node sample graph in a temporary folder, `--check` exits 0 and two builds give the same bytes. A node inside a subgraph of the sample is counted. A broken link in the sample makes `--check` exit 1 with one line on stderr. An unreadable profile exits 2. Stdout is the one JSON line of the contract. Ruff check and format report nothing for the file.
- [ ] T005 [P] Write the planner prompts `scripts/auto_remove_replace/prompts/planner_off.txt` and `scripts/auto_remove_replace/prompts/planner_on.txt` from `specs/008-auto-remove-replace/v1-baseline/sysprompt.txt`, to contracts/planner-plan.md
  - Gate: OFFLINE · Needs: T001 · Limit: 40 min
  - Keys (data-model.md): `Plan.lama_targets`, `Plan.edit_targets`, `Plan.anatomy_target`, `Plan.edit_caption`, `Plan.notes`.
  - Accept: The seven items of "Prompt files must contain" are present; item 6 is only in the on prompt. The off prompt has no example with a filled `lama_targets`. Every example parses as JSON with exactly the five keys, each a string.
- [ ] T006 [P] Write the description prompt `scripts/auto_remove_replace/prompts/describe.txt` from `specs/008-auto-remove-replace/v1-baseline/sysdesc.txt`, to the last paragraph of "Prompt files must contain" in contracts/planner-plan.md
  - Gate: OFFLINE · Needs: T001 · Limit: 20 min
  - Accept: The prompt asks for what the part is, its shape, its size relative to the body, its pose and its skin tone, in 40 to 80 words, with no judgement.
- [ ] T007 Write the graph description `scripts/auto_remove_replace/graph.py` and the public profile `scripts/auto_remove_replace/profile.public.json` from `specs/008-auto-remove-replace/v1-baseline/spec.py`, with no change in the structure of the graph
  - Gate: OFFLINE · Needs: T004, T005, T006 · Limit: 60 min
  - Every machine value is a profile field (data-model.md `Profile.unet`, `Profile.text_encoder`, `Profile.vae`, `Profile.detector_checkpoint`, `Profile.planner_model`, `Profile.photo`, `Profile.anatomy_reference`, `Profile.remove_example`, `Profile.replace_example`). The planner prompt is read from `prompts/planner_on.txt` and the description prompt from `prompts/describe.txt`. Groups follow contracts/workflow-interface.md. The workflow id is one fixed version-4 UUID.
  - Accept: `build.py --check` exits 0. The built graph has the same node types and counts as `tmp/auto-remove-replace/v1-scratch/Auto_Remove_Replace.json`, counted with the subgraph. Third-party instances 4, own instances 3. The subgraph `Civitai · Format saved PNG` is kept. Built with the local profile, every model value equals the v1 value. The public profile has file names without folders and no image name of the owner.
- [ ] T008 [P] Write the run tool `scripts/auto_remove_replace/run.py` to the `run.py` and `save` sections of contracts/tools.md
  - Gate: OFFLINE · Needs: none · Limit: 60 min
  - Record fields (data-model.md): `Verification record.check`, `Verification record.target`, `Verification record.case`, `Verification record.build_sha256`, `Verification record.prompt_id`, `Verification record.status`, `Verification record.seconds`, `Verification record.state`, `Verification record.executed_nodes`, `Verification record.raw_answer`, `Verification record.pass`.
  - Accept: `--dry-run` sends no request. Without `--live`, an address that is not a loopback address exits 2. With a fake HTTP layer in place of the network: a busy queue gives exit code 3 and no queue request; an existing workflow name gives exit code 3 and no save request; `--download TITLE` writes the images of that node to the folder of the records file; `--set` on an input that has a link replaces the link with the value; `--upload PATH` sends one upload request for each call. `--save-workflow` runs only with `--confirm-save` and only for the fixed v2 name. Ruff reports nothing.
- [ ] T009 [P] Write the measurement tool `scripts/auto_remove_replace/measure.py` to the `measure.py` section of contracts/tools.md and research D19
  - Gate: OFFLINE · Needs: none · Limit: 40 min
  - Output fields (data-model.md): `Verification record.changed_px`, `Verification record.changed_outside_px`, `Verification record.changed_outside_pct`, `Verification record.items`, `Verification record.overlap`.
  - Accept: On two made-up 64 by 64 images with a 10 by 10 changed block inside the mask: `changed_px` 100 and 0 outside. With the block outside the grown mask: `changed_outside_pct` 100. Images of different sizes exit 2. Two equal masks give `overlap` 1.0. `--item` with two made-up masks gives the known `before_px` and `after_px`. With `--records` and `--case`, one line with `check` set to `measure` is appended. Ruff reports nothing.
- [ ] T010 Add `--probe` to `scripts/auto_remove_replace/build.py`: the five probe graphs of quickstart.md Parts 2 and 3 (contracts/tools.md)
  - Gate: OFFLINE · Needs: T007 · Limit: 45 min
  - The task may add built-in node types that a probe needs to `scripts/auto_remove_replace/catalogue.json`.
  - Accept: `--probe NAME --api-out PATH` writes an API-format prompt for `1a`, `1b`, `2a`, `2b` and `2c`. Every node of a probe has the kind `builtin`. Probes 2a and 2b take the photo and the detector model from the profile. Another name exits 2. Two builds of one probe give the same bytes. `build.py --check` still exits 0.
- [ ] T011 Write the base tests in `tests/test_auto_remove_replace.py` (research D17)
  - Gate: OFFLINE · Needs: T007, T008, T009, T010 · Limit: 45 min
  - Accept: The acceptance checks of T004 and T007 to T010 are test cases, and the prompt rules of T005 and T006. One more case is the leak test of research D15 on `scripts/auto_remove_replace/`, `docs/auto-remove-replace.*` and `specs/008-auto-remove-replace/`; it reads the local profile when that file exists. At least 14 cases. No test opens a socket. The test command in contracts/tools.md exits 0.
- [ ] T012 Run probes 1a, 1b and 2c of quickstart.md Part 2 on the local test installation and record them in `specs/008-auto-remove-replace/checks.md`
  - Gate: LOCAL · Needs: T008, T010 · Limit: 30 min · Role: verification
  - Accept: Three records in `tmp/auto-remove-replace/records/local.jsonl`. `checks.md` has one row for each probe with expected text, observed text and pass or fail. If 1a or 1b fails, `checks.md` says that the fallbacks of research D8 and D20 apply. If 2c fails, stop and report. The local test installation is stopped.

**Checkpoint**: The v1 graph builds from the repository, and the tools and probes are ready.

---

## Phase 3: User Story 1 - Remove and replace from two short lists without damage (Priority: P1) 🎯 MVP

**Goal**: Every listed item goes to the generative edit as loaded. Every visible instance is included. Empty text counts as empty.

**Independent Test**: The story tests pass and `build.py --check` exits 0. In the built graph, the fill target text is a constant empty string while the fill switch is off.

### Tests for User Story 1

- [ ] T013 [US1] Add the route and content tests to `tests/test_auto_remove_replace.py`
  - Gate: OFFLINE · Needs: T011 · Limit: 40 min
  - Accept: Cases for: the fill switch is off as built (data-model.md `Owner inputs.fill_clutter`); the fill target switch has a constant empty string on its off side; with the switch off the edit target text is the join of both target keys; each target text is tested with the pattern `[^\s,]`; no output node is upstream of a lazy switch on a detector or planner path; the fill switch selects between the two planner prompt files. The new cases fail before T014 and T015.

### Implementation for User Story 1

- [ ] T014 [US1] Add the route rule to `scripts/auto_remove_replace/graph.py`: rows 1, 2, 4 and 12 of the Design table in plan.md
  - Gate: OFFLINE · Needs: T013 · Limit: 50 min
  - Fields (data-model.md): `Owner inputs.photo`, `Owner inputs.remove_list`, `Owner inputs.replace_list`, `Owner inputs.fill_clutter`, `Plan.lama_targets`, `Plan.edit_targets`, `Plan.edit_caption`, `Plan.notes`, `Lanes.has_content`.
  - Accept: The first four cases and the last case of T013 pass. `build.py --check` exits 0. Third-party instances 4, own instances 3.
- [ ] T015 [US1] Add the edit lane's found test to `scripts/auto_remove_replace/graph.py`: rows 5 and 13 of the Design table
  - Gate: OFFLINE · Needs: T014 · Limit: 50 min
  - Fields (data-model.md): `Lanes.Edit`, `Lanes.found`, `Lanes.stage2_active`, `Lanes.edit_area`. The grow and the blur start at the values in `Lanes.Edit` and research D10.
  - Accept: All cases of T013 pass. The box list of the edit lane goes through a lazy switch before its preview. `build.py --check` exits 0.

**Checkpoint**: As loaded, no item can reach the fast fill.

---

## Phase 4: User Story 2 - A run that edits nothing is never mistaken for a result (Priority: P1)

**Goal**: A run with nothing to edit is saved with `NOT_EDITED` in its name and gives its reason. The planner's raw answer is always shown.

**Independent Test**: The story tests pass. In the built graph, the save node's file prefix comes from a switch on `edited`, and the two prefixes are the ones in data-model.md.

### Tests for User Story 2

- [ ] T016 [US2] Add the state and status tests to `tests/test_auto_remove_replace.py`
  - Gate: OFFLINE · Needs: T015 · Limit: 40 min
  - Accept: Cases for: the two file prefixes equal data-model.md `Run state.EDITED` and `Run state.NOT_EDITED`, in constants with the titles `Prefix: edited` and `Prefix: not edited`; the save node's prefix input is linked from a switch on `Lanes.edited`; `Lanes.edited` has three inputs with the titles `Lane active: fast fill`, `Lane active: edit` and `Lane active: anatomy`; no path from a lane to `Lanes.edited` passes `Plan.usable`; the status texts equal the texts in contracts/workflow-interface.md, with the edit lane's "found none" line; the raw answer preview exists and is after the switch on `Owner inputs.asked`; the working size is 2.0 as built (`Owner inputs.working_megapixels`); the size line is selected by `Lanes.reduced`. The new cases fail before T017 and T018.

### Implementation for User Story 2

- [ ] T017 [US2] Add the `asked` gate and the raw answer preview to `scripts/auto_remove_replace/graph.py`: rows 5a and 11 of the Design table
  - Gate: OFFLINE · Needs: T016 · Limit: 40 min
  - Fields (data-model.md): `Owner inputs.asked`.
  - Accept: The planner is on the true side of a lazy switch on `Owner inputs.asked`. The previews "Planner: raw answer" and "Planner: notes" exist with the titles of contracts/workflow-interface.md. `build.py --check` exits 0.
- [ ] T018 [US2] Add the run state to `scripts/auto_remove_replace/graph.py`: rows 9, 10, 16 and 17 of the Design table
  - Gate: OFFLINE · Needs: T017 · Limit: 50 min
  - Fields (data-model.md): `Run state.EDITED`, `Run state.NOT_EDITED`, `Lanes.edited`, `Lanes.reduced`, `Owner inputs.working_megapixels`, `Plan.usable`. Status texts: contracts/workflow-interface.md. The order of the tests is the diagram in data-model.md, section 4.
  - In this task the inputs `Lane active: fast fill` and `Lane active: anatomy` are constants that are off. T020, T021 and T023 replace them.
  - Accept: All cases of T016 pass. Each of the three NOT_EDITED reasons has its own text. `build.py --check` exits 0.

**Checkpoint**: User stories 1 and 2 are complete without a server. This is the MVP at the offline level.

---

## Phase 5: User Story 3 - Anatomy from a reference image (Priority: P2)

**Goal**: Anatomy has its own target, its own larger area, a shown description, and a painted-area option.

**Independent Test**: The story tests pass. With the anatomy switch off, every path from an output to the reference image passes through the on side of a lazy switch on `anatomy_on`.

### Tests for User Story 3

- [ ] T019 [US3] Add the anatomy tests to `tests/test_auto_remove_replace.py`
  - Gate: OFFLINE · Needs: T018 · Limit: 40 min
  - Accept: Cases for: the key `anatomy_target` is extracted (data-model.md `Plan.anatomy_target`); the automatic area has the grow of `Lanes.Anatomy, automatic`; the anatomy lane's box list goes through a lazy switch before its preview; the description preview is after a lazy switch on `Owner inputs.anatomy_on`; every path from an output to the reference image passes through the on side of a lazy switch on `Owner inputs.anatomy_on`; the painted switch is off as built (`Owner inputs.use_painted_area`); the painted mask is resized with `match size`; the anatomy area is joined to `Lanes.edit_area`; `Lane active: anatomy` is not a constant and takes both anatomy lanes. The new cases fail before T020 and T021.

### Implementation for User Story 3

- [ ] T020 [US3] Add the automatic anatomy lane to `scripts/auto_remove_replace/graph.py`: rows 5, 6, 8 and 11 of the Design table
  - Gate: OFFLINE · Needs: T019 · Limit: 50 min
  - Fields (data-model.md): `Owner inputs.anatomy_on`, `Owner inputs.anatomy_reference`, `Owner inputs.anatomy_note`, `Plan.anatomy_target`, `Lanes.Anatomy, automatic`.
  - Accept: Every case of T019 that does not name the painted area passes. The active value of the automatic lane replaces the constant `Lane active: anatomy`. The preview "Anatomy description" exists. `build.py --check` exits 0.
- [ ] T021 [US3] Add the painted-area option to `scripts/auto_remove_replace/graph.py`: row 7 of the Design table
  - Gate: OFFLINE · Needs: T012, T020 · Limit: 50 min
  - Fields (data-model.md): `Owner inputs.use_painted_area`, `Lanes.Anatomy, painted`. Use the empty test of research D8 if probe 1 passed in `specs/008-auto-remove-replace/checks.md`; otherwise use its fallback and say so in a comment.
  - Accept: All cases of T019 pass. The active value of the painted lane is joined into `Lane active: anatomy`. The status line has the text "Anatomy did not run" of contracts/workflow-interface.md. `build.py --check` exits 0.

**Checkpoint**: The anatomy lane is complete without a server.

---

## Phase 6: User Story 4 - Optional fast fill for background clutter (Priority: P2)

**Goal**: With the switch on, the fill runs only in its area, is pasted back through its mask, and never paints on a person or an animal.

**Independent Test**: The story tests pass. In the built graph, the mask of the paste-back node is the fill area after the guard is subtracted.

### Tests for User Story 4

- [ ] T022 [US4] Add the fill and guard tests to `tests/test_auto_remove_replace.py`
  - Gate: OFFLINE · Needs: T021 · Limit: 40 min
  - Accept: Cases for: the fill lane has the grow of data-model.md `Lanes.Fill`; a paste-back node with position 0, 0 and no resize takes the working image, the fill output and the guarded fill area; `Lane active: fast fill` is not a constant; the status has the fast fill's "found none" line of contracts/workflow-interface.md; the guard text is `person:8, animal:8`; the guard area is grown by 16 pixels and subtracted (`Lanes.guard_area`); the guard is on the true side of a lazy switch on `Lanes.stage1_active`; the status has the guard text for `Lanes.guard_cut`. The new cases fail before T023 and T024.

### Implementation for User Story 4

- [ ] T023 [US4] Add the fill lane's found test, its status line and its paste-back to `scripts/auto_remove_replace/graph.py`: rows 3, 5 and 17 of the Design table
  - Gate: OFFLINE · Needs: T022 · Limit: 50 min
  - Fields (data-model.md): `Lanes.Fill`, `Lanes.stage1_active`.
  - Accept: The first four cases of T022 pass. The active value of the fill lane replaces the constant `Lane active: fast fill`. `build.py --check` exits 0. Third-party instances are still 4.
- [ ] T024 [US4] Add the guard for people and animals to `scripts/auto_remove_replace/graph.py`: row 15 of the Design table (research D20)
  - Gate: OFFLINE · Needs: T012, T023 · Limit: 50 min
  - Fields (data-model.md): `Lanes.guard_area`, `Lanes.guard_cut`. Use the empty test for `Lanes.guard_cut` if probe 1 passed in `specs/008-auto-remove-replace/checks.md`; otherwise use the fallback of research D20.
  - Accept: All cases of T022 pass. `build.py --check` exits 0.

**Checkpoint**: All four behaviour stories are complete without a server.

---

## Phase 7: User Story 5 - The work is kept, repeatable and leaves the old files alone (Priority: P3)

**Goal**: The example workflow and its guide are in the repository, and the build repeats.

**Independent Test**: Two builds from the repository are identical, and no committed file holds a machine value.

### Tests for User Story 5

- [ ] T025 [US5] Add the repeat and safety tests to `tests/test_auto_remove_replace.py`
  - Gate: OFFLINE · Needs: T024 · Limit: 30 min
  - Accept: Cases for: two builds of the real graph give the same bytes; the id is the fixed version-4 UUID; every node type that is not in the v1 graph has the kind `builtin` or `frontend` in `catalogue.json` (FR-024); third-party instances 4 and own instances 3, counted with the subgraph; no input of `Lanes.edited` is a constant; the model, guider, scheduler, sampler, reference, size-rule and restore-step values equal the column "v1 and v2" of the table in research D11 (FR-009). The test command exits 0.

### Implementation for User Story 5

- [ ] T026 [US5] Build the example workflow `docs/auto-remove-replace.json` with the public profile and record it in `specs/008-auto-remove-replace/checks.md`
  - Gate: OFFLINE · Needs: T025 · Limit: 20 min
  - Accept: `build.py --check` exits 0. The steps of quickstart.md Part 1 give three equal fingerprints. `checks.md` has the sha256 and the node, link, third-party and own counts.
- [ ] T027 [P] [US5] Write the guide `docs/auto-remove-replace.md` without measured results
  - Gate: OFFLINE · Needs: none · Limit: 45 min
  - Accept: It has: how to use the workflow, with the controls and status texts of contracts/workflow-interface.md; what a `NOT_EDITED` file means; the limits in research D6, D9, D21 and D23; the two intended differences from the owner's Ideogram 4.6 edit workflows in research D11 (FR-009); the corrections of the v1 statements from adversarial-review.md (FR-027); a contributor section with the commands of contracts/tools.md. No image, address or machine value.

**Checkpoint**: Everything that needs no server is complete.

---

## Phase 8: Checks before the window

**Purpose**: The check prompts, the file check, and a rehearsal of every live job, so that the window is short.

- [ ] T028 [P] Write the test-image prompts `scripts/auto_remove_replace/prompts/test_images.json` (research D21)
  - Gate: OFFLINE · Needs: none · Limit: 30 min
  - Accept: Three entries, `b`, `c` and `r`. Each has a prompt and a list of what the image must contain with counts. `b`: at least three people who each wear sunglasses, and three free-standing objects. `c`: one person with one worn item, one item with several instances, and three free-standing objects. `r`: one harmless body part on a plain background. Valid JSON.
- [ ] T029 Add `--test-image` to `scripts/auto_remove_replace/build.py` and its test case to `tests/test_auto_remove_replace.py` (contracts/tools.md)
  - Gate: OFFLINE · Needs: T026, T028 · Limit: 40 min
  - Accept: `--test-image b --api-out PATH` writes an API-format prompt with the model, text encoder, guider, scheduler and sampler values of research D11, an `EmptyFlux2LatentImage` of 1024 by 1024 in place of the references, and no restore step. The prompt of entry `b` goes to the text encoder unchanged. Model file names come from the profile. The save prefix is `Ideogram 4.6/AutoEdit_check`. The test command exits 0.
- [ ] T030 Add `--planner-only`, `--with-check-outputs` and `--measure N` to `scripts/auto_remove_replace/build.py`, and their cases to `tests/test_auto_remove_replace.py` (contracts/tools.md, "Check outputs")
  - Gate: OFFLINE · Needs: T029 · Limit: 60 min
  - Accept: The UI-format file has no node whose title starts with `CHECK` or `MEASURE`, and its bytes do not change. With `--with-check-outputs`, the API-format prompt has the seven `CHECK` outputs of the contract. Every `CHECK` output takes its input from the output of a lazy switch or from a node that runs in every run. `--measure 3` adds three slots, each with `MEASURE phrase n`, `MEASURE n before` and `MEASURE n after`. The `--planner-only` prompt has no detector, no fill and no sampler node. The test command exits 0.
- [ ] T031 Check the built file and open it in the page of the local test installation; record the result in `specs/008-auto-remove-replace/checks.md` (plan B6, quickstart.md Part 2 "Page")
  - Gate: LOCAL · Needs: T026 · Limit: 40 min · Role: verification
  - Accept: Link integrity passes. No node pair overlaps by more than 30%. Every node is in a group. The file opens, and every missing node type is one of the six that are not built-in (data-model.md, section 6). The differences from files that the ComfyUI page saves are listed. If no browser helper is available, record "page not checked" and finish the other checks. The local test installation is stopped.
- [ ] T032 Build the API prompt for every job of quickstart.md Parts 3 to 7 into `tmp/auto-remove-replace/api/`, run each with `run.py --dry-run`, make the painted copy of photo A, and write the ordered job list `tmp/auto-remove-replace/window.md`
  - Gate: OFFLINE · Needs: T030 · Limit: 60 min
  - Probes 2a and 2b come from `--probe`. Probe 3 is the full prompt with both boxes set empty by `--set`. Planner calls come from `--planner-only`. Full runs come from `--with-check-outputs`, with the measurement slots that quickstart.md names. Every full run sets the two prefixes to the check names of contracts/tools.md.
  - Accept: 48 jobs in this order: 3 test images, 3 probes, 20 planner calls, 8 safety runs, 3 guard runs, 7 coverage runs, 4 anatomy runs. Every dry run exits 0 and sends no request. Each line of `window.md` has the case id, the command and the pass rule from quickstart.md. S3 has no measurement slot. The line of the item with several instances is singular in C1 and C3 and plural in C2 and C4. Both boxes are empty in A1 to A4. Every list line in the cases is one short line with no position word (SC-007). The painted copy `tmp/auto-remove-replace/autoedit-check-a-painted.png` is photo A, read with GET, with alpha 0 inside one rectangle that the dispatcher gives in pixels and alpha 255 elsewhere. The upload names are `autoedit-check-b.png`, `autoedit-check-c.png`, `autoedit-check-r.png` and `autoedit-check-a-painted.png`.
- [ ] T033 The owner names one time window for the live checks and approves the four uploads by name; record both in `specs/008-auto-remove-replace/checks.md` (FR-026)
  - Gate: OWNER · Needs: T031, T032
  - Accept: `checks.md` has the start and the end of the window as the owner gave them, and the four upload names that the owner approved.

---

## Phase 9: Live window (one approved window, one job at a time)

**Purpose**: The measured checks on the owner's server, in the order of `tmp/auto-remove-replace/window.md`.

**⚠️ CRITICAL**: Every task here needs T033. If T037 or T038 fails, the window stops and the result goes to the architect. All records go to `tmp/auto-remove-replace/records/live.jsonl`.

- [ ] T034 Make the three test images, have the caller view them, and upload each once; records in `tmp/auto-remove-replace/records/live.jsonl` (quickstart.md Part 3, steps 1 and 2)
  - Gate: SERVER-RUN, SERVER-WRITE · Needs: T033 · Limit: 20 min · Role: verification
  - Accept: Three runs with status success. The caller confirms that each image shows the contents listed in `test_images.json`; an image that does not is made again once. Three uploads under the names of T032, none of which existed before. The number of workflows on the server is unchanged.
- [ ] T035 Run the live probes 2a, 2b and 3; records in `tmp/auto-remove-replace/records/live.jsonl` (quickstart.md Part 3)
  - Gate: SERVER-RUN · Needs: T034 · Limit: 15 min · Role: verification
  - Accept: Each probe gives the expected text of the quickstart table. If 2a or 2b fails, stop the window and report. If probe 3 gives no executed-node list, record that.
- [ ] T036 [US1] Run the planner check, 20 calls; records in `tmp/auto-remove-replace/records/live.jsonl` (quickstart.md Part 4)
  - Gate: SERVER-RUN · Needs: T035 · Limit: 20 min · Role: verification
  - Accept: The five checks of contracts/planner-plan.md (SC-003). The 20 raw answers are in the records.
- [ ] T037 [US1] Run safety cases S1 (three runs), S3 and S7; records in `tmp/auto-remove-replace/records/live.jsonl` (quickstart.md Part 5)
  - Gate: SERVER-RUN · Needs: T036 · Limit: 20 min · Role: verification
  - Accept: The pass rules of S1, S3 and S7 (SC-001, SC-009, FR-029). The three S1 results are downloaded for the caller to view.
- [ ] T038 [US2] Run safety cases S2, S4, S5 and S6; records in `tmp/auto-remove-replace/records/live.jsonl` (quickstart.md Part 5)
  - Gate: SERVER-RUN · Needs: T037 · Limit: 15 min · Role: verification
  - Accept: The pass rules of S2, S4, S5 and S6 (SC-002). Each NOT_EDITED file has 0 changed pixels.
- [ ] T039 [US4] Run guard case G1, three runs; records in `tmp/auto-remove-replace/records/live.jsonl` (quickstart.md Part 5)
  - Gate: SERVER-RUN · Needs: T038 · Limit: 15 min · Role: verification
  - Accept: The pass rule of G1 (SC-011): 0 changed pixels in the guard area in the fill step, 3 of 3. The three G1 results are downloaded for the caller to view.
- [ ] T040 [US1] Run coverage cases C1 to C4; records in `tmp/auto-remove-replace/records/live.jsonl` (quickstart.md Part 6)
  - Gate: SERVER-RUN · Needs: T039 · Limit: 25 min · Role: verification
  - Accept: The pass rules of C1 to C4 (SC-004, SC-005, FR-004). Every record has its duration.
- [ ] T041 [US4] Run coverage cases C5 to C7 with the fast fill on; records in `tmp/auto-remove-replace/records/live.jsonl` (quickstart.md Part 6)
  - Gate: SERVER-RUN · Needs: T040 · Limit: 20 min · Role: verification
  - Accept: The pass rules of C5 to C7 (FR-007, FR-008). C7 gives the changed pixels outside the fill area before and after the paste-back; after is 0.
- [ ] T042 [US3] Run anatomy cases A1 to A4 with one upload of the painted test photo; records in `tmp/auto-remove-replace/records/live.jsonl` and crops in `tmp/auto-remove-replace/crops/` (quickstart.md Part 7)
  - Gate: SERVER-RUN, SERVER-WRITE · Needs: T041 · Limit: 30 min · Role: verification
  - Accept: The pass rules of A1 to A4 (SC-006: 3 of 3 for A1 to A3, and the A4 rule). The upload name did not exist before. Three boundary crops at twice the size are saved for A1 to A3.

**Checkpoint**: Every measured check has a record.

---

## Phase 10: Decision

**Purpose**: The checked evidence becomes an accept or correct decision.

- [ ] T043 The caller views the S1 and G1 results and the boundary crops, and writes the totals for every success criterion into `specs/008-auto-remove-replace/checks.md`
  - Gate: CALLER · Needs: T042
  - Accept: One row for each of SC-001 to SC-009 and SC-011, with the measured value, the pass rule and pass or fail. SC-009 is judged on S3. One row for the halo view (FR-019). No image, no address and no raw answer is in the file.
- [ ] T044 The separate architect decides from `specs/008-auto-remove-replace/checks.md`: accept, or one tuning round
  - Gate: ARCHITECT (a separate agent on the large model) · Needs: T043
  - Accept: The decision and its reasons are appended to `checks.md`. A tuning round changes only the two grows and the blur in `graph.py`, inside the limits of research D10, then repeats T026, T037, T038 and T039 in a new window that the owner names. At most two rounds.

---

## Phase 11: User Story 5 delivery - the accepted build on the server

**Purpose**: The accepted build goes to the server under its new name, and the owner checks it in the page.

- [ ] T045 [US5] Save the accepted build, made with the local profile, on the server under the v2 name; record the result in `specs/008-auto-remove-replace/checks.md` (quickstart.md Part 9, contracts/tools.md "save")
  - Gate: SERVER-WRITE · Needs: T044 with an accept decision, and the owner's approval of the save · Limit: 15 min
  - Accept: The server copy's sha256 equals the checked build's. The server has one more workflow than before. The v1 fingerprint is unchanged. If the name exists, the task stops and saves nothing (FR-020, FR-021, SC-008).
- [ ] T046 [US5] The owner opens v2 in the ComfyUI page and confirms SC-010; record it in `specs/008-auto-remove-replace/checks.md`
  - Gate: OWNER · Needs: T045
  - Accept: The owner's statement that the file loads, that no nodes overlap and that every node is in a group.

---

## Phase 12: Polish & Cross-Cutting Concerns

**Purpose**: The record is completed and the quality gate passes.

- [ ] T047 [P] Add the measured results to the guide `docs/auto-remove-replace.md`
  - Gate: OFFLINE · Needs: T044 · Limit: 30 min
  - Accept: Every success criterion has its measured value from `checks.md`. The probe results and any fallback in use are stated. The limits section is still true.
- [ ] T048 [P] Add the entry to `CHANGELOG.md` and one link to the guide in `README.md`
  - Gate: OFFLINE · Needs: T044 · Limit: 15 min
  - Accept: A dated entry in the style of the file, with a reference to `specs/008-auto-remove-replace/`. One link in the README.
- [ ] T049 Run `./scripts/verify-quality.sh` and the test command, and correct what they report in `scripts/auto_remove_replace/`
  - Gate: OFFLINE, then REPO-COMMIT when the owner asks · Needs: T047, T048 · Limit: 30 min
  - Accept: Both commands pass. The main checkout shows the same entries as before the task. No commit is made without the owner's request.

---

## Orchestration

The coordinator runs one wave at a time. A wave starts when its entry is true. A wave ends when its exit check is true for every task in it.

| Wave | Tasks | Order | Entry | Exit check | Hand back to the caller |
|---|---|---|---|---|---|
| 1 | T001, T002, T003 | Parallel | None | Each accept line, from the worker's evidence | No |
| 2 | T004 to T012 | T004 with T005, T006, T008 and T009 in parallel; then T007, T010, T011 and T012 in order | Wave 1 | The test command exits 0. `build.py --check` exits 0. The three probes are in `checks.md`. | Yes. The probe results decide two fallbacks. |
| 3 | T013, T014, T015 | In order | Wave 2 | The test command and `build.py --check` exit 0 | No |
| 4 | T016, T017, T018 | In order | Wave 3 | The same | No |
| 5 | T019, T020, T021 | In order | Wave 4 | The same | No |
| 6 | T022, T023, T024 | In order | Wave 5 | The same | No |
| 7 | T025, T026, T027 | T025 then T026; T027 in parallel | Wave 6 | The same, and three equal fingerprints | No |
| 8 | T028 to T032 | T028 first; then T029, T030 and T032 in order; T031 in parallel with them | Wave 7 | 48 dry runs exit 0. `window.md` is complete. | Yes. Stop. T033 is the owner's. |
| 9 | T034 to T042 | In order, one job at a time | T033 is recorded, and the caller says that the window is open | One record for each job | Yes, at T034 for the caller's view of the images, and at every stop condition |
| 10 | T043, T044 | The caller, then the architect | Wave 9 | The decision is in `checks.md` | Not the coordinator's wave |
| 11 | T045, T046 | In order | An accept decision and the owner's approval of the save | The accept lines | Yes, before T045 |
| 12 | T047, T048, T049 | T047 and T048 in parallel, then T049 | Wave 10 | Both commands of T049 pass | Yes. A commit needs the owner's request. |

Rules for the coordinator:

- It gives each worker the task text, the roles and worker contract above, and the design documents by path.
- At the exit of waves 2 to 8 it starts one verification worker that runs the test command and `build.py --check` and returns the output.
- It records the model that it asked for. The caller reads the model that ran from the host's record.
- It opens no gate. OWNER, CALLER, ARCHITECT, SERVER-WRITE and REPO-COMMIT belong to the people and roles that their names give. SERVER-RUN is open only after the caller says so.
- When a task is incomplete after its retry, it stops the tasks that depend on it, finishes the tasks that do not, and hands back.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies. T001 first if only one worker is free: it moves the v1 sources into the feature folder.
- **Foundational (Phase 2)**: Needs Setup. Blocks every story.
- **User stories (Phases 3 to 7)**: Sequential, because each story adds to `graph.py` and to the one test file. Order: US1, US2, US3, US4, US5.
- **Checks before the window (Phase 8)**: Needs Phase 7, except T028, which can start at any time.
- **Live window (Phase 9)**: Needs T033. Strictly in order.
- **Decision (Phase 10)**, **Delivery (Phase 11)** and **Polish (Phase 12)**: After the window. Phases 11 and 12 do not depend on each other.

### User Story Dependencies

- **US1 (P1)**: After Foundational.
- **US2 (P1)**: After US1. Its state reads the edit lane's found test.
- **US3 (P2)**: After US2. It replaces one constant input of the run state. T021 also needs the probe result of T012.
- **US4 (P2)**: After US3, because both edit `graph.py`. It replaces the other constant input of the run state. T024 also needs T012.
- **US5 (P3)**: After US4. It builds and records the complete graph.

### Critical path

T001, T003 → T004 → T007 → T010 → T011 → T013 → T014 → T015 → T016 → T017 → T018 → T019 → T020 → T021 → T022 → T023 → T024 → T025 → T026 → T029 → T030 → T032 → T033 → T034 to T042 → T043 → T044 → T045 → T046.

### Parallel Opportunities

- T001, T002 and T003 together.
- T005, T006, T008 and T009 beside T004.
- T027 and T028 at any time: each writes its own file.
- T031 beside T029, T030 and T032.
- T047 and T048 together, beside T045.

---

## Parallel Example: Setup and Foundational

```text
# Wave 1, three workers:
Task: "T001 Keep the v1 sources in specs/008-auto-remove-replace/v1-baseline/"
Task: "T002 Write tmp/auto-remove-replace/profile.local.json"
Task: "T003 Write scripts/auto_remove_replace/catalogue.json"

# Wave 2, first step, five workers (T004 leads the critical path):
Task: "T004 Write scripts/auto_remove_replace/build.py"
Task: "T005 Write the planner prompts in scripts/auto_remove_replace/prompts/"
Task: "T006 Write scripts/auto_remove_replace/prompts/describe.txt"
Task: "T008 Write scripts/auto_remove_replace/run.py"
Task: "T009 Write scripts/auto_remove_replace/measure.py"

# At any time, beside the waves:
Task: "T027 Write docs/auto-remove-replace.md"
Task: "T028 Write scripts/auto_remove_replace/prompts/test_images.json"
```

---

## Implementation Strategy

### MVP First (User Stories 1 and 2)

1. Complete Phase 1 and Phase 2 (waves 1 and 2).
2. Complete Phase 3 and Phase 4 (waves 3 and 4). Both stop-level defects of v1 are then closed in the graph and proven by tests without a server.
3. **STOP and VALIDATE**: the test command and `build.py --check`.

### Incremental Delivery

1. Add US3, then US4, then US5 (waves 5 to 7). After each story, the test command and `build.py --check` pass.
2. Wave 8 rehearses every live job.
3. One live window checks all stories. The checks for the two P1 stories run first, and a failure there stops the window.
4. The architect decides. The owner approves the save.

---

## Notes

- [P] tasks write different files and have no open dependency.
- One writer for each path at a time. `graph.py`, `build.py` and the test file are written by one task after another.
- Tests are written first and fail before their implementation tasks.
- Nothing is committed until the owner asks (T049).
- Nothing on the server is deleted or overwritten.
