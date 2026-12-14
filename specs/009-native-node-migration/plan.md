# Implementation Plan: Native Node Migration

**Branch**: `20261213-201643-native-node-migration` | **Date**: 2026-12-13 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/009-native-node-migration/spec.md`

**Note**: This template is filled in by the `/speckit-plan` command; its definition describes the execution workflow.

## Summary

Rebuild node logic as layouts of built-in ComfyUI nodes, one node type at a time, and prove each layout before it is used.

The approach has three parts:

1. **One record.** `docs/native-migration-record.json` holds every node type of the two maps, its replacement, its test results and its status. The tables in the documents are rendered from it. Names match exactly.
2. **One layout, used twice.** A built-in layout is stored as data in the record. The equivalence test builds its graph from it, and the apply step writes the same layout into a workflow copy. What is tested is what is applied.
3. **Apply on copies, under `comfygo workflow`.** A new `migrate` subcommand rewrites a copy of a saved workflow in the editor format. It reuses the feature 007 checkpoints. Its check sends no workflow to a server.

This feature is the consolidated master for the migration and carries feature 007, which is complete.

## Technical Context

**Language/Version**: Python 3.11+, run through `uv`. No new browser code in the first three user stories.

**Primary Dependencies**: Standard library only for the record and migrate tools (`json`, `argparse`, `hashlib`, `urllib`). `websocket-client` for the equivalence script, supplied by `uv run --with`. Own nodes (User Story 4) use what ComfyUI already provides.

**Storage**: Files. `docs/native-migration-record.json` in Git. Checkpoints in `.comfygo_debug/checkpoints/` (ignored by Git, from feature 007). Workflow copies outside Git.

**Testing**: `pytest` for the record and migrate tools on synthetic workflows, in `custom_nodes/comfygo_model_registry/tests/` (run by `./scripts/verify-quality.sh`). Equivalence tests on a separate test installation (not part of the quality gate). Own-node tests in the root `tests/` folder, as today.

**Target Platform**: Linux workstation. ComfyUI 0.48.2 with frontend 1.61.13 as the test installation, on the loopback address.

**Project Type**: Command-line tooling, ComfyUI custom nodes and documents in one repository.

**Performance Goals**: One apply on one workflow copy ends in less than 5 seconds. No other target.

**Constraints**:

- Commands that contact a server need an explicit address and have no default (FR-007).
- `record` and `migrate` send `GET` requests only. The feature 006 validation is not used, because it sends the workflow to `/prompt`, which queues it.
- No paid generator node runs in a test, and no test signs in (FR-008).
- The original workflow file stays byte-identical (FR-010).
- No private data in the repository; test workflows are synthetic (FR-022).
- Exact class-name matching everywhere (FR-006).

**Scale/Scope**: 94 own node types and 109 third-party node types in the record. 100 saved workflows. First sets: 9 own types (User Story 1) and 12 third-party types (User Story 3).

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Check | Result |
|---|---|---|
| I. Vendored repo is source of truth | Own nodes, the record and the tools are written in this repository. The test installation gets copies. | Pass |
| II. Explicit upstream refresh only | No upstream pull. Third-party packs are not removed or refreshed by this feature. | Pass |
| III. Safe daily operation, single entry point | New user-facing commands are `comfygo workflow record` and `comfygo workflow migrate`. `scripts/native_equivalence.py` is described as a contributor tool only. No destructive step: copies only, checkpoints kept, no node class deleted. | Pass |
| IV. Patch durability | No ComfyUI or comfy-cli patch. | Pass |
| V. Public repo and secret safety | The record holds class names, pack names and counts. No workflow file name, prompt text, model file name, host name or local path. Fixtures are synthetic. | Pass |
| VI. uv first | Every Python command in the documents and tasks uses `uv run` or `comfygo`. | Pass |
| VII. Verifiable sync and restart | `migrate` has `--dry-run` and prints a report. Own-node changes need a backend restart of the test installation; tasks say so. | Pass |
| VIII. Changelog | Each delivered user story adds a `CHANGELOG.md` entry. | Pass |
| IX. Branch protection | Work goes through a dated branch and a pull request. No protection setting changes. | Pass |
| Operational: `UPSTREAMS.tsv` provenance | An own node that starts from upstream code (allowed only after OPEN-2) needs a row and a licence note. No such node is planned before that decision. | Pass |
| Operational: quality gate | `./scripts/verify-quality.sh` before every commit. | Pass |

Post-design re-check (after Phase 1): no change. No violation, so the Complexity Tracking table is empty.

## Project Structure

### Documentation (this feature)

```text
specs/009-native-node-migration/
├── plan.md              # This file (/speckit-plan command output)
├── research.md          # Phase 0 output (/speckit-plan command)
├── data-model.md        # Phase 1 output (/speckit-plan command)
├── quickstart.md        # Phase 1 output (/speckit-plan command)
├── contracts/
│   ├── cli.md
│   └── replacement-record.schema.json
├── checklists/
│   └── requirements.md
└── tasks.md             # Phase 2 output (/speckit-tasks command - NOT created by /speckit-plan)
```

### Source Code (repository root)

```text
custom_nodes/comfygo_model_registry/
├── native_record.py            # NEW: load, check and render the record; built-in node check
├── workflow_migrate.py         # NEW: apply a verified replacement to an editor-format copy
├── workflow_apply.py           # REUSED: checkpoint save, list, restore (feature 007)
├── workflow_diagnose.py        # REUSED: HTTP client and /object_info fetch (feature 006)
├── workflow_cli.py             # CHANGED: `record` and `migrate` subcommands
└── tests/
    ├── test_native_record.py   # NEW
    ├── test_workflow_migrate.py# NEW
    └── fixtures/native_migration/   # NEW: synthetic editor-format workflows

scripts/
├── native_equivalence.py       # CHANGED: tests built from record layouts; --list, --all, --json, --write-record
└── comfy-local                 # CHANGED: dispatch `workflow record` and `workflow migrate`, usage text

docs/
├── native-migration-record.json  # NEW: the record
├── native-migration.md           # NEW: how to use it, status table rendered from the record
├── native-metadata.md            # CHANGED: tables between markers, rendered from the record
├── native-node-survey.md         # CHANGED: tables between markers, rendered from the record
└── development.md                # CHANGED: section "Test installation"

custom_nodes/spark_<name>/        # NEW, User Story 4 only: one package per own-node family
tests/                            # NEW tests for own nodes, as the existing own-node tests

CHANGELOG.md, README.md, AGENTS.md  # CHANGED: entries, link, workflow protocol line
```

**Structure Decision**: Extend the existing `comfygo_model_registry` package and its `comfygo workflow` command group, as features 006 and 007 did. Two new modules, no new package and no new dependency. The record and the rendered documents stay in `docs/`. Own nodes follow the owner's existing `custom_nodes/spark_*` packages.

## Design Notes

- **Seeding the record**: The first version of the record is built once from the two documents as they are: 94 rows from `docs/native-metadata.md` and 109 rows from the verdict table of `docs/native-node-survey.md`. After that, the documents are rendered from the record.
- **Layouts and bypass**: See [research.md](research.md) R2 and R5. A layout with `bypass` set to `skip` leaves a bypassed or muted node in place and reports it.
- **Blocked replacements**: The three provider gate types carry `blocked_by: ["OPEN-1"]`. `migrate` refuses them whatever their test results are (FR-017).
- **Owner tasks**: Checks that need an account, model weights or the live server are tasks for the owner. The task list marks them.
- **Order of work**: Record and test runner first (they block every story). Then User Story 1, which gives results without the apply step. User Story 2 adds the apply step. User Stories 3 to 5 reuse both.

## Complexity Tracking

> **Fill ONLY if Constitution Check has violations that must be justified**

No violations.
