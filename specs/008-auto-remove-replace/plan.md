# Implementation Plan: Auto Remove-Replace v2

**Branch**: `20261213-193306-auto-remove-replace` | **Date**: 2026-12-13 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/008-auto-remove-replace/spec.md`

**Note**: This plan folds in the corrective design and the task breakdown from [adversarial-review.md](adversarial-review.md). Where the research for this plan read source that the review had not read, the plan follows the research and says so.

## Summary

v1 of the workflow was not accepted. Its shipped example erased a person's eyes, and an unusable planner answer was saved as a finished edit. v2 is a corrected copy that is built from sources in this repository.

The approach, from [research.md](research.md):

1. A switch makes the fast fill an explicit choice. It is off as loaded, and the graph enforces that, not the prompt (D2).
2. The fill output is pasted back through its mask with a built-in node, so that nothing outside the mask changes (D3).
3. Built-in nodes test whether each group of targets has content and whether the detector found anything. A run that edits nothing is saved with `NOT_EDITED` in its name and a status line (D4, D6, D7).
4. The planner's raw answer and the anatomy description are shown (D7).
5. Anatomy has its own planner key, its own detector and a larger area, with a switch that takes an area painted on the photo (D8, D9).
6. No own node changes and no third-party package is added (D12, D13).
7. The generator, prompts, tests and measured results are kept in this repository, with machine values in a profile outside it (D14 to D16).
8. With the fill on, detected people and animals are removed from the fill area, whatever the planner answers (D20).
9. The result stays at the working size, as in v1. The status line gives both sizes when the result is smaller than the photo (D23).
10. The extra test images are generated. Checks that need no model run on the local test installation. Live checks run in one window that the owner names (D21, D22).

Items 8 to 10 come from the clarification session of 2026-12-13 in the spec.

## Technical Context

**Language/Version**: Python 3.11 or later for the generator and tools. The workflow is ComfyUI UI-format JSON for ComfyUI 0.48.2.

**Primary Dependencies**: Python standard library for the generator and the run tool. Pillow and numpy for the measurement tool only, supplied at run time with `uv run --no-project --with pillow --with numpy`. On the server: the built-in nodes of ComfyUI 0.48.2, the own packages `llama_cpp_chat` and `spark_civitai_export`, and the two third-party packages that v1 already uses (crop, paste and blur from one; the fast fill from the other).

**Storage**: Files only. Sources under `scripts/auto_remove_replace/`. The example workflow under `docs/`. The local profile and all run outputs in an ignored folder outside version control.

**Testing**: `unittest`, run with `uv run --no-project python -m unittest discover -s tests -p test_auto_remove_replace.py`. These tests need no server. Server checks are the scenarios in [quickstart.md](quickstart.md).

**Target Platform**: The owner's ComfyUI 0.48.2 server (Linux, one graphics card with 31.4 GiB), reached only through its web interface over HTTPS with a self-signed certificate. The generator runs on any Linux machine with `uv`.

**Project Type**: A ComfyUI workflow, with a command-line generator and check tools.

**Performance Goals**: A run with one edit area and loaded models finishes in 60 seconds or less (SC-009). v1 runs took 12.2 to 100.8 seconds; the two long runs loaded models.

**Constraints**:

- No shell on the server and no browser connection for agents. Only the owner can open the ComfyUI page.
- Checks that need no model run on the local test installation. All other runs use one time window that the owner names, run one at a time, and stop when a job that is not theirs is on the queue (FR-026).
- Nothing on the server is deleted or overwritten. v1 stays as it is (FR-020, FR-021).
- No address, machine path, model folder name, photo or run output in the repository (FR-023).
- Work happens in a separate worktree. The main checkout and its uncommitted work are not touched.

**Scale/Scope**: One workflow of about 120 nodes (v1 has 75). Four scripts, two data files, four prompt files, one test file, one guide. Verification on the owner's server: 3 image generations, 3 probe graphs, 20 planner calls and 22 full runs, 48 jobs in one window. Measurement runs inside those jobs and adds none. Four checks run on the local test installation.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Status | How this feature complies |
|---|---|---|
| I. Vendored repo is source of truth | PASS | No custom node changes. The workflow's sources are in this repository first; the server copy is an output. |
| II. Explicit upstream refresh only | PASS | No upstream refresh. The third-party packages are used at their installed versions. |
| III. Safe daily operation, single entry point | PASS | No new daily command and no change to `comfygo`. The generator and tools are contributor tools and are documented as such. The save step refuses to overwrite. |
| IV. Patch durability | N/A | No patch to ComfyUI or comfy-cli. |
| V. Public repo and secret safety | PASS | Machine values come from a profile outside the repository and from `COMFYUI_URL`. A test fails if a committed file holds an address, a home path, an image name of the local profile or a local value with a folder (D15, D17). |
| VI. uv first | PASS | Every command in the plan, quickstart and guide uses `uv run --no-project`. |
| VII. Verifiable sync and restart | PASS | The build has `--check`. The run tool has `--dry-run`. No node changes, so no restart. The guide tells the owner to refresh the browser tab. |
| VIII. Changelog | PASS | A `CHANGELOG.md` entry is part of the last phase. |
| IX. Branch protection and safety nets | PASS | The work is on its own branch and goes to `main` by pull request after `./scripts/verify-quality.sh` passes. |

**Result before research**: PASS, no violations.

**Result after design**: PASS, no violations. The profile (D15) adds one concept. It is required by principle V and is not a deviation.

## Project Structure

### Documentation (this feature)

```text
specs/008-auto-remove-replace/
├── spec.md
├── plan.md                   # This file
├── research.md               # Phase 0: decisions D1 to D23
├── data-model.md             # Phase 1: inputs, plan, lanes, run state, records
├── quickstart.md             # Phase 1: probes and check scenarios
├── adversarial-review.md     # The review of v1 that this feature answers
├── contracts/
│   ├── planner-plan.md       # The planner's answer and the prompt rules
│   ├── workflow-interface.md # What the owner sees and sets in the workflow
│   └── tools.md              # Commands, exit codes and record formats
├── checklists/
│   └── requirements.md
├── v1-baseline/              # Created in phase A: the four v1 source files and a README
└── tasks.md                  # Created by /speckit-tasks, not by this command
```

### Source Code (repository root)

```text
scripts/auto_remove_replace/
├── build.py                 # Graph description + profile -> UI-format JSON and API-format prompts (full, probes, planner only, check outputs)
├── graph.py                 # The v2 graph: nodes, links, groups, fixed workflow id
├── catalogue.json           # Reduced node catalogue: only the node types v2 uses, no option lists
├── profile.public.json      # General model names and input names for the example workflow
├── run.py                   # Queues one job at a time on COMFYUI_URL; refuses a busy queue
├── measure.py               # Changed pixels, area outside masks, overlap, item areas
└── prompts/
    ├── planner_off.txt      # Planner rules with the fast fill off
    ├── planner_on.txt       # Planner rules with the fast fill on
    ├── describe.txt         # Anatomy reference description
    └── test_images.json     # Prompts for the two generated test photos and the reference

docs/
├── auto-remove-replace.json # The example workflow, built with the public profile
└── auto-remove-replace.md   # Guide, measured results, corrections of v1 statements

tests/
└── test_auto_remove_replace.py

CHANGELOG.md                 # One entry
README.md                    # One link to the guide
```

**Structure Decision**: The repository already keeps example workflows in `docs/` as a JSON file with a guide, tools in `scripts/`, and `unittest` files in `tests/`. This feature uses those three places and adds one folder, `scripts/auto_remove_replace/`. `AGENTS.md` names no folder for workflow generators, so this is the first one (D14). The v1 files are evidence and stay in the feature folder, where the Python formatter does not run.

## Design

The v1 graph stays as the base. The table lists every change.

| # | Change | Nodes (all built-in unless marked) | Requirement |
|---|---|---|---|
| 1 | Switch `Use fast fill for background clutter`, off as loaded. It selects the planner prompt. | `PrimitiveBoolean`, `ComfySwitchNode` | FR-006 |
| 2 | With the switch off, fill targets are joined into the edit targets and the fill string is forced empty. | `StringConcatenate`, `ComfySwitchNode` | FR-006, FR-007 |
| 3 | The fill output is pasted over the working image through the fill mask. | `ImageCompositeMasked` | FR-008 |
| 4 | "Has content" test for each target string. | `RegexMatch` with `[^\s,]` | FR-005 |
| 5 | "Detector found something" test for each lane. The box list goes through a lazy switch before its preview, so that an empty lane runs no detector. | `ComfySwitchNode`, `PrimitiveBoundingBox`, `PreviewAny`, `StringContains` | FR-010, FR-013 |
| 5a | The planner runs only when something was asked. Its preview is after a lazy switch. | `RegexMatch`, `ComfyOrNode`, `ComfySwitchNode`, `PrimitiveString` | FR-010, SC-009 |
| 6 | New planner key `anatomy_target`, with its own detector and a 48-pixel grow. | `JsonExtractString`, `CLIPTextEncode`, `SAM3_Detect`, `GrowMask` | FR-016 |
| 7 | Switch `Use painted area for anatomy`. The painted mask is resized to the working size and tested for content. | `PrimitiveBoolean`, `ResizeImageMaskNode`, `ComfyNotNode`, `ComfySwitchNode` | FR-017 |
| 8 | The anatomy area is joined to the edit area. | `MaskComposite` | FR-016 |
| 9 | `edited` is true when a lane is active: the fill lane, the edit lane or an anatomy lane. Its three inputs have the node titles `Lane active: fast fill`, `Lane active: edit` and `Lane active: anatomy`. The lane test comes before the plan test, because a painted anatomy area needs no target from the plan. | `ComfyOrNode`, `ComfyAndNode` | FR-010 |
| 10 | The file prefix and the status text depend on `edited`. | `ComfySwitchNode`, `PrimitiveString`, `PreviewAny` | FR-010, FR-011 |
| 11 | Previews of the planner's raw answer and of the anatomy description. | `PreviewAny` | FR-012, FR-015 |
| 12 | Planner prompts: five keys, `phrase:N` for every item with more than one instance, no position words, a worn-item example. | prompt files | FR-003, FR-004, FR-007 |
| 13 | Blend blur 8 pixels in place of 12. Tuned in the checks inside fixed limits. | third-party blur node, unchanged type | FR-019 |
| 14 | Layout: no overlaps, every node in a group, a fixed version-4 workflow id. | generator | SC-008, SC-010 |
| 15 | With the fill on, one more detector pass for people and animals. Its grown area is subtracted from the fill area. The status says when the guard cut a fill target. | `CLIPTextEncode`, `SAM3_Detect`, `GrowMask`, `MaskComposite`, `ResizeImageMaskNode`, `ComfyNotNode` | FR-030, FR-031 |
| 16 | The status line gives the photo's size and the result's size when they differ. The megapixel setting of v1 stays. | `GetImageSize`, `ComfyMathExpression`, `PreviewAny`, `StringConcatenate` | FR-028, FR-029 |
| 17 | The status has one line for each lane that had target text and found no box, in both states. The third NOT_EDITED text is `NOT_EDITED: no target was found.` | `ComfyAndNode`, `ComfyNotNode`, `ComfySwitchNode`, `StringConcatenate` | FR-013 |

Not changed: the Ideogram 4.6 sampling chain and its values (D11), the working size, the three own node instances (one is inside a subgraph), the four third-party instances.

The checks use an API-format prompt with check outputs and measurement slots ([contracts/tools.md](contracts/tools.md)). They are never in the workflow file, and a check output does not make a node run that does not run without it.

Interfaces are in [contracts/](contracts/). Entities and the run state are in [data-model.md](data-model.md).

## Delivery phases and gates

`/speckit-tasks` turns these phases into tasks. Each task goes to one small-model worker and carries the fields in "Task fields" below. A coordinator on `claude-sonnet-5-5` dispatches the tasks in waves and checks the exit check of each wave. The coordinator edits no file.

**Gates**

| Gate | Meaning | Who opens it |
|---|---|---|
| OFFLINE | Reads and writes in the worktree or a scratch folder. Reads the server with GET only. | Open |
| LOCAL | Queues a job on the local test installation. No model and no account. | Open |
| SERVER-RUN | Queues a job on the owner's server. Probes count. | The owner, for one named time window. A tuning round needs a new window. |
| SERVER-WRITE | Uploads one file or saves one new workflow. | The owner: the four check uploads by name together with the time window; the save of v2 separately |
| REPO-COMMIT | Commits in the worktree after the quality gate. No push without a request. | The owner |

**Phase A: sources (OFFLINE)**. A1 to A4 run in parallel. A5 follows them.

| ID | Outcome | Writes | Passes when |
|---|---|---|---|
| A1 | v1 sources kept as evidence | `specs/008-auto-remove-replace/v1-baseline/` | Four files and a README. The README gives each original fingerprint and each committed fingerprint. The only content changes are the six values of D15: the two image names, and the four model values without their folders. |
| A2 | Planner and description prompts, and the prompts for the three test images | `scripts/auto_remove_replace/prompts/` | Every rule in [contracts/planner-plan.md](contracts/planner-plan.md) is present. The off prompt never shows a filled `lama_targets`. The test-image prompts name several people, one item with several instances, one worn item and three free-standing objects, and a harmless reference. |
| A3 | Generator, graph, reduced catalogue, public profile | `build.py`, `graph.py`, `catalogue.json`, `profile.public.json` | `build.py --check` exits 0. Two builds are identical. Third-party instances are 4 and own instances are 3, counted with the nodes inside subgraphs. Every node added to v1 has the kind `builtin` or `frontend`. The probe, planner-only and check-output prompts are written by `build.py`. |
| A4 | Run tool and measurement tool | `run.py`, `measure.py` | `run.py --dry-run` sends no request. `measure.py` gives the known numbers on made-up images. The refusals to queue on a busy server and to save over an existing name pass with a fake HTTP layer. |
| A5 | Tests without a server, and the example workflow | `tests/test_auto_remove_replace.py`, `docs/auto-remove-replace.json` | All tests in D17 pass. Ruff reports nothing for `scripts/auto_remove_replace/`. |

**Phase B: checks**. B0 runs on the local test installation and needs no approval. B1 to B5 run on the owner's server in one window, one job at a time, in this order. B6 needs no server.

| ID | Outcome | Gate | Runs | Passes when |
|---|---|---|---|---|
| B0 | Local checks: probes 1a, 1b and 2c, and the built file opened in the local page | LOCAL | 4 small jobs | Each probe gives the text in [quickstart.md](quickstart.md). The file opens, and every missing node type is one of the six that are not built-in. If probe 1 fails, the fallbacks in research D8 and D20 are applied and the build is made again. |
| B1 | Three test images made and uploaded; live probes 2a, 2b and 3 | SERVER-RUN, SERVER-WRITE | 3 generations, 3 uploads, 3 small jobs | Each image shows what its prompt names (the caller views them). Each probe gives the text in the quickstart. |
| B2 | Planner check | SERVER-RUN | 20 planner-only calls | SC-003 |
| B3 | Safety check and fill-guard check | SERVER-RUN | 8 + 3 full runs | SC-001, SC-002, SC-009, SC-011, and user story 2 scenarios 1 to 3 |
| B4 | Coverage check | SERVER-RUN | 7 full runs | SC-004, SC-005, and the fill-paste check shows 0 changed pixels outside the fill area |
| B5 | Anatomy check (one more upload: a test photo with a painted area) | SERVER-RUN, SERVER-WRITE | 4 full runs | SC-006, with boundary crops at twice the size for the caller to view |
| B6 | File check of the built workflow | OFFLINE | none | Link integrity passes. No overlap above 30%. Every node in a group. The id is a version-4 UUID. Remaining differences from files saved by the ComfyUI page are listed. |

After phase B, the checked evidence goes to the separate architect for an accept or correct decision. At most two rounds of tuning inside the limits of D10 are allowed. Each new build runs B3 again, in a new window that the owner names.

**Phase C: delivery**

| ID | Outcome | Gate | Passes when |
|---|---|---|---|
| C1 | v2 saved on the server under the new name | SERVER-WRITE | The server copy has the fingerprint of the checked build. The server has one more workflow. The v1 fingerprint is unchanged. The save stops if the name exists. |
| C2 | Guide with measured results and the corrections of v1 statements; changelog entry; README link | OFFLINE | The guide has every SC with its measured value. FR-027's corrections are listed. No image and no local value is in the files. |
| C3 | Quality gate and commit | REPO-COMMIT | `./scripts/verify-quality.sh` passes. The main checkout shows the same entries as before. |
| C4 | The owner opens v2 in the ComfyUI page | none (owner) | SC-010 |

**Task fields**. Each task that `/speckit-tasks` writes carries: one objective; role (evidence, implementation or verification) and model (`claude-haiku-5-5`); allowed actions, paths and sources; protected paths; dependency ids; acceptance checks with numbers; required evidence (files written, their fingerprints, and the command output behind each check); a stop condition; a time limit; a retry limit (1 offline, 0 for server runs).

**Protected in every task**: the v1 workflow on the server; every other workflow and input file on the server; the main checkout of this repository and its uncommitted work; `AGENTS.md`, `CLAUDE.md` and the constitution; `spec.md`, `plan.md` and `tasks.md` of every feature; the v1 scratch sources.

**Stop conditions for every task**: a protected path would change; a named input is missing; two runs fail in a row; the queue holds a job that the task did not submit.

**The owner supplies before phase B**: one time window, and with it the approval of the four named check uploads. Nothing else. The test images are generated (D21).

## Complexity Tracking

No constitution violations. No entries.
