# Research: Native Node Migration

Date: 2026-12-13. Reference versions: ComfyUI 0.48.2, frontend 1.61.13.

Each item gives the decision, the reason and what was not chosen. Facts marked "measured" come from runs on a separate test installation on 2026-12-13. Facts marked "read" come from source code and were not run.

## R1. One record file is the source for all tables

- **Decision**: Keep one JSON file, `docs/native-migration-record.json`. The tables and counts in `docs/native-metadata.md`, `docs/native-node-survey.md` and `docs/native-migration.md` are rendered from it between markers.
- **Rationale**: The first survey table was built by a loose name match and had wrong rows. One checked file with exact class names removes that class of error (FR-006). JSON needs no new dependency.
- **Alternatives considered**: YAML (needs a parser dependency). One file per node type (203 files, harder to review). Tables kept by hand in Markdown (cannot be checked).

## R2. What is tested is what is applied

- **Decision**: A built-in layout is stored once, as data, in the record. The equivalence test builds its API-format graph from that layout. The apply step builds the editor-format nodes from the same layout.
- **Rationale**: If the test graph and the rewrite are written separately, they drift, and a pass says nothing about the rebuilt workflow.
- **Alternatives considered**: Hand-built test graphs plus separate rewrite code (the state of `scripts/native_equivalence.py` today; kept only until the layouts are in the record).

## R3. Rewrite the saved editor format directly, and check without queueing

- **Decision**: The apply step edits the saved workflow JSON: the root graph and every entry of `definitions.subgraphs`. Root links are arrays `[id, origin_id, origin_slot, target_id, target_slot, type]`. Subgraph links are objects with the same six fields by name (read from the example workflows in `docs/`). The check after an apply is structural: no node of the replaced type, every link end exists, every node class exists in `/object_info` of the test installation, and link types match the recorded slot types. The check sends `GET` requests only.
- **Rationale**: Features 006 and 007 work on API-format JSON, and the 006 validation sends the workflow to `/prompt`, which queues it when it is valid. That is not allowed on a live server (FR-007) and is not needed for a structural check. Converting the editor format to the API format in Python would copy the frontend's logic and drift from it.
- **Alternatives considered**: Convert to API format and reuse the 006 validation (queues the workflow; large). Drive the editor from a script for every apply (needs a browser for normal use; kept as an optional check on the test installation).
- **Reuse from 007**: checkpoint save, list and restore in `workflow_apply.py`, and the `comfygo workflow` command group.

## R4. Tests run on a separate test installation with an explicit address

- **Decision**: Every command that contacts a server takes the address as a required argument with no default. The test installation listens on the loopback address only, has no account and no model weights, and holds copies of this repository's node packages taken with `git archive` from the commit under test.
- **Rationale**: CONTRIBUTING.md asks for a separate installation. A default address makes a run against the wrong server easy. The existing default in 006 (`http://127.0.0.1:8188`) is not used by the new commands.
- **Alternatives considered**: The live server in a time window (needs the owner's approval for each run; kept for checks that need weights or an account).
- **Limit**: Of the 7 packs behind the 12 core-only types, 2 are vendored in this repository (`comfyui-kjnodes`, `ComfyUI_Simple_Qwen3-VL-gguf`). The other 5 are not. Their tests are "not run" until the owner approves a download into the test installation.

## R5. Bypass and mute are editor behaviour and must be recorded per replacement

- **Facts (measured and read)**: A bypassed node forwards the first input of the matching type, by slot order, and never reads a switch value. A muted node gives no output. A bypassed `ComfySwitchNode` forwards `on_false`. The provider gate's browser script mutes the generator that is not selected and both generators when the gate is bypassed.
- **Decision**: Each layout states its bypass rule: `keep_mode` (a one-to-one swap keeps the node's mode) or `skip` (the apply step leaves a bypassed or muted node in place and reports it). A layout may add a mapped rule later, after a test for it exists.
- **Alternatives considered**: Always carry the mode onto every node of the layout (wrong for a switch, which forwards `on_false`).

## R6. Experimental built-in nodes

- **Facts (read)**: `ComfySwitchNode` and `BranchNode` are flagged experimental and are the only core nodes with lazy inputs in 0.48.2. `TextGenerate` is deprecated; `TextGenerateV2` exists. The server validates nodes behind a branch that is not selected (measured: an invalid node there rejects the run).
- **Decision**: The record flags each built-in node (FR-004) and stores its input names. `comfygo workflow record builtins` compares them with the test installation (FR-005). Use is allowed until the owner decides OPEN-5, as in the owner's reference subgraph.

## R7. Provider gate: state of the evidence

- **Measured, API level**: 8 of 8 PNG comparisons byte-identical; only the selected branch runs in both directions; off-switch, batch of four, unequal sizes and a fan-out of seven pass.
- **Measured, editor, signed out**: the built-in Seedream node behind the branch that is not selected does not run and needs no account token; image links survive a reload; a missing selected input ends in an error (a raw `TypeError`); the Run button asks for sign-in whenever a partner node is on the canvas, for the current gate too.
- **Read, not run**: the cost estimate panel attaches only to a node with the gate's property and widget.
- **Not measured**: behaviour when signed in. Only the owner can check it.
- **Decision**: Move these cases and results into the record under User Story 1. OPEN-1 stays open.

## R8. Background removal

- **Facts (read)**: Core 0.48.2 has BiRefNet first-version and V2 model code and the nodes `LoadBackgroundRemovalModel` and `RemoveBackground`. It ships a blueprint that joins them with `InvertMask` and `JoinImageWithAlpha`. The test installation has no weights. Upstream BiRefNet-V2 has no general-use weights yet; general removal uses first-version weights.
- **Decision**: Compare the built-in nodes with the current pack first. The comparison needs weights, so it needs the owner's approval for a download into the test installation, or the owner runs it. An own node is written only after OPEN-3 is decided, and then follows OD-3.

## R9. Own nodes

- **Decision**: One package per node family under `custom_nodes/spark_<name>/`, as the owner's existing packages. Logic that needs no ComfyUI import goes in a plain module so that it can be tested without a server. Tests follow the existing place for own-node tests, the root `tests/` folder, and each task names its test command.
- **Rationale**: This matches the repository today. Constitution I: the repository is the source and the test installation gets copies.
- **Alternatives considered**: One large package for all own nodes (harder to install selectively through `node_library`).

## R10. Licence

- **Facts (checked on GitHub)**: Impact Pack, KJNodes and the RMBG pack are GPL-3.0. The Impact Subpack is AGPL-3.0. ComfyUI-GGUF is Apache-2.0. This repository has no licence file.
- **Decision**: Until OPEN-2 is decided, an own node is written from the node's documented inputs and outputs and from measured behaviour. No code is copied. Each own node's record entry has a licence note.

## R11. Feature number and branch

- **Decision**: Feature folder `specs/009-native-node-migration`. Another draft feature uses 008. The Git branch has the dated name that the repository rules require; the folder name and the branch name are independent.

## R12. Consolidation with feature 007

- **Decision**: This feature's `tasks.md` is the consolidated master. It carries the nine 007 tasks as complete, in a section of their own as T001 to T009 with the 007 number beside each, and numbers its own tasks from T010. The files of feature 007 are not changed.
- **Rationale**: The repository already used one master task file for carried work (feature 004).

## R13. Consolidated architect decisions for editor templates and migration rules

- **Decision**:
  1. **Per-class captured `EditorTemplate`**: Store per-class templates captured from the reference editor (`ReplacementRecord.editor_reference` + `ReplacementRecord.editor_templates`) rather than per-layout fragments or Python-derived shapes. Each `EditorTemplate` holds `class_type`, `node` (fresh `serialize()` output without `id`, `pos`, `order`, with `null` links), and `widget_names` matching `widgets_values` order and `widgets_values_named` keys.
  2. **Ruling R1 (no variant templates)**: `LayoutNode` has no `template` field. Every input name in `links[].to`, targets of `inputs` and `widgets`, and `LayoutNode.values` must exist in the fresh `EditorTemplate` of that node's class, and every output index must exist.
  3. **Ruling R4 (id-reference and reroute skip rules)**: `migrate` skips a node (naming the referencing key) when its node ID appears (as a number or string, at any list depth) in another node's `properties` in the same graph, `proxyWidgets` of any instance of its definition (in root or nested definitions), its definition's `widgets`, top-level `seed_widgets` (root nodes), or `extra.ue_links`, or when any of its link IDs appear in `extra.links_added_by_ue`. It also skips when a link to be removed or retargeted has a reroute parent.
  4. **Ruling R6 (carry mute mode `2` to every layout node)**: When replacing a muted node (`mode == 2`), `migrate` sets `mode: 2` on every node in the replacement layout across all layouts. Bypass (`mode == 4`) continues to use `Layout.bypass` (`keep_mode` for single-node layouts only, or `skip`).
- **Rationale**: Saved workflows store positional `widgets_values` without names and slot indices into per-node `inputs`/`outputs` arrays, so deterministic migration requires fresh per-class editor templates. Explicit id-reference and reroute skips prevent silent breakage of frontend extensions and UE links. Carrying mute mode `2` preserves muted subgraphs/nodes uniformly, subject to Leaf 13 editor verification that the frontend omits muted outgoing links from the API prompt regardless of which layout node is muted (if Leaf 13 fails, R6 must be stopped and re-decided).
- **Alternatives considered**: Per-layout captured fragments (drifts from tested layouts); deriving shapes from `/object_info` in Python (re-implements frontend rules, against R3); supporting only widgetless layouts (cannot express text or downscale layouts); variant templates per layout node (dropped under R1).
