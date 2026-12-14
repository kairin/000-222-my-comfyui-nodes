# Feature Specification: Native Node Migration

**Feature Branch**: `20261213-201643-native-node-migration`

**Created**: 2026-12-13

**Status**: Draft

**Input**: User description: "Native node migration (consolidated master). Rebuild the logic of custom and third-party nodes in the owner's saved ComfyUI workflows as layouts of unmodified built-in ComfyUI nodes, and write the owner's own nodes where built-in nodes cannot do the job, instead of third-party packs. Starting point: the survey in docs/native-node-survey.md and the test script scripts/native_equivalence.py. Consolidate with features 006 workflow diagnose and 007 workflow apply: replacements are made on copies of workflows, checked, and recorded; the nine completed 007 tasks are carried into this feature's task list as done. Owner decisions that stay in force: keep the Seedream cost design; an own BiRefNet node must be based on the latest BiRefNet-V2; video workflows are out of scope; everything scripted, documented and recorded goes into this repository; tests run on a separate test installation, never on the live server without approval. Open owner decisions are recorded as open."

## Background

The owner's saved workflows use three kinds of nodes: built-in ComfyUI nodes, the owner's own nodes from this repository, and nodes from third-party packs. Many of the owner's own nodes and many third-party nodes do only logic: a condition, a route, or a step that joins text or images. The owner wants that logic as layouts of unmodified built-in nodes, which can be inspected in the editor. Where built-in nodes cannot do the job, the owner wants nodes of their own in place of third-party packs.

Two maps already exist. Both give candidates, not results.

| Map | Covers | Result so far |
|---|---|---|
| [docs/native-metadata.md](../../docs/native-metadata.md) | 94 of the owner's own node types | 5 built-in node, 4 built-in subgraph, 53 simplify, 32 retain |
| [docs/native-node-survey.md](../../docs/native-node-survey.md) | 109 third-party node types in 28 packs, from 100 saved workflows | 12 core-only, 60 core-partial, 35 need an own node, 2 not assessed |

One replacement is partly tested: the Seedream provider gate. No replacement is fully tested and no saved workflow is changed.

This feature is the consolidated master for that work. It carries feature [007-workflow-apply](../007-workflow-apply/spec.md), which is complete, and uses features 006 and 007 to check and change workflow copies.

### Owner decisions in force

| ID | Decision (2026-12-13) |
|---|---|
| OD-1 | Keep the Seedream cost design: one composited reference sheet of 10 images plus the base image. Keep the Ark generator. |
| OD-2 | The reference for a finished rebuild is the image output subgraph that already uses built-in save, branch and preview nodes. |
| OD-3 | A BiRefNet node of the owner's own must be based on the latest BiRefNet-V2. |
| OD-4 | Video workflows are out of scope for now. |
| OD-5 | Everything scripted, documented and recorded for this work goes into this repository. |

### Open owner decisions

This feature does not make these decisions. Each has a rule that applies until the owner decides.

| ID | Open decision | Until the owner decides |
|---|---|---|
| OPEN-1 | Provider gate: keep the current gate nodes, or use the built-in layout. | The gate nodes stay in every saved workflow. The built-in layout is a tested candidate only. |
| OPEN-2 | Licence policy for own nodes that replace packs with a GPL or AGPL licence. This repository has no licence file. | No code is copied from a third-party pack into an own node. |
| OPEN-3 | Background removal: the built-in nodes, or an own BiRefNet node. | The two are compared first. An own node is written only after the owner sees the comparison. |
| OPEN-4 | Where rebuilt workflow copies are staged before the owner loads them. | Copies stay in a local folder outside Git. Nothing is written to the live server's folders. |
| OPEN-5 | Use of built-in nodes that are flagged experimental. | Allowed, as in the reference subgraph (OD-2), with the flag and the ComfyUI version recorded. |

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Verified built-in layouts for the owner's own logic nodes (Priority: P1)

The owner picks one of their own logic node types. The owner gets a built-in layout for it, a test result that compares the layout with the node, and a list of every behaviour that the layout does not carry. The first set is the nine node types that the migration map marks as built-in node or built-in subgraph.

**Why this priority**: This is the owner's main goal. The nine types include the provider gate, which many Seedream workflows use and which is the only replacement with test results today.

**Independent Test**: Run the equivalence tests for the nine types on the test installation. The replacement record shows one result for each type, and each result names the test that produced it.

**Acceptance Scenarios**:

1. **Given** a node type from the first set, **When** its equivalence test runs on the test installation, **Then** the record shows pass or fail for each case and the ComfyUI version used.
2. **Given** a node type whose behaviour includes a browser script, bypass handling or a specific error message, **When** the record is written, **Then** it states for each of these whether the built-in layout keeps it.
3. **Given** the provider gate, **When** its record is complete, **Then** it shows the editor results, the check that only the owner can do when signed in, and OPEN-1 as not decided.
4. **Given** a test that fails or a behaviour that is not recorded, **When** the status is set, **Then** the replacement cannot be marked verified.

---

### User Story 2 - Apply a verified replacement to a copy of a workflow (Priority: P2)

The owner names a copy of a saved workflow and a verified replacement. The owner gets a rebuilt copy and a report. The original file is not changed. The copy is checked before the owner loads it.

**Why this priority**: A verified layout has no value until it is in a workflow. This story joins the migration with the existing diagnose and apply tools, with their checkpoints and checks.

**Independent Test**: Apply one verified replacement to a synthetic workflow that contains the replaced node type. The rebuilt copy has no node of that type, the links are intact, the check passes, and the original file is byte-identical.

**Acceptance Scenarios**:

1. **Given** a workflow copy that uses a verified replacement's node type, **When** the owner applies the replacement, **Then** the rebuilt copy contains no node of that type and every link that touched it is reconnected or listed in the report.
2. **Given** a node of the replaced type inside a subgraph, **When** the replacement is applied, **Then** it is replaced there too, or the report lists it as skipped with the reason.
3. **Given** a node of the replaced type that is bypassed or muted, **When** the replacement is applied, **Then** the report states how that state was carried, or lists the node as skipped.
4. **Given** a replacement that is not verified, **When** the owner tries to apply it, **Then** nothing is written and the reason is shown.
5. **Given** any apply, **When** it ends, **Then** the original file is unchanged and a checkpoint lets the owner go back to the copy as it was.

---

### User Story 3 - Third-party nodes that built-in nodes fully cover (Priority: P3)

The owner sees which third-party node types can be replaced by built-in nodes alone, each with a test result. The first set is the 12 node types that the survey marks core-only.

**Why this priority**: These are the cheapest removals of third-party code. They depend on the same record and test method as User Story 1.

**Independent Test**: Run the equivalence test of each of the 12 types on a test installation that has the pack installed. The record shows a result for each type, or shows that the pack is not installed and the test did not run.

**Acceptance Scenarios**:

1. **Given** a core-only node type whose pack is installed in the test installation, **When** its test runs, **Then** the record shows the result for each case.
2. **Given** a core-only node type whose pack is not installed in the test installation, **When** the tests run, **Then** the record shows "not run" with that reason, and the type is not marked verified.
3. **Given** a built-in replacement that is flagged experimental or deprecated, **When** the record is written, **Then** the flag is shown beside the node name.

---

### User Story 4 - Own nodes where built-in nodes cannot do the job (Priority: P4)

For a third-party node type that built-in nodes cannot replace, the owner gets a node of their own in this repository. Work starts with the types that the most workflows use. Background removal starts with a comparison of the built-in nodes against the current pack.

**Why this priority**: This removes the dependence on third-party packs, but each own node is new code to maintain. It follows the cheaper replacements, and it waits on two open decisions (OPEN-2, OPEN-3).

**Independent Test**: For one node type from the survey's own-node list, the own node loads in the test installation, passes its test against recorded expected results, and appears in the record with its source and licence note.

**Acceptance Scenarios**:

1. **Given** a node type on the own-node list, **When** its own node is written, **Then** the record names what it replaces, how it was tested and where its behaviour differs.
2. **Given** OPEN-2 is not decided, **When** an own node is written, **Then** it contains no code copied from a third-party pack.
3. **Given** background removal, **When** the comparison of the built-in nodes with the current pack is recorded, **Then** work on an own node stops until the owner decides OPEN-3.
4. **Given** the owner chooses an own BiRefNet node, **When** it is written, **Then** it is based on BiRefNet-V2 and also loads the general-use weights that only the first version provides today.

---

### User Story 5 - A decided status for every remaining node type (Priority: P5)

Every node type in the two maps ends with one status that came from a test or a recorded reason: verified layout, own node needed, retain, or out of scope. This covers the 60 core-partial third-party types, the 53 simplify types and the 2 types not yet assessed.

**Why this priority**: The maps are candidates from reading, and a spot check found errors in them. The owner needs a list that can be trusted before a large rebuild, but the earlier stories give value without it.

**Independent Test**: Pick any node type from either map. The record shows one status, the evidence for it and the date.

**Acceptance Scenarios**:

1. **Given** a core-partial or simplify node type, **When** it is assessed, **Then** the record states which part built-in nodes cover and which part needs an own node or stays.
2. **Given** the counts in the two maps, **When** the record changes, **Then** the published counts are rebuilt from exact node class names and the build stops on a name that does not match.

---

### Edge Cases

- A replaced node is bypassed or muted in the saved workflow. The editor forwards a bypassed node's input by position and type, and never reads a switch value.
- A replaced node is inside a subgraph, or inside a subgraph in a subgraph.
- One choice node drives several gates in one workflow.
- The selected input of a built-in switch is not connected. The run ends in a raw error, not in the clear message of the custom gate.
- A node behind the branch that is not selected is invalid. The server rejects the whole run.
- A browser script looks for the old node class or for a property on it, for example the cost estimate panel.
- A saved widget value has no place in the built-in layout.
- The pack of a third-party node type is not installed in the test installation, so its test cannot run.
- A ComfyUI update removes a built-in node, changes its inputs or changes its experimental flag.
- Two node types share a display name. Matching is by exact class name only.
- A signed-out editor shows a sign-in button when a partner node is on the canvas, for the current gate and for the built-in layout alike.

## Requirements *(mandatory)*

### Functional Requirements

**Record and status**

- **FR-001**: The feature MUST keep one replacement record per node type with: the node class name, the built-in layout or own node, the tests and their results, the behaviours not carried, the ComfyUI version, and one status.
- **FR-002**: A replacement MUST be marked verified only when every case of its equivalence test passes on a separate test installation and every item of FR-003 is recorded.
- **FR-003**: Each record MUST state whether the replacement keeps the node's behaviour when it is bypassed, when it is muted, when a selected input is missing, and when a browser script acts on the node.
- **FR-004**: Each record MUST flag a built-in node that is experimental or deprecated, beside the node's name.
- **FR-005**: The feature MUST report when a built-in node named in a record is missing from the test installation or has different inputs from those recorded.
- **FR-006**: The published counts in the two maps MUST be rebuilt from exact node class names, and the build MUST stop on a name that does not match.

**Tests**

- **FR-007**: Tests MUST run only against a test installation that the user names. They MUST NOT run against the live server without the owner's approval for that run.
- **FR-008**: Tests MUST NOT execute a paid generator node and MUST NOT sign in to an account. Stand-in nodes take the place of paid nodes on any branch that runs.
- **FR-009**: A test MUST fail when the run reports an error or when a compared result came from a cache.

**Applying a replacement**

- **FR-010**: A replacement MUST be applied only to a copy of a workflow. The original file MUST stay byte-identical.
- **FR-011**: Only a verified replacement can be applied. An attempt to apply another MUST write nothing and show the reason.
- **FR-012**: After an apply, the rebuilt copy MUST contain no node of the replaced type, except nodes that the report lists as skipped with a reason.
- **FR-013**: Each apply MUST produce a report of what changed, what was skipped and why, and the result of the check on the rebuilt copy.
- **FR-014**: Each apply MUST leave a checkpoint from which the copy can be restored.
- **FR-015**: Rebuilt copies MUST NOT be written to the live server's folders by this feature (OPEN-4).

**Limits from owner decisions**

- **FR-016**: The Seedream cost design MUST stay: one composited reference sheet plus the base image, and the Ark generator. Generator nodes are not replaced (OD-1).
- **FR-017**: The provider gate nodes MUST stay in every saved workflow until the owner decides OPEN-1.
- **FR-018**: A node class MUST stay registered while any saved workflow uses it. This feature deletes no node class.
- **FR-019**: An own node MUST contain no code copied from a third-party pack until the owner decides OPEN-2.
- **FR-020**: The comparison of built-in background removal with the current pack MUST be recorded before an own BiRefNet node is written. An own BiRefNet node MUST be based on BiRefNet-V2 and MUST also load first-version general-use weights (OD-3, OPEN-3).
- **FR-021**: Video workflows and video node types MUST be left out (OD-4).

**Repository**

- **FR-022**: Files in the repository MUST contain no workflow file name, prompt text, model file name, host name, account detail or machine-local path. Test workflows in the repository MUST be synthetic.
- **FR-023**: The task list of this feature MUST be the consolidated master: it carries the tasks of feature 007 as complete and shows the open work of the migration.

### Key Entities

- **Replacement record**: One node type and what replaces it. Holds the class name, the kind of node (own or third-party), the replacement (built-in layout or own node), the test results, the behaviours not carried, the flags of the built-in nodes used, the ComfyUI version and the status.
- **Equivalence test**: A named comparison of a node with its replacement on a test installation. Holds its cases and the result of each.
- **Workflow copy**: A copy of a saved workflow that a replacement is applied to. It is never the original and never in Git.
- **Apply report**: The result of one apply: nodes replaced, nodes skipped with reasons, links reconnected, the check result and the checkpoint.
- **Owner decision**: A decision in force (OD) or an open decision (OPEN) with the rule that applies until it is made.
- **Own node**: A node in this repository that replaces a third-party node type. Holds what it replaces, its test and its licence note.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: All 9 node types of the first own-node set have a recorded test result, and each result is either verified or failed with the failing cases named.
- **SC-002**: For a synthetic workflow, applying a verified replacement gives a copy with 0 nodes of the replaced type that are not listed as skipped, 0 errors in the check, and an original file that is byte-identical.
- **SC-003**: All 12 core-only third-party node types have a recorded result: verified, failed, or not run with the reason.
- **SC-004**: Every node type in the two maps (94 own and 109 third-party) has exactly one status in the record.
- **SC-005**: 0 test runs reach the live server without a recorded approval, and 0 paid generator nodes execute in tests.
- **SC-006**: The owner can find the status and the evidence for any node type in one table, in less than one minute.
- **SC-007**: A scan of the committed files finds 0 workflow file names, prompt texts, model file names, host names and machine-local paths.
- **SC-008**: Each open decision (OPEN-1 to OPEN-5) is shown as open or decided, and no task that depends on an open decision is marked done before it is decided.

## Assumptions

- The reference versions are ComfyUI 0.48.2 and frontend 1.61.13, the versions of the owner's server on 2026-12-13.
- A separate test installation with those versions exists outside this repository. It has no model weights and no account. Tests that need model weights or a signed-in account are done by the owner, or wait for the owner's approval.
- The figures in the two maps are those of 2026-12-13. A spot check found errors in the mapping claims, so each claim is treated as a candidate until tested.
- Features 006 and 007 work on API-format workflows. Saved workflows are in the editor format, with subgraphs. Handling the editor format is new work in this feature.
- The owner loads rebuilt copies into the editor. Agents do not queue workflows on the live server and do not change the canvas there.
- The node classes of the three provider gate nodes stay registered for the whole of this feature.
- "Retire" a node means stop using it in rebuilt workflows. It does not mean delete it.
- Another draft feature uses the number 008, so this feature is 009.
