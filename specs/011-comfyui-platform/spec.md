# Feature Specification: ComfyUI Platform

**Feature directory** `specs/011-comfyui-platform`
**Created** 2026-12-14
**Status** Draft for planning
**Input** Consolidate 008, 009 and 010 while preserving independent delivery, owner decisions and evidence.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Edit a photo safely (Priority: P1)

The owner gives short remove and replace lists and can supply a separate reference or paint an area. They need to recognize a failed edit immediately and keep the original safe.

**Independent test** Evaluate the unchanged 008 candidate on its three-photo protocol without migration or distributed services.

1. **Given** a worn item and repeated targets, **when** the owner uses defaults, **then** all visible instances up to eight are targeted, eyes remain intact and fast fill stays off.
2. **Given** optional fill, **when** a target intersects a detected person or animal, **then** the protected area remains unchanged during fill and the exclusion is reported.
3. **Given** no effective edit, **when** the run ends, **then** the unchanged result carries NOT_EDITED and a reason. The raw plan remains visible.
4. **Given** a reference, **when** a painted area is supplied, **then** it overrides automatic placement and the reference description is visible.

### User Story 2 - Replace a node with confidence (Priority: P1)

The maintainer wants evidence that a simpler layout behaves the same and a reversible copy to inspect.

**Independent test** Compare synthetic cases on a named isolated installation and restore a migrated copy without photo runs or remote encoding.

1. **Given** verified, allowed behavior, **when** a copy is rebuilt, **then** the original stays byte-identical, every skip is explained and restoration succeeds.
2. **Given** a blocked or unverified replacement, **when** requested, **then** the user sees why and no copy is written. A cached comparison cannot qualify it.

### User Story 3 - Offload work without duplicate requests (Priority: P1)

The operator wants existing workflows to continue unchanged and optional routing to explain refusals and uncertain outcomes.

**Independent test** Use simulated workers with matching and mismatched identities, contention and a lost response.

1. **Given** the legacy setup, **when** encoding is requested, **then** the existing single request and outputs remain compatible.
2. **Given** verified routing, **when** a worker is incompatible, **then** it receives no job data. **When** delivery is uncertain, **then** the operator sees the route and request identity and no retry occurs.

### User Story 4 - Evaluate a change of service (Priority: P2)

The operator needs evidence that a change saves resources and improves recovery.

**Independent test** Apply the selection rules to a complete comparison and then remove one required result.

1. **Given** a tie, missing role or regression, **when** reviewed, **then** the existing hybrid remains selected.
2. **Given** every role passes and both measures improve reproducibly, **when** independently confirmed, **then** the candidate qualifies for selection. Deployment requires separate approval.

### User Story 5 - Resume a character batch (Priority: P2)

The owner selects one whole person per source and needs durable results without duplicate charges.

**Independent test** Interrupt a single-worker trial before and after submission and storage, without the routing service.

1. **Given** ambiguous selection or uncertain completion, **when** processing resumes, **then** the job waits for reconciliation.
2. **Given** an accepted result, **when** reopened from a fresh session, **then** exactly one verified result remains with pose, action, bystanders and surroundings preserved.

### Edge Cases

Refuse name collisions and unsafe destinations. Stop on missing model identity or failed access. Keep visual judgments separate from numerical failures. A missing source checkout makes its evidence unavailable for reproduction. Preserve recorded outcomes and hold only dependent claims.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001** The coordinator must retain every source requirement, decision, open question, task state and acceptance threshold by qualified source ID. The [source index](sources.md) identifies the reviewed versions. The [workstream record](workstreams.md) maps them to evidence and remaining checks. These source obligations apply in full.
- **FR-002** The editor must meet 008 FR-001–031 and SC-001–011, including default generative editing, protected optional fill, separate anatomy controls, truthful status and reproducible delivery under a new name. Require the approved test window, independent verdict and separate save permission in sequence.
- **FR-003** Migration must meet 009 FR-001–023 and SC-001–008. Keep OD-1–5 and all OPEN-1–5 interim rules. Separate demonstrated equivalence from permission to apply. Keep originals, registrations, provider gates and generator costs intact.
- **FR-004** Encoding must meet 010 R1–R7. Only approved compatible workers may receive work. Advance only on proven pre-dispatch failure or explicit pre-execution busy. Reject invalid results and expose uncertainty without replay or silent fallback.
- **FR-005** Evaluation must meet 010 R8–R11. Separate placement, contention and experimental quality evidence. Require complete role coverage, reproducible efficiency and reliability gains and demonstrated rollback before changing selection.
- **FR-006** Batch work must meet 010 R12–R13 and its separate procedure. Require authorized inputs, private persistence, verified model sourcing, recoverable access and independent post-shutdown verification. Exclude weights from persistent storage shared with batch results.
- **FR-007** Reviewers must report implementation, verification, owner authorization and acceptance separately for each boundary. Apply [dependency and review rules](architecture.md) before changing an approach. A failed boundary must leave unaffected evidence usable.

### Key Entities

- **Candidate** identifies the exact workflow, replacement, route, service comparison or batch under review.
- **Evidence record** links a candidate and source ID to conditions, expected and observed results, reviewer, gaps and verdict.
- **Owner decision** records scope, interim restrictions and any specific permission. A completed task supplies no permission by itself.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001** Reviewers can trace all 173 task entries to their source state, with the nine inherited tasks counted once. Every boundary has its own acceptance decision.
- **SC-002** All eleven 008 criteria pass at their original stages, including 19/20 usable plans or better, zero false successes, intact eyes in 3/3 trials and owner confirmation of the saved layout.
- **SC-003** All 203 classes have one status each, retrievable in under one minute. Every accepted copy restores successfully with zero original changes or unexplained skips.
- **SC-004** No incompatible worker receives data, no uncertain request is repeated and exactly one competing request enters an idle worker in the admission test.
- **SC-005** Every incomplete or tied comparison retains the baseline. Every selected replacement passes all role, improvement and recovery gates.
- **SC-006** Each accepted batch source yields one recoverable result with zero changed exterior pixels and no duplicate generation on resume.

## Assumptions

011 coordinates the existing scopes. The [Spark prompt model selection proposal](workstreams.md#proposed-follow-on--choose-spark-models-for-image-prompts) is a separate follow-on outside the source task count. Priorities guide planning and impose no cross-stream sequence. Source records remain authoritative for detail. No runtime, transfer, spending, deployment or publication permission is granted. The master checkout targets 011 and each source checkout targets its own feature.
