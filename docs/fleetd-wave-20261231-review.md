# Review of the 31 December 2026 FleetD wave

AGY first checked the ComfyUI repository, then proposed five work packages and
four DBOS operator workflows. The owner asked AGY to record the decomposition
before dispatch, run parallel workers, implement the project changes, and
capture gaps for the next FleetD round. The
[wave ledger](fleetd-wave-20261231.md) records the five write scopes, the
coordinator integration, and a sixth, read-only verifier. The pasted transcript
places the ledger before dispatch. Git and the current database do not establish
when the original ledger was written or which agent made each edit.

## Evidence before this review was added

The wave branch was `20261231-020921-kandinsky-dbos-wave`. Its HEAD, local
`origin/main`, and the remote main ref were all
`5c63ae37ee135983ebcfc98e345a1eb5fdc81630`. The wave was still uncommitted.
The FleetD source inspected was at `1e9bc2d` in `000-0-ai`.

- The worktree contains the Colab notebook and generator, Spark validation
  and catalog changes, batch and execution-evidence changes, four DBOS entry
  points, and Vision Lab selection changes. These are implementation
  artifacts. The review did not repeat every functional and integration claim.
- PostgreSQL 16.16 contains the named pre-wave baseline and post-wave
  snapshot. The baseline reports zero dirty paths, workflows, and lanes.
  All seven named task contexts are complete. The wave parent label has no
  matching row in `dbos.workflow_status`. A completed task context is an
  administrative record and does not establish execution by a DBOS workflow.
- The current database contains zero delegation plans, 537 action entries
  across repositories, and zero task commits for ComfyUI. This matches the
  reported endpoint. The before counts and worker receipts come from AGY.
  The global counts alone cannot attribute every action to a worker.
- Two review rows exist for the branch. The earlier row
  `rv-781b9c700c35` covers digest prefix `98da81f76b17`. The final row
  `rv-ff7a7fd5aa21` covers
  `a07394ca54f8782111fe4085e861b624cc5301e07e3b0526f351ac67b34608f1`.
  FleetD recomputed that exact digest before this document was added.
  Verification of the final row returned `unregistered_reviewer`, as it did
  for the earlier row in the AGY ledger. FleetD checks the old `agents` table.
  Both rows link to the parent context. The stored GO is a reported reviewer
  decision. It failed the FleetD delivery gate.
- The 19 DBOS 3.9.0 tests passed again with SQLite. The project quality
  script exited zero with 193 registry tests. Its standalone ShellCheck
  step reported SC2317 in an unchanged shell script. The pre-commit
  ShellCheck hook passed. The shared baseline reported 86 Ruff findings
  under `specs/`. Other suite counts, worker model identities, and the
  detailed V1 assessment remain attributed to AGY. This review did not launch Colab, copy Drive
  files, use the live ComfyUI queue, run a GPU benchmark, or activate hooks.

## Project acceptance gaps

1. The four DBOS entry points exist, but live operator work remains open.
   The Colab stage step can return `completed` from its inputs without
   running a stage. Drive verification compares supplied inventory and copy
   records. The ComfyUI window accepts a supplied foreign-queue flag and
   returns a result from the case manifest. The Spark queue evaluates
   supplied metrics and rollback flags. These paths establish validation and
   orchestration behavior. They do not prove a live execution, file copy,
   fresh-VM recovery, queue inspection, or benchmark. See
   [the workflows](../scripts/dbos_workflows.py#L290) and
   [the test fixture](../tests/test_dbos_workflows.py#L55).
2. PR #169 is still a draft at `e552d8bc832758f803a8e7e5e6b998be834a7a80`.
   The outgoing secret scan passed. GitHub reports two successful CodeQL
   language analyses and a failed aggregate CodeQL check. Its changes and
   the wave overlap on six tracked paths, including three Vision Lab files
   and `scripts/colab_models.py`. Review the combined changes on the
   intended base before rollout. [PR #169](https://github.com/kairin/000-222-my-comfyui-nodes/pull/169)
3. The top-level Model GC and ComfyUI Platform task files have no wave edits.
   AGY attributes this to the Spec Kit hook. A changed nested task file is
   consistent with that account. This review did not replay the hook.
   A task checkoff needs its own completion evidence.

## FleetD findings and next round

| Gap | What the review supports | Evidence to require next |
| --- | --- | --- |
| F1 and F2 | The wave has task-context rows and a written decomposition. The named DBOS parent is absent. The policy CLI handlers evaluate and print decisions without storing those decisions. | Record instruction receipt, dependency edges, and both allowed and denied policy decisions against one durable run before dispatch. |
| F3 | The context API couples parent workflow, run, and worker IDs. Binding uses a single pointer. The effective AGY child admission and Gate 0 failure are reported in the transcript and handoff, respectively. | Prove independent child identities and one pre-effect admission record per attempt on the isolated Gate 0 test host. |
| F4 | Legacy Lanes claim reads staged Python paths. It does not provide path ownership before edits in this mixed-language wave. | Use PostgreSQL leases before edits. Test conflicts on Python, JavaScript, Markdown, JSON, and notebooks. Keep Lanes as a design reference under SF-ADR-019. |
| F5 and F6 | No ComfyUI task commits were recorded. The review CLI takes an externally supplied digest. The hash includes untracked work, so adding this review changes the worktree candidate. | Record the integrated candidate and worker evidence before review. Bind the verdict to that immutable candidate and store later review evidence outside its input set. |
| F7 | The model classifier maps both Carbon and Neon XHigh to Astra. The ledger records `inherit` for the requests. It has no independent proof of the models that ran. | Store requested model, observed model, and provenance for each attempt. Represent missing observations explicitly. |
| F8 | The task-file state agrees with AGY's account of a deferred checkoff. The runtime hook rejection and its handoff are unverified. | Record the blocked path and required reconciliation with the parent workflow. |
| F9 | A matching GO row fails verification. The active verifier queries `agents`, which is the old mailbox identity registry. | Validate the reviewer against an admitted attempt and the exact candidate. Test rejection of unproved identity, self-review, and stale digests. |

SF-ADR-019 retires the mailbox for Revision 4 coordination and puts operational
leases and evidence in PostgreSQL. The handoff keeps Wave 1 host activation
on hold. Older updater instructions still require mailbox maintenance where
device policy permits. The wave does not resolve that operational conflict.
AGY's proposed write to both PostgreSQL and `lanes.rl` also conflicts with the
Revision 4 design-reference boundary.

The worktree review is complete for the evidence above. Delivery still needs
an accepted verdict for the candidate that will ship. The existing GO cannot
satisfy that gate. No FleetD activation or live project acceptance was
performed during this review.
