# Implementation plan

Base 75998b0. Decisions reconciled from the four Fable 5.2 handbacks on 2026-12-14, mailbox thread fleet-judges-g22. The roles below expire with this review.

| Review | Decision used | Qualification |
| --- | --- | --- |
| #721 claude-c1373d42, architecture | Keep existing job queue and native wire. Probe worker identity. | No general-purpose scheduler until a second compatible worker exists. |
| #723 claude-1fc31d37, decomposition | Ordered optional forwards, separate writers, explicit uncertain outcomes. | No persistent ledger or speculative status-by-ID service in the first cut. |
| #722 claude-f74b067c, resilience | Server lock owns admission. Distinguish plain encoding from Magic Prompt and paid or stateful work. | Even pure re-encoding consumes compute. No automatic retry after uncertain delivery in this version. |
| #724 claude-8241b166, verification | Inject faults and separate visual, numerical and operational gates. | Measure variability without automatically relaxing tolerances. |

## Native stage contract

1. Keep existing /v1/status and /v1/encode. Add opt-in verified fields. Legacy calls omit those fields. A verified client must decline a legacy-only endpoint. Configure one or two unique loopback ports locally with expected identity. Do not put endpoints in workflow JSON.
2. Compute SHA-256 from actual model and adapter bytes outside request handling. Cache only while the file identity is unchanged. Refuse changes until revalidated and reloaded. Never hash gigabytes on each panel poll. Return the ComfyUI build, profile type, ordered hashes and lock state. Require the same identity under the worker lock before execution.
3. Generate a random per-call ID. Use the bounded safetensors envelope for verified requests and replies. Match the echoed ID, route identity and expected profile. Bind the exact reply body to a digest in a response header. The trusted SSH tunnel authenticates the peer. A checksum alone cannot do that.
4. Probe in configured order, skip unavailable or incompatible candidates, and retain a sanitized reason. Use short bounded probes and a total deadline including body transfer. Only a connection refusal before submission or an explicit worker busy rejection before execution can advance to another candidate. Generic HTTP 5xx, timeout after send, response truncation and invalid results stop. A hold is a surfaced failure with no background requeue. Do not promise exactly-once completion across crashes.
5. Keep diagnostics separate from conditioning and prompt data. Operators can select the existing local workflow explicitly. Disable verified mode to restore the existing single-forward path. No changes to live routing in this worktree.

## Future decisions

- ComfyUI-Distributed ca25988 suggests an idle-worker queue for independent image jobs. H3MC a2748fc suggests temporary artifacts keyed by job and participant. Deadline a72f3c8 suggests leases and worker health. None supplies a general conditioning interchange. Reuse patterns without installing plugins.
- With a second actual worker, benchmark queue depth and load time, reserve capacity, expire heartbeats and reconcile uncertain jobs before reassignment. Require a unique job, attempt and participant key and atomic publication. Never rerun sampling or saving blindly.
- For Colab, separately approve each dataset, GPU budget, execution window and shutdown check. Use isolated batches. No public inbound forwarding or implicit transfers of private inputs.
- If evidence warrants changing acceptance, update spec, plan, tasks and checks together. Preserve previous evidence and record replacements outside active checkboxes.

## GPU evaluation alongside the native work

Use [the candidate matrix and judge decisions](gpu-evaluation.md) and [the benchmark protocol](checks.md). T015–T020 inform a later adoption decision. They do not block the existing offline safety tasks or authorize a scheduler. Use the MSI queue and sampler, Spark planner and native encoding as the baseline with explicit operator fallback. Apply R10–R11 to any replacement. First evaluate scheduling independent work with existing processes. Only test a new mechanism if the baseline identifies a bottleneck it can address. Record rejected alternatives and require a new independent review before material changes.

## Owner decision on 2026-12-14 — minimize engine patches

This supersedes any earlier assumption that production Ideogram encoding must run inside llama.cpp. The paired previews demonstrated visual feasibility, while the failed numerical controls and patch maintenance cost justify keeping the patched route experimental. Preserve the existing NVFP4 compatibility work separately. Verify upstream support for its models before retiring any local change.

Run the Dynamo role inventory alongside native safety work. Evaluate Dynamo as an orchestration layer with explicit inference engines and adapters. Record exactly which processes remain. Keeping llama.cpp for a missing role is a partial migration. A standalone supported native encoder worker managed by Dynamo is acceptable if it meets the same contract. The driver prerequisite for experimental KAI fractions does not disqualify standalone Dynamo serving.

On an independent R11 pass, select Dynamo and prepare a reversible rollout, retaining the hybrid configuration for rollback. Production cutover remains a separate owner-authorized operation. If evidence falls short, keep hybrid and document the specific shortfall. Revisit on a relevant upstream change.

## Independent Colab track

Use the [character batch](character-batch.md) before extending detection
to individual parts. Reuse MSI's SAM 3.1 and Ideogram 4.6 nodes in a standalone
graph. Stage pinned runtime files locally. Keep planning, model selection and
approval outside the worker. Validate locally, then on a separately approved
Colab canary with an explicit unit limit. No Spark or Dynamo dependency.

## G33 decisions following independent reviews 842–845

Use the official Colab CLI with an existing named session, SSH for operator
control and kernel execution for secret-backed downloads. The owner selected
direct Hugging Face downloads for each fresh VM. Do not benchmark Drive weight
restoration. Prepare the dependency lock and compatible wheels before allocating
a GPU. Check the actual Python, Torch and CUDA versions before reusing packages.
Measure installation separately from Hub transfer, model load and sampling.

First demonstrate interactive SSH and reconnect to the same runtime, then
interrupt a synthetic batch around submission and result persistence. Reconcile
held jobs against queue history and durable output checksums. Never blindly
resubmit an uncertain job. Compare only available GPUs that fit the same model
and pass visual checks. For each fresh VM, include setup, downloads, retries,
idle time and teardown in actual billed units. Divide total units by accepted
unique images for the same batch. Zero accepted images disqualifies a run.
Report repeat variability and leave ties unresolved. No live budget is implied.

## Disposable Colab runtime

Prepare dependencies on CPU before allocation. Require a real CUDA calculation
before fetching weights. Save every raw and final image to the mounted Results
tree, with source and reference inputs retained in Drive. Verify server-side
hashes before proceeding. Treat an externally terminated VM as lost. Recover
only from confirmed Drive records. Never infer completion from a filename.
