# Distributed encoding for ComfyUI

## Outcome and boundaries

MSI32GB keeps the ComfyUI queue, sampler, VAE and output ownership. Spark hosts planning, vision and model-specific conditioning. The owner’s goal is reliable offload with minimal downstream patch maintenance. No workflow requires llama.cpp itself to produce conditioning. The hybrid baseline uses upstream llama.cpp interfaces for planning and native Spark Text Encode for conditioning. Adopt Dynamo with a named inference backend when it covers every required Spark role and demonstrates both superior efficiency and superior reliability under R11. Otherwise retain the hybrid baseline. A workflow author can use the existing Spark Text Encode node with one unchanged SSH forward. An operator can opt into a verified route with a primary and compatible standby. A failed request must expose what happened without silently changing the image model or repeating an uncertain job.

## Requirements and acceptance

| ID | Observable behavior | Evidence required |
| --- | --- | --- |
| R1 | With no routing configuration, the legacy node, port 18246, request bytes, output sockets and status panel remain compatible. Old clients can use upgraded workers. | Capture one legacy POST with no extra probes. Round-trip image, empty input, caption, masks, pooled output and multi-row metadata. |
| R2 | Only operator-configured loopback forwards are eligible. Workflows cannot supply a host or port. Probe fresh capabilities before sending work. Pin protocol, ComfyUI release, profile type, ordered encoder digests and any required adapter digest. | Missing identity, changed file, unsupported profile, malformed status or missing Magic Prompt support never receive job data. No redirects, automatic discovery or cloud routes. |
| R3 | One worker accepts one encoding at a time. Busy status is advisory. The worker lock decides admission. | Race two clients after identical idle probes. Exactly one enters the encoder. The loser receives a documented pre-execution rejection. |
| R4 | Fall through once per eligible endpoint on pre-dispatch unavailability or explicit pre-execution busy. After uncertain delivery, stop and report the request ID and route. | Cut a connection after acceptance. No second POST. A failed result cannot trigger a different backend. No silent local fallback. |
| R5 | Bind each verified result to its request, worker, profile and weights. Validate transport limits and tensor semantics before passing data to the sampler. | Reject mismatched identity, bad length, digest mismatch, malformed metadata, NaN, infinity, incompatible shape or dtype. Preserve the existing safetensors limit and Ideogram interleaved width 53,248. |
| R6 | The operator can see actual route, weight identity, busy state and reason for refusal or hold. | No prompts, images, credentials or full filesystem paths in new diagnostics. Panel and returned evidence agree. |
| R7 | Keep the llama.cpp experiment, complete-job scheduling and cloud compute separate from native routing. | No new network listener, installation, model download, GPU job, live deployment or paid call in offline acceptance. |

## Quality decisions

The owner judged the three portrait pairs close on 2026-12-14. They used fixed captions and replayed F16 tensors. This supports supervised visual evaluation only. Four of six distinct prompts passed the provisional numerical checks. Repeated text and the synthetic GPU control failed. The repeated run was byte-identical on the tested GPU. CPU versus GPU differences are a separate variable. Keep thresholds and record both visual and numerical verdicts. Direct integration remains unverified.

## Resource evaluation

| ID | Observable behavior | Evidence required |
| --- | --- | --- |
| R8 | Evaluate placement across hosts separately from contention within a GPU. | Document hardware, runtime prerequisites, existing alternatives, limitations and a disposition for every candidate in [the evaluation](gpu-evaluation.md). |
| R9 | Require measured evidence before adding resource sharing or changing stage placement. | Compare repeatable baselines with contention, record latency, throughput, memory, correctness, recovery and cost. Missing measurements stay open. |
| R10 | Prefer upstream interfaces and independent adapters. Keep the Ideogram llama.cpp patch optional. | Demonstrate the production path without the patch. Preserve its source, regression tests and historical evidence. Any required downstream patch needs a documented capability gap, measured benefit, independent review, regression coverage and retirement plan. |
| R11 | Select Dynamo only after a complete comparison with the hybrid baseline. | Every required role in the evaluation matrix passes on GB10. Both efficiency and reliability improve reproducibly under the checks protocol. Preserve workflow compatibility, offline operation, quality, cost boundaries and rollback. A tie, missing evidence or failure on either axis retains hybrid. |

Evaluation does not authorize any deployment, remote input transfer, benchmark, GPU allocation or change to the existing numerical and visual gates.

## R12 — replace a selected character with Ideogram

The first batch use case replaces one whole person per source using a chosen
character reference. Preserve pose, action, bystanders and surroundings. Do
not infer individual body-part edits or run the Anatomy review taxonomy.
MSI32GB provides the workflow baseline. Colab is an independent executor
with private Google Drive persistence under the owner's Google AI Ultra
account. Use a single job list and one worker per run. See [batch procedure](character-batch.md).

## R13 — Colab model source and efficiency

Every fresh Colab VM must retrieve pinned model weights directly from Hugging Face
using hf download. Drive stores configuration, approved runtime files, inputs,
checkpoints of job progress and outputs. Exclude model weights. Reconnecting
to the same VM may reuse local weights after verifying size and SHA-256.
If Hub access fails, stop with a diagnostic. SSH access is mandatory.
