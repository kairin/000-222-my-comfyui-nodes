# Acceptance evidence

The initial review covered the existing client, worker, wire format, panel and tests on 75998b0. The four decisions are recorded in plan.md. No new scheduler or production result is claimed by this planning record.

Run from the repository root with a local ComfyUI test interpreter and no live services.

```bash
uv run --offline --no-project --python ~/.local/share/comfyui-test/venv/bin/python python -B -m unittest discover -s tests -p 'test_spark*.py'
uv run --offline --no-project --python ~/.local/share/comfyui-test/venv/bin/python python -B -m unittest discover -s tests -p 'test_ideogram*.py'
python3 ~/Apps/000-0-ai/local-bin/check-projects.py "$PWD"
./scripts/verify-quality.sh
```

For each requirement record the candidate revision, independent reviewer, test name, expected and observed outcome, exit status and any missing checks. A skipped test remains unverified. Require a failing negative control for each safety claim. Before delivery check new files explicitly for coverage, since the shared suite does not automatically cover every custom node.

## Resource experiment protocol (R8–R9)

Read [the evidence and candidate matrix](gpu-evaluation.md) first. T015 and T016 use read-only evidence. No live performance trial has run under this plan.

1. Pin versions, weights, prompt lengths, seed, resolution, sampler steps, host, route and cache state. Use synthetic public inputs. Record cold starts separately. Keep all timers monotonic on their own host. Never subtract unsynchronized clocks.
2. Validate the collector with known synthetic stage durations. An absent event must produce unknown, never zero. Overlapping spans must not inflate wall time. A held fake encoder lock must reject the second request with 503 and zero extra executions.
3. After approval, warm up and measure five identical complete jobs for initial variation. Capture queue wait, planner, native encode, serialization, bytes, transfer, sampling, decode and end-to-end time. Label combined RPC time when transfer cannot be isolated. Do not infer link speed from whole-job latency.
4. Alternate ten idle and ten concurrent native encodes with an independent planner or vision workload. Confirm overlap. Record raw timings, median, maximum, throughput, evictions, host memory, GPU memory where available, utilization and failures. Check interactive planner latency as well. Treat small samples as screening only. Before using p95 for adoption, predefine a larger sample (at least 50 per arm) and report sample count and nearest-rank p95.
5. If encoding plus transfer is below 10% of total time and no material workload slows or evicts, keep the baseline. If loaded p95 exceeds twice idle or waits exceed 10% of wall time, investigate contention. Test request ordering first. Diagnose eviction or bandwidth pressure before considering MPS. If sampling dominates, inspect graph eligibility before any CFG trial. Defer a split if measured communication alone costs at least 20% of a sampler step.
6. Compare one change at a time against the same control. Predeclare the primary metric and latency budget. Require reproducible improvement larger than twice baseline repeat spread (max minus min, same units), preserved output and no service regression. Noisy, missing or contradictory results are inconclusive. Never trade away R1–R7 or change parity thresholds to pass.
7. Stop on resource pressure, unexpected eviction, service degradation, numerical regression, ambiguous ownership, unapproved cost or data transfer. End only test-owned processes, restore prior routing, verify service health and record residual cost. Do not interrupt production clients or start a GPU daemon on a shared live host.

Evidence columns for each trial: date, owner, revision, candidate, workload, concurrency, sample count, cache state, timing breakdown, bytes, peak memory, errors, inferred limitations, units consumed, rollback check, independent verdict.

## Dynamo adoption gate (R10–R11)

1. Inventory all required models and clients. Pin hybrid and candidate builds, note every non-upstream patch, and demonstrate the baseline with the Ideogram patch absent. A patched-only demo cannot pass R10.
2. Freeze the workload mix, concurrency, trial counts, allowed costs and latency targets before collecting results. Use the same inputs, hardware and quality checks for each arm. Separate cold, warm and concurrent measurements. Use the resource protocol above for repeatability.
3. Efficiency must improve on the predeclared primary measure, such as successful jobs per GPU-hour, without violating interactive latency, memory or cost budgets. Include model loads, transfer, restart and idle overhead. Report upgrade effort and downstream patch count.
4. Reliability must independently improve on a predeclared measure such as failed jobs per matched workload or time to recover after a worker restart. Repeat identical fault injections, including a busy worker, lost reply and model eviction. Require no regression in successful completion, no duplicate uncertain work and no silent route changes. Equal success alone does not demonstrate improvement.
5. Record each role and both axes as pass, fail or inconclusive. Test restoration of the hybrid path. Require a non-author review of evidence before selection. Only an all-pass result selects Dynamo. Production deployment still needs owner authorization.

## Offline integration

The G31 implementation used disjoint native workers and coordinator integration.
Run unittest discovery separately with test_spark*.py, test_ideogram*.py
and test_colab*.py in the ComfyUI test environment. The Spark integration
test uses synthetic loopback services, 100 sequential calls, 20 concurrent
submissions, changed weights, busy admission and a lost response. This does
not validate a live deployment. For R12 use the [batch checks](character-batch.md).
