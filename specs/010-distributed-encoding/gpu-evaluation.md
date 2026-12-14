# GPU placement and sharing evaluation

Decision record, 2026-12-14 (Singapore). Scope is evaluation. No architecture has been selected for deployment. Keep the existing native encoder and MSI sampler as control and rollback target. Initial routing safety work can continue while performance trials remain pending.

## Host evidence

Read-only SSH inventory, 2026-12-14. Recheck before any trial. Use `uname -m`, `nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,compute_mode,mig.mode.current --format=csv`, `free -h`, executable discovery and a controller process check. Values are snapshots.

| Observation | Spark | MSI32GB |
| --- | --- | --- |
| Architecture, GPU | aarch64, GB10 | x86_64, GeForce RTX 5090 |
| Driver, compute mode | 580.196.07, Default | 595.112.07, Default |
| GPU memory reported by nvidia-smi | N/A. Host reports 121 GiB unified total and 62 GiB available | 32,607 MiB total, 13,278 MiB free |
| MPS control and server binaries | Both in /usr/bin | Both in /usr/bin |
| MPS control process observed | None | None |
| MIG mode | N/A | N/A |

Neither shell resolved kubectl, trtllm-serve or dynamo. Neither host exposed libnccl in the checked linker cache. Container and environment-local installs remain unknown. Do not infer usable accelerator memory from host availability or zero capacity from N/A.

The 1 Gbps link observed on both hosts is a link observation only, not a throughput measurement. Do not infer link speed from whole-job latency (`checks.md`).

## What to evaluate

| Candidate | Decision now | Evidence needed to advance |
| --- | --- | --- |
| Existing pipeline | Baseline | Measure the full local request through the trusted forward, including bytes, transfer time and model loads. Separate interactive latency from batch throughput. |
| Time-slicing and ordinary concurrent processes | Measure baseline first | Compare serial versus concurrent independent requests. Kubernetes time-slicing does not reserve memory. Measure interference with the interactive planner and local agent traffic. |
| [Native CUDA MPS](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html) | Eligible for investigation only | Verify each exact GPU, driver and application combination with isolated cooperating clients. Check client attachment and simultaneous execution. Measure memory bandwidth contention, shared failure domain and headroom. Never change live compute mode. |
| [Dynamo GPU fractions and KAI-Scheduler](https://docs.nvidia.com/dynamo/dev/gpu-sharing/overview) | Blocked on both current drivers | The development guide requires r615+ and experimental components. Recheck a pinned supported release before reconsidering. This prerequisite applies to the documented fractions method only. |
| HAMi | Defer | Justify Kubernetes and per-workload caps with a measured need. Test caps and failure isolation in a disposable environment. |
| [MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html) | Exclude on current machines | Neither product appears in the supported list. Revisit for supported hardware only. |
| [Native ComfyUI and llama.cpp multi-GPU](https://developer.nvidia.com/blog/build-personal-ai-agents-on-windows-pcs-with-new-tools-from-microsoft-and-nvidia/) | No comparable dual-device host | Verify that one process sees both devices and that the graph actually has parallel branches. The observed BasicGuider graph lacks a positive/negative CFG pair. Do not extrapolate dual equivalent RTX results. |
| [TensorRT-LLM, NCCL and MPI](https://build.nvidia.com/spark/speculative-decoding) | Feasibility only | Check architecture and engine support, model conversion, topology, collective latency and actual link bandwidth first. Two linked Sparks are a different topology. Require an exact-model output contract before splitting layers. |
| [llama.cpp RPC](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md) | Exclude from live use | Upstream labels it fragile and insecure. No listener or raw RPC exposure. Treat whole-job routing, stage transport and tensor parallelism separately. |
| [Dynamo diffusion](https://docs.nvidia.com/dynamo/diffusion/overview) and [vision encoder disaggregation](https://docs.nvidia.com/dynamo/dev/image-understanding/vlm-performance-optimization/encoder-disaggregation) | Evaluate independently | Verify exact Ideogram 4.6 reference edits, templates, 13 interleaved taps, masks and output contract. Vision embeddings transferred to LLM workers over NIXL do not establish diffusion conditioning support. Require evidence of benefit over the existing service. |
| Colab overflow | Separate opt-in experiment | Independent synthetic jobs only after approval. Recheck balance, rate, assignments, maximum units and runtime deadline. Include setup, transfer and idle time. Stop and verify resource release. Never enroll a transient GPU as a trusted local forward. |

Sources include development documentation. Record the release and support matrix again at trial time. Missing evidence means unverified.

## Existing timing evidence

For the three previously authorized portrait pairs, read the six ComfyUI history records on 2026-12-14. Compute (execution_success timestamp minus execution_start timestamp) in milliseconds. No new jobs were submitted. No prompt or image is needed in this record.

| Pair | Native Spark, ms | F16 tensor replay, ms |
| --- | ---: | ---: |
| Navy | 7026 | 6474 |
| Coral | 7121 | 6538 |
| Floral | 7133 | 6557 |

The recorded event types were start, cached and success. They do not isolate transfer, encoding, sampling or decoding. Replay excludes earlier F16 inference and staging. Different run order and cache state make these unsuitable for speedup claims. Timing attribution remains open.

## Independent challenge and disposition

Four Fable 5.2 reviewers considered the same inventory, mailbox fleet-judges-g22. They supplied design assessments, not measurements.

- #729 claude-f74b067c proposed idle versus loaded measurements and an eviction check. Separate memory pressure from simultaneous compute demand.
- #730 claude-c1373d42 proposed measuring the critical path and prioritizing request ordering over an additional control plane.
- #731 claude-1fc31d37 proposed comparing transfer and sampling shares. Do not infer that NCCL universally requires identical GPUs or that a different wire precision preserves quality.
- #732 claude-8241b166 proposed repeatability controls and a contention check. A server lock rejection proves admission behavior only. It cannot measure GPU contention.

All four support retaining the current stage placement until actionable evidence emerges. The screening values in checks.md are proposed local decision rules, not vendor performance guarantees or changes to quality thresholds.

## Spark replacement matrix (R10–R11)

For each row record the pinned current hybrid provider, model requirements, candidate Dynamo release, engine and adapter versions, upstream gaps and proof for replacement. All rows start unverified for Dynamo. A model inventory must identify actual required capabilities before trials. Future unimplemented profiles are outside the comparison until accepted into scope.

| Required Spark responsibility | Pinned current hybrid provider | Model requirements | Candidate Dynamo release, engine and adapter | Upstream gaps | Proof for replacement |
| --- | --- | --- | --- | --- | --- |
| Model router and lifecycle | `llama-server` (`b13002-nvfp4-compat`, `ggml-org/llama.cpp` `e339c7d31`) on loopback `127.0.0.1:18200` (`GET /v1/models`, `POST /models/load`, `--models-max`, idle unload) | OpenAI-compatible model listing, explicit cold load and multi-model residency | Unverified (pending R11 trial) | `nvfp4-compat` upstream coverage unverified. Dynamo GB10 packaging and lifecycle parity unverified. KAI GPU fractions blocked below `r615` (standalone Dynamo serving remains eligible for R11 trial). | Preserve model names, discovery, selection, cold load, switching, eviction and recovery under concurrent use. |
| Text generation and structured planning | `LlamaCppChat` -> `http://127.0.0.1:18200/v1/chat/completions` + `JsonExtractString` (`llama-server` `b13002-nvfp4-compat`) | OpenAI-compatible GGUF chat/planning models, selectable uncensored models, structured JSON output (`edit_caption`), streaming | Unverified (pending R11 trial) | Dynamo GGUF, uncensored model selection, NVFP4 compatibility and structured JSON parity unverified. | Exercise existing OpenAI-compatible clients, selectable uncensored models, structured JSON, streaming and error handling. Verify GGUF compatibility or independently approved equivalent artifacts. |
| Vision and captioning | `LlamaCppChat` (`127.0.0.1:18200/v1/chat/completions`, optional image input) + `SparkTextEncode` optional RGB input for Magic Prompt (`127.0.0.1:18246`) | Multimodal vision-language GGUF/safetensors inputs (`qwen3vl` 8B) and image-to-text reference-edit planning | Unverified (pending R11 trial) | Dynamo image-to-text parity, preprocessing, projector support and NIXL vision disaggregation versus diffusion conditioning remain unverified. | Compare image-to-text and reference-based edit plans on fixed inputs. Verify preprocessing and projector compatibility. |
| Diffusion conditioning | Native `SparkTextEncode` (`custom_nodes/spark_text_encoder`, loopback `127.0.0.1:18246`, ComfyUI `0.48.2`, Python `3.12`, PyTorch `2.12.1`, CUDA `13.0`, 512 MiB envelope). Secondary local `CLIPLoader` (`type=ideogram4`, 8B weights). Optional experimental `patches/llama-ideogram.patch` (`127.0.0.1:18200/ideogram/encode`). | `qwen3vl` 8B (`n_embd=4096`, 36 layers), `qwen3vl_8b_int8_convrot.safetensors`, `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`, 13 taps `[1,4,7,10,13,16,19,22,25,28,31,34,36]` before `output_norm`, interleaved `[1, T, 53248]` (`float32`), `1..512` tokens, reject pad `151643`, `pooled_output=None`, Magic Prompt on/off, reference-edit masks | Unverified (pending R11 trial) | Upstream `llama.cpp` lacks native 13-tap pre-`output_norm` Ideogram conditioning. `T=512` and real `qwen3-vl-8b-abliterated-q4` GGUF parity unverified. Dynamo 13-tap and reference-edit conditioning unverified. | Match the native Ideogram profile, Magic Prompt on and off, masks, tokenization, tensor layout, metadata, bounds and reference-edit behavior. Require direct integration evidence. |
| Local agent inference | Spark host endpoint (specific client names, endpoints and concurrent latency remain unverified in audited repo files. Coding clients and tool calls are named in R11 inventory.) | Coding agent chat and tool-call requests running concurrently with image workloads | Unverified (pending R11 trial) | Configured client inventory and concurrent interactive latency unverified in repo. Dynamo concurrent tool-call latency on GB10 unverified. | Exercise configured coding clients, tool calls where used and interactive latency during concurrent image work. |
| Operations | Local loopback operation (`127.0.0.1` / `[::1]`, zero proxies, external connectivity disabled), Spark driver `580.196.07` (`121 GiB` RAM, `62 GiB` available), MSI driver `595.112.07`. `UPSTREAMS.tsv` tracks 8 ComfyUI node packs (`llama.cpp` / `nvfp4-compat` tracked outside `UPSTREAMS.tsv`). | Offline/air-gapped installs, pinned rollback, diagnostics without secret leaks, no cloud spend | Unverified (pending R11 trial) | `kubectl`, `trtllm-serve`, `dynamo` and `libnccl` absent on host. KAI GPU fractions blocked below `r615` (`r615+` required). `nvfp4-compat` upstream coverage and live link throughput unverified (`1 Gbps` is link observation only). | Demonstrate local operation with external connectivity disabled, update and restore, diagnostics, trusted routes, resource limits and no unapproved spend. |

### Optionality proof for llama.cpp Ideogram patch (R10)

`patches/llama-ideogram.patch` is optional. No workflow requires `llama.cpp` to generate diffusion conditioning. Native `SparkTextEncode` (`custom_nodes/spark_text_encoder`, loopback `127.0.0.1:18246`) runs Ideogram conditioning on Spark with standard ComfyUI `0.48.2` without patching `llama.cpp`. Local `CLIPLoader` (`type=ideogram4`) with 8B weights gives a secondary local fallback (`4B` `2560`-width fails). The hybrid baseline uses standard upstream `llama.cpp` interfaces for planning, vision and chat, and native `SparkTextEncode` for conditioning.

### Patch retirement conditions (R10)

Keep the two patch tracks separate:

1. Experimental `patches/llama-ideogram.patch`: Keep this patch optional during evaluation. Retire or drop it when upstream `llama.cpp` gives a verified equivalent, or when production uses only native `SparkTextEncode` (hybrid baseline) or an R11-approved Dynamo backend that covers all required roles. Keep regression tests (`tests/test_ideogram*.py`) and historical evidence separate (`spec.md` R10, `plan.md`).
2. Existing Spark `b13002-nvfp4-compat` (`ggml-org/llama.cpp` `e339c7d31`) change: Keep this track separate and verify upstream NVFP4 support for all Spark models before retiring the local binary or patch (`plan.md`).

### Adoption gate and rollback rule (R11)

Adopt Dynamo and a named inference backend only when every required Spark responsibility passes on GB10 and **both** efficiency and reliability improve reproducibly under `checks.md` (`R11`). If there is a tie, missing evidence or a failure on either axis, retain the hybrid baseline. Record any shortfall before revisiting on an upstream update. Keep KAI GPU fractions (`r615+` prerequisite) disqualified on current drivers while keeping standalone Dynamo serving eligible for an R11 trial. Obtain separate owner authorization before any production cutover.
