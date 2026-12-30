# Offline implementation evidence · 2026-12-15

This increment uses the working trees in [the source inventory](sources.md). Results concern the tested files only. Original task states remain unchanged. A matching snapshot covers specification files, not subsequent implementation edits.

## Assignment and analysis

| Owner | 011 IDs | Source obligations | Result and next gate |
| --- | --- | --- | --- |
| Coordinator | T001–003, T014 | FR-001, FR-007 | All 32 fingerprints and all 173 qualified task states matched. Twelve synthetic checks passed, including missing checkout, malformed state, path traversal and pointer drift. |
| Editing team | T004–005 | FR-002, 008 FR-001–031 and SC-001–011 | Team mapped all 49 tasks. The public rehearsal produced 48 ordered dry runs, reproduced by the coordinator. 53 tests passed in an isolated public copy including two new rehearsal tests. No page inspection or private photo preparation. |
| Migration team | T006–007 | FR-003, 009 FR-001–023 and SC-001–008 | Retain all five open owner decisions and separate editor proof from copy tests. |
| Encoding team | T008–009 | FR-004, 010 R1–7 | Reconcile the examples and error matrix at 010 T002 before T012. Existing downstream ticks do not prove the prerequisites. |
| Encoding team and coordinator | T010–011 | FR-005, 010 R8–11 and T013–014 | The comparison controls ran on CPU. All roles and both improvement measures are required. Keep hybrid pending T014 and T018–023. |
| Batch evaluation by encoding team and coordinator | T012–013 | FR-006, 010 R12–13 | CPU-only synthetic tests include missing mounts, mismatched remote hashes, interruption and duplicate prevention. No real transfer, GPU trial or independent recovery after shutdown. |

## Reproduction and limits

- Follow the [quickstart](quickstart.md) in the master checkout. In 008 run `uv run --no-project python -m scripts.auto_remove_replace.rehearse --out "$(mktemp -d)"` with public fixtures. The rehearsal rejects network clients. It cannot replace T012, T031 or the private portion of T032.
- In 010 use the named local test interpreter with the project dependencies already installed. Run `CUDA_VISIBLE_DEVICES="" uv run --python "$TEST_PYTHON" --no-project --with pytest python -m pytest -p no:cacheprovider -q tests/test_colab*.py tests/test_subject_depth.py tests/test_ideogram_compare_mutations.py`. All 46 tests and five subtests passed after switching from an environment missing PyTorch. Use uv for every Python invocation, including legacy examples in the source procedures. Prepare dependencies on CPU before any allocation.
- The shared baseline passed. The master quality script returned success with 132 registry tests. Its nested all-file hygiene step warned because a protected skill file cannot be opened for writing. Separate changed-file results appear below. ShellCheck also reported existing SC2317 notices in scripts/comfygo-gcd-harness.sh.

## Acceptance sequence

008 T012 timeouts do not establish a fallback. Keep dependent checks open. Record only pre-save evidence at T043, including repeatable builds. Require T044 and separate permission before T045. Verify the server count and fingerprint after the save, then obtain T046 owner confirmation. Repeat any affected containment and anatomy checks after tuning. Retain the full v1 correction list for T027. The 010 team mapped all 13 requirements to 34 tasks. Keep cloud work independent of routing and preserve all source-specific review requirements.

## Independent review of 011

The non-author reviewer mapped all seven functional requirements and six success criteria to the 14 master tasks. The reviewer accepted the boundaries subject to clarification of SC-008 timing above and rejection of duplicate path spellings. Both dot segments and doubled separators reproduced a false match before the fix. The checker now rejects both. This review does not replace 008 T044, the 009 editor review or the named 010 reviewers.

## Local reproduction

- **008 T031.** The coordinator opened the public workflow by file drop in a fresh headless browser on an isolated CPU-only test installation with custom nodes disabled. The editor loaded 185 top-level nodes. Seven unresolved instances belonged to exactly the expected six types. The editor also reported four absent models and two unset media inputs. No unexpected missing built-in types appeared. The disposable server was stopped. This check does not satisfy SC-010.
- **009 T085 and T089.** Two failing controls demonstrated repeated inputs and cache handling that hid an execution error. The implementation now varies masks and reports the execution error first. The independent rerun of test_native_equivalence.py and test_workflow_migrate.py passed all 20 tests. The largest synthetic apply replaced 150 nodes in 0.02 seconds against a five-second limit.
- **010 T009.** The panel team reproduced a stale weight display and passed nine status tests with 13 browser-script scenarios after correction. The non-author review separately reproduced a protocol error. Both zero and one encoder entry were shown as refused with no standby POST. An independent control also found nonfinite pooled data and incompatible masks passed verified decoding. These findings prompted 011 T015–018. The initial 54 Spark, 35 Ideogram and 39 batch test passes alone did not establish acceptance.

## Follow-up controls

The review above covered the initial 14 tasks. Four follow-up tasks T015–018 address the gaps detected during evaluation.

- **T015.** The new post-execution regression failed with a refusal before the fix. Only an identity rejection explicitly marked before execution now yields refused. The worker marks that narrow branch. All other 409 outcomes remain held. Neither the early nor late fault submits to standby.
- **T016.** Verified binding and decoding now check each row's auxiliary tensors, finite metadata, shape, binary attention mask, pooled output, duplicate fields and orphan keys. Both canonical legacy and valid verified multi-row examples still pass. The legacy decoder remains separate.
- **010 working tree.** On base 75998b0 with these changes, the coordinator reran the CPU-only test interpreter against tests/test_spark*.py, tests/test_ideogram*.py, tests/test_colab*.py and tests/test_subject_depth.py. Before receipt work, 137 tests and 41 subtests passed with exit 0. Ruff passed on the eight routing and tensor files. The encoding team separately reran 59 Spark tests. The metadata examples in [producer.md](contracts/producer.md) matched the synthetic status identity, request binding, decoded reply and digest. A verified native profile supplies no evidence of a vision planner.
- **Master verification.** All changed-file hooks passed. Repeating scripts/verify-quality.sh in a writable isolated copy with the project interpreter completed all hygiene hooks and all 132 registry tests, exit 0. The existing ShellCheck SC2317 advisory remains.

- **Independent rerun.** The non-author reviewer observed 0 encoder entries and a refusal before admission, 1 entry and a held outcome after execution, and zero standby submissions in both cases. The 59 Spark tests passed in the actual checkout. The coordinator independently confirmed all 32 original source fingerprints after changes.
- **Migration follow-up.** All 61 native and migration tests passed in a second run. The team's record and rendered-table checks passed. Remaining gaps include timed evidence lookup, explicit generator-cost regression coverage, editor behavior, the missing walkthrough fixture, 12 unrun third-party cases and the five owner decisions. No paid provider was invoked.

- **T017 candidate.** An independent synthetic POST followed by a timed-out history poll reproduced the missing receipt before the change. The new record existed before polling and a second process call returned held with no second POST. The staged 010 copy passed 142 CPU-only tests and 41 subtests, plus 132 registry tests and the full hygiene hooks. The shared baseline passed in all three source checkouts.
- **Remaining acceptance.** Preserve the initial 010 contract as dated evidence. The [producer supplement](contracts/producer.md) records the corrected admission semantics and example frames. Source T002 freeze and final T012 review of the complete source evidence remain open. No receipt proves remote durability or permission to retry.
- **Final 010 checkout.** Both installed receipt files matched the tested hashes. The full source rerun passed 142 tests and 41 subtests with exit 0, including 24 batch tests. Only mocked acknowledgements and local test workers were used.

## Acceptance issue analysis · 2026-12-15

The editing, migration and encoding teams decomposed the five open decisions into [18 work packages](tasks.md#acceptance-work-packages). The [solution tables](solutions.md) describe the source obligations and independent acceptance tests. The original task and evidence snapshots remain unchanged.

| Master task | Evidence from the current source | Required control |
| --- | --- | --- |
| T019 | In 008 run.py an empty execution list is replaced by the keys of the history outputs. A missing stand-in output does not establish that the node was skipped. | Feed a synthetic history entry with only a preview and no execution events. Require an unknown result for 2c. Preserve the preview as output evidence. Both prior timeout causes remain unconfirmed. |
| T024–027 | The 009 record and rendering checks passed, but the existing synthetic apply timing does not measure how long it takes the owner to find evidence. | Time the lookup separately and retain the generator and reference-count invariants on migrated copies. |
| T028 | The coordinator independently reproduced acceptance of boolean true and floating 1.0 by the 010 status matcher with a pinned integer 1. Integer 2 was rejected. This was a pure function check without a request. | Reject both malformed identities before dispatch. Preserve the valid integer case. |
| T031–033 | The current R11 comparison lacks a complete set of independently verified roles. | Keep the hybrid baseline. A missing role, tied metric or unproven restoration must preclude adoption. |
| T034–036 | In a temporary synthetic run the coordinator declared a receipt and a result as expected. With only a matching receipt in both directories, the current 010 verifier reported one verified file. Neither side contained the expected result. A mock supplied both remote responses. | Require a trusted, independently retained expected inventory before treating file verification as batch completion. The missing result must block completion, with no automatic generation. |

The independent Spec Kit reviewer found all five issues actionable and all 18 packages mapped. The revision assigns migration foundation checks to 011 T024, releases T025 and T026 after that prerequisite, preserves the 009 pack and licence gates, distinguishes signed-out evidence from Leaf 13 proof and qualifies the overlapping batch task IDs.

**T028 resolved in the 010 working tree.** The two malformed versions failed the new control before the correction. The routing team verified zero submissions to malformed workers and 60 passing Spark tests. The coordinator verified both final file digests in [solutions.md](solutions.md) and independently ran the combined Spark, Ideogram, batch and depth suites on CPU. All 143 tests and 45 subtests passed. The 010 baseline passed and the isolated quality run passed all 132 registry tests and hygiene hooks. This closes T028 only. T029 and T030 still require the protocol freeze and independent source verdict.

## Offline wave and DBOS alignment · 2026-12-31

Five parallel subagents (`W1` to `W5`) completed offline code fixes, consolidated Colab tooling, and Tier 1 DBOS workflows on branch `20261231-020921-kandinsky-dbos-wave`. See [the wave trace](../../docs/fleetd-wave-20261231.md) for context IDs and FleetD gap findings.

- **011 T019 (execution evidence)**: `scripts/auto_remove_replace/run.py` now keeps `executed_nodes` strictly from websocket events and records `output_nodes` and `execution_evidence` (`verified` or `unknown`). Preview-only history with empty websocket events returns `executed_nodes == []` and `execution_evidence == "unknown"`. `scripts/auto_remove_replace/build.py` allows the wildcard literal `0.0.0.0` alongside `127.0.0.1` so `docs/ideogram-llama.md` passes leak checks.
- **Spark AR-01 and AR-02 (`spark-model-selection` T013 to T017)**: `spark_krea_llama/__init__.py` requires callable `LlamaCppChat.validate_model` before image encoding or POST while keeping text-only `krea-qwen27b` behavior intact. `llama_cpp_chat/model_inventory.py` and `__init__.py` normalize nonempty status values with `model_status()` across inventory, initial load, and bounded polling with one `/models/load` request. `T012` and `T018` remain open for live ComfyUI verification.
- **Node catalog sync**: Added `LlamaCppIdeogramEncode`, `SparkPromptModels`, `SparkInspectImage`, `SparkPrepareImage`, and `SparkSavePreparedImage` to `node_library/inventory.json`, `custom_nodes/spark_node_details/web/catalog.js`, and `node_library/README.md` (117 node types total).
- **Colab batch, Kandinsky pipeline, and Vision Lab**: `scripts/batch_stage.py` attributes only newly created files or hash-verified `verified_reuse` paths and holds empty jobs. `scripts/character_batch.py` discovers `SaveImage` output nodes (supporting Krea node `"29"`). `scripts/colab_stage_pipeline.py` and `scripts/build_consolidated_colab.py` generate `notebooks/consolidated_comfy_colab.ipynb` with verified module digests, ordered stage controls, spatial ROI transforms, and disabled-by-default GNM guards. `qwen-image-gradio` adds per-session locked selection across Qwen and Ideogram.
- **Tier 1 DBOS workflows**: `scripts/dbos_workflows.py` and `tests/test_dbos_workflows.py` add self-hosted DBOS 3.9.0 workflows (`colab_stage_operator_workflow`, `drive_migration_workflow`, `live_comfy_window_workflow`, `spark_gpu_benchmark_workflow`) with offline negative controls for `011 T035` and `011 T033`.
- **Hook-deferred task checkoffs**: The local Spec Kit pre-tool hook blocks direct edits to `specs/002-model-gc/tasks.md` (`CUR-004` `T080`, verified by both unsafe-name tests) and `specs/011-comfyui-platform/tasks.md` (`T019`). Use `/speckit-implement` or `/speckit-tasks` to check off both lines. Live GPU, Colab, Drive, and owner-window gates stay open.
