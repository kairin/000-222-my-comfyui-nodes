# Vision Lab #167 | Design, verification and handoff

**R1 is published (`d9342d9`). R2 is live-verified on Colab (T4 Steps 0–9 and L4 Steps 0–7) via Drive logs. R3 offline resolver merged in [PR #176](https://github.com/kairin/000-222-my-comfyui-nodes/pull/176) (`ec858fc`) with live dry-run still pending. R4 offline logger, reader, and R2 runtime fixes merged in PR #178 (`a5af03b`). R5 offline inventory/reconciler, `VL-168-WORKBENCH` (with polish, body-part isolation, and crop-and-stitch), `VL-168-GNM`, and `VL-168-WORKFLOW` are built with live checks pending.** Track overall status in the [requirements ledger](requirements-ledger.md) and read the [baseline validation](vision-lab-166-validation.md) alongside this handoff.

## Start a new conversation

> Read this handoff and the repository instructions. Confirm the published launcher and frozen release-v-166 commit. Preserve strict verification before Drive access. For R2, obtain live-run authorization before allocating a GPU. Stop before generation. For local R3 checks, use the read-only rclone resolver below.

Include the latest checkpoint and specify the round and whether the work is review or implementation. Never transfer credentials, private logs or pairing tokens.

## Baseline and evidence

- Repository [kairin/000-222-my-comfyui-nodes](https://github.com/kairin/000-222-my-comfyui-nodes). The application [release-v-166](https://github.com/kairin/000-222-my-comfyui-nodes/releases/tag/release-v-166) must stay at `0bae616577cc5dfcbea1d31801ceb28235382174`. Keep every published release available. #167 denotes the next product version, independent of GitHub PR numbering.
- [PR #172](https://github.com/kairin/000-222-my-comfyui-nodes/pull/172) introduced the launchers on main at `1cf1880f2e10d90d9636d97dca3860afb1705343`. Inspect that tree for `Vision_Lab_Full.ipynb` and `Vision_Lab_166_Preview.ipynb`. The release tag contains the application. Selecting it does not roll back the launcher. Do not assume the local checkout represents main.
- Full launch stopped at Step 0, zero-based cell 3. GitHub fingerprint `31c6d528f189` becomes the reported `cfb7be48d245` when one trailing ASCII space after `# --- end GitHub version check ---` is removed. The cause of the edit is unknown. Correct that source line only. Never trim arbitrary source, whitelist a hash or bypass a failed check.
- Preview ran Gradio 6.34.0 using the real build, theme and CSS. The observed 818 blocks and 251 functions establish UI construction only. Mocked libraries and replaced callbacks explain the layout-only errors on CPU and G4. Full GPU startup, inference and visual parity remain unverified.
- Compare Full steps 0, 3, 5, 7–9 with the #166 LoRA downloader and `qwen-image-gradio/model_list.py`, `tabs/drive_loras.py`, `tabs/common.py` and `app.py`. The downloader records modification time but its reuse decision checks presence, length and prior expected digest. Full Step 3 discovers files and manifest rows. Neither establishes fresh content equality for every LoRA at startup.
- Paginate every inventory listing. Compare current paths, sizes and available digests with the ledger. Weights and display entries may differ by design. Recheck live quota and keep personal audit details private.

## Product contract

1. Start local logging. Verify the open launcher against the published source before Drive, secrets or dependency work. Fail closed with the existing warnings on unavailable source or mismatch. Guard later cells and invalidate a prior success on rerun. The #166 fingerprint excludes outputs, metadata and the existing GITHUB_REF setting. Preserve that behavior and separately verify the intended source reference.
2. Enumerate all pages of published numeric release-v-* releases, excluding drafts and prereleases. Default to the highest numeric version. Allow older pins with a warning. Preserve the known #166 fallback when release discovery fails, only after launcher verification and subject to the exact commit guard. Validate selected application files against the appropriate release manifest before execution. Abort a mid-run release change.
3. After verification, connect Drive and resolve a unique private configuration. Validate schema and folder IDs, including logs, models, LoRAs, caches, datasets, exports and outputs. Resolve moved folders by ID. Missing, ambiguous or inaccessible configuration must yield a clear diagnostic before writes. Keep user-specific paths, URLs, budgets and preferences in Drive. Keep integrity rules and executable code in reviewed source. Use only HF_TOKEN and QWEN_APP_PASSWORD in Colab Secrets.
4. Use three independently collapsible peer sections for initialization, dependencies and Vision Lab. Retain text, forms, Run all order and final changelog. Use runtime controls that leave cell source unchanged. Keep one compact real Gradio builder and theme. Show unsupported tools with a reason. Preserve all #166 tools including on-demand NSFW Check. Defer tool consolidation, GNM and generation redesign.
5. **Verify on every launch. Preloading is optional.** Default unchecked. CPU with preload prepares reusable files and opens a functional preview. GPU with preload unchecked verifies and reuses files, repairs required dependencies and fetches optional ones on demand. Proposed edge cases for review — CPU unchecked opens preview without bulk downloads, GPU checked preloads before full launch. Hardware controls inference. The checkbox controls downloads. Neither suppresses verification.
6. Preserve LoRA URL rules, manifest visibility filters, incremental downloads, storage limits, full recheck and existing valid data. Treat quota, license access and runtime disk as independent constraints. Check live Drive API quota and reserve before writes. Do not use mounted disk capacity as account quota. Never silently expand the original cache limits.

## Verification and repair decisions

Keep three distinct sources of evidence. Private configuration describes desired dependencies and pinned revisions. A paginated Drive inventory describes actual files. Persistent verification ledgers record prior successful comparisons. The display manifest controls visibility only. Read existing ledgers and checksum history before creating any replacement. Preserve originals and compatibility with #166.

Each record should include logical key, category, required mode, source revision and relative filename, expected size and digest with provenance, Drive file ID and version, observed digest, method, timestamp and status. Recheck the file version before committing a result. Avoid conflicting writes from simultaneous sessions.

| Situation | Required behavior and test |
|---|---|
| Quick check on every launch | Compare expected revision, ID, size and current Drive SHA-256 with trusted evidence. Unchanged files require zero weight downloads. |
| Rename or move | Resolve by stable ID, verify content, then update private inventory. |
| Missing record or unavailable Drive digest | Hash the existing bytes against trusted source evidence first. Without an expected digest label integrity unknown. Never promote size alone to verified. |
| Changed size, version or same-size substitution | Target the affected file for revalidation. Exclude invalid content from use. |
| New upstream revision | Report availability and keep the selected pin. |
| Missing or invalid required file | Check access and space, stage repair, verify and publish only the valid replacement. Block the affected operation if unresolved. |
| Optional missing file | List it. Preload eligible items when requested, otherwise fetch on demand. |
| Interrupted transfer or ledger write | Resume where supported or retry. Preserve last good files and records. No partial file may be marked complete. |
| Full verification | Preserve FORCE_REVERIFY and offer Reverify All to read and hash every selected file. |
| Partial listing or permission failure | Mark inventory incomplete. Never interpret unseen files as deleted or start bulk repairs. |

Dashboard rows cover LoRAs, display manifest, VAEs, generation, detection, segmentation, classification and packages. Show verified, missing, invalid, unknown and pending counts, live free space, expected download bytes and last sync. Provide View Details, Reverify All and Repair Missing. Distinguish file integrity, successful model loading and successful inference.

## Logging and retrieval

Begin locally before verification. After authorized Drive configuration resolution, backfill local events and maintain a private session index with run ID, launcher fingerprint, release, commit, mode, current step, heartbeat, sync status and log references. Capture sanitized output and exceptions, hardware, quota, download decisions, app startup and final status. Sync after cells, periodically during long operations, on errors and at shutdown. Verify readback, retry failed writes and show outstanding local data. Never log secret values, authenticated URLs or private image content.

Test retrieval from a separate Drive client using the index and session ID. Match the release and last sync, inspect gaps and return the first failure. Stale heartbeat means possibly interrupted. A pre-mount failure or sudden shutdown can leave only local output. Keep a local export option. CLI session visibility does not guarantee browser runtime file access.

## Work breakdown and acceptance checklist

| Round | Depends on | Deliverable and exit evidence |
|---|---|---|
| [x] R1 | None | Published the one-space correction in [PR #175](https://github.com/kairin/000-222-my-comfyui-nodes/pull/175). Both fingerprints, syntax, release pin and pre-Drive failure checks passed. |
| [x] R2 | R1 | Test the full launcher against its corresponding published candidate source without weakening checks. Record the source ref explicitly. A branch copy comparing against unchanged main should fail. On an authorized GPU run capture steps 0–9, actual release and hardware, Drive log readback, app checksums, model preparation, login and tabs. Stop before generation. Record first failure and resolve before broader changes. (2027-01-01 Drive logs: `run-20270101T114956Z.log` on Tesla T4 15.0 GiB passed Steps 0–9, `cfb7be48d245`, `release-v-166` 62 files verified, `torch 2.16.0+cu132`, `diffusers 0.44.0.dev0`, `left out: none`, 40 model files verified with 0 failed, Gradio live and `YOLO26` image `18.3s`, separate-client `gdrive` log readback. `run-20270101T112130Z.log` on NVIDIA L4 22.5 GiB passed Steps 0–7 and disconnected in Step 8. Earlier CPU check verified `cfb7be48d245` against `main` and `release-v-166` discovery. Discovered bugs: OOM VRAM leak after Ideogram failure, hidden `gr.Error` text and silent cancellation in `live_console.py`, redaction-order bug where short secret replacement ran before URL regex, Gradio `ClientDisconnect` upload loop, and 30s `get_ipynb` vs `colab exec` timeout gap.) |
| [ ] R3 | R2 | Define private configuration and path resolver. Dry-run existing folders, moved IDs, duplicates and denied access. Demonstrate no data moves or public personal paths. ([PR #176](https://github.com/kairin/000-222-my-comfyui-nodes/pull/176) (`ec858fc`) merged `scripts/vision_lab_drive_resolver.py` and 23 passing offline tests, including the fixed `fake_rclone` mock. Live dry-run with private `CONFIG_PARENT_ID` remains pending.) |
| [ ] R4 | R3 | Add session index, sanitized logging and retrieval. Demonstrate pre-mount failure, Drive outage, retry, recovery, incomplete session detection and retrieval in another client. (Offline implementation built in `scripts/vision_lab_session_log.py`, `scripts/vision_lab_log_reader.py`, and `tests/test_vision_lab_session_log.py`. Wiring into the `#167` launcher and live separate-client Drive check remain pending.) |
| [ ] R5 | R3, R4 | Build read-only inventory and ledger reconciliation. Test every verification row above with fixtures, including over 100 files, separate visibility records and a same-size substitution. Report planned repairs without downloads. (Offline implementation built in `scripts/vision_lab_drive_inventory.py`, `scripts/vision_lab_reconciler.py`, and `tests/test_vision_lab_r5_inventory.py`, `22 passed`; live Drive check pending.) |
| [ ] R6 | R5 | Integrate LoRA downloader and staged dependency repair. Test interrupted writes, low quota, denied models, pinned revisions and a second run with zero redundant downloads. Demonstrate #166 can still read its records. |
| [ ] R7 | R6 | Integrate three sections, runtime controls, dashboard and real CPU/GPU callbacks. Test all four hardware/preload combinations, collapsed Run all, Drive selection, compact visual parity and disabled GPU actions on CPU. |
| [ ] R8 | R7 | Run end-to-end CPU preparation followed by fresh GPU reuse. Verify old-pin warning and rollback, logging and release manifest. Update repository and notebook changelogs. Review evidence before any publication. Retain #166 and all earlier releases. |

**R2 publication decision.** Commit `d9342d9` published the corrected launcher with fingerprint `cfb7be48d245`. Live Colab startup is verified on T4 (Steps 0–9) and L4 (Steps 0–7). Runtime fixes are tracked under `VL-167-R2-FIX` for `#167` publication and retest.

## R3 local Drive access (2027-01-01)

Use a Google Drive remote already configured in local rclone. Keep its credentials on that machine. The [resolver](../scripts/vision_lab_drive_resolver.py) uses folder IDs so moving or renaming a folder does not change its identity. It needs no mount and makes no changes to Colab.

Set `REMOTE_ALIAS` to the local alias without a trailing colon and `CONFIG_PARENT_ID` to the Drive ID of the folder containing the private JSON file. Keep these values outside Git.

```bash
uv run --no-project python scripts/vision_lab_drive_resolver.py \
  --remote-alias "$REMOTE_ALIAS" --config-parent-id "$CONFIG_PARENT_ID" \
  --config-name vision-lab.json --dry-run
```

The file must contain exactly this structure. Replace the example strings with distinct Drive folder IDs. Key names are case-sensitive.

```json
{
  "folders": {
    "logs": "LOGS_ID",
    "models": "MODELS_ID",
    "LoRAs": "LORAS_ID",
    "caches": "CACHES_ID",
    "datasets": "DATASETS_ID",
    "exports": "EXPORTS_ID",
    "outputs": "OUTPUTS_ID"
  }
}
```

The command looks for one matching filename directly under the parent, reads at most 64 KiB of configuration plus one overflow detection byte, then checks each folder's ID and type. It does not inventory folder contents or write to Drive. Missing, ambiguous or inaccessible entries block the check. A successful redacted plan establishes metadata access only. It does not establish write access or file integrity.

## Checkpoint to update after each round

- R1 is complete (`d9342d9`). Track overall status in the [requirements ledger](requirements-ledger.md).
- R2 is live-verified via 2027-01-01 Drive logs: `run-20270101T114956Z.log` (Tesla T4 15.0 GiB) passed Steps 0–9 (`cfb7be48d245`, `release-v-166` 62 files verified, `torch 2.16.0+cu132`, `diffusers 0.44.0.dev0`, `left out: none`, 40 model files verified with 0 failed, Gradio live and `YOLO26` image `18.3s`, separate-client `gdrive` readback). `run-20270101T112130Z.log` (NVIDIA L4 22.5 GiB) passed Steps 0–7 and disconnected in Step 8. Earlier CPU check (`vision-lab-r2-cpu`, Python `3.13.18`) verified `cfb7be48d245` against `main` and exposed a 30s `blocking_request('get_ipynb')` vs `colab exec` timeout gap. Branch-vs-main mismatch negative check remains pending. Runtime fixes (`VL-167-R2-FIX`) cover `HEAVY_LOCK` concurrency protection, `qwen-image-gradio/app.py` Qwen-Image OOM cleanup parity, partial-OOM module rollback, wrapped OOM detection, pre-`claim_heavy` Ideogram `< 17 GiB` guard, `gr.Error` display with `batch_with_selection` and `compare_batch` friendly labels, captured-session cancellation logging, non-blocking Free VRAM skip when busy, and `user:pass@` URL redaction in `scripts/vision_lab_session_log.py` (`tests/test_vision_lab_vram_manager.py`: `16 passed`; `tests/test_vision_lab_live_console_fixes.py`: `12 passed`). The Gradio `ClientDisconnect` upload loop remains open under `VL-167-R2-FIX` / `#167` follow-up.
- [PR #176](https://github.com/kairin/000-222-my-comfyui-nodes/pull/176) (`ec858fc`) merged the R3 resolver and 23 passing offline tests in `tests/test_vision_lab_drive_resolver.py` (including the fixed `fake_rclone` mock).
- R4 offline logger, reader, and `VL-167-R2-FIX` merged to `main` via PR `#178` (`a5af03b`). R4 lives in `scripts/vision_lab_session_log.py`, `scripts/vision_lab_log_reader.py`, and `tests/test_vision_lab_session_log.py` (`16 passed`), with bounded local file reads, active `in_progress` verdict handling, single-line append plus incremental SHA-256, and CodeQL taint-safe literal redaction and boolean reporting. Wiring into the `#167` launcher and live separate-client Drive check remain pending.
- R5 offline inventory and reconciler are built in `scripts/vision_lab_drive_inventory.py`, `scripts/vision_lab_reconciler.py`, and `tests/test_vision_lab_r5_inventory.py` (`22 passed`). Live Colab Drive API v3 and local `rclone` inventory dry-run remain pending.
- `VL-168-WORKBENCH` Photo Tray, Prep & Mask Workbench, per-model reference guidance, and face-transfer fixes are built with usability polish (1-click `Match Image 1 size (0×0)` button, Workbench `Set Qwen output to 0×0 (match image size)` checkbox, stale `second`/`mask`/`editor` clearing on LoRA mode switch keeping the 5-tuple, `editor.change` wired to `update_recipe`, Photo Tray labels `Set Qwen Scene` / `Set Qwen Ref #2` / `Set Ideogram Base`, and `mask_path`-first save order), geometry-preserving Crop-and-Stitch (`qwen-image-gradio/tabs/crop_stitch.py`), and coarse-to-fine body-part isolation (`qwen-image-gradio/tabs/body_parts.py`: Face Mesh V2 with `cull_measure.ROI_SCALE`, YOLO26-pose 17-keypoint boxes, NudeNet `xyxy` live adapter, optional SAM 3 refinement) wired into the `Body Parts & Crop-Stitch` sub-tab. Offline tests: `tests/test_vision_lab_crop_stitch.py` (`9 passed`), `tests/test_vision_lab_workbench.py` (`13 passed`), `tests/test_vision_lab_face_transfer_fixes.py` (`18 passed`), and `qwen-image-gradio/tests/test_lora_inputs.py` (`4 passed`). Remaining live-Colab gates: Gradio 6 CPU preview, GPU SAM 3 auto-mask with Qwen and Ideogram face transfer, and `qwen-image-gradio/tests/test_app_tabs.py` (requires `torch` and `ultralytics` on GPU runtime).
- `VL-168-GNM` Apache-2.0 integration is built via `qwen-image-gradio/tabs/gnm_adapter.py` (`google/GNM@aa3c115` and `google/gnm-v4`, no GPL-3.0 wrappers, no JAX/Mitsuba/Dr.Jit/LLVM in the default PyTorch environment, storage routing for `glr_edge_xxs` vs `gmr_vit_large`/`glr_vit_large`, 729-point `landmarks_to_region_mask`, pure-NumPy `project_mesh_normals_and_depth`, fail-closed `run_gnm_region_mask`) and opt-in ComfyUI V3 package `node_library/geometry/spark_gnm_reconstruct/nodes.py` (`GNMReconstruct`, fail-closed `DEFAULT_GNM_COMPAT` with `verified: False`). `scripts/colab_stage_pipeline.py` and `notebooks/consolidated_comfy_colab.ipynb` remain untouched. Offline tests: `tests/test_vision_lab_gnm_integration.py` (`10 passed`), `tests/test_node_library.py` (`5 passed`), and `tests/test_consolidated_colab_pipeline.py` (`35 passed`). Remaining live-Colab gates: verify `google/GNM` weights, 729-point provisional region index mapping, and `GNMReconstruct` runtime before flipping `verified` to `True`.
- `VL-168-WORKFLOW` single-pass, stage-batched elderly and patient photo prep workflow is built via `qwen-image-gradio/tabs/batch_photo_pipeline.py` and `qwen-image-gradio/tabs/patient_workflow.py` (`Batch photo prep` tab wired into `qwen-image-gradio/app.py` under `g-make` with `Open first flagged item in Prep & Mask →`). Covers explicit consent (fail closed), `MIN_AGE_SAFETY_FLOOR = 18.0`, multi-person age filtering (`isolate_elderly`, `review_all_multi`, `skip_multi`), exposed-anatomy quarantine (`review_required`) with boxed/blurred previews and face-protected `attire_prepass` (enforced via face-preserving composite on live Qwen and Ideogram backends), non-generative ICA Singapore `400×514` passport crop (`generative_face_edit: False`), upper-body/side/full-body outputs, and stage-batched VRAM release (`try/finally` across `people_detect`, `face_age_triage`, `anatomy_detect`, `segment_and_passport`, `generate_outputs`, and `free_vram`). Offline verification: `tests/test_vision_lab_patient_workflow.py` (`14 passed`), `tests/test_vision_lab_patient_workflow_ui.py` (`5 passed`), `tests/test_vision_lab_face_transfer_fixes.py` (`18 passed`), and real Gradio `6.34.0` `app.build()` smoke test (`blocks=993`, `fns=306`). Stamped in `qwen-image-gradio_20270101-163822_2a3a37c2b37b.ipynb` for next increment `release-v-168` (`release-v-167` and `release-v-166` remain frozen). Remaining live-Colab gate: verify on GPU with real YOLO26, face-age ONNX, NudeNet, SAM 3, and Qwen/Ideogram weights.
- Frozen `release-v-166` (`0bae616577cc5dfcbea1d31801ceb28235382174`) and `Vision_Lab_Full.ipynb` (`cfb7be48d245`) remain untouched.
- Local rclone accepted the configured root and rejected a nonexistent ID. The legacy folder probes returned exit 3 (path not found). This does not establish that the folders were deleted.
- Run the seven-folder check once the private configuration location is known. Record only sanitized results.
- Rollback — preserve the original launcher snapshot and #166 tag. Keep private data compatible. Never move a published tag.
