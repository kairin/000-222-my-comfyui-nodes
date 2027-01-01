# Requirements and evidence ledger

Snapshot date: `2027-01-01`
Baseline `main` commit: `a5af03b`

This page is the single front-door index for owner requests, implementation status, and recorded proof in this repository. Detailed designs and task lists remain in their linked documents.

## Evidence status vocabulary

Each requirement row uses one of six status labels. Offline or mocked tests do not count as `Live verified`.

| Status | Meaning and required proof |
| --- | --- |
| `Published / Frozen` | Tagged or merged baseline verified on GitHub, with a tag or commit SHA. |
| `Live verified` | Ran on the target runtime with recorded log or readback evidence. |
| `Partially live-verified` | A named subset ran on a live runtime. Remaining live checks appear in the gap column. |
| `Built (offline verified)` | Merged to `main` and offline or mocked tests pass. Live checks wait for runtime access. |
| `Not started` | Specified in a handoff or spec. No code exists on `main`. |
| `Blocked / Waiting` | Waiting on an owner decision, upstream fix, or runtime authorization. |

## Vision Lab #166 baseline and #167 rounds

The `#166` application release stays frozen at `release-v-166`. Product version `#167` tracks the next launcher and runtime iteration, independent of GitHub PR numbers.

| ID | Request | Status | Evidence | Remaining gap |
| --- | --- | --- | --- | --- |
| VL-166-BASE | Frozen `#166` application release. | `Published / Frozen` | Tag `release-v-166` at `0bae616577cc5dfcbea1d31801ceb28235382174`. | None. Keep the tag immutable. |
| VL-166-LAUNCH | Full GPU and CPU preview launchers with release selector. | `Built (offline verified)` | PR `#172` (`1cf1880`), [`Vision_Lab_Full.ipynb`](../Vision_Lab_Full.ipynb) (25 cells), [`Vision_Lab_166_Preview.ipynb`](../Vision_Lab_166_Preview.ipynb) (`d593f5402534`, 5 cells), [`docs/vision-lab.md`](vision-lab.md). | Track live GPU run under `VL-167-R2`. |
| VL-166-REF | Offline `#166` UI reference and validation baseline. | `Live verified` | PR `#173` (`d7d5261`), PR `#174` (`3e37a97`): 38 screenshots, 38 HTML pages, [`index.html`](vision-lab-166-reference/index.html), [`Vision-Lab-Reference.pdf`](vision-lab-166-reference/Vision-Lab-Reference.pdf), [`FINDINGS.md`](vision-lab-166-reference/FINDINGS.md), [`vision-lab-166-validation.md`](vision-lab-166-validation.md). | CPU layout capture only. Proves UI construction, not Drive access or inference. |
| VL-167-R1 | Fix trailing ASCII space in Step 0 launcher check. | `Published / Frozen` | PR `#175` (`d9342d9`). [`Vision_Lab_Full.ipynb`](../Vision_Lab_Full.ipynb) fingerprint is `cfb7be48d245`. | None. |
| VL-167-R2 | Live Colab test of `Vision_Lab_Full.ipynb` (Steps 0 to 9). Stop before generation. | `Live verified` | 2027-01-01 sanitized Drive logs. `run-20270101T114956Z.log`: Tesla T4 15.0 GiB, Steps 0 to 9 passed, `cfb7be48d245`, `release-v-166` 62 files verified, `torch 2.16.0+cu132`, `diffusers 0.44.0.dev0`, `left out: none`, 40 model files verified with 0 failed, Gradio live and `YOLO26` image `18.3s`, separate-client `gdrive` log readback. `run-20270101T112130Z.log`: NVIDIA L4 22.5 GiB, Steps 0 to 7 passed, disconnected in Step 8. | Branch-vs-main mismatch negative check pending. Headless 30s `get_ipynb` fast-path. Live bug fixes tracked under `VL-167-R2-FIX`. |
| VL-167-R2-FIX | Live R2 runtime fixes for OOM recovery, console errors, and redaction order. | `Built (offline verified)` | [`qwen-image-gradio/tabs/gpu.py`](../qwen-image-gradio/tabs/gpu.py) and [`qwen-image-gradio/app.py`](../qwen-image-gradio/app.py) (`HEAVY_LOCK` protection, Qwen-Image OOM cleanup parity, partial-OOM rollback, wrapped OOM detection). [`qwen-image-gradio/tabs/ideogram.py`](../qwen-image-gradio/tabs/ideogram.py) pre-`claim_heavy` `< 17 GiB` guard. [`qwen-image-gradio/tabs/live_console.py`](../qwen-image-gradio/tabs/live_console.py) (`gr.Error` display, `batch_with_selection` and `compare_batch` labels, captured-session cancel logging, non-blocking Free VRAM skip when busy). [`scripts/vision_lab_session_log.py`](../scripts/vision_lab_session_log.py) (`user:pass@` URL redaction, redaction order). Tests: [`tests/test_vision_lab_vram_manager.py`](../tests/test_vision_lab_vram_manager.py) (`16 passed`), [`tests/test_vision_lab_live_console_fixes.py`](../tests/test_vision_lab_live_console_fixes.py) (`12 passed`). | Gradio `ClientDisconnect` upload loop. Publish `#167` release and retest on Colab. |
| VL-167-R3 | Private Drive config and stable folder-ID resolver. | `Built (offline verified)` | PR `#176` (`ec858fc`), [`scripts/vision_lab_drive_resolver.py`](../scripts/vision_lab_drive_resolver.py), [`tests/test_vision_lab_drive_resolver.py`](../tests/test_vision_lab_drive_resolver.py) (23 passed, including `fake_rclone` mock fix), CodeQL 3/3 passed. | Live read-only dry run with private `CONFIG_PARENT_ID` via local `rclone`. |
| VL-167-R4 | Session index, sanitized logs, and separate-client retrieval. | `Built (offline verified)` | Design in [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md). Built [`scripts/vision_lab_session_log.py`](../scripts/vision_lab_session_log.py), [`scripts/vision_lab_log_reader.py`](../scripts/vision_lab_log_reader.py), and [`tests/test_vision_lab_session_log.py`](../tests/test_vision_lab_session_log.py) (`16 passed`). Covers bounded local reads, active `in_progress` verdicts, single-line append with incremental SHA-256, and CodeQL taint-safe literal redaction and boolean reporting. | Wire into `#167` launcher and run live separate-client Drive check. |
| VL-167-R5 | Read-only paginated Drive inventory and ledger reconciliation. | `Built (offline verified)` | [`scripts/vision_lab_drive_inventory.py`](../scripts/vision_lab_drive_inventory.py) (read-only paginated Drive API v3 and `rclone lsjson` adapters, `>100` files, fail-closed), [`scripts/vision_lab_reconciler.py`](../scripts/vision_lab_reconciler.py) (stable Drive ID move/rename, same-size substitution, legacy `#166` `verified.json` baseline, separate `lora_manifest.json` visibility, `colab_disk` vs `drive` storage tiers, upstream unavailability advisories, 8-category dashboard summary), [`tests/test_vision_lab_r5_inventory.py`](../tests/test_vision_lab_r5_inventory.py) (`22 passed`). | Live Colab Drive API v3 and local rclone inventory dry-run. Wire into R6 repair and R7 dashboard. |
| VL-167-R6 | LoRA downloader and staged repair. Keep `#166` compatibility. | `Not started` | Design in [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md). | Test interrupted writes, low quota, pins, and zero repeat downloads. |
| VL-167-R7 | Three collapsible sections, runtime controls, dashboard, and real callbacks. | `Not started` | Design in [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md). | Test four hardware and preload modes plus UI parity. |
| VL-167-R8 | End-to-end CPU prep to GPU reuse, rollback, changelogs, release manifest. | `Not started` | Design in [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md). | Run full end-to-end checks before publishing `#167`. |
| VL-168-WORKBENCH | Separated Photo Tray, Prep and Mask Workbench, per-model reference guidance, and face-transfer fixes. | `Built (offline verified)` | [`qwen-image-gradio/tabs/photo_tray.py`](../qwen-image-gradio/tabs/photo_tray.py), [`qwen-image-gradio/tabs/workbench.py`](../qwen-image-gradio/tabs/workbench.py) (EXIF-safe crop, face auto-crop min 256 px, aspect pad, brush and SAM 3 mask, model-input preview, compatibility checks), [`qwen-image-gradio/app.py`](../qwen-image-gradio/app.py), [`qwen-image-gradio/tabs/lora_inputs.py`](../qwen-image-gradio/tabs/lora_inputs.py), [`qwen-image-gradio/tabs/ideogram.py`](../qwen-image-gradio/tabs/ideogram.py), [`qwen-image-gradio/tabs/photo_history.py`](../qwen-image-gradio/tabs/photo_history.py), [`qwen-image-gradio/tabs/live_console.py`](../qwen-image-gradio/tabs/live_console.py). Tests: [`tests/test_vision_lab_workbench.py`](../tests/test_vision_lab_workbench.py) (`11 passed`), [`tests/test_vision_lab_face_transfer_fixes.py`](../tests/test_vision_lab_face_transfer_fixes.py) (`16 passed`). Frozen `release-v-166` (`0bae616577cc5dfcbea1d31801ceb28235382174`) untouched. | Live Colab Gradio 6 verification (CPU preview and GPU SAM 3 auto-mask with Qwen and Ideogram face transfer). |

## Other active repository workstreams

These rows link to authoritative documents instead of copying their content.

| ID | Request | Status | Evidence | Remaining gap |
| --- | --- | --- | --- | --- |
| COLAB-STORAGE | Unified `MyDrive/ComfyUI/` tree and Vision Lab photo history. | `Built (offline verified)` | PR `#171` (`b88322a`), [`docs/colab.md`](colab.md). | Clean Colab and Drive API SHA-256 checks in [`docs/colab.md`](colab.md#acceptance-checks). `#166` Vision Lab retains `My Drive/colab-data` per [`docs/vision-lab.md`](vision-lab.md). |
| COLAB-DBOS | Consolidated Colab pipeline, 4 DBOS 3.9.0 workflows, Spark `AR-01`/`AR-02`, 117-node catalog. | `Built (offline verified)` | PR `#170` (`b80be26`), [`docs/fleetd-wave-20261231-review.md`](fleetd-wave-20261231-review.md). | Live Colab, Drive migration, ComfyUI window, and Spark benchmark runs remain open. |
| PLATFORM-011 | Five open platform acceptance decisions (`T005`, `T007`, `T009`, `T011`, `T013`). | `Built (offline verified)` | Authoritative tracker: [`specs/011-comfyui-platform/tasks.md`](../specs/011-comfyui-platform/tasks.md). | Close task-level acceptance gates in `011` directly. |
| SECURITY-DEPS | Dependabot alert `#1` (`pillow 13.0.0`, `CVE-2026-137940`). | `Blocked / Waiting` | [`qwen-image-gradio/uv.lock`](../qwen-image-gradio/uv.lock). Alert dismissed as `not_used` on 2027-01-01 (0 `ImageMath` matches in `.py` and `.ipynb` files. `13.0.0` is latest on PyPI). | Upgrade `pillow` when upstream publishes a patched release. |

## Ledger rules

- Keep one row per owner request. Add a row only when a new request enters scope.
- Link to deep specifications and review records instead of copying them here.
- Record concrete evidence (PR number, commit SHA, test command and count, or sanitized live run result).
- Never promote offline or mocked test results to `Live verified`.
- Never write private LAN IPs, local hostnames, local mount paths, Drive folder IDs, or secrets into this file.
- Update [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md) in the same PR when a `#167` round changes.

## Update log

| Date | Baseline | Summary |
| --- | --- | --- |
| 2027-01-01 | `main` `ec858fc` | Created ledger with `#166`/`#167` rows, 2027-01-01 Colab CPU pre-Drive check, PR `#176` status, workstream pointers, and Dependabot alert `#1` status. |
| 2027-01-01 | `main` `624378b` | Recorded live R2 T4/L4 Drive logs and pending negative check. Added `VL-167-R2-FIX` (`app.py` parity, Wave 1 review fixes, `16`/`12` tests passed, open `ClientDisconnect` gap) and `VL-167-R4` (`16` tests passed, hardening notes). |
| 2027-01-01 | `main` `a5af03b` | Built `VL-167-R5` offline inventory and reconciler (`22` tests passed). Added `VL-168-WORKBENCH` Photo Tray, Prep and Mask Workbench, and face-transfer fixes (`11` and `16` tests passed). |
