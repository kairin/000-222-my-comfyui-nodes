# Requirements and evidence ledger

Snapshot date: `2027-01-01`
Baseline `main` commit: `ec858fc`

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
| VL-167-R2 | Live Colab test of `Vision_Lab_Full.ipynb` (Steps 0 to 9). Stop before generation. | `Partially live-verified` | 2027-01-01 Colab CPU run (`vision-lab-r2-cpu`, Python `3.13.18`) checked `/content/qwen_run.log`, Step 0 fingerprint `cfb7be48d245` against `main`, and `release-v-166` discovery. Found a 30s `blocking_request('get_ipynb')` vs `colab exec` timeout gap. | GPU run of Steps 0 to 9 (stop before generation). Drive log readback. `QWEN_NOTEBOOK_FILE` headless fast-path. |
| VL-167-R3 | Private Drive config and stable folder-ID resolver. | `Built (offline verified)` | PR `#176` (`ec858fc`), [`scripts/vision_lab_drive_resolver.py`](../scripts/vision_lab_drive_resolver.py), [`tests/test_vision_lab_drive_resolver.py`](../tests/test_vision_lab_drive_resolver.py) (23 passed, including `fake_rclone` mock fix), CodeQL 3/3 passed. | Live read-only dry run with private `CONFIG_PARENT_ID` via local `rclone`. |
| VL-167-R4 | Session index, sanitized logs, and separate-client retrieval. | `Not started` | Design in [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md). | Build and test pre-mount failure, outage retry, and retrieval. |
| VL-167-R5 | Read-only paginated Drive inventory and ledger reconciliation. | `Not started` | Design in [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md). | Test fixtures (>100 files, visibility split, same-size substitution). |
| VL-167-R6 | LoRA downloader and staged repair. Keep `#166` compatibility. | `Not started` | Design in [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md). | Test interrupted writes, low quota, pins, and zero repeat downloads. |
| VL-167-R7 | Three collapsible sections, runtime controls, dashboard, and real callbacks. | `Not started` | Design in [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md). | Test four hardware and preload modes plus UI parity. |
| VL-167-R8 | End-to-end CPU prep to GPU reuse, rollback, changelogs, release manifest. | `Not started` | Design in [`docs/vision-lab-167-handoff.md`](vision-lab-167-handoff.md). | Run full end-to-end checks before publishing `#167`. |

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
