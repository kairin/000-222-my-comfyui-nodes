# Changelog

## Unreleased

### Vision Lab

- Add the [direct launcher and release diagram](docs/vision-lab-launch.md). Check GitHub on each launch, pin one commit, verify the complete notebook source and recheck downloaded app files before use.
- Check GPU capacity and access to both Colab secrets before mounting Drive. Recognize a single matching read-only library without asking for a folder name.
- Display the prompt, Generate button, reference upload and result before advanced controls. Keep the console available on demand.

### Colab releases

- All three notebooks follow the highest numbered stable release matching `release-v-*`. Select a specific published tag for repeat runs or use `preview` to test the review branch.
- Resolve one commit per session. Stop on a missing release, a stale notebook or failed verification. The SSH launcher resolves the version before allocating a GPU.
- Add a final changelog to ComfyUI, Vision Lab and the LoRA downloader.
- Replace embedded ComfyUI runtime files with readable downloads and SHA-256 checks for all 18 modules, the Spark downscaler and the dependency list.
- Add an uploadable ComfyUI notebook with a fresh runtime option, a private server and image tools. Kandinsky uses `HF_TOKEN` from Colab Secrets and verifies both model files.
- Check the selected batch stages against their own required nodes and loaders. Support classic and current ComfyUI model selectors.
- Refresh Vision Lab's app hashes and check them in tests. Allow read-only selection of existing model and LoRA folders during Drive setup.

## 2026-12-31 Consolidated Colab stage pipeline, DBOS workflows, and offline fixes

- Add `scripts/colab_stage_pipeline.py`, `scripts/build_consolidated_colab.py`, and `notebooks/consolidated_comfy_colab.ipynb` with stage order, approval invalidation, ROI transforms, Kandinsky checks, and GNM guards.
- Add self-hosted DBOS 3.9.0 workflows in `scripts/dbos_workflows.py`, offline SQLite tests in `tests/test_dbos_workflows.py`, and the `## DBOS Workflows` section in `AGENTS.md`.
- Fix Spark `AR-01` and `AR-02` (`T013` to `T017`) to require callable vision validation and normalize router status during bounded single-load polling.
- Sync `node_library/inventory.json`, `custom_nodes/spark_node_details/web/catalog.js`, `node_library/README.md`, and `README.md` to 117 registered node types.

- Fix `scripts/batch_stage.py` output attribution so empty jobs hold instead of reusing earlier outputs.
- Update `scripts/character_batch.py` to find `SaveImage` output nodes (including Krea node `"29"`), and separate `output_nodes` from `executed_nodes` in `scripts/auto_remove_replace/run.py` (`011 T019`).
- Fix Ruff `0.4.4` and `0.17.0` checks in `scripts/` without changing `.pre-commit-config.yaml`, and allow wildcard `0.0.0.0` in `scripts/auto_remove_replace/build.py`.
- Add per-session locked gallery selection and approval invalidation in `qwen-image-gradio`, and record FleetD gaps (`F1` to `F9`) in `docs/fleetd-wave-20261231.md`.

## 2026-12-30 Colab photo history

- **Added** automatic, content-addressed storage of direct uploads and completed image stages in Vision Lab. Preserve originals, settings, revisions and related input records.
- **Changed** both notebooks, local LoRA reader, model installer and character-batch defaults to use one `MyDrive/ComfyUI/` tree. Existing folders stay in place. See the [upgrade guide](docs/colab.md#existing-libraries) before downloading.
- **Fixed** ambiguous non-default marker selection. The notebooks now stop if more than one alternative library matches. The [failure list](docs/colab.md#known-failures) tracks remaining issues and live acceptance work.

## 2026-12-30 Canonical Colab runtime modules

- Merge `character_batch.py` branches so one module keeps `on_accepted` submission receipts and adds `manual_mask_sha256` and `report_file` review gates plus reference metadata in `job.json`.
- Add the glue runtime modules (`launch.py`, `folder_batch.py`, `batch_stage.py`, `env_stage.py`, `models_stage.py`, `reference_set.py`, `subject_export.py`) as plain source files in `scripts/`, with `results_id` and review pins passed by config instead of hardcoded IDs.
- Add `scripts/krea_edit.py` with importable Krea 2 Edit setup, asset, graph, and generation helpers, plus offline unit tests and `docs/colab-runtime-modules.md`.

## 2026-12-29 Generic Drive folders for Qwen Colab notebooks

- Replace `MyDrive/qwen-loras` and `MyDrive/qwen-models` with generic `MyDrive/colab-data/loras` and `MyDrive/colab-data/models` defaults in the downloader and Gradio notebooks. Each user keeps list files and manifests on their own Drive.
- Add marker-based folder discovery under `DRIVE_ROOT` and skip dot-folders such as `.cache` when listing LoRA files and extra subfolders.

## 2026-12-15 Spark prompt model selection

- Select models separately for image description, enhancement and formatting. Refresh the Spark model list without starting generation. Existing Krea nodes keep `krea-qwen27b` by default.

## 2026-12-15 ComfyUI platform coordination

- Add an offline comparison of the three source worktrees with the 011 specification inventory, including task states and active feature pointers.

## 2026-12-13 Ideogram 4.6 conditioning

- Add a llama.cpp encoder node, a pinned server patch and offline numerical checks. Spark deployment and image validation remain pending.

## 2026-12-13 Optional CLI image generation

- Add an opt-in image generator, workflow example and tests. Refresh Spec Kit integration files.

## 2026-12-13 Civitai PNG export

- Format native ComfyUI PNGs after Save Image or from the command line. Keep the original file and include pass and LoRA details in the copy.
- Add an example workflow, process map and previews for the report, JSON and embedded parameters.

## 2026-10-11 Website artifact intent

- Added docs/website-artifact-intent.md with the current implementation, adoption tasks, source authority and acceptance checks.
- This proposal does not change application code, dependencies, data or publishing.

## [2026-09-13] — GitHub delivery cleanup

### Changed

- Reviewed GitHub delivery configuration for this repository.
- Added minimal protection to the default branch. Direct commits and pushes remain allowed; pull requests, reviews, status checks, and agent approvals are not required.
- Preserved project-specific validation and intentional publishing workflows.

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `comfygo workflow apply` — apply JSON patch ops with auto-checkpoint and optional `--validate` (spec 007).
- `comfygo workflow checkpoint list|restore` — rollback snapshots under `.comfygo_debug/checkpoints/`.
- `comfygo workflow diagnose` — read-only JSON report for agent workflow review (`--workflow`, `--prompt-id`, `--latest-error`; spec 006).
- Guided `comfygo doctor` with Comfygo readiness, Checks, Actions, Recommended next action, and `--apply` with GCD gate (`scripts/comfy-local`, spec 004 Phase 15).
- Shared 16 GCD scenario harness (`scripts/comfygo-gcd-harness.sh`) used by doctor and `scripts/comfygo-verify`.
- Doctor options: `--models-dir`, `--keep-evidence`, `--smoke-repatch`, `--yes` for non-interactive apply.
- `scripts/speckit-progress.py` task progress diagnostic for speckit convergence tracking.
- Headless model-root auto-enrichment during launch when `COMFYGO_ENRICH_CIVITAI=1` via `--scan-models-root` in `scripts/hf_select_download.py`.
- Initial project structure with vendored custom nodes and comfygo management scripts (specs 001–003).
- Descriptor-first model registry (`comfygo-model.json`, scanner, reconciler for `.comfygo_views`).
- Constitution principles VIII (changelog) and IX (branch protection/safety nets).
- Up-front settings loader in `scripts/comfy-local` (patching, launch/tmux, enrichment, protection keys).
- `docs/native-node-survey.md` — survey of the third-party node types in the saved workflows (109 types in 28 packages) with a verdict for each type, and `scripts/native_equivalence.py` — contributor script with the equivalence tests `provider-gate` and `provider-lazy` for a separate test installation (spec 009).

### Changed
- `comfygo doctor` runs 16 GCD scenarios by default and blocks `--apply` until `PASS: all 16`.
- Launch sequence skips re-patch when tmux target is active (avoids disrupting running ComfyUI per spec edge case).
- Launch auto-enrichment uses structured manifest parsing and real `hf_select_download.py` integration (not stub).
- `patch_drift_check` parses `## Historical Names` in manifests and emits exact Error and Exit Contract messages.
- `scripts/comfygo-verify` Phase 3 delegates to shared GCD harness (no duplicated scenario logic).
- README, `docs/workflow.md`, and `docs/model-library.md` lead with `comfygo` as single entry point (spec 005).
- Constitution III reinforced with single entry point principle (version 1.2.1).
- `.pre-commit-config.yaml`: ruff scoped to owned code; verify-quality hook sets `VERIFY_QUALITY_INVOKED_BY_PRE_COMMIT=1`.
- `docs/workflow.md` updated with solo-maintainer branch protection + Codacy recommendations.
- Test scaffolding exclusions in sync scripts and local-nodes patch.

### Fixed
- Pre-commit hang: `verify-quality.sh` no longer recursively invokes pre-commit when run from the verify-quality hook.
- Launch re-patch drift for `comfy-cli-patches` now checks `COMFY_CLI_DIR` (not `COMFYUI_DIR`).
- Launch auto-enrichment no longer fails non-interactively with `repo is required unless --resume-from is used` over SSH.
- Doctor user-facing run lines use `comfygo` instead of `scripts/comfygo`.
- Test leakage into runtime `custom_nodes` causing `No module named 'pytest'` warnings at startup.

### Security / Ops
- GitHub branch protection: require PRs + Codacy analysis check; 0 required reviews (solo maintainer). See `docs/workflow.md`.

## [0.1.0] - 2026-06-20

### Added
- Speckit-driven development for model registry, GC, and doctor features.
- uv-first scripts and patches for comfy-cli local-nodes integration.
- Support for dumping models with descriptors and compatibility views.

[Unreleased]: https://github.com/kairin/my-comfyui-nodes/compare/main...HEAD
[0.1.0]: https://github.com/kairin/my-comfyui-nodes/releases/tag/v0.1.0 (initial structured history)
