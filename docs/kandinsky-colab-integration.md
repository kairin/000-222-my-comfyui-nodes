# Kandinsky ImageSR 2.0 in the consolidated Colab notebook

Use one notebook in this repository. Main selects and orders workflow stages, shows the planned route and each stage’s ComfyUI prompt, and requires approval before execution. The Super Resolution tab supplies the Kandinsky settings. Use the [character batch notebook generator](../../000-111-google-colab/tools/build_character_batch.py) as the local reference for the thin notebook, pinned imports, and execution controls.

## Verified on r5090

The [graph builder](../scripts/kandinsky_graph.py) takes an upstream ComfyUI IMAGE link and explicit model and VAE aliases. It returns an IMAGE link for a preview, save, or downstream node. The defaults are 2× scale, creativity 2, tile batch size 1, and 0.25 tile overlap.

On the RTX 5090, the generated graph upscaled a synthetic 96 × 64 image to 192 × 128. The test verified that the input SHA-256 was unchanged. It used the Kandinsky BF16 checkpoint and the Z-Image VAE selected in the saved r5090 workflow. Together the tested files take about 8.27 GB before runtime and scratch space.

A verified Astra architecture review approved the native graph stage, explicit per-runtime aliases, VM scratch storage, and server-side Drive verification.

## Colab implementation

1. Start from the existing generator. Add a Super Resolution tab and wire its settings into the stage prompt that Main previews and runs. Keep the preview and save nodes in the notebook caller. Use Kandinsky after optional editing for final output. Keep the original crop as the GNM baseline for a side-by-side comparison.
2. Pin the custom node to [upstream revision 9babb2e](https://github.com/NidAll/ComfyUI-Kandinsky-ImageSR2/tree/9babb2e8287bc2fefd7b975825925318fba1414f). The r5090 loader also searches `upscale_models`. Place the checkpoint under `diffusion_models` on Colab so the pinned upstream loader can find it. Put the selected VAE under `vae`. Resolve both names through ComfyUI before queuing. Record and verify model digests against the private manifest.
3. Check available VM and Drive space before staging. Copy inputs and model files to VM storage for processing. Save previews and scratch files on the VM. Copy approved outputs and the run manifest to a unique Drive run folder.
4. Verify the Drive file size and SHA-256 through the Drive API. Record completion after verification succeeds. Keep source images and VM outputs available if verification fails. On retry, verify existing files before copying again and reject mismatches.

## Google Drive layout

| Location | Purpose | Tradeoff |
| --- | --- | --- |
| `colab-data/models` and `colab-data/loras` | Reuse the Qwen model library and private manifests | Each run still needs to record which asset revisions and hashes it used |
| `Ideogram/Inputs` and `Ideogram/References` | Keep existing source and reference collections | Explicit paths are needed when inputs come from a different collection |
| `Ideogram/Results/<run>` and `Ideogram/Runs/<run>` | Keep approved outputs and run records traceable | Adds a copy and verification step |
| Colab VM disk | Stage active models, previews, and intermediate results | Files can disappear when the runtime ends |

Reuse the [existing Drive verifier](../scripts/colab_persistence.py) with its configured Ideogram results root. A run manifest should record the input and output checksums, model and VAE identities, node revision, and stage settings. Keep private paths, manifests, and credentials out of the public notebook.

## Acceptance checks

- Local graph tests cover 1×, 2×, and 4×, invalid settings, and composition. The 2× r5090 GPU test passed.
- A clean Colab runtime must resolve the pinned nodes and both model aliases, then complete a synthetic 2× run.
- A Drive test must confirm server-side size and SHA-256, then show that retrying a failed copy preserves source images and completed runs.
- The notebook integration, Colab runtime test, and verified Drive transfer are pending. After reauthorization, rclone confirmed the existing folder names below.

## Google Drive migration plan

The Drive listing after reauthorization confirmed four existing folders at the My Drive root. The proposed layout groups them under one parent and preserves their current names and internal trees.

| Existing Drive path | Proposed Drive path | Consumer to verify |
| --- | --- | --- |
| `qwen-loras/` | `colab-data/qwen-loras/` | Qwen downloader and Gradio use marker discovery. The local Gradio Drive reader should use the discovered folder or an explicit remote override. |
| `qwen-models/` | `colab-data/qwen-models/` | Qwen Gradio discovers the model URL list under its default Drive root. |
| `Ideogram/` | `colab-data/Ideogram/` | Character batch, Ideogram launcher, local rclone preparation, and the Drive verification guard must agree on the root. |
| `ComfyUI/` | `colab-data/ComfyUI/` | Colab setup notebooks and manual launch commands may address this full runtime tree directly. Verify the active launcher's source, model, custom-node, input, and output paths. |

The Qwen baseline is six model URLs and one variant, 19 LoRA URLs, and 30 manifest entries whose filenames and sizes match Drive. The Ideogram tree includes `Inputs/`, `References/`, `Masks/`, `Results/`, `Review/`, `Runtime/`, `Archive/`, and lowercase `models/`. Preserve that casing. Keep the ComfyUI runtime tree together during this cleanup. Assess shared model deduplication separately after validating all consumers.

1. Inventory source folder IDs, relative paths, sizes, and available checksums. Record configured folder IDs and check for destination collisions and active jobs. The Qwen manifest size matches give a baseline. Compare the bytes or SHA-256 during transfer verification.
2. Prepare readers and writers together. Keep existing roots usable during the transition. Set the local Gradio reader’s `QWEN_DRIVE_LORAS_REMOTE` to the selected `qwen-loras` path because its default ends in `colab-data/loras`. Update Ideogram’s generator, launcher, staging, and persistence guard together. The guard currently validates a fixed results parent.
3. When authorized, copy and verify each tree in order, starting with the Qwen pair, then Ideogram, then ComfyUI. Preserve the sources during validation. Record destination folder IDs for any API calls that need them. Verify Qwen discovery and a model load, the Ideogram results guard with a scratch result, and the ComfyUI launcher with a representative preview.
4. Switch each tree’s readers and writers together after verification. Use one explicit write root per run. If a check fails, restore the recorded configuration and reconcile any outputs written during testing. Decide separately when to retire the old trees.

This is a proposed layout. No Drive items have been moved.

## Requirements for the consolidated notebook

- One maintained Colab entry point in this repository. Use the Qwen notebook conventions for version checks, private Drive lists, and run logging. Reuse the character batch generator's offline check and approved execution pattern.
- Main selects stages, configures shared input and output paths, and shows the planned route. Each tool tab sets its own options. The same settings must work without interactive widgets for repeatable runs.
- The portrait workflow covers face localization and landmarks, subject extraction and framing, optional regenerate or edit, inpaint, outpaint, optional Kandinsky super resolution, and GNM head reconstruction. Individual image tools can also run on their own.
- ComfyUI handles image processing. Existing nodes and graph builders should be reused where their inputs and outputs fit. New custom nodes are justified by a specific missing capability.
- Keep public notebook defaults generic. Existing private model and LoRA URLs, source images, credentials, and per-run settings stay in user-controlled storage. A reviewed run can persist selected outputs and a manifest to Drive.

## Astra-reviewed execution design

Run one isolated ComfyUI process per notebook session. Submit a separate graph for each approved stage so that Main can pause between tools and the user can choose which result to carry forward. A missing optional tool should leave the other stages usable.

Main and the tool tabs share one versioned JSON configuration. Main chooses the input and orders stage instances. Tool tabs edit individual instances, so a stage can appear twice with different settings. The same configuration can run from ordinary notebook cells. A headless run stops at review checkpoints unless an approval policy was supplied explicitly.

Record the stage ID, inputs, output paths and dimensions, settings, seed where applicable, runtime and model revisions, and verification status. Store image, mask, landmarks, and ROI references separately. Record which image and coordinate system each mask and ROI belongs to. After a crop, resize, or outpaint, require a tested spatial transform or regenerate the affected mask or landmarks. Editing an earlier stage invalidates downstream approvals. Resume only when settings and input identities match and the saved output verifies.

Keep the source image immutable. Feed approved outputs to later stages and keep temporary previews on the VM. Publish only selected outputs and the run manifest. Record Drive completion after verifying file size and SHA-256 through the API.

## Implementation sequence

| Work | How it fits | Completion check |
| --- | --- | --- |
| Notebook scaffold | Put the generator and one notebook in `000-222-my-comfyui-nodes`. Adapt the `000-111` thin generator and Qwen version checks. Keep the existing `000-111` notebook usable during development. | Deterministic regeneration, notebook validation, and a clear failure when a pinned file fails verification. |
| Main, approval, and Drive settings | Add ordered stage settings, stage records, and one configurable path resolver. Reuse the Qwen private inventory format and existing Drive verifier. | Test repeat and reorder, rejection, invalidated approvals, resume, missing inputs, old and proposed roots, duplicate markers, and redacted logs. |
| Kandinsky first | Connect the existing graph builder to the Super Resolution tab. Check the running node schemas, install the pinned runtime dependencies, and resolve model aliases before queueing. | In clean Colab, upscale the 96 × 64 fixture to 192 × 128, preserve the input checksum, and verify the approved output and manifest on Drive. |
| Portrait and editing | Reuse SAM3 and the subject helpers for extraction. Verify the face-landmark and ROI backend. Adapt Ideogram and Krea graph builders and use ComfyUI’s inpaint and outpaint nodes where they fit. | Test missing and multiple faces, mask alignment and polarity, crop and canvas offsets, and each editing tool independently. |
| GNM reconstruction | Establish the exact GNM source, model, node interface, and dependency compatibility. Compare an original crop and a Kandinsky-upscaled version using matched reconstruction settings and corresponding ROIs. | Run both branches in the same runtime and show labeled outputs. Keep GNM disabled if compatibility remains unverified. |
| End-to-end acceptance | Exercise the supported tools together, including skipping optional stages and resuming after a failed transfer. Use the migration runbook for any future cutover. | Record which checks ran on r5090 and on clean Colab. Verify reruns, approval and rejection, Drive integrity, and local quality checks. |
