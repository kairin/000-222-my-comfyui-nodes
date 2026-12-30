# Kandinsky ImageSR 2.0 in the consolidated Colab notebook

The [consolidated notebook](../notebooks/consolidated_comfy_colab.ipynb) supports an interactive `launch` session and a prepared `execute` batch. See [Colab setup](colab.md#setup) for the runtime, Secrets and approval steps. Interactive results stay on the VM. The Drive publication steps below apply to prepared batches.

The interactive launcher starts a pinned ComfyUI server and checks the loader, upscaler and available model names before offering Kandinsky. A local CPU startup check confirmed node registration with the pinned extension. Hosted GPU inference and Drive publication still need a live check. GNM remains disabled by default.

## Verified on r5090

The [graph builder](../scripts/kandinsky_graph.py) takes an upstream ComfyUI IMAGE link and explicit model and VAE aliases. It returns an IMAGE link for a preview, save, or downstream node. The defaults are 2× scale, creativity 2, tile batch size 1, and 0.25 tile overlap.

On the RTX 5090, the generated graph upscaled a synthetic 96 × 64 image to 192 × 128. The test verified that the input SHA-256 was unchanged. It used the Kandinsky BF16 checkpoint and the Z-Image VAE selected in the saved r5090 workflow. Together the tested files take about 8.27 GB before runtime and scratch space.

A verified Astra architecture review approved the native graph stage, explicit per-runtime aliases, VM scratch storage, and server-side Drive verification.

## Colab implementation

1. Use the local character-batch generator if available. Otherwise adapt the [Ideogram generator](https://github.com/kairin/000-111-google-colab/blob/main/tools/build_ideogram.py) and [notebook version checks](../scripts/notebook_version.py). Add a Super Resolution tab and wire its settings into the stage prompt that Main previews and runs. Keep the preview and save nodes in the notebook caller. Use Kandinsky after optional editing for final output. Keep the original crop as the GNM baseline for a side-by-side comparison.
2. Pin the custom node to [upstream revision 9babb2e](https://github.com/NidAll/ComfyUI-Kandinsky-ImageSR2/tree/9babb2e8287bc2fefd7b975825925318fba1414f). The r5090 loader also searches `upscale_models`. Place the checkpoint under `diffusion_models` on Colab so the pinned upstream loader can find it. Put the selected VAE under `vae`. Resolve both names through ComfyUI before queuing. Record and verify model digests against the private manifest.
3. Check available VM and Drive space before staging. Copy inputs and model files to VM storage for processing. Keep transient previews and scratch files on the VM. Save uploads and completed stages to [private photo history](colab.md#photo-history). Separately copy selected outputs and the run manifest to a unique publication folder.
4. Verify the Drive file size and SHA-256 through the Drive API. Record completion after verification succeeds. Keep source images and VM outputs available if verification fails. On retry, verify existing files before copying again and reject mismatches.

## Google Drive layout

Follow the [canonical folder map](colab.md#folder-map) and [copy and verification steps](colab.md#existing-libraries). This supersedes the earlier proposal to put the ComfyUI tree under a top-level `colab-data/`. The current parent is `MyDrive/ComfyUI/`. The previous layout was a plan only. No migration is part of the notebook release.

The earlier architecture review covered VM scratch and server-verified publication. The new requirement adds durable, private history before approval. Reuse the [Vision Lab history writer](../qwen-image-gradio/tabs/photo_history.py) format for each completed graph stage. Account for extra Drive usage and retention of rejected versions. Review the combined workflow before rollout. The [character batch verifier](../scripts/colab_persistence.py) is restricted to its Results directories. The photo store still needs its own remote verification against the expected manifest.

## Acceptance checks

- Local graph tests cover 1×, 2×, and 4×, invalid settings, and composition. The 2× r5090 GPU test passed.
- A clean Colab runtime must resolve the pinned nodes and both model aliases, then complete a synthetic 2× run.
- A Drive test must confirm server-side size and SHA-256, then show that retrying a failed copy preserves source images and completed runs.
- The consolidated notebook is available. The clean Colab runtime test and verified Drive transfer are pending.

## Requirements for the consolidated notebook

- One maintained Colab entry point in this repository. Use the Qwen notebook conventions for version checks, private Drive lists, and run logging. Reuse the character batch generator's offline check and approved execution pattern.
- Main selects stages, configures shared input and output paths, and shows the planned route. Each tool tab sets its own options. The same settings must work without interactive widgets for repeatable runs.
- The portrait workflow covers face localization and landmarks, subject extraction and framing, optional regenerate or edit, inpaint, outpaint, optional Kandinsky super resolution, and GNM head reconstruction. Individual image tools can also run on their own.
- ComfyUI handles image processing. Existing nodes and graph builders should be reused where their inputs and outputs fit. New custom nodes are justified by a specific missing capability.
- Keep public notebook defaults generic. Existing private model and LoRA URLs, source images, credentials, and per-run settings stay in user-controlled storage. A reviewed run can persist selected outputs and a manifest to Drive.

## Execution design and storage update

Run one isolated ComfyUI process per notebook session. Submit a separate graph for each approved stage so that Main can pause between tools and the user can choose which result to carry forward. A missing optional tool should leave the other stages usable.

Main and the tool tabs share one versioned JSON configuration. Main chooses the input and orders stage instances. Tool tabs edit individual instances, so a stage can appear twice with different settings. The same configuration can run from ordinary notebook cells. A headless run stops at review checkpoints unless an approval policy was supplied explicitly.

Record the stage ID, inputs, output paths and dimensions, settings, seed where applicable, runtime and model revisions, and verification status. Store image, mask, landmarks, and ROI references separately. Record which image and coordinate system each mask and ROI belongs to. After a crop, resize, or outpaint, require a tested spatial transform or regenerate the affected mask or landmarks. Editing an earlier stage invalidates downstream approvals. Resume only when settings and input identities match and the saved output verifies.

Keep the source image immutable. Save every completed stage, including rejected alternatives, to private history. Feed only approved outputs to later stages and keep temporary previews on the VM. Publish only selected outputs and the run manifest. Record Drive completion after verifying file size and SHA-256 through the API.

## Implementation sequence

| Work | How it fits | Completion check |
| --- | --- | --- |
| Notebook scaffold | Put the generator and one notebook in `000-222-my-comfyui-nodes`. Use the generator pattern and Qwen version checks. Keep the existing `000-111` notebook usable during development. | Deterministic regeneration, notebook validation, and a clear failure when a pinned file fails verification. |
| Main, approval, and Drive settings | Add ordered stage settings, stage records, and one configurable path resolver. Reuse the Qwen private inventory format and existing Drive verifier. | Test repeat and reorder, rejection with retained history, invalidated approvals, resume, missing inputs, old and current roots, duplicate markers and redacted logs. |
| Kandinsky first | Connect the existing graph builder to the Super Resolution tab. Check the running node schemas, install the pinned runtime dependencies, and resolve model aliases before queueing. | In clean Colab, upscale the 96 × 64 fixture to 192 × 128, preserve the input checksum, and verify the approved output and manifest on Drive. |
| Portrait and editing | Reuse SAM3 and the subject helpers for extraction. Verify the face-landmark and ROI backend. Adapt Ideogram and Krea graph builders and use ComfyUI’s inpaint and outpaint nodes where they fit. | Test missing and multiple faces, mask alignment and polarity, crop and canvas offsets, and each editing tool independently. |
| GNM reconstruction | Establish the exact GNM source, model, node interface, and dependency compatibility. Compare an original crop and a Kandinsky-upscaled version using matched reconstruction settings and corresponding ROIs. | Run both branches in the same runtime and show labeled outputs. Keep GNM disabled if compatibility remains unverified. |
| End-to-end acceptance | Exercise the supported tools together, including skipping optional stages and resuming after a failed transfer. Use the migration runbook for any future cutover. | Record which checks ran on r5090 and on clean Colab. Verify reruns, approval and rejection, Drive integrity, and local quality checks. |
