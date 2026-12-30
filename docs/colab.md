# Colab, Vision Lab and Google Drive

Use **My Drive → ComfyUI** for everything this repository persists from Colab. Open **Photos** to find an upload and its edits. Open **outputs** for the normal Qwen and Ideogram generation copies.

[Setup](#setup) · [Photo history](#photo-history) · [Existing libraries](#existing-libraries) · [Known failures](#known-failures) · [Remaining work](#remaining-work) · [Acceptance checks](#acceptance-checks)

## Setup

**[Open Vision Lab in Colab](https://colab.research.google.com/github/kairin/000-222-my-comfyui-nodes/blob/20261231-054037-colab-pinned-bootstrap/notebooks/Vision_Lab.ipynb)** · Choose **Runtime → Run all**, allow Google access and open **Vision Lab** in step 9. Sign in as `qwen` with your `QWEN_APP_PASSWORD`. Keep the temporary public link private. [See the startup diagram](vision-lab-launch.md).

The direct launcher requests an A100 and checks for a published `release-v-*` on each run. Only a successful check with no matching stable release uses the labeled review build. The versioned notebooks retain the strict release default and their manual controls.

### Select a version in the versioned notebooks

All three notebooks default to `release-v-*`. The selector checks [published GitHub Releases](https://github.com/kairin/000-222-my-comfyui-nodes/releases) and takes the highest numeric version matching `release-v-X.Y.Z`. For example, `release-v-1.0.010` is newer than `release-v-1.0.009`. Drafts, prereleases, bare Git tags and unrelated releases are excluded. Enter an exact published release tag to repeat a version. Record the printed commit SHA alongside results.

Use `release_channel` in ComfyUI or `GITHUB_REF` in step 0 of Vision Lab and the LoRA downloader. To test an unpublished version, select `preview` explicitly. This selects the review branch. If no matching stable release exists, the default stops before downloading models or mounting Drive. The notebook never silently switches to a branch.

At startup the selector resolves the tag or preview branch to one commit. The notebook compares its open copy with the selected version, ignoring cell outputs. A stale copy stops and shows the link to the matching notebook. Reopen that copy and reapply your settings. Keep existing GitHub release tags immutable. Pinning the repository identifies the notebook and shipped files. It does not freeze public model catalogs, Colab images or packages resolved by Vision Lab at runtime.

### ComfyUI on a fresh runtime

1. In [Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select [consolidated_comfy_colab.ipynb](../notebooks/consolidated_comfy_colab.ipynb) from the chosen version. The default `check` mode tests a sample graph without starting a server or reading secrets.
2. Pick CPU for Downscale and Pad canvas. For Kandinsky pick a CUDA GPU, turn on **Notebook access** for `HF_TOKEN` in the Secrets sidebar and select `load_kandinsky`. Never put a token in the notebook.
3. In **Main** set `phase` to `launch`, tick `approved` and choose **Runtime → Run all**. Review the model revisions, sizes and hashes before typing `DOWNLOAD` for Kandinsky. Allow about 8.3 GB for weights plus the server and scratch space. The notebook uses Colab's Git, uv and PyTorch and installs the pinned server dependencies in the VM.
4. Use **Open ComfyUI** in step 4 or the image tool in step 5. To try a tool, leave the input blank for the sample or upload a file in the sidebar and enter its VM path. Choose one operation, run just step 5 and type `RUN`. The server listens on loopback. Launch mode does not mount Drive.
5. Download the results you want to keep. Clear previews before sharing a copy. To end GPU charges, choose **Runtime → Disconnect and delete runtime**. Use `execute` only with the prepared batch files and approvals described below.

### How ComfyUI checks for updates

ComfyUI allows changes to the form values. For a headless run, set `COMFY_NOTEBOOK_FILE` to the uploaded notebook if Colab cannot return the open document.

Step 2 uses the selected commit for all 18 modules, the Spark downscaler and the dependency list. It checks every SHA-256 before importing the modules. Publishing a new version during setup cannot mix files. A release tag identifies the code selected for publication. It does not certify a successful GPU run.

For an offline graph check, choose `check` and set `module_source_dir` to the matching checkout's `scripts` folder. Keep the adjacent `node_library` directory. This verifies local bytes only. Both `launch` and `execute` require online version verification even with local files.

### Maintaining a release

Update the repository changelog and the final Markdown changelog in each affected notebook. The ComfyUI changelog lives in the generator. The other two are part of the versioned notebooks. Run these commands to refresh the common release selector, notebook hashes and filenames before publishing a new version.

```sh
uv run --no-project --with nbformat python scripts/build_consolidated_colab.py
uv run --no-project python scripts/notebook_version.py --notebook gradio --release
uv run --no-project python scripts/notebook_version.py --notebook downloader --release
```

The Gradio command also regenerates the direct launcher at `notebooks/Vision_Lab.ipynb` with the same verified cells. Commit both copies together. These commands prepare local files. Publishing a stable GitHub Release at a reviewed commit is a separate action. A release must contain all three notebooks, both pointer files and the matching scripts and app files.

### Versioned Vision Lab notebook and Drive

Use an L4 or A100 with the default CPU offload for Vision Lab. In the Colab Secrets sidebar, grant this notebook access to **HF_TOKEN** for model downloads and **QWEN_APP_PASSWORD** for app login. The temporary Gradio link in step 9 is reachable from the internet. Keep it private, sign in as `qwen` and stop the cell before deleting the runtime.

1. Check the filenames in [LATEST_NOTEBOOK.txt](../LATEST_NOTEBOOK.txt) for the LoRA downloader and [LATEST_GRADIO_NOTEBOOK.txt](../LATEST_GRADIO_NOTEBOOK.txt) for Vision Lab. Open the corresponding notebook from the same Git revision. Run step 0 before mounting Drive. Keep the version and app file checks enabled.
2. In step 2, mount Drive and check the reported libraries. For an existing installation, [prepare the new paths](#existing-libraries) before downloading anything. Both notebooks look for the LoRA list or manifest and the app also looks for the model list or `vae/`. A marked default wins. A single matching alternative folder under `colab-data/` is supported. Several alternatives without a marked default stop the run. Put the intended markers in the default folder and retry.
3. If the new library has no model list or LoRAs, Vision Lab can read an existing folder directly under My Drive. Enter the folder name alone when asked in step 2, for example `qwen-models` and then `qwen-loras`. Press Enter to skip either prompt. These selections last one session. The model folder must contain `model_urls.txt`. The LoRA folder needs `lora_manifest.json` or `lora_urls.txt` and downloaded weights to use. Logs, new downloads and outputs use the new locations. Keep URL lists private.
4. Use the downloader to populate the LoRA library if needed. Use the Gradio notebook to load the model list, check space and launch the app in step 9. Check the **Drive history on** notice before uploading. Anyone using this notebook's app writes to its owner's Drive. Limit access accordingly.
5. For the separate character batch, use [the runtime modules](colab-runtime-modules.md) and supply the Drive folder ID of **this** `Ideogram/Results` folder. The verification guard requires a real mount, a direct run directory and an unlinked parent. Never supply a test stub for a live run.

### Folder map

The mounted parent is `/content/drive/MyDrive/ComfyUI`. Subfolders are used as needed. The notebooks do not relocate an existing ComfyUI installation or mix the Qwen library with its native `models/` directory.

```text
MyDrive/ComfyUI/
├── Photos/
│   ├── <photo SHA-256>/
│   │   ├── original.<format>
│   │   ├── stages/<tool>/<revision SHA-256>/
│   │   │   ├── result.png, masks, tables or reports
│   │   │   └── stage.json
│   │   └── related/<revision SHA-256>.json
│   └── _sources/<result SHA-256>/<revision SHA-256>.json
├── outputs/                         generated images, settings, optional subfolders and culling exports
├── lab-data/                        datasets and training runs
├── colab-data/
│   ├── models/                      model_urls.txt, VAEs, lab-models/ and _logs/
│   └── loras/                       lora_urls.txt, lora_manifest.json, weights and _logs/
└── Ideogram/                        character batch, including its private runtime bundle
    ├── Inputs/, References/, Masks/
    ├── Results/<run>/               raw results, reviews and run records
    └── Review/, Runtime/, Archive/, models/
```

VM caches, active workers, incomplete previews and large transient model downloads stay on the runtime. The local [rclone reader](../qwen-image-gradio/docs/drive-loras.md) defaults to `gdrive:ComfyUI/colab-data/loras`. If you use an alternative collection name, set `QWEN_DRIVE_LORAS_REMOTE` to its exact location.

## Photo history

**An upload is saved even if you never click Generate.** Direct image inputs, reference galleries, file lists, secondary images and uploaded masks use the same [history writer](../qwen-image-gradio/tabs/photo_history.py). The folder name is the full lowercase SHA-256 of the bytes received by Gradio. The upload message shows the first key's prefix. Renaming the file preserves its folder. Re-encoding it or uploading a different file with the same name creates a different folder. Original bytes can include EXIF and location data.

- The first input owns a stage. Additional inputs retain their own originals and get `related/` links. A text-only generation starts with its rendered image. The history record lists input digests in order.
- A revision identifies the tool, source photo, ordered inputs, settings and exact output sizes and hashes. Each different seed, setting or output creates a new revision. A byte-identical retry with identical recorded settings reuses it. Do not infer order from folder names. Follow the input hashes and `_sources/` records.
- Sending an unchanged result to another image tool continues under the source photo when its recorded origin is unique. If several unrelated photos produced those bytes, subsequent work stays under the current image's hash. A newly generated result cannot take over an existing standalone upload. No previous session's last selection is used.
- Qwen and Ideogram save each generation and encoder comparison. Qwen records a painted mask used during generation. [Analysis actions](../qwen-image-gradio/tabs/photo_events.py) retain the images, masks, labels and reports those tools return. Culling saves its upload-based reports on scan and review changes. The dataset and training tools keep their own records under `lab-data/`. ZIP archives, video, individual brush strokes, navigation and unfinished previews are outside individual photo history.
- A mounted write and a verified cloud transfer are different states. The writer checks local bytes and writes `stage.json` last. A folder missing that receipt is incomplete. An existing file with other bytes blocks replacement. Check capacity, preserve current files and keep the runtime open on error. Inspect Drive sync before disconnecting. **Only the character batch has an existing server-side verifier.**
- History is private working storage. It does not approve a stage, publish to another service, grant a paid request or authorize deletion. Clearing a widget keeps the saved original, intermediate versions and prompts. Budget for both history and generated copies. Standalone apps keep their existing behavior unless `LAB_PHOTO_DIR` is set to an absolute, unlinked directory.

## Existing libraries

**No automatic move, merge or deletion.** Stop active writers, record folder IDs and inventory the old tree first. Check free space and duplicate names. Copy only the required collections. Preserve the original until the new reader and writer pass together.

| Previous location under My Drive | Destination under `ComfyUI/` | Check before switching |
| --- | --- | --- |
| `colab-data/loras` or `qwen-loras` | `colab-data/loras` | Compare manifest, relative paths, sizes and hashes. Verify the downloader and Gradio see the same collection. |
| `colab-data/models` or `qwen-models` | `colab-data/models` | Preserve model list, VAE, model cache and logs. Move old nested outputs and datasets separately by copy. |
| `colab-data/models/outputs` and `colab-data/models/lab-data` | `outputs` and `lab-data` | Check a saved image, sidecar and an existing dataset. Old outputs have no automatic history backfill. |
| `Ideogram` or `colab-data/Ideogram` | `Ideogram` | Preserve case. Check the new Results ID against a scratch batch before using it. |
| Existing `ComfyUI` runtime | Keep in place | Check for conflicting names first. Do not nest another runtime inside it. |

If a check fails, stop the new writer and return to the prior matching notebook and app revision. Keep both copies for reconciliation. An explicitly configured legacy `MyDrive/Ideogram` root is still accepted for old runs. The new batch default and model installer use the new tree. Older notebooks, including those maintained outside this repository, may still use older paths.

## Known failures

These observations refer to the [reviewed baseline](https://github.com/kairin/000-222-my-comfyui-nodes/commit/5c63ae37ee135983ebcfc98e345a1eb5fdc81630). They are separate from features awaiting live acceptance.

| Status | What can go wrong | Evidence and next check |
| --- | --- | --- |
| **Reproduced offline** | A job returning `complete` without new files can inherit an earlier job's output. | [Batch file attribution](../scripts/batch_stage.py). Run two jobs with only the first writing a file. Require owned artifacts or an explicit verified reuse reference before accepting the second. |
| **Reproduced offline** | A Krea result passed through the character queue raises `KeyError` for node 72. | [Character queue](../scripts/character_batch.py) expects 72. [Krea](../scripts/krea_edit.py) saves at 29. Use the respective adapter until each graph declares its output. |
| **Reproduced offline** | A missing or outdated Spark vision validator still permits an image request. A null router status breaks initial reads or polling. | [Spark fixes](../specs/011-comfyui-platform/spark-model-selection/tasks.md). Require zero image requests on validation failure and bounded polling with unknown status. |
| **Confirmed in code** | Gallery selection and Send may point to different results. | [App](../qwen-image-gradio/app.py) and [gallery](../qwen-image-gradio/tabs/generation.py). Check the main preview before sending. Select image two while three arrives and verify every action uses two. |
| **Confirmed in catalog** | Five registered IDs have no Node details entry. | [Menu catalog](../custom_nodes/spark_node_details/web/catalog.js). Compare actual package registrations with the menu and inventory. Both lists omit `SparkPromptModels`, `LlamaCppIdeogramEncode`, `SparkInspectImage`, `SparkPrepareImage` and `SparkSavePreparedImage`. |
| **Repository lint** | The pinned Ruff hook flags four integer checks and a path-dependent import on a full-tree run. | [Hook versions](../.pre-commit-config.yaml) differ from [the verifier](../scripts/verify-quality.sh). Check `folder_batch.py`, `kandinsky_graph.py` and `native_editor_check.py` with both versions. Keep the rejection of boolean values and test direct CLI imports. |
| **Addressed here, offline** | New sessions could write into separate top-level trees, silently choose the first matching collection or lose direct uploads with the VM. | [Discovery](../tests/test_notebook_drive_discovery.py), [paths](../tests/test_colab_preflight.py) and [history tests](../qwen-image-gradio/tests/test_photo_history.py). Complete the live checks below. |

## Remaining work

Use the [Kandinsky plan](kandinsky-colab-integration.md) for the consolidated Main and Super Resolution notebook. The native graph and reported RTX 5090 smoke test exist. A clean Colab run, server-side verification of selected image records, interrupted transfer recovery, portrait alignment and GNM compatibility remain open. Older specification examples describe their original layouts. This page governs current Colab defaults.

### UI follow-up

Adopt the [Safelight conventions](../qwen-image-gradio/DESIGN.md) and [tool contract](../qwen-image-gradio/tabs/README.md). Start with Qwen and Ideogram. Give their preview, download, edit and send actions one per-session selection, including seed and source identity. Preserve the choice when later images arrive. Clearing selection must invalidate downstream approval without erasing history. Show the active item and storage status next to the result. Keep advanced logs folded.

### Other tracked work

Use [the platform ledger](../specs/011-comfyui-platform/tasks.md) for editing safeguards, reversible node migration, Spark routing, backend evaluation and recovery. Keep the [registry backlog](../ISSUES_AND_CORE_AREAS.md) and [owner-held follow-up](../NEXT-STEPS.md) separate. A passing notebook test closes none of these decisions.

## Acceptance checks

- **Offline** — run the [repository quality gate](../AGENTS.md), notebook and batch tests, and the Vision Lab tests with the app dependencies installed. Validate both notebook pointers, cell versions and the app hashes after any change under `tabs/`.
- **Clean Colab** — start with test images only. Check the reported root, upload one RGBA file twice under different names, then upload different bytes with the same name. Expect two photo IDs. Generate two seeds, send a result to a segmentation tool, and inspect the corresponding mask, input hashes and receipts. Confirm a second session can read the same files.
- **Drive** — independently compare Drive API sizes and SHA-256 values with the original and each receipt. Test missing files, duplicate names, full storage and interrupted transfers. A failed copy must never require a second inference or remove the source. Do not mark cloud verification complete from a mounted directory listing.
