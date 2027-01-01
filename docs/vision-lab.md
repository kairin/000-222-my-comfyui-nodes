# Vision Lab in Google Colab

| Goal | Notebook | Runtime |
| --- | --- | --- |
| Generate or analyze images | [Open full Vision Lab](https://colab.research.google.com/github/kairin/000-222-my-comfyui-nodes/blob/main/Vision_Lab_Full.ipynb) | GPU, preferably A100 |
| Inspect the Gradio layout | [Open layout preview](https://colab.research.google.com/github/kairin/000-222-my-comfyui-nodes/blob/main/Vision_Lab_166_Preview.ipynb) | CPU |

## Launch

Use a fresh runtime. For a full run, grant the notebook access to the Colab secrets `HF_TOKEN` and `QWEN_APP_PASSWORD`. Choose **Runtime → Run all** and approve the Drive mount. The full launcher checks its cells against the GitHub copy on main before mounting Drive. Step 5 checks the selected release's app files. Step 8 downloads and verifies model files. Leave step 9 running and open its password-protected Gradio link as user `qwen`. Anyone with the link and password can use the app. Stop the cell and disconnect the runtime when finished to avoid further GPU charges.

The preview uses the original interface with Python callbacks disabled. It installs UI packages without mounting Drive or downloading weights. Open the link under step 3.

## Release selection and rollback

Run all selects the highest numeric stable release-v-* tag. Drafts and prereleases are excluded. To use an older version, run only the first code cell, select the release and run the remaining cells. The warning allows you to continue. Restart the runtime before changing releases.

The baseline is [release-v-166](https://github.com/kairin/000-222-my-comfyui-nodes/releases/tag/release-v-166) at commit `0bae616577cc5dfcbea1d31801ceb28235382174`. If release discovery fails, the selector offers this pin and warns that the latest release could not be confirmed. GitHub access is still needed. Each release supplies the app code. The full notebook keeps the #166 setup steps and resolves runtime packages separately.

For future releases, use a new numbered tag and keep previous releases and tags intact. Verify the app manifest in the notebook named by LATEST_GRADIO_NOTEBOOK.txt before publishing. Test a fresh GPU launch and an older pin. Merging the launcher alone does not publish a release.

## Drive storage

Keep these paths under **My Drive/colab-data**. Move existing folders with their contents intact. The full launcher checks the old My Drive root for each qwen library if its marker is missing under colab-data. Update any older scripts with fixed paths separately.

| Path | Contents |
| --- | --- |
| qwen-models/model_urls.txt | Model download list |
| qwen-models/outputs | Generated images — each in its own `YYYY-MM-DD_HHMMSS_Day_<tool>_<uuid8>/` subfolder with `.png`, `.md`, and `.json` sidecars (plus `_consent/` records from Colab Step 2) |
| qwen-models/_logs | UTC run logs and verification ledger |
| qwen-models/lab-models/gnm | Apache-2.0 `google/GNM` v4 shape `.npz` (`gnm_head`, `gnm_body`, `gnm_openxr_head`), `glr_edge_xxs` TFLite, OpenXR mapper (`~202 MB` total), and private `gnm_urls.txt` |
| qwen-loras | Existing LoRA weights, lora_urls.txt and optional lora_manifest.json |
| ComfyUI/outputs/_consent | Colab Step 2 consent records (`consent.md` + `consent.json`) under dated/UUID subfolders |
| ComfyUI/output | ComfyUI results |
| Ideogram/Results | Ideogram results |

Use the LoRA downloader to populate weights before launch. A URL list alone does not install adapters. Keep older output archives separate from active output folders.

## Verify a run

1. Confirm the selected release and the verified Drive log path. For #166 expect 62 verified application files.
2. Check the package and GPU report, available storage and model verification. Confirm the expected LoRAs appear.
3. Generate a test image and verify the image and settings in qwen-models/outputs.
4. Stop the app and check the latest run-*.log for the shutdown message. The logger copies captured text and tracebacks after cells and attempts a sync every 15 seconds. It checks the mounted copy by reading it back. An interrupted runtime can lose unsynced lines. A failure before Drive mounts leaves only /content/qwen_run.log.
5. Keep logs private and inspect them for sensitive content before sharing. Display-only output and secrets are intentionally excluded from normal logging.

## Guides, workflows & disclaimer

- **Documentation hub:** [`README.md`](README.md) (consolidated index of every Vision Lab, ComfyUI, model, and verification doc)
- **In-app guide (`release-v-169`+):** Every Vision Lab page includes a persistent **"AS IS — Not Legally Binding"** banner under the brand bar (with live Colab Step 2 consent status in `release-v-172`+) and a collapsible **"How to use this page · Guide & troubleshooting"** drawer with embedded visual masking strips and error fixes (`qwen-image-gradio/tabs/staff_guide.py`).
- **Reconstruction, Kandinsky 4× upscale & open-source alternatives (`release-v-170`+):** [`reconstruction-alternatives.md`](reconstruction-alternatives.md)
- **Interactive 12-slide tools deck (`release-v-174`):** [`vision-lab-tools-slides.html`](vision-lab-tools-slides.html)
- **Illustrated operator guide (`release-v-174`):** [`home-staff-photo-guide.md`](home-staff-photo-guide.md)
- **Offline printable bundle (Markdown, printable HTML, interactive slides, disclaimer, and images):** [`home-staff-photo-guide.zip`](home-staff-photo-guide.zip)

**AS IS notice:** Vision Lab, its notebooks, workflows, outputs, and documentation are provided **"AS IS"** and **"AS AVAILABLE"**, without warranty of any kind, express or implied. Nothing in the tool or its documentation creates any legally binding obligation, duty, endorsement, or warranty to any user or organisation. Users remain solely responsible for consent, privacy/data-protection compliance (including PDPA), checking official agency rules (including ICA Singapore passport requirements), and reviewing every output before use or submission.
