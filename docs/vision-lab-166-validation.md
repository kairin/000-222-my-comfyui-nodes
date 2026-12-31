# Vision Lab #166 validation

Completed interface reference: [offline guide and screenshot index](vision-lab-166-reference/README.md).
The reference includes [sanitized findings and evidence boundaries](vision-lab-166-reference/FINDINGS.md).

## CPU preview findings

The High-RAM CPU run of Vision_Lab_166_Preview.ipynb selected release-v-166 (0bae616577cc). Gradio started and reported 818 blocks and 251 registered functions. All three tracebacks in the supplied log ended with “Layout preview only. This action requires the full notebook.”

A separate CPU preview session on 31 December 2026 confirmed 11 tracebacks,
all ending with the same deliberate layout-preview error. This was a different
session from the earlier supplied log.

The preview replaces backend callbacks with that error and skips load and tick callbacks. The run confirms layout startup only. It gives no evidence of CPU incompatibility or successful inference. Switching this preview to GPU leaves the same restrictions in place. Its temporary vision-preview-*/preview.log is lost when the runtime is deleted.

## Next test — unchanged full notebook on GPU

Status pending. [Open Vision Lab Full in Colab](https://colab.research.google.com/github/kairin/000-222-my-comfyui-nodes/blob/main/Vision_Lab_Full.ipynb). Select A100 and run all. Approve Drive and notebook secret access in Colab. Never copy credentials or private launch links into this report.

- [ ] Step 0 verifies the launcher and mounts Drive. Record release and commit. For comparison use release-v-166. If latest has changed, run step 0 separately and select #166 before continuing.
- [ ] Steps 1–2 confirm CUDA, GPU memory, Drive paths and verified log copy.
- [ ] Steps 3–4 record LoRA discovery and Hugging Face access. Flag skipped checks separately.
- [ ] Steps 5–6 verify app files and complete package installation.
- [ ] Steps 7–8 read the model list and verify downloaded or cached files. Record missing files.
- [ ] Step 9 opens the password-protected Gradio app. Confirm login, compare tool tabs against the release and check for import errors. Do not start generation.
- [ ] Check My Drive/colab-data/qwen-models/_logs/run-<UTC>.log for startup output and subsequent updates. If sync fails, preserve /content/qwen_run.log before disconnecting.
- [ ] Record the first failing step, redacted error and last successful check. Disconnect the GPU after review.

File verification does not establish that weights loaded into GPU memory. Record any deferred model loads and per-tool inference as untested.

## Deferred CPU proposal

After GPU validation, evaluate one hardware-aware launcher. Preserve #166, release selection, older-release warnings, checksums and authentication. Keep Drive browsing, selection, metadata and LoRA management available where tested. Test landmarks, similarity, culling and on-demand NSFW analysis independently on CPU before enabling them. Explain GPU requirements at each unavailable action. Add persistent, redacted CPU logs and retain the full notebook's current Drive path until a migration is verified. No runtime changes are part of this report.

## Frozen baseline and #167 work

Preserve release-v-166 (0bae616577cc) and the #172 launcher baseline (merge 1cf1880, Full notebook fingerprint 31c6d528f189). All implementation changes belong to #167. Retain #166 as a selectable rollback.

Full GPU test blocked in Step 0 before Drive mount. The reported fingerprint cfb7be48d245 was reproduced from GitHub by removing exactly one ASCII space immediately before the newline on the comment `# --- end GitHub version check ---` in zero-based cell 3. The cause of the whitespace edit is unknown. No GPU or model validation follows from this result.

For #167, remove the trailing space in the published source, keep strict integrity checks and test Colab round trips, meaningful edits, and rollback. Do not disable checks or ignore arbitrary whitespace in executable code.
