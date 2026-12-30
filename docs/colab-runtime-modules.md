# Canonical Colab runtime modules

`scripts/` holds the shared Python modules for the Colab character batch and Krea 2 Edit notebooks. Add `scripts/` to `sys.path` to import them. Modules import siblings by top-level name, for example `import launch` and `import folder_batch`.

## Modules

- `launch.py`: run configuration and stage entry points (`config`, `stage`, `start`, `run_jobs`, `review`, `accept`, `accept_all`, `final_check`).
- `batch_stage.py`, `env_stage.py`, `models_stage.py`: stage runners called by `launch.stage`.
- `folder_batch.py`: folder scan and batch plan from target and reference folders (`scan`, `detect_new`, `plan`, `archive_completed`).
- `character_batch.py`: per-image process, variations, and ComfyUI queue with optional `on_accepted` callback. `process` writes `submission-NNNN.json` receipts when it uses the default `queue`.
- `character_graph.py`, `colab_models.py`, `colab_persistence.py`, `colab_preflight.py`, `colab_prepare.py`: graphs, model checks, Drive sync checks, and preflight checks.
- `reference_set.py`: expands `reference_set: all-five` jobs or an explicit `names` list.
- `subject_depth.py` and `subject_export.py`: depth graphs and subject geometry exports.
- `krea_edit.py`: optional Krea 2 Edit setup (`setup_workspace`, `fetch_assets`), graph builder (`build_graph`), server and prompt helpers (`ensure_server`, `submit_and_wait`, `output_paths`, `copy_verified`).

## Configuration rules

Use the [shared Colab guide](colab.md) for Drive paths, setup, failure reports and migration. The default batch root is `/content/drive/MyDrive/ComfyUI/Ideogram`. Older examples in the character-batch specification describe the previous root. Configure a legacy root explicitly only when continuing that tree. Use the matching Results folder ID and keep a single destination per run. The local test setting `drive_root` is unrelated to the notebook's `DRIVE_ROOT`.

- Call `launch.config(inventory_sha, extras_sha, models_sha, run_name, approved=...)` with the 64-character hex digests of `inventory.json`, runtime `extras`, and `models.json`.
- `results_id` is a parameter, not a constant in code (default `None`). Pass your own Drive `Results` folder ID for Drive API sync checks. When `results_id` is `None`, set `drive_root` in the config dict for a local folder stub or supply a custom sync verifier. `folder_batch.archive_completed` refuses to move originals when `results_id` is missing, so unverified files are never deleted.
- Review overrides (`review_zip`, `review_sha256`, `ring_sha256`) come from `config` arguments or keys in `c`. The defaults do not pin a personal review archive or image.
- `character_batch.variations` accepts `manual_mask_sha256` (reviewed mask gate) and `report_file` (write-once report receipt path) in a job entry.
- `lora_urls.txt`, `model_urls.txt`, `lora_manifest.json`, inputs, and results stay on the user's Google Drive. Never commit them to this repository.

## Tests

Run offline unit tests with `uv run`:

```bash
uv run --no-project --with pytest --with pillow --with numpy --with torch --with safetensors \
  python -m pytest -q tests/test_character_batch_review_gates.py tests/test_launch_and_krea_edit.py \
  tests/test_colab_batch.py tests/test_subject_depth.py
```
