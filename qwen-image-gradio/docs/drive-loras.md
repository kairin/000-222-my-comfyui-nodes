# Google Drive LoRAs on a local Vision Lab server

The server uses the signed-in user's read-only rclone remote `gdrive:ComfyUI/colab-data/loras` (override with `QWEN_DRIVE_LORAS_REMOTE`).
Set `QWEN_DRIVE_LORAS=1` on the first launch. A saved catalog enables Drive on
later launches. Set `QWEN_DRIVE_LORAS=0` to return to local discovery.
Explicit `QWEN_LORA_GLOBS` or `QWEN_LORA_MANIFEST` settings take precedence,
so the Colab notebook continues to use mounted files.

Startup and **Rescan LoRAs** read `lora_manifest.json`. The picker lists the
manifest entries, grouped by repository. Enable a LoRA, set its strength and
press **Generate**. The live console shows download progress. Only enabled
weights are fetched. The server verifies the size and SHA-256 before storing
each file under `~/.cache/vision-lab/qwen-loras/` by its digest.

When Drive is unavailable, the last saved catalog remains visible. Only cached
weights work offline. An uncached selection fails with an error. Rescan after
reconnecting. Old versions remain in the cache when the manifest changes.
