# Maintain the ComfyUI installation

Use the [local configuration](comfygo.md#set-the-local-paths) before you run these commands.
Keep the source in this repository. Copy the changes to the live installation after review.

## Get upstream changes

1. Record each upstream source and revision in [UPSTREAMS.tsv](../UPSTREAMS.tsv).
2. Get the upstream files.

   ```bash
   comfygo refresh-upstreams
   ```

3. Examine the changes.
4. Use the [contributor procedure](../CONTRIBUTING.md) to test and commit the changes.

The refresh command changes the repository copy only. It does not push changes or modify the live installation.
For automation without direnv, use `./scripts/update-from-upstreams.sh`.

## Synchronize the installation

1. Examine the proposed changes.

   ```bash
   comfygo sync --dry-run
   ```

   The preview can create empty directories. It skips the patches.

2. Save a copy of any local changes in the target packages.

   **CAUTION**

   Synchronization can delete files from matching package directories.
   The script also copies individual files at the top level.

3. Synchronize the packages.

   ```bash
   comfygo sync
   ```

4. Restart ComfyUI.

## Use the scripts without the launcher

Use these alternatives from the repository directory. Replace each example path with the correct path.
The scripts work before you apply the `comfy local-nodes` patch.

| Task | Command |
|---|---|
| Preview synchronization | `COMFYUI_DIR=/path/to/ComfyUI ./scripts/install-to-comfyui.sh --dry-run` |
| Synchronize packages and apply patches | `COMFYUI_DIR=/path/to/ComfyUI ./scripts/install-to-comfyui.sh` |
| Start ComfyUI | `COMFYUI_DIR=/path/to/ComfyUI ./scripts/comfy-launch-with-local-nodes.sh -- --listen 127.0.0.1 --port 8188` |
| Update ComfyUI | `COMFYUI_DIR=/path/to/ComfyUI ./scripts/comfy-update-with-local-nodes.sh` |
| Install ComfyUI | `COMFYUI_DIR=/path/to/ComfyUI ./scripts/comfy-install-with-local-nodes.sh --restore --fast-deps --nvidia` |
| Apply the patch to comfy-cli | `COMFY_CLI_DIR=/path/to/comfy-cli ./scripts/apply-comfy-cli-patches.sh` |

If comfy-cli has the patch, you can also use this command.

```bash
uv run comfy --workspace /path/to/ComfyUI local-nodes sync --repo "$PWD"
```
