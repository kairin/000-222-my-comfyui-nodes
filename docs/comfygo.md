# Use comfygo

Use `comfygo` to maintain a ComfyUI installation with the patches in this repository.
For individual packages, use the [selective installer](../README.md#install-your-first-node).

## Set the local paths

1. Open the repository directory.
2. Create `.envrc.local` with the paths for your computer.

   ```bash
   COMFYUI_DIR=/path/to/ComfyUI
   COMFY_CLI_DIR=/path/to/comfy-cli
   ```

3. Examine `.envrc` and the files it loads.
4. If you trust these files, enable direnv.

   ```bash
   direnv allow
   ```

5. Examine the installation.

   ```bash
   comfygo doctor
   ```

The repository file `.envrc` adds `scripts/` to `PATH`.
Without direnv, use `.env.local` and run `./scripts/comfygo` from the repository directory.

## Start ComfyUI

**CAUTION**

Save a copy of local changes before you start ComfyUI with this command.
Synchronization can remove files from matching package directories.

```bash
comfygo
```

The launcher patches comfy-cli when possible. It synchronizes nodes, applies ComfyUI patches, checks the nodes, and starts ComfyUI.
It does not download new upstream revisions at each start.

| Command | Function |
|---|---|
| `comfygo status` | Show the installation status. |
| `comfygo doctor` | Examine paths, patches, uv, and expected nodes. |
| `comfygo start` | Start ComfyUI. |
| `comfygo restart` | Stop a background instance that comfy-cli manages. Then start ComfyUI. |
| `comfygo install` | Install ComfyUI with comfy-cli. |
| `comfygo update` | Update ComfyUI with comfy-cli. Then synchronize the nodes. |
| `comfygo patch-cli` | Apply the local patches to comfy-cli. |
| `comfygo sync` | Synchronize the nodes and apply ComfyUI patches. |
| `comfygo refresh-upstreams` | Get the upstream revisions for local review. |
| `comfygo runtime-envrc` | Write a local direnv file for the runtime directory. |

See [model management](model-management.md) and [maintenance](maintenance.md) for examples.

## Use the local environment at startup

The runtime directory contains the ComfyUI code directory and the models directory.
The launcher imports the local environment for `comfygo`, `comfygo start`, and `comfygo restart`.
This gives the server access to local paths and tokens.

1. Create the runtime file.

   ```bash
   comfygo runtime-envrc
   ```

2. Open the runtime directory.

   ```bash
   cd /path/to/comfyui-runtime-root
   ```

3. Examine the new `.envrc` file.
4. If you trust the file, enable direnv.

   ```bash
   direnv allow
   ```

## Diagnose a workflow

1. Examine the last error.

   ```bash
   comfygo workflow diagnose --latest-error
   ```

2. Prepare the patch file for the workflow.
3. Apply the patch to a new file.

   ```bash
   comfygo workflow apply --workflow broken.json --patch fixes.json --output fixed.json --validate
   ```

The command also accepts a prompt identifier or a workflow file in the ComfyUI application programming interface (API) format.
The optional `--validate` flag uses the live ComfyUI server.
Use `comfygo workflow checkpoint list` to see checkpoints in `.comfygo_debug/`.
Use `comfygo workflow checkpoint restore` to restore a checkpoint.
