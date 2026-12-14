# Development requirements

Use a branch for each change. The protection rules for `main` require a pull request.
The repository uses local checks before each commit or push.
The protection rules do not require a status check.

## Local checks

The [verification script](../scripts/verify-quality.sh) runs Ruff, Bandit, ShellCheck, and the registry tests.
The [hook configuration](../.pre-commit-config.yaml) specifies additional file checks.
Examine the output for skipped checks and warnings.

Use the [contributor procedure](../CONTRIBUTING.md#check-the-change) for the complete sequence.
See the [workflow guide](workflow.md) for additional checks.

## Private data

Keep credentials, local prompts, user data, logs, caches, and model weights outside Git.
Keep local settings in files that Git ignores.
Do not include tokens in screenshots, test data, or examples.

## Project history

The project removed Codacy on 2026-08-09.

## Test installation

Tests of node replacements run on a separate ComfyUI installation.
They never run on a server that is in use.
A run on a live server needs the owner's approval for that run.
Each approved run is recorded in the table "Approved runs on the live server" in [native migration](native-migration.md).

Use these versions:

- ComfyUI 0.48.2 (git tag `v0.48.2`) with frontend package 1.61.13.
- CPU-only torch is enough.
- Python 3.12 in a virtual environment made with `uv`.

Build the installation:

1. Choose a folder outside this repository and call it `$TEST_ROOT`.
2. Clone ComfyUI at tag v0.48.2:

   ```bash
   git clone --branch v0.48.2 --depth 1 https://github.com/comfyanonymous/ComfyUI "$TEST_ROOT/ComfyUI"
   ```

3. Create the virtual environment:

   ```bash
   uv venv --python 3.12 "$TEST_ROOT/venv"
   ```

4. Install CPU torch:

   ```bash
   uv pip install --python "$TEST_ROOT/venv/bin/python" torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   ```

5. Install the ComfyUI requirements:

   ```bash
   uv pip install --python "$TEST_ROOT/venv/bin/python" -r "$TEST_ROOT/ComfyUI/requirements.txt"
   ```

6. Confirm the frontend version:

   ```bash
   uv pip list --python "$TEST_ROOT/venv/bin/python"
   ```

   Look for `comfyui-frontend-package 1.61.13`.

Copy node packages from the commit under test.
Never copy from a working tree with uncommitted changes.

```bash
git archive <commit> <package path> | tar -x -C "$TEST_ROOT/staging"
```

Then move the package folder into `$TEST_ROOT/ComfyUI/custom_nodes/`.
Write the commit id into `$TEST_ROOT/NODES_COMMIT`.
Restart the installation after each copy.

Start the installation with a private home folder:

```bash
HOME="$TEST_ROOT/home" uv run --python "$TEST_ROOT/venv/bin/python" --no-project python "$TEST_ROOT/ComfyUI/main.py" --cpu --listen 127.0.0.1 --port 8199
```

Stop it by ending that process.
Stop only the process you started.

Rules for the test installation:

- It listens on 127.0.0.1 only.
- It has no account, and nobody signs in there.
- It has no model weights unless the owner approves a download.
- No paid generator node is on a branch that runs.
- Every command that contacts it takes the address explicitly, for example `--url http://127.0.0.1:8199` or `--host http://127.0.0.1:8199`.
- There is no default address.
- Stop it when the test session ends.
