# Contribute to the node library

## Prepare a change

1. Read the [development requirements](docs/development.md).
2. Find the package in the [repository layout](docs/architecture.md).
3. Edit the source in this repository.
4. Keep the node identifiers and the order of the controls.
5. Test the change in a separate ComfyUI installation.

Changes to identifiers or control order can break saved workflows.
Use a live installation for temporary experiments only.

## Check the change

1. Install the Git hooks once per checkout.

   ```bash
   uv tool install pre-commit
   pre-commit install
   ```

2. Run the hooks before each commit.

   ```bash
   pre-commit run --all-files
   ```

3. Run the local checks before each commit or push.

   ```bash
   ./scripts/verify-quality.sh
   ```

4. Run the tests for the package.
5. Examine the changes for private data.
6. Submit a pull request.

See the [comfygo guide](docs/comfygo.md) for local configuration.
Read the [maintenance guide](docs/maintenance.md) before you copy changes to a live installation.
