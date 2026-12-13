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
