## Repository Rules

- This repo is uv-first. Use `uv run` for Python/comfy-cli command execution,
  `uv pip --python <workspace-python>` for workspace dependency installs, and
  `uv run --python <workspace-python> --no-project python ...` for diagnostic
  Python that must target a workspace interpreter.
- Do not add direct `pip`, `python -m pip`, or unwrapped `python` workflow
  commands. If `uv` is missing, stop and ask for `uv` to be installed first.
- Keep machine-local configuration in ignored files such as `.envrc.local` or
  `.env.local`; do not commit tokens, model weights, local prompts, logs, or
  runtime histories.
- If token/env loading is needed from runtime ComfyUI paths, use
  `comfygo runtime-envrc` to create the machine-local runtime `.envrc`; do not
  hand-code secrets into runtime directories.

## Quality Gates (Before ANY Commit or Push)

**This rule applies to ANY coding agent you are using** (Grok, Claude, Cursor, Aider, Codex, Hermes, Agy, or future ones). The agent does not matter — the process does.

**Critical rule**: All code must pass local verification *before* you run `git commit` or `git push`.
There is no CI analysis to catch problems after push — the local checks below are the only quality gate. Once code is pushed, it is too late.

### Universal Enforcement (Works Regardless of Agent)
The real cross-agent hook is at the git level:

1. Pre-commit framework (`.pre-commit-config.yaml`) + the custom verifier.
2. You (or any agent) must run the following before committing:

```bash
# One-time setup (do this on the machine)
uv tool install pre-commit
pre-commit install

# Before every commit
./scripts/verify-quality.sh
```

The `pre-commit` hook runs automatically on `git commit`. The `verify-quality.sh` script runs the full local check suite (Ruff, Bandit, ShellCheck, relevant tests, hygiene, etc.).

**Never use `git commit --no-verify` or `git push --no-verify`** except in genuine emergencies (and document the reason).

### Instructions for Any AI Coding Agent
When you are talking to *any* coding agent about changes in this repo, the following must happen:

- The agent must instruct you (or directly run via tools) `./scripts/verify-quality.sh` **before** suggesting or executing a commit/push.
- If the script fails, the agent must help fix the issues and re-run the script until it passes with a ✅ message.
- Only then may the agent output a `git commit` or `git push` command.

This is the expected behaviour no matter which agent you have active at the moment.

See also:
- `.pre-commit-config.yaml`
- `scripts/verify-quality.sh`
- `docs/workflow.md` (Local Quality Gates section)
- Root `README.md` (Quality Gates section)
- The `local-quality-gates` skill (for agents that support formal skills like Grok)

### For Agents That Support Skills (Grok, etc.)
There is a dedicated `local-quality-gates` skill installed on this machine. When active, the agent should automatically run the verify script on any commit-related intent.

### Why This Design
- Git hooks + verify script = works **regardless** of which AI you are using right now.
- AGENTS.md (this file) = the canonical instructions you can paste or that smart agents read.
- Per-agent skills = nice-to-have automation on top for agents that have a skill system.

The combination ensures the correct behaviour is triggered *beforehand*, before any code reaches the remote.

### Even Stronger Universal Hook (Recommended for Heavy AI Use)
If you frequently let different AIs output raw `git commit` / `git push` commands, source this wrapper in your shell on the dev machine:

```bash
source scripts/git-with-verify.sh
```

After sourcing, every `git commit` and `git push` (no matter which agent suggested it) will automatically run the quality gates first.

You can add the `source` line to your `~/.bashrc`, `~/.zshrc`, or direnv setup for the project.

## Workflow Debug Protocol (for coding agents)

When a user reports ComfyUI workflow errors, use **read-only** diagnosis first:

```bash
# Failed after queue (preferred — no export needed)
comfygo workflow diagnose --latest-error
comfygo workflow diagnose --prompt-id <uuid>

# Pre-queue / validation errors (needs API JSON on disk)
comfygo workflow diagnose --workflow /path/to/workflow_api.json
```

1. Parse stdout JSON: `validation.node_errors`, `execution.errors`, `dependencies.missing_*`, `remediation`.
2. Build a patch file (array of ops: `set_input`, `connect`, `add_node`, `remove_node`) or a full replacement workflow JSON.
3. Apply patches (saves a checkpoint automatically):

```bash
comfygo workflow apply --workflow broken.json --patch fixes.json --output fixed.json --validate
```

4. Re-run `comfygo workflow diagnose --workflow fixed.json` until exit code `0`.
5. User loads `fixed.json` in ComfyUI (Load or drag-drop). Canvas auto-push is not available in v1.

Rollback:

```bash
comfygo workflow checkpoint list
comfygo workflow checkpoint restore --id <checkpoint_id> --output restored.json
```

Do not queue workflows or mutate the canvas directly. Run `remediation[].command` only with user approval.

## Workflow migration reviews

Apply [NAT-01](docs/native-migration.md#nat-01-replacement-order) to every
workflow change. Include the replacement order and evidence requirements in
each judge's briefing, including when a judge cannot read the repository.
Report execution and dependency reduction separately.
Apply [LOCAL-01](docs/native-migration.md#local-01-local-model-selection)
to every loader. Prefer direct local paths and keep NAS-backed and
unresolved models out of test runs.
Follow the [visual test SOP](docs/native-migration.md#visual-test-sop) for
every authorized workflow test. Brief every judge and runner on capturing
each image-producing step and opening the named evidence in rust-feh.

## Specification-driven changes

When work or tests justify a plan change, keep the intended outcomes instead of a stale task count.

- Record the decision, evidence, tradeoffs, and reason.
- Require independent review for material technical or architecture changes before you change the approach.
- Update affected specs, plans, tasks, checks, and tests together, invalidate only changed evidence, and keep unaffected work moving.
- Require explicit owner approval before you change goals, scope, authority, cost, production access, or publication.

## Requirements and Evidence Ledger

Keep [`docs/requirements-ledger.md`](docs/requirements-ledger.md) current for every coding agent working in this repository.

- Update `docs/requirements-ledger.md` whenever a PR merges or a live verification finishes. Update `docs/vision-lab-167-handoff.md` in the same PR when a Vision Lab `#167` round changes.
- Back every status change with concrete evidence (PR number, commit SHA, exact test command and count, or sanitized live run summary).
- Never promote offline or mocked tests to `Live verified`.
- Never write private paths, local hostnames, LAN IPs, Drive folder IDs, or secrets into the ledger.

<!-- SPECKIT START -->
For additional context about technologies to be used, project structure,
shell commands, and other important information, read the current plan
at specs/011-comfyui-platform/plan.md
<!-- SPECKIT END -->

## Git identity

Commit as `Mister K <678459+kairin@users.noreply.github.com>`. This is the
public GitHub name and the GitHub noreply email. Do not commit with another
name or with a personal email address. Check with `git config user.name` and
`git config user.email` before you commit.

## DBOS Workflows

This repository uses self-hosted DBOS on local PostgreSQL or SQLite.
Do not connect to DBOS Cloud, DBOS Conductor, or hosted `dbos-mcp`.
Use the `dbos-python` skill when you add or change workflows.

- **Database URL env var**: `DBOS_SYSTEM_DATABASE_URL` (loaded from `~/.config/000-222-my-comfyui-nodes/db.env`, mode `0600`, outside Git, with fallback to `fleetd.db.load_db_url`).
- **Test database env var**: `FLEETD_TEST_DATABASE_URL` (or an isolated SQLite file for unit tests).
- **Local inspection**: `DBOSClient` or `python -m fleetd.cli workflows` (`list`, `summary`, `show`).
- **Architecture authority**: `SF-ADR-019` and `000-0-workspace/durable/specs.html` (Revision 4).

### Required Entry Points

Run and extend these operator tasks through the listed DBOS workflows. Do not bypass them with ad-hoc scripts.

| Task | Workflow | Module |
| --- | --- | --- |
| Colab staged run and Drive inventory check | `colab_stage_operator_workflow` | `scripts/dbos_workflows.py` |
| Google Drive tree inventory and copy check | `drive_migration_workflow` | `scripts/dbos_workflows.py` |
| Authorized live ComfyUI window run | `live_comfy_window_workflow` | `scripts/dbos_workflows.py` |
| Spark GPU benchmark and Dynamo gate | `spark_gpu_benchmark_workflow` | `scripts/dbos_workflows.py` |

### When to Add a Workflow

Add `@DBOS.workflow()` only for multi-step operator tasks that need crash recovery, bounded retries, approval waits, or durable state.
Put side effects inside `@DBOS.step()`, and declare decorators on module-level functions.
Keep ComfyUI custom nodes, graph builders, pure calculations, read-only queries, and remote Colab VM modules as plain Python functions.
