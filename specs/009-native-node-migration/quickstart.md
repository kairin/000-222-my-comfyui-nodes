# Quickstart: Native Node Migration

This guide proves the feature end to end. Command forms are in [contracts/cli.md](contracts/cli.md). Field rules are in [data-model.md](data-model.md).

## Before you start

- `uv` is installed. Run every command from the repository root.
- A separate test installation of ComfyUI 0.48.2 with frontend 1.61.13 is running on the loopback address. It has no account and no model weights. It holds copies of this repository's node packages from the commit under test. The steps to build it are in `docs/development.md` (section "Test installation").
- In the examples the test installation is at `http://127.0.0.1:8199`. Use your own address.
- Never use the address of the live server without the owner's approval for that run.

## 1. The record is valid and the documents match it

```bash
comfygo workflow record check
comfygo workflow record render --check
```

Expected: both exit with code 0. `check` prints `{"ok": true, ...}`. `render --check` reports that no file would change.

## 2. The built-in nodes in the record still exist

```bash
comfygo workflow record builtins --host http://127.0.0.1:8199
```

Expected: exit code 0, with empty `missing`, `changed` and `flag_changed` lists.

## 3. For contributors: equivalence tests (User Stories 1 and 3)

```bash
uv run --no-project --with websocket-client python scripts/native_equivalence.py --list
uv run --no-project --with websocket-client python scripts/native_equivalence.py --all --url http://127.0.0.1:8199 --json
```

Expected: `--list` names one test or more for each Replacement that has a layout. `--all` exits with code 0. Each test of a pack that is not installed reports "not run" with the reason and does not count as a pass.

Check the safety rules:

- Run a test without `--url`. Expected: exit code 2, and no request is sent.
- Each printed graph summary shows no paid generator class.

## 4. Apply a replacement to a synthetic workflow (User Story 2)

```bash
cp custom_nodes/comfygo_model_registry/tests/fixtures/native_migration/caption_wording_rules.json /tmp/copy.json
sha256sum /tmp/copy.json
comfygo workflow migrate --workflow /tmp/copy.json --replace SparkCaptionWordingRules --host http://127.0.0.1:8199
sha256sum /tmp/copy.json
```

Expected:

- Exit code 0 and an ApplyReport with `check.ok` true, one or more `replaced` items and a `checkpoint_id`.
- The two hashes of `/tmp/copy.json` are equal.
- `/tmp/copy.migrated.json` has no node of type `SparkCaptionWordingRules`.

Refusal cases, each with exit code 2 and no file written:

```bash
comfygo workflow migrate --workflow /tmp/copy.json --replace SeedreamProviderImage
comfygo workflow migrate --workflow /tmp/copy.json --replace SparkCaptionWordingRules --output /tmp/copy.json
```

The first is refused while OPEN-1 is open (`blocked_by`): the three provider gate node types stay in place until the owner decides. The second is refused because the output is the input.

Restore the copy from its checkpoint:

```bash
comfygo workflow checkpoint list
comfygo workflow checkpoint restore --id <checkpoint_id> --output /tmp/restored.json
```

Expected: `/tmp/restored.json` has the same hash as `/tmp/copy.json`.

## 5. The rebuilt copy opens in the editor (optional, test installation only)

Open the test installation in a browser that is not signed in. Load `/tmp/copy.migrated.json`. Expected: no missing-node message, and the links of the replaced node are in place.

## 6. Privacy and quality

```bash
./scripts/verify-quality.sh
```

Expected: all checks pass. Then check by hand that the changed files contain no workflow file name, prompt text, model file name, host name or machine-local path (FR-022).

## 7. Owner checks

These need the owner. They are not run by an agent.

- Provider gate, signed in, BytePlus selected: confirm on the owner's account that no credits are used. Record the result with `target` set to `owner_run`.
- Background removal comparison, if the owner prefers to run it on the live server.
