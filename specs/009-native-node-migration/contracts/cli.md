# Command Contracts: Native Node Migration

All user-facing commands are subcommands of `comfygo workflow`. The equivalence script is a contributor tool.

Common rules:

- A command that contacts a server takes `--host URL` (or `--url URL` for the script). It has no default and no environment fallback. Without it the command exits with code 2.
- `record` and `migrate` send `GET` requests only. They never send a workflow to `/prompt`.
- JSON goes to standard output. Messages for a person go to standard error.
- `--record PATH` defaults to `docs/native-migration-record.json`.

## `comfygo workflow record check [--record PATH]`

Checks the record against [data-model.md](../data-model.md).

| Exit code | Meaning |
|---|---|
| 0 | The record is valid. |
| 1 | One or more rule failures. Output: `{"ok": false, "errors": [{"entry": "<class_name or decision id>", "field": "<field>", "message": "<text>"}]}` |
| 2 | The file is missing or is not JSON. |

## `comfygo workflow record render [--record PATH] [--check]`

Rebuilds the tables and counts between markers in `docs/native-metadata.md`, `docs/native-node-survey.md` and `docs/native-migration.md`.

- Marker form: `<!-- native-record:begin NAME -->` and `<!-- native-record:end NAME -->`. Text outside markers is not changed.
- Runs `record check` first and stops on a failure.
- Stops with exit code 1 when a marker is missing or a class name in a document has no record entry.
- `--check` writes nothing and exits with code 1 when a file would change.

## `comfygo workflow record builtins --host URL [--record PATH]`

Compares each `builtin_nodes` item in the record with `/object_info` of the test installation.

- Output: `{"ok": bool, "missing": [...], "changed": [{"name": ..., "recorded_inputs": [...], "current_inputs": [...]}], "flag_changed": [...]}`
- Exit code 1 when anything is missing or changed.

## `comfygo workflow migrate --workflow COPY --replace CLASS_NAME [--output PATH] [--host URL] [--dry-run] [--record PATH]`

Applies one verified replacement to a copy of a saved workflow in the editor format.

- Refuses, writes nothing and exits with code 2 when: the Replacement is missing; its `status` is not `verified`; its `blocked_by` is not empty; `--output` is the same file as `--workflow`; or the resolved `--workflow` or `--output` path is under any folder listed in `COMFYGO_PROTECTED_ROOTS` (folders of the live server separated by `os.pathsep`, compared as resolved paths).
- Default output: the input name with `.migrated.json` in place of `.json`, in the same folder.
- Saves a checkpoint of the input through the feature 007 checkpoint store before it writes.
- Walks the root graph and every subgraph definition.
- Runs a structural check before writing and writes atomically via a temporary file.
- With `--host`, performs `GET /object_info` only to compare node classes and slot types. It never calls `POST /prompt` or queues workflows (feature 006 validation is not used). Without `--host`, the check is structural only and the report says so.
- Output: an ApplyReport ([data-model.md](../data-model.md)).

| Exit code | Meaning |
|---|---|
| 0 | Written (or dry run) and `check.ok` is true. |
| 1 | Written, and `check.ok` is false. |
| 2 | Refused or wrong arguments (including `COMFYGO_PROTECTED_ROOTS` match). Nothing written. |

## `scripts/native_equivalence.py` (contributor tool)

```bash
uv run --no-project --with websocket-client python scripts/native_equivalence.py --list
uv run --no-project --with websocket-client python scripts/native_equivalence.py TEST --url URL [--json] [--write-record] [--insecure]
uv run --no-project --with websocket-client python scripts/native_equivalence.py --all --url URL [--json] [--write-record] [--insecure]
```

- `--list` prints the test names and needs no server.
- `--insecure` disables TLS certificate verification and is permitted strictly for owner-approved runs only (never for normal or test-installation runs).
- A test builds its graph from the Replacement's `layout` in the record, using fresh inputs on each run.
- A test fails (reporting the error text when a run error occurs) when the run reports an error, when a compared result came from the cache, or when a node of a paid generator class is in the graph.
- `--json` prints one TestResult per test. `--write-record` replaces the matching `TestResult` (`name` + `target`) in the record, updates `updated`, and sets `status` to `failed` if any case fails, `verified` only if every case of every test passes AND `behaviours` is complete AND `editor_templates` exist, else leaves `status` as `candidate`.
- Exit code 0 only when every selected test passes.
