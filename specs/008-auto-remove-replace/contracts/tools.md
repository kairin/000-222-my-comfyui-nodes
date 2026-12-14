# Contract: Tools

Contributor tools under `scripts/auto_remove_replace/`. They are not daily commands, and `comfygo` does not change. Run every command from the repository root.

## Environment

| Variable | Used by | Meaning |
|---|---|---|
| `COMFYUI_URL` | `build.py --check`, `run.py` | Base address of the ComfyUI server, live or local. Never written to a file. |
| `COMFYUI_INSECURE_TLS` | the same | Set to `1` to accept a self-signed certificate. |

## build.py

```bash
uv run --no-project python scripts/auto_remove_replace/build.py \
  [--profile PATH] [--out PATH] [--api-out PATH] [--check] [--test-image b|c|r] [--probe 1a|1b|2a|2b|2c] [--planner-only] [--with-check-outputs] [--measure N]
```

| Flag | Default | Meaning |
|---|---|---|
| `--profile` | `scripts/auto_remove_replace/profile.public.json` | Machine values for this build |
| `--out` | `docs/auto-remove-replace.json` | The UI-format workflow |
| `--api-out` | none | Also write the API-format prompt, for `run.py` |
| `--check` | off | Build in memory, run the checks, write nothing |
| `--test-image` | none | With `--api-out`, write the API-format prompt that makes one test image; it uses the model chain and settings of the owner's Ideogram 4.6 text-to-image workflow without its prompt-expansion step, at `1024 by 1024`, and the prompt in `prompts/test_images.json`. |
| `--probe` | none | With `--api-out`: write the API-format prompt of one probe graph of quickstart.md. Probe 3 is the full prompt with both boxes set empty by `run.py --set`. |
| `--planner-only` | off | With `--api-out`: write the planner part only: photo, small copy, planner and the preview of the raw answer. No detector and no image model. |
| `--with-check-outputs` | off | With `--api-out`: add the check outputs to the API-format prompt. The UI-format workflow never has them. |
| `--measure N` | 0 | With `--with-check-outputs`: add N measurement slots, 1 to 8. |

Checks in `--check`: link integrity in both directions; every widget value has the type in the reduced catalogue; no node pair overlaps by more than 30%; every node is in a group; four third-party instances and three own instances, counted with the nodes inside subgraphs; every other node has the kind `builtin` or `frontend`; the workflow id is a version-4 UUID; no image name of a local profile and no local-profile value with a folder is in a path under `docs/` or `scripts/`. With `COMFYUI_URL` set, it also compares the reduced catalogue with the server's catalogue for the node types in use.

| Exit code | Meaning |
|---|---|
| 0 | Built, or all checks passed |
| 1 | A check failed. Each failure is one line on stderr. |
| 2 | Usage error, unreadable profile, or server not reachable for the live comparison |

**Check outputs**

| Node title | Contents |
|---|---|
| `CHECK working image` | the photo at the working size |
| `CHECK fill raw` | the output of the fill node before the paste-back |
| `CHECK fill pasted` | the image after the paste-back |
| `CHECK fill area` | the fill area after the guard |
| `CHECK guard area` | the area of detected people and animals |
| `CHECK edit area` | the edit area with the anatomy area |
| `CHECK painted area` | the painted area at the working size |
| `MEASURE n before` and `MEASURE n after` | for slot n, the detector's mask for the text in `MEASURE phrase n`, on the working image and on the result |

A CHECK output is linked after the lazy switch of its lane and does not make a node run that does not run without it. When the lane is not active, a mask output is empty and an image output is the working image. A MEASURE slot runs the detector two times in the same job and adds no job.

Stdout: one JSON line with `out`, `sha256`, `nodes`, `links`, `third_party`, `own`.

Rule: the same sources and profile give the same bytes.

## run.py

```bash
uv run --no-project --with websocket-client python scripts/auto_remove_replace/run.py \
  --api PATH --case ID --set NODE_TITLE.INPUT=VALUE ... --records PATH [--live] [--dry-run] [--timeout SECONDS] [--download TITLE ...]
```

- Without `--live`, it accepts only a loopback address and stops with exit code 2 for any other. `--live` is used only inside the owner's time window.
- Before it queues, it reads the server's queue. If the queue holds a job, it stops with exit code 3 and queues nothing.
- It queues one job, waits for the end, and writes one line to the records file ([data-model.md](../data-model.md), section 7).
- It records the node ids from the server's `executing` messages.
- It downloads the saved image to the folder of the records file. It writes nothing in the repository.
- `--dry-run` prints the job that it would queue and sends no request.
- `--download TITLE` can be given more than once. It also downloads the images of the node with that title, to the folder of the records file.
- `--set` changes a widget value. If the input has a link, `--set` replaces the link with the value.
- Check runs set the two file prefixes to `Ideogram 4.6/AutoEdit_check` and `Ideogram 4.6/AutoEdit_check_NOT_EDITED` with `--set`, so that check files differ from the owner's results.

| Exit code | Meaning |
|---|---|
| 0 | The run ended with status success |
| 1 | The run ended with an error. The record holds the server's error text. |
| 2 | Usage error or server not reachable |
| 3 | The queue was not empty. Nothing was queued. |

It never deletes, never overwrites a workflow, and uploads only with `--upload PATH`, once for each call.

## measure.py

```bash
uv run --no-project --with pillow --with numpy python scripts/auto_remove_replace/measure.py \
  --before PATH --after PATH [--mask PATH ...] [--painted PATH] [--item NAME=BEFORE_MASK,AFTER_MASK ...] [--grow 16] [--threshold 10] [--records PATH --case ID]
```

Stdout: one JSON line with `changed_px`, `changed_outside_px`, `changed_outside_pct`, `overlap` when `--painted` is given, and `items` when `--item` is given.

- A pixel is changed when any channel differs by more than the threshold (of 255).
- "Outside" is outside the union of the masks grown by `--grow` pixels.
- `overlap` is intersection over union of the union of the masks and the painted area.
- Images of different sizes are an error (exit code 2). The tool does not resize.
- `items` is a list, and each entry has `name`, `before_px` and `after_px` (the number of mask pixels above one half).
- With `--records` and `--case`, the tool appends one line with `check` set to `measure`, the case and the measured fields.

## save (phase C1)

`run.py --save-workflow PATH --name "Edit/Image Edit/Ideogram 4.6 - Auto Remove-Replace v2"`

- It first asks the server for that name. If the name exists, it stops with exit code 3.
- It saves with the server's no-overwrite option, reads the file back, and prints the fingerprint and the number of workflows before and after.
- It runs only for the fixed name above and only with `--confirm-save`.

## Tests

```bash
uv run --no-project python -m unittest discover -s tests -p test_auto_remove_replace.py
```

The tests need no server and no model. They cover the `--check` list, a second build with the same bytes, the prompt rules in [planner-plan.md](planner-plan.md), `run.py --dry-run`, and `measure.py` on images made in the test. They also cover the refusal to queue on a busy server and the refusal to save over an existing name. The tests replace the HTTP layer with a fake object. They open no socket.
