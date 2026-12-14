# Auto Remove-Replace v2

This guide explains how to use `Edit/Image Edit/Ideogram 4.6 - Auto Remove-Replace v2` and how to run the contributor tools.

Measured check results will be added in `T047` after live verification.

## How to use the workflow

Set the controls in the `1. Your inputs` group, then queue the workflow. You do not need to type positions, boxes, or sizes.

| Control | Kind | Default | Effect |
|---|---|---|---|
| Photo | image | example | Photo to edit. Paint on it in the mask editor to mark a custom anatomy area. |
| REMOVE (one item on each line) | text | example line | Items to remove. |
| REPLACE (item > replacement) | text | example line | Items to replace. Without `>`, the planner selects a replacement. |
| Use fast fill for background clutter | switch | off | On: free-standing objects go to the fast fill. Off: every item goes to the generative edit. |
| Anatomy from reference | switch | off | On: the anatomy lane runs. |
| Anatomy reference | image | example | Reference image for the anatomy lane. |
| Anatomy note (optional) | text | empty | Short hint sent to the planner. |
| Use painted area for anatomy | switch | off | On: the painted area on the photo replaces automatic anatomy detection. |
| Working size (megapixels) | number | 2.0 | Size of the working copy and of the saved result. |

## Output shown after every run

The `2. Plan`, `3. Find`, and `6. Result` groups show these panels after every run:

- `STATUS`: Main run status and any added warnings.
- `Planner: raw answer`: Full JSON answer from the planner, or empty if the planner did not run.
- `Planner: notes`: Items that the planner did not see, and any mismatch with the reference.
- `Targets: fast fill / edit / anatomy`: Final target phrases after the routing rule.
- `Found: fast fill / edit / anatomy`: Detector boxes and scores for each active lane.
- `Edit caption`: Text instruction sent to the edit model.
- `Anatomy description`: Plain description of the anatomy reference when `Anatomy from reference` is on.
- `Areas`: Overlay of the fill area and the edit area on the photo.
- `Before / after`: Interactive compare view.

## Status lines and NOT_EDITED files

Each run saves one image file:

- `EDITED`: Saved with prefix `Ideogram 4.6/Auto Edit`. Status reads `EDITED. Lanes: <fast fill, edit, anatomy as they ran>.`
- `NOT_EDITED`: Saved with prefix `Ideogram 4.6/AutoEdit_NOT_EDITED`. The saved image is the input photo at the working size, with zero changed pixels.

A `NOT_EDITED` status reports one of three reasons:

1. `NOT_EDITED: nothing was asked. Both lists are empty and anatomy is off.`
2. `NOT_EDITED: the planner's answer had no usable targets. See the raw answer.`
3. `NOT_EDITED: no target was found.`

In both states, the status adds these lines when they apply:

- `Fast fill found none of these targets: <targets>.`
- `Edit found none of these targets: <targets>.`
- `Anatomy did not run: <no target found | nothing is painted on the photo>.`
- `A fast-fill target touches a person or an animal and was left unchanged there.`
- `Result <W> x <H> is smaller than the photo <W> x <H>.`

## Known limits

- **Joined targets**: When several phrases are joined in one lane and no box is found, the detector cannot tell which single phrase missed. Check `Planner: notes` for items not seen. All preview nodes sit after lazy switches so unused lanes do not run.
- **Automatic anatomy area**: The automatic anatomy lane uses a fixed 48-pixel grow around the detected body part. Turn on `Use painted area for anatomy` and paint on `Photo` when the new part is larger or sits elsewhere.
- **Test image coverage**: Automated checks cover the review photo and synthetic generated test photos. The working copy enlarges smaller test images to the working size.
- **Working size**: The saved result stays at the 2.0-megapixel working size. When the input photo is larger, the status line reports both sizes.

## Differences from standard Ideogram 4.6 edit workflows

This workflow has two intended differences from the standard Ideogram 4.6 edit workflows:

1. The `llama.cpp` planner writes the edit caption from your short lists.
2. The generative edit runs on a cropped mask region and pastes the result back into the working image.

## Corrections to v1 statements

The v1 review found four statements that did not match the v1 graph:

1. v1 did not protect worn items from the fast fill. The shipped example sent sunglasses to the fast fill and erased the eyes. v2 disables the fast fill by default and guards people and animals when it is on.
2. v1 did not flag unusable or empty runs as `NOT_EDITED`. It saved the untouched image under the normal edit prefix.
3. v1 and v2 contain four third-party node instances and three own node instances, including one own node inside the `Civitai · Format saved PNG` subgraph rather than two own instances.
4. v1 did not composite the fast-fill output back through its mask. v2 adds masked paste-back on the fast fill.

## Contributor tools

Contributor scripts live under `scripts/auto_remove_replace/`. Run all commands from the repository root with `uv run --no-project`.

Set `COMFYUI_URL` to the target server address before running live or local server checks. Set `COMFYUI_INSECURE_TLS=1` only when a self-signed certificate is approved for that run.

Build and check the workflow without writing files:

```bash
uv run --no-project python scripts/auto_remove_replace/build.py --check
```

Run a probe or check graph against a ComfyUI server:

```bash
uv run --no-project --with websocket-client python scripts/auto_remove_replace/run.py \
  --api PATH --case ID --set NODE_TITLE.INPUT=VALUE --records PATH
```

Measure pixel changes between before and after images:

```bash
uv run --no-project --with pillow --with numpy python scripts/auto_remove_replace/measure.py \
  --before PATH --after PATH --mask PATH
```

Run the offline unit test suite:

```bash
uv run --no-project python -m unittest discover -s tests -p test_auto_remove_replace.py
```
