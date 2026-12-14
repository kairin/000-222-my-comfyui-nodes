# Data Model: Auto Remove-Replace v2

All data is in the workflow graph, in files, or in one planner answer. There is no database.

## 1. Owner inputs

| Field | Type | As loaded | Rule |
|---|---|---|---|
| `photo` | image | example photo from the profile | The photo's painted area (if any) is the painted anatomy area. |
| `remove_list` | text, one item on each line | example line | Spaces and empty lines only count as empty. |
| `replace_list` | text, one `item > replacement` on each line | example line | As above. |
| `fill_clutter` | on or off | **off** | Off: every item goes to the generative edit. |
| `anatomy_on` | on or off | off | Off: the reference has no effect. |
| `anatomy_reference` | image | example reference from the profile | Used only when `anatomy_on` is on. |
| `anatomy_note` | short text | empty | Optional. Sent to the planner. |
| `use_painted_area` | on or off | off | On: the anatomy area is the painted area of `photo`. |
| `working_megapixels` | number | 2.0 | Size of the working copy and of the result, as in v1. |

- `asked` = `remove_list` has content OR `replace_list` has content OR `anatomy_on` is on. When `asked` is false, the planner does not run.

## 2. Plan

One planner answer for one run. The format and rules are in [contracts/planner-plan.md](contracts/planner-plan.md).

| Key | Type | Meaning |
|---|---|---|
| `lama_targets` | text | Targets for the fast fill. Always empty when `fill_clutter` is off. |
| `edit_targets` | text | Targets for the generative edit. |
| `anatomy_target` | text | The body area in the photo where the anatomy goes. Empty when `anatomy_on` is off. |
| `edit_caption` | text | The instruction for the edit model. |
| `notes` | text | Items the planner did not see, and any mismatch it saw. |

- `usable` = the answer holds one JSON object AND at least one of the three target keys has content. A missing key reads as empty.

## 3. Lanes

A lane is one group of targets with its area.

| Lane | Target text | Area | Grow | Active when |
|---|---|---|---|---|
| Fill | `lama_targets` if `fill_clutter` is on, else empty | detector mask minus the guard area | 8 px | the text has content AND the detector found a box |
| Edit | `edit_targets`, joined with `lama_targets` if `fill_clutter` is off | detector mask | 24 px (16 to 32) | the text has content AND the detector found a box |
| Anatomy, automatic | `anatomy_target` | detector mask | 48 px (32 to 64) | `anatomy_on` AND the text has content AND the detector found a box |
| Anatomy, painted | none | painted area of `photo`, resized to the working size | none | `anatomy_on` AND `use_painted_area` AND the painted area has content |

Derived values:

- `has_content(text)`: the text has a character that is not a space or a comma.
- `found(lane)`: the detector's box list for the lane has a box.
- `stage1_active` = the fill lane is active.
- `stage2_active` = the edit lane is active OR an anatomy lane is active.
- `edit_area` = the edit lane's area joined with the active anatomy area.
- `guard_area` = the detector's mask for people and animals, grown by 16 px. It is made only when the fill lane is active.
- `guard_cut` = the fill area and the guard area overlap.
- `edited` = `stage1_active` OR `stage2_active`.
- `reduced` = the photo is wider than the result.

A step that belongs to a lane that is not active does not run.

## 4. Run state

```text
asked? ──no──> NOT_EDITED  (reason: nothing was asked)
  │yes
any lane active? ──yes──> EDITED  (the status line lists the lanes that ran)
  │no
plan usable? ──no──> NOT_EDITED  (reason: the planner's answer had no usable targets)
  │yes
NOT_EDITED  (reason: no target was found)
```

A painted anatomy area needs no target from the plan, so the lane test comes before the plan test.

| State | Saved file prefix | Image saved |
|---|---|---|
| EDITED | `Ideogram 4.6/Auto Edit` | the result |
| NOT_EDITED | `Ideogram 4.6/AutoEdit_NOT_EDITED` | the input at the working size, unchanged |

The status has one line for each lane that had target text and found no box, in both states: `Fast fill found none of these targets: <targets>.` and `Edit found none of these targets: <targets>.`

The status line also says when `guard_cut` is true, and gives the photo's size and the result's size when `reduced` is true.

Every run shows: the status line, the planner's raw answer (empty if the planner did not run), the notes, the target text of each lane, the box list of each lane that ran, and the anatomy description when `anatomy_on` is on.

## 5. Profile

Machine values that the generator puts in the workflow. The public profile is in the repository. A local profile is kept outside it.

| Field | Meaning |
|---|---|
| `unet`, `text_encoder`, `vae` | Ideogram 4.6 model files |
| `detector_checkpoint` | Detector model file |
| `planner_model` | Model name on the llama.cpp server |
| `photo`, `anatomy_reference` | Default input image names |
| `remove_example`, `replace_example` | Text in the boxes as loaded |

Rule: the public profile holds file names without folders and no name of the owner's images.

## 6. Reduced catalogue

For each node type that v2 uses: its package kind (`builtin`, `own`, `third-party` or `frontend`), the ordered inputs with their types, which inputs are widgets, and the outputs. No option lists. The generator takes widget order from it. `build.py --check` compares it with a live catalogue when `COMFYUI_URL` is set.

| Field | Type | Rule |
|---|---|---|
| `type` | text | The node type name, as the server's catalogue or the page names it. |
| `kind` | text | One of `builtin`, `own`, `third-party` or `frontend`. `builtin`: the module is `nodes` or starts with `comfy_extras` or `comfy_api_nodes`. `own`: the module is `custom_nodes.llama_cpp_chat` or starts with `custom_nodes.spark_`. `third-party`: any other module under `custom_nodes`. `frontend`: the server's catalogue does not have the type and the page supplies it (for example `MarkdownNote`). A subgraph type is not a catalogue entry. |
| `inputs` | list | The ordered inputs with their types, and which inputs are widgets. |
| `outputs` | list | The outputs, in order. |

Counts include the nodes inside subgraphs. v1 and v2 have four third-party instances of four types and three own instances of two types: `LlamaCppChat` two times, and `SparkCivitaiExport` one time inside the subgraph `Civitai · Format saved PNG`. Six node types are not built-in: the four third-party types, `LlamaCppChat` and `SparkCivitaiExport`. The local page check passes when every missing type is one of the six. A `frontend` type comes from no package and is never missing in the page.

## 7. Verification record

One JSON line for each check run, written outside the repository. The guide in `docs/` carries only the totals.

| Field | Type | Meaning |
|---|---|---|
| `check` | text | `probe-1` to `probe-3`, `generate`, `planner`, `safety`, `guard`, `coverage`, `anatomy`, `measure` |
| `target` | text | `local` or `live` |
| `case` | text | The scenario id from [quickstart.md](quickstart.md) |
| `build_sha256` | text | Fingerprint of the workflow that ran |
| `prompt_id` | text | The server's id for the run |
| `status` | text | `success` or `error` |
| `seconds` | number | Wall time of the run |
| `state` | text | `EDITED` or `NOT_EDITED`, from the saved file name |
| `executed_nodes` | list of text | Node ids that the server reported as executed |
| `raw_answer` | text | The planner's raw answer |
| `changed_px` | number | Changed pixels (D19) |
| `changed_outside_px` | number | Changed pixels outside the edit areas grown by 16 px |
| `changed_outside_pct` | number | Percent of changed pixels outside the edit areas grown by 16 px |
| `items` | list | For each item: `name`, `before_px` and `after_px`: the detector's mask pixels on the working image and on the result. |
| `overlap` | number | For painted-area runs: overlap of the edit area and the painted area |
| `pass` | true or false | The case's acceptance result |

Rule: a record holds no image and no server address.
