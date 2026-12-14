# Contract: Workflow interface

What the owner sets and sees in `Edit/Image Edit/Ideogram 4.6 - Auto Remove-Replace v2`. Titles are the node titles in the graph.

## Groups, left to right

| Group | Holds |
|---|---|
| 1. Your inputs | Every control in the next table and the usage note |
| 2. Plan | The planner, its raw answer, the notes, the three target texts and the caption |
| 3. Find | The detectors, the box lists and the mask overlays |
| 4. Fast fill (optional) | The fast fill and its paste-back |
| 5. Edit | Crop, the Ideogram 4.6 chain, restore, paste-back |
| 6. Result | Status, save, before and after compare |
| Models | The loaders |

Every node is in one group. No two nodes overlap by more than 30%.

## Controls

| Title | Kind | As loaded | Effect |
|---|---|---|---|
| Photo | image | example | The image to edit. Paint on it in the mask editor to give the anatomy area. |
| REMOVE (one item on each line) | text | one example line | Items to remove |
| REPLACE (item > replacement) | text | one example line | Items to replace |
| Use fast fill for background clutter | switch | **off** | On: free-standing objects go to the fast fill. |
| Anatomy from reference | switch | off | On: the anatomy lane runs. |
| Anatomy reference | image | example | The reference for the anatomy lane |
| Anatomy note (optional) | text | empty | A short hint for the planner |
| Use painted area for anatomy | switch | off | On: the area painted on the photo is the anatomy area. |
| Working size (megapixels) | number | 2.0 | Size of the working copy and of the result, as in v1. |

The owner types nothing else. No positions, boxes or sizes.

## Shown after every run

| Title | Content |
|---|---|
| STATUS | One of the status texts below |
| Planner: raw answer | The planner's full answer, or empty if it did not run |
| Planner: notes | Items not seen and mismatches |
| Targets: fast fill / edit / anatomy | The three target texts after the route rule |
| Found: fast fill / edit / anatomy | The detector's boxes with scores for each lane that ran |
| Edit caption | The instruction sent to the edit model |
| Anatomy description | The description of the reference, when the anatomy lane is on |
| Areas | An overlay of the fill area and of the edit area on the photo |
| Before / after | The compare view |

## Status texts

| State | Text |
|---|---|
| EDITED | `EDITED. Lanes: <fast fill, edit, anatomy as they ran>.` |
| NOT_EDITED | `NOT_EDITED: nothing was asked. Both lists are empty and anatomy is off.` |
| NOT_EDITED | `NOT_EDITED: the planner's answer had no usable targets. See the raw answer.` |
| NOT_EDITED | `NOT_EDITED: no target was found.` |

The status adds these lines when they apply:

| When | Added text |
|---|---|
| The fast fill is on, its target text has content and the detector found no box | `Fast fill found none of these targets: <targets>.` |
| The edit target text has content and the detector found no box | `Edit found none of these targets: <targets>.` |
| The anatomy lane is on and is not active | `Anatomy did not run: <no target found | nothing is painted on the photo>.` |
| The fast fill is on and the guard cut the fill area | `A fast-fill target touches a person or an animal and was left unchanged there.` |
| The photo is larger than the result | `Result <W> x <H> is smaller than the photo <W> x <H>.` |

These lines are added in both states.

## Saved file

| State | Prefix |
|---|---|
| EDITED | `Ideogram 4.6/Auto Edit` |
| NOT_EDITED | `Ideogram 4.6/AutoEdit_NOT_EDITED` |

One file for each run. A NOT_EDITED file is the input at the working size with no changed pixels. The two prefixes are constants with the node titles `Prefix: edited` and `Prefix: not edited`.

## Guarantees

1. As loaded, the fast fill does not run, whatever the planner answers.
2. A lane that is not active runs no model.
3. With the fast fill on, the fill step changes no pixel outside the fill area.
4. Outside the edit areas grown by 16 pixels, no more than 0.5% of changed pixels are found.
5. The workflow has four third-party node instances and three own node instances, as v1. The count includes the one own node inside the subgraph `Civitai · Format saved PNG`. Every other node is built-in or is a note that the page supplies (kind `frontend`).
6. With the fast fill on, the fill changes no pixel on a detected person or animal, whatever the planner answers.
7. When several instances of a listed item are visible, all of them are edited, up to eight.

## Not in this interface

- A choice of route for each item.
- A result at the photo's original size. The result is at the working size.
- The remote text encoder.
- The check outputs of `build.py --with-check-outputs`; they are only in the API-format prompt of the checks.
