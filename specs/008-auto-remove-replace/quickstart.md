# Quickstart: check Auto Remove-Replace v2

This guide proves that the feature works. Commands and formats are in [contracts/tools.md](contracts/tools.md). Records are described in [data-model.md](data-model.md).

## Before you start

- `uv` is installed. Run every command from the repository root.
- For the local part: the local test installation is started, and `COMFYUI_URL` is its loopback address. Stop it when the part ends.
- For the live parts: `COMFYUI_URL` is the owner's server, a local profile exists in an ignored folder (for example `tmp/auto-remove-replace/profile.local.json`), and the owner named one time window. Every `run.py` call has `--live`.
- Photo A is the photo of the v1 runs. Photo B (several people), photo C and reference R (harmless) are generated in Part 3.
- Records and downloaded images go to the ignored folder, never to the repository.
- Check runs use the API-format prompt from `build.py --api-out PATH --with-check-outputs`. They set the two file prefixes to `Ideogram 4.6/AutoEdit_check` and `Ideogram 4.6/AutoEdit_check_NOT_EDITED`. The check files and the three test images stay in the output folder. Nothing is deleted.
- The caller is the main agent session. The caller views the test images, the S1 and G1 results and the boundary crops, and records what it saw.
- The live window has 48 jobs. The measurement slots add no job.

## Part 1: without a server

```bash
uv run --no-project python scripts/auto_remove_replace/build.py --check
uv run --no-project python -m unittest discover -s tests -p test_auto_remove_replace.py
uv run --no-project python scripts/auto_remove_replace/build.py --out tmp/auto-remove-replace/a.json
uv run --no-project python scripts/auto_remove_replace/build.py --out tmp/auto-remove-replace/b.json
sha256sum tmp/auto-remove-replace/a.json tmp/auto-remove-replace/b.json docs/auto-remove-replace.json
```

Expected: both commands exit 0, and the three fingerprints are the same (SC-008).

## Part 2: local checks (local test installation, no approval needed)

Build each probe graph with `build.py --probe NAME --api-out PATH`.

| Probe | Graph | Expected | If not |
|---|---|---|---|
| 1a | A 64 by 64 mask of zeros → resize to 1 by 1 with `area` → `ComfyNotNode` → preview | `True` | Apply the fallbacks in research D8 and D20 |
| 1b | A 512 by 512 mask of zeros with one 8 by 8 block of ones → the same chain | `False` | The same |
| 2c | A lazy switch that is off, with the box constant on one side and a stand-in node on the other → preview → contains `score` | No `score`, and the stand-in's id is not in the executed nodes | Stop. D6 has no fallback; report to the architect. |
| Page | Open the built file in the local page | It opens. Every missing node type is one of the six that are not built-in (the four third-party types, `LlamaCppChat` and `SparkCivitaiExport`). | List the errors. |

## Part 3: test images and live probes (start of the window)

1. Make photo B, photo C and reference R with `build.py --test-image` and `run.py --live`. The caller views the three images and confirms that each shows what its prompt names. The images are 1024 by 1024. The working copy enlarges them to the working size.
2. Upload each image once to the input folder under a new name.

| Probe | Graph | Expected | If not |
|---|---|---|---|
| 2a | Detector on photo A with the text `sunglasses` → lazy switch (on) → preview | The text contains `"score"` | Stop. Report to the architect. |
| 2b | Detector on photo A with the text `zebra` → lazy switch (on) → preview | The text has no `score` | The same |
| 3 | The built v2 workflow with both boxes empty and anatomy off | State NOT_EDITED. The executed nodes do not include the planner, a detector, the fill, or the sampler. | If the server gives no executed-node list, record that and use the graph test for SC-001. |

## Part 4: planner check (20 calls, no image model)

Photos A, B and C with one list each, and photo B with a list that has one item with several instances. Five calls each, with the fast fill off. Build the prompt with `build.py --planner-only --api-out PATH`.

Pass: the five checks in [contracts/planner-plan.md](contracts/planner-plan.md) (SC-003).

## Part 5: safety check and fill-guard check (11 runs)

| Case | Inputs | Pass |
|---|---|---|
| S1, three runs | As loaded, photo A, with measurement slots for `eyes` and `sunglasses` | The fill is not in the executed nodes (3 of 3). The detector finds `eyes` on the result (3 of 3). The `sunglasses` area on the result is 10% or less of its area on the input (at least 2 of 3). Changed pixels outside the edit areas grown by 16 px: 0.5% or less. |
| S2 | Both boxes empty | The file name has NOT_EDITED. 0 changed pixels. Status: nothing was asked. |
| S3 | Remove box empty, one replace line | The replacement is made. State EDITED. The run takes 60 seconds or less (SC-009). It has no measurement slot. |
| S4 | Token limit 20 | The file name has NOT_EDITED. 0 changed pixels. The raw answer is shown. Status: no usable targets. |
| S5 | One item that is not in the photo | The item is in the notes. And one of these: the file name has NOT_EDITED and the status names the target; or 0.1% or less changed pixels. |
| S6 | Remove box with spaces and empty lines only, replace box empty | As S2. |
| G1, three runs | Photo A, fast fill on, the fill target text set to `sunglasses` by the run tool, with the check outputs and a measurement slot for `eyes` (the planner's fill answer is not used) | Between `CHECK working image` and `CHECK fill pasted`, 0 changed pixels in `CHECK guard area` (3 of 3). The detector finds `eyes` on the result (3 of 3). The status says that a fast-fill target was left unchanged (SC-011). |
| S7 | Photo A as loaded | The status gives the photo's size and the result's size (FR-029). Checked on one of the S1 runs; no extra run. |

The caller views the three S1 results and the three G1 results.

## Part 6: coverage check (7 runs)

| Case | Inputs | Pass |
|---|---|---|
| C1, C2 | Photo B, six items with one item that several people wear, fast fill off, two runs. The line for that item is singular in C1 and plural in C2. | In each run at least 5 of 6 items lose 80% or more of their detected area. The item that several people wear, measured with `phrase:8`, has 10% or less of its area left. Outside the edit areas: 0.5% or less. |
| C3, C4 | Photo C, six items with one item that has several instances, fast fill off, two runs. The line for that item is singular in C3 and plural in C4. | The same rules, for the item that has several instances. |
| C5, C6 | Photo C, fast fill on, a list with one worn item and two free-standing items | The worn item is not in the fill targets. The free-standing items are removed. |
| C7 | Photo C, fast fill on, free-standing items only, with the check outputs | Outside `CHECK fill area`, 0 changed pixels between `CHECK working image` and `CHECK fill pasted`. The record also gives the number for `CHECK fill raw`. |

Each record has the run's duration. The 60-second rule (SC-009) is judged on S3.

## Part 7: anatomy check (4 runs, one upload)

Upload once: photo A with a painted area where the new part goes.

Both boxes are empty in A1 to A4.

| Case | Inputs | Pass |
|---|---|---|
| A1 | Photo A, reference R, automatic area | A description of 30 words or more is shown. The caption names the body part. Outside the edit areas: 0.5% or less. |
| A2 | Photo B, reference R, automatic area | The same |
| A3 | Painted photo A, reference R, painted area on | The same, and the overlap between `CHECK edit area` and `CHECK painted area` is 0.95 or more. |
| A4 | Photo B (not painted), painted area on | The file name has NOT_EDITED. 0 changed pixels. The status has the line `Anatomy did not run: nothing is painted on the photo.` |

For A1 to A3, save a crop of the edited boundary at twice its size. The caller views the crops for a halo (FR-019). The crops stay outside the repository for the owner. SC-006 is 3 of 3 for A1 to A3, and the A4 rule applies as in the table.

## Part 8: decision

Send the records' totals, the probe results and the boundary crops to the separate architect. The architect accepts, or orders one tuning round inside the limits in research D10. A new build runs Part 5 again, in a new window that the owner names.

## Part 9: save and owner check

1. With the owner's approval, save the checked build under the new name (contracts/tools.md, save).
2. Expected: one more workflow on the server, the v1 fingerprint `5cee0afa…` unchanged, the server copy's fingerprint equal to the checked build's.
3. The owner refreshes the ComfyUI page, opens `Edit/Image Edit/Ideogram 4.6 - Auto Remove-Replace v2`, and confirms that it loads, that no nodes overlap and that every node is in a group (SC-010).
