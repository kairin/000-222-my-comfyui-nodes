# Research: Auto Remove-Replace v2

**Date**: 2026-12-13

**Inputs**: [spec.md](spec.md), [adversarial-review.md](adversarial-review.md), the ComfyUI source at tag v0.48.2 (the server's version), the server's node catalogue as recorded on 2026-12-13, the five Ideogram workflow files and the v1 workflow file.

Marks: **[S]** read in ComfyUI source at v0.48.2. **[K]** read in the node catalogue. **[F]** read in the workflow files. **[P]** needs a probe run on the server; the decision has a fallback.

No server run was made for this research.

## D1. Corrective direction

- **Decision**: Correct v1 as a new copy, with two ideas from the archived Masked Removal workflow: a painted mask and a visible verdict.
- **Rationale**: It is the smallest design that meets R1 to R11. It keeps the Ideogram 4.6 chain (R5) and the two lists (R1).
- **Alternatives considered**: A rebuild on the archived workflow. Rejected: another edit model, one request instead of lists, 309 nodes with untraced wiring. See the review.

## D2. Edit route (FR-006, FR-007)

- **Decision**: A switch, `Use fast fill for background clutter`, off as loaded. Two planner prompts, one for each switch state. With the switch off, the graph also joins any fill targets into the edit targets, so that an item is not lost if the planner ignores the prompt. With the switch on, the fill targets are used as given.
- **Rationale**: The route in v1 was an unseeded model judgement. A prompt rule alone did not hold in v1 (a position rule failed until a worked example was added). The graph must enforce the default; the prompt only informs it.
- **Alternatives considered**: Remove the fast fill and its package. Not chosen: the owner asked for an efficient route, and the fill ran in 12 seconds. A route for each item chosen by the model. Not chosen: this is the judgement that failed.

## D3. Fill result is pasted back through its mask (FR-008)

- **Decision**: `ImageCompositeMasked` (built-in) with the working image as destination, the fill output as source, position 0, 0 and the grown fill mask.
- **Rationale**: [S] The node clones the destination and computes `mask * source + (1 - mask) * destination`. Where the mask is 0, the destination pixel is returned exactly. This closes finding 3 of the review, and the probe in D12 shows whether the fill was the cause of the 13.8%.
- **Alternatives considered**: Trust the fill node's output. Rejected: [S] it returns the model's whole image.

## D4. A box with spaces only, and stray commas (FR-005)

- **Decision**: Test each target string with `RegexMatch` (built-in) and the pattern `[^\s,]`. True means that the string has content.
- **Rationale**: [S] `StringCompare` does not trim, so `" "` is not `""`. One regular expression covers spaces, new lines and the stray comma that a join of two strings can leave. [S] The detector's text parser drops empty parts, so a stray comma does no harm there.
- **Alternatives considered**: `StringTrim` and then `StringCompare`. Two nodes, and a stray comma still counts as content.

## D5. Items with several instances (FR-004)

- **Decision**: The planner writes `phrase:N` for every item with more than one visible instance, with N from 2 to 8, whether the owner's line is singular or plural. If the owner's line narrows the item, the phrase describes only that instance (clarification 3).
- **Rationale**: [S] The detector's text parser reads `phrase:N` as the most instances for that phrase. The default is 1. v1 never wrote `:N`.
- **Alternatives considered**: A separate detector for each item. Rejected for size.

## D6. Did the detector find anything (FR-010, FR-013)

- **Decision**: For each group of targets, pass the detector's box output through a lazy `ComfySwitchNode` on "the string has content", then to `PreviewAny` (built-in), and test the preview text with `StringContains` for `score`. The other side of the switch is a `PrimitiveBoundingBox` constant, which has no `score` key.
- **Rationale**: [S] The detector returns one list of boxes for each image. Each box is a dictionary with `x`, `y`, `width`, `height` and `score`. With nothing found, the list is empty. [S] `PreviewAny` returns `json.dumps` of the value, so the text has `score` only when a box exists. The preview also shows the owner each box and its score. [K] No built-in node turns a mask into a number or a truth value directly.
- **Order matters**: `PreviewAny` is an output node, and ComfyUI runs every output node. A preview connected directly to the detector would run the detector for an empty string. The preview must be after the lazy switch [S: the switch's two inputs are lazy]. The same rule applies to every preview in v2: the raw answer, the description and the mask overlays are all after a lazy switch.
- **Alternatives considered**: The test in D8 on the detector's mask. Not chosen for the main path because it needs a probe. A change to an own node to raise an error. Excluded: see D13.
- **Limit**: With joined targets, the graph knows that a group found nothing. It does not know which one phrase of several found nothing. The status line names the group's targets, also when another group found its targets (D7). The planner's notes name the items it did not see.

## D7. NOT_EDITED state (FR-010, FR-011, FR-012)

- **Decision**: `edited` is true when a lane is active: the fill lane, the edit lane or an anatomy lane (data-model.md, section 3). A switch on `edited` selects the `SaveImage` file prefix: `Ideogram 4.6/Auto Edit` or `Ideogram 4.6/AutoEdit_NOT_EDITED`. A second switch selects the status text. The planner's raw answer has its own `PreviewAny`. The tests run in this order: was anything asked; then is a lane active (yes gives EDITED); then is the plan usable. A painted anatomy area needs no target from the plan, so the lane test comes before the plan test. The third NOT_EDITED reason has the exact text `NOT_EDITED: no target was found.` The status has one line for each lane that had target text and found no box.
- **Rationale**: [K] `filename_prefix` is a text input and can take a link. One saved file for each run keeps the owner's habit; the name carries the state. [K] `ComfyOrNode` and `ComfyAndNode` are built-in.
- **Alternatives considered**: Stop the run with an error. [K] No built-in node stops a run on a condition. Save nothing. Rejected: the owner then has no record of the run.

## D8. Is the painted area empty [P]

- **Decision**: Resize the painted mask to 1 by 1 with the `area` method (`ResizeImageMaskNode`, built-in) and connect it to `ComfyNotNode` (built-in). The output is true when the mask is empty.
- **Rationale**: [S] `ComfyNotNode` returns `not value` and accepts any type. A tensor with one element has a truth value. [K] The resize node has the `area` method, which averages. [S] `LoadImage` returns a 64 by 64 mask of zeros when the image has no painted area.
- **Probe**: Probe 1 in [quickstart.md](quickstart.md). It uses no model and runs on the local test installation.
- **Fallback**: If the probe fails, the graph does not test the painted area. The usage note then says that an unpainted photo with the painted-area switch on gives an unchanged result with the normal name, and the matching edge case in the spec is recorded as not met.
- **Alternatives considered**: [K] No built-in node gives a bounding box or a number from a mask.

## D9. Anatomy area (FR-016, FR-017)

- **Decision**: A new planner key, `anatomy_target`, with its own detector and a grow of 48 pixels. A switch, `Use painted area for anatomy`, takes the mask that the owner paints on the photo, resized to the working size with `ResizeImageMaskNode` in `match size` mode. The anatomy area is joined to the edit area with `MaskComposite`.
- **Rationale**: In v1 the anatomy noun was one of the edit targets and had the same 24-pixel grow. A separate key gives it its own size and its own found test. [S] `LoadImage` gives the painted area as a mask. The painted area is the only exact way to say where new anatomy is drawn.
- **Alternatives considered**: A region from a body-pose estimate. [K] The four pose-region nodes on the server belong to a third-party package, and the owner's placement nodes cover the hip region only. Excluded.
- **Limit**: The automatic area is still a fixed grow around a detected part. The owner uses the painted area when the new part is larger or elsewhere.

## D10. Paste-back and the halo (FR-018, FR-019)

- **Decision**: Keep the v1 chain (crop by mask, edit, restore step, paste back). Reduce the blend blur from 12 to 8 pixels. Tune the two grows and the blur in the verification phase inside these limits: edit grow 16 to 32, anatomy grow 32 to 64, blur 4 to 12.
- **Rationale**: [S] The paste-back blends by the mask. The halo in v1 came from an area that was too small for the new part; the blur then cut the part with a soft edge. D9 corrects the size.
- **Alternatives considered**: Paste the whole crop back. Rejected: the crop is resized twice, so every pixel in the box would change a little, which breaks FR-018.

## D11. Parity with the Ideogram 4.6 edit workflows (FR-009)

[F] Values read from the files. Model folders are left out.

| Setting | Edit 4.6 | Edit 4.6 Spark | v1 and v2 |
|---|---|---|---|
| Model | Ideogram 4.6 bf16 | same | same |
| Text encoder | Qwen3-VL 8B int8, type `ideogram4` | remote encoder, profile `ideogram46` | as Edit 4.6 |
| VAE | FLUX.2 | same | same |
| Guider | `BasicGuider` | same | same |
| Scheduler | `Ideogram4Scheduler` 12 steps, 1.25, 2.25, 0.25 | same | same |
| Sampler | `euler` | same | same |
| Noise | random for each run | same | same |
| References | `ReferenceMultiLatent`, keep resolution | same | same |
| Size rule | stretch to a multiple of 32, lanczos | same | same |
| Restore step | `Ideogram46Snapback` 15, 8, 60, shade match on | same | same, with the crop mask |
| Caption | `Ideogram46MagicPrompt` | remote encoder | the llama.cpp planner (R6) |
| Area limit | none: whole image | none | crop by mask and paste back |

- **Decision**: v2 keeps every sampling value. Two differences are intended: the planner writes the caption (R6), and the edit runs on a crop because Ideogram 4.6 has no mask input.
- The two text-to-image 4.6 workflows use the same model, scheduler and sampler. The Ideogram 4 workflow uses two models, another guider and 48 steps, and is not a reference for v2.

## D12. Third-party nodes (FR-024)

[K] Counts include the nodes inside subgraphs. v1 and v2 have four third-party instances of four types, and three own instances of two types: `LlamaCppChat` two times, and `SparkCivitaiExport` one time inside the subgraph `Civitai · Format saved PNG`. The review counted two own instances because it did not count inside the subgraph. v2 adds no third-party node.

| Third-party node | Built-in replacement | Finding |
|---|---|---|
| Mask blur (`GrowMaskWithBlur`) | `GrowMask` and `ImageBlur` | Possible. `ImageBlur` accepts a mask. Not done in v2; it needs its own check. |
| Crop by mask (`ImageCropByMaskAndResize`) | none | Built-in crops need a box, and no built-in node makes a box from a mask. |
| Paste back (`ImageUncropByMask`) | none | `ImageCompositeMasked` needs whole-number positions, and no built-in node reads them from a box. |
| Fast fill (`AILab_LamaRemover`) | none | No built-in fill model node. |

- **Decision**: No swap in v2. The table is the capability record that the owner asked for. A replacement of the crop and paste pair needs an own node, which is a separate feature.

## D13. No change to an own node

- **Decision**: v2 changes no own node. The llama.cpp chat node keeps its request as it is.
- **Rationale**: A changed node must be installed in the server's `custom_nodes` folder and the server restarted (constitution VII). Agents have no shell on the server. D6 and D7 make an unusable answer visible without a node change.
- **Alternatives considered**: Add a JSON schema constraint and a seed to the chat node. Deferred. It becomes a separate feature if the planner check gives fewer than 19 usable plans of 20.

## D14. Where the sources live (FR-022)

- **Decision**:
  - `scripts/auto_remove_replace/`: the generator, the graph description, the prompts, the run tool and the measurement tool.
  - `docs/auto-remove-replace.json` and `docs/auto-remove-replace.md`: the example workflow and its guide, as for the other example workflows.
  - `tests/test_auto_remove_replace.py`: checks that need no server.
  - `specs/008-auto-remove-replace/v1-baseline/`: the four v1 source files as evidence.
- **Rationale**: `AGENTS.md` names no folder for workflow generators. Example workflows are already in `docs/` as a JSON file with a guide, scripts are in `scripts/`, and feature evidence is in the feature folder (006 and 007 have `fixtures/`). The quality gate formats Python under `scripts/`, so the v1 files cannot be kept there unchanged.
- **Alternatives considered**: Keep everything in the feature folder. Rejected: the generator is a tool that later features will use again.

## D15. Public-repository safety (FR-023, constitution V)

- **Decision**: The generator reads machine values from a **profile**. The repository holds a public profile with general model names. The server copy is built with a local profile in an ignored folder. The profile holds the model files, the planner model name and the default input images. The server address comes from `COMFYUI_URL`. The repository holds a reduced catalogue with only the node types that v2 uses and without option lists.
- **Rationale**: The full catalogue lists the owner's model files and input images. The v1 workflow holds model folder names. `node_library/README.md` says that local paths are generalized in this repository.
- **v1 baseline**: In the kept copy of the v1 file `spec.py`, six values change: the two default image names become `photo.png` and `reference.png`, and the four model values lose their folders. Nothing else changes. The baseline's README records the original and the committed fingerprints.
- **Leak test**: The leak test fails on: an IPv4 address; a home path; an image name of the local profile; any local-profile value that holds a folder. A model file name without a folder and the planner model name can be the same in both profiles.
- **Alternatives considered**: Commit the server copy as it is. Rejected by the rule above.

## D16. A build that repeats (SC-008)

- **Decision**: The workflow id is one fixed version-4 UUID, made once and kept in the graph description. Node ids, link ids and positions come from the declaration order. The build reads only repository files and the profile.
- **Rationale**: v1 had an id set by hand in a pattern. A new random id for each build would make two builds differ.

## D17. Checks without a server

- **Decision**: `unittest` tests for: two builds are identical; link integrity; every widget value fits the reduced catalogue; no node pair overlaps by more than 30%; every node is in a group; third-party instances are 4 and own instances are 3, counted with the nodes inside subgraphs; every node added to v1 has the kind `builtin` or `frontend`; the prompts hold the contract keys; the leak test of D15; the refusal to queue on a busy server and the refusal to save over an existing name, with a fake HTTP layer and no socket.
- **Rationale**: The quality gate runs with no server. These checks cover review finding 7 and FR-022 to FR-024.

## D18. Runs on the owner's server (FR-026)

- **Decision**: One run tool. It refuses to start when the queue holds a job that it did not submit, runs one job at a time, and writes results outside the repository. Without a `--live` flag it accepts only a loopback address. All live runs use one time window that the owner names (clarification 5). Probes count as runs. The owner approves the four check uploads by name together with the time window. The save of v2 is a separate approval. A tuning round needs a new window that the owner names. Check runs set the two file prefixes to `Ideogram 4.6/AutoEdit_check` and `Ideogram 4.6/AutoEdit_check_NOT_EDITED` with `run.py --set`. The prefix constants have the node titles `Prefix: edited` and `Prefix: not edited`. The check files and the three test images stay in the output folder. Nothing is deleted.
- **Rationale**: `AGENTS.md` says that agents do not queue workflows without approval. The server has one graphics card, and the owner may be using it.

## D19. How "changed" and "found" are measured

- **Decision**:
  - A pixel is changed when any channel differs by more than 10 of 255 between the input at the working size and the result.
  - "Outside the edit area" means outside the union of the run's masks grown by 16 pixels.
  - An item's detected area is the number of mask pixels above one half that the detector gives for the item's phrase; it is measured in the same job by a measurement slot, on the working image and on the result; no extra job is queued.
  - Masks and step images come from the check outputs of contracts/tools.md, which are only in the API-format prompt of the checks.
  - An item with several instances is measured with `phrase:8` and passes at 10% or less of its area left.
  - The caller (the main agent session) views the test images, the S1 and G1 results and the boundary crops, and records what it saw.
  - Overlap is intersection over union.
- **Rationale**: The review's numbers used a 16-pixel grow. Fixed definitions make the checks repeatable by a small-model worker.

## D20. Fill guard (FR-030, FR-031)

- **Decision**: When the fill lane is active, one more detector pass with the text `person:8, animal:8`. Its mask is grown by 16 pixels and subtracted from the fill area with `MaskComposite` (built-in, operation `subtract`). The fill and its paste-back use the reduced area. To report a cut, the overlap of the fill area and the guard area (`MaskComposite`, operation `and`) goes through the empty test of D8.
- **Rationale**: The owner chose a guard that does not depend on the planner (clarification 2). [K] `MaskComposite` has `subtract` and `and`. With D3, a pixel that is not in the fill area cannot change in the fill step, so a guarded person cannot be painted.
- **Check**: The run tool sets the fill target text to a worn item directly, without the planner. This repeats the v1 defect on purpose. Pass: 0 changed pixels in the guard area in the fill step, 3 of 3 runs (SC-011).
- **Fallback** [P]: If probe 1 fails, the cut cannot be detected. The status then says, whenever the fill is on, that the fill is kept off people and animals. FR-031 is then recorded as not met. FR-030 does not depend on the probe.
- **Alternatives considered**: The planner rule alone. Rejected by the owner. A guard for each item. Not possible with joined targets.

## D21. Test images (FR-025)

- **Decision**: Three images are generated on the owner's server: photo B (several people who each wear sunglasses, with free-standing objects), photo C (one person, one worn item, one item with several instances, free-standing objects) and reference R (a harmless body part on a plain background). The prompts are in `prompts/test_images.json`. They are made with the model chain and settings of the owner's Ideogram 4.6 text-to-image workflow, without its prompt-expansion step, at 1024 by 1024.
- **Rationale**: The owner chose generated images (clarification 4). No image in the input folder is viewed. The contents are known, so the item counts in the checks are known.
- **Limit**: The checks then cover the review photo and generated photos only. The owner's other photos are covered by the owner's own use. The generated photos are smaller than the working size. The working copy enlarges them, as v1 does for every small photo.
- **Alternatives considered**: The owner names files. Agents choose from the input folder. Both rejected by the owner.

## D22. Local test installation (FR-026)

- **Decision**: Checks that need no model run on the local test installation: probe 1 (two graphs), probe 2c with a stand-in for the detector, and a load of the built file in its page. The probe graphs come from `build.py --probe`. The installation has the server's ComfyUI and frontend versions, no models and no account, and listens on a loopback address.
- **Rationale**: `CONTRIBUTING.md` says to test changes in a separate ComfyUI installation. The owner chose this split (clarification 5). It shortens the live window.
- **Limit**: The six node types that are not built-in can be missing there (the four third-party types, `LlamaCppChat` and `SparkCivitaiExport`), so the full graph cannot run locally. The page check passes when every missing type is one of the six. The page load shows that the file opens; it does not replace the owner's check on the live page (SC-010).

## D23. Result size (FR-028, FR-029)

- **Decision**: Keep the v1 working copy and its megapixel setting, 2.0 as loaded. The status line adds the photo's size and the result's size when the photo is larger. `GetImageSize` gives the two sizes, `ComfyMathExpression` compares the widths, and `PreviewAny` turns the numbers into text.
- **Rationale**: The owner chose the working size (clarification 1). v1 saved a 5016 by 5016 photo as 1448 by 1448 without a message. [K] The three nodes are built-in.
- **Alternatives considered**: Paste each edit back into the original photo. Not chosen by the owner.

## Open items

| Item | Resolved by |
|---|---|
| Does the 1 by 1 test work (D8) | Probe 1 |
| Does the box preview text hold `score` as read in source (D6) | Probe 2 |
| Crop node behaviour with an empty mask | Not reached in v2: the lazy switch skips the edit stage. Probe 3 confirms the skip. |
| Can execution messages prove that a step was skipped | Probe 3. The run tool records the node ids in the server's `executing` messages. If the messages do not give this, the fill check in SC-001 rests on the graph test (with the switch off, the fill string is a constant empty string) and on the status line. |
| Time window | The owner, before phase B |
