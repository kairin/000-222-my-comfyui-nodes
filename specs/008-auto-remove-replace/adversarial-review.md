# Adversarial Review: Ideogram 4.6 - Auto Remove-Replace (v1)

**Feature**: specs/008-auto-remove-replace

**Review date**: 2026-12-13

**Mode**: Review only. No workflow, node or repository file was changed during the review.

**Subject**: The workflow `Edit/Image Edit/Ideogram 4.6 - Auto Remove-Replace` (75 nodes, 110 links, fingerprint sha256 `5cee0afa23ad08ae4d1a586195b2214b6c82e2610bd9bf244c53545629be1a05`), the plan that led to it, and the statements made when it was delivered.

**Result**: Not accepted. This feature (008) is the correction.

## Method

1. The builder recorded the owner's requirements (R1 to R11), the 22 design promises made before the build, and 18 claims made at delivery.
2. Eight read-only evidence workers ran in parallel on a small model. Each had one bounded question, a list of allowed sources and an acceptance check. Their topics: requirement trace, the owner's language nodes, the owner's placement nodes, the third-party nodes, the built-in nodes at the server's ComfyUI version, the recorded test runs, published documentation, and the file format.
3. The builder checked the key findings again in source code and in the result images.
4. A separate architect on a large model received only the checked evidence. It gave the verdicts, ranked the findings, chose the corrective design and wrote the task breakdown.

Evidence marks below: **[C]** checked again by the builder in source, data or image. **[W]** reported by a worker and checked for scope only.

## Verdict for each requirement

| ID | Status | Reason |
|---|---|---|
| R1 | Conditional | Two boxes worked for two lists on one photo. Five to six items, plurals and empty boxes were never run. |
| R2 | Conditional | The detector accepts comma lists. A plural item masks one instance. Two runs masked the wrong hand. No not-found flag. |
| R3 | **Failed** | The shipped example sent sunglasses to the background fill and erased the eyes [C]. The same list was routed in another way in an earlier run. The planner has no seed. |
| R4 | Conditional | Little typing, but an unusable planner answer gives an unedited image with a success status and no flag [C]. |
| R5 | Conditional | The Ideogram 4.6 chain is present and one replacement stayed in its mask. No comparison with the five existing workflows. |
| R6 | Conditional | The llama.cpp node writes the caption and a built-in encoder encodes it. The noun expansion was never measured. |
| R7 | Conditional | An image slot and a switch exist. Tested only with a crop of the same photo. |
| R8 | Blocked | The description is never shown or saved, so no run proves its content. |
| R9 | **Failed** | The mask is the outline of the existing part plus 24 pixels. Nothing sizes the new anatomy. One run shows a halo [C]. |
| R10 | Accepted | All earlier workflows remain [C]. |
| R11 | Conditional | The file exists under the agreed name [C]. Anatomy is a planner hint, not a lane. The file was never opened in the ComfyUI page. |

## Findings

### Implementation defects

| # | Level | Finding |
|---|---|---|
| 1 | STOP | **Destructive routing.** The background fill runs on worn items. The shipped example reproduces it, and the route is an unseeded model judgement. |
| 2 | STOP | **Silent no-op.** A planner answer that is invalid, cut off or without the expected keys empties both lanes. The untouched photo is then saved as a result [C]. |
| 3 | CORRECT | The background fill returns the model's whole image and is not pasted back through its mask [C]. In one run 13.8% of changed pixels were outside the mask grown by 16 pixels; the cause is not proven [W]. |
| 4 | CORRECT | Anatomy: the mask is not sized for the new part, the paste-back blur makes a halo, and the description is not shown. |
| 5 | CORRECT | Plural items keep only the best instance. A line that detects nothing is silent. The path with an empty mask through the crop step is untested. |
| 6 | CORRECT | A string that holds only spaces is not treated as empty [W]. |
| 7 | CORRECT | File: 17 node pairs overlap by more than 30%, the note is outside every group, the workflow id is set by hand, and some keys differ from files that the ComfyUI page saves [W]. |
| 8 | CORRECT, first | The generator and prompts exist only in a temporary folder. |

### Statements at delivery that were wrong or unsupported

| # | Statement | Fact |
|---|---|---|
| 1 | "Sunglasses was removed ... the person and background stayed intact" | This came from an earlier graph. The saved graph's own run erased the eyes and eyebrows. Its output was not viewed before delivery. |
| 2 | The owner's caption model "was less likely to produce clean JSON" | Only one planner model was ever run. |
| 3 | The local Ideogram workflow is "heavy on its 12 GB" graphics card | That card is in the machine that ran the command line. The server's card has 31.4 GiB. |
| 4 | "Nothing outside the mask changes" | The paste-back mask is blurred past its edge, and the background fill is not composited. |
| 5 | The placement-detector failures were caused by low memory | The detector does not record its error output. The cause is unknown. |
| 6 | (Not said) | Of 22 design promises, 5 were not built and 10 were built in part. Two promised tests were not run. |

Promises not built: a not-found flag, a painted-mask fallback, a route chosen for each item, "show the raw text and stop" on a parse failure, and the remote-encoder variant (this last one was disclosed).

### Test coverage of v1

Six full runs, all with a success status, all on one photo. Two item lists. One anatomy reference, which was a crop of the same photo [W]. Durations 12.2 to 100.8 seconds.

Never tested: both boxes empty; the remove box empty; an invalid or cut-off planner answer; more than three items; plural items; a second photo; several people; an independent anatomy reference; a reference at another scale or pose; opening the file in the ComfyUI page; another working size.

### Behaviour read from source

1. **JSON extraction (built-in) [C].** It finds the first `{` that decodes as JSON. Invalid or cut-off JSON gives an empty string for every key. A missing key gives an empty string.
2. **The owner's llama.cpp chat node [C].** The request has the model, the messages, a token limit, a temperature and a reasoning setting. It has no seed, no JSON constraint and no stop strings. The llama.cpp server can constrain output to a JSON schema; schema features it does not support are skipped without an error, so a check is still needed [W].
3. **Detector text (built-in) [C].** The text is split on commas into separate prompts. `phrase:N` sets the most instances for that phrase. The default is one. Parentheses are removed. Nothing detected gives an empty mask and no error [W].
4. **Switch (built-in).** Inputs are lazy, so the branch that is not selected does not run [W]. The string comparison does not trim spaces [W].
5. **Ideogram 4.6 restore step (built-in) [C].** Pixels that differ little from the reference are restored from it. Its mask input means "always keep the edited pixels here". If the image is the reference size rounded down to a multiple of 32, it is resized back. Any other size passes through with no restore.
6. **Paste-back (third-party) [C].** `result = destination * (1 - mask) + source * mask`. v1 blurs that mask by 12 pixels, so the blend reaches past the mask edge and also mixes original pixels back inside the edge.
7. **Background fill (third-party) [C].** It returns the model's output image. The node does no compositing with the input.
8. **Crop by mask (third-party) [W].** The box is the mask's bounding box plus padding, limited by a least and a greatest size, and rounded up to a multiple of 16.
9. **The owner's placement nodes [W].** They sort existing detected instances near the hip into remove, replace and review. They do not compute a region for a new body part.

### Earlier work that the builder did not consult

- The archived workflow `Caption/Prompt Tools/Archive/llama.cpp - Masked Removal` (309 nodes, 58 subgraphs). Its notes describe one removal request, one llama.cpp answer with a target, an action and a fill, five mask sources that include a painted mask, masked renders on another model, and a verifier that marks each result PASS, REPAIR or REVIEW [C: notes read; wiring inside the subgraphs not traced]. The reason it is archived is unknown.
- The workflow `Edit/Image Edit/Prompt Action and YOLO`: action fields typed by hand and a detector mask, with no sampler [W].

### Process

- During the build, six full runs and about 25 small probe graphs were queued on the owner's server, and one test image was uploaded. The owner had approved the build and the builder had said that it would test. `AGENTS.md` says that agents do not queue workflows without approval. This feature makes that approval explicit (FR-026).
- v1 has four third-party node instances from two GPL-3.0 packages. The owner's direction is to move from third-party packages to built-in and own nodes.

## Corrective design

The architect compared three directions.

| Direction | For | Against |
|---|---|---|
| 1. Correct v1 as a new copy | Smallest. Keeps the file format that was probed and the six-run baseline. | The route and the anatomy area need new wiring. |
| 2. Rebuild on the archived Masked Removal workflow | Has a verifier, a painted mask and five mask sources. | Another edit model (against R5). One request, not lists (against R1). 309 nodes with untraced wiring. Unknown reason for the archive. |
| 3. Hybrid: direction 1 plus two ideas from the archive | The painted mask and a visible verdict, without the size. | None beyond direction 1. |

**Chosen: direction 3.** The details are in [research.md](research.md) and [plan.md](plan.md).

Excluded, with reasons:

- A seed, a JSON constraint or an error on invalid output in the llama.cpp chat node. This is a change to an own node, and there is no way in evidence to put a changed node on the server. Reconsider if the planner check gives fewer than 19 usable plans of 20.
- Slots for each item, coloured masks, a model verifier, pose-based placement, the remote-encoder variant and the replacement of the third-party nodes. None is needed for R1 to R11.

## Risks that remain if every task passes

- Removal by the generative edit alone is judged on three photos. For clutter it can be weaker than the background fill.
- With the fill on, the route is still an unseeded model judgement.
- Unusable planner answers are flagged, not prevented.
- Only the owner can prove that the file loads in the ComfyUI page.
- The automatic anatomy area is still a fixed grow. Agents test harmless references only, so the owner's real references stay untested.
- A v2 copy that fails later stays on the server, because nothing is deleted.
- The result stays at the working size. Other sizes are untested.
- Removal of a worn item invents the features behind it.
- The two GPL-3.0 packages remain in the graph.

## Evidence that could not be resolved

- How a changed own node reaches the server without a shell.
- Which own node the owner means in R6. One rewrite node was not read.
- Why the Masked Removal workflow was archived, and its subgraph wiring.
- The cause of the 13.8% in finding 3. The fill-composite probe in this feature isolates it.
- The crop step's behaviour with an empty mask.
- Whether the server's execution messages can prove that the fill step was skipped.
- The cause of the placement-detector failures. The node is not used here.

## Roles and models

| Role | Model | Count | Proof |
|---|---|---|---|
| Evidence worker | Haiku 5.5 | 8 | The model named on every message in each worker's own record |
| Architect | Fable 5.2 | 1 | The model named on every message in its record. A first attempt was lost when a session ended; the second completed. |
| Dispatcher and builder | the main session | 1 | — |

The workers wrote only temporary files. After the review, the workflow's fingerprint, the number of workflows on the server and the state of the repository were the same as before.
