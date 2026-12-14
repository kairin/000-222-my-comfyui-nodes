# Feature Specification: Auto Remove-Replace v2

**Feature Branch**: `20261213-193306-auto-remove-replace`

**Created**: 2026-12-13

**Status**: Draft

**Input**: User description: "Auto Remove-Replace v2: a corrected copy of the ComfyUI workflow "Edit/Image Edit/Ideogram 4.6 - Auto Remove-Replace". The owner types a short list of items to remove and a short list of items to replace, optionally points to an anatomy reference image, and the workflow finds the items in the photo, decides how to edit each one, and performs the edit with little typing. An adversarial review of v1 did not accept it. Two stop-level defects: the shipped default example erased a person's eyes because a worn item was sent to the fill-in route, and an unusable planner answer saved the untouched photo as a successful result with no warning. Two requirements failed: the choice of edit route, and the anatomy mask, which was only the outline of the existing part. v2 must send every item to the generative edit by default, with the fill-in route as an opt-in for free-standing background clutter only; mark every run that edits nothing as NOT_EDITED and show why; show the planner's raw answer and the anatomy description; handle plural items; give anatomy its own target area with a painted-area option; keep the v1 file and every other workflow untouched; keep the generator, prompts and measured results in this repository; and be verified on three photos with numeric acceptance checks before it is saved to the server under a new name."

## Background

The owner asked for one photo-editing workflow with these needs. The words are the owner's.

| ID | Owner requirement | Review verdict on v1 |
|---|---|---|
| R1 | "simply indicate a list of items under category of remove or replace" | Conditional |
| R2 | "the workflow automatically use my list identify the items in the photo" | Conditional |
| R3 | "determine how best it should carryout the removal or replace" | Failed |
| R4 | "i really do not want to type so much. i just want to point and let the workflow solve the rest" | Conditional |
| R5 | Based on the existing Ideogram 4.6 workflows | Conditional |
| R6 | "employing the llama cpp node that does all the text encoding and the expanding text to more proper nouns" | Conditional |
| R7 | Anatomy: "i want easy point to a reference" | Conditional |
| R8 | "the llama cpp describes and explains what is the anatomy required" | Blocked |
| R9 | "mask should be the area where the anatomy is drawn over" | Failed |
| R10 | "use the other workflows as reference but don't delete anything" | Accepted |
| R11 | One workflow with remove, replace and anatomy lanes, saved under the agreed name | Conditional |

The first version (v1) was built and saved on the owner's ComfyUI server. A review with a separate architect did not accept it. This feature corrects it as a new copy (v2). The review record is in [adversarial-review.md](adversarial-review.md).

## Clarifications

### Session 2026-12-13

- Q: Should the v2 result keep the photo's original size, or stay at the reduced working size as in v1? → A: The working size, as in v1. The megapixel setting stays, and the status line states both sizes when the result is smaller than the photo.
- Q: With the fast fill on, should the workflow also detect people and animals and keep the fill off them, whatever the planner answers? → A: Yes. The workflow removes the area of detected people and animals from the fill area. A fill target that is left unchanged for this reason is reported in the status line.
- Q: When several people wear or hold a listed item, which ones are edited? → A: All visible instances, up to eight. The owner narrows it with a few words on the line; narrowing is best effort.
- Q: Where do the two extra test photos and the anatomy reference come from? → A: They are generated for the checks with the owner's existing Ideogram 4.6 text-to-image workflow. No image in the owner's input folder is viewed to choose them.
- Q: How are the check runs on the live server handled? → A: In one time window that the owner names. Agents run every part in sequence and stop if a job that is not theirs appears on the queue. Checks that need no model run on the local test installation first.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Remove and replace from two short lists without damage (Priority: P1)

The owner loads a photo, types the items to remove in one box and the items to replace in a second box, and runs the workflow. The workflow finds each item, edits it, and leaves the rest of the photo as it was. An item that a person wears or holds is edited so that the person stays intact.

**Why this priority**: This is the reason the workflow exists. In v1 the shipped example erased a person's eyes. The owner cannot use the workflow until the default run is safe.

**Independent Test**: Run the workflow with the inputs it ships with on the review photo (a person who wears sunglasses beside a pool). The sunglasses are gone, the person has eyes, the pool is replaced, and the rest of the photo is unchanged.

**Acceptance Scenarios**:

1. **Given** the shipped example inputs, **When** the owner runs the workflow three times, **Then** the person's eyes are present in all three results and the worn item is removed in at least two.
2. **Given** a list of six items that includes one item with several instances, **When** the owner runs the workflow on a photo not used before, **Then** at least five of the six items are edited and every instance of that item is included.
3. **Given** an empty remove box and one line in the replace box, **When** the owner runs the workflow, **Then** the replacement is made and the run reports success.
4. **Given** any successful run, **When** the result is compared with the input, **Then** no more than 0.5% of the changed pixels are outside the edit areas and their blend margin.
5. **Given** a photo in which several people wear a listed item, **When** the owner runs the workflow, **Then** the item is edited on every one of them, up to eight.

---

### User Story 2 - A run that edits nothing is never mistaken for a result (Priority: P1)

When the workflow cannot edit anything, the owner sees that at once. The saved file carries a NOT_EDITED mark, a status line gives the reason, and the planner's raw answer is on screen.

**Why this priority**: In v1 an unusable planner answer produced the untouched photo with a success status. The owner could not tell a failure from a finished edit. This is a stop-level defect.

**Independent Test**: Run with both boxes empty, then with the planner's answer length limited so that the answer is cut off. Both runs save a file marked NOT_EDITED with no changed pixels, and both show the reason.

**Acceptance Scenarios**:

1. **Given** both boxes are empty, **When** the owner runs the workflow, **Then** the saved file name contains NOT_EDITED and a status line says that there was nothing to edit.
2. **Given** the planner's answer is cut off or is not usable, **When** the run finishes, **Then** the saved file name contains NOT_EDITED, the raw answer is shown, and no file is saved under the normal result name.
3. **Given** an item that is not in the photo, **When** the run finishes, **Then** the item is named in the notes shown to the owner and nothing else in the photo changes because of it.
4. **Given** any run, **When** it finishes, **Then** the planner's raw answer is visible.

---

### User Story 3 - Anatomy from a reference image (Priority: P2)

The owner switches the anatomy lane on and points to a reference image. The workflow describes the anatomy that the reference shows, shows that description, and draws the anatomy in its own area of the photo. If the automatic area is wrong, the owner paints the area on the photo and the workflow uses that area.

**Why this priority**: The owner asked for this lane directly. In v1 the area was only the outline of the part already in the photo, and the description was never shown.

**Independent Test**: Run with the anatomy lane on and a reference image that is not taken from the photo. The description appears, the part is drawn in the anatomy area, and the rest of the photo is unchanged. Repeat with a painted area and confirm that the edit stays inside it.

**Acceptance Scenarios**:

1. **Given** the anatomy lane is on with an independent reference, **When** the run finishes, **Then** a description of at least 30 words is shown and the edit caption names the body part.
2. **Given** the owner painted an area and chose the painted-area option, **When** the run finishes, **Then** the edit area matches the painted area with an overlap of at least 0.95.
3. **Given** an anatomy run, **When** the boundary of the edited part is viewed at twice its size, **Then** no blurred halo is visible.
4. **Given** the anatomy lane is off, **When** the owner runs the workflow, **Then** the reference image has no effect on the result.

---

### User Story 4 - Optional fast fill for background clutter (Priority: P2)

For free-standing clutter such as a ladder or a towel on a chair, the owner can switch on a fast fill. The switch is off when the workflow is loaded. When it is on, the fill is used only for objects that no person or animal wears, holds or touches.

**Why this priority**: The fast fill is useful for clutter and is the efficient route the owner asked for. It caused the damage in v1, so it must be an explicit choice.

**Independent Test**: With the switch off, confirm that the fill does not run for any item. With the switch on and a list of free-standing objects, confirm that the objects are removed and that no pixel outside the fill area changes.

**Acceptance Scenarios**:

1. **Given** the workflow as loaded, **When** the owner runs it with any list, **Then** the fast fill does not run.
2. **Given** the fill is on and the list has a worn item and a free-standing item, **When** the run finishes, **Then** only the free-standing item went to the fill.
3. **Given** the fill is on, **When** the result of the fill step is compared with its input, **Then** no pixel outside the fill area changed.
4. **Given** the fill is on and a worn item is forced into the fill targets, **When** the run finishes, **Then** no pixel on a detected person changed in the fill step, and the status line says that a fill target was left unchanged.

---

### User Story 5 - The work is kept, repeatable and leaves the old files alone (Priority: P3)

The generator, the planner prompts and the measured results are in this repository. The v2 file on the server is saved under a new name only after the checks pass. The v1 file and every other workflow stay as they are.

**Why this priority**: The v1 sources exist only in a temporary folder, and the owner's rule is that scripted work for ComfyUI ends in this repository. It is P3 because it does not change what the workflow does.

**Independent Test**: Build the workflow twice from the repository sources and compare the files. Count the workflows on the server before and after the save and compare the v1 file with its recorded fingerprint.

**Acceptance Scenarios**:

1. **Given** the repository sources, **When** the workflow is built twice, **Then** the two files are identical.
2. **Given** the checks passed and the owner approved, **When** v2 is saved, **Then** the server has one more workflow than before and the v1 file is unchanged.
3. **Given** a file with the v2 name is already on the server, **When** a save is attempted, **Then** the save stops and nothing is overwritten.

---

### Edge Cases

- A box holds only spaces or empty lines. The workflow treats it as empty.
- The fill is on and every fill target touches a person or an animal. The fill changes nothing, and the status line says so.
- The list names more items than the workflow can find. The items that were not found are named in the notes.
- The photo shows several people and the list names an item that more than one person wears. Every visible instance is edited, up to eight.
- The painted-area option is chosen and nothing is painted. The status line says that the anatomy did not run and gives the reason. If nothing else was edited, the run is marked NOT_EDITED.
- The file of the reference image is not on the server. ComfyUI stops the run before it starts and names the file. This also applies when the anatomy lane is off.
- The reference shows the part at a different scale or pose than the photo. The planner states the mismatch in the notes, and the edit still runs.
- The planner names a target that the detector does not find. Nothing is edited for that target. The owner sees the boxes that were found. If no target of a lane is found, the status line names the lane's targets.
- Another job is on the server's queue when a check run would start. The checks stop. They do not run beside the owner's job.
- The photo is larger than the working size. The result is at the working size, and the status line gives the photo's size and the result's size.
- The photo is smaller than the working size. The working copy is enlarged to the working size, as in v1, and the status line gives no size line.

## Requirements *(mandatory)*

### Functional Requirements

**Inputs and planning**

- **FR-001**: The owner MUST be able to give the edit as two short lists, one of items to remove and one of items to replace, with one item on each line. A replace line gives the item and what replaces it.
- **FR-002**: The workflow MUST find each listed item in the photo without positions, boxes or masks from the owner.
- **FR-003**: The planner MUST turn the short items into specific nouns and MUST write the edit caption. The caption MUST name every replacement and MUST say what shows behind each removed item.
- **FR-004**: When the photo shows more than one instance of a listed item, the workflow MUST include every visible instance, up to eight. This applies whether the line is singular or plural. When the owner's line narrows the item (for example "the man's sunglasses"), the planner MUST describe only that instance. Narrowing is best effort.
- **FR-005**: A box that holds only spaces or empty lines MUST count as empty.

**Edit route**

- **FR-006**: As loaded, the workflow MUST send every listed item to the generative edit. The fast fill MUST be off.
- **FR-007**: When the owner switches the fast fill on, the workflow MUST use it only for objects that no person or animal wears, holds or touches.
- **FR-008**: The result of the fast fill MUST be the same as its input in every pixel outside the fill area.
- **FR-030**: With the fast fill on, the workflow MUST detect people and animals and MUST remove their area from the fill area. The fill MUST NOT change a pixel on a detected person or animal, whatever the planner answers.
- **FR-031**: When the guard in FR-030 removes part of the fill area, the status line MUST say that a fill target touches a person or an animal and was left unchanged there.
- **FR-009**: The generative edit MUST use the same model, sampling settings and restore step as the owner's existing Ideogram 4.6 edit workflows. Each difference MUST be recorded with its reason.

**Failure visibility**

- **FR-010**: When a run has nothing to edit, the saved file name MUST contain NOT_EDITED and a status line MUST give the reason. This covers empty lists, an unusable planner answer and a plan in which no item was found.
- **FR-011**: A run that edits nothing MUST NOT save a file under the normal result name.
- **FR-012**: The planner's raw answer MUST be visible after every run.
- **FR-013**: Items that the planner does not see in the photo MUST be named in the notes shown to the owner. When the detector finds none of a lane's targets, the status line MUST name those targets. The boxes that the detector found MUST be shown for each lane that ran.

**Anatomy**

- **FR-014**: The owner MUST be able to switch the anatomy lane on, choose a reference image and add an optional short note.
- **FR-015**: The description of the reference anatomy MUST be visible after every anatomy run.
- **FR-016**: The anatomy edit area MUST be found separately from the other items and MUST cover the area in which the new anatomy is drawn, not only the outline of the part already in the photo.
- **FR-017**: The owner MUST be able to paint the anatomy area on the photo and have the workflow use that area in place of the automatic one.

**Containment**

- **FR-018**: Outside the edit areas and their blend margin, the result MUST be the same as the input at the working size.
- **FR-019**: The boundary of an edited part MUST NOT show a blurred halo at twice its size.
- **FR-028**: The result MUST be at the working size, which is two megapixels as loaded. The owner MUST be able to change the working size with one megapixel setting, as in v1.
- **FR-029**: When the result is smaller than the photo, the status line MUST give the photo's size and the result's size.

**Preservation and records**

- **FR-020**: v2 MUST be saved as a new workflow named `Edit/Image Edit/Ideogram 4.6 - Auto Remove-Replace v2`. A save MUST stop if that name is taken.
- **FR-021**: The v1 workflow, every other workflow and every input file on the server MUST stay unchanged. Nothing is deleted.
- **FR-022**: The generator, the planner prompts and the measured results MUST be kept in this repository, and the workflow file MUST be reproducible from them.
- **FR-023**: Files in the repository MUST NOT contain the server address, machine paths, the owner's photos or test outputs.
- **FR-024**: v2 MUST NOT add a third-party node package. Every node that v2 adds to the v1 graph MUST be a built-in node. A note that the ComfyUI page supplies counts as built-in.

**Verification**

- **FR-025**: Before v2 is saved to the server, it MUST pass the checks in Success Criteria on three photos. One photo MUST show several people, and the anatomy reference MUST NOT come from the test photo. The two photos that v1 did not run on and the reference MUST be generated for the checks with the model chain and settings of the owner's existing Ideogram 4.6 text-to-image workflow, without its prompt-expansion step. The prompts that made them MUST be kept in this repository.
- **FR-026**: Checks that need no model MUST run on the local test installation, not on the owner's server. All other check runs MUST run on the owner's server in one time window that the owner names, one at a time. A run MUST NOT start while a job that the checks did not submit is on the queue, and the checks MUST stop when such a job appears. The owner approves the uploads of the check images by name together with the window. A tuning round after the checks MUST use a new window that the owner names.
- **FR-027**: The statements made about v1 at delivery that the review found wrong MUST be corrected in the repository record.

### Key Entities

- **Item list**: The owner's lines in the remove box and the replace box. A replace line has an item and a replacement.
- **Plan**: The planner's answer for one run. It holds the edit targets, the optional fill targets, the anatomy target, the edit caption and the notes. A plan is usable or unusable.
- **Edit area**: The part of the photo that one route may change. There are three kinds: generative edit, fast fill and anatomy. The anatomy area is automatic or painted. When the fill is on, a guard area that covers detected people and animals is removed from the fill area.
- **Anatomy reference**: An image the owner chooses, with its shown description and an optional note.
- **Run result**: The saved image and its state, EDITED or NOT_EDITED, with the reason, the raw planner answer and the notes.
- **Verification record**: The measured numbers for each check run, kept in the repository without images.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: With the shipped example, the person's eyes are present in 3 of 3 runs, the worn item loses at least 90% of its detected area in at least 2 of 3 runs, and the fast fill does not run in any of them.
- **SC-002**: 100% of runs that have nothing to edit are saved with the NOT_EDITED mark and have 0 changed pixels. No such run is saved under the normal result name.
- **SC-003**: The planner gives a usable plan in at least 19 of 20 calls across three photos. No plan has position words. The item with several instances is marked with its count in at least 4 of 5 calls. Every replacement is named in the caption in 20 of 20.
- **SC-004**: On two photos not used before, with a six-item list that has one item with several instances, at least 5 of 6 items lose 80% or more of their detected area in every run. The item with several instances loses at least 90% of its detected area, with the owner's line written as singular in one run and as plural in the other.
- **SC-005**: In every successful run, no more than 0.5% of changed pixels are outside the edit areas grown by 16 pixels. With the fast fill on, 0 pixels change outside the fill area in the fill step.
- **SC-006**: In 3 of 3 anatomy runs with an independent reference, a description of at least 30 words is shown and the caption names the body part. In the painted-area run, the edit area overlaps the painted area by at least 0.95. A run with the painted-area option and nothing painted is saved with the NOT_EDITED mark and has 0 changed pixels.
- **SC-007**: The owner types no more than one short line for each item and no positions, in every check scenario.
- **SC-008**: After the save, the server has exactly one more workflow, the v1 file has its recorded fingerprint, and two builds from the repository are identical.
- **SC-009**: Each check run's duration is recorded. A run with one edit area and the models already loaded finishes in 60 seconds or less. This is judged on the run with an empty remove box and one replace line.
- **SC-010**: The owner opens v2 in the ComfyUI page and confirms that it loads, that no nodes overlap, and that every node is in a group.
- **SC-011**: With the fast fill on and a worn item forced into the fill targets, 0 pixels change on a detected person in the fill step, in 3 of 3 runs.

## Assumptions

- The owner accepted the corrective design from the review as the basis for this feature: the fast fill stays and is off by default; the anatomy area is automatic with a painted-area option; the planner is the owner's llama.cpp chat node, with the built-in text encoder for the edit model.
- "Based on the existing Ideogram 4.6 workflows" (R5) means the same model, sampling settings and restore step. It does not mean a copy of their layout.
- R6 is met when the llama.cpp planner writes the expanded caption. The encoder variant that runs on the owner's second machine is a separate request.
- The two extra test photos and the anatomy reference are generated for the checks (owner decision, 2026-12-13). They are new files on the server; no existing file changes. The reference is harmless. The owner's own photos, other than the review photo, and the owner's own references are not viewed or tested by agents.
- The result is at the working size, as in v1 (owner decision, 2026-12-13). Checks run at the loaded setting of two megapixels. Other settings are not checked in this feature.
- Only the owner can open the ComfyUI page. No agent has a browser connection to the server, and there is no shell on the server. Agents reach the server only through its web interface. A local test installation of the same ComfyUI version exists. It has no models and is used for the checks that need none.
- The owner's own nodes are not changed in this feature, because a changed node cannot be put on the server without a shell. If the planner is less reliable than SC-003, a change to the planner node becomes a separate feature.
- The third-party nodes that v1 uses stay in v2. Their replacement by built-in nodes depends on a capability check in this feature and is the owner's decision afterwards.

## Out of Scope

- A result at the photo's original size.
- A variant that uses the remote text encoder.
- Separate slots or coloured masks for each item.
- A second model that judges each result.
- Placement of new anatomy from a body-pose estimate.
- A rebuild on the archived `llama.cpp - Masked Removal` workflow. Two of its ideas are used: the painted mask and a visible verdict.
- Removal or change of the v1 workflow. The owner decides that later.
