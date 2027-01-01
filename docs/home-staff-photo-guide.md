# Vision Lab Operator Guide: Selecting Areas, Masks & Batch Photo Prep (`release-v-174`)

**Built directly into the app (`release-v-174`) + interactive slides + offline printable bundle:** Every Vision Lab page includes a persistent **"AS IS — Not Legally Binding"** banner at the top (plus live Colab Step 2 consent status) and a collapsible **"How to use this page · Guide & troubleshooting"** drawer containing exact-button instructions, compact crash-test dummy visual strips, and common error fixes. Open the **[12-slide interactive tools deck (`vision-lab-tools-slides.html`)](vision-lab-tools-slides.html)** for a quick step-by-step overview of every tab. For obstructed, small, or dented-subject workflows, live `google/GNM` CPU verification, and open-source alternatives (including Kandinsky ImageSR 2.0 4× upscale & 3D graph mesh), see [`reconstruction-alternatives.md`](reconstruction-alternatives.md). For all repository guides in one place, visit [`README.md`](README.md). For offline reading or printing, download [`home-staff-photo-guide.zip`](home-staff-photo-guide.zip).

> [!CAUTION]
> **Notice: Provided "AS IS" — Not Legally Binding**
>
> This tool, its software, workflows, model configurations, generated outputs, and documentation (including this guide, its interactive slide deck, and its accompanying zip bundle) are provided **"AS IS"** and **"AS AVAILABLE"**, without warranty of any kind, express or implied, including but not limited to merchantability, fitness for a particular purpose, accuracy, suitability for official submissions, regulatory compliance, or non-infringement.
>
> Nothing in this tool, its outputs, or this guide creates any legal obligation, duty of care, agency, endorsement, warranty, service-level commitment, indemnity, or legally binding relationship between the authors, maintainers, or contributors and any user, organisation, subject, or third party.
>
> Each user and organisation uses this tool strictly **at their own risk** and bears sole responsibility for:
> - Obtaining valid consent from the subject or authorised representative before uploading, cropping, or editing any photo.
> - Complying with applicable privacy and data-protection laws (including the Singapore Personal Data Protection Act, PDPA).
> - Verifying current official rules of every receiving agency (including ICA Singapore passport photo specifications) before submitting any image.
> - Visually inspecting and approving every output before use, submission, or distribution.

> [!IMPORTANT]
> **Operational checks before editing any photo**
> 1. **Consent first (Colab Step 2 or in-app):** After mounting Google Drive in **Colab Step 2**, you can set `CONSENT_OBTAINED = True` (plus optional `CONSENT_OPERATOR` and `CONSENT_NOTE`) to record a dated/UUID consent file under `MyDrive/ComfyUI/outputs/_consent/`. This pre-checks consent inside Gradio **Batch photo prep** and attaches `.md` + `.json` sidecar files to **every generated image** inside its own `YYYY-MM-DD_HHMMSS_Day_<tool>_<uuid8>/` folder.
> 2. **Singapore Passport rule (Output 1):** Use **only** the non-generative `400×514` passport crop (`generative_face_edit: False`). **Never** use AI-edited faces, upscaled/patched/mirrored/mesh-reconstructed faces, clothing swaps, or generated side/back views for official ICA passport submissions. AI edits are intended only for non-passport portrait or administrative records where permitted.
> 3. **Version selector:** In Colab Step 0, choose **`release-v-174`** (default, adds crash-test dummy reference strips across all 4 visual guides, full-width Gradio layout CSS, neutral `Content & region check` tab label, exact-button guides for all 16 tabs, and the 12-slide interactive deck). Frozen **`release-v-173`**, **`release-v-172`**, **`release-v-171`**, **`release-v-170`**, **`release-v-169`**, **`release-v-168`**, **`release-v-167`**, and **`release-v-166`** remain selectable if you ever need to fall back.

*Note: All visual examples in this guide use **synthetic crash-test dummy** test images (zero real people) paired with UI screenshots from Vision Lab (`gradio==6.34.0`) running in CPU preview mode. All four crash-test dummy visual strips and exact-button help drawers are built directly into `release-v-174`.*

---

## 1. Upload Once & Select the Right Part of a Photo

Use **Photo tray · upload once, use anywhere** at the top of the app so operators never need to upload the same photo twice across tabs.

![Photo Tray and Prep & Mask entry screen](images/home-staff-guide/guide_ui_01_prep_crop.png)

### Steps
1. Click **Photo tray · upload once, use anywhere** to expand the tray.
2. Upload the photo(s) into **Upload photos** and click the thumbnail you want to work on.
3. Click the exact button for what you want to do:
   - **`Open in Prep & Mask`** — crop, frame the face, or paint a mask first (recommended for most edits).
   - **`Set Qwen Scene`** — replaces Image 1 in **Qwen-Image 2.1**.
   - **`Set Qwen Ref #2`** — replaces the reference photo (Image 2) in **Qwen-Image 2.1**.
   - **`Set Ideogram Base`** — replaces the base image in **Ideogram 4.6 dev**.
4. Inside **Prep & Mask → Crop & Face Frame**:
   - Click **`Auto-crop face (min 256 px)`** to automatically frame the largest upright face.
   - Use **`Target ratio`** + **`Pad` / `Crop`** → **`Apply aspect`** until the status bar shows **`Qwen: OK (×32) | Ideogram: OK`**.
   - Use **`Left % / Top % / Right % / Bottom %`** → **`Apply crop`** if you need manual cropping (e.g., removing a frame bracket, background prop, or a foreground bystander).
   - Use **`Apply gray borders`** (`0–2048 px`) only when expanding canvas space around a photo.

---

## 2. How to Produce Masks for Replacement (`Paint Mask` & `Model Preview`)

A **mask** tells the AI **which pixels are allowed to change** and **which pixels must stay untouched**.

| Mask color / view | Meaning | When to use it |
|---|---|---|
| **White** (binary mask) | **Replace / Edit** | Shirt, calibration strap, dented cheek/panel, background, tattoo, jewelry, or unwanted object |
| **Black** (binary mask) | **Protect / Keep safe** | **Always keep the subject's face and head black** when replacing clothes or removing accessories |
| **Magenta overlay** (`Model Preview`) | Shows exact swap region | Clothing swaps, face/head swaps, selective person edits |
| **Red inner outline** (`Model Preview`) | Shows exact removal outline | Removing tattoos, necklaces, watches, calibration straps, badges, tape, or clutter |

![Real mask guide generated from the synthetic crash-test dummy reference](images/home-staff-guide/guide_visual_masks.png)

*Tip: In `Batch photo prep` on GPU, **SAM 3** trims the white mask tightly around the subject's body silhouette instead of selecting background walls. The black zone keeps the entire head protected.*

### Painting a Mask Manually (`Prep & Mask → Paint Mask`)

![Paint Mask sub-tab in Vision Lab](images/home-staff-guide/guide_ui_02_paint_mask.png)

1. Click **`Load prepared image into mask canvas`** (the app never wipes your brush strokes automatically).
2. Select the draw brush and paint **only** over the area you want to replace (for example, the floral shirt or red lanyard/badge on the dummy). Leave the head unpainted.
3. Click **`Apply painted mask`**. Check **Active mask (white selects)** on the right and confirm the status bar reports `Mask: X.X% selected`.
4. Refine the edge if needed:
   - Drag **`Expand/Shrink px`** to **`+8` to `+16`** and click **`Refine mask`** so the model gets a small collar/fabric margin for natural blending.
   - Click **`Invert mask`** if you accidentally painted the area you want to *keep* instead of replace.
   - Click **`Clear mask`** to start over.
5. Open **`Model Preview`** and click **`Update preview`**:
   - Choose **`Magenta overlay`** for attire/person swaps.
   - Choose **`Red outline`** for removing lanyards, badges, tattoos, jewelry, or objects.
   - Choose **`Mask only`** for a quick black-and-white check before generating.

### Automatic Mask Options (GPU / Optional Weights)
- **`SAM 3 Auto-Mask` sub-tab:** Type a short phrase such as `shirt`, `calibration strap`, `lanyard`, `hand`, or `person` and click **`Generate SAM 3 mask`**.
- **`Body Parts & Crop-Stitch → Isolate body part`:** Pick `face`, `eyes`, `left_eye`, `right_eye`, `mouth`, `left_hand`, `right_hand`, `left_foot`, `right_foot`, or `head` (optionally tick `Refine coarse box with SAM 3`).
- **`Body Parts & Crop-Stitch → Generate GNM region mask`:** Optional Apache-2.0 `google/GNM` 729-point facial/intraoral mask (see live CPU verification notes in [`reconstruction-alternatives.md`](reconstruction-alternatives.md)).

---

## 3. Zoom-Edit One Area & Stitch Back (`Body Parts & Crop-Stitch`)

When fixing a **small detail** (collar, shirt pattern, lanyard, surface mark, or hand/fingers), editing the full photo can lose detail or drift the head. **Crop & Stitch** zooms into just the masked region, sends that `×32`-aligned patch to Qwen or Ideogram, and pastes the result back while keeping the rest of the photo bit-identical.

![Body Parts & Crop-Stitch sub-tab in Vision Lab](images/home-staff-guide/guide_ui_03_crop_stitch.png)

![Real Crop and Stitch sequence using the synthetic crash-test dummy proving zero pixel drift on the dummy head](images/home-staff-guide/guide_visual_crop_stitch.png)

### Steps
1. Create or paint your mask over the region to fix (Section 2 above).
2. In **`Body Parts & Crop-Stitch`**, set margin (default `0.25`) and click **`Crop masked part for editing`**.
   - **Prepared image** updates to the zoomed `×32` patch (`640×448 px` in the dummy example above).
   - Keep the browser session open so the stitch coordinates stay saved in memory.
3. Make sure **`Set Qwen output to 0×0 (match image size)`** is **checked** on the right panel, then click **`Send to Qwen (Scene + Mask)`** (or **`Send to Ideogram (Base Image 1)`**).
   - In **Qwen-Image 2.1**, confirm `Width = 0` and `Height = 0` (or click **`Match Image 1 size (0×0)`** inside **Settings ▾**).
4. Generate a clean patch, save/download it, and upload it into **`Refined patch (upload or paste edited crop)`** back in **Body Parts & Crop-Stitch**.
5. Choose **`Feather`** (default, smooth edge) or **`Poisson (OpenCV)`** blend, keep border color matching enabled, and click **`Stitch refined patch back`**.
   - In our real `tabs/crop_stitch.py` test above, pixels on the dummy head outside the edited patch had **exact `0` pixel difference** (`head pixel diff = 0`).
   - You can upload multiple candidate patches and re-stitch without re-cropping.

---

## 3B. Handling Obstructed or Surface-Dented Photos (Crash-Test Dummy Example — Non-Passport Only)

When a submitted photo shows a small background subject, an obstruction (strap, tape, clutter), or a dented/asymmetric surface, use **`Prep & Mask → Reconstruct & Patch`** with our synthetic **dented crash-test dummy** training example. **Never** use upscaled, mirrored, patched, or mesh-reconstructed images for official Singapore ICA `400×514` passport submissions (`Output 1`).

![Surface-dented crash-test dummy reconstruction workflow](images/home-staff-guide/guide_visual_reconstruct_dummy.png)

### Steps
1. **Crop the target subject:** In **`Prep & Mask → Crop & Face Frame`**, isolate the small background dummy (away from the foreground subject) and run **`Reconstruct & Patch → Upscale prepared crop`** (`Kandinsky ImageSR 2.0` 4× ComfyUI graph export on GPU, or CPU Lanczos fallback for preview).
2. **Mask only the dented or obstructed area:** In **`Paint Mask`**, brush white over the dented cheek and blue calibration strap, leaving the intact side and background black (`0` pixel drift outside the mask).
3. **Mirror or paste a donor patch:** Open **`Reconstruct & Patch`**:
   - For **Symmetry mirror** (when one side is intact), adjust **`Midline X %`** (e.g., `64.0%` on our tilted dummy example) and **`Head tilt deg`** (e.g., `-6.0°`) so the dashed orange midline runs cleanly down the center ridge before mirroring — avoid leaving the slider at `50%` on off-center or tilted subjects.
   - For **Donor patch**, upload a clean reference photo (or select a clean crop) and blend inside the mask. Both modes verify `outside_mask_max_diff = 0`.
4. **Build the 3D structural guide (optional):** Click **`Generate 3D mesh guide (Normal + Depth)`** to produce a canonical or Apache-2.0 `google/GNM` mesh/depth/normal guide (see [`reconstruction-alternatives.md`](reconstruction-alternatives.md)).

---

## 4. Processing Multiple Photos in 1 Pass (`Batch photo prep`)

Use **`Generate → Batch photo prep`** when processing a group of portrait photos together. It runs **one model stage across all photos**, releases that model from GPU memory, and then starts the next stage to avoid out-of-memory crashes.

![Batch photo prep tab in Vision Lab](images/home-staff-guide/guide_ui_04_batch_prep.png)

![Batch photo prep outputs and safety gates generated from the synthetic crash-test dummy](images/home-staff-guide/guide_visual_passport_attire.png)

### Steps
1. **Confirm consent (Colab Step 2 or checkbox):** If you set `CONSENT_OBTAINED = True` after mounting Google Drive in **Colab Step 2**, **`Patient consent confirmed for photo cropping and administrative editing`** is pre-checked automatically; otherwise tick it here. Every output image is saved inside its own `YYYY-MM-DD_HHMMSS_Day_<stage>_<uuid8>/` folder alongside `.md` and `.json` sidecar files recording the consent confirmation.
2. Upload one or more photos into **`Upload patient photos (batch)`**.
3. Configure triage rules:
   - **`Minimum target age`** (default `55`, hard safety floor `18`): ignores younger bystanders in group photos.
   - **`Multi-person photo rule`**: keep **`Isolate single qualifying elderly subject`** (holds ambiguous photos with two or more qualifying adults for manual review).
   - Keep **`Flag & segment unclothed/exposed anatomy for human review before editing`** checked.
4. Select the required **`Outputs to prepare`**:
   - **`1. Singapore Passport face (400×514, non-generative)`** — framing/crop only, face untouched (`ica_ready: True` check reported per photo).
   - **`2. Upper-body portrait (generic attire, remove tattoos/jewelry)`**
   - **`3a. Side view left`** / **`3b. Side view right`**
   - **`4a. Full body front view`** / **`4b. Full body side view`** / **`4c. Full body back view`**
5. Click **`Run batch pass (Triage → Segment → Passport)`**.
6. **Review flagged photos before editing:**
   - Any photo flagged by triage or **`Content & region check`** is quarantined as **`review_required`** and appears boxed and blurred in **`Review queue`**.
   - Click **`Open first flagged item in Prep & Mask →`** to inspect or repaint a flagged mask manually.
   - Once approved, tick its ID under **`Approve flagged/segmented items for Stage 3 attire transfer & generation`** and click **`Generate outputs for approved items (Stage 3)`**.

---

## 5. Generation Tabs (`Qwen-Image 2.1` & `Ideogram 4.6 dev`)

| Tab | Exact key controls | Hand-off & notes |
| --- | --- | --- |
| **Qwen-Image 2.1** | `Settings ▾` → **Match Image 1 size (0×0)**, **Rescan LoRAs**, batch count, **Generate** | Magenta overlay for swaps, red inner outline for removals; max ~4 stacked LoRAs. Saves dated/UUID folder + `.md`/`.json` sidecars. |
| **Ideogram 4.6 dev** | `Settings ▾` → **Guidance** (leave `1` unless negative prompt), **Snapback ON**, **Generate** | Best for text/layouts & 1–5 clean head-and-shoulders refs (max 6). Auto-unloads Qwen-Image from VRAM. Saves dated/UUID folder + sidecars. |

---

## 6. Detect & Segment Tabs (5 Tools)

| Tab | Exact action button(s) | Key settings & best use |
| --- | --- | --- |
| **YOLO26** | **Refresh**, **Run YOLO26 on the image**, **Run YOLO26 on the video** | Pick **Weights**, **What to find** (`detect`/`segment`/`pose`/`obb`/`classify`), **Size**, **Confidence threshold**, **IoU threshold (NMS)**, **End-to-end head (no NMS)**. |
| **SAM 3 · Ultralytics** | **Find and outline**, **Undo** / **Clear boxes** / **Find similar objects**, **Clear prompts** / **Outline this object**, **Detect, then outline each box** | Four cue modes: text phrase, **Click two opposite corners of each example**, **Click on the object**, or **YOLO26 detect model** (+ optional **Only these COCO classes (optional, commas)**). |
| **Concept segmentation** | **Find and outline**, **One result per phrase**, **Reset**, **Clear the recent results** | Open-vocabulary phrase matching with **Example prompts**, **Detection threshold**, **Mask threshold**, and **Panoramas: cut very wide or tall images into tiles**. |
| **Multiclass segmentation** | **Outline the classes** | Enter comma-separated names in **Classes**, tune **Detection threshold**, and review the **Summary per class** breakdown. |
| **Relations** | **Find relations** | List **Objects to find (separated by commas)** and **Relations to choose from (separated by commas)**; tune **Most objects**, **Top-k relations**, **Graph decode** to inspect **Scene graph (JSON)**. |

---

## 7. Sort, Check, Dataset & Train Tabs (7 Tools)

| Tab | Exact action button(s) | Key settings & outputs |
| --- | --- | --- |
| **Image similarity** | **Compare the images** | DINOv3 **Backbone**, **Rank by**, **Most similar first** → **Cosine similarity (1 = the same picture)** heatmap, **Most similar pairs**, **Matrix as CSV**. |
| **Few-shot classify** | **Classify** | Add example images per label in **More images, by class**, drop query in **Image to classify**, set **Classes to show for the image**. |
| **Photo culling** | **Group and pick keepers**, **Apply the prompt**, **Previous burst** / **Next burst**, **Keep this frame instead** / **Undo**, **Draw the map**, **Caption the keepers**, **Prepare the report and the zip of keepers** | Adjust **Grouping threshold (inside a time block)**, **Time gap (seconds)**, **Context prompt**, **Context method**, **Subject sharpness**, **Eyes open**. |
| **Face age** | **Estimate the ages** | CPU-only ONNX check. Adjust **Margin around each face** or tick **Whole image is one face (no detection; for a close selfie)** → **Faces and ages** table. |
| **Content & region check** | **Check the image**, **Check the batch** | Choose **Region detector** (`640m`, `320n`, `Off`). Tune **Content score threshold (whole image)**, **Region threshold**, **Overlap threshold (IoU)**, **On the boxes**, **Regions to blur (...)**, **Blur the chosen regions in the gallery** → **Sorted by content score, highest first** + **Results (CSV)**. |
| **Dataset** | **Refresh**, **Create**, **Save classes**, **Add to the dataset**, **Import and check**, **Auto-label**, **Previous** / **Next**, **Split train/val**, **Check with Ultralytics**, **Export zip** | Builds verified YOLO-format datasets ready for **Train**. Keep consent records out of public repos. |
| **Train** | **Refresh**, **Import**, **Train**, **Stop after this epoch**, **Show the running job**, **Validate**, **Export** | Set **Start from**, **Size**, **Epochs**, **Image size**, **Batch (0 = auto)**, **Patience (epochs)**, **Freeze first layers**, **Optimizer**, **Time limit (minutes, 0 = none)**. |

---

## 8. Common Messages & What to Do

| Message / Alert | What it means | Action to take |
|---|---|---|
| `Patient consent must be confirmed before running batch photo processing.` | The consent checkbox is unchecked. | Confirm subject consent first, tick the checkbox (or confirm in Colab Step 2 before launching), and re-run. |
| `Horizontal crop bounds must satisfy 0 <= Left < Right <= 100.` | Crop sliders crossed over each other. | Ensure `Left %` is smaller than `Right %` (and `Top %` smaller than `Bottom %`). |
| `Run 'Crop for refinement' first so stitch geometry is recorded.` | Clicked `Stitch refined patch back` before creating a crop. | Paint/isolate a mask and click `Crop masked part for editing` first. |
| `Brush over the target area on the mask canvas first.` | No brush strokes were drawn on the `Paint Mask` canvas. | Click `Load prepared image into mask canvas`, brush over the area to replace, then click `Apply painted mask`. |
| `Exposed anatomy flagged for review` | Region detector spotted an area above the threshold. | Inspect the boxed/blurred preview in `Review queue`. Approve for `attire_prepass` or click `Open first flagged item in Prep & Mask →`. |
| `Google GNM (...) is not installed in this environment` / `SAM 3 is not available` | Optional model weights or GPU packages are not installed in this session. | Use **`Paint Mask`** manually, or switch to a Colab GPU session with the required model weights/token installed. |
| `Out of memory` / GPU busy | Another large model (Qwen vs Ideogram) is still occupying VRAM. | Wait for the active job to finish or click **Free VRAM** in the Live Console, then retry. |
| `HTTP 403 Forbidden` / `Could not parse server response` (in restricted preview sandboxes) | Proxy/firewall blocked Gradio's `/gradio_api/` background calls or font assets. | Normal only in locked-down preview sandboxes; open the app via the live Colab Gradio URL or a local browser with direct access. |
