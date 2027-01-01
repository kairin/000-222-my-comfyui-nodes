"""Built-in staff guide, visual masking strips, and AS-IS notice for Vision Lab tabs.

Provides a persistent "AS IS — Not Legally Binding" banner rendered once under the brand bar
and collapsible per-page guide drawers ("How to use this page · Guide & troubleshooting")
containing step-by-step instructions, compact base64-embedded WebP visual strips, and common
error-message tables so staff do not need a separate document open while editing.

Not a tab: this module has no TAB_ID and is never added to GROUPS in app.py.
"""

from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import gradio as gr

GUIDE_ASSETS_DIR = Path(__file__).resolve().parent / "guide_assets"

AS_IS_SUMMARY = (
    'Provided "AS IS" — not legally binding, no warranty. '
    "Confirm subject consent before editing. "
    "For Singapore ICA passport photos, use ONLY the non-generative 400×514 crop."
)

AS_IS_FULL_MD = """
### Notice: Provided "AS IS" — Not Legally Binding

This tool, its software, workflows, model configurations, generated outputs, and built-in documentation
are provided **"AS IS"** and **"AS AVAILABLE"**, without warranty of any kind, express or implied,
including but not limited to merchantability, fitness for a particular purpose, accuracy, suitability
for official submissions, regulatory compliance, or non-infringement.

Nothing in this tool, its outputs, or its built-in guide creates any legal obligation, duty of care,
agency, endorsement, warranty, service-level commitment, indemnity, or legally binding relationship
between the authors, maintainers, or contributors and any user, organisation, subject,
or third party.

Each user and organisation uses this tool strictly **at their own risk** and bears sole responsibility for:
- Obtaining valid consent from the subject or authorised representative before uploading, cropping, or editing any photo.
- Complying with applicable privacy and data-protection laws (including the Singapore Personal Data Protection Act, PDPA).
- Verifying current official rules of every receiving agency (including ICA Singapore passport photo specifications) before submitting any image.
- Visually inspecting and approving every output before use, submission, or distribution.

**Singapore Passport rule (Output 1):** Use **only** the non-generative `400×514` passport crop
(`generative_face_edit: False`). **Never** submit AI-edited faces, clothing swaps, or generated side/back
views for official ICA passport submissions.
"""

_AS_IS_FOOTER_MD = (
    '---\n*Provided **"AS IS"** without warranty — not legally binding. '
    "Confirm subject consent and inspect every output before use.*"
)

_MASK_STRIP = (
    "guide_visual_masks.webp",
    "Crash-test dummy mask guide showing white replace regions, black protected head region, magenta overlay, and red removal outline",
    "Synthetic crash-test dummy reference (no real people): White = replace / edit · Black = protect / keep safe (always keep the head black for attire swaps) · Magenta = swap overlay · Red = removal outline.",
)

_CROP_STITCH_STRIP = (
    "guide_visual_crop_stitch.webp",
    "Crash-test dummy crop and stitch sequence zooming into the masked patch and stitching back with zero pixel change on the dummy head",
    "Crash-test dummy reference via tabs/crop_stitch.py: zooms into the masked patch (×32 aligned) and stitches the refined result back while keeping pixels outside the mask untouched (head pixel diff = 0).",
)

_PASSPORT_ATTIRE_STRIP = (
    "guide_visual_passport_attire.webp",
    "Crash-test dummy batch photo prep example showing non-generative 400x514 crop, boxed region-check preview, and head-protected attire mask",
    "Crash-test dummy reference: Output 1 is strictly non-generative (400×514). Flagged items wait boxed/blurred in the Review queue with a head-protected attire mask (head stays black = 0).",
)

_RECONSTRUCT_DUMMY_STRIP = (
    "guide_visual_reconstruct_dummy.webp",
    "Four-panel surface-dented crash-test dummy example showing manual crop skipping a foreground selfie dummy, 4x upscale with magenta mask on dent and strap, symmetry mirror with zero diff outside mask, and 3D mesh normal and depth guide",
    "Synthetic crash-test dummy example (no real people): 1. Manual crop skipping foreground dummy · 2. 4× upscale + mask dent/strap · 3. Symmetry mirror / donor patch (outside diff = 0) · 4. 3D mesh Normal + Depth guide.",
)

TAB_GUIDES: dict[str, dict] = {
    "Prep & Mask": {
        "images": [_MASK_STRIP, _CROP_STITCH_STRIP, _RECONSTRUCT_DUMMY_STRIP],
        "steps_md": """
**When to use:** Before editing any photo—frame the subject, paint a replacement mask, zoom-edit a small area with Crop & Stitch, or patch/mirror surface defects on non-passport copies.

### Step-by-step method

| Mask / overlay | Meaning | When to use |
| --- | --- | --- |
| **White** (binary mask) | **Replace / Edit** | Shirt, jacket, background, calibration strap, dent, tattoo, or clutter |
| **Black** (binary mask) | **Protect / Keep safe** | Always keep the dummy/subject **head & face black** during attire edits |
| **Magenta overlay** (`Model Preview`) | Exact swap region | Clothing swaps, face/head swaps, selective edits |
| **Red inner outline** (`Model Preview`) | Exact removal outline | Removing straps, stickers, necklaces, watches, dents, or objects |

1. **Frame the photo (`Crop & Face Frame`):** click **Auto-crop face (min 256 px)**, or drag **Left / Top / Right / Bottom %** and click **Apply crop**. Use **Target ratio** + **Pad / Crop** → **Apply aspect** until the status bar shows `Qwen: OK (×32) | Ideogram: OK`.
2. **Paint a mask (`Paint Mask`):** click **Load prepared image into mask canvas**, brush **only** over the area to replace (leave intact features unpainted), then click **Apply painted mask**.
3. **Refine edges:** set **Expand/Shrink px** to `+8` to `+16` and click **Refine mask** for a smooth blending margin. Use **Invert mask** if you painted the area to *keep* by mistake, or **Clear mask** to restart.
4. **Verify (`Model Preview`):** pick **Magenta overlay** (swap), **Red outline** (removal), or **Mask only**, then click **Update preview**.
5. **Small-area edits (`Body Parts & Crop-Stitch`):** isolate a part or keep your painted mask → click **Crop masked part for editing** → keep **Set Qwen output to 0×0 (match image size)** checked → click **Send to Qwen (Scene + Mask)** → upload the edited patch into **Refined patch** → click **Stitch refined patch back**.
6. **Obstructed / tiny / surface-dented photos (`Reconstruct & Patch` — crash-test dummy example, non-passport only):**
   - When a **foreground dummy/person** dominates a selfie, **do not rely on Auto-crop face** — crop the target subject manually with **Left / Top / Right / Bottom %** first.
   - Enlarge the tiny crop **2× or 4×** (**CPU Lanczos** immediately, or **Kandinsky ImageSR 2.0** via `COMFY_URL` / **Export Kandinsky 4× ComfyUI JSON**).
   - Patch a crossing strap or surface obstruction with **Apply donor patch inside mask**, or mirror the intact cheek onto a dented panel with **Mirror healthy side inside mask** (adjust **Midline X %** and **Head tilt deg** for angled heads; unmasked pixels stay bit-identical).
   - Generate a symmetrized **Normal + Depth** 3D graph-mesh guide (`google/GNM` v4 Head/Body when staged on Drive/Colab, or canonical 3D face fallback).

**Outputs & hand-off:** Prepared image, binary mask, `Model Preview` overlay, stitched image (`head pixel diff = 0`), or 3D Normal/Depth guide. Send directly to **Qwen-Image 2.1**, **Ideogram 4.6 dev**, or **Content & region check**.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `Horizontal crop bounds must satisfy 0 <= Left < Right <= 100.` | Crop sliders crossed over. | Set `Left %` smaller than `Right %` (and `Top %` smaller than `Bottom %`). |
| `Brush over the target area on the mask canvas first.` | No brush strokes detected. | Click **Load prepared image into mask canvas**, paint the target region, then click **Apply painted mask**. |
| `Run 'Crop for refinement' first so stitch geometry is recorded.` | Stitch clicked before cropping. | Build a mask and click **Crop masked part for editing** first; keep the browser session open. |
| `COMFY_URL is not configured for Kandinsky ImageSR 2.0` | No live ComfyUI endpoint connected. | Use **CPU Lanczos (immediate)**, open **Export Kandinsky 4× ComfyUI JSON**, or set `COMFY_URL`. |
| `No face detected.` | Face too angled, occluded, or small. | Crop manually with the percentage sliders, then 4× upscale in **Reconstruct & Patch**. |
| `Google GNM (...) is not installed` / `SAM 3 is not available` | Optional weights or GPU not loaded. | Use **Paint Mask** manually or the canonical 3D mesh guide fallback, or switch to a GPU runtime with weights. |
""",
    },
    "Batch photo prep": {
        "images": [_PASSPORT_ATTIRE_STRIP, _RECONSTRUCT_DUMMY_STRIP],
        "steps_md": """
**When to use:** Processing a batch of portrait photos in 1 stage-batched pass so each model loads, runs across the whole batch, and unloads before the next stage begins.

### Step-by-step method

1. **Confirm consent first:** submit consent once in **Colab Step 2** right after mounting Google Drive (this pre-checks the box here and writes a Drive consent record), or tick **Patient consent confirmed for photo cropping and administrative editing** manually (processing fails closed without it).
2. **Upload photos:** drop one or more photos into **Upload patient photos (batch)**.
3. **Check triage rules:**
   - **Minimum target age** (default `55`, hard safety floor `18`) ignores younger bystanders in group shots.
   - Keep **Isolate single qualifying elderly subject** unless you want all multi-person photos held for review.
   - Keep **Flag & segment unclothed/exposed anatomy for human review before editing** checked.
4. **Pick outputs:** Output 1 (**SG ICA `400×514` passport**) is **strictly non-generative**. Low-resolution (`< 120 px`) or lower-face obstructed photos (like the calibration strap on the training crash-test dummy) are automatically flagged `ica_ready: False` and quarantined as `review_required`.
5. **Run Pass 1:** click **Run batch pass (Triage → Segment → Passport)**. Each stage runs across the entire batch and releases its model before loading the next stage.
6. **Review flagged items:** inspect boxed/blurred previews in **Review queue**, or click **Open first flagged item in Prep & Mask →** to manually crop, 4× upscale, and repair non-passport copies in **Reconstruct & Patch**. Tick approved IDs and click **Generate outputs for approved items (Stage 3)**.

**Outputs & hand-off:** Every output image is saved in its own `YYYY-MM-DD_HHMMSS_Day_<stage>_<uuid8>/` folder with `.md` and `.json` sidecar files recording the active consent confirmation.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `Patient consent must be confirmed before running batch photo processing.` | Consent box unchecked. | Verify subject/representative consent, tick the box (or confirm in Colab Step 2 before launching), and re-run. |
| `Face crop too small` / `Possible lower-face obstruction detected` | Subject is tiny in background or lower face is obstructed (e.g., dummy strap example). | Do **not** submit as an ICA passport photo. Open in **Prep & Mask** → manual crop → 4× upscale → **Reconstruct & Patch** for non-passport records only. |
| `Exposed anatomy flagged for review` | Region detector spotted an area above threshold. | Inspect boxed/blurred preview in **Review queue**; approve for `attire_prepass` or adjust mask in **Prep & Mask**. |
| `Select at least one item to approve for Stage 3` | No IDs ticked in approval list. | Tick the reviewed item ID(s) before clicking **Generate outputs for approved items (Stage 3)**. |
| `Out of memory` / GPU busy | Another large model holds VRAM. | Run **Free VRAM** in the Live Console, leave dry-run on to check triage first, or reduce batch outputs. |
""",
    },
    "Qwen-Image 2.1": {
        "images": [_MASK_STRIP],
        "steps_md": """
**When to use:** Editing or generating images with prompt instructions, multiple references, LoRAs, or mask overlays (attire swap, removal, or Crop & Stitch patch refinement).

### Step-by-step method

1. **Upload once:** use **Photo tray** above or prepare the photo in **Prep & Mask** first (for multi-subject scenes like the crash-test dummy selfie, manually crop & 4× upscale first).
2. **Keep dimensions matched:** when editing a cropped patch, strap removal, or dent repair, open **Settings ▾** and click **Match Image 1 size (0×0)** (or leave **Set Qwen output to 0×0** checked when sending from **Prep & Mask**).
3. **Check mask recipe:** selective swap LoRAs expect a **magenta overlay** mask; removal LoRAs expect a **red inner outline** mask. Keep intact head/face regions unpainted (black) for clothing or patch edits.
4. **Pick LoRAs carefully:** click **Rescan LoRAs** if newly added; stacking more than 4 LoRAs often degrades quality. Switching models reloads weights (a couple of minutes).
5. **Run:** set the batch count beside the button and click **Generate**.

**Outputs & hand-off:** Each output is saved inside its own `YYYY-MM-DD_HHMMSS_Day_qwen_<uuid8>/` folder with `.md` and `.json` sidecar files (including any Colab Step 2 consent record). Use **Send this image to** below the result to pass it to **Prep & Mask**, **Content & region check**, or another tab.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `Add a reference image first.` | Clicked **Open in Prep & Mask →** with empty refs. | Upload at least one image into **Reference images** first. |
| `OutOfMemoryError` | GPU VRAM exhausted by Qwen + another loaded model. | Click **Free VRAM** in the Live Console, lower batch size/resolution, or enable offload. |
| `Not a Qwen3-VL-8B-Instruct checkpoint` | Incompatible text encoder selected. | Switch **Text encoder** back to `Stock`. |
| `Refreshed · 0 found` | LoRA weights not present in Drive/local folder. | Run the LoRA downloader or verify Drive mount before clicking **Rescan LoRAs**. |
""",
    },
    "Ideogram 4.6 dev": {
        "images": [],
        "steps_md": """
**When to use:** Typography-heavy layouts, clean text rendering, or identity-consistent edits with 1–5 head-and-shoulders reference images (max 6).

### Step-by-step method

1. **Text-to-image:** write a clear prompt, adjust **Settings ▾** if needed (leave **Guidance** at `1` unless adding a negative prompt), and click **Generate**.
2. **Edits / identity consistency:** upload 1–5 clean references on a plain backdrop (app caps at 6). Use **Prep & Mask** first to crop/pad Image 1 (min 256 px, max 6:1 ratio) or pre-patch a strap on the crash-test dummy example.
3. **Preserve identity:** keep **Snapback ON** for targeted edits and end your prompt with an explicit keep clause (e.g., *"keep exact head shape, markers, lighting, and background"*).
4. **Automatic VRAM swap:** running Ideogram automatically unloads Qwen-Image from GPU memory (and vice versa).

**Outputs & hand-off:** Every saved image goes into its own `YYYY-MM-DD_HHMMSS_Day_ideogram_<uuid8>/` folder with `.md` and `.json` sidecar files including the active consent record. Use **Send this image to** below the result to inspect or mask it further.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `needs at least ~17 GiB VRAM` | GPU too small for Ideogram text encoder. | Use an L4 (24 GiB) or A100 runtime. |
| `Write a prompt` / `At most 6 reference images` | Empty prompt or too many refs. | Enter a prompt and keep reference count between 1 and 6. |
| `OutOfMemoryError` | VRAM occupied by previous job. | Click **Free VRAM** in Live Console and retry with smaller output size. |
""",
    },
    "YOLO26": {
        "images": [],
        "steps_md": """
**When to use:** Fast object detection, instance segmentation, 17-keypoint pose, oriented boxes (`obb`), or whole-image classification on a still image or video.

### Step-by-step method

1. Choose **Weights** (click **Refresh** after adding custom `.pt` files), **What to find** (`detect`, `segment`, `pose`, `obb`, `classify`), and **Size** (`n` fastest → `x` most accurate).
2. Tune **Image size the model works at**, **Confidence threshold**, **Most objects to keep**, **IoU threshold (NMS)**, or **End-to-end head (no NMS)** if needed.
3. Upload an image and click **Run YOLO26 on the image** (or open the Video sub-tab and click **Run YOLO26 on the video**).

**Outputs & hand-off:** Annotated image/video, detections table/summary, and counts. Use `pose` before cropping limbs in **Prep & Mask**, or click **Send this image to** to continue in another tab. Companion repo node **`SinglePosePerson`** helps isolate one subject in multi-person scenes, and **`google/GNM` v4 Body** (`gnm_body.npz`) provides a 64-joint 3D scaffold.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `Pick a task` | Invalid task/size combination. | Select a listed task and model size from the dropdowns. |
| Missing weights download failure | Network or Drive path unavailable. | Verify internet access and `LAB_SMALL_MODELS_DIR` mount, then click **Refresh** and retry. |
""",
    },
    "SAM 3 · Ultralytics": {
        "images": [],
        "steps_md": """
**When to use:** Interactive segmentation with text phrases, example boxes, click points, or YOLO26 detections—especially when you want precise object outlines without painting by hand.

### Step-by-step method

1. Choose **Model**, **Confidence threshold**, and **Label format**.
2. Pick the mode tab that matches your cue:
   - **Text prompt:** enter a short noun phrase (e.g., `shirt`, `strap`, `dent`, `hand`, `person`) and click **Find and outline**.
   - **Example box:** use **Click two opposite corners of each example** (fix mistakes with **Undo** or **Clear boxes**), then click **Find similar objects**.
   - **Click point:** use **Click on the object** (reset with **Clear prompts**), then click **Outline this object**.
   - **YOLO26 + SAM 3:** choose **YOLO26 detect model** and optional **Only these COCO classes (optional, commas)**, then click **Detect, then outline each box**.
3. Tip: companion repo node **`Florence-2`** / **`Locate SAM Boxes`** can auto-describe obstructions to suggest short phrases.

**Outputs & hand-off:** Outlined preview and segmentation masks. For manual brush touch-ups, expand/shrink, invert, or Crop & Stitch editing, switch to **Prep & Mask**.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `SAM 3 is not available` / missing weights | Gated weights or `HF_TOKEN` missing. | Check `HF_TOKEN` and license acceptance, or paint manually in **Prep & Mask**. |
| `OutOfMemoryError` | GPU memory full. | Click **Free VRAM** in Live Console and try a smaller image. |
""",
    },
    "Concept segmentation": {
        "images": [],
        "steps_md": """
**When to use:** Segmenting every instance of an open-vocabulary concept phrase (including panoramic or very wide/tall images via automatic tiling).

### Step-by-step method

1. Upload an image and type a short concept phrase (or pick from **Example prompts**, e.g., `glasses`, `necklace`, `calibration strap`).
2. Adjust **Detection threshold** and **Mask threshold** if too much or too little is selected. Enable **Panoramas: cut very wide or tall images into tiles** for ultra-wide frames.
3. Click **Find and outline** (or **One result per phrase** when testing multiple phrases at once). Use **Reset** to clear inputs or **Clear the recent results** to tidy the history strip.

**Outputs & hand-off:** Per-phrase outlined images and masks. Switch to **Prep & Mask** to refine edges, keep the head black (`0`), or run Crop & Stitch editing.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| Empty mask / no matches | Phrase too specific or threshold too high. | Simplify the phrase (e.g., `shirt`) and lower **Detection threshold**. |
| Missing SAM 3 weights | Model not downloaded or GPU unavailable. | Check `HF_TOKEN` / GPU session, or use **Prep & Mask → Paint Mask**. |
""",
    },
    "Multiclass segmentation": {
        "images": [],
        "steps_md": """
**When to use:** Labelling and outlining several distinct object classes in one pass with a per-class count and coverage summary.

### Step-by-step method

1. Upload an image and enter comma-separated names in **Classes** (e.g., `face, shirt, hand, background`).
2. Adjust **Detection threshold** (lower it if subtle classes are missed; raise it to reduce false positives).
3. Click **Outline the classes**.

**Outputs & hand-off:** Colour-coded multiclass overlay plus the **Summary per class** breakdown. Switch to **Prep & Mask** when you need a single binary white/black replacement mask.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| No classes detected | Blank class list or high threshold. | Enter 1–5 plain nouns separated by commas in **Classes** and lower **Detection threshold**. |
| Missing SAM 3 weights | Weights or GPU absent. | Switch to GPU session with SAM 3 access, or use **Paint Mask**. |
""",
    },
    "Relations": {
        "images": [],
        "steps_md": """
**When to use:** Extracting an open-vocabulary scene graph showing how objects relate (e.g., who is wearing, holding, or standing next to what).

### Step-by-step method

1. Upload an image and list target labels in **Objects to find (separated by commas)** and predicates in **Relations to choose from (separated by commas)**.
2. Set **Most objects**, **Top-k relations**, and **Graph decode** to control graph density.
3. Click **Find relations**.

**Outputs & hand-off:** Annotated relation overlay plus structured **Scene graph (JSON)** for auditing obstructions, held props, or multi-subject layouts before batching.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `OutOfMemoryError` | Heavy model still in VRAM. | Click **Free VRAM** in Live Console and rerun. |
| Empty relation graph | Lists too narrow or ambiguous. | Use shorter plain nouns (e.g., `person, shirt, strap`) and common verbs (`wearing, holding, near`). |
""",
    },
    "Image similarity": {
        "images": [],
        "steps_md": """
**When to use:** Finding duplicate or near-duplicate photos in a set using DINOv3 visual embeddings before running batch edits.

### Step-by-step method

1. Pick a **Backbone** and upload 2 or more images.
2. Adjust **Rank by** and **Most similar first** to control ordering.
3. Click **Compare the images**.

**Outputs & hand-off:** **Cosine similarity (1 = the same picture)** heatmap, **Most similar pairs** list, and downloadable **Matrix as CSV**. Send selected unique frames to **Prep & Mask** or **Batch photo prep**.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| Fewer than 2 images | Comparison needs at least two images. | Upload 2 or more images and click **Compare the images** again. |
""",
    },
    "Few-shot classify": {
        "images": [],
        "steps_md": """
**When to use:** Sorting new photos into your own custom categories using just a few labeled reference images per class (no training run required).

### Step-by-step method

1. Choose a **Backbone** and upload example photos per class under **More images, by class** (e.g., `clean_front` vs `needs_edit`).
2. Drop the query photo into **Image to classify** and set **Classes to show for the image**.
3. Click **Classify**.

**Outputs & hand-off:** Top matching class labels and confidence scores so operators can route photos directly to **Prep & Mask** or **Batch photo prep**.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| Missing examples for a class | Class folder/input empty. | Add at least one clear reference photo per class label under **More images, by class**. |
""",
    },
    "Photo culling": {
        "images": [],
        "steps_md": """
**When to use:** Grouping burst shots and near-duplicates, scoring sharpness/eyes-open, reviewing keepers, and exporting a curated zip archive.

### Step-by-step method

1. Upload a batch of photos, tune **Grouping threshold (inside a time block)** and **Time gap (seconds)**, and click **Group and pick keepers**.
2. Optionally enter a **Context prompt**, choose **Context method**, and click **Apply the prompt** to weight **Subject sharpness** and **Eyes open** scores.
3. Step through bursts with **Previous burst** / **Next burst**; click **Keep this frame instead** (or **Undo**) to override the suggested pick.
4. Click **Draw the map** to visualize clusters, **Caption the keepers** to draft descriptions, and **Prepare the report and the zip of keepers** to export.

**Outputs & hand-off:** Curated keeper report and downloadable `.zip`. Send winners to **Batch photo prep** or **Prep & Mask**.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| OpenCV Haar cascade unavailable | `opencv-python` 5+ omits Haar XML. | Install `opencv-python<5` or skip face-dependent metrics. |
| Large batch timeout | Too many full-resolution photos at once. | Split into smaller batches (e.g., 20–50 images). |
""",
    },
    "Face age": {
        "images": [],
        "steps_md": """
**When to use:** Fast CPU-only apparent-age estimation per detected face box (no GPU required) to help verify triage settings before batching.

### Step-by-step method

1. Upload a photo containing one or more upright faces.
2. Adjust **Margin around each face** if crops feel too tight or loose. If the photo is already a tight close-up (or OpenCV Haar is unavailable), tick **Whole image is one face (no detection; for a close selfie)**.
3. Click **Estimate the ages**.

**Outputs & hand-off:** Annotated face boxes and **Faces and ages** table. Apparent age is a rough triage signal, **not** an identity or clinical measurement.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `This OpenCV build (...) has no Haar face detector` | `opencv-python` 5+ installed. | Tick **Whole image is one face (no detection; for a close selfie)**, or install `opencv-python<5`. |
| `onnxruntime is not installed` | Missing CPU inference package. | Install `onnxruntime` and restart the app. |
""",
    },
    "Content & region check": {
        "images": [],
        "steps_md": """
**When to use:** Scoring whole images for dataset review (`Falconsai ViT`) and locating 18 body-region bounding boxes (`NudeNet v3.4` ONNX on CPU) with optional selective blurring before human review.

### Step-by-step method

1. Choose **Region detector** (`640m` for higher accuracy, `320n` for speed, or `Off` for whole-image score only).
2. Open **Settings ▾** to tune **Content score threshold (whole image)**, **Region threshold**, **Overlap threshold (IoU)**, **On the boxes**, and **Regions to blur (censored copy and, if asked, the batch gallery)**.
3. **Single image (`One image`):** upload an image and click **Check the image** to inspect the **Regions** and **Censored** tabs plus JSON output.
4. **Batch (`Batch (up to 200)`):** upload up to 200 images, optionally tick **Blur the chosen regions in the gallery**, and click **Check the batch**.

**Outputs & hand-off:** Boxed/blurred preview images, gallery **Sorted by content score, highest first**, results table, and downloadable **Results (CSV)**. Nothing is deleted automatically—review flagged items manually.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `OutOfMemoryError` | GPU classifier collided with Qwen/Ideogram. | Click **Free VRAM** in Live Console and re-run. |
| Detector download failed | GitHub/mirror rate-limit or offline host. | Switch **Region detector** to **Off** for whole-image score only, or retry later. |
""",
    },
    "Dataset": {
        "images": [],
        "steps_md": """
**When to use:** Creating, labeling, inspecting, splitting, validating, and exporting a YOLO-format dataset for custom fine-tuning in the **Train** tab.

### Step-by-step method

1. Click **Refresh** to list existing datasets, or enter a name and click **Create**. Define class labels and click **Save classes**.
2. Populate images via **Add to the dataset** or **Import and check** (existing YOLO archive).
3. Click **Auto-label** to generate initial bounding boxes, step through frames using **Previous** / **Next** to review labels, then click **Split train/val**.
4. Run **Check with Ultralytics** to verify folder structure and labels, then click **Export zip** to download.

**Outputs & hand-off:** Verified YOLO dataset ready for **Train** (and optional `.zip` export). Keep consent records separately—never commit private photos to public repos.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| Empty dataset / missing labels | No annotated images yet. | Add images, run **Auto-label** (or verify labels), then re-run **Check with Ultralytics**. |
""",
    },
    "Train": {
        "images": [],
        "steps_md": """
**When to use:** Fine-tuning a YOLO26 model on a validated dataset built in the **Dataset** tab, with live progress, validation metrics, and export.

### Step-by-step method

1. Click **Refresh** to load datasets/runs (or **Import** a saved dataset zip).
2. Configure **Start from**, **Size**, **Epochs**, **Image size**, **Batch (0 = auto)**, **Patience (epochs)**, **Freeze first layers**, **Optimizer**, and optional **Time limit (minutes, 0 = none)**.
3. Click **Train** and monitor metrics (click **Show the running job** if reconnecting, or **Stop after this epoch** for a clean early stop).
4. After training finishes, click **Validate** to evaluate metrics and **Export** to save the trained weights (then pick them via **Refresh** in **YOLO26**).

**Outputs & hand-off:** Best checkpoint weights, validation charts, and exported artifact ready for **YOLO26**.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `OutOfMemoryError` | Batch size or image size too large for GPU. | Lower **Batch (0 = auto)** or **Image size**, and click **Free VRAM** first. |
""",
    },
}


@lru_cache(maxsize=16)
def asset_data_uri(filename: str) -> str | None:
    """Return a base64 WebP data URI for a file inside ``guide_assets/``, or None."""
    name = str(filename or "").strip()
    if not name or "\x00" in name or "/" in name or "\\" in name or ".." in name:
        return None
    if Path(name).name != name:
        return None
    base = GUIDE_ASSETS_DIR.resolve()
    target = (base / name).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        return None
    encoded = base64.b64encode(target.read_bytes()).decode("ascii")
    return f"data:image/webp;base64,{encoded}"


def embed_webp_html(filename: str, alt: str, caption: str = "") -> str:
    """Render an inline base64 WebP figure (escaped) or a safe fallback note."""
    esc_alt = html.escape(str(alt or ""), quote=True)
    esc_caption = html.escape(str(caption or ""), quote=True)
    uri = asset_data_uri(filename)
    if uri is None:
        label = esc_caption or esc_alt or html.escape(str(filename), quote=True)
        return f'<div class="sl-guide-missing">Guide image unavailable: {label}</div>'
    cap_html = f"<figcaption>{esc_caption}</figcaption>" if esc_caption else ""
    return (
        f'<figure class="sl-guide-fig">'
        f'<img src="{uri}" alt="{esc_alt}" loading="lazy" />'
        f"{cap_html}</figure>"
    )


def render_as_is_banner() -> None:
    """Render the persistent top AS-IS / non-binding notice and expandable full legal text."""
    from tabs import consent_output

    summary_html = html.escape(AS_IS_SUMMARY, quote=True)
    consent_html = consent_output.consent_banner_html()
    gr.HTML(
        f'<div class="sl-as-is" role="note"><strong>Notice:</strong> {summary_html}{consent_html}</div>',
        container=False,
        padding=False,
    )
    with gr.Accordion(
        'Notice: Provided "AS IS" · Not Legally Binding (read before editing)',
        open=False,
    ):
        gr.Markdown(AS_IS_FULL_MD)


_LEGACY_TITLE_ALIASES = {
    "NSFW check": "Content & region check",
}


def guide_for_title(title: str) -> dict | None:
    """Look up built-in guide content for a ``ui.tool_header`` tab title."""
    key = str(title or "").strip()
    return TAB_GUIDES.get(_LEGACY_TITLE_ALIASES.get(key, key))


def render_tab_guide(title: str, details: str | None = None) -> None:
    """Render the unified closed guide/troubleshooting accordion for a tool tab."""
    guide = guide_for_title(title)
    if not details and guide is None:
        return
    with gr.Accordion("How to use this page · Guide & troubleshooting", open=False):
        if details:
            gr.Markdown(details)
        if guide:
            for filename, alt, caption in guide.get("images", ()):
                gr.HTML(
                    embed_webp_html(filename, alt, caption),
                    container=False,
                    padding=False,
                )
            steps_md = str(guide.get("steps_md") or "").strip()
            if steps_md:
                gr.Markdown(steps_md)
            errors_md = str(guide.get("errors_md") or "").strip()
            if errors_md:
                gr.Markdown(errors_md)
        gr.Markdown(_AS_IS_FOOTER_MD)
