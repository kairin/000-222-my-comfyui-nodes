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
    "Confirm resident consent before editing. "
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
between the authors, maintainers, or contributors and any user, care home, organisation, resident,
or third party.

Each user and organisation uses this tool strictly **at their own risk** and bears sole responsibility for:
- Obtaining valid consent from the resident or authorised representative before uploading, cropping, or editing any photo.
- Complying with applicable privacy, data-protection, and healthcare confidentiality laws (including the Singapore Personal Data Protection Act, PDPA).
- Verifying current official rules of every receiving agency (including ICA Singapore passport photo specifications) before submitting any image.
- Visually inspecting and approving every output before use, submission, or distribution.

**Singapore Passport rule (Output 1):** Use **only** the non-generative `400×514` passport crop
(`generative_face_edit: False`). **Never** submit AI-edited faces, clothing swaps, or generated side/back
views for official ICA passport submissions.
"""

_AS_IS_FOOTER_MD = (
    '---\n*Provided **"AS IS"** without warranty — not legally binding. '
    "Confirm resident consent and inspect every output before use.*"
)

_MASK_STRIP = (
    "guide_visual_masks.webp",
    "Visual mask guide showing white replace regions, black protected face region, magenta overlay, and red removal outline",
    "White = replace / edit · Black = protect / keep safe (always keep the face black for attire swaps) · Magenta = swap overlay · Red = removal outline.",
)

_CROP_STITCH_STRIP = (
    "guide_visual_crop_stitch.webp",
    "Crop and stitch sequence zooming into the masked patch and stitching back with zero pixel change on the resident's face",
    "Crop & Stitch zooms into the masked patch (×32 aligned) and stitches the refined result back while keeping pixels outside the mask untouched (face diff = 0).",
)

_PASSPORT_ATTIRE_STRIP = (
    "guide_visual_passport_attire.webp",
    "Batch photo prep visual example showing non-generative 400x514 ICA passport crop, boxed review preview, and face-protected attire mask",
    "Output 1 is strictly non-generative (ICA 400×514 crop). Flagged photos wait blurred/boxed in the Review queue with a face-protected attire mask.",
)

_RECONSTRUCT_DUMMY_STRIP = (
    "guide_visual_reconstruct_dummy.webp",
    "Four-panel deformed crash-test dummy example showing manual crop skipping a foreground selfie dummy, 4x upscale with magenta mask on dent and strap, symmetry mirror with zero diff outside mask, and 3D mesh normal and depth guide",
    "Training mannequin example (no real humans or medical imagery): 1. Manual crop skipping foreground dummy · 2. 4× upscale + mask dent/strap · 3. Symmetry mirror / donor patch (outside diff = 0) · 4. 3D mesh Normal + Depth guide.",
)

TAB_GUIDES: dict[str, dict] = {
    "Prep & Mask": {
        "images": [_MASK_STRIP, _CROP_STITCH_STRIP, _RECONSTRUCT_DUMMY_STRIP],
        "steps_md": """
### How to select an area & build a replacement mask

| Mask / overlay | Meaning | When to use |
| --- | --- | --- |
| **White** (binary mask) | **Replace / Edit** | Shirt, jacket, background, calibration strap, dent, tattoo, or clutter |
| **Black** (binary mask) | **Protect / Keep safe** | Always keep the subject's **face & head black** during attire edits |
| **Magenta overlay** (`Model Preview`) | Exact swap region | Clothing swaps, face/head swaps, selective edits |
| **Red inner outline** (`Model Preview`) | Exact removal outline | Removing straps, stickers, necklaces, watches, dents, or objects |

**Step-by-step workflow:**
1. **Frame the photo (`Crop & Face Frame`):** click **Auto-crop face (min 256 px)**, or drag **Left / Top / Right / Bottom %** and click **Apply crop**. Use **Target ratio** + **Pad / Crop** → **Apply aspect** until the status bar shows `Qwen: OK (×32) | Ideogram: OK`.
2. **Paint a mask (`Paint Mask`):** click **Load prepared image into mask canvas**, brush **only** over the area to replace (leave intact features unpainted), then click **Apply painted mask**.
3. **Refine edges:** set **Expand/Shrink px** to `+8` to `+16` and click **Refine mask** for a smooth blending margin. Use **Invert mask** if you painted the area to *keep* by mistake, or **Clear mask** to restart.
4. **Verify (`Model Preview`):** pick **Magenta overlay** (swap), **Red outline** (removal), or **Mask only**, then click **Update preview**.
5. **Small-area edits (`Body Parts & Crop-Stitch`):** isolate a part or keep your painted mask → click **Crop for refinement** → keep **Set Qwen output to 0×0** checked → click **Send to Qwen (Scene + Mask)** → upload the edited patch into **Refined patch** → click **Stitch refined back**.
6. **Obstructed / tiny / deformed photos (`Reconstruct & Patch` — crash-test dummy example, non-passport only):**
   - When a **foreground dummy/person** dominates a selfie, **do not rely on Auto-crop face** — crop the target subject manually with **Left / Top / Right / Bottom %** first.
   - Enlarge the tiny crop **2× or 4×** (**CPU Lanczos** immediately, or **Kandinsky ImageSR 2.0** via `COMFY_URL` / **Export Kandinsky 4× ComfyUI JSON**).
   - Patch a crossing strap or surface obstruction with **Apply donor patch inside mask**, or mirror the intact cheek onto a dented panel with **Mirror healthy side inside mask** (adjust **Midline X %** for angled heads; unmasked pixels stay bit-identical).
   - Generate a symmetrized **Normal + Depth** 3D graph-mesh guide (`google/GNM` v4 Head/Body when staged on Drive/Colab, or canonical 3D face fallback). Companion ComfyUI nodes in this repo (`DepthAnything V3`, `Florence-2`, `SinglePosePerson`, `SparkReferenceSheet`) can assist with depth isolation and multi-view prep.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `Horizontal crop bounds must satisfy 0 <= Left < Right <= 100.` | Crop sliders crossed over. | Set `Left %` smaller than `Right %` (and `Top %` smaller than `Bottom %`). |
| `Brush over the target area on the mask canvas first.` | No brush strokes detected. | Click **Load prepared image into mask canvas**, paint the target region, then click **Apply painted mask**. |
| `Run 'Crop for refinement' first so stitch geometry is recorded.` | Stitch clicked before cropping. | Build a mask and click **Crop for refinement** first; keep the browser session open. |
| `COMFY_URL is not configured for Kandinsky ImageSR 2.0` | No live ComfyUI endpoint connected. | Use **CPU Lanczos (immediate)**, open **Export Kandinsky 4× ComfyUI JSON**, or set `COMFY_URL`. |
| `No face detected.` | Face too angled, occluded, or small. | Crop manually with the percentage sliders, then 4× upscale in **Reconstruct & Patch**. |
| `Google GNM (...) is not installed` / `SAM 3 is not available` | Optional weights or GPU not loaded. | Use **Paint Mask** manually or the canonical 3D mesh guide fallback, or switch to a GPU runtime with weights. |
""",
    },
    "Batch photo prep": {
        "images": [_PASSPORT_ATTIRE_STRIP, _RECONSTRUCT_DUMMY_STRIP],
        "steps_md": """
### Processing multiple subjects in 1 stage-batched pass

1. **Confirm consent first:** you can submit consent once in **Colab Step 2** right after mounting Google Drive (this pre-checks the box here and writes a Drive consent record), or tick **Patient consent confirmed for photo cropping and administrative editing** manually (processing fails closed without it).
2. **Upload photos:** drop one or more photos into **Upload patient photos (batch)**.
3. **Check triage rules:**
   - **Minimum target age** (default `55`, hard safety floor `18`) ignores younger bystanders in group shots.
   - Keep **Isolate single qualifying elderly subject** unless you want all multi-person photos held for review.
   - Keep **Flag & segment unclothed/exposed anatomy for human review before editing** checked.
4. **Pick outputs:** Output 1 (**SG ICA `400×514` passport**) is **strictly non-generative**. Low-resolution (`< 120 px`) or lower-face obstructed photos (like the calibration strap on the training crash-test dummy) are automatically flagged `ica_ready: False` and quarantined as `review_required`. Outputs 2–4 (upper-body attire cleanup, side views, full-body views) run only after triage/approval.
5. **Run Pass 1:** click **Run batch pass (Triage → Segment → Passport)**. Each stage runs across the whole batch and releases its model before loading the next stage. Every output image is saved inside its own `YYYY-MM-DD_HHMMSS_Day_<stage>_<uuid8>/` folder with `.md` and `.json` sidecar files recording the consent confirmation.
6. **Review flagged items:** inspect blurred/boxed previews in **Review queue**, or click **Open first flagged item in Prep & Mask →** to manually crop, 4× upscale, and repair non-passport copies in **Reconstruct & Patch**. Tick approved IDs and click **Generate outputs for approved items (Stage 3)**.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `Patient consent must be confirmed before running batch photo processing.` | Consent box unchecked. | Verify subject/representative consent, tick the box (or confirm in Colab Step 2 before launching), and re-run. |
| `Face crop too small` / `Possible lower-face obstruction detected` | Subject is tiny in background or lower face is obstructed (e.g., dummy strap example). | Do **not** submit as an ICA passport photo. Open in **Prep & Mask** → manual crop → 4× upscale → **Reconstruct & Patch** for non-passport records only. |
| `Exposed anatomy flagged for review` | Detector spotted exposed skin above threshold. | Inspect blurred/boxed preview in **Review queue**; approve for `attire_prepass` or adjust mask in **Prep & Mask**. |
| `Select at least one item to approve for Stage 3` | No IDs ticked in approval list. | Tick the reviewed item ID(s) before clicking **Generate outputs for approved items (Stage 3)**. |
| `Out of memory` / GPU busy | Another large model holds VRAM. | Run **Free VRAM** in the Live Console, leave dry-run on to check triage first, or reduce batch outputs. |
""",
    },
    "Qwen-Image 2.1": {
        "images": [_MASK_STRIP],
        "steps_md": """
### Editing with masks & references (Qwen-Image 2.1)

1. **Upload once:** use **Photo tray** above or prepare the photo in **Prep & Mask** first (for multi-subject scenes like the crash-test dummy selfie, manually crop & 4× upscale first).
2. **Keep dimensions matched:** when editing a cropped patch, strap removal, or dent repair, click **Match Image 1 size (0×0)** inside **Settings** (or leave **Set Qwen output to 0×0** checked when sending from **Prep & Mask**).
3. **Check mask recipe:** selective swap LoRAs expect a **magenta overlay** mask; removal LoRAs expect a **red inner outline** mask. Keep intact face regions unpainted (black) for clothing or patch edits.
4. **Pick LoRAs carefully:** stacking more than 4 LoRAs often degrades quality. Switching models reloads weights (a couple of minutes).
5. **Save & inspect:** each output is saved inside its own `YYYY-MM-DD_HHMMSS_Day_qwen_<uuid8>/` folder with `.md` and `.json` sidecar files (including any Colab Step 2 consent record; see the **Status** box for path). Use **Send this image to** below the result to pass it to **Prep & Mask**, **NSFW check**, or an optional **Kandinsky ImageSR 2.0** / `SparkReferenceSheet` workflow.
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
### Quick steps (Ideogram 4.6 dev)

1. **Text-to-image:** write a clear prompt and click **Generate**. Leave **Guidance** at `1` unless adding a negative prompt.
2. **Edits / identity consistency:** 1–5 clean head-and-shoulders refs on a plain backdrop work best (app caps at 6). Use **Prep & Mask** first to crop/pad Image 1 (min 256 px, max 6:1 ratio) or apply a donor/symmetry pre-patch (e.g., removing the strap on the crash-test dummy example).
3. **Preserve identity:** keep **Snapback ON** for targeted edits and end your prompt with an explicit keep clause (e.g., *"keep exact head shape, markers, lighting, and background"*).
4. **One big model at a time & isolated outputs:** running Ideogram automatically unloads Qwen-Image from GPU memory (and vice versa). Every saved image goes into its own `YYYY-MM-DD_HHMMSS_Day_ideogram_<uuid8>/` folder with `.md` and `.json` sidecar files including the active consent record.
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
### Quick steps (YOLO26)

1. Choose **Task** (`detect`, `segment`, `pose`, `obb`, `classify`) and model size (`n` fastest, `x` most accurate).
2. Upload an image (or video in the Video tab) and click **Run**.
3. Use `pose` to inspect 17 body keypoints before cropping hands/limbs in **Prep & Mask**. Companion ComfyUI node **`SinglePosePerson`** helps isolate one subject in multi-person scenes, and **`google/GNM` v4 Body** (`gnm_body.npz`) provides a 64-joint 3D scaffold.
4. Click **Send this image to** under the result to continue in another tool.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `Pick a task` | Invalid task/size combination. | Select a listed task and model size from the dropdowns. |
| Missing weights download failure | Network or Drive path unavailable. | Verify internet access and `LAB_SMALL_MODELS_DIR` mount, then retry. |
""",
    },
    "SAM 3 · Ultralytics": {
        "images": [],
        "steps_md": """
### Quick steps (SAM 3 · Ultralytics)

1. Upload an image and pick prompt mode: text phrase (e.g., `shirt`, `strap`, `dent`, `hand`, `person`), example box, click point, or YOLO26 box.
2. Adjust detection threshold if too much or too little is selected. Tip: companion repo node **`Florence-2`** / **`Locate SAM Boxes`** can auto-describe obstructions to generate prompts.
3. For manual mask touch-ups (painting, expanding, inverting, or Crop & Stitch), open the image in **Prep & Mask**.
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
### Quick steps (Concept segmentation)

1. Upload an image and type one concept phrase (e.g., `glasses`, `necklace`, `calibration strap`).
2. Run segmentation to outline every matching region in the image.
3. For face-protected attire masks or Crop & Stitch editing, switch to **Prep & Mask**.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| Empty mask / no matches | Phrase too specific or threshold too high. | Simplify the phrase (e.g., `shirt`) and lower the confidence threshold. |
| Missing SAM 3 weights | Model not downloaded or GPU unavailable. | Check `HF_TOKEN` / GPU session, or use **Prep & Mask → Paint Mask**. |
""",
    },
    "Multiclass segmentation": {
        "images": [],
        "steps_md": """
### Quick steps (Multiclass segmentation)

1. Upload an image and enter comma-separated class names (e.g., `face, shirt, hand, background`).
2. Run to preview each class outlined in its own colour.
3. Switch to **Prep & Mask** when you need a single binary white/black replacement mask.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| No classes detected | Blank class list or high threshold. | Enter 1–5 plain nouns separated by commas and lower threshold. |
| Missing SAM 3 weights | Weights or GPU absent. | Switch to GPU session with SAM 3 access, or use **Paint Mask**. |
""",
    },
    "Relations": {
        "images": [],
        "steps_md": """
### Quick steps (Relations)

1. Upload an image to detect objects and rank open-vocabulary relationships between them.
2. Adjust object/relation limits to inspect who is holding, wearing, or next to what.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `OutOfMemoryError` | Heavy model still in VRAM. | Click **Free VRAM** in Live Console and rerun. |
""",
    },
    "Image similarity": {
        "images": [],
        "steps_md": """
### Quick steps (Image similarity)

1. Upload multiple photos to compare them using DINOv3 visual embeddings.
2. Inspect the similarity matrix and closest pairs to spot duplicate or near-duplicate resident photos before batching.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| Fewer than 2 images | Comparison needs at least two images. | Upload 2 or more images and click run again. |
""",
    },
    "Few-shot classify": {
        "images": [],
        "steps_md": """
### Quick steps (Few-shot classify)

1. Provide a few labeled example photos per class (for example, `passport_ready` vs `needs_edit`).
2. Upload new images to sort them automatically against your examples.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| Missing examples for a class | Class folder/input empty. | Add at least one clear reference photo per class label. |
""",
    },
    "Photo culling": {
        "images": [],
        "steps_md": """
### Quick steps (Photo culling)

1. Upload a batch of burst or near-duplicate photos.
2. Review the grouped frames, sharpness/quality scores, and suggested best pick before sending winners to **Prep & Mask** or **Batch photo prep**.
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
### Quick steps (Face age)

1. Upload a photo containing one or more upright faces (runs on CPU via ONNX, no GPU needed).
2. Read the approximate apparent age per detected face box. Note: apparent age is a rough triage signal, **not** an identity or medical measurement.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `This OpenCV build (...) has no Haar face detector` | `opencv-python` 5+ installed. | Tick **Whole image is one face** in Settings for a close portrait, or install `opencv-python<5`. |
| `onnxruntime is not installed` | Missing CPU inference package. | Install `onnxruntime` and restart the app. |
""",
    },
    "NSFW check": {
        "images": [],
        "steps_md": """
### Quick steps (NSFW check)

1. Upload one image or a batch (up to 200) to get both the whole-image score and **NudeNet v3.4 anatomy region boxes** (18 body-part classes).
2. Choose **NudeNet 640m** for higher accuracy or **320n** for speed.
3. Selected exposed regions can be blurred into a censored review copy before human review.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `OutOfMemoryError` | GPU classifier collided with Qwen/Ideogram. | Click **Free VRAM** in Live Console and re-run. |
| Detector download failed | GitHub/mirror rate-limit or offline host. | Switch detector to **Off** for whole-image score only, or retry later. |
""",
    },
    "Dataset": {
        "images": [],
        "steps_md": """
### Quick steps (Dataset)

1. Add images to build a YOLO-format dataset.
2. Auto-label with YOLO26 or SAM 3, review bounding boxes carefully, then split into train/val sets.
3. Keep resident consent records separately — never commit private photos to public repos.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| Empty dataset / missing labels | No annotated images yet. | Add images and generate or verify at least one label before exporting. |
""",
    },
    "Train": {
        "images": [],
        "steps_md": """
### Quick steps (Train)

1. Select a prepared dataset from the **Dataset** tab.
2. Pick base model size, epochs, and image size, then start fine-tuning with live progress.
3. Stop early if loss diverges or GPU memory approaches capacity.
""",
        "errors_md": """
### Common messages & fixes

| Message / Alert | What it means | Action to take |
| --- | --- | --- |
| `OutOfMemoryError` | Batch size or image size too large for GPU. | Lower batch size or image resolution, and click **Free VRAM** first. |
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


def guide_for_title(title: str) -> dict | None:
    """Look up built-in guide content for a ``ui.tool_header`` tab title."""
    return TAB_GUIDES.get(str(title or "").strip())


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
