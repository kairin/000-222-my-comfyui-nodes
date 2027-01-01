# Reconstruction, Obstruction Patching & 4× Upscaling: Open-Source Alternatives (`release-v-173`)

> [!CAUTION]
> **Notice: Provided "AS IS" — Not Legally Binding**
>
> This technical reference, its linked workflows, models, and code are provided **"AS IS"** and **"AS AVAILABLE"**, without warranty of any kind. Nothing here creates any legal obligation, warranty, endorsement, or binding relationship to any user or organisation. Users remain solely responsible for subject consent, PDPA/privacy compliance, verifying third-party model licenses before deployment, and visually reviewing every output.
>
> **Singapore ICA Passport Rule (Output 1):** Never submit AI-upscaled, donor-patched, symmetry-mirrored, or 3D-mesh-reconstructed faces for official ICA passport submissions. Reconstructed portraits are strictly for **non-passport** portrait or administrative records where explicitly consented and permitted. See the [Documentation hub](README.md) for all repository guides.

---

## 1. Can a 3D Graph Mesh Reconstitute Surface-Dented / Obstructed Features?

**Yes — as a structural guardrail, not as a standalone pixel generator.**

![Surface-dented crash-test dummy reconstruction workflow](images/home-staff-guide/guide_visual_reconstruct_dummy.png)

In the synthetic **dented crash-test dummy** training example above (no real people), four separate problems appear at once: (1) a huge **foreground dummy** dominates the selfie (`auto-crop` grabs it instead of the target dummy), (2) the target dummy sits farther back with lower pixel resolution, (3) a **blue calibration strap** crosses the lower mouth/jaw, and (4) the **right cheek panel is dented** at an angle.

A 3D graph mesh (such as Apache-2.0 **`google/GNM` v4**) helps reliably with:
- **Anatomical geometry constraints:** keeps nose bridge, cheekbones, jawline, eye sockets, and brows proportionally aligned when features are dented or tilted.
- **Occlusion-aware uncertainty (`sigmas` / `landmarks_variances`):** marks hidden/strapped landmarks so intact landmarks do not get dragged out of place.
- **Bilateral symmetry reconstitution:** mirrors the intact healthy half of the 3D mesh across the midline onto the dented/occluded half (`gnm_adapter.symmetrize_mesh_vertices()`).
- **Normal + Depth conditioning maps:** projects clean 3D surface orientation and distance maps that constrain downstream diffusion/inpainting passes (`ControlNet` / masked edits).

**What a 3D graph mesh CANNOT solve by itself:**
- **Missing surface texture behind heavy obstructions** (such as the blue calibration strap covering the lower jaw).
- **Extreme near-90° side-profile views**, where almost half the face is self-occluded.
- **Tiny background crops** without **2× / 4× upscaling** first.

**Recommended 2-stage pipeline (built into `Prep & Mask → Reconstruct & Patch`):**
1. **Manual crop** the target dummy/subject (skip the foreground selfie subject).
2. **2× / 4× upscale** the tiny crop (**CPU Lanczos** immediately, or **Kandinsky ImageSR 2.0** via ComfyUI).
3. **Coarse structural pre-edit strictly inside the mask (`0` diff outside):**
   - **Donor Patch Transfer** (align + flip + color-match a clean photo patch over an obstruction), or
   - **Healthy-Side Symmetry Mirror** (for unilateral dents or surface asymmetry; adjust **Midline X %** and **Head tilt deg** for angled heads).
4. **3D Graph-Mesh guide (`google/GNM` or canonical 3D fallback):** generate symmetrized **Normal + Depth** maps to guide anatomical shape.
5. **Low-denoise masked blend + Crop & Stitch:** send to **Qwen-Image 2.1** (`0×0` size match) or **Ideogram 4.6** (`Snapback ON`) and stitch back with **zero pixel drift outside the mask**.

---

## 2. Verified `google/GNM` v4 File Sizes & Live Colab CPU Results

Verified live on a Colab CPU runtime (`run-69fd12`, Python `3.13.18`, `2` CPUs, NumPy `2.4.6`, TensorFlow `2.22.0`, auto-released after check). All small Apache-2.0 files (~`202.3 MB` / `193.0 MiB` total) are staged privately under `My Drive/colab-data/qwen-models/lab-models/gnm/` with a private `gnm_urls.txt` manifest:

| Model / Artifact | Exact Size | Storage Tier | Live Colab CPU Verification |
| --- | ---: | --- | --- |
| `v4_0/gnm_head.npz` | `53.8 MB` (`53,838,789 B`) | Google Drive (`lab-models/gnm/v4_0/`) | SHA-256 OK · `verts=(17821, 3)`, `tris=(35324, 3)`, `id=253`, `expr=383`, `joints=4`, `mirror_indices=True`, finite |
| `v4_0/gnm_body.npz` | `78.7 MB` (`78,725,750 B`) | Google Drive (`lab-models/gnm/v4_0/`) | SHA-256 OK · `verts=(37105, 3)`, `tris=(74000, 3)`, `id=352`, `expr=383`, `joints=64`, `mirror_indices=True`, finite |
| `v4_0/gnm_openxr_head.npz` | `33.6 MB` (`33,613,623 B`) | Google Drive (`lab-models/gnm/v4_0/`) | SHA-256 OK · `verts=(17821, 3)`, `tris=(35324, 3)`, `id=126`, `expr=68`, `joints=4`, `mirror_indices=True`, finite |
| `glr_edge_xxs` (`glr_head_small/model.tflite`) | `33.4 MB` (`33,359,088 B`) | Google Drive (`lab-models/gnm/glr_edge_xxs/`) | SHA-256 OK · `(1,448,448,3) uint8` → `landmarks_pixel (1,729,2)` + `landmarks_variances (1,729,1)` finite |
| `openxr_mapper` (`model.tflite`) | `2.71 MB` (`2,707,332 B`) | Google Drive (`lab-models/gnm/openxr_mapper/`) | SHA-256 OK · output `Identity (1,68) float32` finite |
| `glr_head_large/model.tflite` | `~1.59 GB` (`1,587,717,808 B`) | Ephemeral Colab disk | Listed in private manifest comments only |
| `gmr_head/model.tflite` | `~1.87 GB` (`1,872,660,656 B`) | Ephemeral Colab disk | Listed in private manifest comments only |

---

## 3. Insights from `gnm_prediction_demo.ipynb` & Reusable Models Already in This Repository

### From `google/GNM` (`gnm_prediction_demo.ipynb`, `#scrollTo=b254ced7`)
- **Multi-photo shared identity (`Scenario.SINGLE_PERSON_IMAGES`):** Google's demo jointly fits **one shared 3D identity vector** across several imperfect photos of the same subject while letting pose and expression vary per frame — ideal when you have multiple angled/partial snapshots.
- **CPU sliding-window detector (`SlidingWindowDetector`):** uses the tiny `glr_edge_xxs` (**33.4 MB**) model on CPU to detect small faces inside crowded frames without heavy GPU memory.
- **Optional JAX/Mitsuba split:** `FirstOrderFitter` (iterative multi-frame optimization) requires `jax`/`optax`, whereas feed-forward `GLR`, `GMR`, and `gnm_numpy` shape meshes run cleanly without Mitsuba, Dr.Jit, or LLVM.

### Reusable Models & Nodes Already Present in This Repository

| Package / Node | Source | How It Helps This Workflow |
| --- | --- | --- |
| **`DepthAnything V3`** (`spark_da3_nested`) | `node_library/geometry/spark_da3_nested` | Separates foreground selfie subject from background target subject by depth |
| **`SinglePosePerson`** | `node_library/geometry/comfy_single_pose_person.py` | Isolates a single person cleanly from multi-person group photos |
| **`Locate SAM Boxes` / `Locate Placement`** | `node_library/geometry/locate_sam_boxes`, `locate_placement` | Pair-box selection and placement masks for donor-patch alignment |
| **`SparkReferenceSheet`** | `custom_nodes/spark_reference_sheet` | Builds structured multi-view turnaround sheets (front/side/back) |
| **`Subject Review` & `Anatomy Tagger`** | `node_library/review/comfyui-subject-review`, `anatomy_tagger` | Batch approval queues and anatomy tagging before edits |
| **`Kandinsky ImageSR 2.0`** | `scripts/kandinsky_graph.py` (`9babb2e8`) | MIT 1-step 2×/4× DiT upscaler without text-encoder overhead |
| **`Florence-2` & `SeedVR2`** | Surveyed in [`docs/native-node-survey.md`](native-node-survey.md) | Auto-captioning obstructions to prompt SAM 3 (`Florence-2`, MIT) and Apache-2.0 restoration (`SeedVR2`) |

---

## 4. Open-Source Alternatives Matrix

### A. 3D Face / Head Mesh Reconstruction

| Project | License | Stack / Runtime | Strengths | Limits / Fit |
|---|---|---|---|---|
| **`google/GNM` (`gnm-v4`)** | **Apache-2.0** | PyTorch / NumPy / LiteRT (already integrated & CPU-verified) | 729-pt landmarks + uncertainty, 37K-vert body + `mirror_indices`, permissive license | Live `gmr_vit_large` fitting & ComfyUI node execution pending |
| **`3DDFA-V3`** (`wang-zidu/3DDFA-V3`) | Check repo + BFM model terms | PyTorch | Part Re-projection Distance Loss (PRDL) aligns eyes/mouth/nose tightly via semantic segmentation | Near-90° profiles remain hard; verify Basel Face Model licensing |
| **`DECA` / `EMOCA` / `MICA` / `SMIRK`** | Code research / **FLAME non-commercial (MPI)** | PyTorch | Expressive / metrical FLAME 3D head meshes | **Non-commercial/research license** on FLAME topology |

### B. 3D Hand & Body Pose / Mesh

| Project | License | Stack / Runtime | Strengths | Limits / Fit |
|---|---|---|---|---|
| **`YOLO26-pose` / `DWPose`** | **Apache-2.0** | Already integrated in Vision Lab (`tabs/yolo26.py`) | Fast 2D keypoints for arms, hands, head, body framing | Flat 2D; weaker on overlapping fingers |
| **`MeshGraphormer`** | **MIT** | PyTorch | Graph-transformer 3D hand/body mesh from single image | Older backbone; extra setup |
| **`HaMeR`** (`geopavlakos/hamer`) | **MIT** code + **MPI MANO** (non-commercial) | PyTorch | High-accuracy 3D hand mesh under occlusion | Requires separately licensed MANO model |
| **`WiLoR`** (`rolpotamias/WiLoR`) | Weights **CC-BY-NC-ND** | PyTorch / Ultralytics | Strong real-time in-the-wild 3D hand recovery | Non-commercial/no-derivatives weights |

### C. 4× Super-Resolution & Face Restoration

| Project | License | Stack / Runtime | Strengths | Limits / Fit |
|---|---|---|---|---|
| **`Kandinsky ImageSR 2.0`** | **MIT** (FLUX VAE Apache-2.0) | Native ComfyUI 0.50+ & `scripts/kandinsky_graph.py` (pinned `9babb2e8`) | 1-step 2×/4× DiT upscaler, no text encoder overhead, calibrated `creativity` (`0–8`), tiled VRAM control | Predicted detail is synthesized, not recovered; ~16 GB VRAM (or INT8/pruned 2.7B variants) |
| **`Real-ESRGAN` + `GFPGAN` v1.3** | **BSD-3-Clause** + **Apache-2.0** | PyTorch / ComfyUI | Fast, lightweight, permissive licenses; good for blurry/scanned photos | Can slightly drift identity on heavily damaged/occluded faces |
| **`CodeFormer`** (`sczhou/CodeFormer`) | **S-Lab License 1.0 (non-commercial)** | PyTorch | Explicit fidelity slider (`w`) trading sharpness vs identity | Non-commercial license; cannot invent obscured anatomy faithfully |
| **`SeedVR2`** (`ByteDance-Seed/SeedVR`) | **Apache-2.0** | PyTorch / ComfyUI (`ComfyUI-SeedVR2_VideoUpscaler`) | 1-step diffusion restoration for images/video | Heavy VRAM footprint |
| **CPU Lanczos + Unsharp Mask** | Built-in (`PIL`) | **CPU-only, instant** (`release-v-170`+) | Deterministic, zero hallucination, works without GPU/ComfyUI | Does not invent fine surface texture |

### D. Reference-Guided Obstruction Patching & Inpainting

| Project | License | Fit for Vision Lab | Strengths | Limits |
|---|---|---|---|---|
| **Vision Lab `Reconstruct & Patch` + `Qwen-Image 2.1` / `Ideogram 4.6`** | App Apache-2.0 / Qwen Apache-2.0 | **Built in (`release-v-170`+)** | Zero extra models; strict mask compositing (`0` diff outside mask); donor patch + symmetry mirror + Crop & Stitch | Requires manual mask & low-denoise blending review |
| **`AnyDoor`** | **Apache-2.0** | External ComfyUI option | Zero-shot reference object/region transfer with identity & detail pathways | Separate heavy weights |
| **`BrushNet`** | **Apache-2.0** | External ComfyUI option | Dual-branch plug-and-play inpainting preserving unmasked pixels tightly | SD1.5/SDXL ecosystems |
| **`FLUX.1 Fill` / `RealFill` / `TransRef`** | Varies (check per repo) | External research options | Strong reference-driven completion for complex holes | Higher compute / separate licensing |
| **`LaMa`** | **Apache-2.0** | Great for strap/rail/background erasure | Fast Fourier convolutions continue background textures cleanly | **Do not use for faces/eyes/mouths** (texture-only) |

---

## 5. Scenario Decision Matrix

| Real-World Photo Problem | Recommended Workflow | ICA Passport OK? |
|---|---|---|
| **Multi-subject selfie with foreground dummy/visitor + tiny background target** | Manual crop (`Left/Top/Right/Bottom %`) → **4× Upscale** (`Kandinsky` or CPU Lanczos) → mask straps/clutter → low-denoise edit (`Crop & Stitch`) | **NO** (too low-res / obstructed) |
| **Strap, sticker, or heavy obstruction covering lower face** | **Donor patch** from a clean prior photo (strictly inside mask, color-match ON) → optional 3D mesh guide → low-denoise blend (`Qwen`/`Ideogram`) | **NO** (generative/patched face) |
| **Dented cheek or unilateral surface asymmetry (dummy example)** | **Healthy-side symmetry mirror** (set **Midline X %** and **Head tilt deg** carefully for angled heads) strictly inside mask + **3D mesh guide** (`Normal + Depth`) → low-denoise blend | **NO** (non-passport only) |
| **Small, soft, or compressed old scan (unobstructed frontal)** | Crop cleanly → **Kandinsky ImageSR 2.0** (`creativity=0..1`) or CPU Lanczos | **NO** if AI-upscaled (`Kandinsky`); **YES** only if original unedited photo already meets ICA specs |
| **Clean, frontal, unobstructed portrait** | **`Batch photo prep` Output 1** (`400×514`, `generative_face_edit: False`, `ica_ready: True`) | **YES** (staff must still verify current ICA rules) |

---

*Note: Keep `scripts/colab_stage_pipeline.py` and `notebooks/consolidated_comfy_colab.ipynb` untouched when experimenting with new ComfyUI nodes — `tabs/reconstruction.py` mirrors the pinned `scripts/kandinsky_graph.py` schema cleanly without altering pinned SHA-256 manifests.*
