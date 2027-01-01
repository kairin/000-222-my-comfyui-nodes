# Reconstruction, Obstruction Patching & 4× Upscaling: Open-Source Alternatives (`release-v-170`)

> [!CAUTION]
> **Notice: Provided "AS IS" — Not Legally Binding**
>
> This technical reference, its linked workflows, models, and code are provided **"AS IS"** and **"AS AVAILABLE"**, without warranty of any kind. Nothing here creates any legal obligation, warranty, endorsement, or binding relationship to any user or organisation. Users remain solely responsible for resident consent, PDPA/privacy compliance, verifying third-party model licenses before deployment, and visually reviewing every output.
>
> **Singapore ICA Passport Rule (Output 1):** Never submit AI-upscaled, donor-patched, symmetry-mirrored, or 3D-mesh-reconstructed faces for official ICA passport submissions. Reconstructed portraits are strictly for **non-passport** administrative, will/estate, or care-record purposes where explicitly consented and permitted.

---

## 1. Can a 3D Graph Mesh Reconstitute Deformed / Obstructed Features?

**Yes — as a structural guardrail, not as a standalone pixel generator.**

A 3D graph mesh (such as Apache-2.0 **`google/GNM`**) helps reliably with:
- **Anatomical geometry constraints:** keeps nose bridge, cheekbones, jawline, eye sockets, and brows proportionally aligned when features are swollen, asymmetrically injured, or tilted.
- **Occlusion-aware uncertainty (`sigmas`):** marks hidden/masked landmarks (e.g., under an oxygen mask or nasal cannula) so intact landmarks do not get dragged out of place.
- **Bilateral symmetry reconstitution:** mirrors the intact healthy half of the 3D mesh across the facial midline onto the damaged/occluded half (`gnm_adapter.symmetrize_mesh_vertices()`).
- **Normal + Depth conditioning maps:** projects clean 3D surface orientation and distance maps that constrain downstream diffusion/inpainting passes (`ControlNet` / masked edits).

**What a 3D graph mesh CANNOT solve by itself:**
- **Missing identity and skin texture behind heavy medical gear** (e.g., full oxygen masks covering nose/mouth/chin in bedside selfies).
- **Extreme near-90° side-profile views**, where almost half the face is self-occluded.
- **Tiny background crops** (e.g., a patient sitting behind a foreground family visitor occupying only ~80 px of the frame) without upscaling first.

**Recommended 2-stage pipeline (built into `release-v-170` `Prep & Mask → Reconstruct & Patch`):**
1. **Manual crop** the resident (never auto-crop the largest face when a foreground visitor dominates the selfie).
2. **2× / 4× upscale** the tiny crop (**CPU Lanczos** immediately, or **Kandinsky ImageSR 2.0** via ComfyUI).
3. **Coarse structural pre-edit strictly inside the mask:**
   - **Donor Patch Transfer** (align + flip + color-match a clean photo patch over an obstruction), or
   - **Healthy-Side Symmetry Mirror** (for unilateral trauma/swelling).
4. **3D Graph-Mesh guide (`google/GNM` or canonical 3D fallback):** generate symmetrized **Normal + Depth** maps to guide anatomical shape.
5. **Low-denoise masked blend + Crop & Stitch:** send to **Qwen-Image 2.1** (`0×0` size match) or **Ideogram 4.6** (`Snapback ON`) and stitch back with **zero pixel drift outside the mask**.

---

## 2. Open-Source Alternatives Matrix

### A. 3D Face / Head Mesh Reconstruction

| Project | License | Stack / Runtime | Strengths | Limits / Fit |
|---|---|---|---|---|
| **`google/GNM` (`gnm-v4`)** | **Apache-2.0** | PyTorch / NumPy / LiteRT (already integrated in `tabs/gnm_adapter.py` & `GNMReconstruct`) | 729-pt landmarks, uncertainty `sigmas`, lightweight `glr_edge_xxs` (~33 MB), permissive commercial-safe license | Live weights opt-in; no JAX/Mitsuba needed for projection helpers |
| **`3DDFA-V3`** (`wang-zidu/3DDFA-V3`) | Check repo + BFM model terms | PyTorch | Part Re-projection Distance Loss (PRDL) aligns eyes/mouth/nose tightly via semantic segmentation | Near-90° profiles remain hard; verify Basel Face Model licensing |
| **`DECA` / `EMOCA` / `MICA` / `SMIRK`** | Code research / **FLAME non-commercial (MPI)** | PyTorch | Expressive / metrical FLAME 3D head meshes | **Non-commercial/research license** on FLAME topology — avoid for commercial/production care-home tools without license |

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
| **CPU Lanczos + Unsharp Mask** | Built-in (`PIL`) | **CPU-only, instant** (`release-v-170`) | Deterministic, zero hallucination, works without GPU/ComfyUI | Does not invent fine skin pores |

### D. Reference-Guided Obstruction Patching & Inpainting

| Project | License | Fit for Vision Lab | Strengths | Limits |
|---|---|---|---|---|
| **Vision Lab `Reconstruct & Patch` + `Qwen-Image 2.1` / `Ideogram 4.6`** | App Apache-2.0 / Qwen Apache-2.0 | **Built in (`release-v-170`)** | Zero extra models; strict mask compositing (`0` diff outside mask); donor patch + symmetry mirror + Crop & Stitch | Requires manual mask & low-denoise blending review |
| **`AnyDoor`** | **Apache-2.0** | External ComfyUI option | Zero-shot reference object/region transfer with identity & detail pathways | Separate heavy weights |
| **`BrushNet`** | **Apache-2.0** | External ComfyUI option | Dual-branch plug-and-play inpainting preserving unmasked pixels tightly | SD1.5/SDXL ecosystems |
| **`FLUX.1 Fill` / `RealFill` / `TransRef`** | Varies (check per repo) | External research options | Strong reference-driven completion for complex holes | Higher compute / separate licensing |
| **`LaMa`** | **Apache-2.0** | Great for tube/rail/background erasure | Fast Fourier convolutions continue background textures cleanly | **Do not use for faces/eyes/mouths** (texture-only) |

---

## 3. Scenario Decision Matrix

| Real-World Photo Problem | Recommended Workflow | ICA Passport OK? |
|---|---|---|
| **Family selfie with foreground visitor + tiny patient in bed** (like bedside phone snaps) | Manual crop (`Left/Top/Right/Bottom %`) → **4× Upscale** (`Kandinsky` or CPU Lanczos) → mask tubes/bed rails → low-denoise edit (`Crop & Stitch`) | **NO** (too low-res / obstructed) |
| **Oxygen mask, nasal cannula, or bandage covering lower face** | **Donor patch** from a clean prior photo of the same resident (strictly inside mask, color-match ON) → optional 3D mesh guide → low-denoise blend (`Qwen`/`Ideogram`) | **NO** (generative/patched face) |
| **Unilateral accident injury / swelling / asymmetry** | **Healthy-side symmetry mirror** (`Left → Right` or `Right → Left`) strictly inside mask + **3D mesh guide** (`Normal + Depth`) → low-denoise blend | **NO** (non-passport only) |
| **Small, soft, or compressed old scan (unobstructed frontal)** | Crop cleanly → **Kandinsky ImageSR 2.0** (`creativity=0..1`) or CPU Lanczos | **NO** if AI-upscaled (`Kandinsky`); **YES** only if original unedited photo already meets ICA specs |
| **Clean, frontal, unobstructed resident photo** | **`Batch photo prep` Output 1** (`400×514`, `generative_face_edit: False`, `ica_ready: True`) | **YES** (staff must still verify current ICA rules) |

---

*Note: Keep `scripts/colab_stage_pipeline.py` and `notebooks/consolidated_comfy_colab.ipynb` untouched when experimenting with new ComfyUI nodes — `tabs/reconstruction.py` mirrors the pinned `scripts/kandinsky_graph.py` schema cleanly without altering pinned SHA-256 manifests.*
