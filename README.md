# Vision Lab & ComfyUI Node Library

Colab-ready Gradio studio (**Vision Lab**, latest: `release-v-174`) and modular **ComfyUI node library** (117 node types in seven groups) for image generation, precision masking, crop-and-stitch editing, 3D mesh/upscale reconstruction, stage-batched portrait preparation, detection/segmentation, photo culling, and dataset training.

[Documentation hub](docs/README.md) · [Vision Lab Colab guide](docs/vision-lab.md) · [12-slide tools deck](docs/vision-lab-tools-slides.html) · [Visual operator guide](docs/home-staff-photo-guide.md) · [Reconstruction & alternatives](docs/reconstruction-alternatives.md) · [ComfyUI node catalog](node_library/README.md) · [Requirements ledger](docs/requirements-ledger.md) · [Contribute](CONTRIBUTING.md)

## Workflows at a glance

| Workflow | Entry point | What it does |
| --- | --- | --- |
| **Vision Lab (Colab Gradio UI)** | [`Vision_Lab_Full.ipynb`](Vision_Lab_Full.ipynb) / [`Vision_Lab_166_Preview.ipynb`](Vision_Lab_166_Preview.ipynb) | Full-width, password-protected Gradio 6 studio with `Qwen-Image 2.1`, `Ideogram 4.6 dev`, `YOLO26`, `SAM 3`, similarity/culling, face-age check, `Content & region check`, dataset builder, and training tabs. |
| **llama.cpp (Colab GPU)** | [`llama-cpp-colab.ipynb`](colab-llama-cpp/llama-cpp-colab.ipynb) | Downloads Hugging Face GGUFs into Colab VM storage, starts CUDA `llama-server`, and provides a password-protected prompt editor plus vision batches of up to 100 images. Each image gets a detailed copy-ready prompt and a Vision Lab-style Drive output folder with image, `.md`, and `.json` sidecars. |
| **Prep, Masking & Reconstruction** | **Photo tray** + **Prep & Mask** tab inside Vision Lab | Upload once and send anywhere: `Crop & Face Frame`, `Paint Mask`, `SAM 3 Auto-Mask`, `Model Preview`, `Body Parts & Crop-Stitch` (zero drift outside mask), and `Reconstruct & Patch` (donor patch, symmetry mirror, `google/GNM` v4 3D mesh Normal + Depth guide, and `Kandinsky ImageSR 2.0` 4× upscale). |
| **Stage-Batched Portrait Prep** | **Generate → Batch photo prep** tab inside Vision Lab | Explicit consent gate (Colab Step 2 right after Drive mount or in-app checkbox), stage-batched VRAM release (`YOLO26` → `Face age` → `Content & region check` review queue → `SAM 3` segmentation → non-generative `400×514` Singapore ICA framing crop → optional face-protected attire/multi-view generation). |
| **Dated/UUID Outputs & Sidecars** | Automatic in `app.py`, `ideogram.py`, and `batch_photo_pipeline.py` | Every generated image saves inside its own `YYYY-MM-DD_HHMMSS_Day_<tool>_<uuid8>/` folder with `<stem>.png`, `<stem>.md`, and `<stem>.json` sidecars recording SHA-256, parameters, and consent confirmation metadata. |
| **ComfyUI Node Library** | [`node_library/install.py`](node_library/README.md) | 117 local custom node types across seven groups (`encoding`, `language`, `generation`, `captioning`, `review`, `geometry`, `metadata`), with **Node details** inspection panel and Spark text-encoder offload. |
| **Consolidated ComfyUI + Kandinsky Colab** | `notebooks/consolidated_comfy_colab.ipynb` | Single Drive-backed ComfyUI notebook with Kandinsky ImageSR 2.0 integration ([integration guide](docs/kandinsky-colab-integration.md)). |
| **Durable Operator Workflows** | `scripts/dbos_workflows.py` | Self-hosted DBOS (local PostgreSQL or SQLite; no DBOS Cloud) for staged Colab runs, Drive tree migration, live ComfyUI windows, and Spark benchmarks. |

## Vision Lab quick start (Google Colab)

1. Open [Vision_Lab_Full.ipynb](Vision_Lab_Full.ipynb) on a GPU runtime (L4 or A100 recommended) and configure Colab secrets `HF_TOKEN` and `QWEN_APP_PASSWORD`. For a CPU-only UI walkthrough with no downloads, open [Vision_Lab_166_Preview.ipynb](Vision_Lab_166_Preview.ipynb).
2. **Step 0 — Release selector:** `Run all` picks the newest stable `release-v-*` tag (currently **`release-v-174`**). Frozen tags **`release-v-166`** through **`release-v-173`** remain available for rollback.
3. **Step 2 — Mount Google Drive & optional consent:** Mounts `MyDrive/ComfyUI/`. Optionally set `CONSENT_OBTAINED = True` (plus `CONSENT_OPERATOR` and `CONSENT_NOTE`) to record `consent.md` + `consent.json` under `MyDrive/ComfyUI/outputs/_consent/`, pre-check consent in **Batch photo prep**, and attach the consent record to every generated image's `.md` + `.json` sidecars.
4. **Step 9 — Launch Gradio:** Open the password-protected `gradio.live` link as user `qwen`. Generated images go to `MyDrive/ComfyUI/outputs/<YYYY-MM-DD_HHMMSS_Day_<tool>_<uuid8>>/` and upload/stage history goes to `MyDrive/ComfyUI/Photos/`.

> **Singapore ICA Passport rule (Output 1):** Use **only** the non-generative `400×514` framing crop (`generative_face_edit: False`). Never submit AI-edited, upscaled, patched, mirrored, or mesh-reconstructed faces for official ICA passport submissions.

## Install your first ComfyUI node

You need ComfyUI, Git, and [uv](https://docs.astral.sh/uv/). The inventory covers ComfyUI 0.48.2 on Linux.

1. Clone the repository.

   ```bash
   git clone https://github.com/kairin/000-222-my-comfyui-nodes.git
   ```

2. Open the repository directory.

   ```bash
   cd 000-222-my-comfyui-nodes
   ```

3. Replace the example path with the directory that contains your ComfyUI installation.

   ```bash
   export COMFYUI_DIR="/path/to/ComfyUI"
   ```

4. Preview the installation.

   ```bash
   uv run --no-project python node_library/install.py "$COMFYUI_DIR/custom_nodes" spark_downscale_1536
   ```

5. If the paths are correct, install the package.

   ```bash
   uv run --no-project python node_library/install.py "$COMFYUI_DIR/custom_nodes" spark_downscale_1536 --apply
   ```

6. Restart ComfyUI, search for **Downscale Longest Side to 1536**, connect **Load Image** → **Downscale Longest Side to 1536** → **Preview Image**, and run the workflow.

The node keeps the aspect ratio and reduces the longest side to 1536 pixels if necessary without enlarging smaller images.

### Choose a package

Replace `spark_downscale_1536` in both commands with a package name or a group name. The installer includes **Node details**. It does not install model weights or Python dependencies.

| Group | Tasks |
| --- | --- |
| [encoding](node_library/README.md#encoding) | Encode prompts on Spark or load a local encoder. |
| [language](node_library/README.md#language) | Rewrite prompts with llama.cpp and compare model times. |
| [generation](node_library/README.md#generation) | Select a provider and prepare reference images for Seedream. |
| [captioning](node_library/README.md#captioning) | Organize photos and write captions for a folder. |
| [review](node_library/README.md#review) | Review subject images and export datasets. |
| [geometry](node_library/README.md#geometry) | Resize images, estimate depth, and prepare masks. |
| [metadata](node_library/README.md#metadata) | Find models and save generation settings with images. |

Some providers send images to external services and charge fees. Read the [package requirements](node_library/README.md#compatibility-and-consolidation) before using an external provider.

## Inspect a node

Right-click a library node and select **Node details**. The panel shows settings, input connections, output types, and activity in the current browser tab.

![Spark Text Encode shows the GB10 device, Magic Prompt adapter, processing time, tensor dimensions, and response size.](docs/images/spark-encoder.png)

In this example, Spark returned 72.3 MiB of data. The Spark offload baseline uses standard upstream `llama.cpp` interfaces for planning/vision/chat and native `SparkTextEncode` (`custom_nodes/spark_text_encoder`, port `18246`) for conditioning. The patched `llama.cpp` Ideogram route is optional and experimental — see the [Ideogram llama.cpp guide](docs/ideogram-llama.md) and [distributed encoding spec](specs/010-distributed-encoding/spec.md).

## Documentation & storage

Start at the **[Documentation hub (`docs/README.md`)](docs/README.md)** for the full indexed map of Vision Lab guides, node library references, model/provider guides, and verification ledgers.

- **Colab & Google Drive layout:** [docs/colab.md](docs/colab.md) (all writes stay under `MyDrive/ComfyUI/`; URL lists remain private)
- **Visual operator guide & printable bundle:** [docs/home-staff-photo-guide.md](docs/home-staff-photo-guide.md) · [docs/home-staff-photo-guide.zip](docs/home-staff-photo-guide.zip)
- **ComfyUI + Kandinsky Colab:** [docs/kandinsky-colab-integration.md](docs/kandinsky-colab-integration.md) (regenerate `notebooks/consolidated_comfy_colab.ipynb` with `scripts/build_consolidated_colab.py`)
- **Optional CLI image generator:** [docs/cli-image.md](docs/cli-image.md) · **Seedream setup:** [docs/seedream.md](docs/seedream.md)
- **Runtime modules & known limitations:** [docs/colab-runtime-modules.md](docs/colab-runtime-modules.md) · [docs/colab.md#known-failures](docs/colab.md#known-failures)

## Sources, licenses & notice

See [UPSTREAMS.tsv](UPSTREAMS.tsv) for original projects and pinned revisions. Each component retains its own license (for example, the [Depth Anything V3 adapter license](node_library/geometry/spark_da3_nested/LICENSE)). This repository has no single license for all components.

> **Provided "AS IS" — Not Legally Binding:** This repository, its notebooks, workflows, outputs, and documentation are provided **"AS IS"** and **"AS AVAILABLE"**, without warranty of any kind, express or implied. Users and organisations are solely responsible for obtaining valid consent, complying with applicable privacy/data-protection laws (including Singapore PDPA), checking official agency specifications, and inspecting every output before use.
