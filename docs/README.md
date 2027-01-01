# Documentation Hub

Single index for all guides, workflow references, model/provider notes, and verification ledgers in this repository. Return to the [repository overview](../README.md).

## End-to-End Vision Lab Workflow

```mermaid
flowchart LR
    A["Colab Step 0–1<br/>Release Pin & GPU Check"] --> B["Colab Step 2<br/>Drive Mount + Optional Consent"]
    B --> C["Colab Step 9<br/>Password-Protected Gradio UI"]
    C --> D["Photo Tray & Prep/Mask<br/>Crop, Mask, Crop-Stitch, Reconstruct"]
    C --> E["Batch Photo Prep<br/>Triage → Review → Segment → Passport"]
    D --> F["Generate / Edit<br/>Qwen-Image 2.1 or Ideogram 4.6"]
    E --> G["Isolated Output Folder<br/>YYYY-MM-DD_HHMMSS_Day_tool_uuid8/"]
    F --> G
    G --> H["image.png + .md + .json Sidecars<br/>(SHA-256 + Consent Record)"]
```

---

## 1. Vision Lab (Colab & Gradio UI)

| Document | Purpose |
| --- | --- |
| [vision-lab.md](vision-lab.md) | Full Colab launch, `release-v-166`..`release-v-174` version selection & rollback, Drive storage layout, and run verification. |
| [vision-lab-tools-slides.html](vision-lab-tools-slides.html) | Interactive 12-slide keyboard-navigable & printable deck covering every Vision Lab tool tab with crash-test dummy references. |
| [home-staff-photo-guide.md](home-staff-photo-guide.md) | Step-by-step visual operator guide: Photo Tray, manual/auto masking, Crop & Stitch, crash-test dummy visual strips, Batch photo prep, and exact-button tool tables. |
| [home-staff-photo-guide.zip](home-staff-photo-guide.zip) | Offline printable bundle (`DISCLAIMER.txt`, Markdown, printable HTML, `vision-lab-tools-slides.html`, and all 8 visual strips/screenshots). |
| [reconstruction-alternatives.md](reconstruction-alternatives.md) | 3D graph-mesh reconstruction (`google/GNM` v4 live CPU verification), Kandinsky ImageSR 2.0 4× upscale, `gnm_prediction_demo.ipynb` (`#scrollTo=b254ced7`) takeaways, and open-source alternatives. |
| [colab.md](colab.md) | Google Drive folder map (`MyDrive/ComfyUI/`), SHA-256 photo history, existing library migration, known failures, and acceptance checks. |
| [DESIGN.md](../qwen-image-gradio/DESIGN.md) | Safelight UI design conventions for Vision Lab Gradio tabs. |
| [tabs/README.md](../qwen-image-gradio/tabs/README.md) | Module contract for adding or updating Vision Lab tabs. |

## 2. ComfyUI Node Library & Local Workflows

| Document | Purpose |
| --- | --- |
| [node_library/README.md](../node_library/README.md) | Full catalog of 117 node types in seven groups, installer commands, and compatibility notes. |
| [workflow.md](workflow.md) | Daily `comfygo` usage, workflow JSON diagnostics/patching, and local quality gates. |
| [architecture.md](architecture.md) | High-level architecture of the node library, shared runtime, and helpers. |
| [comfygo.md](comfygo.md) | CLI reference for managing local ComfyUI environments. |
| [development.md](development.md) | Contributor setup, testing conventions, and local verification workflow. |
| [maintenance.md](maintenance.md) | Maintenance routines, pin tracking, and housekeeping notes. |
| [native-node-survey.md](native-node-survey.md) | Survey of native ComfyUI nodes and surveyed upstream components (`Florence-2`, `SeedVR2`, depth/pose nodes). |
| [native-migration.md](native-migration.md) | Migration notes from custom wrappers to native ComfyUI V3 nodes. |
| [native-metadata.md](native-metadata.md) | Saving and inspecting generation metadata alongside ComfyUI outputs. |
| [integrated-subgraphs.md](integrated-subgraphs.md) | Reusable ComfyUI subgraph specifications and wiring notes. |
| [node-process-map.md](node-process-map.md) | Text map of node-to-process relationships (interactive HTML: [node-process-map.html](node-process-map.html)). |

## 3. Models, Providers & Sub-Workflows

| Document | Purpose |
| --- | --- |
| [model-library.md](model-library.md) | Canonical model layout, naming, and folder reconciliation. |
| [model-management.md](model-management.md) | Download, verification, and cache management notes. |
| [kandinsky-colab-integration.md](kandinsky-colab-integration.md) | Consolidated ComfyUI + Kandinsky ImageSR 2.0 Colab notebook design and migration plan. |
| [ideogram-llama.md](ideogram-llama.md) | Optional experimental `llama.cpp` Ideogram conditioning route and patch details. |
| [seedream.md](seedream.md) | Seedream provider setup, reference preparation, and example graph. |
| [auto-remove-replace.md](auto-remove-replace.md) | Automated region removal and replacement workflow notes. |
| [cli-image.md](cli-image.md) | Optional AI CLI image generator usage and examples. |
| [colab-runtime-modules.md](colab-runtime-modules.md) | Runtime modules and character-batch execution helpers. |

## 4. Verification, Ledgers & Handoffs

| Document | Purpose |
| --- | --- |
| [requirements-ledger.md](requirements-ledger.md) | Authoritative requirement status ledger (`VL-166` through `VL-174`, verified links & statuses). |
| [vision-lab-166-validation.md](vision-lab-166-validation.md) | Validation record for the frozen `release-v-166` baseline. |
| [vision-lab-167-handoff.md](vision-lab-167-handoff.md) | Engineering handoff record covering `VL-167` / `VL-168` milestones and live verification gates. |

---

> **Notice: Provided "AS IS" — Not Legally Binding.** All software, notebooks, workflows, outputs, and documentation in this repository are provided **"AS IS"** and **"AS AVAILABLE"**, without warranty of any kind. Users and organisations remain solely responsible for valid consent, privacy/data-protection compliance (including Singapore PDPA), verifying official agency rules, and inspecting every output before use.
