# ComfyUI process map

**Node Library - Integrated** · 10 native subgraphs · 90 library types · 153 internal nodes · 2 guide notes · [10 subgraph diagrams](integrated-subgraphs.md)

Open **Library → Node Library - Integrated** in ComfyUI. Use the subgraph icon to inspect a block.
Use the breadcrumb to return. **Run** previews the local SDXL test. All other branches are muted inside their blocks.
Use **Node Library - 94 Types** to inspect the expanded version.

[Native alternatives for 94 node types and the JSON workflow](native-metadata.md)

## A · Integrated canvas

The arrows show connections between blocks. Parallel links share one arrow. The next diagram shows the ten routes to block 10.

```mermaid
flowchart LR
  A[["01 · SDXL test"]] --> D[["04 · Language and LoRA"]]
  C[["03 · Review and export"]] --> D
  A --> E[["05 · References"]]
  D --> E
  E --> F[["06 · Provider routing"]]
  E --> H[["08 · Studies and folders"]]
  G[["07 · Caption editor"]]
  A --> I[["09 · Geometry and pose"]]
  C --> I
  D --> I
  B[["02 · Ideogram 4.6"]]
  classDef test fill:#d1f4ea,stroke:#087663,color:#064d40
  class A test
```

Block 07 displays its own results. Block 02 connects directly to the final selector.
Block 10 contains one image saver. Check folders, model files, credentials and costs before you enable a branch.

## B · Final image routing

Open block 10 to select an image. The built-in Branch node defaults to SDXL Test. Enable the intended source and the output nodes before saving.
The selector requests one image path. Auto selects the metadata profile from the connected inputs. Choose Civitai, Two-pass, Krea, llama.cpp or Seedream catalog to override it. It does not convert text, masks or conditioning to images.

```mermaid
flowchart LR
  F[["06 · Provider routing"]] -->|Seedream RGB / Seedream RGBA| S
  H[["08 · Studies and folders"]] -->|Contact Sheet| S
  I[["09 · Geometry and pose"]] -->|Mask Preparation / Pose / Depth| S
  B[["02 · Ideogram 4.6"]] -->|Ideogram| S
  A[["01 · SDXL test"]] -->|SDXL Test · default| S
  C[["03 · Review and export"]] -->|Anatomy / Subject| S
  subgraph Output["10 · Image Output"]
    S{"Branch"} --> W[("Save Image · Unified")]
  end
  classDef test fill:#d1f4ea,stroke:#087663,color:#064d40
  class A test
```

Block 08 sends the organizer contact sheet to the Contact Sheet input. The organizer report stays inside the block.
The 23 connections on the main canvas represent 239 links when you include internal connections and expand shared outputs.

The expanded inventory retains all 94 types. Four older savers remain available for compatibility. Use Save Image (Unified) for new workflows.


### 10 · Image Output

Follow green for the default SDXL route. Blue shows other inputs. Orange marks missing metadata.

Enable Branch 95 and Save Image 90. Install ComfyUI-SeeSee-Civitai-Metadata. Auto checks nonempty values. A manual profile skips the Auto decision.

```mermaid
flowchart TD
  A["0 · Seedream RGB     /     1 · Seedream RGBA<br/>2 · Contact Sheet     /     3 · Mask Preparation<br/>4 · Pose     /     5 · Ideogram"]:::port
  B(["6 · SDXL Test<br/>Selected by default"]):::live
  C["7 · Depth<br/>8 · Anatomy     /     9 · Subject"]:::port
  A --> S
  B ==> S
  C --> S
  S[["01   ·   Branch 95 sends one image route<br/>to Save Image 90"]]:::live
  S ==> P{"02   ·   Auto<br/>Values supplied?"}:::ask
  P ==>|Image only · current| D["Civitai<br/>Use traced prompts and settings<br/>Prefix · Library_Test"]:::live
  P -->|Some optional values| E["First match wins, in this order<br/>1   Refiner text or caption report → Two-pass<br/>2   Prompt enhancer → Krea<br/>3   Model or generated text or generation prompt → llama.cpp<br/>4   Catalog prefix → Seedream catalog<br/>5   Otherwise → Civitai"]:::step
  P -->|All values supplied| F["Two-pass wins · SDXL Test falls back<br/>Supplied prompts take priority<br/>Catalog prefix overrides the file prefix"]:::step
  D ==> T
  E --> T
  F --> T
  T[["03   ·   Trace the selected path in the execution graph<br/>Read available model, prompts, seed, steps, CFG and sampler"]]:::live
  T ==> U["Standard trace · one clear image path<br/>Default SDXL Test has one sampler"]:::live
  T --> V["Two-pass needs two traceable samplers<br/>Each needs model, seed, steps and CFG<br/>If incomplete, warn and try standard tracing"]:::step
  T --> W["Krea and llama.cpp use their helpers<br/>Catalog uses standard tracing"]:::step
  U ==> X
  V --> X
  W --> X
  X{"Usable record after<br/>standard fallback?"}:::ask
  X ==>|Yes| Y["04   ·   Check each pass for enabled LoRAs<br/>Append detected names and available model and CLIP<br/>strengths to the positive prompt when traceable"]:::live
  X -->|No| Z["Sampler unavailable · warn in details<br/>Keep image size,<br/>mark Steps 0 and omit the LoRA list"]:::warn
  Y ==> O
  Z --> O
  O[("05   ·   Save one PNG per image<br/>embed_workflow adds the graph · --disable-metadata writes image only<br/>Check details for profile, paths, size and warnings")]:::live
  classDef port fill:#edf4fb,stroke:#7594b2,color:#203f60
  classDef live fill:#d6f6ec,stroke:#007c67,color:#06483c,stroke-width:2px
  classDef step fill:#e8efff,stroke:#5077b1,color:#163a68
  classDef ask fill:#fff1c9,stroke:#c28814,color:#553600,stroke-width:2px
  classDef warn fill:#ffebe4,stroke:#c16140,color:#772f1a
```

Additional links can run upstream nodes. The positive prompt uses positive_prompt, then generation_prompt, then generated_text. The saver can include prompt_enhancer, caption_report and llama.cpp metadata even when Two-pass wins. A catalog prefix overrides the file prefix in every profile.

### Subgraph index

| Block | Internal nodes | Library types |
|---|---:|---:|
| 01 · SDXL test | 8 | 1 |
| 02 · Ideogram 4.6 | 10 | 1 |
| 03 · Review and export | 19 | 11 |
| 04 · Language and LoRA | 28 | 20 |
| 05 · References | 23 | 12 |
| 06 · Provider routing | 6 | 4 |
| 07 · Caption editor | 15 | 14 |
| 08 · Studies and folders | 20 | 10 |
| 09 · Geometry and pose | 22 | 16 |
| 10 · Image Output | 2 | 1 |

### Design options

The four sections below describe possible changes to the software. The inventory uses the original node types.
The usage counts come from the original 100 workflows. They exclude the two library examples.
The 23 task groups below map to the 10 numbered blocks and the expanded inventory on the integrated canvas.

| Decision | When to use it |
|---|---|
| One node | The settings describe one operation. Preserve optional inputs for independent control. |
| Subgraph | A repeated sequence benefits from a compact view. Users can open it to replace a step. |
| Share code | Different nodes need the same implementation detail. Keep their inputs and outputs. |
| Keep separate | Combining the steps could change cost, approval, caching or data types. |

## 1 · Provider routing

The first chart shows saved connections. Each number counts distinct workflows with that direct link. The two output paths feed other destinations as well.

```mermaid
flowchart LR
  C{"Provider choice"} -->|20| R["RGB selector"]
  C -->|6| A["RGBA selector"]
  B[["ByteDanceSeedreamNodeV3"]] -->|20| R
  B -->|6| A
  K[["SparkArkImageGenerate"]] -->|20| R
  K -->|6| A
  R -->|5| S[("Civitai workflow save")]
  A -->|6| S
  classDef change fill:#fff0cb,stroke:#ad6400,color:#603600
  class C,R,A change
```

The next charts show proposed designs. Diamonds indicate decisions. Double borders identify reusable operations. Cylinders indicate storage. Dotted lines carry status or configuration.

```mermaid
flowchart LR
  subgraph Router["One router on the canvas"]
    D{"Which provider?"}
    M["Set RGB or RGBA"]
  end
  D -->|Comfy balance| B[["Comfy provider"]]
  D -->|BytePlus| K[["Ark provider"]]
  B --> M
  K --> M
  M --> O(["Image output"])
  M -.-> P["Details panel"]
  classDef new fill:#d1f4ea,stroke:#087663,color:#064d40
  class D,M new
```

This diagram shows request order. The provider images remain lazy inputs on the router. The [two selectors](../node_library/generation/seedream_catalog/provider.py) already share an implementation.
Check that only one provider runs. A disconnected provider must produce an error without a second charge.
Test bypass, transparency and a shared Boolean switch. Preserve alpha or add an opaque channel for RGBA.

## 2 · Caption preparation

The editor, placeholders and wording rules each feed the studio in two workflows. Group them as four sections in one editor.
Keep the effective prompt available for review. The [first vision loader](../node_library/captioning/spark_folder_photo_prompts/caption_models.py) extends the standard loader with Florence-2 support.

```mermaid
flowchart TB
  subgraph T["One template editor"]
    E["Template text"] --> S["Assemble template"]
    V["Placeholders"] --> S
    W["Wording rules"] --> S
  end
  S --> P[/"Effective prompt"/]
  L[["Vision loader · first pass"]] --> F["Caption folder"]
  P --> F
  R[["Vision loader · refinement"]] --> F
  F --> Q{"Review words"}
  Q -->|Revise| E
  Q -->|Accept| O(["Approved caption"])
```

Compare the assembled text byte for byte. Test empty placeholders and different models in each stage.
A shared loader type can still require two instances.

## 3 · Shared services and independent actions

```mermaid
flowchart TB
  A["Chat and rewrite"] --> H[["Language request client"]]
  B["Role and reference captions"] --> H
  H --> L(["llama.cpp"])
  E["Spark text encode"] --> X(["Conditioning"])
  C["Local CLIP loader"] --> Y(["CLIP object"])
  H -.-> D["Node details"]
  E -.-> D
  C -.-> D
  F["Civitai, two-pass or Krea"] --> N[["Save Image · Unified"]]
  G["llama.cpp or Seedream catalog"] --> N
  N --> I[("Image files")]
  N -.-> D
```

Report the model, endpoint host, elapsed time, input and output shapes, transferred bytes and errors when available.
Omit credentials, query strings and prompt content. Show unavailable measurements as unknown.
The unified saver keeps image and parameter outputs first. It also returns paths, details and pass summaries.

## 4 · Review before export

```mermaid
flowchart LR
  I[("Dataset")] --> P["Plan candidates"]
  P --> R[["Run review tools"]]
  R --> C["Compare findings"]
  C --> A{"User approval"}
  A -->|Revise| P
  A -->|Approve| E["Export once"]
  E --> O[("Reviewed dataset")]
```

Keep review and export independent. Recheck approval after a candidate changes. Test that rejecting a candidate writes no files.

## How to read the mapping

Each type has one primary recommendation. These groups describe related tasks. They do not imply that every member runs in sequence.
Counts include nested graph definitions and saved nodes, including bypassed nodes. They measure graph presence, not execution frequency.
Direct destinations exclude external nodes and do not follow reroutes or cross subgraph boundaries. A dash means no direct destination in this library.
Workflow counts overlap. The scope includes the browser checklist and 93 backend types from the [inventory](../node_library/inventory.json).
Keep the 17 unused backend types for review. Exclude unresolved external references from consolidation.


### Provider router · One node

Select the provider and RGB or RGBA output. Keep an optional Boolean input for shared control. Request only the selected branch.

26 workflows · 83 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SeedreamProviderChoice` | 06 | `seedream_catalog` | 26 | 26 | SeedreamProviderImage (20), SeedreamProviderImageRGBA (6) |
| `SeedreamProviderImage` | 06 | `seedream_catalog` | 20 | 51 | CivitaiWorkflowSave (5), SeedreamCatalogSave (4) |
| `SeedreamProviderImageRGBA` | 06 | `seedream_catalog` | 6 | 6 | CivitaiWorkflowSave (6) |

### Caption template · One node

Use sections for the editor, placeholders and wording rules. Keep external overrides and expose the assembled template.

2 workflows · 8 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SparkCaptionPlaceholderValues` | 07 | `spark_folder_photo_prompts` | 2 | 2 | SparkCaptionTemplateStudio (2) |
| `SparkCaptionTemplateEditor` | 07 | `spark_folder_photo_prompts` | 2 | 2 | SparkCaptionTemplateStudio (2) |
| `SparkCaptionTemplateStudio` | 07 | `spark_folder_photo_prompts` | 2 | 2 | SparkFolderPhotoPrompts (2), SparkCaptionEffectivePrompt (2) |
| `SparkCaptionWordingRules` | 07 | `spark_folder_photo_prompts` | 2 | 2 | SparkCaptionTemplateStudio (2) |

### Vision loader · One node

Use one loader type with a stage setting. Keep two instances when the models differ. Allow Florence-2 only for the first pass.

2 workflows · 6 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SparkCaptionVisionLoader` | 07 | `spark_folder_photo_prompts` | 2 | 4 | SparkFolderPhotoPrompts (2) |
| `SparkFirstCaptionVisionLoader` | 07 | `spark_folder_photo_prompts` | 2 | 2 | SparkFolderPhotoPrompts (2) |

### Reference preparation · Subgraph

Expose reference order, roles and caption slots. Let users reuse a confirmed catalog.

11 workflows · 54 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SeedreamApplyCaptionedReferences` | 05 | `seedream_catalog` | 1 | 1 | SparkArkImageGenerate (1), SeedreamProviderImage (1), SeedreamCatalogSave (1) |
| `SeedreamBodyPoseReferences` | 05 | `seedream_catalog` | 3 | 3 | SeedreamConsolidate (3), SeedreamCaptionReview (3), SeedreamLlamaChat (2), SeedreamCaptionSlots (1) |
| `SeedreamCaptionSlots` | 05 | `seedream_catalog` | 1 | 1 | SeedreamRoleChat (1) |
| `SeedreamCollectCaptions` | 05 | `seedream_catalog` | 1 | 1 | SeedreamConsolidate (1), SeedreamCaptionReview (1) |
| `SeedreamConfirmedCatalog` | 05 | `seedream_catalog` | 9 | 42 | SeedreamThumbnailRoles (4), SeedreamStudiesPhotos (2), SeedreamStudiesCaption (2), SeedreamStudiesAssemble (2), SeedreamEditTracks (2), SeedreamCompositeEditTracks (1) |
| `SeedreamThumbnailRoles` | 05 | `seedream_catalog` | 4 | 4 | SeedreamFinalRequest (3), SeedreamConsolidate (3), SeedreamBodyPoseReferences (3), SeedreamLlamaChat (1), SeedreamCaptionSlots (1), SeedreamCaptionReview (1), SeedreamApplyCaptionedReferences (1) |
| `SeedreamReferenceMap` | 05 | `seedream_reference_writer` | 2 | 2 | SparkArkImageGenerate (2), SeedreamProviderImage (2), LlamaCppChat (2) |

### Request assembly · Subgraph

Offer edit and reference paths. Preview the final request before generation.

6 workflows · 18 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SeedreamCompositeEditTracks` | 08 | `seedream_catalog` | 1 | 4 | SparkArkImageGenerate (1), SeedreamProviderImage (1) |
| `SeedreamConsolidate` | 05 | `seedream_catalog` | 3 | 3 | SeedreamFinalRequest (3) |
| `SeedreamEditTracks` | 08 | `seedream_catalog` | 2 | 8 | SparkArkImageGenerate (2), SeedreamProviderImage (2) |
| `SeedreamFinalRequest` | 05 | `seedream_catalog` | 3 | 3 | SparkArkImageGenerate (3), SeedreamProviderImage (3), SeedreamCatalogSave (3), SeedreamLlamaChat (1) |

### Study setup · Subgraph

Group photos, model choices and run controls. Keep intermediate captions available.

2 workflows · 28 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SeedreamStudiesAssemble` | 08 | `seedream_catalog` | 2 | 2 | — |
| `SeedreamStudiesCaption` | 08 | `seedream_catalog` | 2 | 20 | SeedreamStudiesAssemble (2) |
| `SeedreamStudiesModels` | 08 | `seedream_catalog` | 2 | 2 | SeedreamStudiesCaption (2), SeedreamStudiesAssemble (2) |
| `SeedreamStudiesPhotos` | 08 | `seedream_catalog` | 2 | 2 | SparkArkImageGenerate (2), SeedreamStudiesCaption (2), SeedreamProviderImage (2) |
| `SeedreamStudiesRunControls` | 08 | `seedream_catalog` | 2 | 2 | SparkArkImageGenerate (2) |

### Benchmark · Subgraph

Share timing and report fields. Keep the test model replaceable and separate vision scores from latency.

8 workflows · 62 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `LlamaCppBenchmarkControl` | 04 | `llama_cpp_chat` | 6 | 6 | LlamaCppImageNames (3), LlamaCppChat (3), LlamaCppSaveImage (2), KreaCivitaiSaveImage (1) |
| `LlamaCppBenchmarkReport` | 04 | `llama_cpp_chat` | 6 | 6 | — |
| `LlamaCppImageNames` | 04 | `llama_cpp_chat` | 6 | 24 | LlamaCppSaveImage (2), KreaCivitaiSaveImage (1) |
| `LlamaCppModelTiming` | 04 | `llama_cpp_chat` | 6 | 24 | LlamaCppChat (3) |
| `SparkVisionBenchmark` | 04 | `spark_vision_benchmark` | 1 | 1 | — |
| `SparkVisionBenchmarkScores` | 04 | `spark_vision_benchmark` | 1 | 1 | — |

### Caption batch · Subgraph

Expose prompts and evidence. Keep preview and word review available before a write.

3 workflows · 13 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SparkCaptionCanvasPreview` | 07 | `spark_folder_photo_prompts` | 2 | 2 | — |
| `SparkCaptionEffectivePrompt` | 07 | `spark_folder_photo_prompts` | 2 | 2 | — |
| `SparkCaptionEvidence` | 07 | `spark_folder_photo_prompts` | 1 | 1 | SparkFolderPhotoPrompts (1) |
| `SparkCaptionRunResults` | 07 | `spark_folder_photo_prompts` | 2 | 2 | — |
| `SparkCaptionWordReview` | 07 | `spark_folder_photo_prompts` | 2 | 2 | — |
| `SparkFolderPhotoPrompts` | 07 | `spark_folder_photo_prompts` | 2 | 2 | SparkCaptionWordReview (2), SparkCaptionRunResults (2), SparkCaptionCanvasPreview (2) |
| `SparkPromptEnhancerLoader` | 07 | `spark_folder_photo_prompts` | 1 | 1 | SparkWriteEditPrompt (1) |
| `SparkWriteEditPrompt` | 07 | `spark_folder_photo_prompts` | 1 | 1 | — |

### Mask preparation · Subgraph

Keep original image dimensions and the mask transform available to the next node.

2 workflows · 9 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SparkAnyPaintGrowMask` | 09 | `spark_folder_photo_prompts` | 2 | 3 | SparkCheckedAnyPaintPrepare (2) |
| `SparkAnyPaintWorkingImage` | 09 | `spark_folder_photo_prompts` | 2 | 2 | SparkCheckedAnyPaintPrepare (2), SparkSAMCoordinates (1) |
| `SparkCheckedAnyPaintPrepare` | 09 | `spark_folder_photo_prompts` | 2 | 3 | — |
| `SparkSAMCoordinates` | 09 | `spark_folder_photo_prompts` | 1 | 1 | — |

### Folder organization · Subgraph

Reuse the DINO loader. Show progress separately from file operations.

2 workflows · 6 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `PhotoFolderOrganizer` | 08 | `photo_organizer` | 2 | 2 | PhotoOrganizerProgress (2) |
| `PhotoOrganizerDinoLoader` | 08 | `photo_organizer` | 2 | 2 | PhotoFolderOrganizer (2) |
| `PhotoOrganizerProgress` | 08 | `photo_organizer` | 2 | 2 | — |

### Pose sequence · Subgraph

Share frame order and timestamps. Keep motion prompts editable.

4 workflows · 11 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `MagosOpenPoseSequence` | 09 | `comfy_magos_photo_sequence` | 4 | 5 | — |
| `MagosPhotoTimeline` | 09 | `comfy_magos_photo_sequence` | 4 | 5 | LlamaPoseMotion (1) |
| `LlamaPoseMotion` | 09 | `llama_pose_motion` | 1 | 1 | — |

### Batch upscale · Subgraph

Expose the upscaled images and batch results separately.

1 workflows · 2 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SparkFolderKandinskyUpscale` | 09 | `spark_folder_photo_prompts` | 1 | 1 | SparkKandinskyBatchResults (1) |
| `SparkKandinskyBatchResults` | 09 | `spark_folder_photo_prompts` | 1 | 1 | — |

### Language requests · Share code

Share endpoint selection, timeouts and usage reporting. Keep role prompts and image formats in adapters.

43 workflows · 252 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `LlamaCppChat` | 04 | `llama_cpp_chat` | 21 | 147 | LlamaCppModelTiming (3), LlamaCppBenchmarkReport (3), SparkSelectLoraTriggers (2), SparkArkImageGenerate (2), SeedreamEditTracks (2), LlamaCppSaveImage (2), SeedreamCompositeEditTracks (1), LlamaPoseMotion (1), LlamaCppChat (1), KreaCivitaiSaveImage (1) |
| `SparkLlamaRewrite` | 04 | `spark_inkling_gguf` | 1 | 1 | SparkLlamaStatus (1) |
| `KreaDescribeFiveImages` | 04 | `spark_krea_llama` | 2 | 4 | — |
| `KreaLocalPrompt` | 04 | `spark_krea_llama` | 20 | 86 | — |
| `SeedreamLlamaChat` | 05 | `seedream_catalog` | 4 | 4 | SeedreamCaptionReview (3), SparkArkImageGenerate (1) |
| `SeedreamRoleChat` | 05 | `seedream_catalog` | 1 | 10 | SeedreamCollectCaptions (1) |

### Prompt controls · Share code

Share preset and selection state. Keep the browser checklist separate from server execution.

8 workflows · 36 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `LlamaCppKreaRowPrompt` | 04 | `llama_cpp_chat` | 6 | 24 | — |
| `LlamaCppImagePromptAction` | 04 | `llama_cpp_image_prompt_action` | 1 | 1 | LlamaCppChat (1) |
| `LlamaPromptPresets` | 04 | `llama_prompt_presets` | 1 | 1 | LlamaCppChat (1) |
| `LinkedChecklist` | 04 | `spark_folder_photo_prompts` | 2 | 10 | — |

### Model session · Share code

Share service status and model identity. A status check must never start a server.

1 workflows · 3 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SparkLlamaModel` | 04 | `spark_inkling_gguf` | 1 | 1 | SparkLlamaRewrite (1) |
| `SparkLlamaServer` | 04 | `spark_inkling_gguf` | 1 | 1 | SparkLlamaRewrite (1) |
| `SparkLlamaStatus` | 04 | `spark_inkling_gguf` | 1 | 1 | — |

### File output · One node

Use Save Image (Unified) in block 10. Legacy entries appear only in the expanded inventory. See the [profile guide](../node_library/metadata/spark_image_output/README.md).

58 workflows · 156 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `LlamaCppSaveImage` | Legacy | `llama_cpp_chat` | 2 | 20 | — |
| `SeedreamCatalogSave` | Legacy | `seedream_catalog` | 4 | 4 | — |
| `CivitaiTwoPassSave` | Legacy | `spark_image_output` | 1 | 1 | — |
| `CivitaiWorkflowSave` | 10 | `spark_image_output` | 46 | 94 | SparkArkImageGenerate (2) |
| `KreaCivitaiSaveImage` | Legacy | `comfy_krea_civitai_save` | 5 | 37 | — |

### LoRA metadata · Share code

Read tags once per file version. Keep trigger selection under user control.

10 workflows · 25 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SparkSelectLoraTriggers` | 04 | `spark_contextual_lora` | 2 | 4 | — |
| `SparkLoraMetadataTags` | 04 | `spark_lora_metadata` | 9 | 21 | — |

### Region selection · Share code

Share coordinate conversion and bounds checks. Preserve candidate order and mask types.

5 workflows · 7 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SubjectReviewScaleBox` | 03 | `comfyui-subject-review` | 3 | 3 | — |
| `LocateAllPlacementCandidates` | 09 | `locate_placement` | 1 | 1 | — |
| `PlacementMasks` | 09 | `locate_placement` | 1 | 1 | — |
| `LocateAnythingPairBoxes` | 09 | `locate_sam_boxes` | 1 | 1 | — |
| `LocateSelectPairMask` | 09 | `locate_sam_boxes` | 1 | 1 | — |

### Dataset review · Share code

Share record IDs and comparison results. Keep each review policy explicit.

5 workflows · 19 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `AnatomyFolderImage` | 03 | `anatomy_tagger` | 1 | 1 | AnatomyFolderReview (1) |
| `AnatomyFolderReview` | 03 | `anatomy_tagger` | 1 | 1 | — |
| `SubjectCandidatePlan` | 03 | `comfyui-subject-review` | 3 | 3 | LlamaCppChat (2) |
| `SubjectDatasetLoad` | 03 | `comfyui-subject-review` | 3 | 3 | SubjectDatasetReview (2) |
| `SubjectDatasetReview` | 03 | `comfyui-subject-review` | 3 | 4 | — |
| `SubjectReviewNudeNet` | 03 | `comfyui-subject-review` | 3 | 3 | — |
| `SubjectReviewSelect` | 03 | `comfyui-subject-review` | 3 | 3 | — |
| `SubjectReviewCompare` | 03 | `subject_review_agreement` | 1 | 1 | — |

### Approval and export · Keep separate

Require explicit review before export. Do not let background evaluation approve a dataset.

7 workflows · 10 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SeedreamCaptionReview` | 05 | `seedream_catalog` | 4 | 4 | SeedreamConsolidate (3), SeedreamApplyCaptionedReferences (1) |
| `SubjectApprovalDashboard` | 03 | `comfyui-subject-review` | 3 | 3 | — |
| `SubjectDatasetExport` | 03 | `comfyui-subject-review` | 3 | 3 | — |

### Encoding · Keep separate

Spark returns conditioning. The local loader returns a CLIP object. Keep the two socket types distinct.

11 workflows · 12 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SparkTextEncode` | 02 | `spark_text_encoder` | 2 | 2 | — |
| `CLIPLoaderGGUFDynamicVRAM` | 04 | `spark_legacy_clip_loader` | 9 | 10 | — |

### Depth and scale · Keep separate

Reuse loaded depth models across runs. Preserve version-specific results and independent resizing.

10 workflows · 81 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `DepthAnythingV2Analysis` | 09 | `spark_da3_nested` | 1 | 1 | — |
| `DepthAnything_V3` | 09 | `spark_da3_nested` | 4 | 5 | — |
| `DownloadAndLoadDepthAnythingV3Model` | 09 | `spark_da3_nested` | 4 | 5 | DepthAnything_V3 (4) |
| `SparkDownscaleLongestSide1536` | 01 | `spark_downscale_1536` | 6 | 70 | — |

### Ark generation · Keep separate

Keep the paid call behind lazy routing. Never retry through another provider automatically.

26 workflows · 57 instances

| Node type | Block | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---|---:|---:|---|
| `SparkArkImageGenerate` | 06 | `spark_ark_image` | 26 | 57 | SeedreamProviderImage (20), SeedreamProviderImageRGBA (6) |
