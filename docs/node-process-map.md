# ComfyUI process map

**Design review · 13 December 2026**
100 saved workflows · 85 use this library · 26 packages · 94 types · 958 instances

Start with provider routing. Test a single router in copies of one RGB workflow and one RGBA workflow.
Keep the old IDs and defaults for saved graphs. The proposals below change no running workflows.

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
  F["Civitai or Krea save"] --> N[["Validate metadata and file name"]]
  G["Benchmark or catalog save"] --> N
  N --> I[("Image files")]
  N -.-> D
```

Report the model, endpoint host, elapsed time, input and output shapes, transferred bytes and errors when available.
Omit credentials, query strings and prompt content. Show unavailable measurements as unknown.
Keep provider-specific request bodies and save formats. The two Civitai nodes already return different socket types.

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

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SeedreamProviderChoice` | `seedream_catalog` | 26 | 26 | SeedreamProviderImage (20), SeedreamProviderImageRGBA (6) |
| `SeedreamProviderImage` | `seedream_catalog` | 20 | 51 | CivitaiWorkflowSave (5), SeedreamCatalogSave (4) |
| `SeedreamProviderImageRGBA` | `seedream_catalog` | 6 | 6 | CivitaiWorkflowSave (6) |

### Caption template · One node

Use sections for the editor, placeholders and wording rules. Keep external overrides and expose the assembled template.

2 workflows · 8 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SparkCaptionPlaceholderValues` | `spark_folder_photo_prompts` | 2 | 2 | SparkCaptionTemplateStudio (2) |
| `SparkCaptionTemplateEditor` | `spark_folder_photo_prompts` | 2 | 2 | SparkCaptionTemplateStudio (2) |
| `SparkCaptionTemplateStudio` | `spark_folder_photo_prompts` | 2 | 2 | SparkFolderPhotoPrompts (2), SparkCaptionEffectivePrompt (2) |
| `SparkCaptionWordingRules` | `spark_folder_photo_prompts` | 2 | 2 | SparkCaptionTemplateStudio (2) |

### Vision loader · One node

Use one loader type with a stage setting. Keep two instances when the models differ. Allow Florence-2 only for the first pass.

2 workflows · 6 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SparkCaptionVisionLoader` | `spark_folder_photo_prompts` | 2 | 4 | SparkFolderPhotoPrompts (2) |
| `SparkFirstCaptionVisionLoader` | `spark_folder_photo_prompts` | 2 | 2 | SparkFolderPhotoPrompts (2) |

### Reference preparation · Subgraph

Expose reference order, roles and caption slots. Let users reuse a confirmed catalog.

11 workflows · 54 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SeedreamApplyCaptionedReferences` | `seedream_catalog` | 1 | 1 | SparkArkImageGenerate (1), SeedreamProviderImage (1), SeedreamCatalogSave (1) |
| `SeedreamBodyPoseReferences` | `seedream_catalog` | 3 | 3 | SeedreamConsolidate (3), SeedreamCaptionReview (3), SeedreamLlamaChat (2), SeedreamCaptionSlots (1) |
| `SeedreamCaptionSlots` | `seedream_catalog` | 1 | 1 | SeedreamRoleChat (1) |
| `SeedreamCollectCaptions` | `seedream_catalog` | 1 | 1 | SeedreamConsolidate (1), SeedreamCaptionReview (1) |
| `SeedreamConfirmedCatalog` | `seedream_catalog` | 9 | 42 | SeedreamThumbnailRoles (4), SeedreamStudiesPhotos (2), SeedreamStudiesCaption (2), SeedreamStudiesAssemble (2), SeedreamEditTracks (2), SeedreamCompositeEditTracks (1) |
| `SeedreamThumbnailRoles` | `seedream_catalog` | 4 | 4 | SeedreamFinalRequest (3), SeedreamConsolidate (3), SeedreamBodyPoseReferences (3), SeedreamLlamaChat (1), SeedreamCaptionSlots (1), SeedreamCaptionReview (1), SeedreamApplyCaptionedReferences (1) |
| `SeedreamReferenceMap` | `seedream_reference_writer` | 2 | 2 | SparkArkImageGenerate (2), SeedreamProviderImage (2), LlamaCppChat (2) |

### Request assembly · Subgraph

Offer edit and reference paths. Preview the final request before generation.

6 workflows · 18 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SeedreamCompositeEditTracks` | `seedream_catalog` | 1 | 4 | SparkArkImageGenerate (1), SeedreamProviderImage (1) |
| `SeedreamConsolidate` | `seedream_catalog` | 3 | 3 | SeedreamFinalRequest (3) |
| `SeedreamEditTracks` | `seedream_catalog` | 2 | 8 | SparkArkImageGenerate (2), SeedreamProviderImage (2) |
| `SeedreamFinalRequest` | `seedream_catalog` | 3 | 3 | SparkArkImageGenerate (3), SeedreamProviderImage (3), SeedreamCatalogSave (3), SeedreamLlamaChat (1) |

### Study setup · Subgraph

Group photos, model choices and run controls. Keep intermediate captions available.

2 workflows · 28 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SeedreamStudiesAssemble` | `seedream_catalog` | 2 | 2 | — |
| `SeedreamStudiesCaption` | `seedream_catalog` | 2 | 20 | SeedreamStudiesAssemble (2) |
| `SeedreamStudiesModels` | `seedream_catalog` | 2 | 2 | SeedreamStudiesCaption (2), SeedreamStudiesAssemble (2) |
| `SeedreamStudiesPhotos` | `seedream_catalog` | 2 | 2 | SparkArkImageGenerate (2), SeedreamStudiesCaption (2), SeedreamProviderImage (2) |
| `SeedreamStudiesRunControls` | `seedream_catalog` | 2 | 2 | SparkArkImageGenerate (2) |

### Benchmark · Subgraph

Share timing and report fields. Keep the test model replaceable and separate vision scores from latency.

8 workflows · 62 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `LlamaCppBenchmarkControl` | `llama_cpp_chat` | 6 | 6 | LlamaCppImageNames (3), LlamaCppChat (3), LlamaCppSaveImage (2), KreaCivitaiSaveImage (1) |
| `LlamaCppBenchmarkReport` | `llama_cpp_chat` | 6 | 6 | — |
| `LlamaCppImageNames` | `llama_cpp_chat` | 6 | 24 | LlamaCppSaveImage (2), KreaCivitaiSaveImage (1) |
| `LlamaCppModelTiming` | `llama_cpp_chat` | 6 | 24 | LlamaCppChat (3) |
| `SparkVisionBenchmark` | `spark_vision_benchmark` | 1 | 1 | — |
| `SparkVisionBenchmarkScores` | `spark_vision_benchmark` | 1 | 1 | — |

### Caption batch · Subgraph

Expose prompts and evidence. Keep preview and word review available before a write.

3 workflows · 13 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SparkCaptionCanvasPreview` | `spark_folder_photo_prompts` | 2 | 2 | — |
| `SparkCaptionEffectivePrompt` | `spark_folder_photo_prompts` | 2 | 2 | — |
| `SparkCaptionEvidence` | `spark_folder_photo_prompts` | 1 | 1 | SparkFolderPhotoPrompts (1) |
| `SparkCaptionRunResults` | `spark_folder_photo_prompts` | 2 | 2 | — |
| `SparkCaptionWordReview` | `spark_folder_photo_prompts` | 2 | 2 | — |
| `SparkFolderPhotoPrompts` | `spark_folder_photo_prompts` | 2 | 2 | SparkCaptionWordReview (2), SparkCaptionRunResults (2), SparkCaptionCanvasPreview (2) |
| `SparkPromptEnhancerLoader` | `spark_folder_photo_prompts` | 1 | 1 | SparkWriteEditPrompt (1) |
| `SparkWriteEditPrompt` | `spark_folder_photo_prompts` | 1 | 1 | — |

### Mask preparation · Subgraph

Keep original image dimensions and the mask transform available to the next node.

2 workflows · 9 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SparkAnyPaintGrowMask` | `spark_folder_photo_prompts` | 2 | 3 | SparkCheckedAnyPaintPrepare (2) |
| `SparkAnyPaintWorkingImage` | `spark_folder_photo_prompts` | 2 | 2 | SparkCheckedAnyPaintPrepare (2), SparkSAMCoordinates (1) |
| `SparkCheckedAnyPaintPrepare` | `spark_folder_photo_prompts` | 2 | 3 | — |
| `SparkSAMCoordinates` | `spark_folder_photo_prompts` | 1 | 1 | — |

### Folder organization · Subgraph

Reuse the DINO loader. Show progress separately from file operations.

2 workflows · 6 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `PhotoFolderOrganizer` | `photo_organizer` | 2 | 2 | PhotoOrganizerProgress (2) |
| `PhotoOrganizerDinoLoader` | `photo_organizer` | 2 | 2 | PhotoFolderOrganizer (2) |
| `PhotoOrganizerProgress` | `photo_organizer` | 2 | 2 | — |

### Pose sequence · Subgraph

Share frame order and timestamps. Keep motion prompts editable.

4 workflows · 11 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `MagosOpenPoseSequence` | `comfy_magos_photo_sequence` | 4 | 5 | — |
| `MagosPhotoTimeline` | `comfy_magos_photo_sequence` | 4 | 5 | LlamaPoseMotion (1) |
| `LlamaPoseMotion` | `llama_pose_motion` | 1 | 1 | — |

### Batch upscale · Subgraph

Expose the upscaled images and batch results separately.

1 workflows · 2 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SparkFolderKandinskyUpscale` | `spark_folder_photo_prompts` | 1 | 1 | SparkKandinskyBatchResults (1) |
| `SparkKandinskyBatchResults` | `spark_folder_photo_prompts` | 1 | 1 | — |

### Language requests · Share code

Share endpoint selection, timeouts and usage reporting. Keep role prompts and image formats in adapters.

43 workflows · 252 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `LlamaCppChat` | `llama_cpp_chat` | 21 | 147 | LlamaCppModelTiming (3), LlamaCppBenchmarkReport (3), SparkSelectLoraTriggers (2), SparkArkImageGenerate (2), SeedreamEditTracks (2), LlamaCppSaveImage (2), SeedreamCompositeEditTracks (1), LlamaPoseMotion (1), LlamaCppChat (1), KreaCivitaiSaveImage (1) |
| `SparkLlamaRewrite` | `spark_inkling_gguf` | 1 | 1 | SparkLlamaStatus (1) |
| `KreaDescribeFiveImages` | `spark_krea_llama` | 2 | 4 | — |
| `KreaLocalPrompt` | `spark_krea_llama` | 20 | 86 | — |
| `SeedreamLlamaChat` | `seedream_catalog` | 4 | 4 | SeedreamCaptionReview (3), SparkArkImageGenerate (1) |
| `SeedreamRoleChat` | `seedream_catalog` | 1 | 10 | SeedreamCollectCaptions (1) |

### Prompt controls · Share code

Share preset and selection state. Keep the browser checklist separate from server execution.

8 workflows · 36 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `LlamaCppKreaRowPrompt` | `llama_cpp_chat` | 6 | 24 | — |
| `LlamaCppImagePromptAction` | `llama_cpp_image_prompt_action` | 1 | 1 | LlamaCppChat (1) |
| `LlamaPromptPresets` | `llama_prompt_presets` | 1 | 1 | LlamaCppChat (1) |
| `LinkedChecklist` | `spark_folder_photo_prompts` | 2 | 10 | — |

### Model session · Share code

Share service status and model identity. A status check must never start a server.

1 workflows · 3 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SparkLlamaModel` | `spark_inkling_gguf` | 1 | 1 | SparkLlamaRewrite (1) |
| `SparkLlamaServer` | `spark_inkling_gguf` | 1 | 1 | SparkLlamaRewrite (1) |
| `SparkLlamaStatus` | `spark_inkling_gguf` | 1 | 1 | — |

### File output · Share code

Share naming, metadata validation and write checks. Preserve each output schema and write only once.

58 workflows · 156 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `LlamaCppSaveImage` | `llama_cpp_chat` | 2 | 20 | — |
| `SeedreamCatalogSave` | `seedream_catalog` | 4 | 4 | — |
| `CivitaiTwoPassSave` | `ComfyUI-Civitai-Two-Pass` | 1 | 1 | — |
| `CivitaiWorkflowSave` | `ComfyUI-Civitai-Two-Pass` | 46 | 94 | SparkArkImageGenerate (2) |
| `KreaCivitaiSaveImage` | `comfy_krea_civitai_save` | 5 | 37 | — |

### LoRA metadata · Share code

Read tags once per file version. Keep trigger selection under user control.

10 workflows · 25 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SparkSelectLoraTriggers` | `spark_contextual_lora` | 2 | 4 | — |
| `SparkLoraMetadataTags` | `spark_lora_metadata` | 9 | 21 | — |

### Region selection · Share code

Share coordinate conversion and bounds checks. Preserve candidate order and mask types.

5 workflows · 7 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SubjectReviewScaleBox` | `comfyui-subject-review` | 3 | 3 | — |
| `LocateAllPlacementCandidates` | `locate_placement` | 1 | 1 | — |
| `PlacementMasks` | `locate_placement` | 1 | 1 | — |
| `LocateAnythingPairBoxes` | `locate_sam_boxes` | 1 | 1 | — |
| `LocateSelectPairMask` | `locate_sam_boxes` | 1 | 1 | — |

### Dataset review · Share code

Share record IDs and comparison results. Keep each review policy explicit.

5 workflows · 19 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `AnatomyFolderImage` | `anatomy_tagger` | 1 | 1 | AnatomyFolderReview (1) |
| `AnatomyFolderReview` | `anatomy_tagger` | 1 | 1 | — |
| `SubjectCandidatePlan` | `comfyui-subject-review` | 3 | 3 | LlamaCppChat (2) |
| `SubjectDatasetLoad` | `comfyui-subject-review` | 3 | 3 | SubjectDatasetReview (2) |
| `SubjectDatasetReview` | `comfyui-subject-review` | 3 | 4 | — |
| `SubjectReviewNudeNet` | `comfyui-subject-review` | 3 | 3 | — |
| `SubjectReviewSelect` | `comfyui-subject-review` | 3 | 3 | — |
| `SubjectReviewCompare` | `subject_review_agreement` | 1 | 1 | — |

### Approval and export · Keep separate

Require explicit review before export. Do not let background evaluation approve a dataset.

7 workflows · 10 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SeedreamCaptionReview` | `seedream_catalog` | 4 | 4 | SeedreamConsolidate (3), SeedreamApplyCaptionedReferences (1) |
| `SubjectApprovalDashboard` | `comfyui-subject-review` | 3 | 3 | — |
| `SubjectDatasetExport` | `comfyui-subject-review` | 3 | 3 | — |

### Encoding · Keep separate

Spark returns conditioning. The local loader returns a CLIP object. Keep the two socket types distinct.

11 workflows · 12 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SparkTextEncode` | `spark_text_encoder` | 2 | 2 | — |
| `CLIPLoaderGGUFDynamicVRAM` | `spark_legacy_clip_loader` | 9 | 10 | — |

### Depth and scale · Keep separate

Reuse loaded depth models across runs. Preserve version-specific results and independent resizing.

10 workflows · 81 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `DepthAnythingV2Analysis` | `spark_da3_nested` | 1 | 1 | — |
| `DepthAnything_V3` | `spark_da3_nested` | 4 | 5 | — |
| `DownloadAndLoadDepthAnythingV3Model` | `spark_da3_nested` | 4 | 5 | DepthAnything_V3 (4) |
| `SparkDownscaleLongestSide1536` | `spark_downscale_1536` | 6 | 70 | — |

### Ark generation · Keep separate

Keep the paid call behind lazy routing. Never retry through another provider automatically.

26 workflows · 57 instances

| Node type | Package | Workflows | Instances | Direct destinations in this library (workflows) |
|---|---|---:|---:|---|
| `SparkArkImageGenerate` | `spark_ark_image` | 26 | 57 | SeedreamProviderImage (20), SeedreamProviderImageRGBA (6) |
