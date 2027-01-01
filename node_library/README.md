# ComfyUI node library

The inventory records a live ComfyUI 0.48.2 installation on 2026-12-13.
It covers 117 registered node types and 35 packages, including four helpers
that register UI or server behavior without adding a node. The counts in
[inventory.json](inventory.json) are saved graphs using each type, including
nested subgraphs, across 103 workflows, including library examples. A zero means no saved graph referenced
that type. Registration and usage do not establish authorship. The collection
includes local adapters and customized upstream software.

The [llama.cpp Ideogram 4.6 encoder](../docs/ideogram-llama.md) is newer than the inventory snapshot and has count 0. It requires a patched server.

## Choose Spark prompt models

Use **Spark Prompt Models** in the `llama_cpp_chat` package to set a default and override description, enhancement and final formatting independently. Connect a stage output to `model_override` on a Spark prompt node or `benchmark_model` on llama.cpp Chat. Connect text outputs between stages. Leave unused stages out of the chain. The selector is newer than the inventory snapshot.

**Refresh models** updates choices without running a prompt. Image inputs require advertised image support. If a selection disappears, restore it on the router or choose a replacement. Existing Spark prompt nodes default to `krea-qwen27b`. See the [workflow example](../specs/011-comfyui-platform/spark-model-selection/quickstart.md).

## Restore selected nodes

Run these commands from the repository root. Replace the path with your
ComfyUI directory. The first command previews the plan. The second installs
missing packages and keeps existing files and directories. It does not install
weights or Python dependencies. Restart ComfyUI after installation.

```bash
uv run --no-project python node_library/install.py "$COMFYUI_DIR/custom_nodes" language spark_text_encoder
uv run --no-project python node_library/install.py "$COMFYUI_DIR/custom_nodes" language spark_text_encoder --apply
```

Choose group names or individual package names from the tables below. The
installer always includes the shared **Node details** menu. Right-click a
registered node to see its package, settings, connected inputs, output types
and browser-observed execution events. Browser times are approximate and
exclude work that finished before the tab opened. The panel never invents
network traffic from socket types. Only instrumented services report bytes.

The shared extension wraps long names and text in library nodes. Change the node width to reflow the text.
Nodes grow to fit the content and return to their previous height when the text gets shorter.
Custom editors keep their own internal scroll controls. The extension does not move nearby nodes.

## Compatibility and consolidation

Keep each registered ID and positional widget order stable. Group installation
and shared diagnostics first. Replacing multiple nodes with one class can
break saved graphs. The optional source snapshots live outside the default
sync tree so installing the encoder does not install every integration.

- **Encoding** uses the [Spark service](../custom_nodes/spark_text_encoder/README.md).
  The inline panel shows the configured adapter and the last server request for
  the profile, including tensor shape, response size and service time. That
  request may come from another tab. The GGUF adapter needs ComfyUI-GGUF.
- **Language** uses an existing llama.cpp server through a loopback forward.
  The workbench and trace helpers depend on the matching workflow structure.
  Trace can retain prompts and images. Review its storage settings before use.
- **Generation** uses the [reference sheet and billing selector](../docs/seedream.md). External generation can send images to a provider and incur fees.
  Set ARK_API_KEY locally. No credentials are included.
- **Captioning** and **review** need separate models. Install the compatible
  detector dependency nudenet 3.4.2 for the subject review node. No third-party
  wheel or detector weights are bundled. Keep the dedicated photo organizer,
  trainer tagger and Civitai metadata repositories as their development sources.
- **Geometry** includes an MIT-licensed Depth Anything V3 adaptation with its
  license and revision in spark_da3_nested. Magos extensions need Magos Nodes.
  LocateAnything expects its model under models/detection/LocateAnything-3B.
  Set LOCATEANYTHING_LIBS to its dependency directory if needed.
- **Metadata** includes storage and LoRA Manager helpers. Configure
  COMFY_NAS_ROOT, COMFY_NAS_CLIENT and COMFY_NAS_VIEWS for your mounts. The
  folder picker reads browser localStorage keys comfy.nasRoot, comfy.inputRoot
  and comfy.outputRoot. Review folder access before enabling on a shared host.

The snapshots omit caches, personal prompts, history, backups, credentials
and weights. Local paths and workflow labels have been generalized. Existing
integrations may depend on additional custom nodes and machine configuration.
Review the selected source before enabling a provider, file writer or trace.
The restore tool copies files only. It does not activate services.

## Encoding

| Package | Registered IDs and workflow counts |
|---|---|
| [spark_text_encoder](../custom_nodes/spark_text_encoder) | `SparkTextEncode` (4) |
| [spark_legacy_clip_loader](encoding/spark_legacy_clip_loader) | `CLIPLoaderGGUFDynamicVRAM` (11) |

## Language

| Package | Registered IDs and workflow counts |
|---|---|
| [llama_cpp_chat](language/llama_cpp_chat) | `LlamaCppBenchmarkControl` (8), `LlamaCppBenchmarkReport` (8), `LlamaCppChat` (23), `LlamaCppIdeogramEncode` (0), `LlamaCppImageNames` (8), `LlamaCppKreaRowPrompt` (8), `LlamaCppModelTiming` (8), `LlamaCppSaveImage` (1), `LlamaCppSelectPrompt` (0), `SparkPromptModels` (0) |
| [llama_cpp_image_prompt_action](language/llama_cpp_image_prompt_action) | `LlamaCppImagePromptAction` (3) |
| [llama_prompt_presets](language/llama_prompt_presets) | `LlamaPromptPresets` (3) |
| [spark_inkling_gguf](language/spark_inkling_gguf) | `SparkInklingPrompt` (0), `SparkLlamaModel` (3), `SparkLlamaRewrite` (3), `SparkLlamaServer` (3), `SparkLlamaStatus` (3) |
| [spark_krea_llama](language/spark_krea_llama) | `KreaDescribeFiveImages` (4), `KreaLocalPrompt` (22) |
| [spark_vision_benchmark](language/spark_vision_benchmark) | `SparkVisionBenchmark` (3), `SparkVisionBenchmarkScores` (3) |
| [llama_cpp_v2_trace](language/llama_cpp_v2_trace) | Integration helper |

## Generation

| Package | Registered IDs and workflow counts |
|---|---|
| [seedream_catalog](generation/seedream_catalog) | `SeedreamApplyCaptionedReferences` (3), `SeedreamApprovedRequests` (0), `SeedreamBodyPoseReferences` (5), `SeedreamCaptionReview` (6), `SeedreamCaptionSlots` (3), `SeedreamCatalogImage` (0), `SeedreamCatalogSave` (5), `SeedreamCollectCaptions` (3), `SeedreamCompositeEditTracks` (2), `SeedreamConfirmedCatalog` (11), `SeedreamConsolidate` (5), `SeedreamCroppedCatalog` (0), `SeedreamDetectorCrop` (0), `SeedreamEditTracks` (4), `SeedreamFinalRequest` (5), `SeedreamFolderCatalog` (0), `SeedreamLlamaChat` (6), `SeedreamPersonBoxSuggestions` (0), `SeedreamProviderChoice` (27), `SeedreamProviderImage` (21), `SeedreamProviderImageRGBA` (7), `SeedreamReferenceRoles` (0), `SeedreamReviewedCaptions` (0), `SeedreamRoleChat` (3), `SeedreamStudiesAssemble` (4), `SeedreamStudiesCaption` (4), `SeedreamStudiesModels` (4), `SeedreamStudiesPhotos` (4), `SeedreamStudiesRefiner` (0), `SeedreamStudiesRunControls` (4), `SeedreamStudiesStageControls` (0), `SeedreamThumbnailRoles` (6) |
| [seedream_reference_writer](generation/seedream_reference_writer) | `SeedreamReferenceMap` (4) |
| [spark_reference_sheet](../custom_nodes/spark_reference_sheet) | `SparkReferenceSheet` (1) |
| [spark_ark_image](../custom_nodes/spark_ark_image) | `SparkArkImageGenerate` (28) |

## Captioning

| Package | Registered IDs and workflow counts |
|---|---|
| [spark_folder_photo_prompts](captioning/spark_folder_photo_prompts) | `SparkAnyPaintGrowMask` (4), `SparkAnyPaintWorkingImage` (4), `SparkCaptionCanvasPreview` (4), `SparkCaptionEffectivePrompt` (4), `SparkCaptionEvidence` (3), `SparkCaptionPartRewrite` (0), `SparkCaptionPlaceholderValues` (4), `SparkCaptionRunResults` (4), `SparkCaptionTemplateEditor` (4), `SparkCaptionTemplateStudio` (4), `SparkCaptionVisionLoader` (4), `SparkCaptionWordReview` (4), `SparkCaptionWordingRules` (4), `SparkCheckedAnyPaintPrepare` (4), `SparkFirstCaptionVisionLoader` (4), `SparkFolderKandinskyUpscale` (3), `SparkFolderPhotoPrompts` (4), `SparkFolderThemeOrganizer` (0), `SparkKandinskyBatchResults` (3), `SparkPromptEnhancerLoader` (3), `SparkSAMCoordinates` (3), `SparkWriteEditPrompt` (3) |
| [spark_tensorrt_vision](captioning/spark_tensorrt_vision) | `SparkDinoTensorRTLoader` (0) |
| [photo_organizer](captioning/photo_organizer) | `PhotoFolderOrganizer` (4), `PhotoOrganizerDinoLoader` (4), `PhotoOrganizerProgress` (4) |

## Review

| Package | Registered IDs and workflow counts |
|---|---|
| [anatomy_tagger](review/anatomy_tagger) | `AnatomyFolderImage` (3), `AnatomyFolderReview` (3) |
| [comfyui-subject-review](review/comfyui-subject-review) | `SubjectApprovalDashboard` (5), `SubjectCandidatePlan` (5), `SubjectDatasetExport` (5), `SubjectDatasetLoad` (5), `SubjectDatasetReview` (5), `SubjectReviewNudeNet` (5), `SubjectReviewScaleBox` (5), `SubjectReviewSelect` (5) |
| [subject_review_agreement](review/subject_review_agreement) | `SubjectReviewCompare` (3) |

## Geometry

| Package | Registered IDs and workflow counts |
|---|---|
| [locate_placement](geometry/locate_placement) | `LocateAllPlacementCandidates` (3), `PlacementMasks` (3) |
| [locate_sam_boxes](geometry/locate_sam_boxes) | `LocateAnythingPairBoxes` (3), `LocateSelectPairMask` (3) |
| [spark_da3_nested](geometry/spark_da3_nested) | `DepthAnythingV2Analysis` (3), `DepthAnything_V3` (6), `DownloadAndLoadDepthAnythingV3Model` (6) |
| [spark_gnm_reconstruct](geometry/spark_gnm_reconstruct) | `GNMReconstruct` (0) — opt-in Apache-2.0 (`google/GNM@aa3c115`, `google/gnm-v4`) |
| [comfy_magos_photo_sequence](geometry/comfy_magos_photo_sequence.py) | `MagosOpenPoseSequence` (6), `MagosPhotoTimeline` (6) |
| [comfy_magos_pose_dashboard](geometry/comfy_magos_pose_dashboard) | Integration helper |
| [comfy_single_pose_person](geometry/comfy_single_pose_person.py) | `SinglePosePerson` (0) |
| [llama_pose_motion](geometry/llama_pose_motion.py) | `LlamaPoseMotion` (3) |
| [spark_downscale_1536](geometry/spark_downscale_1536.py) | `SparkDownscaleLongestSide1536` (8) |

## Metadata

| Package | Registered IDs and workflow counts |
|---|---|
| [spark_civitai_export](../custom_nodes/spark_civitai_export) | `SparkCivitaiExport` (82) |
| [spark_image_output](metadata/spark_image_output/README.md) | `CivitaiTwoPassSave` (1), `CivitaiWorkflowSave` (1), `SparkInspectImage` (0), `SparkPrepareImage` (0), `SparkSavePreparedImage` (0) |
| [comfy_krea_civitai_save](metadata/comfy_krea_civitai_save.py) | `KreaCivitaiSaveImage` (1) |
| [spark_contextual_lora](metadata/spark_contextual_lora) | `SparkSelectLoraTriggers` (4) |
| [spark_lora_metadata](metadata/spark_lora_metadata) | `SparkLoraMetadataTags` (11) |
| [comfygo_model_registry](../custom_nodes/comfygo_model_registry) | `ComfygoModelRegistry` (0) |
| [comfy_nas_catalog](metadata/comfy_nas_catalog.py) | Integration helper |
| [comfy_storage_sidebar](metadata/comfy_storage_sidebar.js) | Integration helper |
