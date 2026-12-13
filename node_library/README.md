# ComfyUI node library

The inventory records a live ComfyUI 0.48.2 installation on 2026-12-13.
It covers 110 registered node types and 33 packages, including four helpers
that register UI or server behavior without adding a node. The counts in
[inventory.json](inventory.json) are saved graphs using each type, including
nested subgraphs, across 100 workflows. A zero means no saved graph referenced
that type. Registration and usage do not establish authorship. The collection
includes local adapters and customized upstream software.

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
- **Generation** includes the runtime variant of spark_ark_image. Install only
  one copy. External generation can send images to a provider and incur fees.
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
| [spark_text_encoder](../custom_nodes/spark_text_encoder) | `SparkTextEncode` (2) |
| [spark_legacy_clip_loader](encoding/spark_legacy_clip_loader) | `CLIPLoaderGGUFDynamicVRAM` (9) |

## Language

| Package | Registered IDs and workflow counts |
|---|---|
| [llama_cpp_chat](language/llama_cpp_chat) | `LlamaCppBenchmarkControl` (6), `LlamaCppBenchmarkReport` (6), `LlamaCppChat` (21), `LlamaCppImageNames` (6), `LlamaCppKreaRowPrompt` (6), `LlamaCppModelTiming` (6), `LlamaCppSaveImage` (2), `LlamaCppSelectPrompt` (0) |
| [llama_cpp_image_prompt_action](language/llama_cpp_image_prompt_action) | `LlamaCppImagePromptAction` (1) |
| [llama_prompt_presets](language/llama_prompt_presets) | `LlamaPromptPresets` (1) |
| [spark_inkling_gguf](language/spark_inkling_gguf) | `SparkInklingPrompt` (0), `SparkLlamaModel` (1), `SparkLlamaRewrite` (1), `SparkLlamaServer` (1), `SparkLlamaStatus` (1) |
| [spark_krea_llama](language/spark_krea_llama) | `KreaDescribeFiveImages` (2), `KreaLocalPrompt` (20) |
| [spark_vision_benchmark](language/spark_vision_benchmark) | `SparkVisionBenchmark` (1), `SparkVisionBenchmarkScores` (1) |
| [llama_cpp_v2_trace](language/llama_cpp_v2_trace) | Integration helper |

## Generation

| Package | Registered IDs and workflow counts |
|---|---|
| [seedream_catalog](generation/seedream_catalog) | `SeedreamApplyCaptionedReferences` (1), `SeedreamApprovedRequests` (0), `SeedreamBodyPoseReferences` (3), `SeedreamCaptionReview` (4), `SeedreamCaptionSlots` (1), `SeedreamCatalogImage` (0), `SeedreamCatalogSave` (4), `SeedreamCollectCaptions` (1), `SeedreamCompositeEditTracks` (1), `SeedreamConfirmedCatalog` (9), `SeedreamConsolidate` (3), `SeedreamCroppedCatalog` (0), `SeedreamDetectorCrop` (0), `SeedreamEditTracks` (2), `SeedreamFinalRequest` (3), `SeedreamFolderCatalog` (0), `SeedreamLlamaChat` (4), `SeedreamPersonBoxSuggestions` (0), `SeedreamProviderChoice` (26), `SeedreamProviderImage` (20), `SeedreamProviderImageRGBA` (6), `SeedreamReferenceRoles` (0), `SeedreamReviewedCaptions` (0), `SeedreamRoleChat` (1), `SeedreamStudiesAssemble` (2), `SeedreamStudiesCaption` (2), `SeedreamStudiesModels` (2), `SeedreamStudiesPhotos` (2), `SeedreamStudiesRefiner` (0), `SeedreamStudiesRunControls` (2), `SeedreamStudiesStageControls` (0), `SeedreamThumbnailRoles` (4) |
| [seedream_reference_writer](generation/seedream_reference_writer) | `SeedreamReferenceMap` (2) |
| [spark_ark_image](generation/spark_ark_image) | `SparkArkImageGenerate` (26) |

## Captioning

| Package | Registered IDs and workflow counts |
|---|---|
| [spark_folder_photo_prompts](captioning/spark_folder_photo_prompts) | `SparkAnyPaintGrowMask` (2), `SparkAnyPaintWorkingImage` (2), `SparkCaptionCanvasPreview` (2), `SparkCaptionEffectivePrompt` (2), `SparkCaptionEvidence` (1), `SparkCaptionPartRewrite` (0), `SparkCaptionPlaceholderValues` (2), `SparkCaptionRunResults` (2), `SparkCaptionTemplateEditor` (2), `SparkCaptionTemplateStudio` (2), `SparkCaptionVisionLoader` (2), `SparkCaptionWordReview` (2), `SparkCaptionWordingRules` (2), `SparkCheckedAnyPaintPrepare` (2), `SparkFirstCaptionVisionLoader` (2), `SparkFolderKandinskyUpscale` (1), `SparkFolderPhotoPrompts` (2), `SparkFolderThemeOrganizer` (0), `SparkKandinskyBatchResults` (1), `SparkPromptEnhancerLoader` (1), `SparkSAMCoordinates` (1), `SparkWriteEditPrompt` (1) |
| [spark_tensorrt_vision](captioning/spark_tensorrt_vision) | `SparkDinoTensorRTLoader` (0) |
| [photo_organizer](captioning/photo_organizer) | `PhotoFolderOrganizer` (2), `PhotoOrganizerDinoLoader` (2), `PhotoOrganizerProgress` (2) |

## Review

| Package | Registered IDs and workflow counts |
|---|---|
| [anatomy_tagger](review/anatomy_tagger) | `AnatomyFolderImage` (1), `AnatomyFolderReview` (1) |
| [comfyui-subject-review](review/comfyui-subject-review) | `SubjectApprovalDashboard` (3), `SubjectCandidatePlan` (3), `SubjectDatasetExport` (3), `SubjectDatasetLoad` (3), `SubjectDatasetReview` (3), `SubjectReviewNudeNet` (3), `SubjectReviewScaleBox` (3), `SubjectReviewSelect` (3) |
| [subject_review_agreement](review/subject_review_agreement) | `SubjectReviewCompare` (1) |

## Geometry

| Package | Registered IDs and workflow counts |
|---|---|
| [locate_placement](geometry/locate_placement) | `LocateAllPlacementCandidates` (1), `PlacementMasks` (1) |
| [locate_sam_boxes](geometry/locate_sam_boxes) | `LocateAnythingPairBoxes` (1), `LocateSelectPairMask` (1) |
| [spark_da3_nested](geometry/spark_da3_nested) | `DepthAnythingV2Analysis` (1), `DepthAnything_V3` (4), `DownloadAndLoadDepthAnythingV3Model` (4) |
| [comfy_magos_photo_sequence](geometry/comfy_magos_photo_sequence.py) | `MagosOpenPoseSequence` (4), `MagosPhotoTimeline` (4) |
| [comfy_magos_pose_dashboard](geometry/comfy_magos_pose_dashboard) | Integration helper |
| [comfy_single_pose_person](geometry/comfy_single_pose_person.py) | `SinglePosePerson` (0) |
| [llama_pose_motion](geometry/llama_pose_motion.py) | `LlamaPoseMotion` (1) |
| [spark_downscale_1536](geometry/spark_downscale_1536.py) | `SparkDownscaleLongestSide1536` (6) |

## Metadata

| Package | Registered IDs and workflow counts |
|---|---|
| [spark_image_output](metadata/spark_image_output/README.md) | `CivitaiTwoPassSave` (1), `CivitaiWorkflowSave` (46) |
| [comfy_krea_civitai_save](metadata/comfy_krea_civitai_save.py) | `KreaCivitaiSaveImage` (5) |
| [spark_contextual_lora](metadata/spark_contextual_lora) | `SparkSelectLoraTriggers` (2) |
| [spark_lora_metadata](metadata/spark_lora_metadata) | `SparkLoraMetadataTags` (9) |
| [comfygo_model_registry](../custom_nodes/comfygo_model_registry) | `ComfygoModelRegistry` (0) |
| [comfy_nas_catalog](metadata/comfy_nas_catalog.py) | Integration helper |
| [comfy_storage_sidebar](metadata/comfy_storage_sidebar.js) | Integration helper |
