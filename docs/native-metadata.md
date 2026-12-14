# Native ComfyUI migration map

[Open the example workflow](native-metadata.json) in ComfyUI 0.48.2. The example uses seven built-in node instances and one unified saver. It needs no model weights. The saver still requires ComfyUI-SeeSee-Civitai-Metadata.

```mermaid
flowchart LR
  A[/Report text/] --> C[[Regex Replace]]
  B[/Editable pattern/] --> C
  C --> D[Preview as Text]
  C --> E[Extract Text from JSON] --> F[Preview steps]
  C -->|metadata_json| G[[Save Image Unified]]
  H[/Image/] --> G --> I[(PNG)]
  classDef native fill:#e1efff,stroke:#24629b,color:#123756
  class A,B,C,D,E,F,H native
```

1. Replace the sample text with a report string. The sample does not read your sampler automatically.
2. Edit the pattern and replacement together. The three numeric groups produce `{"seed":8241,"steps":28,"cfg":6.5}`. Keep JSON numbers unquoted. Regex substitution does not escape arbitrary text.
3. Check the full JSON preview and the extracted steps. Connect the real image in place of Empty Image. Use Save Text with JSON format for a standalone file.
4. Run the saver. Read the PNG field `spark_metadata`. It is independent of Civitai parameters and does not override traced settings. External sites may ignore it. Keep credentials out of reports.

If the pattern misses, Regex Replace passes through the original string. The saver rejects invalid JSON and non-object values. A valid object passes through. Server metadata suppression takes precedence.

<!-- native-record:begin own-total -->

## Decisions for 94 node types

<!-- native-record:end own-total -->

These are migration candidates based on the node interfaces and implementation. Test the indicated behavior before changing existing graphs. Native replacements cover computation. Custom widgets and saved node IDs can still require migration.

<!-- native-record:begin own-native-node -->

### Native node (5)

| Current node | Native option | Behavior to preserve |
|---|---|---|
| `SeedreamProviderChoice` | PrimitiveBoolean | Label true as Comfy balance and false as BytePlus. |
| `SparkCaptionCanvasPreview` | PreviewAny | Display the source string. Check dashboard links before removing the custom viewer. |
| `SparkCaptionEffectivePrompt` | PreviewAny | Display the source string. Check dashboard links before removing the custom viewer. |
| `SparkCaptionPlaceholderValues` | PrimitiveStringMultiline | Pass through the same text. Keep the original JSON or rules as the default. |
| `SparkCaptionWordingRules` | PrimitiveStringMultiline | Pass through the same text. Keep the original JSON or rules as the default. |

<!-- native-record:end own-native-node -->

<!-- native-record:begin own-native-subgraph -->

### Native subgraph (4)

| Current node | Native option | Behavior to preserve |
|---|---|---|
| `SeedreamProviderImage` | ComfySwitchNode → SplitImageWithAlpha | Connect both providers. Keep RGB and test lazy selection and bypass wiring. |
| `SeedreamProviderImageRGBA` | ComfySwitchNode → SplitImageWithAlpha → JoinImageWithAlpha | Test RGB, RGBA and bypass. Preserve alpha and add opaque alpha to RGB. |
| `SparkAnyPaintWorkingImage` | GetImageSize → ComfyMathExpression → ImageScale | Cap the longest edge at the input limit. Skip smaller images with ComfySwitchNode. Test rounding, grayscale and Lanczos versus area. |
| `SparkDownscaleLongestSide1536` | GetImageSize → ComfyMathExpression → ImageScale | Cap the longest edge at the input limit. Skip smaller images with ComfySwitchNode. Test rounding, grayscale and Lanczos versus area. |

<!-- native-record:end own-native-subgraph -->

<!-- native-record:begin own-simplify -->

### Simplify (53)

| Current node | Native option | Behavior to preserve |
|---|---|---|
| `CivitaiTwoPassSave` | RegexReplace + JsonExtractString + SaveText | Use the unified saver for PNG fields. Verify specialized paths, metadata and output links before migration. |
| `CivitaiWorkflowSave` | RegexReplace + JsonExtractString + SaveText | Use the unified saver for PNG fields. Verify specialized paths, metadata and output links before migration. |
| `KreaCivitaiSaveImage` | RegexReplace + JsonExtractString + SaveText | Use the unified saver for PNG fields. Verify specialized paths, metadata and output links before migration. |
| `KreaDescribeFiveImages` | StringFormat + JsonExtractString | Configure requests and extract response fields. Keep remote calls and image handling. |
| `KreaLocalPrompt` | StringFormat + StringReplace | Move fixed text and naming rules to templates. Keep row, preset and model selection. |
| `LlamaCppBenchmarkControl` | PrimitiveInt + PrimitiveStringMultiline | Share repeat counts and test prompts. Keep timing and benchmark orchestration. |
| `LlamaCppBenchmarkReport` | PreviewAny + SaveText | Keep scoring or live progress. Share the final report as text. |
| `LlamaCppChat` | StringFormat + JsonExtractString | Configure requests and extract response fields. Keep remote calls and image handling. |
| `LlamaCppImageNames` | StringFormat + StringReplace | Move fixed text and naming rules to templates. Keep row, preset and model selection. |
| `LlamaCppImagePromptAction` | PrimitiveStringMultiline + SaveText | Use native text files where possible. Preserve edit targets and action controls. |
| `LlamaCppKreaRowPrompt` | StringFormat + StringReplace | Move fixed text and naming rules to templates. Keep row, preset and model selection. |
| `LlamaCppSaveImage` | RegexReplace + JsonExtractString + SaveText | Use the unified saver for PNG fields. Verify specialized paths, metadata and output links before migration. |
| `LlamaPromptPresets` | StringFormat + StringReplace | Move fixed text and naming rules to templates. Keep row, preset and model selection. |
| `LocateSelectPairMask` | MaskComposite + PreviewImage | Keep point conversion, pair selection or placement logic. |
| `PhotoOrganizerProgress` | PreviewAny + SaveText | Keep scoring or live progress. Share the final report as text. |
| `PlacementMasks` | MaskComposite + PreviewImage | Keep point conversion, pair selection or placement logic. |
| `SeedreamApplyCaptionedReferences` | ImageFromBatch + PreviewAny | Use native selection for uniform image batches. Keep reference IDs and caption bindings. |
| `SeedreamBodyPoseReferences` | LoadImage + ImageCrop | Keep folder permissions, crop coordinates and reference ordering. |
| `SeedreamCaptionSlots` | ImageFromBatch + PreviewAny | Use native selection for uniform image batches. Keep reference IDs and caption bindings. |
| `SeedreamCatalogSave` | RegexReplace + JsonExtractString + SaveText | Use the unified saver for PNG fields. Verify specialized paths, metadata and output links before migration. |
| `SeedreamCollectCaptions` | StringConcatenate + StringFormat | Join fixed text natively. Preserve role order, optional slots and request validation. |
| `SeedreamCompositeEditTracks` | BranchNode + ImageCompositeMasked | Use native route selection. Keep edit history and track identity. |
| `SeedreamConsolidate` | StringConcatenate + StringFormat | Join fixed text natively. Preserve role order, optional slots and request validation. |
| `SeedreamEditTracks` | BranchNode + ImageCompositeMasked | Use native route selection. Keep edit history and track identity. |
| `SeedreamFinalRequest` | StringConcatenate + StringFormat | Join fixed text natively. Preserve role order, optional slots and request validation. |
| `SeedreamLlamaChat` | StringFormat + JsonExtractString | Configure requests and extract response fields. Keep remote calls and image handling. |
| `SeedreamReferenceMap` | ImageFromBatch + PreviewAny | Use native selection for uniform image batches. Keep reference IDs and caption bindings. |
| `SeedreamRoleChat` | StringFormat + JsonExtractString | Configure requests and extract response fields. Keep remote calls and image handling. |
| `SeedreamStudiesAssemble` | StringConcatenate + StringFormat | Join fixed text natively. Preserve role order, optional slots and request validation. |
| `SeedreamStudiesCaption` | StringFormat + JsonExtractString | Configure requests and extract response fields. Keep remote calls and image handling. |
| `SeedreamStudiesModels` | PrimitiveString + BranchNode | Fixed model IDs can use text. Keep dynamic discovery and validation. |
| `SeedreamStudiesPhotos` | LoadImage + ImageCrop | Keep folder permissions, crop coordinates and reference ordering. |
| `SeedreamStudiesRunControls` | StringTrim + PreviewAny | Keep empty prompt rejection and forced execution per queued item. |
| `SparkAnyPaintGrowMask` | GrowMask | Keep detection union and the empty mask fallback. |
| `SparkCaptionRunResults` | PreviewAny + SaveText | Expose a string report alongside the structured results. Keep interactive review. |
| `SparkCaptionTemplateEditor` | PrimitiveStringMultiline + StringFormat | Keep preset management and typed settings. Escape literal braces. |
| `SparkCaptionTemplateStudio` | PrimitiveStringMultiline + StringFormat | Keep preset management and typed settings. Escape literal braces. |
| `SparkCaptionWordReview` | PreviewAny + SaveText | Expose a string report alongside the structured results. Keep interactive review. |
| `SparkCheckedAnyPaintPrepare` | MaskToImage + ImageCrop | Keep input checks and mask preparation rules. |
| `SparkFolderKandinskyUpscale` | LoadImage + PreviewImage + SaveText | Keep folder traversal, model inference and per-file bookkeeping. |
| `SparkFolderPhotoPrompts` | LoadImage + PreviewImage + SaveText | Keep folder traversal, model inference and per-file bookkeeping. |
| `SparkKandinskyBatchResults` | PreviewAny + SaveText | Expose a string report alongside the structured results. Keep interactive review. |
| `SparkLlamaModel` | PrimitiveString + BranchNode | Fixed model IDs can use text. Keep dynamic discovery and validation. |
| `SparkLlamaRewrite` | StringFormat + JsonExtractString | Configure requests and extract response fields. Keep remote calls and image handling. |
| `SparkLoraMetadataTags` | RegexExtract + StringConcatenate | Parse returned text. Keep resource lookup and trigger provenance. |
| `SparkSAMCoordinates` | MaskComposite + PreviewImage | Keep point conversion, pair selection or placement logic. |
| `SparkSelectLoraTriggers` | RegexExtract + StringConcatenate | Parse returned text. Keep resource lookup and trigger provenance. |
| `SparkVisionBenchmark` | PrimitiveInt + PrimitiveStringMultiline | Share repeat counts and test prompts. Keep timing and benchmark orchestration. |
| `SparkVisionBenchmarkScores` | PreviewAny + SaveText | Keep scoring or live progress. Share the final report as text. |
| `SparkWriteEditPrompt` | PrimitiveStringMultiline + SaveText | Use native text files where possible. Preserve edit targets and action controls. |
| `SubjectDatasetExport` | PreviewImage + SaveText | Keep comparisons, approval state and dataset export rules. |
| `SubjectReviewCompare` | PreviewImage + SaveText | Keep comparisons, approval state and dataset export rules. |
| `SubjectReviewScaleBox` | GetImageSize + ComfyMathExpression | Keep the adapter that scales every bounding box. |

<!-- native-record:end own-simplify -->

<!-- native-record:begin own-retain -->

### Retain (32)

| Current node | Native option | Behavior to preserve |
|---|---|---|
| `AnatomyFolderImage` | Use native inputs or previews | Maintain folder state, review decisions or reference assignments. |
| `AnatomyFolderReview` | Use native inputs or previews | Maintain folder state, review decisions or reference assignments. |
| `CLIPLoaderGGUFDynamicVRAM` | Use native inputs or previews | Keep model-specific loading, placement and typed outputs. |
| `DepthAnythingV2Analysis` | Use native inputs or previews | Preserve specialized inference, grouping or detection decisions. |
| `DepthAnything_V3` | Use native inputs or previews | Preserve specialized inference, grouping or detection decisions. |
| `DownloadAndLoadDepthAnythingV3Model` | Use native inputs or previews | Keep model-specific loading, placement and typed outputs. |
| `LinkedChecklist` | Use native inputs or previews | Keep interactive controls and coordinated selection or timeline state. |
| `LlamaCppModelTiming` | Use native inputs or previews | Keep service communication, health checks, timing or remote execution. |
| `LlamaPoseMotion` | Use native inputs or previews | Keep interactive controls and coordinated selection or timeline state. |
| `LocateAllPlacementCandidates` | Use native inputs or previews | Preserve specialized inference, grouping or detection decisions. |
| `LocateAnythingPairBoxes` | Use native inputs or previews | Preserve specialized inference, grouping or detection decisions. |
| `MagosOpenPoseSequence` | Use native inputs or previews | Keep interactive controls and coordinated selection or timeline state. |
| `MagosPhotoTimeline` | Use native inputs or previews | Keep interactive controls and coordinated selection or timeline state. |
| `PhotoFolderOrganizer` | Use native inputs or previews | Preserve specialized inference, grouping or detection decisions. |
| `PhotoOrganizerDinoLoader` | Use native inputs or previews | Keep model-specific loading, placement and typed outputs. |
| `SeedreamCaptionReview` | Use native inputs or previews | Maintain folder state, review decisions or reference assignments. |
| `SeedreamConfirmedCatalog` | Use native inputs or previews | Maintain folder state, review decisions or reference assignments. |
| `SeedreamThumbnailRoles` | Use native inputs or previews | Maintain folder state, review decisions or reference assignments. |
| `SparkArkImageGenerate` | Use native inputs or previews | Keep service communication, health checks, timing or remote execution. |
| `SparkCaptionEvidence` | Use native inputs or previews | Preserve specialized inference, grouping or detection decisions. |
| `SparkCaptionVisionLoader` | Use native inputs or previews | Keep model-specific loading, placement and typed outputs. |
| `SparkFirstCaptionVisionLoader` | Use native inputs or previews | Keep model-specific loading, placement and typed outputs. |
| `SparkLlamaServer` | Use native inputs or previews | Keep service communication, health checks, timing or remote execution. |
| `SparkLlamaStatus` | Use native inputs or previews | Keep service communication, health checks, timing or remote execution. |
| `SparkPromptEnhancerLoader` | Use native inputs or previews | Keep model-specific loading, placement and typed outputs. |
| `SparkTextEncode` | Use native inputs or previews | Keep service communication, health checks, timing or remote execution. |
| `SubjectApprovalDashboard` | Use native inputs or previews | Maintain folder state, review decisions or reference assignments. |
| `SubjectCandidatePlan` | Use native inputs or previews | Maintain folder state, review decisions or reference assignments. |
| `SubjectDatasetLoad` | Use native inputs or previews | Maintain folder state, review decisions or reference assignments. |
| `SubjectDatasetReview` | Use native inputs or previews | Maintain folder state, review decisions or reference assignments. |
| `SubjectReviewNudeNet` | Use native inputs or previews | Preserve specialized inference, grouping or detection decisions. |
| `SubjectReviewSelect` | Use native inputs or previews | Preserve specialized inference, grouping or detection decisions. |

<!-- native-record:end own-retain -->
