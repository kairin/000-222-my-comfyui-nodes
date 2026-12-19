# Native node migration

This guide explains how to check the migration record, render status tables, and
migrate a copy of a saved workflow to native ComfyUI nodes.

All user commands are subcommands of `comfygo workflow`. The test installation
rules are in [development](development.md#test-installation).

## NAT-01 replacement order

The owner's goal is to minimize third-party dependencies while preserving
workflow behavior. Apply this order to each function of a third-party node.

1. Use a built-in ComfyUI node when it covers the function.
2. Try a graph of built-in nodes when no single node covers it.
3. Keep every part that built-ins can handle in the graph. Identify the
   precise behavior still missing and document which combinations fell short.
4. Implement a project-owned node only for that demonstrated gap. If the
   evidence is incomplete, record the open question before proposing code.

### Plan by shared capability

Group requests by the behavior workflows need before assigning file edits.
Use these groups to find opportunities for reuse. Split a group when the
inputs, outputs or required behavior differ.

| Capability | What to compare across workflows |
|---|---|
| Detection and bounding boxes | Target classes, confidence thresholds, coordinates and empty results |
| Segmentation and masking | Prompt inputs, mask polarity, edges and multiple subjects |
| Face, hand and region detailing | Region selection, processing order and overlap |
| Cropping, processing and stitching | Padding, resizing, placement and preservation outside the mask |
| Depth and pose estimation | Depth range and polarity, or keypoint layout and missing joints |
| Model loading and conditioning | Weight formats, encoder compatibility and conditioning outputs |

For each proposed replacement, list the consuming workflows and trace which
paths execute. Assign one owner to the shared graph. Compare it with the
original on representative inputs before adapting it to other workflows.
Check each consumer's wiring and output separately. A shared test covers
only the behavior and runtime it exercised. If the graph changes, revisit
only consumers and results that depend on the changed behavior.

### LOCAL-01 local model selection

Plan model selection once per shared loader and verify each consumer.
Inspect the actual prompt, including subgraphs, LoRA tags, encoders, VAEs,
detectors, upscalers and any loader that chooses weights dynamically.

1. Search the machine's local model folders first. Prefer the direct,
   loader-visible relative path. Use a registered local alias if necessary.
   Check each link and backing mount before opening files. A local-looking
   path can point to network storage.
2. Verify the intended weights using available identifiers, trusted hashes
   or provenance. Check architecture, format, quantization and loader inputs.
   Matching filenames or model families alone do not prove equivalence.
3. In a migration candidate, select the verified local path explicitly.
   Searching local roots first cannot fix a saved name beginning with
   `NAS/` when the local file has a different relative path.
4. If no match is verified, document the missing component and compatible
   alternatives for review before considering nonlocal storage or downloads.
   Treat a change of weights as a separate decision and recheck its consumers.

MSI32GB runs ComfyUI with local storage only. Stop before submission if a
required model resolves to network storage or remains unresolved. Record the
selected local paths and check the final prompt again after any changes.
Keep unrelated local-only tests moving.

For each MSI32GB release, keep NAS search roots out of the active model
configuration and the LoRA Manager cache. Check local folders for indirect
links to network storage. Keep the storage sidebar, Seedream catalog and
Spark folder picker local. Isolate the service from the NAS mount while
leaving the mount available to other applications.

Check the running service's mount view, GPU, model choices, folder pickers
and registered node types after a restart. Verify replacement weights by
hash or by tracing an alias to the same local file. Check the saved graph,
including subgraphs and tags, and report unresolved references separately
from execution results. A graph may contain an unused model choice.

### Judge responsibilities

- **Impact** lists the affected workflows, required behavior and third-party
  classes and packs before and after the proposed change.
- **Dependencies** identifies shared built-in graphs, prerequisite changes
  and which test results need refreshing.
- **Independent challenge** checks alternatives and asks for evidence that
  a smaller custom implementation cannot cover the gap.
- **Decomposition** separates built-in graph work, any justified project
  code and equivalence tests into tasks with owners and dependencies.

The coordinator includes this guidance in every review packet. The independent
workflow reviewer reports execution, behavior equivalence and dependency
reduction separately. Cite the tested graph, alternatives tried, observed
outputs and any remaining external dependencies. Count a pack as removed
only when no required node still depends on it.

For example, switching the model in Impact Pack's SAMLoader can pass a run
while removing zero third-party classes. Record the model upgrade separately
and leave the dependency open. A cached or bypassed path cannot establish
that its replacement works. Apply the existing verification rules below.

## Visual test SOP

### Stage-specific pass criteria

State what each stage can demonstrate before asking for a rating. Report
execution, fresh computation and visual agreement separately. A later
stage's goal belongs in its own test.

For Q07 (Qwen 2.1 depth), a saved render confirms execution. A cached map
does not verify a fresh depth estimate. Show the source, map and render
together. Score placement Yes when the head and shoulders occupy comparable
positions, scale and angle in front of the background, allowing for aspect
ratio. Score No for a clear shift, turn or crop that changes that layout.
Use Unsure for borderline changes and Can't assess for missing evidence.
Facial identity and exact reproduction are outside this stage. A matched
layout alone cannot establish that depth caused the match. That requires
a controlled comparison with depth disabled.

### Review procedure

This procedure applies to every authorized workflow test, including baselines,
probes, retries and regressions. The coordinator includes it in each assignment.
Keep LOCAL-01 and all test holds in force. Saving evidence grants no permission
to run additional workflows or enable external services.

1. **Plan the evidence.** The judge lists the test question, expected visual
   change, features that must stay unchanged, and every image-producing node,
   output slot, branch and batch. Include source images and references.
2. **Capture each step.** On a test copy, attach built-in Save Image nodes to
   every image output, including intermediate previews, crops, masks converted
   to images, pose and depth maps, segmentation, detail passes, composites and
   finals. Save every frame. Preserve original data alongside visualizations.
   Label decoded latent previews and other derived views. Reuse compatible
   local decoders only. Do not change the production graph, seeds or inputs.
   Collect temporary previews immediately, including on failure or cancellation.
3. **Name and preserve.** Use a fresh local run folder under
   `~/Pictures/ComfyUI-Tests/`. Keep images together in a flat folder.
   Use `test-workflow-purpose-run-step-node-slot-role-frame.png`, for example
   `Q24-Krea-depth-control-r02-s03-n107-o0-depth-map-0001.png`.
   Zero-pad steps and frames. Never overwrite earlier runs. Keep images,
   private prompts and runtime metadata outside Git and off NAS.
4. **Reconcile.** The runner checks that files decode and match the planned
   outputs. Record filenames, source paths, node IDs, frame counts and what
   each step demonstrates in the run index. Mark cached results, skipped
   branches, missing previews and errors explicitly. Retain partial evidence.
   Do not claim complete coverage when a step is missing or silently rerun it.
5. **Review and deliver.** Judges compare references, intermediates and finals.
   Report execution, visual quality and evidence coverage separately. Explain
   what changed, what stayed intact and any defects. The coordinator copies
   the complete set to the user's local review folder, opens it directly with
   `RUST_FEH_START_FOLDER="$absolute_image_folder" rust-feh` and verifies the
   loaded folder, image count and first selection. Give the user a short guide
   to the filenames and findings. No ComfyUI navigation should be required.
6. **Collect the owner's review.** Open a local HTML page with one visible
   pass criterion beside each image, relevant references and full-size zoom.
   Keep prior verdicts out of the question. Offer Yes, No, Unsure and Can't
   assess, optional notes, draft recovery and a final JSON download. Keep
   unanswered items distinct from failures. Use stable image IDs and hashes
   so a later batch can be added without resetting answers.
7. **Ingest and reconcile.** Match the downloaded answers to the run, image
   IDs, hashes and criteria. Reject mismatches and duplicate IDs. Report
   counts and send failures and uncertainties to the judges for review.
   Preserve owner feedback separately from automatic results. Only remove
   temporary review copies after successful ingestion and verification of
   the retained record. Preserve source outputs and the sole copy of any
   feedback.

## Replacement status

Each entry in `docs/native-migration-record.json` has one `status` value.
Entries with `failed`, `not_run`, `own_node_needed`, `retain`, or
`out_of_scope` also require a non-empty `reason` field.

| Status | Meaning | Third-party table label |
|---|---|---|
| `candidate` | Replacement is listed, but tests are not complete. | `not tested` |
| `verified` | All tests pass, behaviours are complete, and editor templates exist. | `verified` |
| `failed` | One or more equivalence or editor checks failed. | `failed` |
| `not_run` | Checks did not run, for example because a pack is not installed. | `not run` |
| `retain` | Keep the existing node. No replacement is planned. | `retain` |
| `own_node_needed` | Core nodes do not cover this node. A new own node is needed. | `not tested` |
| `out_of_scope` | Node is outside this migration scope. | `out of scope` |

An entry can also list open decision identifiers in `blocked_by`. The
migration command refuses any replacement that is not `verified` or has a
non-empty `blocked_by` list.

## Record status summary

<!-- native-record:begin status-summary -->

| Status | Count |
|---|---|
| `candidate` | 115 |
| `not_run` | 12 |
| `own_node_needed` | 35 |
| `retain` | 32 |
| `verified` | 9 |

<!-- native-record:end status-summary -->

## First migration set: own nodes

<!-- native-record:begin first-set-own -->

### Native node (5)

| Current node | Native option | Behavior to preserve |
|---|---|---|
| `SeedreamProviderChoice` | PrimitiveBoolean | Label true as Comfy balance and false as BytePlus. |
| `SparkCaptionCanvasPreview` | PreviewAny | Display the source string. Check dashboard links before removing the custom viewer. |
| `SparkCaptionEffectivePrompt` | PreviewAny | Display the source string. Check dashboard links before removing the custom viewer. |
| `SparkCaptionPlaceholderValues` | PrimitiveStringMultiline | Pass through the same text. Keep the original JSON or rules as the default. |
| `SparkCaptionWordingRules` | PrimitiveStringMultiline | Pass through the same text. Keep the original JSON or rules as the default. |

<!-- native-record:end first-set-own -->

## First migration set: third-party nodes

<!-- native-record:begin first-set-third-party -->

| Node type | Package | Workflows | Instances | Verdict | Type check | Built-in nodes named | Status |
|---|---|---|---|---|---|---|---|
| `ShowText\|pysssss` | ComfyUI-Custom-Scripts | 12 | 76 | CORE-ONLY | pass | `PreviewAny` | not run |
| `LazySwitchKJ` | comfyui-kjnodes | 6 | 8 | CORE-ONLY | pass | `ComfySwitchNode` (experimental) | not run |
| `ImpactConditionalBranch` | ComfyUI-Impact-Pack | 2 | 8 | CORE-ONLY | pass | `ComfySwitchNode` (experimental) | not run |
| `Krea2ControlLoRALoader` | comfyui-krea2-controlnet | 2 | 2 | CORE-ONLY | pass | `LoraLoaderModelOnly` | not run |
| `SimpleRemoveThinkNode` | ComfyUI_Simple_Qwen3-VL-gguf | 2 | 2 | CORE-ONLY | pass | `RegexReplace`, `StringReplace` | not run |
| `FusionText` | ComfyUI-Lora-Auto-Trigger-Words | 1 | 1 | CORE-ONLY | pass | `StringConcatenate` | not run |
| `GetImageSizeAndCount` | comfyui-kjnodes | 1 | 1 | CORE-ONLY | pass | `GetImageSize` | not run |
| `MathExpression\|pysssss` | ComfyUI-Custom-Scripts | 1 | 1 | CORE-ONLY | pass | `ComfyMathExpression` | not run |
| `SomethingToString` | comfyui-kjnodes | 1 | 9 | CORE-ONLY | pass | `PreviewAny` | not run |
| `easy float` | ComfyUI-Easy-Use | 1 | 2 | CORE-ONLY | pass | `PrimitiveFloat` | not run |
| `easy ifElse` | ComfyUI-Easy-Use | 1 | 96 | CORE-ONLY | pass | `ComfySwitchNode` (experimental) | not run |
| `easy showAnything` | ComfyUI-Easy-Use | 1 | 1 | CORE-ONLY | pass | `PreviewAny` | not run |
| `Lora Loader (LoraManager)` | ComfyUI-Lora-Manager | 16 | 34 | CORE-PARTIAL | - | `LoraLoader`, `LoraLoaderModelOnly` | not tested |
| `Text Concatenate` | was-node-suite-comfyui | 10 | 24 | CORE-PARTIAL | - | `StringConcatenate`, `StringFormat` | not tested |
| `IterativeImageUpscale` | ComfyUI-Impact-Pack | 8 | 8 | CORE-PARTIAL | - | `ImageScaleBy`, `KSampler`, `VAEDecode`, `VAEEncode` | not tested |
| `PixelKSampleUpscalerProvider` | ComfyUI-Impact-Pack | 8 | 8 | CORE-PARTIAL | - | `BasicScheduler`, `KSampler`, `KSamplerSelect`, `SamplerCustom` | not tested |
| `KSampler Config (rgthree)` | rgthree-comfy | 6 | 6 | CORE-PARTIAL | - | `KSampler`, `PrimitiveFloat`, `PrimitiveInt` | not tested |
| `ClampFloat` | ComfyUI-Mickmumpitz-Nodes | 5 | 15 | CORE-PARTIAL | - | `ComfyMathExpression` | not tested |
| `Florence2Run` | ComfyUI-Florence2 | 5 | 14 | CORE-PARTIAL | - | `SAM3_Detect`, `TextGenerate` (deprecated), `TextGenerateV2` | not tested |
| `easy blocker` | ComfyUI-Easy-Use | 5 | 11 | CORE-PARTIAL | - | `ComfySwitchNode` (experimental), `SaveImage` | not tested |
| `DWPoseTERenderer` | ComfyUI-Magos-Nodes | 4 | 5 | CORE-PARTIAL | - | `SDPoseDrawKeypoints` | not tested |
| `SeedGenerator` | RES4LYF | 4 | 4 | CORE-PARTIAL | - | `KSampler`, `PrimitiveInt`, `TextGenerateV2` | not tested |
| `easy forLoopEnd` | ComfyUI-Easy-Use | 4 | 4 | CORE-PARTIAL | fail: carries up to 19 values, the built-in loop carries one | `EndLoop`, `StartLoop` | not tested |
| `easy forLoopStart` | ComfyUI-Easy-Use | 4 | 4 | CORE-PARTIAL | fail: carries up to 19 values, the built-in loop carries one | `EndLoop`, `StartLoop` | not tested |
| `AILab_QwenVL_GGUF` | ComfyUI-QwenVL | 3 | 6 | CORE-PARTIAL | - | `TextGenerate` (deprecated), `TextGenerateV2` | not tested |
| `BiRefNetRMBG` | comfyui-rmbg | 3 | 85 | CORE-PARTIAL | - | `LoadBackgroundRemovalModel`, `RemoveBackground`, `InvertMask`, `JoinImageWithAlpha` | not tested |
| `CLIPLoaderGGUF` | ComfyUI-GGUF | 3 | 6 | CORE-PARTIAL | - | `CLIPLoader` | not tested |
| `DWPreprocessor` | comfyui_controlnet_aux | 3 | 4 | CORE-PARTIAL | - | `SDPoseDrawKeypoints`, `SDPoseFaceBBoxes`, `SDPoseKeypointExtractor` | not tested |
| `JoinStringMulti` | comfyui-kjnodes | 3 | 34 | CORE-PARTIAL | - | `StringConcatenate`, `StringFormat` | not tested |
| `OpenposePreprocessor` | comfyui_controlnet_aux | 3 | 3 | CORE-PARTIAL | - | `SDPoseDrawKeypoints`, `SDPoseKeypointExtractor` | not tested |
| `UnetLoaderGGUF` | ComfyUI-GGUF | 3 | 3 | CORE-PARTIAL | - | `UNETLoader` | not tested |
| `CCC_ImageBatchLoader` | ComfyUI-Mickmumpitz-Nodes | 2 | 2 | CORE-PARTIAL | - | `LoadImageDataSetFromFolder` (experimental) | not tested |
| `CR Text Replace` | ComfyUI_Comfyroll_CustomNodes | 2 | 3 | CORE-PARTIAL | fail: three find/replace pairs, `StringReplace` has one | `StringReplace` | not tested |
| `KandinskyImageSR2Loader` | ComfyUI-Kandinsky-ImageSR2 | 2 | 2 | CORE-PARTIAL | - | `ImageUpscaleWithModel`, `UpscaleModelLoader` | not tested |
| `Krea2ControlImageEncode` | comfyui-krea2-controlnet | 2 | 6 | CORE-PARTIAL | - | `ImageScale`, `ImageToMask`, `VAEEncode` | not tested |
| `Krea2EditGroundedEncode` | comfyui-krea2edit | 2 | 4 | CORE-PARTIAL | - | `TextEncodeQwenImageEditPlus` | not tested |
| `MaskToSEGS` | ComfyUI-Impact-Pack | 2 | 2 | CORE-PARTIAL | - | `CropMask`, `ImageCompositeMasked`, `ImageCropToMask` | not tested |
| `Power Lora Loader (rgthree)` | rgthree-comfy | 2 | 4 | CORE-PARTIAL | unclear: its LoRA slots are not in the node list | `LoraLoader` | not tested |
| `Save Text File` | was-node-suite-comfyui | 2 | 2 | CORE-PARTIAL | - | `SaveText` | not tested |
| `SimpleQwenVLggufV2` | ComfyUI_Simple_Qwen3-VL-gguf | 2 | 2 | CORE-PARTIAL | - | `TextEncodeQwenImageEditPlus`, `TextGenerate` (deprecated), `TextGenerateV2` | not tested |
| `AILab_QwenVL` | ComfyUI-QwenVL | 1 | 1 | CORE-PARTIAL | - | `TextGenerate` (deprecated), `TextGenerateV2` | not tested |
| `AutoCropFaces` | ComfyUI-AutoCropFaces | 1 | 2 | CORE-PARTIAL | - | `CropByBBoxes`, `ImageCropV2`, `LoadMediaPipeFaceLandmarker`, `MediaPipeFaceMask`, `SDPoseFaceBBoxes` | not tested |
| `CCC_BBoxConverter` | ComfyUI-Mickmumpitz-Nodes | 1 | 1 | CORE-PARTIAL | - | `RegexReplace` | not tested |
| `CCC_BranchGate` | ComfyUI-Mickmumpitz-Nodes | 1 | 1 | CORE-PARTIAL | unclear | `ComfySwitchNode` (experimental), `PrimitiveBoolean` | not tested |
| `CCC_ShowImageTextPairs` | ComfyUI-Mickmumpitz-Nodes | 1 | 4 | CORE-PARTIAL | - | `PreviewAny`, `PreviewImage` | not tested |
| `CR SDXL Aspect Ratio` | ComfyUI_Comfyroll_CustomNodes | 1 | 1 | CORE-PARTIAL | fail: preset list, swap flag and upscale factor have no single built-in node | `EmptyLatentImage` | not tested |
| `DetailerForEach` | ComfyUI-Impact-Pack | 1 | 1 | CORE-PARTIAL | - | `ImageCompositeMasked`, `ImageCropToMask`, `InpaintModelConditioning`, `KSampler`, `VAEDecode`, `VAEEncodeForInpaint` | not tested |
| `IPAdapterAdvanced` | comfyui_ipadapter_plus | 1 | 1 | CORE-PARTIAL | - | `CLIPVisionEncode`, `CLIPVisionLoader`, `StyleModelApply` | not tested |
| `Image Comparer (rgthree)` | rgthree-comfy | 1 | 2 | CORE-PARTIAL | - | `ImageStitch`, `PreviewImage` | not tested |
| `Image Resize (rgthree)` | rgthree-comfy | 1 | 1 | CORE-PARTIAL | not checked | `ImageScale` | not tested |
| `Image Save` | was-node-suite-comfyui | 1 | 1 | CORE-PARTIAL | - | `SaveImage`, `SaveImageAdvanced` | not tested |
| `ImageCollect` | ComfyUI-Mickmumpitz-Nodes | 1 | 24 | CORE-PARTIAL | - | `BatchImagesNode` | not tested |
| `ImageCollectUnpack` | ComfyUI-Mickmumpitz-Nodes | 1 | 1 | CORE-PARTIAL | - | `BatchImagesNode`, `GetImageSize`, `ImageScale` | not tested |
| `ImageResizeKJv2` | comfyui-kjnodes | 1 | 3 | CORE-PARTIAL | - | `ResizeAndPadImage` | not tested |
| `ImpactInversedSwitch` | ComfyUI-Impact-Pack | 1 | 1 | CORE-PARTIAL | - | `ComfySwitchNode` (experimental), `SaveImage` | not tested |
| `KandinskyImageSR2Upscale` | ComfyUI-Kandinsky-ImageSR2 | 1 | 1 | CORE-PARTIAL | - | `ImageScaleBy`, `ImageUpscaleWithModel` | not tested |
| `LoRA Text Loader (LoraManager)` | ComfyUI-Lora-Manager | 1 | 1 | CORE-PARTIAL | - | `LoraLoader`, `LoraLoaderModelOnly` | not tested |
| `Lora Loader Stack (rgthree)` | rgthree-comfy | 1 | 1 | CORE-PARTIAL | fail: four LoRA slots, `LoraLoader` has one | `LoraLoader` | not tested |
| `LoraLoaderStackedAdvanced` | ComfyUI-Lora-Auto-Trigger-Words | 1 | 10 | CORE-PARTIAL | - | `LoraLoader` | not tested |
| `MaskDetailerPipe` | ComfyUI-Impact-Pack | 1 | 1 | CORE-PARTIAL | - | `ImageCompositeMasked`, `ImageCropToMask`, `InpaintModelConditioning`, `KSampler`, `VAEDecode`, `VAEEncodeForInpaint` | not tested |
| `MaskDirectionalExtend` | ComfyUI-Mickmumpitz-Nodes | 1 | 1 | CORE-PARTIAL | - | `GrowMask`, `ImageBlur`, `MaskComposite` | not tested |
| `SAMDetectorCombined` | ComfyUI-Impact-Pack | 1 | 1 | CORE-PARTIAL | - | `SAM3_Detect` | not tested |
| `SeedVR2LoadDiTModel` | ComfyUI-SeedVR2_VideoUpscaler | 1 | 1 | CORE-PARTIAL | - | `SeedVR2Conditioning`, `UNETLoader` | not tested |
| `SeedVR2LoadVAEModel` | ComfyUI-SeedVR2_VideoUpscaler | 1 | 1 | CORE-PARTIAL | - | `VAELoader` | not tested |
| `SeedVR2VideoUpscaler` | ComfyUI-SeedVR2_VideoUpscaler | 1 | 1 | CORE-PARTIAL | - | `SeedVR2Conditioning`, `SeedVR2PostProcessing`, `SeedVR2Preprocess`, `SeedVR2TemporalChunk`, `SeedVR2TemporalMerge`, `UNETLoader`, `VAELoader` | not tested |
| `StringConstantMultiline` | comfyui-kjnodes | 1 | 26 | CORE-PARTIAL | - | `PrimitiveStringMultiline`, `RegexReplace` | not tested |
| `TagsSelector` | ComfyUI-Lora-Auto-Trigger-Words | 1 | 10 | CORE-PARTIAL | - | `StringConcatenate`, `StringReplace` | not tested |
| `ToBasicPipe` | ComfyUI-Impact-Pack | 1 | 1 | CORE-PARTIAL | - | - | not tested |
| `easy imageBatchToImageList` | ComfyUI-Easy-Use | 1 | 1 | CORE-PARTIAL | - | - | not tested |
| `easy imageListToImageBatch` | ComfyUI-Easy-Use | 1 | 1 | CORE-PARTIAL | - | - | not tested |
| `easy loraStackApply` | ComfyUI-Easy-Use | 1 | 1 | CORE-PARTIAL | - | `LoraLoader` | not tested |
| `easy stylesSelector` | ComfyUI-Easy-Use | 1 | 1 | CORE-PARTIAL | - | `PrimitiveStringMultiline`, `StringReplace` | not tested |
| `UltralyticsDetectorProvider` | ComfyUI-Impact-Subpack | 17 | 32 | NEEDS-OWN-NODE | - | `RTDETR_detect` | not tested |
| `FaceDetailer` | ComfyUI-Impact-Pack | 15 | 31 | NEEDS-OWN-NODE | - | `CropByBBoxes`, `ImageCompositeMasked`, `ImageCropToMask`, `InpaintModelConditioning`, `KSampler`, `RTDETR_detect`, `SAM3_Detect`, `VAEDecode`, `VAEEncodeForInpaint` | not tested |
| `SAMLoader` | ComfyUI-Impact-Pack | 13 | 13 | NEEDS-OWN-NODE | - | `SAM3_Detect` | not tested |
| `GGUFLoaderKJ` | comfyui-kjnodes | 11 | 11 | NEEDS-OWN-NODE | - | `UNETLoader` | not tested |
| `Florence2ModelLoader` | ComfyUI-Florence2 | 5 | 10 | NEEDS-OWN-NODE | - | - | not tested |
| `DWPoseTEEditor` | ComfyUI-Magos-Nodes | 4 | 5 | NEEDS-OWN-NODE | - | - | not tested |
| `DepthPro2Estimate` | ComfyUI-DepthPro2 | 4 | 16 | NEEDS-OWN-NODE | - | - | not tested |
| `DepthPro2Loader` | ComfyUI-DepthPro2 | 4 | 16 | NEEDS-OWN-NODE | - | - | not tested |
| `BboxDetectorSEGS` | ComfyUI-Impact-Pack | 3 | 6 | NEEDS-OWN-NODE | - | `RTDETR_detect` | not tested |
| `DepthAnythingV2Preprocessor` | comfyui_controlnet_aux | 3 | 3 | NEEDS-OWN-NODE | - | - | not tested |
| `ImpactExecutionOrderController` | ComfyUI-Impact-Pack | 3 | 9 | NEEDS-OWN-NODE | - | `ComfySwitchNode` (experimental) | not tested |
| `SegmDetectorSEGS` | ComfyUI-Impact-Pack | 3 | 6 | NEEDS-OWN-NODE | - | `SAM3_Detect` | not tested |
| `SegsToCombinedMask` | ComfyUI-Impact-Pack | 3 | 10 | NEEDS-OWN-NODE | - | `MaskComposite`, `MediaPipeFaceMask`, `SAM3_Detect` | not tested |
| `AILab_Florence2ToCoordinates` | comfyui-rmbg | 2 | 4 | NEEDS-OWN-NODE | - | `SAM3_Detect` | not tested |
| `DownloadAndLoadFlorence2Lora` | ComfyUI-Florence2 | 2 | 4 | NEEDS-OWN-NODE | - | - | not tested |
| `ImpactSEGSOrderedFilter` | ComfyUI-Impact-Pack | 2 | 9 | NEEDS-OWN-NODE | - | - | not tested |
| `ImpactSEGSToBoundingBoxes` | ComfyUI-Impact-Pack | 2 | 2 | NEEDS-OWN-NODE | - | `RTDETR_detect`, `SAM3_Detect` | not tested |
| `Krea2ControlApply` | comfyui-krea2-controlnet | 2 | 6 | NEEDS-OWN-NODE | - | `ControlNetApplyAdvanced` | not tested |
| `Krea2EditModelPatch` | comfyui-krea2edit | 2 | 2 | NEEDS-OWN-NODE | - | `ReferenceLatent` | not tested |
| `MOSSAnyPaintEncode` | moss-anypaint | 2 | 3 | NEEDS-OWN-NODE | - | - | not tested |
| `MOSSAnyPaintModelPatch` | moss-anypaint | 2 | 2 | NEEDS-OWN-NODE | - | - | not tested |
| `ONNXDetectorProvider` | ComfyUI-Impact-Pack | 2 | 2 | NEEDS-OWN-NODE | - | - | not tested |
| `CCC_DatasetReviewer` | ComfyUI-Mickmumpitz-Nodes | 1 | 1 | NEEDS-OWN-NODE | - | `LoadImageTextDataSetFromFolder` (experimental) | not tested |
| `CCC_FaceAreaBatchSplitter` | ComfyUI-Mickmumpitz-Nodes | 1 | 2 | NEEDS-OWN-NODE | - | `MediaPipeFaceMask` | not tested |
| `CCC_PromptStudio` | ComfyUI-Mickmumpitz-Nodes | 1 | 1 | NEEDS-OWN-NODE | - | `ComfySwitchNode` (experimental), `PrimitiveStringMultiline`, `StringReplace` | not tested |
| `CCC_TextBatchLoader` | ComfyUI-Mickmumpitz-Nodes | 1 | 1 | NEEDS-OWN-NODE | - | `LoadImageTextDataSetFromFolder` (experimental) | not tested |
| `DepthPro2SaveFloat` | ComfyUI-DepthPro2 | 1 | 2 | NEEDS-OWN-NODE | - | `SaveImage` | not tested |
| `IPAdapterUnifiedLoader` | comfyui_ipadapter_plus | 1 | 1 | NEEDS-OWN-NODE | - | `CLIPVisionLoader`, `StyleModelLoader` | not tested |
| `IdentityGuidance` | ComfyUI-Flux2Klein-Enhancer | 1 | 1 | NEEDS-OWN-NODE | - | `FluxGuidance` | not tested |
| `ImageCropByMaskAndResize` | comfyui-kjnodes | 1 | 4 | NEEDS-OWN-NODE | - | `CropByBBoxes`, `ImageCropToMask`, `ImageCropV2` | not tested |
| `ImageExists` | ComfyUI-Mickmumpitz-Nodes | 1 | 96 | NEEDS-OWN-NODE | - | `ComfySwitchNode` (experimental) | not tested |
| `ImageUncropByMask` | comfyui-kjnodes | 1 | 4 | NEEDS-OWN-NODE | - | `CropByBBoxes`, `ImageCompositeMasked` | not tested |
| `ImpactIsNotEmptySEGS` | ComfyUI-Impact-Pack | 1 | 1 | NEEDS-OWN-NODE | - | `ComfyMathExpression` | not tested |
| `SavePoseKpsAsJsonFile` | comfyui_controlnet_aux | 1 | 2 | NEEDS-OWN-NODE | - | `BuildPoseFile` | not tested |
| `easy isMaskEmpty` | ComfyUI-Easy-Use | 1 | 6 | NEEDS-OWN-NODE | - | - | not tested |
| `Ideogram4PromptBuilderKJ` | comfyui-kjnodes | 2 | 2 | NOT ASSESSED | - | - | not tested |
| `PointsEditor` | comfyui-kjnodes | 1 | 1 | NOT ASSESSED | - | - | not tested |

<!-- native-record:end first-set-third-party -->

## User commands

All commands below read `docs/native-migration-record.json` by default unless
you pass `--record PATH`. Commands that contact a server use `GET /object_info`
only and never send `POST /prompt`.

### Check the record

Validate `docs/native-migration-record.json` against the schema and rules:

```bash
comfygo workflow record check
```

Exit code `0` means the record is valid. Exit code `1` reports rule errors.
Exit code `2` means the file is missing or is not valid JSON.

### Render the status tables

Rebuild the marker blocks in `docs/native-metadata.md`,
`docs/native-node-survey.md`, and `docs/native-migration.md`:

```bash
comfygo workflow record render
```

Run `record check` first. Use `--check` to verify without writing files:

```bash
comfygo workflow record render --check
```

### Check built-in nodes on a test server

Compare every `builtin_nodes` entry in the record against `GET /object_info`
on a test installation:

```bash
comfygo workflow record builtins --host http://127.0.0.1:8199
```

`--host URL` has no default and no environment fallback. Exit code `1` means a
built-in node is missing or its inputs or flags changed.

### Migrate a workflow copy

Apply one verified replacement to a copy of a saved editor workflow:

```bash
comfygo workflow migrate --workflow /tmp/copy.json --replace CLASS_NAME --host http://127.0.0.1:8199
```

Key options and safeguards:

- `--dry-run` runs the check and prints the JSON report without writing files.
- `--output PATH` sets the output file. By default, `.json` becomes
  `.migrated.json` in the same folder.
- `--host URL` checks node classes and slot types via `GET /object_info` only
  and never queues a prompt. Without `--host`, only structural checks run.
- Before writing, `migrate` saves a checkpoint of the input file in the
  checkpoint store and prints `checkpoint_id` in the report.

Restore an input file from a checkpoint if needed:

```bash
comfygo workflow checkpoint list
comfygo workflow checkpoint restore --id <checkpoint_id> --output /tmp/restored.json
```

`migrate` refuses, writes nothing, and exits with code `2` when the
replacement is missing, its status is not `verified`, `blocked_by` is not
empty, or `--output` points to the same file as `--workflow`.

### Protected roots safeguard

Set `COMFYGO_PROTECTED_ROOTS` to a list of live-server folders separated by the
OS path separator (`:` on Linux). `comfygo workflow migrate` resolves both
`--workflow` and `--output` and compares them against `COMFYGO_PROTECTED_ROOTS`.
If either path is inside a protected folder, `migrate` refuses, writes nothing,
and exits with code `2`.

## Contributor tools

Contributors can run the direct test scripts with `uv run` from the repository
root.

### Equivalence tests

List available equivalence tests without a server:

```bash
uv run --no-project --with websocket-client python scripts/native_equivalence.py --list
```

Run one test or all tests against a local test installation:

```bash
uv run --no-project --with websocket-client python scripts/native_equivalence.py TEST --url http://127.0.0.1:8199 --json
uv run --no-project --with websocket-client python scripts/native_equivalence.py --all --url http://127.0.0.1:8199 --json --write-record
```

The script uses fresh inputs on each run and fails if a compared result came
from the cache, if a run reports an error, or if a paid generator node is on
a branch that runs. `--write-record` updates the matching `TestResult` and
sets `status` to `verified` only when all cases pass, `behaviours` is complete,
and `editor_templates` exist.

Use `--insecure` only for owner-approved runs that need TLS verification
disabled. Never pass `--insecure` on normal or test-installation runs.

### Editor capture and check

Use `scripts/native_editor_check.py` to capture `EditorTemplate` entries or
verify a migrated workflow in the browser editor. It requires an explicit
loopback Chrome DevTools URL or port (`127.0.0.1`, `localhost`, or `::1`),
rejects non-loopback hosts with exit code `2`, and never clicks Run or queues
prompts:

```bash
uv run --no-project --with websocket-client python scripts/native_editor_check.py capture --cdp-url http://127.0.0.1:9222 --record docs/native-migration-record.json
uv run --no-project --with websocket-client python scripts/native_editor_check.py check --cdp-url http://127.0.0.1:9222 --workflow /tmp/copy.migrated.json
```

## Approved runs on the live server

| Date | What ran | Who approved |
|---|---|---|
| - | None recorded yet | - |
