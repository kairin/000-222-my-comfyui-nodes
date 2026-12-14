# Native node survey

This survey lists the third-party nodes in the saved workflows and shows which ones built-in ComfyUI nodes can replace. It also lists the nodes that need a replacement of your own.

**Status.** Survey only. No replacement is fully tested. The Seedream provider gate is partly tested (see below). Every other row is a candidate. Do not rebuild a workflow from a row until its test passes.

**Scope.** ComfyUI 0.48.2 with frontend 1.61.13, on 2026-12-13. The server holds 104 saved workflows. This survey covers 100 of them. The three library workflows and the one video workflow are left out. Video nodes (`VHS_*` and the Wan video nodes) are not covered. The SeedVR2 upscaler is covered, because one image workflow uses it.

**Revision.** Corrected on 2026-12-13 after an adversarial review. The first version matched node names loosely. It missed the most-used LoRA loader and pointed seven rows at the wrong node class. It also called 20 node types core-only before anyone compared their inputs and outputs. This version matches by exact class name, and the table build stops on any name that does not match.

## How to read the results

- The survey ran against the server's `/object_info` and the saved workflows. A node counts as "built-in" only if the server reports it outside `custom_nodes`.
- "Workflows" is the number of covered workflows that use the node type at least once. "Instances" is the number of nodes after every subgraph is expanded, so a subgraph that is used five times counts five times.
- Verdicts come from an AI-assisted mapping of each node's inputs, outputs and wiring. In a spot check of about 15 mapping claims, 5 were wrong or overstated. Treat every verdict as a lead, not as proof.
- "Type check" compares the inputs and outputs of the third-party node with the built-in nodes named for it. Only the 20 rows that were first called core-only have this check: 12 pass, 5 fail, 2 are unclear and 1 was not checked. A pass shows that the sockets fit. It does not show that the behavior is the same.
- Prompt text inside the workflows is not reproduced here. This document describes structure only.

| Verdict | Meaning |
|---|---|
| CORE-ONLY | Built-in nodes cover the job, and the type check passes. |
| CORE-PARTIAL | Built-in nodes cover most of it. Something specific is missing, such as a variable input count, or the type check did not pass. |
| NEEDS-OWN-NODE | No built-in node does the job. |
| NOT ASSESSED | The mapping did not cover this node type. |

## Built-in nodes this plan depends on

- **The two branch nodes are experimental.** `ComfySwitchNode` and `BranchNode` are the only built-in nodes with lazy inputs, so they are the only ones that can skip a branch. ComfyUI 0.48.2 flags both as experimental. There is no unflagged alternative. The Image Output pattern already uses `BranchNode`.
- **Unselected branches are still validated.** Before a run, the server validates every linked node, including nodes behind a branch that will not execute. A wrong setting on the unselected branch stops the whole run.
- **A missing input is silent.** `ComfySwitchNode` returns no value, and no error, when its selected input is not connected.
- **Bypass and mute belong to the editor.** A bypassed node forwards an input that the editor picks by slot position and type. It does not read a switch value. A muted node gives no output. An API-format test sees neither.
- **Loops carry one value.** `StartLoop` and `EndLoop` pass one value from one iteration to the next.
- **`TextGenerate` is deprecated.** Use `TextGenerateV2` where a row names it.
- **The built-in savers cannot write custom PNG text.** `SaveImage` and `SaveImageAdvanced` have no input for it, so the Civitai formatter stays custom.

## Result summary

<!-- native-record:begin third-party-summary -->

Across 109 third-party node types in 28 packages: 12 core-only, 60 core-partial, 35 need a node of your own, 2 not assessed.

<!-- native-record:end third-party-summary -->

One covered workflow also uses 19 node types from a package that is not installed on the server (class names that start with `AUSBOSS_NODES_`). They are not assessed.

## Reusable patterns and where they are needed

The integrated library workflow holds ten subgraphs. For each subgraph, this table counts the covered workflows that use at least one of your own node types found inside it.

| Subgraph | Workflows | What the workflows use it for |
|---|---|---|
| 01 Downscale | 6 | Cap a reference image at 1536 px |
| 02 Ideogram | 2 | Encode text on the Spark machine |
| 03 Review and export | 5 | Review subjects and export a dataset |
| 04 Language and LoRA | 45 | Local llama.cpp prompts and captions, LoRA trigger words |
| 05 References | 11 | Pick reference photos, caption them, build the request |
| 06 Provider routing | 26 | Send a Seedream request to one provider only |
| 07 Caption editor | 3 | Edit caption templates and review wording |
| 08 Studies and folders | 6 | Edit tracks, folder batches, photo organizing |
| 09 Geometry and pose | 13 | Masks, depth, pose, upscaling, placement |
| 10 Image Output | 80 | Save the original PNG, then a Civitai-readable copy |

## Third-party packages in use

| Package | Workflows | Node types used |
|---|---|---|
| ComfyUI-Impact-Pack | 25 | 19 |
| comfyui-kjnodes | 19 | 11 |
| ComfyUI-Impact-Subpack | 17 | 1 |
| ComfyUI-Lora-Manager | 17 | 2 |
| ComfyUI-Custom-Scripts | 13 | 2 |
| ComfyUI-Easy-Use | 12 | 11 |
| was-node-suite-comfyui | 12 | 3 |
| rgthree-comfy | 11 | 5 |
| ComfyUI-Mickmumpitz-Nodes | 9 | 13 |
| comfyui_controlnet_aux | 9 | 4 |
| ComfyUI-Florence2 | 5 | 3 |
| comfyui-rmbg | 5 | 2 |
| ComfyUI-DepthPro2 | 4 | 3 |
| ComfyUI-GGUF | 4 | 2 |
| ComfyUI-Magos-Nodes | 4 | 2 |
| ComfyUI-QwenVL | 4 | 2 |
| RES4LYF | 4 | 1 |
| ComfyUI_Comfyroll_CustomNodes | 3 | 2 |
| ComfyUI-Kandinsky-ImageSR2 | 2 | 2 |
| comfyui-krea2-controlnet | 2 | 3 |
| comfyui-krea2edit | 2 | 2 |
| ComfyUI_Simple_Qwen3-VL-gguf | 2 | 2 |
| moss-anypaint | 2 | 2 |
| ComfyUI-AutoCropFaces | 1 | 1 |
| ComfyUI-Flux2Klein-Enhancer | 1 | 1 |
| ComfyUI-Lora-Auto-Trigger-Words | 1 | 3 |
| ComfyUI-SeedVR2_VideoUpscaler | 1 | 3 |
| comfyui_ipadapter_plus | 1 | 2 |

## Verdict per node type

<!-- native-record:begin third-party-verdicts -->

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

<!-- native-record:end third-party-verdicts -->

## Partly tested: the Seedream provider gate

`scripts/native_equivalence.py` runs the custom node and the built-in layout in one API-format graph and compares the saved PNG files. A separate test installation gives these results.

<!-- native-record:begin check-provider-gate -->

| Custom node | Built-in layout | Result at the API level |
|---|---|---|
| `SeedreamProviderChoice` | `PrimitiveBoolean` | Same value |
| `SeedreamProviderImage` | `ComfySwitchNode` and `SplitImageWithAlpha` | Byte-identical PNG in 4 of 4 cases |
| `SeedreamProviderImageRGBA` | `ComfySwitchNode`, `SplitImageWithAlpha` and `JoinImageWithAlpha` | Byte-identical PNG in 4 of 4 cases |

<!-- native-record:end check-provider-gate -->

The cases cover RGB and RGBA sources with the switch on and off, with one image of one size. An RGB source into the RGBA variant gets an opaque alpha in both versions. With stand-in nodes on the two branches, only the selected branch ran.

**These results do not show that the layouts are equivalent.** The gate does more than select an image, and an API-format test cannot see the rest.

- **Seedream off.** When you bypass the gate, it passes its `bypass_image` input through. Of the 57 gates in the covered workflows, 30 are bypassed and 55 have `bypass_image` connected. A bypassed built-in switch does not do this (see the list above).
- **Prompt pruning.** The gate's browser script, `web/provider.js`, mutes the generator of the provider that is not selected, and mutes both generators when the gate is bypassed. It does this before the editor builds the prompt. Its comment gives the purpose: the built-in Seedream node must start no Comfy account or credit check when the other provider is selected. The script finds its nodes through the `SeedreamProviderChoice` class, the `use_comfy_balance` widget and a `seedreamProviderBranches` property. It does not act on the built-in layout.
- **Cost estimate.** `spark_reference_sheet/web/estimate.js` reads a `submissionProviders` property that holds the same node ids.
- **Errors.** The custom gate raises a clear error when the selected provider is not connected. The built-in switch returns no value.
- **Fan-out.** One choice node drives up to seven gates.

Two facts help a built-in layout.

- In the saved workflows, no generator that feeds a gate has another consumer. A lazy switch therefore keeps the generator that is not selected from running.
- The BytePlus generator reads its key only when it runs. It has no check that runs before execution.

**Proposed test before a decision.** Build the candidate layout (a provider switch plus an explicit on/off switch) in the editor of a signed-out test installation. Choose the built-in layout only if all four of these hold. Otherwise keep the gate.

1. With the built-in Seedream node behind the branch that is not selected, a run shows no sign-in prompt, no credit prompt and no validation error, and that node does not execute.
2. The same holds with Seedream switched off.
3. After save and reload, the generator's image links are intact with no script acting on them.
4. With the selected input missing, the run ends in an error and not in a silent finish with no image.

Keep the three gate classes registered until no saved workflow uses them.

## Open tests before more rebuilds

1. `easy imageBatchToImageList` and `easy imageListToImageBatch`: find out whether a downstream node needs a list.
2. `easy blocker` when it feeds `SaveImage` directly.
3. `RegexReplace`: find out whether the replacement text supports capture references (needed for `CCC_BBoxConverter`).
4. `ClampFloat` with `ComfyMathExpression`: the documentation lists `min`, but this has not been run.
5. `RemoveBackground` with BiRefNet weights: the source shows that it loads them, but it has not been run (see the BiRefNet section).
6. The three `ShowText` instances that feed another node. The other 73 only display text.
7. Editor-only plumbing (`SetNode`, `GetNode`, `Reroute`) has no server node. A native rebuild must replace it with plain links.
8. The provider gate in the editor (see the proposed test above), and the gate layouts with batches of more than one image and with mixed image sizes.
9. A behavior test for each of the 12 core-only rows. Their type check passes, but none has been run.

## Nodes that need your own implementation

These have no built-in equivalent. Prefer small nodes that take and return standard types (`IMAGE`, `MASK`, bounding boxes, text), so the rest of each workflow stays on built-in nodes.

1. **Detector loader and runner** (replaces the Ultralytics, ONNX and Impact detector nodes). Load a YOLO or ONNX model and return boxes and masks as standard types. No built-in node uses the Impact Pack socket types.
2. **Region detail** (replaces `FaceDetailer`). Take a box or mask, crop with context, hand the crop to a sampler, paste it back with feathering. The built-in crop, inpaint and composite nodes can do the middle steps. The missing piece is the crop-and-paste-back round trip.
3. **LoRA stack with trigger words** (replaces `Lora Loader (LoraManager)`, `LoRA Text Loader (LoraManager)` and the rgthree stacked loaders). Built-in `LoraLoader` lists the same LoRA files. It does not stack several or return trigger words.
4. **GGUF loader.** Built-in `UNETLoader` and `CLIPLoader` list no `.gguf` files. Start from the vendored loader and keep its license.
5. **Mask helpers.** A mask-to-box crop with a matching paste-back, an is-mask-empty test, and an input-connected test (replaces `ImageExists`).
6. **BiRefNet** (replaces `BiRefNetRMBG`). Check the built-in nodes first. See the next section.
7. **Model-specific loaders and patches**, only for workflows that stay in use: Florence2, DepthPro, Depth Anything, Kandinsky SR2, Krea2 control and edit, MOSS AnyPaint.

### BiRefNet

ComfyUI 0.48.2 already contains BiRefNet.

- Its source holds model code for BiRefNet V1 and V2. `LoadBackgroundRemovalModel` picks the version from the weights file.
- `RemoveBackground` returns a foreground mask.
- ComfyUI ships a blueprint named "Remove Background (BiRefNet)". It chains `LoadBackgroundRemovalModel`, `RemoveBackground`, `InvertMask` and `JoinImageWithAlpha`.
- The loader lists the files in `models/background_removal`. That folder holds no model on the server, so the built-in nodes cannot run there yet.

All `BiRefNetRMBG` nodes in the covered workflows select the same general V1 model, with default settings and an alpha background. The built-in layout covers that use on paper. Two things are not tested: whether the weights in use load into the built-in loader, and how close the masks are.

**Requirement recorded.** If you still write a node of your own, base it on BiRefNet-V2 (`ZhengPeng7/BiRefNet-V2`, MIT license). V2 uses a DINOv3-L backbone and works at higher resolutions than V1.

- V2 released only benchmark weights so far: DIS5K, COD and HRSOD, 624 MB each, plus smaller and larger DIS backbones.
- The authors state that general-use weights (background removal, matting, portrait) are not available yet.
- The V1 family has the general weights today: `BiRefNet`, `_HR`, `_dynamic`, `-matting`, `-portrait`.
- The DINOv3 license applies to the released V2 weights, in addition to the MIT license.
- An own node needs `timm>=1.0.23`, `kornia`, `einops` and `scipy`. The built-in nodes need none of them.

**Open decision.** Use the built-in nodes, or write a node of your own.

## Decisions recorded

- Keep the reference-sheet design: composite the reference images into one sheet and send it with the base image, to cut provider cost.
- Keep the Seedream generator node. A built-in Seedream node would move billing from your own key to Comfy credits.
- "10 / Image Output" is the reference pattern for native rebuilds. Only the Civitai formatter stays custom there, because the built-in saver cannot write the Civitai `parameters` text chunk.
- Video workflows are out of scope for now.
- Node-by-node plans for the repo's own nodes are in [native-metadata.md](native-metadata.md).

## For contributors: run the equivalence tests

Run the tests against a separate test installation of ComfyUI, not against a live server. `--url` is required.

```bash
uv run --no-project python scripts/native_equivalence.py provider-gate --url http://127.0.0.1:8199
uv run --no-project --with websocket-client python scripts/native_equivalence.py provider-lazy --url http://127.0.0.1:8199
```

Both tests use small CPU-only images. They need no models and make no provider calls. They leave temporary preview images in the server's temp folder and entries in its history. They use raw server routes that have no compatibility guarantee between ComfyUI releases. They send API-format graphs, so they cannot see browser scripts, bypassed nodes or muted nodes.
