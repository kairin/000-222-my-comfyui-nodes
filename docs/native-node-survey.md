# Native node survey

This survey lists the third-party nodes in the saved workflows and shows which ones built-in ComfyUI nodes can replace. It also lists the nodes that need a replacement of your own.

**Status.** Survey only. One replacement is tested (the Seedream provider gate). Every other row is a candidate that has not been tested. Do not rebuild a workflow from a row until its test passes.

**Scope.** ComfyUI 0.48.2 on 2026-12-13. 100 saved workflows, not counting the three library workflows. Video workflows are out of scope for now, so `VHS_VideoCombine`, the SeedVR2 video upscaler and the Wan video nodes are not covered.

## How to read the results

- The survey ran against the live server's `/object_info` and the saved workflows. A node name counts as "built-in" only if the server reports it outside `custom_nodes`.
- Verdicts come from an AI-assisted mapping of each node's inputs, outputs and wiring. A reviewer checked the key claims against the server data, and several were corrected. Treat the verdicts as leads, not proof.
- Prompt text inside the workflows is not reproduced here. Some of it is explicit. This document describes structure only.

| Verdict | Meaning |
|---|---|
| CORE-ONLY | Built-in nodes cover the job. |
| CORE-PARTIAL | Built-in nodes cover most of it. Something specific is missing, such as lazy evaluation or a variable input count. |
| NEEDS-OWN-NODE | No built-in node does the job. |

## Result summary

Across 105 third-party node types: 20 core-only, 49 core-partial, 36 need a node of your own.

## Reusable patterns and where they are needed

The integrated library workflow holds ten subgraphs. This table counts the other saved workflows that need the same custom nodes.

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
| 09 Geometry and pose | 14 | Masks, depth, pose, upscaling, placement |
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
| ComfyUI_Simple_Qwen3-VL-gguf | 2 | 2 |
| comfyui-krea2-controlnet | 2 | 3 |
| comfyui-krea2edit | 2 | 2 |
| moss-anypaint | 2 | 2 |
| ComfyUI-AutoCropFaces | 1 | 1 |
| ComfyUI-Flux2Klein-Enhancer | 1 | 1 |
| ComfyUI-Lora-Auto-Trigger-Words | 1 | 3 |
| comfyui_ipadapter_plus | 1 | 2 |

## Verdict per node type

| Node type | Package | Workflows | Verdict | Confidence | Built-in nodes named | Status |
|---|---|---|---|---|---|---|
| `ShowText\|pysssss` | ComfyUI-Custom-Scripts | 12 | CORE-ONLY | high | PreviewAny | not tested |
| `LazySwitchKJ` | comfyui-kjnodes | 6 | CORE-ONLY | high | ComfySwitchNode | not tested |
| `easy forLoopEnd` | ComfyUI-Easy-Use | 4 | CORE-ONLY | medium | EndLoop, StartLoop | not tested |
| `easy forLoopStart` | ComfyUI-Easy-Use | 4 | CORE-ONLY | medium | EndLoop, StartLoop | not tested |
| `CR Text Replace` | ComfyUI_Comfyroll_CustomNodes | 2 | CORE-ONLY | medium | StringReplace | not tested |
| `ImpactConditionalBranch` | ComfyUI-Impact-Pack | 2 | CORE-ONLY | high | ComfySwitchNode | not tested |
| `Krea2ControlLoRALoader` | comfyui-krea2-controlnet | 2 | CORE-ONLY | medium | LoraLoaderModelOnly | not tested |
| `SimpleRemoveThinkNode` | ComfyUI_Simple_Qwen3-VL-gguf | 2 | CORE-ONLY | medium | RegexReplace, StringReplace, TextGenerate | not tested |
| `CCC_BranchGate` | ComfyUI-Mickmumpitz-Nodes | 1 | CORE-ONLY | medium | ComfySwitchNode, PrimitiveBoolean | not tested |
| `CR SDXL Aspect Ratio` | ComfyUI_Comfyroll_CustomNodes | 1 | CORE-ONLY | high | EmptyLatentImage | not tested |
| `FusionText` | ComfyUI-Lora-Auto-Trigger-Words | 1 | CORE-ONLY | high | StringConcatenate | not tested |
| `GetImageSizeAndCount` | comfyui-kjnodes | 1 | CORE-ONLY | high | GetImageSize | not tested |
| `MathExpression\|pysssss` | ComfyUI-Custom-Scripts | 1 | CORE-ONLY | medium | ComfyMathExpression | not tested |
| `SomethingToString` | comfyui-kjnodes | 1 | CORE-ONLY | high | PreviewAny | not tested |
| `easy float` | ComfyUI-Easy-Use | 1 | CORE-ONLY | high | PrimitiveFloat | not tested |
| `easy ifElse` | ComfyUI-Easy-Use | 1 | CORE-ONLY | high | ComfySwitchNode | not tested |
| `easy showAnything` | ComfyUI-Easy-Use | 1 | CORE-ONLY | high | PreviewAny | not tested |
| `Image Resize` | was-node-suite-comfyui | 0 | CORE-ONLY | medium | ImageScale | not tested |
| `Lora Loader Stack` | ? | 0 | CORE-ONLY | high | LoraLoader | not tested |
| `Power Lora Loader` | ? | 0 | CORE-ONLY | medium | LoraLoader | not tested |
| `Text Concatenate` | was-node-suite-comfyui | 10 | CORE-PARTIAL | medium | StringConcatenate, StringFormat | not tested |
| `IterativeImageUpscale` | ComfyUI-Impact-Pack | 8 | CORE-PARTIAL | medium | ImageScaleBy, KSampler, VAEDecode, VAEEncode | not tested |
| `PixelKSampleUpscalerProvider` | ComfyUI-Impact-Pack | 8 | CORE-PARTIAL | medium | BasicScheduler, KSampler, KSamplerSelect, SamplerCustom | not tested |
| `ClampFloat` | ComfyUI-Mickmumpitz-Nodes | 5 | CORE-PARTIAL | low | ComfyMathExpression | not tested |
| `Florence2Run` | ComfyUI-Florence2 | 5 | CORE-PARTIAL | low | SAM3_Detect, TextGenerate, TextGenerateV2 | not tested |
| `easy blocker` | ComfyUI-Easy-Use | 5 | CORE-PARTIAL | low | ComfySwitchNode, SaveImage | not tested |
| `DWPoseTERenderer` | ComfyUI-Magos-Nodes | 4 | CORE-PARTIAL | low | SDPoseDrawKeypoints | not tested |
| `SeedGenerator` | RES4LYF | 4 | CORE-PARTIAL | medium | KSampler, PrimitiveInt, TextGenerateV2 | not tested |
| `AILab_QwenVL_GGUF` | ComfyUI-QwenVL | 3 | CORE-PARTIAL | low | TextGenerate, TextGenerateV2 | not tested |
| `BiRefNetRMBG` | comfyui-rmbg | 3 | CORE-PARTIAL | medium | GrowMask, LoadBackgroundRemovalModel, RemoveBackground | not tested |
| `CLIPLoaderGGUF` | ComfyUI-GGUF | 3 | CORE-PARTIAL | high | CLIPLoader | not tested |
| `DWPreprocessor` | comfyui_controlnet_aux | 3 | CORE-PARTIAL | medium | SDPoseDrawKeypoints, SDPoseFaceBBoxes, SDPoseKeypointExtractor | not tested |
| `JoinStringMulti` | comfyui-kjnodes | 3 | CORE-PARTIAL | medium | StringConcatenate, StringFormat | not tested |
| `OpenposePreprocessor` | comfyui_controlnet_aux | 3 | CORE-PARTIAL | medium | SDPoseDrawKeypoints, SDPoseKeypointExtractor | not tested |
| `UnetLoaderGGUF` | ComfyUI-GGUF | 3 | CORE-PARTIAL | high | UNETLoader | not tested |
| `CCC_ImageBatchLoader` | ComfyUI-Mickmumpitz-Nodes | 2 | CORE-PARTIAL | medium | LoadImageDataSetFromFolder | not tested |
| `KandinskyImageSR2Loader` | ComfyUI-Kandinsky-ImageSR2 | 2 | CORE-PARTIAL | low | ImageUpscaleWithModel, UpscaleModelLoader | not tested |
| `Krea2ControlImageEncode` | comfyui-krea2-controlnet | 2 | CORE-PARTIAL | low | ImageScale, ImageToMask, VAEEncode | not tested |
| `Krea2EditGroundedEncode` | comfyui-krea2edit | 2 | CORE-PARTIAL | low | TextEncodeQwenImageEditPlus | not tested |
| `MaskToSEGS` | ComfyUI-Impact-Pack | 2 | CORE-PARTIAL | medium | CropMask, ImageCompositeMasked, ImageCropToMask | not tested |
| `Save Text File` | was-node-suite-comfyui | 2 | CORE-PARTIAL | medium | SaveText | not tested |
| `SimpleQwenVLggufV2` | ComfyUI_Simple_Qwen3-VL-gguf | 2 | CORE-PARTIAL | low | TextEncodeQwenImageEditPlus, TextGenerate, TextGenerateV2 | not tested |
| `AILab_QwenVL` | ComfyUI-QwenVL | 1 | CORE-PARTIAL | low | TextGenerate, TextGenerateV2 | not tested |
| `AutoCropFaces` | ComfyUI-AutoCropFaces | 1 | CORE-PARTIAL | medium | CropByBBoxes, ImageCropV2, LoadMediaPipeFaceLandmarker, MediaPipeFaceMask, SDPoseFaceBBoxes | not tested |
| `CCC_BBoxConverter` | ComfyUI-Mickmumpitz-Nodes | 1 | CORE-PARTIAL | low | RegexReplace | not tested |
| `CCC_ShowImageTextPairs` | ComfyUI-Mickmumpitz-Nodes | 1 | CORE-PARTIAL | medium | PreviewAny, PreviewImage | not tested |
| `DetailerForEach` | ComfyUI-Impact-Pack | 1 | CORE-PARTIAL | medium | ImageCompositeMasked, ImageCropToMask, InpaintModelConditioning, KSampler, VAEDecode, VAEEncodeForInpaint | not tested |
| `IPAdapterAdvanced` | comfyui_ipadapter_plus | 1 | CORE-PARTIAL | low | CLIPVisionEncode, CLIPVisionLoader, StyleModelApply | not tested |
| `Image Save` | was-node-suite-comfyui | 1 | CORE-PARTIAL | medium | SaveImage, SaveImageAdvanced | not tested |
| `ImageCollect` | ComfyUI-Mickmumpitz-Nodes | 1 | CORE-PARTIAL | medium | BatchImagesNode | not tested |
| `ImageCollectUnpack` | ComfyUI-Mickmumpitz-Nodes | 1 | CORE-PARTIAL | medium | BatchImagesNode, GetImageSize, ImageScale | not tested |
| `ImageResizeKJv2` | comfyui-kjnodes | 1 | CORE-PARTIAL | medium | ResizeAndPadImage | not tested |
| `ImpactInversedSwitch` | ComfyUI-Impact-Pack | 1 | CORE-PARTIAL | high | ComfySwitchNode, SaveImage | not tested |
| `KandinskyImageSR2Upscale` | ComfyUI-Kandinsky-ImageSR2 | 1 | CORE-PARTIAL | medium | ImageScaleBy, ImageUpscaleWithModel | not tested |
| `LoraLoaderStackedAdvanced` | ComfyUI-Lora-Auto-Trigger-Words | 1 | CORE-PARTIAL | medium | LoraLoader | not tested |
| `MaskDetailerPipe` | ComfyUI-Impact-Pack | 1 | CORE-PARTIAL | medium | ImageCompositeMasked, ImageCropToMask, InpaintModelConditioning, KSampler, VAEDecode, VAEEncodeForInpaint | not tested |
| `MaskDirectionalExtend` | ComfyUI-Mickmumpitz-Nodes | 1 | CORE-PARTIAL | low | GrowMask, ImageBlur, MaskComposite | not tested |
| `SAMDetectorCombined` | ComfyUI-Impact-Pack | 1 | CORE-PARTIAL | low | SAM3_Detect | not tested |
| `StringConstantMultiline` | comfyui-kjnodes | 1 | CORE-PARTIAL | medium | PrimitiveStringMultiline, RegexReplace | not tested |
| `TagsSelector` | ComfyUI-Lora-Auto-Trigger-Words | 1 | CORE-PARTIAL | medium | StringConcatenate, StringReplace | not tested |
| `ToBasicPipe` | ComfyUI-Impact-Pack | 1 | CORE-PARTIAL | high | - | not tested |
| `easy imageBatchToImageList` | ComfyUI-Easy-Use | 1 | CORE-PARTIAL | low | - | not tested |
| `easy imageListToImageBatch` | ComfyUI-Easy-Use | 1 | CORE-PARTIAL | low | - | not tested |
| `easy loraStackApply` | ComfyUI-Easy-Use | 1 | CORE-PARTIAL | medium | LoraLoader | not tested |
| `easy stylesSelector` | ComfyUI-Easy-Use | 1 | CORE-PARTIAL | low | PrimitiveStringMultiline, StringReplace | not tested |
| `Image Comparer` | ? | 0 | CORE-PARTIAL | medium | ImageStitch, PreviewImage | not tested |
| `KSampler Config` | ? | 0 | CORE-PARTIAL | medium | KSampler, PrimitiveFloat, PrimitiveInt | not tested |
| `LoRA Text Loader` | ? | 0 | CORE-PARTIAL | high | LoraLoader, LoraLoaderModelOnly | not tested |
| `Lora Loader` | was-node-suite-comfyui | 0 | CORE-PARTIAL | high | LoraLoader, LoraLoaderModelOnly | not tested |
| `UltralyticsDetectorProvider` | ComfyUI-Impact-Subpack | 17 | NEEDS-OWN-NODE | high | RTDETR_detect | not tested |
| `FaceDetailer` | ComfyUI-Impact-Pack | 15 | NEEDS-OWN-NODE | high | CropByBBoxes, ImageCompositeMasked, ImageCropToMask, InpaintModelConditioning, KSampler, RTDETR_detect, SAM3_Detect, VAEDecode, VAEEncodeForInpaint | not tested |
| `SAMLoader` | ComfyUI-Impact-Pack | 13 | NEEDS-OWN-NODE | medium | SAM3_Detect | not tested |
| `GGUFLoaderKJ` | comfyui-kjnodes | 11 | NEEDS-OWN-NODE | high | UNETLoader | not tested |
| `Florence2ModelLoader` | ComfyUI-Florence2 | 5 | NEEDS-OWN-NODE | high | - | not tested |
| `DWPoseTEEditor` | ComfyUI-Magos-Nodes | 4 | NEEDS-OWN-NODE | high | - | not tested |
| `DepthPro2Estimate` | ComfyUI-DepthPro2 | 4 | NEEDS-OWN-NODE | high | - | not tested |
| `DepthPro2Loader` | ComfyUI-DepthPro2 | 4 | NEEDS-OWN-NODE | high | - | not tested |
| `BboxDetectorSEGS` | ComfyUI-Impact-Pack | 3 | NEEDS-OWN-NODE | high | RTDETR_detect | not tested |
| `DepthAnythingV2Preprocessor` | comfyui_controlnet_aux | 3 | NEEDS-OWN-NODE | high | - | not tested |
| `ImpactExecutionOrderController` | ComfyUI-Impact-Pack | 3 | NEEDS-OWN-NODE | low | ComfySwitchNode | not tested |
| `SegmDetectorSEGS` | ComfyUI-Impact-Pack | 3 | NEEDS-OWN-NODE | high | SAM3_Detect | not tested |
| `SegsToCombinedMask` | ComfyUI-Impact-Pack | 3 | NEEDS-OWN-NODE | high | MaskComposite, MediaPipeFaceMask, SAM3_Detect | not tested |
| `AILab_Florence2ToCoordinates` | comfyui-rmbg | 2 | NEEDS-OWN-NODE | low | SAM3_Detect | not tested |
| `DownloadAndLoadFlorence2Lora` | ComfyUI-Florence2 | 2 | NEEDS-OWN-NODE | high | - | not tested |
| `ImpactSEGSOrderedFilter` | ComfyUI-Impact-Pack | 2 | NEEDS-OWN-NODE | medium | - | not tested |
| `ImpactSEGSToBoundingBoxes` | ComfyUI-Impact-Pack | 2 | NEEDS-OWN-NODE | medium | RTDETR_detect, SAM3_Detect | not tested |
| `Krea2ControlApply` | comfyui-krea2-controlnet | 2 | NEEDS-OWN-NODE | medium | ControlNetApplyAdvanced | not tested |
| `Krea2EditModelPatch` | comfyui-krea2edit | 2 | NEEDS-OWN-NODE | medium | ReferenceLatent | not tested |
| `MOSSAnyPaintEncode` | moss-anypaint | 2 | NEEDS-OWN-NODE | medium | - | not tested |
| `MOSSAnyPaintModelPatch` | moss-anypaint | 2 | NEEDS-OWN-NODE | medium | - | not tested |
| `ONNXDetectorProvider` | ComfyUI-Impact-Pack | 2 | NEEDS-OWN-NODE | high | - | not tested |
| `CCC_DatasetReviewer` | ComfyUI-Mickmumpitz-Nodes | 1 | NEEDS-OWN-NODE | high | LoadImageTextDataSetFromFolder | not tested |
| `CCC_FaceAreaBatchSplitter` | ComfyUI-Mickmumpitz-Nodes | 1 | NEEDS-OWN-NODE | medium | MediaPipeFaceMask | not tested |
| `CCC_PromptStudio` | ComfyUI-Mickmumpitz-Nodes | 1 | NEEDS-OWN-NODE | medium | ComfySwitchNode, PrimitiveStringMultiline, StringReplace | not tested |
| `CCC_TextBatchLoader` | ComfyUI-Mickmumpitz-Nodes | 1 | NEEDS-OWN-NODE | medium | LoadImageTextDataSetFromFolder | not tested |
| `DepthPro2SaveFloat` | ComfyUI-DepthPro2 | 1 | NEEDS-OWN-NODE | medium | SaveImage | not tested |
| `Film Grain` | RES4LYF | 1 | NEEDS-OWN-NODE | medium | ImageAddNoise | not tested |
| `IPAdapterUnifiedLoader` | comfyui_ipadapter_plus | 1 | NEEDS-OWN-NODE | medium | CLIPVisionLoader, StyleModelLoader | not tested |
| `IdentityGuidance` | ComfyUI-Flux2Klein-Enhancer | 1 | NEEDS-OWN-NODE | medium | FluxGuidance | not tested |
| `ImageCropByMaskAndResize` | comfyui-kjnodes | 1 | NEEDS-OWN-NODE | medium | CropByBBoxes, ImageCropToMask, ImageCropV2 | not tested |
| `ImageExists` | ComfyUI-Mickmumpitz-Nodes | 1 | NEEDS-OWN-NODE | medium | ComfySwitchNode | not tested |
| `ImageUncropByMask` | comfyui-kjnodes | 1 | NEEDS-OWN-NODE | medium | CropByBBoxes, ImageCompositeMasked | not tested |
| `ImpactIsNotEmptySEGS` | ComfyUI-Impact-Pack | 1 | NEEDS-OWN-NODE | medium | ComfyMathExpression | not tested |
| `SavePoseKpsAsJsonFile` | comfyui_controlnet_aux | 1 | NEEDS-OWN-NODE | medium | BuildPoseFile | not tested |
| `easy isMaskEmpty` | ComfyUI-Easy-Use | 1 | NEEDS-OWN-NODE | medium | - | not tested |

## Tested replacements

The Seedream provider gate is the only tested rebuild. `scripts/native_equivalence.py` runs the custom node and the built-in layout in one graph on a live server.

| Custom node | Built-in layout | Result |
|---|---|---|
| `SeedreamProviderChoice` | `PrimitiveBoolean` | Same value |
| `SeedreamProviderImage` | `ComfySwitchNode` and `SplitImageWithAlpha` | Byte-identical PNG in 4 of 4 cases |
| `SeedreamProviderImageRGBA` | `ComfySwitchNode`, `SplitImageWithAlpha` and `JoinImageWithAlpha` | Byte-identical PNG in 4 of 4 cases |

The cases cover RGB and RGBA sources with the switch on and off. An RGB source into the RGBA variant gets an opaque alpha in both versions.

The built-in switch is lazy. With the switch on, only the Comfy-balance branch ran. With the switch off, only the BytePlus branch ran. The unselected provider never runs, so it adds no cost.

Two small differences remain. The custom node raises a clear error when the selected provider is not connected, and the built-in switch fails with its own message. The built-in Boolean has no "Comfy balance / BytePlus" labels, so put the labels in the node title.

## Open tests before more rebuilds

1. `easy imageBatchToImageList` and `easy imageListToImageBatch`: find out whether a downstream node needs a list.
2. `easy blocker` when it feeds `SaveImage` directly.
3. `RegexReplace`: find out whether the replacement text supports capture references (needed for `CCC_BBoxConverter`).
4. `ClampFloat` with `ComfyMathExpression`: the documentation lists `min`, but this has not been run.
5. `RemoveBackground`: it takes a model from a separate loader node, so find out whether a BiRefNet model can load into it.
6. The three `ShowText` instances that feed another node. The other 73 only display text.
7. Editor-only plumbing (`SetNode`, `GetNode`, `Reroute`) has no server node. A native rebuild must replace it with plain links.

## Nodes that need your own implementation

These have no built-in equivalent. Prefer small nodes that take and return standard types (`IMAGE`, `MASK`, bounding boxes, text), so the rest of each workflow stays on built-in nodes.

1. **Detector loader and runner** (replaces the Ultralytics, ONNX and Impact detector nodes). Load a YOLO or ONNX model and return boxes and masks as standard types. No built-in node loads these models.
2. **Region detail** (replaces `FaceDetailer`). Take a box or mask, crop with context, hand the crop to a sampler, paste it back with feathering. The built-in crop, inpaint and composite nodes can do the middle steps. The missing piece is the crop-and-paste-back round trip.
3. **LoRA stack with trigger words** (replaces LoRA Manager and the stacked loaders). Built-in `LoraLoader` lists the same LoRA files. It does not stack several or return trigger words.
4. **GGUF loader.** Built-in `UNETLoader` and `CLIPLoader` list no `.gguf` files. Start from the vendored loader and keep its license.
5. **Mask helpers.** A mask-to-box crop with a matching paste-back, an is-mask-empty test, and an input-connected test (replaces `ImageExists`).
6. **BiRefNet** (replaces `BiRefNetRMBG`). See the next section.
7. **Model-specific loaders and patches**, only for workflows that stay in use: Florence2, DepthPro, Depth Anything, Kandinsky SR2, Krea2 control and edit, MOSS AnyPaint.

### BiRefNet requirement

Base the node on BiRefNet-V2 (`ZhengPeng7/BiRefNet-V2`, MIT license). V2 uses a DINOv3-L backbone and works at higher resolutions than V1.

- V2 released only benchmark weights so far: DIS5K, COD and HRSOD, 624 MB each, plus smaller and larger DIS backbones.
- The authors state that general-use weights (background removal, matting, portrait) are not available yet.
- The V1 family has the general weights today: `BiRefNet`, `_HR`, `_dynamic`, `-matting`, `-portrait`.
- The DINOv3 license applies to the released V2 weights, in addition to the MIT license.
- The node should support both model families. It should pick the code path from the checkpoint, so V2 general weights work when they appear, with no code change.
- It needs `timm>=1.0.23`, `kornia`, `einops` and `scipy`. Check what the server already has.

## Decisions recorded

- Keep the reference-sheet design: composite the reference images into one sheet and send it with the base image, to cut provider cost.
- Keep the Seedream generator node. A built-in Seedream node would move billing from your own key to Comfy credits.
- "10 / Image Output" is the reference pattern for native rebuilds. Only the Civitai formatter stays custom there, because the built-in saver cannot write the Civitai `parameters` text chunk.
- Video workflows are out of scope for now.
- Node-by-node plans for the repo's own nodes are in [native-metadata.md](native-metadata.md).

## Run the equivalence tests

Set `COMFY_URL` to the server address. Add `--insecure` for a self-signed certificate.

```bash
uv run --no-project python scripts/native_equivalence.py provider-gate
uv run --no-project --with websocket-client python scripts/native_equivalence.py provider-lazy
```

Both tests use small CPU-only images. They need no models and make no provider calls. They leave temporary preview images in the server's temp folder and entries in its history. They use raw server routes that have no compatibility guarantee between ComfyUI releases.
