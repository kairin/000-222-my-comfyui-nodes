# Save Image (Unified)

Use this node for new image outputs. The node ID is `CivitaiWorkflowSave`.
Existing workflows keep their image input, filename prefix, workflow switch and first two outputs.
The older specialized savers remain available for existing connections.

## Save an image

1. Connect the final image or an image selector to **images**.
2. Set **filename_prefix**. Use a relative path below the ComfyUI output folder.
3. Select **Auto** or choose a profile.
4. Set **embed_workflow**. Turn it off to omit the graph and API prompt.
5. Enable the saver and run the workflow. Check **details** for file paths and metadata warnings.

The integrated example uses block **10 · Image Output**. Enable both the selector and the saver.
Select **SDXL Test** in the built-in **Branch** node. Each batch item produces one PNG.

## Choose a profile

Auto uses the first matching row. Connect optional inputs only when you need them.

| Profile | Auto selects this profile when you supply | Result |
|---|---|---|
| Two-pass | A refiner prompt or caption report | Base and refiner settings, pass summaries and available LoRA hashes |
| Krea | A prompt enhancer | Enhanced prompt metadata and the Civitai folder prefix |
| llama.cpp | A model, generated text or generation prompt | Model, row, pass, text and available generation settings |
| Seedream catalog | A catalog prefix | Catalog filename and a relative path for downstream nodes |
| Civitai | No inputs above | Standard sampler and model metadata when available |

The catalog prefix overrides the normal path for all profiles. Positive and negative text can come from widgets or links.
Use **first_prompt** for the earlier prompt and **generation_prompt** for the actual llama.cpp generation text.
The **saved_path** output contains the first relative filename. **all_paths** contains a JSON list.
The remaining outputs include the image, PNG parameters, details, enhancer and two pass summaries.

The node requires ComfyUI-SeeSee-Civitai-Metadata. Install the Krea and llama.cpp packages for their extended metadata.
If tracing fails, check **details** before sharing an image. A fallback record can lack sampler or model information.
Disabling workflow embedding still permits prompt text and profile metadata in the PNG.
The server option `--disable-metadata` suppresses PNG metadata.

## LoRAs in the saved prompt

The saver appends a plain-text list to the positive prompt in the PNG parameters.
It preserves the generation inputs and the separate negative prompt.
The list includes detected filenames and model and CLIP strengths when available.
Different sampler passes get separate lists if their settings differ.
A filename can appear more than once when the workflow applies a LoRA more than once.

This list does not require a Civitai resource match. It cannot register a resource on Civitai.
The list can be incomplete if the sampler or loader does not expose its inputs.
Local filenames are visible even when workflow embedding is off. Check them before publication.
Remove the list before you reuse the displayed prompt as generation text.

## Upgrade an existing installation

The package directory is `spark_image_output`. If you have the previous
`ComfyUI-Civitai-Two-Pass` directory, rename it before you restart ComfyUI.
Keep only one active copy. Both node IDs, `CivitaiWorkflowSave` and
`CivitaiTwoPassSave`, remain available. Existing workflows keep their links.

## Add JSON from built-in nodes

Connect a JSON object as text to **metadata_json**. The [native workflow](../../../docs/native-metadata.md) shows how to use an editable pattern and preview the result. The saver validates the object and writes it to the PNG field **spark_metadata**. This field does not select a profile or replace Civitai parameters. It remains available when **embed_workflow** is off. The server option `--disable-metadata` suppresses it. Leave the socket disconnected to keep the existing behavior.
