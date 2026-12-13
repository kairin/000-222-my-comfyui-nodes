# Seedream 5.5 with reference images

Open [the reference sheet workflow](seedream-reference-sheet.json) for an
image edit, or [the provider example](seedream-provider.json) for a text prompt.
The first example uses a billing switch and a price panel. The second uses
ComfyUI Branch. Both start with paid generation muted.

## Install

Follow the [library installation steps](../README.md#install-your-first-node).
Select the `generation` group. Also select `metadata` to format saved PNG files.
Use a ComfyUI version with the native Seedream 5.5 Partner Node. The installer
keeps existing packages. Back up existing copies before updating them.
Use one copy of each package. Restart ComfyUI and reload the browser.

## Preview before generation

1. Load the first photo. Enable the second loader to add a style reference.
   Connect more Load Image nodes to use up to ten slots.
2. Set each role and enter the edit brief. Run with submission and the paid
   result muted. Check the sheet and the assembled prompt.
3. For **Replace character**, select one Base image and one or more Character
   identity photos of the same person. Optionally enter a target rectangle
   within the base photo as left, top, right and bottom from 0 to 999.
   The yellow box appears only in the preview. The prompt refers to positions
   on the clean sheet. The model can interpret these instructions differently.
4. Select the billing account. Open the submission subgraph to check the
   active model, size and seed. For BytePlus, enter your ModelArk endpoint ID
   and set `ARK_API_KEY` on the server. Keep credentials out of workflows.
5. Enable submission to see the [price comparison](../custom_nodes/spark_reference_sheet/README.md).
   Leave the paid result muted until you accept the cost. Enable it and
   generate once. The normal Run command also runs active outputs.
6. To retain a result, connect Save Image to the submission output.
   [Civitai export](../custom_nodes/spark_civitai_export/README.md) can process
   an existing native PNG without another generation. Check embedded workflow
   data for private settings before sharing.

```mermaid
flowchart LR
  A[/One to ten photos/] --> S[[Reference Sheet]]
  B[/Edit brief/] --> S
  B --> L[[Optional llama.cpp rewrite]]
  L --> S
  S --> P[/Sheet and prompt previews/]
  S --> D{Billing account}
  D -->|Comfy credits| C[[Native Seedream node]]
  D -->|Own account| K[[Direct ModelArk HTTP]]
  C --> O[/Generated image/]
  K --> O
  O --> N[(Save Image PNG)]
  N --> F[[Optional Civitai export]]
  S -. Reference count .-> Q[[Router price comparison]]
```

The optional rewrite and save stages are separate from this example.
The panel quotes Comfy Router list prices with placeholder URLs. The selected
provider determines billing. An estimate does not submit a generation.

## Controls and verification

- Fixed presets fill width and height. Custom preserves manual dimensions.
  Auto lets the provider choose the aspect ratio. Linked size reads a wired
  size string on the BytePlus node. Manual edits do not select a nearby preset.
- Direct Ark sends the seed only when `send_seed` is enabled. This option
  is experimental. The older variation field controlled local reruns.
  Its value maps into the supported seed range when loading a saved workflow.
- Browser checks cover both routes and muted outputs. Mock requests check
  size and seed serialization. No paid generation, repeatability, live
  Civitai upload or final billing was verified in this review.
- Cloud asset caching, direct Router generation, SDK migration and
  subscription CLI image generation are outside this release.
