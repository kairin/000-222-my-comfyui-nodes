# Civitai · Format Saved PNG

Connect the **images** output of native **Save Image** directly to this node. Keep PNG metadata enabled. The node reads the file list for that exact saver execution and handles each batch member. It never uploads images. Open the [example workflow](../../docs/native-civitai-export.json) and select an installed SDXL checkpoint.

Open **Civitai · Format saved PNG** in the example to see the process map above the formatter and the details preview. The diagram uses the SVG from the shared spark_node_details package.

```mermaid
flowchart TD
  A[["Save Image · native ComfyUI"]]:::native --> B[("Original PNG<br/>Pixels, workflow and API prompt")]:::file
  A -->|"images wire"| C[["Format Saved PNG<br/>Read this saver's file list from the execution cache"]]:::custom
  B -.->|"Open the exact file for each image"| D
  C --> D{"Traceable sampler or<br/>supported provider?"}:::check
  D -->|No| E["Skip the copy and explain why<br/>Keep the original PNG"]:::warn
  D -->|Yes| F["Follow the selected image path<br/>Read active passes or the provider record"]:::custom
  F --> G["Civitai parameters<br/>Available prompts, seed and sampler settings,<br/>CFG, size and known resource IDs"]:::native
  F --> H["Readable prompt and JSON<br/>Pass settings, model names and LoRA strengths<br/>Provider only · Steps 0 means unavailable"]:::native
  G --> I[["Add metadata without changing the original chunks"]]:::custom
  H --> I
  I --> J[("Civitai subfolder<br/>One new copy per image")]:::file
  I --> K["Readable report<br/>Pass settings, LoRAs and warnings"]:::native
  I --> L["JSON details<br/>Files, sizes, timing and warnings"]:::native
  I --> M["PNG parameters<br/>Exact embedded Civitai text"]:::native
  classDef native fill:#e5f1ff,stroke:#4679aa,color:#163a60
  classDef custom fill:#d6f6ec,stroke:#007c67,color:#06483c,stroke-width:2px
  classDef file fill:#efe8ff,stroke:#795ab4,color:#3a2863
  classDef check fill:#fff1c9,stroke:#c28814,color:#553600,stroke-width:2px
  classDef warn fill:#ffebe4,stroke:#c16140,color:#772f1a
```

The copy goes in a Civitai subfolder beside the original. The formatter preserves the pixels and all original PNG chunks. It adds A1111-style parameters and a spark_civitai JSON record. The base pass supplies the summary. The readable prompt includes detected passes, changed prompts, LoRA filenames and available strengths. The node reads hashes and version IDs from local model metadata files when present. A site can ignore or strip fields.

**Check the copy before publishing.** Both files contain the original workflow, prompts and node settings. The copy also includes generation details in the positive prompt. Review private text, filenames and service settings before sharing.

## Existing PNGs

From the repository root with Pillow available, run the formatter directly. No ComfyUI process or model inference is required. The standalone command does not look up local model hashes.

```sh
uv run --no-project --with pillow python custom_nodes/spark_civitai_export/formatter.py image.png
```

Use `--output folder` to choose a directory. For a graph with several output nodes, specify the native saver ID with `--save-id 29`. The formatter never overwrites an existing file.

## Scope

Tested on ComfyUI 0.48.2. Supports ordinary KSampler and KSampler Advanced chains, direct prompts, selected native switches and branches, primitive values and standard LoRA loaders. Dynamic text, custom sampling, provider images and merged paths may have missing information. Check the details output. The live node keeps the original and reports a skipped copy when it cannot trace generation. The standalone command reports an error for these files. Use native Save Image alone when no copy is needed.

## Additional generation paths

The formatter follows supported SamplerCustomAdvanced chains and reads configured detailer settings. A detailer in the graph does not prove that it found a region. The node uses available cached controls and prompt text. The standalone command only has the saved graph. Check the report for missing values. A routed Seedream request with a recognized provider node can supply a model, prompt and seed without sampler settings. For that path, `Steps: 0` and `Sampler trace: unavailable` mark missing information.

New workflows need only the saved image connection. Existing workflows can also connect their prompt strings. The formatter includes those strings in the copy. Review the prompts before you share the image.

## Inspect a run

Open the formatter subgraph after a run. The report socket feeds Preview as Text with relative paths, byte counts, formatter time, sampler settings, model identifiers, LoRA strengths and warnings. Three native Preview as Text nodes show the readable report, the embedded Civitai parameters and indented JSON file details on every successful run. Batch previews separate each image with a heading. Right-click **Civitai · Format Saved PNG** and select **Node details**. Expand **PNG parameters** for an image to read the exact text from its saved copy. The panel reports executions observed in the current browser tab. The formatting time excludes image generation.
