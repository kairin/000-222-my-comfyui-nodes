# ComfyUI node library

[Vision Lab in Colab — full GPU launch, layout preview and Drive setup](docs/vision-lab.md)

[Requirements and implementation ledger](docs/requirements-ledger.md)

This library contains 117 node types in seven groups. You can install one package or a complete group.
The installer keeps your existing packages.
[Optional AI CLI Image Generator](docs/cli-image.md)


[Seedream setup and example](docs/seedream.md) · [Node catalog](node_library/README.md) · [Native node survey](docs/native-node-survey.md) · [Spark setup](custom_nodes/spark_text_encoder/README.md) · [Ideogram llama.cpp guide](docs/ideogram-llama.md) · [Distributed encoding spec](specs/010-distributed-encoding/spec.md) · [Contribute](CONTRIBUTING.md)

## Install your first node

You need ComfyUI, Git, and [uv](https://docs.astral.sh/uv/). The inventory covers ComfyUI 0.48.2 on Linux.

1. Clone the repository.

   ```bash
   git clone https://github.com/kairin/000-222-my-comfyui-nodes.git
   ```

2. Open the repository directory.

   ```bash
   cd 000-222-my-comfyui-nodes
   ```

3. Replace the example path with the directory that contains your ComfyUI installation.

   ```bash
   export COMFYUI_DIR="/path/to/ComfyUI"
   ```

4. Preview the installation.

   ```bash
   uv run --no-project python node_library/install.py "$COMFYUI_DIR/custom_nodes" spark_downscale_1536
   ```

5. If the paths are correct, install the package.

   ```bash
   uv run --no-project python node_library/install.py "$COMFYUI_DIR/custom_nodes" spark_downscale_1536 --apply
   ```

6. Restart ComfyUI.
7. Search for **Downscale Longest Side to 1536**.
8. Connect **Load Image** to the new node.
9. Connect the output to **Preview Image**.
10. Run the workflow.

The node keeps the aspect ratio. It reduces the longest side to 1536 pixels if necessary.
It does not enlarge smaller images.

## Choose a package

Replace `spark_downscale_1536` in both commands with a package name or a group name.
The installer includes **Node details**. It does not install model weights or Python dependencies.

| Group | Tasks |
|---|---|
| [encoding](node_library/README.md#encoding) | Encode prompts on Spark or load a local encoder. |
| [language](node_library/README.md#language) | Rewrite prompts with llama.cpp and compare model times. |
| [generation](node_library/README.md#generation) | Select a provider and prepare reference images for Seedream. |
| [captioning](node_library/README.md#captioning) | Organize photos and write captions for a folder. |
| [review](node_library/README.md#review) | Review subject images and export datasets. |
| [geometry](node_library/README.md#geometry) | Resize images, estimate depth, and prepare masks. |
| [metadata](node_library/README.md#metadata) | Find models and save generation settings with images. |

Some providers send images to external services and charge fees.
Read the [package requirements](node_library/README.md#compatibility-and-consolidation) before you use a provider.

## Inspect a node

Right-click a library node. Select **Node details**.
The panel shows settings, input connections, output types, and activity in the current browser tab.

### Example with Spark Text Encode

Spark runs the text encoder. ComfyUI runs the image sampler on the local computer.
The encoder panel shows the device, the model files, and the last response for the selected profile.

![Spark Text Encode shows the GB10 device, Magic Prompt adapter, processing time, tensor dimensions, and response size.](docs/images/spark-encoder.png)

In this example, Spark returned 72.3 MiB of data. Other nodes can show transfer sizes only if they measure them.

### Spark offload baseline

The Spark offload baseline uses a hybrid split with minimal downstream patch maintenance.
Standard upstream `llama.cpp` interfaces handle planning, vision, and chat.
Native `SparkTextEncode` (`custom_nodes/spark_text_encoder`, port `18246`) handles conditioning.

The patched `llama.cpp` Ideogram route (`LlamaCppIdeogramEncode` and `patches/llama-ideogram.patch`) is optional and experimental.
See the [Ideogram llama.cpp guide](docs/ideogram-llama.md) for protocol, patch, and test details.
Future Dynamo adoption (`R11` in the [distributed encoding spec](specs/010-distributed-encoding/spec.md)) requires covering every Spark role with reproducible efficiency and reliability gains.

## Colab workflow

The [Kandinsky Colab integration plan](docs/kandinsky-colab-integration.md) records the consolidated notebook design, the r5090 smoke test, and the Google Drive migration sequence.
Use `notebooks/consolidated_comfy_colab.ipynb` as the single Colab entry point.
Regenerate the notebook with `scripts/build_consolidated_colab.py`.

Start with [Colab setup and Drive storage](docs/colab.md). The notebooks write under `MyDrive/ComfyUI/`. Vision Lab saves uploads and image-stage history to `Photos/`. Read [existing library migration](docs/colab.md#existing-libraries) before switching an older installation.

- [Known failures, current limitations and checks](docs/colab.md#known-failures)
- [Runtime modules and character batch](docs/colab-runtime-modules.md)

## Durable operator workflows

Run repeatable operator tasks through `scripts/dbos_workflows.py`.
The script uses self-hosted DBOS with local PostgreSQL or SQLite and does not connect to DBOS Cloud.
It includes durable workflows for Colab staged runs, Drive tree migration, live ComfyUI windows, and Spark GPU benchmarks.

## Sources and licenses

See [UPSTREAMS.tsv](UPSTREAMS.tsv) for the original projects and revisions.
Each component retains its own license. For example, see the [Depth Anything V3 adapter license](node_library/geometry/spark_da3_nested/LICENSE).
This repository has no single license for all components.
