# Repository layout

| Directory or file | Contents |
|---|---|
| [node_library](../node_library/) | Optional packages in seven groups and the selective installer |
| [inventory.json](../node_library/inventory.json) | Package names, source locations, node identifiers, and workflow counts |
| [custom_nodes](../custom_nodes/) | Local extensions and copies of selected upstream packages |
| [comfyui-patches](../comfyui-patches/) | Changes to ComfyUI |
| [comfy-cli-patches](../comfy-cli-patches/) | Changes to the local copy of comfy-cli |
| [scripts](../scripts/) | Installation, maintenance, and test commands |
| [UPSTREAMS.tsv](../UPSTREAMS.tsv) | Sources and revisions of upstream packages |

## Installation methods

The selective installer reads the inventory and copies missing packages to the ComfyUI installation.
It also installs the shared **Node details** menu. It keeps existing files and directories.

The [maintenance commands](maintenance.md) synchronize the contents of `custom_nodes/` and apply patches.
They do not install all packages in `node_library/`.

## Execution on Spark

The [Spark encoder](../custom_nodes/spark_text_encoder/README.md) uses a Secure Shell (SSH) tunnel.
The client sends a prompt and an optional reference image to Spark.
Spark returns the text and conditioning tensors. The local computer samples and decodes the image.
