"""Depth-only registration for ComfyUI-DepthAnythingV3, pinned at 20ef6c8ccf8d57a0ad6f6fa7031739eb8489f2a4."""
from comfy_api.latest import ComfyExtension

from .nodes.load_model import DownloadAndLoadDepthAnythingV3Model
from .nodes.nodes_inference import DepthAnything_V3
from .v2_analysis import DepthAnythingV2Analysis


class SparkDA3DepthExtension(ComfyExtension):
    async def get_node_list(self):
        return [DownloadAndLoadDepthAnythingV3Model, DepthAnything_V3, DepthAnythingV2Analysis]


async def comfy_entrypoint():
    return SparkDA3DepthExtension()
