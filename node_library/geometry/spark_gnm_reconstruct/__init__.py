"""Opt-in Apache-2.0 ComfyUI node wrapper for Google GNM (`google/GNM@aa3c115`)."""

from comfy_api.latest import ComfyExtension

from .nodes import GNMReconstruct


class SparkGNMExtension(ComfyExtension):
    async def get_node_list(self):
        return [GNMReconstruct]


async def comfy_entrypoint():
    return SparkGNMExtension()
