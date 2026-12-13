from comfy.utils import lanczos
from comfy_api.latest import ComfyExtension, io


class DownscaleLongestSide1536(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SparkDownscaleLongestSide1536",
            display_name="Downscale Longest Side to 1536",
            category="image/transform",
            description="Fit an image within 1536 × 1536 pixels in one Lanczos resize, preserving its aspect ratio. Smaller images keep their original size.",
            inputs=[io.Image.Input("image")],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    def execute(cls, image):
        height, width = image.shape[1:3]
        longest = max(height, width)
        if longest <= 1536:
            return io.NodeOutput(image)

        scale = 1536 / longest
        target_width = max(1, round(width * scale))
        target_height = max(1, round(height * scale))
        resized = lanczos(image.movedim(-1, 1), target_width, target_height)
        if resized.ndim == 3:  # ComfyUI returns grayscale batches as BHW.
            return io.NodeOutput(resized.unsqueeze(-1))
        return io.NodeOutput(resized.movedim(1, -1))


class DownscaleExtension(ComfyExtension):
    async def get_node_list(self):
        return [DownscaleLongestSide1536]


async def comfy_entrypoint():
    return DownscaleExtension()
