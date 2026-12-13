"""Depth Anything V2 with a configurable inference size."""
import cv2
import numpy as np
import torch

from comfy_api.latest import io


class DepthAnythingV2Analysis(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DepthAnythingV2Analysis",
            display_name="Depth Anything V2 Analysis",
            category="image/depth",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input(
                    "ckpt_name",
                    options=[
                        "depth_anything_v2_vitg.pth",
                        "depth_anything_v2_vitl.pth",
                        "depth_anything_v2_vitb.pth",
                        "depth_anything_v2_vits.pth",
                    ],
                    default="depth_anything_v2_vitl.pth",
                ),
                io.Int.Input(
                    "resolution", default=768, min=14, max=2048,
                    tooltip="Target size for inference, rounded to the model's 14-pixel patch grid.",
                ),
            ],
            outputs=[io.Image.Output(display_name="depth")],
        )

    @classmethod
    def execute(cls, image, ckpt_name, resolution):
        from comfy import model_management
        from comfy.utils import ProgressBar
        from custom_controlnet_aux.depth_anything_v2 import DepthAnythingV2Detector

        detector = DepthAnythingV2Detector.from_pretrained(filename=ckpt_name)
        detector.to(model_management.get_torch_device())
        progress = ProgressBar(len(image))
        maps = []
        for frame in image:
            model_management.throw_exception_if_processing_interrupted()
            rgb = frame.detach().cpu().clamp(0, 1).mul(255).to(torch.uint8).numpy()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            values = detector.model.infer_image(bgr, input_size=resolution, max_depth=1)
            depth = torch.from_numpy(np.ascontiguousarray(values)).float()
            minimum, maximum = torch.aminmax(depth)
            normalized = (depth - minimum) / (maximum - minimum).clamp_min(1e-8)
            maps.append(normalized.unsqueeze(-1).expand(-1, -1, 3))
            progress.update(1)
        return io.NodeOutput(torch.stack(maps))
