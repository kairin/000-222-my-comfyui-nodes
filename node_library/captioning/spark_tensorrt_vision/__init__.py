from contextlib import contextmanager
from mmap import ACCESS_READ, mmap
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import torch

import comfy.model_management
from comfy_api.latest import ComfyExtension, io
import folder_paths


TRT_VERSION = "10.13.3.9"
TRT_SITE = Path(folder_paths.__file__).resolve().parent / ".runtime" / "tensorrt-cu13" / TRT_VERSION / "site-packages"
ENGINE_NAME = f"dinov3_vit7b16.sm121.trt{TRT_VERSION}.plan"
MODEL_DIR = Path("dinov3/By Use/Visual Similarity/DINOv3 ViT-7B ONNX")
INPUT_SIZE = 256
INPUT_SHAPE = (1, 3, INPUT_SIZE, INPUT_SIZE)
OUTPUT_SHAPE = (1, 4096)


def load_tensorrt():
    if str(TRT_SITE) not in sys.path:
        sys.path.insert(0, str(TRT_SITE))
    try:
        import tensorrt_bindings
    except ImportError as error:
        raise RuntimeError(f"Could not load TensorRT {TRT_VERSION} from {TRT_SITE}: {error}") from error
    if tensorrt_bindings.__version__ != TRT_VERSION:
        raise RuntimeError(f"This DINOv3 engine requires TensorRT {TRT_VERSION}.")
    return tensorrt_bindings


class DinoTensorRT:
    image_size = INPUT_SIZE

    @staticmethod
    def prepare_image(image):
        width, height = image.size
        short = min(width, height)
        width, height = width * INPUT_SIZE // short, height * INPUT_SIZE // short
        image = image.resize((width, height), Image.Resampling.BICUBIC)
        left, top = round((width - INPUT_SIZE) / 2), round((height - INPUT_SIZE) / 2)
        return image.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))

    @contextmanager
    def open_encoder(self):
        plan = Path(folder_paths.models_dir) / MODEL_DIR / ENGINE_NAME
        if not plan.is_file():
            raise RuntimeError(f"The DINOv3 TensorRT engine is missing from {plan}.")
        device = comfy.model_management.get_torch_device()
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 1):
            raise RuntimeError("The DINOv3 TensorRT engine was built for a GB10 GPU.")
        trt = load_tensorrt()
        logger = trt.Logger(trt.Logger.WARNING)
        with torch.cuda.device(device):
            runtime = trt.Runtime(logger)
            with plan.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as buffer:
                engine = runtime.deserialize_cuda_engine(buffer)
            if engine is None:
                raise RuntimeError("TensorRT could not deserialize the DINOv3 engine.")
            context = engine.create_execution_context()
            if context is None:
                raise RuntimeError("TensorRT could not create a DINOv3 execution context.")
            if (
                engine.num_io_tensors != 2
                or engine.get_tensor_dtype("pixel_values") != trt.float32
                or engine.get_tensor_dtype("embedding") != trt.float32
                or not context.set_input_shape("pixel_values", INPUT_SHAPE)
                or tuple(context.get_tensor_shape("embedding")) != OUTPUT_SHAPE
            ):
                raise RuntimeError("The TensorRT engine does not match the DINOv3 image embedding export.")

            stream = torch.cuda.Stream(device=device)

            @torch.inference_mode()
            def encode_image(pixels, crop=False):
                try:
                    with torch.cuda.stream(stream):
                        images = pixels.to(device).permute(0, 3, 1, 2).contiguous()
                        mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
                        std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
                        images.sub_(mean).div_(std)
                        embeddings = torch.empty((len(images), OUTPUT_SHAPE[1]), dtype=torch.float32, device=device)
                        for image, embedding in zip(images, embeddings, strict=True):
                            comfy.model_management.throw_exception_if_processing_interrupted()
                            if not (
                                context.set_tensor_address("pixel_values", image.data_ptr())
                                and context.set_tensor_address("embedding", embedding.data_ptr())
                                and context.execute_async_v3(stream.cuda_stream)
                            ):
                                raise RuntimeError("TensorRT could not encode a DINOv3 image.")
                finally:
                    stream.synchronize()
                return SimpleNamespace(image_embeds=embeddings)

            yield SimpleNamespace(
                image_size=self.image_size, prepare_image=self.prepare_image, encode_image=encode_image
            )


ImageEmbedder = io.Custom("SPARK_IMAGE_EMBEDDER")


class SparkDinoTensorRTLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SparkDinoTensorRTLoader",
            display_name="Load DINOv3 ViT-7B (TensorRT)",
            category="Spark/Dataset",
            description="Use the DINOv3 ViT-7B TensorRT engine built for the Spark GB10 GPU.",
            inputs=[],
            outputs=[ImageEmbedder.Output(display_name="image_encoder")],
        )

    @classmethod
    def execute(cls):
        return io.NodeOutput(DinoTensorRT())


class SparkTensorRTVisionExtension(ComfyExtension):
    async def get_node_list(self):
        return [SparkDinoTensorRTLoader]


async def comfy_entrypoint():
    return SparkTensorRTVisionExtension()
