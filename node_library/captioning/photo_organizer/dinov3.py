from contextlib import contextmanager
from collections import Counter
import mmap
import os
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

from PIL import Image
import torch

import comfy.model_management
import folder_paths

if __package__:  # ComfyUI imports this as a package; direct profile tests do not.
    from .engine_inventory import has_potential_variant, iter_variants
else:
    from engine_inventory import has_potential_variant, iter_variants


ENGINE_FOLDER = "photo_organizer"
DEFAULT_ENGINE = "dinov3_vit7b16.plan"
LARGEST_ENGINE = "Largest compatible engine"
ENGINE_EXTENSIONS = {".plan", ".engine"}
INPUT_SIZE = 256
INPUT_SHAPE = (1, 3, INPUT_SIZE, INPUT_SIZE)
OUTPUT_SHAPE = (1, 4096)

folder_paths.add_model_folder_path(ENGINE_FOLDER, str(Path(folder_paths.models_dir) / ENGINE_FOLDER))
folder_paths.folder_names_and_paths[ENGINE_FOLDER][1].update(ENGINE_EXTENSIONS)


def tensorrt_runtime():
    try:
        import tensorrt
    except ImportError:
        # The Spark's existing ComfyUI installation supplies its CUDA bindings here.
        try:
            from custom_nodes.spark_tensorrt_vision import load_tensorrt
        except ImportError as error:
            raise RuntimeError("Install TensorRT for your CUDA version in the ComfyUI Python environment.") from error
        return load_tensorrt()
    return tensorrt


def profile_batch_size(engine):
    """Return the largest valid batch from the engine's first input profile."""
    return profile_batch_sizes(engine)[2]


def profile_batch_sizes(engine):
    """Return the validated minimum, optimum and maximum batch sizes."""
    try:
        input_shape = tuple(engine.get_tensor_shape("pixel_values"))
    except (AttributeError, TypeError, ValueError) as error:
        raise RuntimeError("The TensorRT engine does not provide a usable DINOv3 input shape.") from error
    if input_shape == INPUT_SHAPE:
        return (1, 1, 1)
    if len(input_shape) != 4 or input_shape[0] != -1 or input_shape[1:] != INPUT_SHAPE[1:]:
        raise RuntimeError("The TensorRT engine does not match the DINOv3 image embedding export.")
    try:
        minimum_shape, optimum_shape, maximum_shape = (
            tuple(shape) for shape in engine.get_tensor_profile_shape("pixel_values", 0)
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise RuntimeError("The TensorRT engine does not provide a usable DINOv3 batch profile.") from error
    if (
        any(
            len(shape) != 4 or shape[1:] != INPUT_SHAPE[1:]
            for shape in (minimum_shape, optimum_shape, maximum_shape)
        )
        or minimum_shape[0] != 1
        or not (minimum_shape[0] <= optimum_shape[0] <= maximum_shape[0])
    ):
        raise RuntimeError("The TensorRT engine does not match the DINOv3 image embedding export.")
    return (minimum_shape[0], optimum_shape[0], maximum_shape[0])


def batch_ranges(image_count, maximum_batch_size):
    """Yield ordered, profile-compatible slices for one encoder request."""
    return (
        (start, min(start + maximum_batch_size, image_count))
        for start in range(0, image_count, maximum_batch_size)
    )


def enqueue_batch(context, stream, images, embeddings, batch_counts):
    shape = tuple(images.shape)
    if not (
        context.set_input_shape("pixel_values", shape)
        and tuple(context.get_tensor_shape("embedding")) == (shape[0], OUTPUT_SHAPE[1])
        and context.set_tensor_address("pixel_values", images.data_ptr())
        and context.set_tensor_address("embedding", embeddings.data_ptr())
        and context.execute_async_v3(stream.cuda_stream)
    ):
        raise RuntimeError("TensorRT could not encode a DINOv3 image.")
    batch_counts[shape[0]] += 1


class DinoTensorRT:
    image_size = INPUT_SIZE

    def __init__(self, engine=None):
        self.engine = engine
        self._compatible_plan = None
        self._failed_prompt = None
        self._selection_key = None
        self._validated_capacity = None


    @property
    def engine_filename(self):
        if self.engine == LARGEST_ENGINE:
            return None
        return self.engine or DEFAULT_ENGINE

    @property
    def capacity(self):
        """The run-local validated capacity, available after maximum selection."""
        return self._validated_capacity

    @staticmethod
    def prepare_image(image):
        width, height = image.size
        short = min(width, height)
        width, height = width * INPUT_SIZE // short, height * INPUT_SIZE // short
        image = image.resize((width, height), Image.Resampling.BICUBIC)
        left, top = round((width - INPUT_SIZE) / 2), round((height - INPUT_SIZE) / 2)
        return image.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))

    def engine_path(self):
        if self.engine == LARGEST_ENGINE:
            raise RuntimeError("Resolve the largest compatible DINOv3 engine before opening it.")
        if self.engine is None:
            plan = Path(folder_paths.models_dir) / ENGINE_FOLDER / self.engine_filename
            if not plan.is_file():
                raise RuntimeError(f"Install the default DINOv3 engine at {plan}, or select an installed engine.")
            return plan
        if not self.engine:
            raise RuntimeError("Select an installed DINOv3 TensorRT engine.")
        path = folder_paths.get_full_path(ENGINE_FOLDER, self.engine)
        if not path or Path(path).suffix.lower() not in ENGINE_EXTENSIONS:
            raise RuntimeError(f"Install {self.engine} in a ComfyUI {ENGINE_FOLDER} model folder.")
        return Path(path)

    @staticmethod
    def _inventory_entries():
        entries = []
        for filename in folder_paths.get_filename_list(ENGINE_FOLDER):
            path = folder_paths.get_full_path(ENGINE_FOLDER, filename)
            if path and Path(path).suffix.lower() in ENGINE_EXTENSIONS:
                entries.append((filename, path))
        return entries

    def has_largest_candidate(self):
        """Check installed metadata only; TensorRT is intentionally not loaded."""
        return has_largest_candidate()

    def resolve_largest(self):
        """Probe once and return a run-local encoder pinned to one stable file."""
        if self.engine != LARGEST_ENGINE:
            return self
        failures = []
        for variant in iter_variants(self._inventory_entries()):
            candidate = DinoTensorRT(variant.filename)
            candidate._selection_key = variant.file_key
            try:
                with candidate.open_encoder() as session:
                    candidate._validated_capacity = session.capacity
                    optimum = session.optimum_capacity
                del session
                if (
                    candidate._validated_capacity != variant.capacity
                    or optimum != variant.capacity
                ):
                    raise RuntimeError("The TensorRT engine profile does not match its approved optimum and capacity.")
                if candidate._file_key() != variant.file_key:
                    raise RuntimeError("The TensorRT engine changed while it was being checked.")
            except (AttributeError, OSError, RuntimeError, ValueError) as error:
                failures.append(f"{variant.filename}: {error}")
                continue
            candidate._compatible_plan = candidate._selection_key
            return candidate
        detail = f" ({'; '.join(failures)})" if failures else ""
        raise RuntimeError("No compatible approved DINOv3 TensorRT engine is installed." + detail)

    def _file_key(self):
        plan = self.engine_path()
        info = plan.stat()
        return (plan.resolve(), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def is_compatible(self, dynprompt=None):
        if dynprompt is not None and self._failed_prompt is not None and self._failed_prompt() is dynprompt:
            return False
        try:
            if self.engine == LARGEST_ENGINE:
                self.resolve_largest()
                return True
            key = self._file_key()
            if key != self._compatible_plan:
                with self.open_encoder():
                    self._compatible_plan = key
            return True
        except (AttributeError, OSError, RuntimeError, ValueError):
            self._compatible_plan = None
            self._failed_prompt = ref(dynprompt) if dynprompt is not None else None
            return False

    @contextmanager
    def open_encoder(self):
        if self.engine == LARGEST_ENGINE:
            with self.resolve_largest().open_encoder() as encoder:
                yield encoder
            return
        plan = self.engine_path()
        if self._selection_key is not None and self._file_key() != self._selection_key:
            raise RuntimeError("The selected DINOv3 TensorRT engine changed before inference.")
        device = comfy.model_management.get_torch_device()
        if device.type != "cuda" or torch.version.cuda is None:
            raise RuntimeError("DINOv3 TensorRT requires an NVIDIA GPU and a CUDA-enabled PyTorch installation.")
        trt = tensorrt_runtime()
        logger = trt.Logger(trt.Logger.WARNING)
        with torch.cuda.device(device):
            runtime = trt.Runtime(logger)
            with plan.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as buffer:
                opened = os.fstat(file.fileno())
                opened_key = (
                    plan.resolve(),
                    opened.st_dev,
                    opened.st_ino,
                    opened.st_size,
                    opened.st_mtime_ns,
                    opened.st_ctime_ns,
                )
                if self._selection_key is not None and opened_key != self._selection_key:
                    raise RuntimeError("The selected DINOv3 TensorRT engine changed before it was opened.")
                engine = runtime.deserialize_cuda_engine(buffer)
                if self._selection_key is not None and self._file_key() != self._selection_key:
                    raise RuntimeError("The selected DINOv3 TensorRT engine changed while loading.")
            if engine is None:
                raise RuntimeError("TensorRT could not read the DINOv3 engine. Rebuild it for this GPU and TensorRT version.")
            context = engine.create_execution_context()
            if context is None:
                raise RuntimeError("TensorRT could not create a DINOv3 execution context.")

            if (
                engine.num_io_tensors != 2
                or engine.get_tensor_mode("pixel_values") != trt.TensorIOMode.INPUT
                or engine.get_tensor_mode("embedding") != trt.TensorIOMode.OUTPUT
                or engine.get_tensor_dtype("pixel_values") != trt.float32
                or engine.get_tensor_dtype("embedding") != trt.float32
                or not context.set_input_shape("pixel_values", INPUT_SHAPE)
                or tuple(context.get_tensor_shape("embedding")) != OUTPUT_SHAPE
            ):
                raise RuntimeError("The TensorRT engine does not match the DINOv3 image embedding export.")

            _minimum_batch_size, optimum_batch_size, _profile_maximum = profile_batch_sizes(engine)
            # Keep the established profile_batch_size hook for existing focused
            # benchmark harnesses that substitute a measured maximum.
            maximum_batch_size = profile_batch_size(engine)
            if self._validated_capacity is not None and maximum_batch_size != self._validated_capacity:
                raise RuntimeError("The selected DINOv3 TensorRT engine profile changed before inference.")
            if not (
                context.set_input_shape("pixel_values", (maximum_batch_size, *INPUT_SHAPE[1:]))
                and tuple(context.get_tensor_shape("embedding")) == (maximum_batch_size, OUTPUT_SHAPE[1])
                and context.set_input_shape("pixel_values", INPUT_SHAPE)
            ):
                raise RuntimeError("The TensorRT engine does not provide a usable DINOv3 output profile.")

            stream = torch.cuda.Stream(device=device)
            batch_counts = Counter()

            @torch.inference_mode()
            def encode_image(pixels, crop=False):
                try:
                    with torch.cuda.stream(stream):
                        images = pixels.to(device).permute(0, 3, 1, 2).contiguous()
                        mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
                        std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
                        images.sub_(mean).div_(std)
                        embeddings = torch.empty((len(images), OUTPUT_SHAPE[1]), dtype=torch.float32, device=device)
                        for start, stop in batch_ranges(len(images), maximum_batch_size):
                            comfy.model_management.throw_exception_if_processing_interrupted()
                            enqueue_batch(context, stream, images[start:stop], embeddings[start:stop], batch_counts)
                finally:
                    stream.synchronize()
                return SimpleNamespace(image_embeds=embeddings)

            yield SimpleNamespace(
                image_size=self.image_size,
                prepare_image=self.prepare_image,
                encode_image=encode_image,
                capacity=maximum_batch_size,
                optimum_capacity=optimum_batch_size,
                fill_capacity=maximum_batch_size if self._selection_key is not None else None,
                batch_counts=batch_counts,
            )


def has_largest_candidate():
    """Return whether an approved installed plan exists without probing TensorRT."""
    return has_potential_variant(DinoTensorRT._inventory_entries())


class DinoTensorRTLoader:
    @classmethod
    def INPUT_TYPES(cls):
        engines = folder_paths.get_filename_list(ENGINE_FOLDER)
        if DEFAULT_ENGINE in engines:
            engines = [DEFAULT_ENGINE, *[engine for engine in engines if engine != DEFAULT_ENGINE]]
        choices = [*(engines or [""]), LARGEST_ENGINE]
        return {"required": {}, "optional": {
            "engine": (choices, {
                "tooltip": f"Select an installed engine. {DEFAULT_ENGINE} is listed first when present.",
            }),
        }}

    RETURN_TYPES = ("PHOTO_ORGANIZER_EMBEDDER",)
    RETURN_NAMES = ("image_encoder",)
    FUNCTION = "load"
    CATEGORY = "image/organize"
    DESCRIPTION = "Load a DINOv3 ViT-7B embedding engine built for this NVIDIA GPU."

    @classmethod
    def VALIDATE_INPUTS(cls, engine=None):
        # Resolve the saved selection at runtime so Auto can handle a missing engine.
        return True

    def load(self, use_default_engine=None, engine=None):
        if use_default_engine is True:
            engine = None
        elif use_default_engine is False and engine is None:
            engine = ""
        return (DinoTensorRT(engine),)
