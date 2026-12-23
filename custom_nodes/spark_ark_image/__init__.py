import base64
import binascii
import io
import os
import re
import stat
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image, UnidentifiedImageError

ARK_IMAGE_URL = "https://ark.ap-southeast.bytepluses.com/api/v3/images/generations"
ARK_AGENT_PLAN_IMAGE_URL = (
    "https://ark.ap-southeast.bytepluses.com/api/plan/v3/images/generations"
)
BILLING_ROUTE_PLATFORM = "Platform (Own API Key)"
BILLING_ROUTE_AGENT_PLAN = "Agent Plan"
BILLING_ROUTES = [BILLING_ROUTE_PLATFORM, BILLING_ROUTE_AGENT_PLAN]
AGENT_PLAN_MODELS = [
    "dola-seedream-5.5",
    "dola-seedream-5.0-pro",
    "dola-seedream-5.0-flash",
]
MAX_REFERENCE_BYTES = 30_000_000


def read_api_key(billing_route=BILLING_ROUTE_PLATFORM):
    if billing_route == BILLING_ROUTE_AGENT_PLAN:
        env_var = "AGENT_API_KEY"
        filename = ".api-token-subscript"
        missing_msg = (
            f"Set {env_var} for ComfyUI or put your Agent Plan key in {{path}} with mode 600."
        )
    elif billing_route == BILLING_ROUTE_PLATFORM:
        env_var = "ARK_API_KEY"
        filename = ".api-token-seedream"
        missing_msg = f"Set {env_var} for ComfyUI or put your key in {{path}} with mode 600."
    else:
        raise ValueError("Unknown billing route.")

    key = os.environ.get(env_var, "").strip()
    if key:
        return key

    path = Path.home() / ".dotfiles/.comfy/.bytedance/.seedream" / filename
    try:
        with path.open(encoding="utf-8") as handle:
            info = os.fstat(handle.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
            ):
                raise RuntimeError(
                    "The Ark key file must be owned by the ComfyUI user and private (chmod 600)."
                )
            key = handle.read().strip()
    except FileNotFoundError:
        pass
    except (OSError, UnicodeError):
        raise RuntimeError(f"Could not read the Ark key file at {path}.") from None

    if key:
        return key
    raise RuntimeError(missing_msg.format(path=path))


def validate_reference_images(images):
    if images.ndim != 4 or images.shape[-1] not in (3, 4) or not 1 <= len(images) <= 10:
        raise ValueError("Connect a batch of 1 to 10 RGB or RGBA reference images.")

    _, height, width, _ = images.shape
    if not (
        min(width, height) > 14
        and width * height <= 36_000_000
        and 1 / 16 <= width / height <= 16
    ):
        raise ValueError(
            "Ark reference images require sides over 14 px, at most 36 MP, and an aspect ratio from 1:16 to 16:1."
        )


def encode_references(images):
    validate_reference_images(images)
    references = []
    for image in images:
        pixels = image.detach().to(device="cpu", dtype=torch.float32).clamp(0, 1)
        pixels = (pixels * 255).round().to(torch.uint8).numpy()
        with io.BytesIO() as buffer:
            Image.fromarray(pixels).save(buffer, format="PNG")
            if buffer.tell() > MAX_REFERENCE_BYTES:
                raise ValueError("An encoded Ark reference image exceeds 30 MB.")
            encoded = base64.b64encode(buffer.getbuffer()).decode("ascii")
        references.append(f"data:image/png;base64,{encoded}")
    return references


def encode_composite_reference(image):
    validate_reference_images(image)
    if len(image) != 1 or image.shape[-1] != 3:
        raise ValueError("Connect exactly one RGB composite reference.")

    pixels = image[0].detach().to(device="cpu", dtype=torch.float32)
    pixels = pixels.mul(255).clamp_(0, 255).round_().to(torch.uint8).numpy()
    photo = Image.fromarray(pixels)
    prefix = "data:image/jpeg;base64,"
    for quality, subsampling in ((95, 0), (92, 2), (85, 2), (75, 2), (60, 2), (40, 2)):
        with io.BytesIO() as buffer:
            photo.save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
            # Keep the base64 data URL itself within the 30 MB budget as well.
            if len(prefix) + 4 * ((buffer.tell() + 2) // 3) < MAX_REFERENCE_BYTES:
                return prefix + base64.b64encode(buffer.getbuffer()).decode("ascii")
    raise ValueError("The composite JPEG could not fit within the 30 MB Ark reference budget.")


def ark_error(response, payload, key):
    error = payload.get("error") if isinstance(payload, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    request_id = response.headers.get("x-tt-logid") or response.headers.get(
        "x-request-id"
    )
    details = [
        value
        for value in (code, request_id)
        if isinstance(value, str)
        and key not in value
        and re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", value)
    ]
    suffix = f" ({', '.join(details)})" if details else ""
    return RuntimeError(
        f"BytePlus ModelArk image request failed with HTTP {response.status_code}{suffix}."
    )


def generate_image(body, key, url=ARK_IMAGE_URL):
    try:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}"},
            json=body,
            timeout=(10, 180),
            allow_redirects=False,
        )
    except requests.Timeout:
        raise RuntimeError(
            "BytePlus ModelArk did not respond in time. Check Ark usage before retrying."
        ) from None
    except requests.RequestException:
        raise RuntimeError("Could not connect to BytePlus ModelArk.") from None

    with response:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.status_code != 200 or (
            isinstance(payload, dict) and payload.get("error")
        ):
            raise ark_error(response, payload, key)

    images = payload.get("data") if isinstance(payload, dict) else None
    if (
        not isinstance(images, list)
        or len(images) != 1
        or not isinstance(images[0], dict)
    ):
        raise RuntimeError(
            "BytePlus ModelArk did not return the expected single image."
        )
    encoded = images[0].get("b64_json")
    if not isinstance(encoded, str) or not encoded:
        raise RuntimeError("BytePlus ModelArk returned no image data.")
    try:
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
            if body["background"] == "transparent" and not (
                "A" in image.getbands() or "transparency" in image.info
            ):
                raise RuntimeError(
                    "Ark returned an image with no alpha channel for the transparent request."
                )
            rgba = (
                torch.from_numpy(
                    np.asarray(image.convert("RGBA"), dtype=np.float32)
                ).unsqueeze(0)
                / 255
            )
    except (
        binascii.Error,
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ):
        raise RuntimeError(
            "Could not decode the image returned by BytePlus ModelArk."
        ) from None

    return rgba[..., :3].contiguous(), rgba, 1 - rgba[..., 3]


MAX_REFERENCE_IMAGES = 10


WEB_DIRECTORY = "./web"
PRESETS = [
    "(1K) Auto",
    "(1.5K) Auto",
    "(2K) Auto",
    "(1K) 1024x1024 (1:1)",
    "(1K) 880x1184 (3:4)",
    "(1K) 1184x880 (4:3)",
    "(1K) 1360x768 (16:9)",
    "(1K) 768x1360 (9:16)",
    "(1K) 832x1248 (2:3)",
    "(1K) 1248x832 (3:2)",
    "(1K) 1568x672 (21:9)",
    "(1.5K) 1536x1536 (1:1)",
    "(1.5K) 1328x1776 (3:4)",
    "(1.5K) 1776x1328 (4:3)",
    "(1.5K) 2048x1152 (16:9)",
    "(1.5K) 1152x2048 (9:16)",
    "(1.5K) 1248x1888 (2:3)",
    "(1.5K) 1888x1248 (3:2)",
    "(1.5K) 2352x1008 (21:9)",
    "(2K) 2048x2048 (1:1)",
    "(2K) 1776x2368 (3:4)",
    "(2K) 2368x1776 (4:3)",
    "(2K) 2736x1536 (16:9)",
    "(2K) 1536x2736 (9:16)",
    "(2K) 1680x2512 (2:3)",
    "(2K) 2512x1680 (3:2)",
    "(2K) 3136x1344 (21:9)",
    "(4K) 2880x2880 (1:1)",
    "(4K) 2448x3264 (3:4)",
    "(4K) 3264x2448 (4:3)",
    "(4K) 3840x2160 (16:9)",
    "(4K) 2160x3840 (9:16)",
    "(4K) 2336x3504 (2:3)",
    "(4K) 3504x2336 (3:2)",
    "(4K) 4368x1872 (21:9)",
    "Custom",
]


def resolve_size(size, size_preset, width, height):
    if size_preset == "Custom":
        if not 921600 <= width * height <= 8294400 or not 1/16 <= width/height <= 16:
            raise ValueError("Seedream 5.5 needs 921600 to 8294400 pixels and aspect ratio 1:16 to 16:1.")
        return f"{width}x{height}"
    if size_preset in PRESETS:
        return size_preset.split()[0].strip("()") if size_preset.endswith("Auto") else size_preset.split()[1]
    if size_preset not in (None, "Linked size"):
        raise ValueError("Unknown size preset.")
    return size.strip()


class ArkImageGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "endpoint_id": (
                    "STRING",
                    {"default": "", "tooltip": "Your BytePlus ModelArk endpoint ID."},
                ),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "size": (
                    "STRING",
                    {
                        "default": "2K",
                        "tooltip": "A supported size tier or widthxheight.",
                    },
                ),
                "background": (["transparent", "opaque", "auto"],),
                "watermark": ("BOOLEAN", {"default": True}),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 2147483647,
                        "control_after_generate": True,
                        "tooltip": "Controls local reruns. Enable send_seed to also include this value in the Ark request.",
                    },
                ),
            },
            "optional": {
                "reference_images": (
                    "IMAGE",
                    {"tooltip": "First reference image or an existing image batch."},
                ),
                **{
                    f"reference_image_{index}": (
                        "IMAGE",
                        {"tooltip": f"Reference {index} at its own dimensions."},
                    )
                    for index in range(2, MAX_REFERENCE_IMAGES + 1)
                },
                "composite_reference": (
                    "IMAGE",
                    {"tooltip": "One RGB reference sheet, encoded as JPEG at full resolution within the Ark size limit."},
                ),
                "size_preset": (PRESETS + ["Linked size"], {"default": "(2K) Auto",
                    "tooltip": "Use Linked size for a connected size string."}),
                "width": ("INT", {"default": 2048, "min": 240, "max": 11520, "step": 2}),
                "height": ("INT", {"default": 2048, "min": 240, "max": 11520, "step": 2}),
                "send_seed": ("BOOLEAN", {"default": False,
                    "tooltip": "Experimental. Direct Seedream 5.5 may ignore or reject seed. No automatic retry."}),
                "billing_route": (
                    BILLING_ROUTES,
                    {
                        "default": BILLING_ROUTE_PLATFORM,
                        "tooltip": "Platform uses /api/v3 and .api-token-seedream. Agent Plan uses /api/plan/v3 and .api-token-subscript.",
                    },
                ),
                "plan_model": (
                    AGENT_PLAN_MODELS,
                    {
                        "default": AGENT_PLAN_MODELS[0],
                        "tooltip": "Model name used when billing_route is Agent Plan.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("image", "rgba", "mask")
    FUNCTION = "generate"
    CATEGORY = "image/BytePlus ModelArk"
    DESCRIPTION = (
        "Calls your BytePlus ModelArk account directly. Connect rgba to Save Image to keep transparency. "
        "Mask follows Load Image convention (white means transparent)."
    )

    def generate(
        self,
        endpoint_id,
        prompt,
        size,
        background,
        watermark,
        seed=0,
        reference_images=None,
        reference_image_2=None,
        reference_image_3=None,
        reference_image_4=None,
        reference_image_5=None,
        reference_image_6=None,
        reference_image_7=None,
        reference_image_8=None,
        reference_image_9=None,
        reference_image_10=None,
        composite_reference=None,
        size_preset=None,
        width=2048,
        height=2048,
        send_seed=False,
        variation=None,
        billing_route=BILLING_ROUTE_PLATFORM,
        plan_model=AGENT_PLAN_MODELS[0],
    ):
        size = resolve_size(size, size_preset, width, height)
        if billing_route not in BILLING_ROUTES:
            raise ValueError("Unknown billing route.")
        if billing_route == BILLING_ROUTE_AGENT_PLAN:
            if plan_model not in AGENT_PLAN_MODELS:
                raise ValueError("Unknown Agent Plan model.")
            if not prompt.strip() or not size:
                raise ValueError("Enter a prompt and a size.")
            model_name = plan_model
            key = read_api_key(BILLING_ROUTE_AGENT_PLAN)
            url = ARK_AGENT_PLAN_IMAGE_URL
        else:
            if not endpoint_id.strip() or not prompt.strip() or not size:
                raise ValueError("Enter the Ark endpoint ID, a prompt, and a size.")
            model_name = endpoint_id.strip()
            key = read_api_key()
            url = ARK_IMAGE_URL
        dimensions = re.fullmatch(r"([0-9]+)\s*[xX×]\s*([0-9]+)", size)
        if dimensions:
            size = f"{dimensions[1]}x{dimensions[2]}"
        body = {
            "model": model_name,
            "prompt": prompt,
            "size": size,
            "response_format": "b64_json",
            "output_format": "png",
            "background": background,
            "watermark": watermark,
        }
        if send_seed:
            if type(seed) is not int or not 0 <= seed <= 2147483647:
                raise ValueError("Seed must be between 0 and 2147483647.")
            body["seed"] = seed
        inputs = (
            reference_images,
            reference_image_2,
            reference_image_3,
            reference_image_4,
            reference_image_5,
            reference_image_6,
            reference_image_7,
            reference_image_8,
            reference_image_9,
            reference_image_10,
        )
        batches = [images for images in inputs if images is not None]
        if composite_reference is not None:
            if batches:
                raise ValueError("The composite reference must be the only Ark reference input.")
            body["image"] = encode_composite_reference(composite_reference)
        elif batches:
            if sum(len(images) for images in batches) > MAX_REFERENCE_IMAGES:
                raise ValueError(
                    f"Ark accepts up to {MAX_REFERENCE_IMAGES} reference images per request."
                )
            references = []
            for images in batches:
                references.extend(encode_references(images))
            body["image"] = references[0] if len(references) == 1 else references
        if url == ARK_IMAGE_URL:
            return generate_image(body, key)
        return generate_image(body, key, url=url)


NODE_CLASS_MAPPINGS = {"SparkArkImageGenerate": ArkImageGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SparkArkImageGenerate": "Ark Image Generate (Own API Key)"
}
