import base64
import binascii
import io
import os
import re

import numpy as np
import requests
import torch
from PIL import Image, UnidentifiedImageError

ARK_IMAGE_URL = "https://ark.ap-southeast.bytepluses.com/api/v3/images/generations"
MAX_REFERENCE_BYTES = 30_000_000


def read_api_key():
    key = os.environ.get("ARK_API_KEY", "").strip()
    if key:
        return key

    raise RuntimeError("Set ARK_API_KEY in the ComfyUI environment.")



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


def generate_image(body, key):
    try:
        response = requests.post(
            ARK_IMAGE_URL,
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
                "variation": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 2**53 - 1,
                        "control_after_generate": True,
                        "tooltip": "Change this value to request a new image with the same settings. Ark receives no seed.",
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
        variation,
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
    ):
        size = size.strip()
        if not endpoint_id.strip() or not prompt.strip() or not size:
            raise ValueError("Enter the Ark endpoint ID, a prompt, and a size.")
        dimensions = re.fullmatch(r"([0-9]+)\s*[xX×]\s*([0-9]+)", size)
        if dimensions:
            size = f"{dimensions[1]}x{dimensions[2]}"
        key = read_api_key()
        body = {
            "model": endpoint_id.strip(),
            "prompt": prompt,
            "size": size,
            "response_format": "b64_json",
            "output_format": "png",
            "background": background,
            "watermark": watermark,
        }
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
        return generate_image(body, key)


NODE_CLASS_MAPPINGS = {"SparkArkImageGenerate": ArkImageGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SparkArkImageGenerate": "Ark Image Generate (Own API Key)"
}
