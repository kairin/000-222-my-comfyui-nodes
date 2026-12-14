"""Build the explicit local ComfyUI prompt for a masked character replacement.

The caller chooses all three input files and the caption.  This module does
not inspect directories, choose a target, submit a prompt, or contact a host.
"""

from __future__ import annotations

from pathlib import PurePath


def _basename(value: str, name: str) -> str:
    if not isinstance(value, str) or not value or PurePath(value).name != value:
        raise ValueError(f"{name} must be a local input basename")
    return value


def build(
    source: str, reference: str, mask: str, caption: str, seed: int, prefix: str
) -> dict[str, dict]:
    """Return an API prompt preserving ``source`` outside white mask pixels.

    ``mask`` is loaded from its red channel; for a grayscale PNG this is its
    grayscale value, so white is editable and black is preserved.  The graph
    uses the saved MSI Ideogram settings and feeds source then character into
    ``ReferenceMultiLatent``.  ``ImageCompositeMasked`` makes the generated
    pixels visible only inside the supplied mask at original image resolution.
    """
    source = _basename(source, "source")
    reference = _basename(reference, "reference")
    mask = _basename(mask, "mask")
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("caption must be non-empty")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise ValueError("seed must be a non-negative 63-bit integer")
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("prefix must be non-empty")

    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "Ideogram 4.6/ideogram_4.6_bf16.safetensors",
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "NAS/By Use/Diffusion Encoders/Qwen Image 2.1 - Qwen3-VL 8B/qwen3vl_8b_int8_convrot.safetensors",
                "type": "ideogram4",
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": "By Use/VAEs/FLUX.2/flux2-vae.safetensors",
            },
        },
        "4": {"class_type": "LoadImage", "inputs": {"image": source}},
        "5": {"class_type": "LoadImage", "inputs": {"image": reference}},
        "6": {
            "class_type": "LoadImageMask",
            "inputs": {"image": mask, "channel": "red"},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": caption},
        },
        "8": {
            "class_type": "ReferenceMultiLatent",
            "inputs": {
                "positive": ["7", 0],
                "vae": ["3", 0],
                "images.image0": ["4", 0],
                "images.image1": ["5", 0],
                "resolution": "keep resolution",
            },
        },
        "9": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["1", 0], "conditioning": ["8", 0]},
        },
        "10": {"class_type": "GetImageSize", "inputs": {"image": ["4", 0]}},
        "11": {
            "class_type": "Ideogram4Scheduler",
            "inputs": {
                "steps": 12,
                "width": ["10", 0],
                "height": ["10", 1],
                "mu": 1.25,
                "std": 2.25,
                "alpha": 0.25,
            },
        },
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "13": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "14": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["13", 0],
                "guider": ["9", 0],
                "sampler": ["12", 0],
                "sigmas": ["11", 0],
                "latent_image": ["8", 2],
            },
        },
        "15": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["14", 0], "vae": ["3", 0]},
        },
        "16": {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": ["4", 0],
                "source": ["15", 0],
                "x": 0,
                "y": 0,
                "resize_source": True,
                "mask": ["6", 0],
            },
        },
        "72": {
            "class_type": "SaveImage",
            "inputs": {"images": ["16", 0], "filename_prefix": prefix},
        },
    }
