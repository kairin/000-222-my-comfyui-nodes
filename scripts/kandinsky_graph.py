"""Compose the native Kandinsky ImageSR 2.0 stage in a ComfyUI API prompt."""


def add_upscale(
    prompt: dict[str, dict],
    image: list[str | int],
    *,
    model_name: str,
    vae_name: str,
    scale: int = 2,
    creativity: int = 2,
) -> list[str | int]:
    """Append the loaders and upscaler, then return the output IMAGE link.

    Model names are runtime aliases as listed by ComfyUI. The caller supplies
    the upstream IMAGE and decides whether to preview, save, or route the output.
    """
    if (
        len(image) != 2
        or not isinstance(image[0], str)
        or image[0] not in prompt
        or not isinstance(image[1], int)
        or isinstance(image[1], bool)
        or image[1] < 0
    ):
        raise ValueError("image must link to an existing node output")
    if any(
        not isinstance(name, str) or not name.strip() for name in (model_name, vae_name)
    ):
        raise ValueError("model_name and vae_name must be non-empty runtime aliases")
    if not isinstance(scale, int) or isinstance(scale, bool) or scale not in (1, 2, 4):
        raise ValueError("scale must be 1, 2, or 4")
    if (
        not isinstance(creativity, int)
        or isinstance(creativity, bool)
        or not 0 <= creativity <= 8
    ):
        raise ValueError("creativity must be an integer from 0 to 8")

    first = max(
        (int(key) for key in prompt if key.isascii() and key.isdecimal()), default=0
    )
    model, vae, upscale = (str(first + offset) for offset in (1, 2, 3))
    prompt.update(
        {
            model: {
                "class_type": "KandinskyImageSR2Loader",
                "inputs": {
                    "model_name": model_name,
                    "compute_dtype": "auto",
                    "fast_gelu_fusion": False,
                    "exact_mode": False,
                },
            },
            vae: {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
            upscale: {
                "class_type": "KandinskyImageSR2Upscale",
                "inputs": {
                    "model": [model, 0],
                    "vae": [vae, 0],
                    "image": list(image),
                    "upscale_factor": str(scale),
                    "creativity": creativity,
                    "overlap": 0.25,
                    "tile_batch_size": 1,
                    "one_step_t_override": "auto",
                    "vae_decode_mode": "fast_pixel_blend",
                },
            },
        }
    )
    return [upscale, 0]
