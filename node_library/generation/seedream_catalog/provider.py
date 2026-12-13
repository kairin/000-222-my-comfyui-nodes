"""Choose one Seedream provider and lazily request only its image."""

import torch


class SeedreamProviderChoice:
    CATEGORY = "Seedream"
    FUNCTION = "choose"
    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("Comfy balance",)
    DESCRIPTION = "Choose the provider for every enabled Seedream flow in this workflow."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"use_comfy_balance": (
            "BOOLEAN", {"default": True, "label_on": "Comfy balance", "label_off": "BytePlus"}
        )}}

    def choose(self, use_comfy_balance):
        return (use_comfy_balance,)


class SeedreamProviderImage:
    CATEGORY = "Seedream"
    FUNCTION = "select"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    DESCRIPTION = "Only requests the selected provider. A missing or failed selected provider never switches to the other."
    preserve_alpha = False

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"use_comfy_balance": ("BOOLEAN", {"forceInput": True})},
            "optional": {
                "bypass_image": ("IMAGE", {"lazy": True, "tooltip": "Preserves image passthrough when this node is bypassed."}),
                "comfy_balance": ("IMAGE", {"lazy": True}),
                "byteplus": ("IMAGE", {"lazy": True}),
            },
        }

    def check_lazy_status(self, use_comfy_balance, **inputs):
        selected = "comfy_balance" if use_comfy_balance else "byteplus"
        if selected not in inputs:
            raise ValueError(f"The selected Seedream provider is disconnected: {selected}.")
        return [selected] if inputs[selected] is None else []

    def select(self, use_comfy_balance, comfy_balance=None, byteplus=None, bypass_image=None):
        image = comfy_balance if use_comfy_balance else byteplus
        if image is None:
            raise ValueError("The selected Seedream provider returned no image.")
        if self.preserve_alpha:
            if image.shape[-1] == 3:
                image = torch.cat((image, torch.ones_like(image[..., :1])), dim=-1)
        else:
            image = image[..., :3].contiguous()
        return (image,)


class SeedreamProviderImageRGBA(SeedreamProviderImage):
    preserve_alpha = True


NODE_CLASS_MAPPINGS = {
    "SeedreamProviderChoice": SeedreamProviderChoice,
    "SeedreamProviderImage": SeedreamProviderImage,
    "SeedreamProviderImageRGBA": SeedreamProviderImageRGBA,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SeedreamProviderChoice": "Seedream Provider",
    "SeedreamProviderImage": "Seedream Provider Output",
    "SeedreamProviderImageRGBA": "Seedream Provider Output (RGBA)",
}
