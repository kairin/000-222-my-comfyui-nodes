"""Keep saved graphs using the old GGUF CLIP loader name loadable."""

import nodes


class CLIPLoaderGGUFDynamicVRAM:
    @classmethod
    def INPUT_TYPES(cls):
        return nodes.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"].INPUT_TYPES()

    RETURN_TYPES = ("CLIP", "STRING")
    RETURN_NAMES = ("CLIP", "model_name")
    FUNCTION = "load_clip"
    CATEGORY = "loaders"

    def load_clip(self, clip_name, type):
        loader_name = "CLIPLoaderGGUF" if clip_name.lower().endswith(".gguf") else "CLIPLoader"
        loader = nodes.NODE_CLASS_MAPPINGS[loader_name]()
        clip, = loader.load_clip(clip_name=clip_name, type=type)
        return clip, clip_name


NODE_CLASS_MAPPINGS = {"CLIPLoaderGGUFDynamicVRAM": CLIPLoaderGGUFDynamicVRAM}
NODE_DISPLAY_NAME_MAPPINGS = {"CLIPLoaderGGUFDynamicVRAM": "CLIP Loader (Legacy GGUF)"}
