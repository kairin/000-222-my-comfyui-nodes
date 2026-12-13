from .studies_models import DEFAULT_MODEL, describe_with_model


class StudiesCaption:
    CATEGORY = "Seedream"
    FUNCTION = "describe"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("description",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "selection": ("SEEDREAM_SELECTION",),
            "reference": ("INT", {"default": 1, "min": 1, "max": 10}),
            "prompt": ("STRING", {"multiline": True}),
            "instructions": ("STRING", {"multiline": True}),
            "max_tokens": ("INT", {"default": 256, "min": 32, "max": 2048}),
        }, "optional": {"model": ("STUDIES_MODEL",)}}

    def describe(self, image, selection, reference, prompt, instructions, max_tokens, model=DEFAULT_MODEL):
        idx = reference - 1
        if idx >= len(selection["files"]) or image is None:
            return {"ui": {"review": []}, "result": ("",)}
        name = selection["files"][idx]
        notes = selection.get("photoNotes", {}).get(name, {})
        extra = notes.get("prompt", "")
        guidance = notes.get("instructions", "")
        def combine(base, addition):
            return "\n\n".join(s.strip() for s in (base, addition) if s.strip())
        text = describe_with_model(model, combine(prompt, extra), combine(instructions, guidance), max_tokens, image)
        review = dict(folder=selection["folder"], name=name, crop=selection.get("crops", {}).get(name),
                      prompt=extra, instructions=guidance, text=text)
        return {"ui": {"review": [review]}, "result": (text,)}
