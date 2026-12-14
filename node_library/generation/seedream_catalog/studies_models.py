from nodes import NODE_CLASS_MAPPINGS

DEFAULT_MODEL = "krea-qwen27b"
INHERIT = "Use dashboard default"
LOCATIONS = tuple(f"reference_{i}" for i in range(1, 11)) + ("final_prompt",)


class StudiesModels:
    CATEGORY = "Seedream"
    FUNCTION = "select"
    RETURN_TYPES = ("STUDIES_MODEL",) * len(LOCATIONS)
    RETURN_NAMES = LOCATIONS

    @classmethod
    def INPUT_TYPES(cls):
        schema = NODE_CLASS_MAPPINGS["LlamaCppChat"].define_schema()
        models = list(next(field for field in schema.inputs if field.id == "model").options)
        required = {"default_model": (models, {"default": DEFAULT_MODEL})}
        for location in LOCATIONS:
            required[location] = ([INHERIT, *models], {"default": INHERIT})
        return {"required": required}

    def select(self, default_model, **overrides):
        return tuple(default_model if overrides[key] == INHERIT else overrides[key] for key in LOCATIONS)


def describe_with_model(model, prompt, instructions, max_tokens, image=None):
    if model == DEFAULT_MODEL:
        return NODE_CLASS_MAPPINGS["KreaLocalPrompt"]().rewrite(prompt, instructions, max_tokens, image)[0]
    response = NODE_CLASS_MAPPINGS["LlamaCppChat"].execute(
        model=model, prompt=prompt, instructions=instructions, max_tokens=max_tokens,
        temperature=0.4, image=image, max_continuations=0,
    ).result[0]
    if not response.strip():
        raise ValueError(f"{model} returned an empty response.")
    return response


class StudiesRefiner:
    CATEGORY = "Seedream"
    FUNCTION = "refine"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)

    @classmethod
    def INPUT_TYPES(cls):
        inputs = NODE_CLASS_MAPPINGS["KreaLocalPrompt"].INPUT_TYPES()
        return {**inputs, "optional": {"image": inputs["optional"]["image"], "model": ("STUDIES_MODEL",)}}

    def refine(self, prompt, instructions, max_tokens, image=None, model=DEFAULT_MODEL):
        return (describe_with_model(model, prompt, instructions, max_tokens, image),)
