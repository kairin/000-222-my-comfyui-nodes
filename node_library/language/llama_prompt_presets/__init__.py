from aiohttp import web
from server import PromptServer

PRESETS = {
    "Illustrious tags": {
        "prompt": "Describe this image as concise, comma-separated tags suitable for an Illustrious LoRA dataset.",
        "instructions": "Describe only visible details. Use familiar Danbooru-style tags when appropriate. Include subject count, pose, camera angle, clothing or undress, accessories and setting. Be specific without guessing. Return only the tags.",
    },
    "Character LoRA captions": {
        "prompt": "Caption this image for a character LoRA dataset.",
        "instructions": "Describe visible details that vary between images, including pose, framing, clothing or undress, accessories, lighting and background. Avoid speculative identity or backstory. Return only a concise caption.",
    },
    "Detailed image description": {
        "prompt": "Describe this image accurately and in detail.",
        "instructions": "Describe what is visible, including subject, pose, clothing or undress, composition, lighting and setting. Be direct and factual. Do not invent hidden details or add commentary.",
    },
    "Concise image description": {
        "prompt": "Describe this image in one concise paragraph.",
        "instructions": "Describe only visible content. Focus on the subject, pose, clothing, composition and setting. Return only the description.",
    },
    "Prompt enhancement": {
        "prompt": "Expand the provided idea into an image-generation prompt.",
        "instructions": "Preserve the user's subject, identity, pose, composition, setting and requested details. Improve clarity and useful visual detail without inventing a different scene. Return only the finished prompt.",
    },
    "Illustrious prompt enhancement": {
        "prompt": "Rewrite the provided idea as a concise Illustrious image-generation prompt.",
        "instructions": "Preserve the user's intent. Use concise comma-separated visual tags and familiar Danbooru-style wording where appropriate. Do not invent subjects, actions or objects. Return only the prompt.",
    },
}


@PromptServer.instance.routes.get('/llama-prompt-presets')
async def prompt_presets(request):
    return web.json_response(PRESETS)


class AnyType(str):
    def __ne__(self, other):
        return False


ANY = AnyType("*")


class LlamaPromptPresets:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"preset": (list(PRESETS),)},
                "optional": {"input": (ANY, {"forceInput": True})}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "instructions")
    FUNCTION = "select"
    CATEGORY = "text/llama.cpp"

    def select(self, preset, input=None):
        selected = PRESETS[preset]
        prompt = selected["prompt"]
        if input is not None:
            if hasattr(input, "shape") and len(input.shape) in (3, 4):
                raise ValueError("Connect images directly to the llama.cpp Chat image input, not the preset input.")
            prompt += "\n\nInput:\n" + str(input)
        return {"ui": {"text": [prompt, selected["instructions"]]},
                "result": (prompt, selected["instructions"])}


NODE_CLASS_MAPPINGS = {"LlamaPromptPresets": LlamaPromptPresets}
NODE_DISPLAY_NAME_MAPPINGS = {"LlamaPromptPresets": "llama.cpp Prompt and Instructions Presets"}
WEB_DIRECTORY = "./web"
