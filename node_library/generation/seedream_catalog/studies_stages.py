from comfy_execution.graph_utils import ExecutionBlocker


class StudiesStageControls:
    CATEGORY = "Seedream"
    FUNCTION = "hold"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("manual_send",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"draft": ("STRING", {"forceInput": True})}}

    def hold(self, draft):
        # Only the explicit Send action supplies the reviewed text to the generator.
        return (ExecutionBlocker(None),)
