import json
from dataclasses import dataclass

from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker


@dataclass(frozen=True)
class Action:
    fields: tuple[tuple[str, str], ...]
    guidance: str
    output: str = "edit"


ACTIONS = {
    "Remove": Action(
        (("target", "What to remove"),),
        "Identify the target clearly. Restore the area behind it to match the surrounding scene.",
    ),
    "Replace": Action(
        (("target", "What to replace"), ("replacement", "Replace with")),
        "Specify the target and its replacement. Fit the replacement to the original position, scale, lighting, and perspective unless the request says otherwise.",
    ),
    "Add": Action(
        (("element", "What to add"), ("placement", "Where to add it")),
        "Specify the new element and its placement. Match the scene's scale, perspective, lighting, and shadows.",
    ),
    "Change": Action(
        (("target", "What to change"), ("change", "How to change it")),
        "Change only the requested attribute or element. Keep its other attributes and the rest of the scene intact unless specified.",
    ),
    "Restore": Action(
        (("damage", "What needs restoration"),),
        "Repair the specified defects and preserve identity, composition, textures, and original details.",
    ),
    "Generate": Action(
        (("scene", "What to generate"),),
        "Describe the desired finished image. Include the requested subject, setting, composition, and style. Use descriptive language suited to image generation.",
        "generation",
    ),
    "Custom edit": Action(
        (("request", "What edit do you want?"),),
        "Turn the requested edit into a clear sequence of changes and preserve the rest of the image.",
    ),
}

COMMON = (
    "You write prompts for a downstream image model. Return only the final prompt or edit "
    "instruction as plain text. Do not include a heading, explanation, alternatives, or quotation "
    "marks around the whole answer. Use the supplied details and constraints. If a reference "
    "image is attached, use it to clarify the request. Never invent details about an unseen image."
)


class LlamaCppImagePromptAction(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LlamaCppImagePromptAction",
            display_name="Image Prompt Action",
            category="text/llama.cpp",
            description="Choose an action and connect prompt and instructions to llama.cpp Chat.",
            inputs=[
                io.DynamicCombo.Input(
                    "action",
                    options=[
                        io.DynamicCombo.Option(
                            name,
                            [
                                io.String.Input(field, display_name=label, multiline=True)
                                for field, label in spec.fields
                            ],
                        )
                        for name, spec in ACTIONS.items()
                    ],
                ),
                io.String.Input(
                    "constraints",
                    display_name="Constraints",
                    optional=True,
                    multiline=True,
                    default="",
                    tooltip="Optional details to preserve or other requirements for the output.",
                ),
                io.Image.Input("image", optional=True),
                io.Mask.Input("mask", optional=True, tooltip="Connect a YOLO segmentation mask or a mask painted in ComfyUI."),
            ],
            outputs=[
                io.String.Output("prompt"),
                io.String.Output("instructions"),
                io.Image.Output("reference", display_name="Highlighted reference"),
            ],
        )

    @classmethod
    def execute(cls, action: dict, constraints: str = "", image=None, mask=None) -> io.NodeOutput:
        name = action.get("action")
        spec = ACTIONS.get(name)
        if spec is None:
            raise ValueError("Choose an image prompt action.")
        reference = image if image is not None else ExecutionBlocker("Connect a source photo to use the reference output.")
        marked = mask is not None and bool((mask > 0).any())
        if marked:
            if image is None or len(image) != 1 or len(mask) != 1 or tuple(image.shape[1:3]) != tuple(mask.shape[1:]):
                raise ValueError("Connect one source photo and one mask at matching dimensions.")
            rgb = image[..., :3]
            tint = rgb.new_tensor([1.0, 0.16, 0.42]).view(1, 1, 1, 3)
            opacity = 0.55 * mask.to(rgb).clamp(0, 1).unsqueeze(-1)
            reference = rgb.lerp(tint, opacity)
        details = {}
        for field, label in spec.fields:
            value = (action.get(field) or "").strip()
            if not value and marked and field in {"target", "placement", "damage"}:
                value = "The highlighted area of the reference image"
            if not value:
                raise ValueError(f"{name}: fill in “{label}”.")
            details[label] = value
        if marked:
            details["Selection"] = "The pink overlay identifies the target area."
        if constraints and constraints.strip():
            details["Constraints"] = constraints.strip()
        prompt = json.dumps({"Action": name, **details}, ensure_ascii=False, indent=2)
        if spec.output == "edit":
            task = (
                "Write a concise, direct edit instruction. Preserve all unrequested areas. "
                "For a removal, explicitly say what must disappear and how the empty area should look."
            )
        else:
            task = "Write a self-contained image generation prompt describing the finished scene."
        marking = (
            "The pink highlight marks the selected area. Use it to locate the edit and omit the highlight from the final instruction."
            if marked else ""
        )
        instructions = " ".join(part for part in (COMMON, task, spec.guidance, marking) if part)
        return io.NodeOutput(prompt, instructions, reference)


NODE_CLASS_MAPPINGS = {"LlamaCppImagePromptAction": LlamaCppImagePromptAction}
