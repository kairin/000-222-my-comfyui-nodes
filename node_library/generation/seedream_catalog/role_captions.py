from pathlib import Path

from aiohttp import web
from server import PromptServer
from comfy_api.latest import io
from nodes import NODE_CLASS_MAPPINGS
from .character_review import character_roles, is_action

SLOTS = tuple(f"photo_{i}" for i in range(1, 11))
ROLE_GUIDES = {
    "Hair": "color, hairline, length, texture and styling",
    "Face and head features": "distinctive face shape, features, expression and facial hair",
    "Clothing and accessories": "visible garments, colors, fit, jewelry, eyewear and footwear",
    "Pose and body position": "stance, facing, bent limbs, weight and hand positions",
    "Character action and placement": "gesture, contact, movement and relative position",
    "Lighting and color": "light direction, softness, contrast and dominant colors",
    "Background and setting": "location, surfaces and major objects",
    "Composition and framing": "camera angle, shot size, spacing and subject scale",
    "Visual style": "photographic treatment, grain, focus and tonal rendering",
}


def directions(spec, focus, extra_prompt, extra_instructions):
    from .consolidation import location
    roles = spec["roles"] or ["Base photograph"]
    prompt = []
    if extra_prompt.strip():
        prompt.append(extra_prompt.strip())
    owner = spec["owner"]
    boxes = spec["boxes"]
    if owner:
        where = ", ".join(dict.fromkeys(location(b["rect"]) for b in boxes if b["character"]==owner))
        prompt.append(f"Subject: {owner}" + (f" ({where})." if where else "."))
    for role in roles:
        task = ROLE_GUIDES.get(role, "main subject, activity and setting" if role=="Base photograph" else "visible evidence for this feature")
        assignment = next((line[len(role)+5:] for line in focus.splitlines() if line.startswith(role+" for ")), "")
        prompt.append(f"{role}: {task}" + (f" for {assignment}" if assignment and assignment!=owner else ""))
    rules = ["One line per label: 'label: facts'. Use 4–10 words per label; prioritize distinguishing details. No introduction, commentary or description of diagrams. Use 'not visible' if needed."]
    if boxes:
        rules.append("Describe the photo on the left." + (" Use the right-hand skeleton only to read posture." if any(is_action(r) for r in roles) else ""))
        for b in boxes:
            # Scene geometry and requested actions already come directly from the approved boxes.
            if any(is_action(r) for r in roles) and (not owner or b.get("action")):
                prompt.append(f"{b['character']} {location(b['rect'])}" + (f"; requested action: {b['action']}" if b.get("action") else ""))
    if extra_instructions.strip():
        rules.append(extra_instructions.strip())
    return "\n".join(prompt), "\n".join(rules)


@PromptServer.instance.routes.post("/seedream-catalog/caption-directions")
async def preview_directions(request):
    try:
        data = await request.json()
        selection, settings, extras = data["selection"], data["settings"], data["extras"]
        if not isinstance(selection["files"], list) or not 1 <= len(selection["files"]) <= 10:
            raise ValueError("Select one to ten reference photos.")
        if settings.get("folder") != selection.get("folder"):
            settings = {}
        specs = []
        records = character_roles(selection, settings, role_data=specs)
        rows = []
        for i, ((name, focus), spec) in enumerate(zip(records.items(), specs, strict=True)):
            prompt, instructions = directions(spec, focus, *extras[i])
            rows.append(dict(name=Path(name).name, roles=spec["roles"], prompt=prompt, instructions=instructions))
        return web.json_response({"rows":rows})
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        return web.json_response({"error":str(error)},status=400)


class CaptionSlots:
    CATEGORY = "Seedream"
    FUNCTION = "split"
    INPUT_IS_LIST = True
    RETURN_TYPES = ("SEEDREAM_CAPTION_SLOT",)*10
    RETURN_NAMES = SLOTS

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"plan":("SEEDREAM_REFERENCE_PLAN",),"roles":("SEEDREAM_ROLE_DATA",)}}

    def split(self, images, plan, roles):
        records = plan[0][0]
        slots = [(i, Path(path).name, image, spec, focus)
                 for i, ((path,focus),image,spec) in enumerate(zip(records,images,roles[0],strict=True))]
        if not 1 <= len(slots) <= 10:
            raise ValueError("Confirm one to ten photos before captioning.")
        return tuple(slots + [None]*(10-len(slots)))


class RoleChat(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        model = next(f for f in NODE_CLASS_MAPPINGS["LlamaCppChat"].define_schema().inputs if f.id=="model")
        return io.Schema(node_id="SeedreamRoleChat",display_name="Role-aware llama.cpp caption",category="Seedream",
            inputs=[io.Custom("SEEDREAM_CAPTION_SLOT").Input("photo"),model,
                    io.String.Input("extra_prompt",multiline=True,default=""),
                    io.String.Input("extra_instructions",multiline=True,default=""),
                    io.Int.Input("max_tokens",default=512,min=1,max=8192),
                    io.Float.Input("temperature",default=0.4,min=0,max=2,step=0.05)],
            outputs=[io.Custom("SEEDREAM_CAPTION_RESULT").Output("caption")])

    @classmethod
    def execute(cls,photo,model,extra_prompt,extra_instructions,max_tokens,temperature):
        if photo is None:
            return io.NodeOutput(None,ui={"caption_info":["Unused slot"]})
        i,name,image,spec,focus=photo
        prompt,instructions=directions(spec,focus,extra_prompt,extra_instructions)
        result=NODE_CLASS_MAPPINGS["LlamaCppChat"].execute(model=model,image=image,prompt=prompt,
                instructions=instructions,max_tokens=max_tokens,temperature=temperature).result[0]
        info=f"{name}\n\nPrompt\n{prompt}\n\nInstructions\n{instructions}\n\nCaption\n{result}"
        return io.NodeOutput((i,model,result),ui={"caption_info":[info]})


class CollectCaptions:
    CATEGORY = "Seedream"
    FUNCTION = "collect"
    RETURN_TYPES = ("STRING","STRING")
    RETURN_NAMES = ("captions","caption_models")
    OUTPUT_IS_LIST = (True, True)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{name:("SEEDREAM_CAPTION_RESULT",) for name in SLOTS}}

    def collect(self,**inputs):
        captions,models=[],[]
        for name in SLOTS:
            item=inputs[name]
            if item is None: continue
            i,model,caption=item
            if i!=len(captions) or not caption.strip():
                raise ValueError("Each selected photo needs its own caption in reference order.")
            captions.append(caption);models.append(model)
        return captions,models
