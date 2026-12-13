import base64
import hashlib
import io
import json
import math
import secrets
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image
from comfy_execution.graph import ExecutionBlocker
from server import PromptServer

ACTION = "Character action and placement"
CHARACTER_ROLES = {"Face and head features", "Hair", "Clothing and accessories", "Pose and body position", ACTION}
SCENE_ROLES = {"Background and setting", "Composition and framing"}
CHARACTERS = {f"Character {i}" for i in range(1, 11)}
GLOBAL = {"Lighting and color", "Background and setting", "Composition and framing", "Visual style"}
reviews = OrderedDict()
lock = Lock()


def character_roles(selection, settings, confirmed_boxes=None, role_data=None):
    names = selection["files"]
    roles = {n: list(filter(None, (settings.get("roles", {}).get(n) or "").splitlines())) for n in names}
    counts = {}
    for values in roles.values():
        for role in set(values):
            counts[role] = counts.get(role, 0) + 1
    def group(name):
        values = set(roles[name])
        if values & SCENE_ROLES and values & CHARACTER_ROLES:
            raise ValueError(f"{name}: choose character roles or scene roles.")
        return 2 if values & SCENE_ROLES else 0 if values & CHARACTER_ROLES else 1

    result = {}
    assigned = set()
    for name in sorted(names, key=group):
        values = roles[name]
        category = group(name)
        owner = ""
        if category == 0:
            legacy = {settings.get("characters", {}).get(name, {}).get(r) for r in values if r in CHARACTER_ROLES}
            legacy.discard(None)
            legacy.discard("")
            fallback = next(iter(legacy)) if len(legacy) == 1 else ""
            owner = settings.get("owners", {}).get(name, fallback)
            if owner not in CHARACTERS:
                raise ValueError(f"{name}: choose a predefined character.")
            if owner in assigned:
                raise ValueError(f"{name}: {owner} already has a reference image. Choose another character.")
            assigned.add(owner)
        lines = []
        for role in values:
            who = settings.get("characters", {}).get(name, {}).get(role, "").strip()
            if owner and role not in GLOBAL:
                lines.append(f"{role} for {owner}")
            else:
                lines.append(f"{role} for {who}" if who and category == 1 and role not in GLOBAL and counts[role] > 1 else role)
        placement = settings.get("placements", {}).get(name, {})
        active = category == 2 or any(is_action(r) for r in values)
        if active and placement.get("crop") == selection.get("crops", {}).get(name):
            boxes = placement.get("boxes", [])
            if boxes:
                lines.append("Character boxes on this crop: normalized coordinates 0–1000, origin top left, [left, top, right, bottom]. Layer 1 is frontmost. At intersections a lower layer number occludes a higher number.")
                for layer, box in enumerate(boxes, 1):
                    if category == 2 and box["character"] not in assigned:
                        raise ValueError(f"{name}: position only previously assigned characters.")
                    if category == 0 and box["character"] != owner:
                        raise ValueError(f"{name}: apply its action boxes to {owner}.")
                    rect = box["rect"]
                    if len(rect) != 4 or not all(isinstance(v, (int,float)) and math.isfinite(v) and 0 <= v <= 1 for v in rect) or rect[0]>=rect[2] or rect[1]>=rect[3]:
                        raise ValueError(f"Invalid placement box in {name}.")
                    if confirmed_boxes is not None:
                        confirmed_boxes.setdefault(name, []).append(rect)
                    lines.append(f"Layer {layer}: {box['character']}, box {[round(v*1000) for v in rect]}. Action: {box.get('action') or 'describe the visible action'}.")
                lines.append("Describe each identified character's position, action, and occlusion using these boxes.")
        if role_data is not None:
            role_data.append(dict(owner=owner, roles=values, boxes=placement.get("boxes", []) if active and placement.get("crop")==selection.get("crops", {}).get(name) else []))
        result[name] = "\n".join(lines)
    return result


def is_action(role):
    import re
    return bool(re.search(r"\b(action|actions|pose|gesture|activity|interaction|movement|placement|doing)\b", role, re.I))


def fingerprint(prompt, node_id):
    nodes = {}
    def visit(key):
        if key in nodes:
            return
        n = prompt[key]
        nodes[key] = [n["class_type"], n["inputs"]]
        for link in n["inputs"].values():
            if isinstance(link, list) and len(link)==2 and str(link[0]) in prompt:
                visit(str(link[0]))
    visit(str(node_id))
    instructions = {k:n["inputs"].get("instruction") for k,n in prompt.items() if n["class_type"]=="SeedreamApplyCaptionedReferences"}
    return hashlib.sha256(json.dumps([nodes,instructions], sort_keys=True).encode()).hexdigest()


def digest(image):
    pixels = image.detach().cpu().contiguous().numpy()
    h = hashlib.sha256(str(pixels.shape).encode())
    h.update(memoryview(pixels).cast("B"))
    return h.hexdigest()


def preview(image):
    pil = Image.fromarray(np.rint(image[0].cpu().numpy()*255).clip(0,255).astype(np.uint8))
    pil.thumbnail((480,480))
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class CaptionReview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",), "captions":("STRING",{"forceInput":True}), "plan":("SEEDREAM_REFERENCE_PLAN",)},
                "hidden":{"prompt":"PROMPT","unique_id":"UNIQUE_ID"}}
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True,)
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("reviewed_captions",)
    OUTPUT_NODE = True
    FUNCTION = "review"
    CATEGORY = "Seedream"

    def review(self, images, captions, plan, prompt, unique_id):
        from . import ApplyCaptionedReferences
        records,sources,_ = plan[0]
        if len(images)!=len(records) or len(captions)!=len(images):
            raise ValueError("Missing reference image or caption.")
        graph=prompt[0]
        rows=[{"name":Path(path).name,"caption":text,"role":role,"image":preview(image)} for (path,role),text,image in zip(records,captions,images)]
        if any(n["class_type"]=="SeedreamConsolidate" for n in graph.values()):
            return {"ui":{"review":[{"rows":rows,"prompts":[],"consolidated":True}]},"result":(captions,)}
        instruction=next((n["inputs"]["instruction"] for n in graph.values() if n["class_type"]=="SeedreamApplyCaptionedReferences"),"Generate a photograph using the assigned references.")
        if not isinstance(instruction,str):
            raise ValueError("Set the generation instruction directly on Apply roles and Llama descriptions to review the final prompt.")
        prompts=[ApplyCaptionedReferences().prepare(images,captions,plan,[i],[instruction])[0] for i in range(len(sources))]
        token=secrets.token_urlsafe(28)
        with lock:
            reviews[token]=(fingerprint(graph,unique_id[0]),[digest(im) for im in images],list(captions))
            while len(reviews)>64: reviews.popitem(last=False)
        return {"ui":{"review":[{"token":token,"rows":rows,"prompts":prompts}]},"result":([ExecutionBlocker(None)],)}


class ReviewedCaptions:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"ticket":("STRING",)}}
    INPUT_IS_LIST=True
    OUTPUT_IS_LIST=(True,)
    RETURN_TYPES=("STRING",)
    FUNCTION="approved"
    CATEGORY="Seedream"

    def approved(self, images, ticket):
        with lock: saved=reviews.get(ticket[0])
        if not saved or saved[1]!=[digest(im) for im in images]:
            raise ValueError("The reviewed images changed or the review expired. Review the captions again.")
        return (saved[2],)


def route_review(request):
    graph=request.get("prompt",{})
    keys=[k for k,n in graph.items() if n.get("class_type")=="SeedreamConsolidate"]
    if keys:
        from .consolidation import route
        return route(request,keys)
    ids=[k for k,n in graph.items() if n.get("class_type")=="SeedreamCaptionReview"]
    if not ids:return request
    approved=request.get("seedream_approved_review") or {}
    key=approved.get("node")
    if len(ids)==1 and key==ids[0]:
        token=approved.get("ticket","")
        with lock: saved=reviews.get(token)
        if saved and saved[0]==fingerprint(graph,key):
            graph[key]={"class_type":"SeedreamReviewedCaptions","inputs":{"images":graph[key]["inputs"]["images"],"ticket":token}}
            request["partial_execution_targets"]=[k for k,n in graph.items() if n["class_type"]=="PreviewAny" and any(isinstance(v,list) and graph.get(v[0],{}).get("class_type")=="easy forLoopEnd" for v in n["inputs"].values())]
            return request
    request["partial_execution_targets"]=ids
    return request


PromptServer.instance.add_on_prompt_handler(route_review)
