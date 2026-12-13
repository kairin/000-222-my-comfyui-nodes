import hashlib
import json
import os
import re
import secrets
from collections import OrderedDict, defaultdict
from pathlib import Path

from comfy_execution.graph import ExecutionBlocker
from nodes import NODE_CLASS_MAPPINGS
from .character_review import digest, fingerprint, lock, preview, is_action

from .compact_context import compact_facts, layout_facts, apply_layouts

tickets = OrderedDict()
PACKET = "SEEDREAM_FINAL_REQUESTS"


def shorten(model, caption, spec):
    roles = spec["roles"]
    wants_pose = spec["owner"] and any(is_action(r) for r in roles)
    directive = (
        'Return JSON with string fields "details" and "pose". In details give at most 25 words '
        'of photographic detail strictly within the assigned roles. Exclude all human actions, '
        'poses, stances, and character placement from details. For a scene use only setting or '
        'camera information. If the only role is pose, leave details empty. In pose give at most '
        '12 words about the assigned character posture only if requested. Empty fields are fine. '
        'Use ordinary photographic language. Omit box coordinates, layer numbers, and references to '
        'panels, skeletons, diagrams or renderings. Describe bent limbs, weight and facing direction '
        'when visible in the caption. Do not invent missing information.'
    )
    data = dict(roles=roles or ["base photograph"], requested_pose=bool(wants_pose),
                character=spec["owner"], caption=caption)
    answer = NODE_CLASS_MAPPINGS["LlamaCppChat"].execute(
        model=model, prompt=json.dumps(data), instructions=directive, max_tokens=220,
        temperature=0, max_continuations=0).result[0]
    try:
        parsed, _ = json.JSONDecoder().raw_decode(answer[answer.index("{"):])
        details, pose = parsed["details"], parsed["pose"]
        if not isinstance(details, str) or not isinstance(pose, str):
            raise ValueError()
    except (KeyError, ValueError, TypeError):
        # Preserve the explicit visual reference if a model cannot emit usable JSON.
        details, pose = "", ""
    if roles and all(is_action(r) for r in roles):
        details = ""
    # An incidental stance must not leak back into the non-pose description.
    details = " ".join(s.strip() for s in re.split(r"[.;\n]+", details) if not stance(s))
    return photographic_text(details), photographic_text(pose) if wants_pose else ""


def photographic_text(text):
    technical = r"\b(?:panels?|skeletons?|bounding box(?:es)?|coordinates?|pose guide|wireframe|layer \d+)\b|[\[(]\s*[\d.]+\s*,\s*[\d.]+"
    return " ".join(part.strip() for part in re.split(r"[;\n]|(?<=[.!?])\s+", text)
                    if part.strip() and not re.search(technical, part, re.I))


def location(rect):
    left, top, right, bottom = rect
    x, y = (left+right)/2, (top+bottom)/2
    horizontal = "left" if x < 0.37 else "right" if x > 0.63 else "center"
    vertical = "upper" if y < 0.34 else "lower" if y > 0.66 else ""
    if vertical:
        return f"in the {vertical} {horizontal} of the frame"
    return "near the center of the frame" if horizontal=="center" else f"on the {horizontal} side of the frame"


def overlaps(first, second):
    a,b,c,d = first
    e,f,g,h = second
    return min(c,g)>max(a,e) and min(d,h)>max(b,f)



def stance(text):
    groups = (("squat", r"squat|crouch"), ("stand", r"\bstand|\bupright"),
              ("sit", r"\bsit(?:s|ting)?\b|seated"), ("kneel", r"kneel|kneeling"),
              ("lie", r"lying|reclin|prone|supine"))
    return {key for key, pattern in groups if re.search(pattern, text, re.I)}


def request_for(order, rows, instruction, model, compact=False):
    lines = [instruction]
    choices = defaultdict(list)
    layouts = []
    for num, idx in enumerate(order, 1):
        row = rows[idx]
        spec = row["spec"]
        roles = spec["roles"]
        who = spec["owner"]
        pose_role = who and any(is_action(r) for r in roles)
        # The authoritative pose instruction is emitted only after resolving its alternatives.
        nonpose = [r for r in roles if not (pose_role and is_action(r))]
        use = ", ".join(nonpose) or ("character reference" if pose_role else "base photograph and composition")
        lines.append(f"Image {num} — {use}" + (f" for {who}" if who else "") +
                     (f". {row['details']}" if row["details"] else "."))
        if compact:
            lines[-1] = f"Image {num}" + (f" ({who})" if who else "") + ": " + (row["details"] or use)
            if spec["boxes"] and not who:
                layouts.append((num,layout_facts(spec["boxes"],location,overlaps)))
        explicit = defaultdict(list)
        for layer, b in enumerate(spec["boxes"]):
            person = b["character"]
            where = location(b["rect"])
            if compact:
                if who and len(spec["boxes"]) and f"subject {where}" not in lines[-1]:
                    lines[-1] += f" (subject {where})"
            elif who:
                lines.append(f"In reference photo {num}, the person {where} supplies {person}’s assigned features.")
            else:
                lines.append(f"Place {person} {where}.")
                for front in spec["boxes"][:layer]:
                    if front["character"] != person and overlaps(front["rect"], b["rect"]):
                        lines.append(f"{front['character']} is in front of {person} where they overlap.")
            if b.get("action","").strip():
                explicit[person].append(b["action"].strip())
        if pose_role and not explicit.get(who):
            choices[who].append(dict(image=num, text=row["pose"]))
        for person, actions in explicit.items():
            for action in dict.fromkeys(actions):
                choices[person].append(dict(image=num, text=action))
    conflicts = []
    apply_layouts(layouts,lines,conflicts)
    for person, opts in choices.items():
        if any(not o["text"] for o in opts):
            conflicts.append(dict(character=person, options=[o for o in opts if o["text"]]))
            continue
        if len(opts)>1 and len({o["text"].casefold() for o in opts})>1:
            poses = [stance(o["text"]) for o in opts]
            if any(a and b and a.isdisjoint(b) for i,a in enumerate(poses) for b in poses[i+1:]):
                compatible = False
            else:
                question = "Can ALL these actions or poses apply to one person simultaneously in a single still photograph? Reply only YES or NO. Treat an unspecified depicted pose as unknown."
                answer = NODE_CLASS_MAPPINGS["LlamaCppChat"].execute(model=model, prompt=json.dumps([o["text"] for o in opts]),
                    instructions=question, max_tokens=8, temperature=0, max_continuations=0).result[0]
                compatible = bool(re.fullmatch(r"yes[.!]?", answer.strip(), re.I))
            if not compatible:
                conflicts.append(dict(character=person, options=opts))
                continue
        for o in opts:
            lines.append(f"{person} pose/action (Image {o['image']}): {o['text']}.")
    return dict(order=order, base="\n".join(lines), conflicts=conflicts)


class Consolidate:
    CATEGORY = "Seedream"
    FUNCTION = "build"
    OUTPUT_NODE = True
    INPUT_IS_LIST = True
    RETURN_TYPES = (PACKET,)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"captions":("STRING",{"forceInput":True}),
                "plan":("SEEDREAM_REFERENCE_PLAN",),"roles":("SEEDREAM_ROLE_DATA",),
                "instruction":("STRING",{"multiline":True})},"optional":{"caption_models":("STRING",{"forceInput":True})},"hidden":{"prompt":"PROMPT","unique_id":"UNIQUE_ID"}}

    def build(self, images, captions, plan, roles, instruction, prompt, unique_id, caption_models=None):
        graph, key = prompt[0], str(unique_id[0])
        review = graph[str(graph[key]["inputs"]["captions"][0])]
        llama = graph[str(review["inputs"]["captions"][0])]
        models = caption_models if caption_models is not None else [llama["inputs"]["model"]]*len(captions)
        records, sources, separate = plan[0]
        rows = []
        for (path,role), im, caption, spec, model in zip(records, images, captions, roles[0], models, strict=True):
            details, pose = (compact_facts if caption_models is not None else shorten)(model, caption, spec)
            rows.append(dict(name=Path(path).name, image=preview(im), caption=caption, role=role,
                             spec=spec, details=details, pose=pose))
        outputs, prefixes = [], []
        for first in sources:
            order = [first]+[i for i,(_,role) in enumerate(records) if i!=first and (not separate or role)]
            outputs.append(request_for(order, rows, instruction[0], models[first], compact=caption_models is not None))
            path = Path(records[first][0])
            stem = re.sub(r"[^\w.-]+","_",path.stem)[:70]
            prefixes.append(f"Seedream/Folder Catalog/{stem}-{hashlib.sha256(os.fsencode(path)).hexdigest()[:10]}")
        token = secrets.token_urlsafe(28)
        with lock:
            tickets[token] = (fingerprint(graph,key),[digest(i) for i in images],outputs,prefixes)
            while len(tickets)>64: tickets.popitem(last=False)
        return {"ui":{"draft":[dict(ticket=token,rows=rows,outputs=outputs,instruction=instruction[0])]},
                "result":(ExecutionBlocker(None),)}


class Approved:
    CATEGORY = "Seedream"
    FUNCTION = "read"
    INPUT_IS_LIST = True
    RETURN_TYPES = (PACKET,)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"ticket":("STRING",),"edits":("STRING",)}}

    def read(self, images, ticket, edits):
        with lock: saved = tickets.get(ticket[0])
        if not saved or [digest(i) for i in images]!=saved[1]:
            raise ValueError("References changed or the review expired. Preview again.")
        return (approved_requests(saved,json.loads(edits[0])),)


def approved_requests(saved, edits):
    requests = []
    for draft, edit, prefix in zip(saved[2], edits, saved[3], strict=True):
        text = edit["prompt"]
        if not isinstance(text,str) or not text.strip():
            raise ValueError("Enter a final prompt for each output.")
        for conflict, choice in zip(draft["conflicts"],edit["choices"],strict=True):
            if not isinstance(choice,str) or not choice.strip():
                raise ValueError("Resolve each pose conflict first.")
        requests.append((text,draft["order"],prefix))
    return requests


class FinalRequest:
    from . import ApplyCaptionedReferences as _original
    CATEGORY = "Seedream"
    FUNCTION = "send"
    INPUT_IS_LIST = True
    RETURN_TYPES = _original.RETURN_TYPES
    RETURN_NAMES = _original.RETURN_NAMES
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"requests":(PACKET,),"index":("INT",{"forceInput":True})}}

    def send(self, images, requests, index):
        text,order,prefix=requests[0][index[0]]
        return (text,*(images[i] for i in order),*([None]*(10-len(order))),prefix)


def route(request, keys):
    graph=request["prompt"]
    request["partial_execution_targets"]=keys
    for node_id in keys:
        inputs = graph[node_id]["inputs"]
        role_link = inputs.get("roles")
        if not isinstance(role_link, list) or graph.get(str(role_link[0]), {}).get("class_type")!="SeedreamThumbnailRoles":
            continue
        photo_link = [role_link[0], 0]
        for node in graph.values():
            ports = node["inputs"]
            if node is graph[node_id] or (node["class_type"]=="SeedreamFinalRequest" and ports.get("requests")==[node_id,0]):
                ports["images"] = photo_link
    approval=request.get("seedream_final_approval") or {}
    key=approval.get("node")
    if keys!=[key]: return request
    with lock: saved=tickets.get(approval.get("ticket",""))
    if not saved or saved[0]!=fingerprint(graph,key): return request
    approved_requests(saved,approval["edits"])
    inputs=graph[key]["inputs"]
    finals=[(k,n) for k,n in graph.items() if n["class_type"]=="SeedreamFinalRequest"]
    if len(finals)!=1: return request
    final_id,final=finals[0]
    if final["inputs"]["images"]!=inputs["images"] or final["inputs"]["requests"]!=[key,0]: return request
    for n in graph.values():
        if n["class_type"]!="SparkArkImageGenerate": continue
        ports=["reference_images"]+[f"reference_image_{i}" for i in range(2,11)]
        if any(n["inputs"].get(port)!=[final_id,i] for i,port in enumerate(ports,1)): return request
        source=n["inputs"].get("prompt")
        ref=approval.get("refiner")
        if ref:
            ident=ref["id"]
            stage=graph.get(ident,{})
            if source!=[ident,0] or stage.get("class_type")!="SeedreamLlamaChat": return request
            params=stage["inputs"]
            if params.get("prompt")!=[final_id,0] or any(params.get(k)!=ref["settings"].get(k) for k in ("model","instructions","max_tokens","temperature")): return request
            # The approved packet already contains the exact reviewed refinement for each loop iteration.
            n["inputs"]["prompt"]=[final_id,0]
        elif source!=[final_id,0]: return request
    graph[key]={"class_type":"SeedreamApprovedRequests","inputs":{"images":inputs["images"],
                "edits":json.dumps(approval["edits"]),"ticket":approval["ticket"]}}
    request["partial_execution_targets"]=[k for k,n in graph.items() if n["class_type"]=="PreviewAny" and
        any(isinstance(v,list) and graph.get(str(v[0]),{}).get("class_type")=="easy forLoopEnd" for v in n["inputs"].values())]
    return request
