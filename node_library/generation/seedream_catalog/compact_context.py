import re
from collections import defaultdict

from nodes import NODE_CLASS_MAPPINGS
from .character_review import is_action


def labeled_facts(caption, roles):
    labels = {r.casefold():r for r in roles}
    pattern = "|".join(re.escape(r) for r in sorted(roles,key=len,reverse=True))
    fields = {}
    current = None
    for line in caption.splitlines():
        line = line.strip().strip("*#- ").replace("**","")
        match = re.fullmatch(f"({pattern})\\s*(?::\\s*(.*))?",line,re.I)
        if match:
            current = labels[match[1].casefold()]
            fields[current] = (match[2] or "").strip()
        elif current and line:
            if re.match(r"^[^:.]{1,45}:|^Position, action, and occlusion$",line,re.I):
                current = None
            else:
                fields[current] = (fields[current]+" "+line).strip()
    return fields


def compact_facts(model,caption,spec):
    roles = spec["roles"] or ["Base photograph"]
    fields = labeled_facts(caption,roles)
    missing = [r for r in roles if not fields.get(r)]
    for role in missing:
        # A single requested role has no attribution ambiguity, even without its label.
        if len(roles)==1:
            fields[role]=caption.strip()
        else:
            task=f"Extract {role} only. Return a 4–9 word phrase, or 'not visible'."
            fields[role]=NODE_CLASS_MAPPINGS["LlamaCppChat"].execute(model=model,instructions=task,
                prompt=caption,max_tokens=80,temperature=0,max_continuations=0).result[0].strip()
    if any(len(fields[r].split())>13 or re.search(r"\b(?:skeleton|panel|overlay|diagram)\b",fields[r],re.I) for r in roles):
        # Compress each selected field independently so a stance never erases appearance.
        task = ("Keep each label. Condense its value to 4–9 words of distinguishing photographic facts. "
                "For composition keep only framing and camera angle. Exclude diagrams and panel descriptions. "
                "Return only label: facts lines.")
        answer = NODE_CLASS_MAPPINGS["LlamaCppChat"].execute(model=model,instructions=task,
            prompt="\n".join(f"{r}: {fields[r]}" for r in roles),max_tokens=256,temperature=0,max_continuations=0).result[0]
        reduced=labeled_facts(answer,roles)
        if len(roles)==1 and not reduced:
            reduced={roles[0]:answer.strip()}
        for r in roles:
            if reduced.get(r) and len(reduced[r])<len(fields[r]) and not re.search(r"\b(?:skeleton|panel|overlay|diagram)\b",reduced[r],re.I):
                fields[r]=reduced[r]
    pose,details=[],[]
    for role in roles:
        value=fields[role].strip()
        if spec["owner"] and is_action(role):
            if value.lower().rstrip(".")!="not visible":pose.append(value)
        else:
            details.append(f"{role}: {value}")
    return "; ".join(details), "; ".join(pose)


def layout_facts(boxes,location,overlaps):
    positions={};edges=set()
    for i,b in enumerate(boxes):
        who=b["character"]
        positions[who]=location(b["rect"])
        for front in boxes[:i]:
            if front["character"]!=who and overlaps(front["rect"],b["rect"]):
                edges.add((front["character"],who))
    return positions,edges


def describe_layout(positions,edges):
    lines=[f"{who} {where}" for who,where in positions.items()]
    behind=defaultdict(list)
    for near,far in sorted(edges):
        behind[near].append(far)
    lines.extend(f"{near} in front of {', '.join(others)}" for near,others in behind.items())
    return "; ".join(lines)


def apply_layouts(layouts,lines,conflicts):
    if not layouts:return
    positions={};edges=set();incompatible=False
    for _,(pos,depth) in layouts:
        if any(who in positions and positions[who]!=where for who,where in pos.items()):incompatible=True
        positions.update(pos);edges.update(depth)
    # Front-to-back relations must admit one consistent ordering.
    left=set(edges)
    while left:
        roots={a for a,b in left}-{b for a,b in left}
        if not roots:
            incompatible=True;break
        left={(a,b) for a,b in left if a not in roots}
    if incompatible:
        conflicts.append(dict(character="Scene layout",kind="layout",options=[
            dict(image=num,text=describe_layout(pos,depth)) for num,(pos,depth) in layouts]))
    else:
        lines.append("Layout: "+describe_layout(positions,edges)+".")
