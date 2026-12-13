"""Convert llama.cpp limb directions to source-relative Magos keyframes."""
import json
import math
import re

CHAINS = {"right_arm": (2, 3, 4), "left_arm": (5, 6, 7),
          "right_leg": (8, 9, 10), "left_leg": (11, 12, 13)}


class LlamaPoseMotion:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"timeline": ("KEYFRAME_DATA",),
                             "plan": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "build"
    CATEGORY = "image/pose"

    def build(self, timeline, plan):
        clean = re.sub(r"<think>.*?</think>", "", plan, flags=re.S).strip()
        clean = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", clean).strip()
        try:
            beats = json.loads(clean)["beats"]
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError("Motion planner must return a JSON object with beats. See the motion plan preview.") from exc
        if not isinstance(beats, list) or not 1 <= len(beats) <= 16:
            raise ValueError("Use one to sixteen motion beats.")
        frame = timeline["frames"][0]
        count = timeline["frame_count"]
        tracks = {}
        for beat in beats:
            limb = beat["limb"]
            if limb not in CHAINS:
                raise ValueError(f"Unsupported limb: {limb}")
            t = float(beat["at"])
            if not 0 < t <= 1:
                raise ValueError("Beat times must be greater than zero and at most one.")
            points = [frame["body"][j] for j in CHAINS[limb]]
            if any(p[2] <= 0 for p in points):
                raise ValueError(f"The reference needs a visible {limb.replace('_', ' ')}.")
            for i, segment in enumerate(("upper", "lower")):
                if beat.get(segment) is None:
                    continue
                value = beat[segment]
                start = math.degrees(math.atan2(points[i+1][1]-points[i][1], points[i+1][0]-points[i][0]))
                angle = start if value == "start" else float(value)
                if not math.isfinite(angle):
                    raise ValueError("Angles must be finite.")
                tracks.setdefault((limb, i), {0: start})[max(1, round(t*(count-1)))] = angle
        if not tracks:
            raise ValueError("No upper or lower limb direction in the motion plan.")
        overrides = {}
        for fi in range(count):
            out = {}
            for limb, indices in CHAINS.items():
                if not any((limb, i) in tracks for i in (0, 1)):
                    continue
                x, y = frame["body"][indices[0]][:2]
                for i in (0, 1):
                    a, b = [frame["body"][j] for j in indices[i:i+2]]
                    dx, dy = b[0]-a[0], b[1]-a[1]
                    track = tracks.get((limb, i))
                    if track:
                        left = max(k for k in track if k <= fi)
                        right = min((k for k in track if k > fi), default=left)
                        frac = (fi-left)/(right-left) if right != left else 0
                        angle = math.radians(track[left] + frac*((track[right]-track[left]+180)%360-180))
                        length = math.hypot(dx, dy)
                        dx, dy = length*math.cos(angle), length*math.sin(angle)
                    x, y = x+dx, y+dy
                    out[f"body_{indices[i+1]}"] = [x, y]
                if limb.endswith("_arm"):
                    hand = "lhand" if limb.startswith("left") else "rhand"
                    for j, p in enumerate(frame.get(hand) or []):
                        if p[2] > 0:
                            out[f"{hand}_{j}"] = [p[0]+x-b[0], p[1]+y-b[1]]
            overrides[str(fi)] = out
        return (json.dumps({"overrides": overrides}),)


NODE_CLASS_MAPPINGS = {"LlamaPoseMotion": LlamaPoseMotion}
