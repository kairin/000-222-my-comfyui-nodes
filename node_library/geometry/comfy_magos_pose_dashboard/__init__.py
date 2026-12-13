"""Preview Illustrious pose edits using the installed Magos editor."""

import json
import re
import sys
from uuid import uuid4

from aiohttp import web
import nodes
from server import PromptServer


WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {}


@PromptServer.instance.routes.post("/pose-dashboard/preview/{node_id}")
async def preview_pose_dashboard(request):
    node_id = request.match_info["node_id"]
    if node_id not in {"540", "544"}:
        raise web.HTTPNotFound(text="This pose branch is unavailable.")

    editor_type = nodes.NODE_CLASS_MAPPINGS.get("DWPoseTEEditor")
    cached = editor_type._cache.get(node_id) if editor_type else None
    if not cached:
        raise web.HTTPNotFound(text="Load the pose guides first.")

    try:
        raw = await request.text()
        if len(raw) > 512_000:
            raise ValueError
        state = json.loads(raw)
        if not isinstance(state, dict) or not isinstance(state.get("overrides", {}), dict):
            raise ValueError
        for frame, joints in state.get("overrides", {}).items():
            if not frame.isascii() or not frame.isdecimal() or not isinstance(joints, dict):
                raise ValueError
            if int(frame) >= cached["keyframe_data"]["frame_count"]:
                raise ValueError
            for joint, values in joints.items():
                if not re.fullmatch(r"(?:body|lhand|rhand|face|cam)_[a-z0-9_]+", joint):
                    raise ValueError
                if not isinstance(values, (list, dict)):
                    raise ValueError
    except (TypeError, ValueError):
        raise web.HTTPBadRequest(text="The pose configuration is invalid.") from None

    data = cached["keyframe_data"]
    magos = sys.modules[editor_type.__module__]
    fingerprint = f"{data['frame_count']}:{data['width']}:{data['height']}:{magos._compute_content_hash(data)}"
    if state.get("_fingerprint") not in (None, "", fingerprint):
        raise web.HTTPConflict(text="The loaded source changed. Load the pose guides again.")

    preview_id = f"pose-dashboard-{uuid4().hex}"
    try:
        # A unique temporary ID keeps the live editor cache and photo untouched.
        result = editor_type().edit(
            cached["keyframe_data"], editor_state_json=raw, unique_id=preview_id
        )
        return web.json_response(result["result"][0]["frames"])
    except (IndexError, KeyError, TypeError, ValueError):
        raise web.HTTPBadRequest(text="Magos could not preview these keyframes.") from None
    finally:
        editor_type._cache.pop(preview_id, None)
