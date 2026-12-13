import math

import torch
from torch.nn.functional import interpolate, pad


GUIDE = ("The left panel is the reference photograph. The right panel shows the same "
         "characters' estimated poses. Interpret box coordinates on the left panel. "
         "Use the right panel only for body position. Produce one photograph without panels or skeletons.")


def paired_reference(image, pose):
    height, width = image.shape[1:3]
    scale = min(1, 2048 / max(height, width))
    size = (max(15, round(height * scale)), max(15, round(width * scale)))
    panels = [interpolate(x.movedim(-1, 1), size=size, mode="bilinear",
                          align_corners=False, antialias=True) for x in (image, pose.to(image))]
    pair = torch.cat(panels, dim=3)
    # Keep the submitted reference inside the catalog's 16:1 aspect limit.
    extra = max(0, math.ceil(pair.shape[3] / 16) - pair.shape[2])
    return pad(pair, (0, 0, extra // 2, extra - extra // 2)).movedim(1, -1)


class BodyPoseReferences:
    CATEGORY = "Seedream"
    FUNCTION = "prepare"
    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE", "STRING", "SEEDREAM_REFERENCE_PLAN")
    RETURN_NAMES = ("review_images", "caption_focus", "reference_plan")
    OUTPUT_IS_LIST = (True, True, False)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "plan": ("SEEDREAM_REFERENCE_PLAN",),
                             "boxes": ("SEEDREAM_CONFIRMED_BOXES",),
                             "model": ("SAM3D_BODY_MODEL", {"lazy": True})}}

    def check_lazy_status(self, images, plan, boxes, model=None):
        return ["model"] if (not model or model[0] is None) and any(boxes[0]) else []

    def prepare(self, images, plan, boxes, model=None):
        from comfy_extras.nodes_sam3d_body import SAM3DBody_Predict, SAM3DBody_Render

        records, sources, separate = plan[0]
        output, updated, focus = [], [], []
        for image, (path, role), rects in zip(images, records, boxes[0], strict=True):
            if rects:
                height, width = image.shape[1:3]
                detections = []
                for left, top, right, bottom in rects:
                    x, y = math.floor(left * width), math.floor(top * height)
                    detections.append(dict(x=x, y=y, width=math.ceil(right * width)-x,
                                           height=math.ceil(bottom * height)-y))
                pose = SAM3DBody_Predict.execute(model[0], image, bboxes=detections, batch_size=1).result[0]
                render = SAM3DBody_Render.execute(pose, width=min(width, max(1, round(width * 2048 / max(width, height)))),
                                                  render_style={"render_style": "openpose_2d"}).result[0]
                image = paired_reference(image, render)
                role = f"{role}\n{GUIDE}"
            output.append(image)
            updated.append((path, role))
            focus.append(role or "visible details and composition")
        return output, focus, (updated, sources, separate)
