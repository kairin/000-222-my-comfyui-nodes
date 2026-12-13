"""Local subject selection and NudeNet evidence for the ComfyUI review stage."""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def single_boxes(value):
    if isinstance(value, dict):
        return [value] if "width" in value else value.get("bboxes", [])
    if value and isinstance(value[0], list):
        return value[0]
    return value or []


def bounds(box, width, height):
    x, y = int(box["x"]), int(box["y"])
    right, bottom = round(box["x"] + box["width"]), round(box["y"] + box["height"])
    return max(0, min(x, width)), max(0, min(y, height)), max(0, min(right, width)), max(0, min(bottom, height))


def as_box(rect, label):
    x, y, right, bottom = rect
    return {"x": x, "y": y, "width": right - x, "height": bottom - y, "label": label}


def area(rect):
    return max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def image_rgb(frame):
    return Image.fromarray((frame.detach().cpu()[..., :3].clamp(0, 1).numpy() * 255).round().astype(np.uint8))


def tensor_image(frame):
    return torch.from_numpy(np.array(frame.convert("RGB"), copy=True)).float().unsqueeze(0) / 255.0


class SubjectReviewSelect:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",), "painted_mask": ("MASK",), "sam_boxes": ("BOUNDING_BOX",),
            "rtdetr_boxes": ("BOUNDING_BOX",),
            "subject_number": ("INT", {"default": 0, "min": 0, "max": 50,
                                     "tooltip": "0 suggests the person nearest the paint. Enter a numbered box to select a specific person."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "BOUNDING_BOX", "STRING", "IMAGE", "BOOLEAN")
    RETURN_NAMES = ("scene_boxes", "subject_crop", "restricted_paint", "subject_box", "selection_report", "scoped_overlay", "selection_ready")
    FUNCTION = "select"
    CATEGORY = "image/subject review"

    def select(self, image, painted_mask, sam_boxes, rtdetr_boxes, subject_number):
        if len(image) != 1:
            raise ValueError("Review one source photo at a time.")
        _, height, width, _ = image.shape
        mask = painted_mask[:1].float().cpu()
        if mask.shape[-2:] != (height, width):
            mask = F.interpolate(mask[:, None], size=(height, width), mode="nearest")[:, 0]
        marked = mask[0] > 0.08
        pixels = marked.nonzero()
        painted = int(pixels.shape[0])
        cy, cx = pixels.float().mean(dim=0).tolist() if painted else (height / 2, width / 2)
        merged = []
        for detector, boxes in (("SAM 3.1", sam_boxes), ("RT-DETRv4", rtdetr_boxes)):
            for box in single_boxes(boxes):
                rect = bounds(box, width, height)
                if not area(rect):
                    continue
                match = next((a for a in merged if
                              intersection(a[0], rect) / (area(a[0]) + area(rect) - intersection(a[0], rect)) >= 0.68), None)
                if match:
                    match[1].add(detector)
                else:
                    merged.append((rect, {detector}))
        merged.sort(key=lambda a: (a[0][0], a[0][1]))

        def rank(entry):
            x, y, right, bottom = entry[0]
            overlap = int(marked[y:bottom, x:right].sum())
            distance = ((cx - (x + right) / 2) / width) ** 2 + ((cy - (y + bottom) / 2) / height) ** 2
            return (overlap, -distance, len(entry[1]))

        auto = max(range(len(merged)), key=lambda i: rank(merged[i]), default=None)
        allowed = subject_number == 0 or 1 <= subject_number <= len(merged)
        selected = (subject_number - 1) if subject_number and allowed else auto
        full = image_rgb(image[0])
        scene = full.copy()
        draw = ImageDraw.Draw(scene)
        for i, (rect, methods) in enumerate(merged):
            color = "#42ebad" if i == selected else "#ffc45f"
            draw.rectangle(rect, outline=color, width=max(3, width // 300))
            draw.text((rect[0] + 8, rect[1] + 8), f"{i+1}  {' + '.join(sorted(methods))}", fill=color,
                      stroke_width=2, stroke_fill="#151515")

        ambiguous = False
        if selected is None:
            report = "No person detected. Select a clearer input photo before approving."
            rect = (0, 0, width, height)
            scoped = torch.zeros_like(mask)
        else:
            rect, sources = merged[selected]
            x, y, right, bottom = rect
            margin = round(0.12 * max(right - x, bottom - y))
            rect = max(0, x - margin), max(0, y - margin), min(width, right + margin), min(height, bottom + margin)
            scoped = torch.zeros_like(mask)
            x, y, right, bottom = rect
            scoped[:, y:bottom, x:right] = mask[:, y:bottom, x:right]
            if len(merged) > 1 and selected == auto and not subject_number:
                top = sorted((rank(a)[0] for a in merged), reverse=True)
                ambiguous = not painted or top[0] == 0 or top[1] > 0.75 * top[0]
            else:
                ambiguous = False
            report = f"Subject {selected+1} of {len(merged)} · {', '.join(sorted(sources))}"
            report += f" · {int((scoped[0] > 0.08).sum()) / max(1, painted):.0%} of paint retained."
            if ambiguous:
                report += " Multiple plausible subjects. Check the boxes or enter a subject number."
            if not allowed:
                report += " The requested subject number does not exist. Correct it before approving."
            if not painted:
                report += " The edit mask is empty."
        scope = scoped[0, ..., None].clamp(0, 1) * 0.55
        rgb = image[:1, ..., :3].cpu()
        red = torch.tensor((1.0, 0.12, 0.1))
        highlighted = (rgb[0] * (1 - scope) + red * scope)[None]
        crop = tensor_image(full.crop(rect))
        ready = selected is not None and allowed and not ambiguous and bool((scoped > 0.08).any())
        return tensor_image(scene), crop, scoped, [[as_box(rect, "selected subject")]], report, highlighted, ready


class SubjectReviewScaleBox:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"box": ("BOUNDING_BOX",), "original": ("IMAGE",), "scaled": ("IMAGE",)}}

    RETURN_TYPES = ("BOUNDING_BOX",)
    FUNCTION = "scale"
    CATEGORY = "image/subject review"

    def scale(self, box, original, scaled):
        sx, sy = scaled.shape[2] / original.shape[2], scaled.shape[1] / original.shape[1]
        return ([[{**a, "x": a["x"] * sx, "y": a["y"] * sy, "width": a["width"] * sx,
                   "height": a["height"] * sy} for a in single_boxes(box)]],)


@lru_cache(maxsize=1)
def nude_detector():
    # The publisher's pinned wheel is vendored without modifying ComfyUI dependencies.
    vendor = str(Path(__file__).parent / "vendor")
    sys.path.insert(0, vendor)
    try:
        from nudenet import NudeDetector
        return NudeDetector()
    finally:
        sys.path.remove(vendor)


def nude_region_proposals(rgb_pixels, min_confidence):
    # Match the vendored detector's cv2.imread path for array inputs.
    bgr_pixels = np.ascontiguousarray(rgb_pixels[..., ::-1])
    for detection in nude_detector().detect(bgr_pixels):
        if detection["score"] < min_confidence:
            continue
        raw_label = detection["class"]
        if raw_label.startswith("FACE_"):
            label = "face_region"
        elif "BREAST" in raw_label:
            label = "chest_region"
        elif "GENITALIA" in raw_label:
            label = "groin_region"
        else:
            label = raw_label.lower()
        yield {**detection, "class": label}


class SubjectReviewNudeNet:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "min_confidence": ("FLOAT", {"default": .35, "min": .05, "max": 1.0})}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("visible_region_overlay", "detector_observations")
    FUNCTION = "detect"
    CATEGORY = "image/subject review"

    def detect(self, image, min_confidence):
        frames, text = [], []
        for frame in image:
            photo = image_rgb(frame)
            pixels = np.array(photo)
            detections = nude_region_proposals(pixels, min_confidence)
            draw = ImageDraw.Draw(photo)
            for detection in detections:
                x, y, w, h = detection["box"]
                label = detection["class"]
                confidence = detection["score"]
                draw.rectangle((x, y, x + w, y + h), outline="#85e2ff", width=max(2, photo.width // 300))
                draw.text((x + 3, y + 3), f"{label} {confidence:.2f}", fill="#85e2ff", stroke_width=1,
                          stroke_fill="#111111")
                text.append(f"{label} ({confidence:.2f})")
            frames.append(tensor_image(photo))
        report = "; ".join(text) if text else "No region above the detection threshold."
        report += " These are approximate region proposals. Confirm coverage and visible anatomy against the source and user corrections."
        return torch.cat(frames, dim=0), report


NODE_CLASS_MAPPINGS = {
    "SubjectReviewSelect": SubjectReviewSelect,
    "SubjectReviewScaleBox": SubjectReviewScaleBox,
    "SubjectReviewNudeNet": SubjectReviewNudeNet,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SubjectReviewSelect": "Select Subject from Paint and Person Boxes",
    "SubjectReviewScaleBox": "Scale Subject Box to Analysis Image",
    "SubjectReviewNudeNet": "NudeNet Visible Region Evidence",
}

from .dataset import NODE_CLASS_MAPPINGS as DATASET_NODES

NODE_CLASS_MAPPINGS.update(DATASET_NODES)


class SubjectApprovalDashboard:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ()
    FUNCTION = "dashboard"
    CATEGORY = "image/subject review"

    def dashboard(self):
        return ()


NODE_CLASS_MAPPINGS["SubjectApprovalDashboard"] = SubjectApprovalDashboard
NODE_DISPLAY_NAME_MAPPINGS["SubjectApprovalDashboard"] = "Subject Approval Dashboard"
WEB_DIRECTORY = "./web"
