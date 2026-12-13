"""Visual cues for reviewing and refining a first-pass photo caption."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import comfy.model_management
import folder_paths


MODEL_ROOT = Path(folder_paths.models_dir)
NUDENET_MODEL = MODEL_ROOT / "caption_models/By Use/Anatomy Detection/NudeNet 640m/640m.onnx"
SIGLIP_FOLDERS = {
    name: MODEL_ROOT / "caption_models/By Use/Phrase Scoring" / name
    for name in ("SigLIP 2 Large 512", "SigLIP 2 SO400M 512")
}
POSE_FILES = {"YOLO26x Pose": MODEL_ROOT / "ultralytics/pose/yolo26x-pose.pt"}
ANATOMY_LABELS = {
    "MALE_GENITALIA_EXPOSED": "visible penis or scrotum",
    "FEMALE_GENITALIA_EXPOSED": "visible vulva",
    "FEMALE_BREAST_EXPOSED": "visible breast",
    "BUTTOCKS_EXPOSED": "visible buttocks",
    "ANUS_EXPOSED": "visible anus",
}
CANDIDATE_GROUPS = {
    "Pose": ("a person standing", "a person sitting", "a person kneeling", "a person lying down"),
    "Framing": ("a full-body photo", "a waist-up photo", "a close-up portrait"),
    "Lighting": ("a scene lit by daylight", "a flash-lit scene", "a dimly lit scene", "a studio-lit scene"),
    "Setting": ("an outdoor scene", "an indoor scene", "a studio backdrop"),
    "Subject clothing": (
        "a person wearing a shirt", "a person with a bare torso", "a person wearing a jacket",
        "a person wearing underwear", "a person wearing jeans", "a person wearing shorts",
        "a fully clothed person", "a partially clothed person", "an unclothed person",
    ),
}


@dataclass(frozen=True)
class EvidenceSettings:
    pose: Path | None
    anatomy: bool
    siglip: Path | None


class SparkCaptionEvidence:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pose_model": (["Off", *POSE_FILES], {"default": "YOLO26x Pose"}),
            "use_nudenet": ("BOOLEAN", {"default": True, "tooltip": "Add visible-anatomy detections as review cues."}),
            "siglip_model": (["Off", *SIGLIP_FOLDERS], {"default": "SigLIP 2 Large 512"}),
        }}

    RETURN_TYPES = ("SPARK_CAPTION_EVIDENCE",)
    RETURN_NAMES = ("visual_evidence",)
    FUNCTION = "configure"
    CATEGORY = "Spark/Dataset"

    def configure(self, pose_model, use_nudenet, siglip_model):
        pose_path = POSE_FILES.get(pose_model)
        siglip_path = SIGLIP_FOLDERS.get(siglip_model)
        if pose_model != "Off" and pose_path is None:
            raise ValueError("Select an available YOLO pose model.")
        if siglip_model != "Off" and siglip_path is None:
            raise ValueError("Select an available SigLIP model.")
        return (EvidenceSettings(pose_path, use_nudenet, siglip_path),)


class CaptionEvidenceSession:
    def __init__(self, settings):
        self.pose = self.anatomy = self.siglip = self.processor = None
        self.device = comfy.model_management.get_torch_device()
        if settings.pose:
            from ultralytics import YOLO

            if not settings.pose.is_file():
                raise ValueError(f"Missing YOLO pose checkpoint: {settings.pose}")
            self.pose = YOLO(str(settings.pose), task="pose")
        if settings.anatomy:
            from nudenet import NudeDetector

            if not NUDENET_MODEL.is_file():
                raise ValueError(f"Missing NudeNet checkpoint: {NUDENET_MODEL}")
            self.anatomy = NudeDetector(str(NUDENET_MODEL), inference_resolution=640)
        if settings.siglip:
            from transformers import AutoModel, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(settings.siglip, local_files_only=True)
            self.siglip = AutoModel.from_pretrained(
                settings.siglip, local_files_only=True,
                dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                device_map={"": self.device},
            ).eval()

    def _pose_cues(self, image):
        result = self.pose.predict(image, device=str(self.device), verbose=False)[0]
        boxes = result.boxes.xyxy.detach().cpu().tolist()
        hints = {}
        if not boxes:
            return hints, None
        hints["YOLO26"] = f"{len(boxes)} person detection(s)"
        if len(boxes) != 1:
            return hints, None
        points = result.keypoints.data[0].detach().cpu().tolist()
        if all(points[index][2] >= 0.65 for index in (5, 6, 9, 10)):
            if points[9][1] < points[5][1] and points[10][1] < points[6][1]:
                hints["YOLO26"] += "; both wrists appear above the shoulders"
        x0, y0, x1, y1 = (round(edge) for edge in boxes[0])
        crop = image.crop((x0, y0, x1, y1)) if x1 > x0 and y1 > y0 else None
        return hints, crop

    def _phrase_cues(self, image, crop):
        phrases = [phrase for candidates in CANDIDATE_GROUPS.values() for phrase in candidates]
        inputs = self.processor(
            text=[f"This is a photo of {phrase}." for phrase in phrases],
            images=[image, crop] if crop is not None else [image],
            padding="max_length", max_length=64, return_tensors="pt",
        ).to(self.device, dtype=self.siglip.dtype)
        with torch.inference_mode():
            scores = self.siglip(**inputs).logits_per_image.float().cpu()
        observations = {}
        start = 0
        for category, candidates in CANDIDATE_GROUPS.items():
            end = start + len(candidates)
            row = 1 if crop is not None and category == "Subject clothing" else 0
            values, indices = scores[row, start:end].topk(2)
            observations["SigLIP " + category.lower()] = ", ".join(
                f"{candidates[index]} ({score:.2f})"
                for index, score in zip(indices.tolist(), values.tolist(), strict=True)
            )
            start = end
        return observations

    def observe(self, image):
        comfy.model_management.throw_exception_if_processing_interrupted()
        pixels = (image[0].detach().cpu().numpy() * 255).round().astype(np.uint8)
        original = Image.fromarray(pixels)
        observations, crop = self._pose_cues(original) if self.pose else ({}, None)
        if self.anatomy:
            scores = {}
            for detection in self.anatomy.detect(np.ascontiguousarray(pixels[..., ::-1])):
                label = detection["class"]
                if label in ANATOMY_LABELS and detection["score"] >= 0.50:
                    scores[label] = max(scores.get(label, 0), detection["score"])
            if scores:
                observations["NudeNet"] = ", ".join(
                    f"{ANATOMY_LABELS[label]} ({score:.2f})"
                    for label, score in sorted(scores.items(), key=lambda item: -item[1])
                )
        if self.siglip:
            observations.update(self._phrase_cues(original, crop))
        return observations
