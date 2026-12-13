import json
from pathlib import Path

import comfy.model_management as mm
import folder_paths
import numpy as np
import torch
from PIL import Image


class DetectorCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"folder":("STRING",),"filename":("STRING",),"crop":("STRING",{"default":"null"})}}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "Seedream/Detection"

    @classmethod
    def IS_CHANGED(cls, folder, filename, crop):
        from . import folder_path, photo_path
        st = photo_path(folder_path(folder), filename).stat()
        return f"{st.st_ino}/{st.st_mtime_ns}/{st.st_size}"

    def load(self, folder, filename, crop):
        from . import cropped_reference, folder_path, photo_path
        image = cropped_reference(photo_path(folder_path(folder),filename),json.loads(crop))
        height,width = image.shape[1:3]
        if max(height,width)>1333:
            scale = 1333/max(height,width)
            reduced = torch.nn.functional.interpolate(image.movedim(-1,1),size=(max(1,round(height*scale)),max(1,round(width*scale))),mode="area")
            image = reduced.movedim(1,-1)
        return (image,)


def as_pil(image):
    return Image.fromarray((image[0].cpu().numpy()*255).round().clip(0,255).astype(np.uint8))


def yolo_boxes(image):
    from ultralytics import YOLO
    path = folder_paths.get_full_path_or_raise("ultralytics_bbox","Objects/yolo26x.pt")
    model = YOLO(path,task="detect")
    device = mm.get_torch_device()
    if device.type == "cuda":
        mm.free_memory(1800*1024**2,device)
    result = model.predict(as_pil(image), device=str(device), classes=[0], conf=0.30, verbose=False)[0]
    return zip(result.boxes.xyxyn.tolist(),result.boxes.conf.tolist())


def grounding_boxes(image):
    from groundingdino.datasets import transforms as T
    from groundingdino.models import build_model
    from groundingdino.util.slconfig import SLConfig
    from safetensors.torch import load_file
    from huggingface_hub import snapshot_download
    from torchvision.ops import box_convert, nms

    root = Path(folder_paths.models_dir)/"grounding-dino"
    args = SLConfig.fromfile(str(root/"GroundingDINO_SwinT_OGC.cfg.py"))
    args.text_encoder_type = snapshot_download("bert-base-uncased", local_files_only=True)
    device = mm.get_torch_device()
    args.device = str(device)
    if device.type == "cuda":
        mm.free_memory(2400*1024**2,device)
    # GroundingDINO's legacy BERT wrapper is for Transformers 4. The installed
    # Transformers 5 BERT accepts an explicit additive [B,1,L,L] phrase mask.
    from transformers import BertModel
    if hasattr(BertModel, "get_head_mask"):
        model = build_model(args)
    else:
        from groundingdino.models.GroundingDINO import groundingdino as gd
        from unittest.mock import patch

        def phrase_encoder(bert_model):
            def phrase_mask(module, pos, kw):
                mask = kw.get("attention_mask")
                if mask is not None and mask.ndim == 3:
                    dtype = module.dtype
                    kw["attention_mask"] = (~mask.bool()).to(dtype)[:, None] * torch.finfo(dtype).min
                return pos, kw
            bert_model.register_forward_pre_hook(phrase_mask, with_kwargs=True)
            return bert_model

        with patch.object(gd, "BertModelWarper", phrase_encoder):
            model = build_model(args)
    missing, _ = model.load_state_dict(load_file(str(root/"groundingdino_swint_ogc.safetensors")), strict=False)
    if set(missing).intersection(dict(model.named_parameters())):
        raise ValueError("Incomplete GroundingDINO checkpoint for this architecture.")
    model.to(device).eval()
    transform = T.Compose([T.RandomResize([800],max_size=1333),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    tensor,_ = transform(as_pil(image),None)
    with torch.inference_mode():
        pred = model(tensor[None].to(device),captions=["person."])
    scores = pred["pred_logits"][0].sigmoid().amax(-1)
    keep = scores >= .30
    boxes = box_convert(pred["pred_boxes"][0][keep],"cxcywh","xyxy").clamp(0,1)
    scores = scores[keep]
    indices = nms(boxes,scores,.6)
    return zip(boxes[indices].tolist(),scores[indices].tolist())


class PersonBoxSuggestions:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("IMAGE",),"detector":(["SAM3","YOLO26","GroundingDINO"],)},
                "optional":{"sam_boxes":("BOUNDING_BOX",)}}
    FUNCTION = "detect"
    CATEGORY = "Seedream/Detection"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    def detect(self,image,detector,sam_boxes=None):
        if detector == "SAM3":
            if sam_boxes is None:
                raise ValueError("Connect the SAM3 Detect box output.")
            h,w = image.shape[1:3]
            boxes = sam_boxes[0] if sam_boxes and isinstance(sam_boxes[0],list) else sam_boxes
            rows = [([b["x"]/w,b["y"]/h,(b["x"]+b["width"])/w,(b["y"]+b["height"])/h],b["score"]) for b in boxes]
        else:
            rows = yolo_boxes(image) if detector=="YOLO26" else grounding_boxes(image)
        suggestions = []
        for rect,score in rows:
            rect = [max(0.,min(1.,float(v))) for v in rect]
            if rect[2]>rect[0] and rect[3]>rect[1]:
                suggestions.append({"rect":rect,"confidence":float(score)})
        suggestions.sort(key=lambda b:b["rect"][1])
        return {"ui":{"suggestions":suggestions}}


DETECTOR_NODES = {"SeedreamDetectorCrop":DetectorCrop,"SeedreamPersonBoxSuggestions":PersonBoxSuggestions}
