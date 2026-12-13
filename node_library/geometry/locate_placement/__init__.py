import json
import os
import subprocess
import sys
import folder_paths
from pathlib import Path
from tempfile import TemporaryDirectory

import comfy.model_management as mm
import numpy as np
import torch
from PIL import Image


class LocateAll:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "target": ("STRING", {"default": "person"})}}

    RETURN_TYPES = ("BOUNDING_BOX",)
    RETURN_NAMES = ("all_boxes",)
    FUNCTION = "locate"
    CATEGORY = "image/pose"

    def locate(self, image, target):
        if len(image) != 1 or not target.strip():
            raise ValueError("Supply one photo and a target description.")
        source = Image.fromarray(image[0,:,:,:3].detach().cpu().mul(255).round().clamp(0,255).byte().numpy())
        model_dir = str(Path(folder_paths.models_dir) / "detection" / "LocateAnything-3B")
        env = dict(os.environ, PYTHONPATH=os.environ.get("LOCATEANYTHING_LIBS", ""), HF_HUB_OFFLINE="1")
        mm.free_memory(12 * 1024**3, mm.get_torch_device())
        with TemporaryDirectory(prefix="locate-pair-") as tmp:
            path = Path(tmp)
            source.save(path / "input.png")
            (path / "request.json").write_text(json.dumps({"model_dir": model_dir,"targets":[target]}))
            subprocess.run([sys.executable, str(Path(__file__).with_name("ground.py")), tmp],
                           env=env, check=True, timeout=300)
            boxes, = json.loads((path / "result.json").read_text())
        return (boxes,)


class PlacementMasks:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"instances": ("MASK",), "pose": ("POSE_KEYPOINT",),
                             "image": ("IMAGE",), "grow_replacement": ("INT", {"default":24,"min":0,"max":128})}}

    RETURN_TYPES = ("MASK","MASK","MASK","BOOLEAN","BOOLEAN","STRING")
    RETURN_NAMES = ("remove","replace","review","has_removal","has_replacement","report")
    FUNCTION = "route"
    CATEGORY = "mask"

    def route(self, instances, pose, image, grow_replacement):
        import cv2
        from collections import Counter
        h,w = image.shape[1:3]
        if len(image)!=1 or len(pose)!=1 or tuple(instances.shape[-2:])!=(h,w):
            raise ValueError("Placement routing needs a single photo and matching pose and masks.")
        anchors=[]
        reliable=True
        for person in pose[0].get("people",[]):
            pts=np.asarray(person.get("pose_keypoints_2d") or [],dtype=float).reshape(-1,3)
            if len(pts)<12 or min(pts[[8,11,1],2])<0.3:
                reliable=False
                continue
            xy=pts[:,:2].copy()
            visible=pts[:,2]>0
            if abs(xy[visible]).max()>2:
                xy/=np.array([pose[0]["canvas_width"],pose[0]["canvas_height"]])
            xy*=np.array([w,h])
            center=(xy[8]+xy[11])/2
            width=np.linalg.norm(xy[8]-xy[11])
            axis=center-xy[1]
            length=np.linalg.norm(axis)
            if width<8 or length<16:
                reliable=False
                continue
            anchors.append((center+axis/length*width*.2,width))
        labels=[]; candidates=[]
        for mask in instances.detach().cpu().numpy():
            pixels=mask>.5
            y,x=np.nonzero(pixels)
            if not len(x):continue
            distances=[np.min(np.hypot(x-center[0],y-center[1]))/span for center,span in anchors]
            near=[i for i,value in enumerate(distances) if value<=.40]
            label="review"
            if reliable and distances:
                if min(distances)>1.25:label="remove"
                elif len(near)==1 and sum(v<1.25 for v in distances)==1:label=near[0]
            candidates.append(pixels);labels.append(label)
        counts=Counter(labels)
        masks={k:np.zeros((h,w),np.uint8) for k in ("remove","replace","review")}
        for label,pixels in zip(labels,candidates):
            if isinstance(label,int):label="replace" if counts[label]==1 else "review"
            masks[label][pixels]=1
        remove,replace,review=(masks[k] for k in ("remove","replace","review"))
        review|=remove&replace
        remove[review>0]=0;replace[review>0]=0
        if grow_replacement and replace.any():
            r=grow_replacement
            replace=cv2.dilate(replace,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))
            replace[(review|remove)>0]=0
        report=f"{len(labels)} candidates, {len(anchors)} usable hip pairs. Placement uses mask proximity to estimated pelvis. Review mask is protected."
        return (*(torch.from_numpy(a.astype(np.float32))[None] for a in (remove,replace,review)),bool(remove.any()),bool(replace.any()),report)


NODE_CLASS_MAPPINGS={"LocateAllPlacementCandidates":LocateAll,"PlacementMasks":PlacementMasks}
