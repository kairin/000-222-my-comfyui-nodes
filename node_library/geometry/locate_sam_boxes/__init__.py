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
from PIL import Image, ImageDraw


class LocatePair:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "target_a": ("STRING", {"default": "person"}),
                             "target_b": ("STRING", {"default": "bag"})}}

    RETURN_TYPES = ("BOUNDING_BOX", "BOUNDING_BOX", "IMAGE")
    RETURN_NAMES = ("boxes_a", "boxes_b", "box_preview")
    FUNCTION = "locate"
    CATEGORY = "image/pose"

    def locate(self, image, target_a, target_b):
        if len(image) != 1 or not target_a.strip() or not target_b.strip():
            raise ValueError("Supply one photo and two nonempty target descriptions.")
        source = Image.fromarray(image[0,:,:,:3].detach().cpu().mul(255).round().clamp(0,255).byte().numpy())
        model_dir = str(Path(folder_paths.models_dir) / "detection" / "LocateAnything-3B")
        env = dict(os.environ, PYTHONPATH=os.environ.get("LOCATEANYTHING_LIBS", ""), HF_HUB_OFFLINE="1")
        mm.free_memory(12 * 1024**3, mm.get_torch_device())
        with TemporaryDirectory(prefix="locate-pair-") as tmp:
            path = Path(tmp)
            source.save(path / "input.png")
            (path / "request.json").write_text(json.dumps({"model_dir": model_dir,"targets":[target_a,target_b]}))
            subprocess.run([sys.executable, str(Path(__file__).with_name("ground.py")), tmp],
                           env=env, check=True, timeout=300)
            first, second = json.loads((path / "result.json").read_text())
        draw = ImageDraw.Draw(source)
        for boxes,label,color in [(first,"A","cyan"),(second,"B","yellow")]:
            for box in boxes:
                x,y = box["x"],box["y"]
                draw.rectangle((x,y,x+box["width"]-1,y+box["height"]-1),outline=color,width=3)
                draw.text((x+3,y+3),label,fill=color)
        preview = torch.from_numpy(np.array(source)).float().div(255).unsqueeze(0)
        return first, second, preview


NODE_CLASS_MAPPINGS = {"LocateAnythingPairBoxes": LocatePair}


class SelectPairMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mask_a": ("MASK",), "mask_b": ("MASK",),
                             "selection": (["both", "A only", "B only"],)}}

    RETURN_TYPES = ("MASK",)
    FUNCTION = "select"
    CATEGORY = "mask"

    def select(self, mask_a, mask_b, selection):
        if selection == "both":
            return (torch.maximum(mask_a, mask_b),)
        return (mask_a if selection == "A only" else mask_b,)


NODE_CLASS_MAPPINGS["LocateSelectPairMask"] = SelectPairMask
