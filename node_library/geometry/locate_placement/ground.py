"""Run the pinned NVIDIA image grounder with its isolated Transformers dependencies."""
import json
import math
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

@torch.inference_mode()
def run(directory):
    job = json.loads((directory / "request.json").read_text())
    model_dir = job["model_dir"]
    opts = dict(trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, **opts)
    processor = AutoProcessor.from_pretrained(model_dir, **opts)
    model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa", **opts).eval().to("cuda")
    image = Image.open(directory / "input.png").convert("RGB")
    inference_image = image.copy()
    inference_image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    result = []
    for phrase in job["targets"]:
        text = f"Locate all the instances that match the following description: {phrase}."
        messages = [{"role": "user", "content": [{"type": "image", "image": inference_image},
                                                  {"type": "text", "text": text}]}]
        template = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = processor.process_vision_info(messages)
        inputs = processor(text=[template], images=images, videos=videos, return_tensors="pt").to("cuda")
        response = model.generate(pixel_values=inputs.pixel_values.bfloat16(), input_ids=inputs.input_ids,
                                  attention_mask=inputs.attention_mask, image_grid_hws=inputs.get("image_grid_hws"),
                                  tokenizer=tokenizer, max_new_tokens=1024, use_cache=True, generation_mode="slow",
                                  temperature=0.0, do_sample=False, verbose=False)
        answer = response[0] if isinstance(response, tuple) else response
        boxes = []
        for match in re.finditer(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", answer):
            x1,y1,x2,y2 = map(int,match.groups())
            if 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000:
                x, y = math.floor(x1*image.width/1000), math.floor(y1*image.height/1000)
                boxes.append(dict(x=x,y=y,width=math.ceil(x2*image.width/1000)-x,
                                  height=math.ceil(y2*image.height/1000)-y))
        result.append(boxes)
    (directory / "result.json").write_text(json.dumps(result))

if __name__ == "__main__":
    run(Path(sys.argv[1]))
