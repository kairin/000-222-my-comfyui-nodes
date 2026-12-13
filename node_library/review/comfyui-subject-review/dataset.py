"""Candidate plans and reviewed character dataset exports for ComfyUI."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory

from . import nude_region_proposals

import cv2
import folder_paths
import numpy as np
from PIL import Image, ImageDraw
import torch


VIEWS = (
    ("000-front", "front view"), ("035-front-right", "front-right three-quarter view"),
    ("070-right-oblique", "near-right profile"), ("090-right", "right profile"),
    ("135-rear-right", "rear-right three-quarter view"), ("180-rear", "back view"),
    ("225-rear-left", "rear-left three-quarter view"), ("270-left", "left profile"),
    ("290-left-oblique", "near-left profile"), ("325-front-left", "front-left three-quarter view"),
)
POSES = (
    ("reference-pose", "a stance matching the reference pose"),
    ("neutral-stance", "a comfortable neutral standing posture with shoulders relaxed"),
    ("weight-shift", "a standing pose with a slight, natural weight shift"),
    ("short-step", "a natural small step with balanced body weight"),
    ("easy-arm-bend", "an easy bend of one arm, with the other at rest"),
)
IMAGE_SUFFIX = {".png", ".jpg", ".jpeg", ".webp"}


def token_for(value):
    token = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip()).strip("-_")[:70]
    if not token:
        raise ValueError("Enter a subject token for the dataset.")
    return token


def raw(frame):
    return (frame.detach().cpu()[..., :3].clamp(0, 1).numpy()*255).round().astype(np.uint8)


def lines(listing):
    return [x.strip() for x in listing.splitlines() if x.strip() and not x.lstrip().startswith("#")]


class SubjectCandidatePlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "profile": ("STRING", {"forceInput": True}),
            "subject_token": ("STRING", {"default": "subject"}),
            "count": ("INT", {"default": 50, "min": 1, "max": 50}),
            "seed": ("INT", {"default": 203084, "min": 0, "max": 2**53 - 51}),
        }}
    RETURN_TYPES = ("STRING", "INT", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "seed", "filename_prefix", "planned_views")
    OUTPUT_IS_LIST = (True, True, True, False)
    FUNCTION = "plan"
    CATEGORY = "image/subject review"

    def plan(self, profile, subject_token, count, seed):
        subject = token_for(subject_token)
        batch = sha256(f'{subject}\n{seed}\n{profile}'.encode()).hexdigest()[:12]
        names, prompts, seeds = [], [], []
        for i, (pose_key, pose) in enumerate(POSES):
            for j, (view_key, angle) in enumerate(VIEWS):
                if len(names) == count:
                    break
                k = i * len(VIEWS) + j + 1
                names.append(f"Subject-Candidates/{subject}/{batch}/{k:02d}-{view_key}-{pose_key}")
                prompts.append(
                    f"Create a full-body photograph of the exact person in the original reference <image1>, seen in {angle}, "
                    f"in {pose}. Match the original face and glasses using close-up <image2>. Preserve the source build, proportions, and clothing. "
                    "Represent the parts visible from the requested view with coherent joints, hands, and feet. Respect natural occlusion. "
                    "If the reference is cropped, use the approved brief to guide plausible proportions and keep unknown details neutral. "
                    "Apply the requested change as written in the brief. Preserve all visible anatomy outside that edit, including its shape and proportions. Frame the entire subject on a plain neutral background. "
                    f"Approved subject brief: {profile}"
                )
                seeds.append(seed + k - 1)
        return prompts, seeds, names, f"{len(names)} candidates · " + names[0].rsplit("/", 1)[0]


def output_dir():
    return Path(folder_paths.get_output_directory()).resolve()


def output_path(name):
    normalized = PurePosixPath(name)
    if normalized.is_absolute() or ".." in normalized.parts or normalized.suffix.lower() not in IMAGE_SUFFIX:
        raise ValueError("Enter a valid output-relative image path for each selected photo.")
    path = (output_dir()/normalized).resolve()
    if not path.is_relative_to(output_dir()) or not path.is_file():
        raise ValueError(f"Missing approved image: {name}")
    return path


class SubjectDatasetLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"selected_files": ("STRING", {"multiline": True, "default": ""})},
                "optional": {"original_source": ("IMAGE",)}}
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("review_images", "file_names_json")
    FUNCTION = "load"
    CATEGORY = "image/subject review"

    def load(self, selected_files, original_source=None):
        names = list(dict.fromkeys(lines(selected_files)))
        if not names:
            raise ValueError("List the output-relative paths of the chosen photos, one per line.")
        if len(names) > 50:
            raise ValueError("Review up to 50 photos per export.")
        if "@source" in names and original_source is None:
            raise ValueError("Connect the original source image to review @source.")
        paths = [None if name == "@source" else output_path(name) for name in names]

        def read(path):
            if path is None:
                return raw(original_source[0])
            with Image.open(path) as image:
                return np.array(image.convert("RGB"), copy=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            frames = list(pool.map(read, paths))
        if len({frame.shape for frame in frames}) != 1:
            raise ValueError("For aligned review, use images of the same dimensions within one export batch.")
        image = torch.from_numpy(np.stack(frames)).float().div_(255.0)
        return image, json.dumps(names, ensure_ascii=True)


def batch_boxes(bboxes, count):
    if isinstance(bboxes, dict):
        return [[bboxes]] if count == 1 else []
    if count == 1 and bboxes and isinstance(bboxes[0], dict):
        return [bboxes]
    return bboxes or []


def contours(mask):
    segments, _ = cv2.findContours(np.ascontiguousarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not segments:
        return []
    main = max(segments, key=cv2.contourArea)
    if cv2.contourArea(main) < 16:
        return []
    points = cv2.approxPolyDP(main, 1.25, True).reshape(-1, 2)
    h, w = mask.shape
    return [[float(x)/w, float(y)/h] for x, y in points] if len(points) >= 3 else []


def as_polygon(points):
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("A polygon needs at least three normalized [x,y] points.")
    for point in points:
        if (not isinstance(point, list) or len(point) != 2
                or not all(isinstance(k, (int, float)) and math.isfinite(k) and 0 <= k <= 1 for k in point)):
            raise ValueError("Polygon coordinates must be finite and between 0 and 1.")
    if cv2.contourArea(np.asarray(points, dtype=np.float32)) <= 0.00001:
        raise ValueError("The reviewed polygon has zero or negligible area.")
    return points


def rect_to_box(box, width, height):
    x1=max(0,min(float(box["x"]),width))/width
    y1=max(0,min(float(box["y"]),height))/height
    x2=max(0,min(float(box["x"]+box["width"]),width))/width
    y2=max(0,min(float(box["y"]+box["height"]),height))/height
    return [x1,y1,x2,y2]


def validate_box(box):
    if not isinstance(box,list) or len(box)!=4 or not all(
        isinstance(k,(int,float)) and math.isfinite(k) and 0<=k<=1 for k in box
    ) or box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError("Box must be normalized [left, top, right, bottom] with positive size.")
    return box


def box_for_polygon(poly):
    x,y=zip(*poly)
    return [min(x),min(y),max(x),max(y)]


def parse_corrections(value):
    if not value.strip():
        return {}
    result=json.loads(value)
    if not isinstance(result,dict) or not all(isinstance(v,dict) for v in result.values()):
        raise ValueError("Corrections must be a JSON object keyed by the exact image paths.")
    return result


def prepare_labels(images, masks, bboxes, names, fixes):
    boxes=batch_boxes(bboxes,len(images))
    for i,name in enumerate(names):
        fix=fixes.get(name,{})
        height,width=images[i].shape[:2]
        people=boxes[i] if i<len(boxes) else []
        poly=as_polygon(fix["polygon"]) if "polygon" in fix else (
             contours(masks[i].detach().cpu().numpy()>0.5) if len(people)==1 and i<len(masks) else [])
        if "box" in fix:
            box=validate_box(fix["box"])
        elif "polygon" in fix:
            box=box_for_polygon(poly)
        else:
            box=rect_to_box(people[0],width,height) if len(people)==1 else None
        if box and (box[2]<=box[0] or box[3]<=box[1]):
            box=None
        if poly and box and intersection_over_box(box,box_for_polygon(poly)) < .55:
            raise ValueError(f"Box and mask disagree for {name}. Review the labels or correct both.")
        yield name,fix,box,poly,len(people)


def intersection_over_box(a,b):
    area = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area / max(1e-12,(b[2]-b[0])*(b[3]-b[1]))


def reviewed_regions(name, override):
    parts=[]
    for region in override.get("regions",[]):
        label=region["label"].strip().lower().replace(" ","_")
        if not re.fullmatch("[a-z0-9_-]+",label) or label=="person":
            raise ValueError(f"Invalid manually reviewed region label: {label!r}")
        polygon=as_polygon(region["polygon"]) if "polygon" in region else None
        part_box=validate_box(region["box"]) if "box" in region else box_for_polygon(polygon)
        if polygon and intersection_over_box(part_box,box_for_polygon(polygon)) < .55:
            raise ValueError(f"Part box and polygon disagree for {name}.")
        parts.append({"label":label,"box":part_box,"polygon":polygon})
    return parts


class SubjectDatasetReview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"masks":("MASK",),"boxes":("BOUNDING_BOX",),
                            "file_names_json":("STRING",{"forceInput":True}),
                            "corrections":("STRING",{"forceInput":True})}}
    RETURN_TYPES=("IMAGE","STRING","STRING")
    RETURN_NAMES=("labeled_previews","annotation_report","optional_region_proposals_json")
    FUNCTION="review"
    CATEGORY="image/subject review"

    def review(self,images,masks,boxes,file_names_json,corrections):
        names=json.loads(file_names_json)
        result=[]; notes=[]; proposals={}
        for i,(name,override,box,poly,count) in enumerate(prepare_labels(images,masks,boxes,names,parse_corrections(corrections))):
            frame=Image.fromarray(raw(images[i]))
            d=ImageDraw.Draw(frame)
            w,h=frame.size
            if poly:
                xy=[(round(x*w),round(y*h)) for x,y in poly]
                d.line([*xy,xy[0]],fill="#75deff",width=3)
            if box:
                x,y,r,b=box
                d.rectangle((x*w,y*h,r*w,b*h),outline="#4affae",width=3)
            regions=[]
            for hit in nude_region_proposals(raw(images[i]), 0.35):
                x,y,r,b=rect_to_box(dict(zip(("x","y","width","height"),hit["box"],strict=True)),w,h)
                if r<=x or b<=y:
                    continue
                label=hit["class"].lower()
                regions.append({"label":label,"box":[round(k,5) for k in (x,y,r,b)]})
                d.rectangle((x*w,y*h,r*w,b*h),outline="#fab268",width=2)
                d.text((x*w+2,y*h+2),label,fill="#fab268",stroke_width=1,stroke_fill="black")
            if regions:
                proposals[name]={"regions":regions}
            for region in reviewed_regions(name, override):
                x,y,r,b=region["box"]
                d.rectangle((x*w,y*h,r*w,b*h),outline="#df99ff",width=3)
                d.text((x*w+3,y*h+3),region["label"],fill="#df99ff",stroke_width=1,stroke_fill="black")
                if region["polygon"]:
                    path=[(px*w,py*h) for px,py in region["polygon"]]
                    d.line([*path,path[0]],fill="#df99ff",width=2)
            d.text((12,12),f"{i+1:02d} {Path(name).name}",fill="white",stroke_width=2,stroke_fill="black")
            result.append(torch.from_numpy(np.array(frame)).float()/255)
            notes.append(f'{i+1:02d} {name} · {"box and mask ready for review" if box and poly else f"needs manual annotation ({count} person detections)"}')
        return torch.stack(result), "\n".join(notes), json.dumps(proposals,ensure_ascii=False,indent=2)


def write_yolo(path,values):
    path.write_text("0 "+" ".join(f"{v:.6f}" for v in values)+"\n")


class SubjectDatasetExport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "images":("IMAGE",),"masks":("MASK",),"boxes":("BOUNDING_BOX",),"original_source":("IMAGE",),
            "file_names_json":("STRING",{"forceInput":True}),"corrections":("STRING",{"forceInput":True}),
            "subject_token":("STRING",{"forceInput":True}),"caption":("STRING",{"forceInput":True}),
        }}
    RETURN_TYPES=("STRING",)
    RETURN_NAMES=("export_receipt",)
    FUNCTION="export"
    CATEGORY="image/subject review"

    def export(self,images,masks,boxes,original_source,file_names_json,corrections,subject_token,caption):
        names=json.loads(file_names_json)
        fix=parse_corrections(corrections)
        labels=list(prepare_labels(images,masks,boxes,names,fix))
        subject=token_for(subject_token)
        group=sha256(raw(original_source[0]).tobytes()).hexdigest()
        split="val" if int(group[:8],16)%5==0 else "train"
        useful=[]
        seen=set()
        for i,(name,override,box,poly,count) in enumerate(labels):
            if not box or not poly:
                raise ValueError(f"{name} lacks a verified person box or mask. Correct the labels or remove it from the approved list.")
            pix=raw(images[i])
            digest=sha256(pix.tobytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            desc=" ".join(str(override.get("caption",caption)).split())[:1400]
            parts=reviewed_regions(name, override)
            useful.append((name,box,poly,digest,desc,parts,i))

        stamp=sha256(json.dumps([subject,group,[row[:6] for row in useful]],sort_keys=True).encode()).hexdigest()[:16]
        parent=output_dir()/"Subject-Datasets"/subject
        parent.mkdir(parents=True,exist_ok=True)
        destination=parent/stamp
        if destination.exists():
            return (f"Existing approved export: {destination}",)
        classes=["person", "equine_shaped_penis"]
        classes.extend(sorted({r["label"] for row in useful for r in row[5]} - set(classes)))
        class_id={label:i for i,label in enumerate(classes)}
        with TemporaryDirectory(prefix=".stage-",dir=parent) as staging:
            stage=Path(staging)/"ready"
            for train_type in ("yolo-detect","yolo-segment"):
                for kind in ("images","labels"):
                    for folder in ("train","val"):
                        (stage/train_type/kind/folder).mkdir(parents=True,exist_ok=True)
                (stage/train_type/"data.yaml").write_text(
                    f"path: {destination / train_type}\ntrain: images/train\nval: images/val\nnames:\n"
                    +"".join(f"  {i}: {name}\n" for i,name in enumerate(classes)))
            lora=stage/"lora"/split
            lora.mkdir(parents=True)
            records=[]
            for name,box,poly,digest,desc,parts,i in useful:
                stem=digest[:24]
                picture=lora/(stem+".png")
                Image.fromarray(raw(images[i])).save(picture)
                (lora/(stem+".txt")).write_text(subject+(f", {desc}" if desc else "")+"\n",encoding="utf-8")
                for train_type in ("yolo-detect","yolo-segment"):
                    # Images are identical in both datasets. Hard links keep one local copy.
                    (stage/train_type/"images"/split/(stem+".png")).hardlink_to(picture)
                x,y,r,b=box
                write_yolo(stage/"yolo-detect"/"labels"/split/(stem+".txt"),[(x+r)/2,(y+b)/2,r-x,b-y])
                write_yolo(stage/"yolo-segment"/"labels"/split/(stem+".txt"),[v for pair in poly for v in pair])
                det=stage/"yolo-detect"/"labels"/split/(stem+".txt")
                seg=stage/"yolo-segment"/"labels"/split/(stem+".txt")
                for part in parts:
                    index=class_id[part["label"]]
                    px,py,pr,pb=part["box"]
                    xywh=[(px+pr)/2,(py+pb)/2,pr-px,pb-py]
                    with det.open("a") as f:
                        f.write(str(index)+" "+" ".join(f"{v:.6f}" for v in xywh)+"\n")
                    if part["polygon"]:
                        with seg.open("a") as f:
                            f.write(str(index)+" "+" ".join(f"{v:.6f}" for pt in part["polygon"] for v in pt)+"\n")
                records.append({"approved_regions":parts,"source_group":group,"split":split,"file":name,"export_id":stem,
                   "sha256_pixels":digest,"bbox_xyxy_normalized":box,"person_polygon_normalized":poly,
                   "caption":desc,"synthetic_candidate":name.startswith("Subject-Candidates/")})
            (stage/"manifest.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n")
            try:
                stage.rename(destination)
            except FileExistsError:
                if not (destination/"manifest.json").exists():
                    raise
        return (f"Exported {len(records)} approved photos and aligned labels to {destination}. "
                f"All variants of this source stay in {split}. Combine exports from more independent sources before training.",)


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in
    (SubjectCandidatePlan,SubjectDatasetLoad,SubjectDatasetReview,SubjectDatasetExport)}
