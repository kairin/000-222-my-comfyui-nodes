"""Draft target selection only. Input depth previews must be near-white."""

import numpy as np
from PIL import ImageFilter


def graph(source, backend):
    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    image = ["1", 0]
    g = {"1": node("LoadImage", image=source)}
    if backend in ("apple-h", "apple-l"):
        g["2"] = node(
            "DepthPro2Loader",
            model="depthpro2-" + backend[-1],
            precision="auto" if backend == "apple-h" else "bf16",
            device="auto",
        )
        g["3"] = node(
            "DepthPro2Estimate",
            model=["2", 0],
            image=image,
            estimate_focal_length=True,
            focal_length_mm=0.0,
            focal_length_px=0.0,
            max_size=768,
        )
    elif backend == "nested":
        g["2"] = node(
            "DownloadAndLoadDepthAnythingV3Model",
            model="By Use/Depth Estimation/Depth Anything 3 Transformers/DA3NESTED-GIANT-LARGE-1.1/model.safetensors",
            precision="auto",
            attention="sdpa",
        )
        g["3"] = node(
            "DepthAnything_V3",
            da3_model=["2", 0],
            images=image,
            normalization_mode="V2-Style",
            resize_method="resize",
            invert_depth=False,
            keep_model_size=False,
        )
    elif backend == "mono":
        g["2"] = node(
            "LoadDA3Model",
            model_name="By Use/Depth Estimation/Depth Anything 3/depth_anything_3_mono_large.safetensors",
            weight_dtype="default",
        )
        g["4"] = node(
            "DA3Inference",
            da3_model=["2", 0],
            image=image,
            resolution=770,
            resize_method="upper_bound_resize",
            mode="mono",
        )
        g["3"] = node(
            "DA3Render",
            da3_geometry=["4", 0],
            output="depth",
            **{"output.normalization": "v2_style", "output.apply_sky_clip": False},
        )
    elif backend == "v2":
        g["3"] = node(
            "DepthAnythingV2Analysis",
            image=image,
            ckpt_name="depth_anything_v2_vitl.pth",
            resolution=768,
        )
    else:
        raise ValueError("Unknown depth branch")
    g["9"] = node("PreviewImage", images=["3", 0])
    return g


def select(masks, depths):
    """Score separate SAM 'man' detections. Never infer identity from depth."""
    if len(masks) >= 16:
        return None, "candidate cap reached"
    rows = []
    for i, mask in enumerate(masks):
        binary = mask.convert("L").point(lambda v: 255 if v >= 128 else 0)
        area = np.count_nonzero(np.asarray(binary))
        if not area:
            continue
        core = np.asarray(binary.filter(ImageFilter.MinFilter(5))) > 0
        if core.sum() < 64:
            return None, "small or uncertain mask"
        scores = []
        for depth in depths:
            pixels = np.asarray(depth.convert("L").resize(mask.size))[core]
            scores.append(float(np.median(pixels)))
        rows.append((i, area, scores))
    if not rows:
        return None, "no candidate"
    if len(rows) == 1:
        return rows[0][0], "single candidate"
    if not depths:
        return None, "depth needed"
    largest = sorted(rows, key=lambda row: row[1], reverse=True)
    winners = set()
    for j in range(len(depths)):
        ordered = sorted(rows, key=lambda row: row[2][j], reverse=True)
        if ordered[0][2][j] - ordered[1][2][j] < 10:
            if largest[0][1] < 1.25 * largest[1][1]:
                return None, "near tie"
            winners.add(largest[0][0])
        else:
            winners.add(ordered[0][0])
    if len(winners) > 1:
        return None, "depth disagreement"
    winner = winners.pop()
    if winner != largest[0][0]:
        return None, "nearest differs from largest"
    return winner, "depth and area agree"
