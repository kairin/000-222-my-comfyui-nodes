"""Photo culling tab: group near-duplicate photos (DINOv3 vectors, average-linkage clustering on cosine distance), score
each photo for sharpness and exposure, and mark one keeper per group. Moving the threshold regroups the same photos
without running the model again. Inspired by the photo-culling Space of Jayasurya23 (no blink scoring here).

The template for a tool module: see tabs/README.md and tabs/yolo26.py. Shared backbone code: tabs/dinov3_model.py.
"""
import csv
import json
import os
import tempfile
import time

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

import ui_style as ui
from tabs import dinov3_model as dm

TAB_ID = "photo_cull"
TAB_LABEL = "Culling"

MAX_PHOTOS = 200
PROXY_EDGE = 512           # photos are opened at this long edge: the sharpness proxy, the model input, the gallery
THRESHOLD_RANGE = (0.02, 0.60)
DARK, BRIGHT = 5, 250      # grey levels counted as clipped shadows / highlights
WEIGHTS = {"centre_sharpness": 0.55, "sharpness": 0.15, "exposure": 0.30}


def _measure(img) -> dict:
    """Sharpness and exposure of one photo, from its grayscale proxy (long edge 512).

    sharpness: variance of the Laplacian of the whole frame; centre_sharpness: the same on the centre half (where the
    subject usually is: background texture inflates the whole-frame number); exposure: 0 to 1, lower for clipped
    shadows or highlights and for a mean far from mid-grey.
    """
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    centre = gray[h // 4: h - h // 4, w // 4: w - w // 4]
    clipped = float(np.mean((gray < DARK) | (gray > BRIGHT)))
    balance = 1.0 - abs(float(gray.mean()) / 255.0 - 0.5) * 2.0
    return {"sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "centre_sharpness": float(cv2.Laplacian(centre, cv2.CV_64F).var()),
            "exposure": (1.0 - clipped) * (0.5 + 0.5 * balance)}


def _norm(values: np.ndarray) -> np.ndarray:
    """Min-max within a group (sharpness only compares within near-identical frames); one value or all equal -> 1."""
    span = float(np.ptp(values))
    return np.ones_like(values) if len(values) == 1 or span < 1e-9 else (values - values.min()) / span


def _clusters(vectors: np.ndarray, threshold: float) -> np.ndarray:
    """A group label per photo: average-linkage clustering on cosine distance, cut at `threshold`."""
    if len(vectors) == 1:
        return np.zeros(1, dtype=int)
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                   distance_threshold=float(threshold)).fit_predict(vectors)


def _groups(state: dict, threshold: float) -> list[dict]:
    """Cluster, score and pick a keeper per group. Groups with several photos come first, largest first."""
    labels = _clusters(state["vectors"], threshold)
    metrics = state["metrics"]
    groups = []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        cols = {k: np.array([metrics[i][k] for i in idx]) for k in WEIGHTS}
        score = sum(w * (cols[k] if k == "exposure" else _norm(cols[k])) for k, w in WEIGHTS.items())
        members = [int(i) for i in idx[np.argsort(-score)]]   # best first
        groups.append({"members": members, "keeper": members[0],
                       "score": {int(i): float(s) for i, s in zip(idx, score, strict=True)}})
    groups.sort(key=lambda g: (-len(g["members"]), min(g["members"])))
    return groups


def _outputs(state: dict, threshold: float, prefix: str):
    """Everything the tab shows for one grouping: keepers, groups, table, summary files, status."""
    t = time.perf_counter()
    groups = _groups(state, threshold)
    names, thumbs, metrics = state["names"], state["thumbs"], state["metrics"]
    keepers, by_group, rows, summary = [], [], [], []
    for g_id, g in enumerate(groups, start=1):
        size = len(g["members"])
        k = g["keeper"]
        keepers.append((thumbs[k], f"G{g_id} · {size} photo{'s' if size > 1 else ''} · {names[k]}"))
        members = []
        for i in g["members"]:
            mark = "★ keeper" if i == k else "other"
            by_group.append((thumbs[i], f"G{g_id} · {mark} · {names[i]}"))
            row = {"group": g_id, "group_size": size, "file": names[i], "keeper": i == k,
                   "score": round(g["score"][i], 3), "sharpness": round(metrics[i]["sharpness"], 1),
                   "centre_sharpness": round(metrics[i]["centre_sharpness"], 1),
                   "exposure": round(metrics[i]["exposure"], 3)}
            rows.append(row)
            members.append(row)
        summary.append({"group": g_id, "size": size, "keeper": names[k], "members": members})
    table = pd.DataFrame(rows)[["group", "file", "keeper", "score", "sharpness", "centre_sharpness", "exposure"]]

    folder = tempfile.mkdtemp(prefix="photo_cull_")
    csv_path, json_path = os.path.join(folder, "photo_cull.csv"), os.path.join(folder, "photo_cull.json")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w") as f:
        json.dump({"backbone": state["backbone"], "repo": dm.BACKBONES[state["backbone"]].repo,
                   "threshold": round(float(threshold), 3), "photos": len(names), "groups": summary,
                   "skipped": state["skipped"], "weights": WEIGHTS}, f, indent=1)

    sets = sum(1 for g in groups if len(g["members"]) > 1)
    in_sets = sum(len(g["members"]) for g in groups if len(g["members"]) > 1)
    status = (f"{dm.short_name(state['backbone'])} | {len(names)} photos -> {len(groups)} groups, "
              f"{sets} near-duplicate sets ({in_sets} photos), {len(groups)} keepers at {threshold:.2f} | "
              f"{prefix}group {time.perf_counter() - t:.1f}s")
    if state["skipped"]:
        status += f" | could not read {len(state['skipped'])}: {', '.join(state['skipped'][:3])}"
    return keepers, by_group, table, [csv_path, json_path], status


def photo_cull(files: list[str] | None, backbone: str = dm.DEFAULT_BACKBONE, threshold: float = 0.15,
               progress=gr.Progress()):
    """Group near-duplicate photos and pick the best of each group (sharpest, best exposed).

    Args:
        files: up to 200 photos (JPEG, PNG, WebP ...).
        backbone: the DINOv3 model: ViT-S+/16, ViT-B/16 (default), ViT-L/16, ViT-L/16 satellite, ViT-H+/16,
            ConvNeXt tiny, ConvNeXt base or ConvNeXt large.
        threshold: the grouping distance (cosine distance, 0.02 to 0.6): photos closer than this on average are one
            group. Higher makes bigger groups. About 0.15 for the ViTs, 0.12 for the ConvNeXts.
        progress: (set by Gradio) a progress bar while the photos are opened and measured.

    Returns:
        The keepers (one per group, a captioned gallery), all photos by group (captioned "G<n> · ★ keeper" or
        "G<n> · other"), a table (group, file, keeper, score, sharpness, centre sharpness, exposure), the summary as
        CSV and JSON files, and a status line. A sixth value keeps the vectors so that moving the threshold regroups
        without a new model run (it is not part of the API).
    """
    dm.backbone(backbone)
    lo, hi = THRESHOLD_RANGE
    if not lo <= float(threshold) <= hi:
        raise gr.Error(f"The threshold must be between {lo} and {hi}.")
    progress(0, desc="Opening the photos")
    images, names, skipped = dm.open_images(files, MAX_PHOTOS, long_edge=PROXY_EDGE, what="photos")
    progress(0.3, desc="Measuring sharpness and exposure")
    metrics = [_measure(img) for img in images]
    folder = tempfile.mkdtemp(prefix="photo_cull_thumbs_")
    thumbs = []
    for i, (img, name) in enumerate(zip(images, names, strict=True)):
        thumbs.append(os.path.join(folder, f"{i:03d}_{os.path.splitext(name)[0][:60]}.jpg"))
        img.save(thumbs[-1], quality=85)
    progress(0.5, desc=f"Embedding {len(images)} photos ({dm.short_name(backbone)})")
    vectors, secs = dm.embed(backbone, images)
    state = {"backbone": backbone, "names": names, "thumbs": thumbs, "metrics": metrics, "vectors": vectors,
             "skipped": skipped}
    return (*_outputs(state, threshold, f"embed {secs:.1f}s, "), state)


def _regroup(threshold: float, state: dict | None):
    """The threshold moved: regroup the last photos with their stored vectors (no model run). UI only."""
    if not state:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), "Ready. Run the tool first; then the threshold regroups."
    return _outputs(state, threshold, "regrouped, no new embedding, ")


def _backbone_changed(key: str):
    """A new backbone: its note and its default threshold."""
    return dm.backbone_note(key), dm.BACKBONES[key].threshold if key in dm.BACKBONES else gr.skip()


DETAILS = f"""
Upload up to {MAX_PHOTOS} photos. Each photo becomes a DINOv3 vector; photos whose vectors are close (cosine
distance, average linkage) form a group: bursts, retakes and small reframings of the same scene. In each group the
**keeper** is the best-scored photo: {int(WEIGHTS['centre_sharpness'] * 100)} % sharpness of the centre half,
{int(WEIGHTS['sharpness'] * 100)} % sharpness of the whole frame (both the variance of the Laplacian on a 512 px
grayscale copy, compared within the group), {int(WEIGHTS['exposure'] * 100)} % exposure (fewer clipped shadows and
highlights, a mean nearer mid-grey). A photo alone is its own keeper. Nothing is deleted: download the summary (CSV or
JSON) and act on it.

**Threshold:** higher makes bigger groups. The defaults (0.15 for the ViTs, 0.12 for the ConvNeXts and the satellite
model) are first guesses for whole-batch grouping, not measured on these backbones: move the slider and look; it
regroups at once without running the model again. Only the embedding uses the GPU; grouping and scoring run on the
CPU. No blink or face check. Files Pillow cannot read (HEIC, RAW) are skipped and named in the result line.

{dm.DETAILS}
"""


def build() -> dict:
    """The Photo culling tab (called inside its gr.Tab). A batch of photos in, no single image input: returns {}."""
    ui.tool_header("Photo culling", "Group near-duplicate photos and keep the sharpest, best-exposed of each group.",
                   chips=["DINOv3", "Meta", "scikit-learn", ("DINOv3 License", "warn")], details=DETAILS)
    state = gr.State(None)
    default = dm.BACKBONES[dm.DEFAULT_BACKBONE].threshold
    with gr.Row(equal_height=False):
        with gr.Column():
            files = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                            label=f"Photos (up to {MAX_PHOTOS})")
            with gr.Group():
                backbone = gr.Dropdown(dm.choices(), value=dm.DEFAULT_BACKBONE, label="Backbone")
                threshold = gr.Slider(*THRESHOLD_RANGE, value=default, step=0.01, label="Grouping threshold",
                                      info="Higher makes bigger groups. Moving it regroups without a new model run.")
            note = ui.note(dm.backbone_note(dm.DEFAULT_BACKBONE))
            run = ui.run_button("Group and pick keepers")
        with gr.Column():
            keepers = gr.Gallery(label="Keepers (one per group)", columns=4, height=460, object_fit="contain",
                                 interactive=False)
            status = ui.status()
            groups = gr.Gallery(label="All photos by group", columns=5, height=460, object_fit="contain",
                                interactive=False)
            table = gr.Dataframe(label="Groups and scores", interactive=False, max_height=360)
            summary = gr.File(label="Summary (CSV and JSON)", file_count="multiple", interactive=False)

    backbone.change(_backbone_changed, backbone, [note, threshold], api_visibility="private")
    outputs = [keepers, groups, table, summary, status]
    run.click(photo_cull, [files, backbone, threshold], [*outputs, state])
    threshold.release(_regroup, [threshold, state], outputs, api_visibility="private")
    return {}
