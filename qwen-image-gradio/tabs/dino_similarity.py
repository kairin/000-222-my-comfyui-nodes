"""Image similarity tab: how alike a set of images is, by DINOv3 vectors. A cosine-similarity matrix, the most similar
pairs, and a ranking of all images by one chosen image (for finding near-duplicates and sorting a dataset).

The template for a tool module: see tabs/README.md and tabs/yolo26.py. Shared backbone code: tabs/dinov3_model.py.
"""
import csv
import os
import tempfile

import gradio as gr
import numpy as np
import pandas as pd

import ui_style as ui
from tabs import dinov3_model as dm

TAB_ID = "dino_similarity"
TAB_LABEL = "Similarity"

MAX_IMAGES = 100
TOP_PAIRS = 15
THUMB_EDGE = 512   # images are opened at this size: enough for the model (224) and for the ranked gallery


def _column_names(names: list[str], width: int = 22) -> list[str]:
    """Short, unique column names for the matrix table."""
    out, seen = [], {}
    for name in names:
        short = name if len(name) <= width else name[: width - 1] + "…"
        seen[short] = seen.get(short, 0) + 1
        out.append(short if seen[short] == 1 else f"{short} ({seen[short]})")
    return out


def _thumbs(images, names) -> list[str]:
    """Save small JPEG copies for the ranked gallery (one new folder per call); returns their paths."""
    folder = tempfile.mkdtemp(prefix="dino_sim_")
    paths = []
    for i, (img, name) in enumerate(zip(images, names, strict=True)):
        path = os.path.join(folder, f"{i:03d}_{os.path.splitext(name)[0][:60]}.jpg")
        img.save(path, quality=88)
        paths.append(path)
    return paths


def _pairs(sim: np.ndarray, names: list[str], top: int = TOP_PAIRS) -> list[tuple[float, str, str]]:
    """The most similar pairs of different images, most similar first."""
    rows, cols = np.triu_indices(len(names), k=1)
    values = sim[rows, cols]
    order = np.argsort(-values)[:top]
    return [(float(values[k]), names[rows[k]], names[cols[k]]) for k in order]


def dino_similarity(files: list[str] | None, backbone: str = dm.DEFAULT_BACKBONE):
    """Compare images with DINOv3: a cosine-similarity matrix and the most similar pairs.

    Args:
        files: 2 to 100 image files.
        backbone: the DINOv3 model: ViT-S+/16, ViT-B/16 (default), ViT-L/16, ViT-L/16 satellite, ViT-H+/16,
            ConvNeXt tiny, ConvNeXt base or ConvNeXt large; ViT-7B/16 and ViT-7B/16 satellite only where a GPU of
            40 GB or more is free for them (not on a ZeroGPU Space by default).

    Returns:
        The similarity matrix (a table: the first column names the image, then one column per image; 1.0 means the
        same picture), the most similar pairs (one per line: similarity, image, image), a CSV file of the matrix, and
        a status line. A fifth value keeps the vectors for re-ranking in the app (it is not part of the API).
    """
    dm.backbone(backbone)
    images, names, skipped = dm.open_images(files, MAX_IMAGES, min_files=2, long_edge=THUMB_EDGE)
    vectors, secs = dm.embed(backbone, images)
    sim = np.clip(vectors @ vectors.T, -1.0, 1.0)

    cols = _column_names(names)
    matrix = pd.DataFrame(np.round(sim, 3), columns=cols)
    matrix.insert(0, "image", cols)

    pairs = _pairs(sim, names)
    pairs_text = "\n".join(f"{s:.3f}  {a}  <->  {b}" for s, a, b in pairs)

    fd, csv_path = tempfile.mkstemp(suffix=".csv", prefix="dino_similarity_")
    with os.fdopen(fd, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", *names])
        writer.writerows([name, *(f"{v:.4f}" for v in row)] for name, row in zip(names, sim, strict=True))

    best = pairs[0]
    note = f"{dm.short_name(backbone)} | {len(names)} images, closest pair {best[0]:.3f} ({best[1]}, {best[2]})"
    if skipped:
        note += f" | could not read {len(skipped)}: {', '.join(skipped[:3])}"
    state = {"backbone": backbone, "names": names, "vectors": vectors, "thumbs": _thumbs(images, names)}
    return matrix, pairs_text, csv_path, f"{note} | {secs:.1f}s", state


def dino_rank(query: str | None, state: dict | None) -> list[tuple[str, str]]:
    """All images of the last run, most similar to `query` first (no new model run). UI only."""
    if not state or not query or query not in state["names"]:
        return []
    names, vectors = state["names"], state["vectors"]
    sims = vectors @ vectors[names.index(query)]
    return [(state["thumbs"][i], f"{sims[i]:.3f} · {names[i]}") for i in np.argsort(-sims)]


def _query_menu(state: dict | None):
    """After a run: the "Rank by" menu lists the images; the gallery shows the ranking by the first one."""
    if not state:
        return gr.Dropdown(choices=[], value=None), []
    first = state["names"][0]
    return gr.Dropdown(choices=state["names"], value=first), dino_rank(first, state)


DETAILS = f"""
Upload 2 to {MAX_IMAGES} images. Each image becomes one DINOv3 vector; the table shows the cosine similarity of every
pair (1.0 = the same picture). The most similar pairs are listed first, and **Rank by** sorts all images by their
similarity to one of them (no new model run). Near-duplicates (a burst, a small crop or edit) score highest; the
numbers depend on the backbone, so compare images within one backbone. Files Pillow cannot read (HEIC, RAW) are
skipped and named in the result line.

{dm.DETAILS}
"""


def build() -> dict:
    """The Image similarity tab (called inside its gr.Tab). Several images in, no single image input: returns {}."""
    ui.tool_header("Image similarity", "Compare images by DINOv3 vectors: a similarity matrix and the closest pairs.",
                   chips=["DINOv3", "Meta", ("DINOv3 License", "warn")], details=DETAILS)
    state = gr.State(None)
    with gr.Row(equal_height=False):
        with gr.Column():
            files = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                            label=f"Images (2 to {MAX_IMAGES})")
            backbone = gr.Dropdown(dm.choices(), value=dm.DEFAULT_BACKBONE, label="Backbone")
            note = ui.note(dm.backbone_note(dm.DEFAULT_BACKBONE))
            run = ui.run_button("Compare the images")
        with gr.Column():
            matrix = gr.Dataframe(label="Cosine similarity (1 = the same picture)", interactive=False, max_height=420)
            status = ui.status()
            pairs = gr.Textbox(label="Most similar pairs", lines=8, max_lines=16, interactive=False)
            csv_file = gr.File(label="Matrix as CSV", interactive=False)
            ui.label("Rank by one image")
            query = gr.Dropdown(choices=[], label="Rank by", info="Sorts the images by similarity to this one.")
            ranked = gr.Gallery(label="Most similar first", columns=5, height=420, object_fit="contain",
                                interactive=False)

    backbone.change(dm.backbone_note, backbone, note, api_visibility="private")
    run.click(dino_similarity, [files, backbone], [matrix, pairs, csv_file, status, state]).success(
        _query_menu, state, [query, ranked], api_visibility="private")
    query.input(dino_rank, [query, state], ranked, api_visibility="private")
    return {}
