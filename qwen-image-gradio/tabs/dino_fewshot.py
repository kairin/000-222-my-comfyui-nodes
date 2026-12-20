"""Few-shot classify tab: define up to 6 classes by a few example images each, then sort new images into them. Each
image is compared (cosine similarity of DINOv3 vectors) with the mean vector of each class; a softmax at temperature
0.05 turns the similarities into scores. No training: change the examples and run again.

The template for a tool module: see tabs/README.md and tabs/yolo26.py. Shared backbone code: tabs/dinov3_model.py.
"""
import gradio as gr
import numpy as np
import pandas as pd

import ui_style as ui
from tabs import dinov3_model as dm
from tabs.common import path_of

TAB_ID = "dino_fewshot"
TAB_LABEL = "Few-shot"
TAKES_IMAGE = True   # a sent image goes to its image input

MAX_CLASSES = 6
SHOWN_CLASSES = 3      # class slots shown open; the rest are under "More classes"
MAX_EXAMPLES = 24      # per class
MAX_BATCH = 100        # extra images to sort in one run
TEMPERATURE = 0.05
EDGE = 320             # images are opened at this size (the model sees 224; the batch gallery shows these)


def _classes(names_and_examples) -> list[tuple[str, list]]:
    """The usable classes: (name, example files). A class needs examples; an unnamed one is called "class N"."""
    out = []
    for i in range(MAX_CLASSES):
        name, examples = names_and_examples[2 * i], names_and_examples[2 * i + 1]
        files = [f for f in (examples or []) if path_of(f)]
        name = (name or "").strip()
        if not files:
            if name:
                raise gr.Error(f"Class {i + 1} ({name}) has no example images: add a few, or clear its name.")
            continue
        if len(files) > MAX_EXAMPLES:
            raise gr.Error(f"Class {i + 1}: at most {MAX_EXAMPLES} examples ({len(files)} were added).")
        out.append((name or f"class {i + 1}", files))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise gr.Error("Two classes have the same name: give each class its own name.")
    if len(out) < 2:
        raise gr.Error("Define at least 2 classes, each with a name and a few example images.")
    return out


def _scores(query: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Softmax (temperature 0.05) over the cosine similarities of each query to each class centroid: [Q, C]."""
    logits = (query @ centroids.T) / TEMPERATURE
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)


def dino_fewshot(query: str | None, backbone: str = dm.DEFAULT_BACKBONE, top_k: float = 3,
                 name_1: str = "", examples_1: list[str] | None = None,
                 name_2: str = "", examples_2: list[str] | None = None,
                 name_3: str = "", examples_3: list[str] | None = None,
                 name_4: str = "", examples_4: list[str] | None = None,
                 name_5: str = "", examples_5: list[str] | None = None,
                 name_6: str = "", examples_6: list[str] | None = None,
                 batch: list[str] | None = None):
    """Classify images into classes defined by a few examples each (DINOv3 vectors, nearest class mean).

    Args:
        query: the image to classify (or leave empty and use `batch`).
        backbone: the DINOv3 model: ViT-S+/16, ViT-B/16 (default), ViT-L/16, ViT-L/16 satellite, ViT-H+/16,
            ConvNeXt tiny, ConvNeXt base or ConvNeXt large; ViT-7B/16 and ViT-7B/16 satellite only where a GPU of
            40 GB or more is free for them (not on a ZeroGPU Space by default).
        top_k: how many classes to show for the query (1 to 6).
        name_1: the name of class 1. A class with examples but no name is called "class N".
        examples_1: 1 to 24 example images of class 1.
        name_2: the name of class 2.
        examples_2: example images of class 2.
        name_3: the name of class 3 (optional).
        examples_3: example images of class 3.
        name_4: the name of class 4 (optional).
        examples_4: example images of class 4.
        name_5: the name of class 5 (optional).
        examples_5: example images of class 5.
        name_6: the name of class 6 (optional).
        examples_6: example images of class 6.
        batch: more images to sort into the classes (up to 100, optional).

    Returns:
        The query's top classes with scores (softmax over cosine similarity to each class mean, temperature 0.05; an
        empty result if there is no query), the batch images sorted by class (captioned gallery), a table of the
        batch (image, class, score, runner-up, its score), and a status line.
    """
    dm.backbone(backbone)
    classes = _classes([name_1, examples_1, name_2, examples_2, name_3, examples_3,
                        name_4, examples_4, name_5, examples_5, name_6, examples_6])
    if not path_of(query) and not batch:
        raise gr.Error("Add an image to classify (or several under 'More images to sort').")

    images, counts, skipped = [], [], []
    for name, files in classes:
        imgs, _, bad = dm.open_images(files, MAX_EXAMPLES, long_edge=EDGE, what=f"examples of {name}")
        images += imgs
        counts.append(len(imgs))
        skipped += bad
    n_examples = len(images)
    if path_of(query):
        images += dm.open_images([query], 1, long_edge=EDGE, what="an image to classify")[0]
    batch_images, batch_names = [], []
    if batch:
        batch_images, batch_names, bad = dm.open_images(batch, MAX_BATCH, long_edge=EDGE, what="images to sort")
        skipped += bad
        images += batch_images

    vectors, secs = dm.embed(backbone, images)   # one GPU call for the examples and every image to classify

    centroids, start = [], 0
    for n in counts:
        mean = vectors[start:start + n].mean(axis=0)
        centroids.append(mean / max(np.linalg.norm(mean), 1e-8))
        start += n
    centroids = np.stack(centroids)
    class_names = [name for name, _ in classes]
    queries = vectors[n_examples:]
    probs = _scores(queries, centroids) if len(queries) else np.zeros((0, len(classes)))

    k = int(max(1, min(int(top_k), len(classes))))
    label, notes = {}, []
    if path_of(query):
        p = probs[0]
        label = {class_names[i]: float(p[i]) for i in np.argsort(-p)[:k]}
        best = int(np.argmax(p))
        notes.append(f"image: {class_names[best]} {p[best]:.2f}")
        probs = probs[1:]

    rows, gallery = [], []
    if len(batch_names):
        order = np.argsort(-probs, axis=1)
        for i, name in enumerate(batch_names):
            first, second = int(order[i, 0]), int(order[i, 1])
            rows.append([name, class_names[first], round(float(probs[i, first]), 3),
                         class_names[second], round(float(probs[i, second]), 3)])
        for i in sorted(range(len(batch_names)), key=lambda j: (int(order[j, 0]), -probs[j, order[j, 0]])):
            gallery.append((batch_images[i], f"{rows[i][1]} · {rows[i][2]:.2f} · {batch_names[i]}"))
        tally = pd.Series([r[1] for r in rows]).value_counts()
        notes.append(f"{len(rows)} sorted: " + ", ".join(f"{c} {n}" for c, n in tally.items()))
    table = pd.DataFrame(rows, columns=["image", "class", "score", "runner-up", "runner-up score"])

    status = (f"{dm.short_name(backbone)} | {len(classes)} classes ({n_examples} examples) | "
              f"{' | '.join(notes)}")
    if skipped:
        status += f" | could not read {len(skipped)}: {', '.join(skipped[:3])}"
    return label, gallery, table, f"{status} | {secs:.1f}s"


DETAILS = f"""
Give each class a name and a few example images (1 to {MAX_EXAMPLES}; 3 to 10 varied ones work well), at least 2
classes and up to {MAX_CLASSES}. Each image becomes a DINOv3 vector; a class is the mean of its examples' vectors. An
image to classify is compared with each class mean (cosine similarity) and the similarities become scores with a
softmax at temperature {TEMPERATURE} (the scores add up to 1, so they say which class is nearest, not how sure the
model is that the image belongs to any class). **More images to sort** classifies up to {MAX_BATCH} images in the same
run, shown grouped by class. Every run embeds the examples again (one GPU call for everything).

{dm.DETAILS}
"""


def _class_slot(i: int):
    with gr.Group():
        name = gr.Textbox(label=f"Class {i} name", placeholder="for example: portrait", max_lines=1)
        examples = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                           label=f"Class {i} examples (1 to {MAX_EXAMPLES})")
    return [name, examples]


def build() -> dict:
    """The Few-shot classify tab (called inside its gr.Tab). Returns {"image_in": ...} (the image to classify)."""
    ui.tool_header("Few-shot classify", "Define classes by a few examples each; sort new images into them.",
                   chips=["DINOv3", "Meta", "no training", ("DINOv3 License", "warn")], details=DETAILS)
    slots = []
    with gr.Row(equal_height=False):
        with gr.Column():
            backbone = gr.Dropdown(dm.choices(), value=dm.DEFAULT_BACKBONE, label="Backbone")
            note = ui.note(dm.backbone_note(dm.DEFAULT_BACKBONE))
            ui.label("Classes")
            for i in range(1, SHOWN_CLASSES + 1):
                slots += _class_slot(i)
            with gr.Accordion(f"More classes (up to {MAX_CLASSES})", open=False):
                for i in range(SHOWN_CLASSES + 1, MAX_CLASSES + 1):
                    slots += _class_slot(i)
            ui.label("Images to classify")
            image_in = gr.Image(type="filepath", label="Image to classify")
            batch = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                            label=f"More images to sort (optional, up to {MAX_BATCH})")
            with gr.Accordion("Settings", open=False):
                top_k = gr.Slider(1, MAX_CLASSES, value=3, step=1, label="Classes to show for the image")
            run = ui.run_button("Classify")
        with gr.Column():
            label = gr.Label(num_top_classes=MAX_CLASSES, label="Image: nearest classes")
            status = ui.status()
            gallery = gr.Gallery(label="More images, by class", columns=4, height=480, object_fit="contain",
                                 interactive=False)
            table = gr.Dataframe(label="More images: classes and scores", interactive=False, max_height=360)

    backbone.change(dm.backbone_note, backbone, note, api_visibility="private")
    run.click(dino_fewshot, [image_in, backbone, top_k, *slots, batch], [label, gallery, table, status])
    return {"image_in": image_in}
