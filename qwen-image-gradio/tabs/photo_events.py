"""Gradio bindings for photo inputs and completed analysis actions, never browsing or navigation."""

import inspect
from functools import wraps
from pathlib import Path

import gradio as gr

from tabs import photo_history as history
from tabs.common import path_of

# Generators save each individual result at the point where the resolved seed is known.
# Culling saves its report when it changes. These synchronous tools return the artifacts directly.
ANALYSIS = {
    "face_age",
    "yolo_image",
    "relate_anything",
    "sam3_concept",
    "sam3_concept_each",
    "sam3_multiclass",
    "sam3u_click",
    "sam3u_concepts",
    "sam3u_exemplars",
    "sam3u_yolo_boxes",
    "nsfw_check",
    "nsfw_batch",
    "dino_similarity",
    "dino_fewshot",
}


def _on_upload(value):
    keys = history.upload(value)
    if keys:
        gr.Info(f"{len(keys)} photo(s) on mounted Drive · Photos/{keys[0][:12]}…")


def _input(component):
    if isinstance(component, gr.File):
        return "image" in (component.file_types or [])
    return (
        isinstance(component, (gr.Image, gr.Gallery))
        and component.interactive is not False
    )


def bind(events):
    if not history.enabled():
        return
    components = {}
    for event in events:
        if not event.fn:
            continue
        for field in event.inputs:
            if _input(field):
                components[field._id] = field
        if event.fn.__name__ in ANALYSIS:
            event.fn = _track(event.fn, event.inputs, event.outputs)
    for field in components.values():
        # Retain the original file on upload, even for a PNG with alpha. Tools decode their own inputs.
        if isinstance(field, gr.Image) and field.type == "filepath":
            field.image_mode = None
        trigger = field.input if isinstance(field, gr.Image) else field.upload
        trigger(
            _on_upload,
            field,
            outputs=None,
            show_progress="hidden",
            trigger_mode="multiple",
            api_visibility="private",
        )


def _track(fn, inputs, outputs):
    @wraps(fn)
    def run(*args, **kwargs):
        bound = inspect.signature(fn).bind(*args, **kwargs).arguments
        photos, settings = [], {}
        for field, (key, value) in zip(inputs, bound.items()):
            if _input(field):
                if value:
                    photos.extend(value if isinstance(value, list) else [value])
            elif key not in {"history", "state", "progress", "folder"}:
                settings[key] = value
        result = fn(*args, **kwargs)
        if not photos:
            return result
        files = {}
        for index, (field, value) in enumerate(zip(outputs, result, strict=True)):
            if value is None:
                continue
            if isinstance(field, gr.Image):
                files["result.png" if index == 0 else f"image-{index}.png"] = value
            elif isinstance(field, gr.Gallery):
                previous = {path_of(v) for v in (bound.get("history") or [])}
                for i, item in enumerate(value):
                    image = path_of(item)
                    if isinstance(image, str) and image in previous:
                        continue
                    suffix = (
                        Path(image).suffix.lower() if isinstance(image, str) else ".png"
                    )
                    files[f"gallery-{index}-{i}{suffix}"] = image
            elif isinstance(field, gr.File):
                files[f"report-{index}{Path(value).suffix.lower()}"] = value
            elif isinstance(field, gr.Dataframe) and hasattr(value, "to_csv"):
                files[f"table-{index}.csv"] = value.to_csv(index=False).encode()
            elif isinstance(field, (gr.JSON, gr.Label, gr.Dataframe)):
                files[f"result-{index}.json"] = history.json_bytes(value)
        if files:
            history.record(fn.__name__, photos, files, settings)
        return result

    return run
