"""Reference image roles for the Qwen 2.1 adapters in the Drive catalog."""

import gradio as gr
from PIL import Image, ImageChops, ImageFilter, ImageOps

from tabs import photo_history

DEFAULT = "Reference images (optional, up to 10)"
ROLES = {
    "head": (
        "Target scene",
        "Reference head",
        "Keep the target pose and lighting. Describe the head replacement.",
    ),
    "body": (
        "Target scene",
        "Reference person",
        "Use a full-body reference for the replacement.",
    ),
    "selective": (
        "Clean group photo",
        "Reference person",
        "Paint over the person in the photo below or upload a white-on-black mask. The app inserts the magenta overlay as image 2.",
    ),
    "outfit": (
        "Person to dress",
        "Outfit reference",
        "Describe the outfit from image 2 to apply to the person in image 1.",
    ),
    "viggle": (
        "Character sheets (one per person)",
        "Source scene",
        "Add the character sheets first. The scene is sent last.",
    ),
    "outpaint": (
        "Original image",
        "",
        "Set the extra border in pixels. Gray padding is added before generation. Use 0 for an already padded image.",
    ),
    "angles": (
        "Subject reference",
        "",
        "Describe the camera angle, e.g. right side view, high-angle shot. The app adds the <mva> trigger.",
    ),
    "remove": (
        "Photo to edit",
        "",
        "Describe what to remove. Paint over the object to add a red outline. Few-step versions require the matching acceleration LoRA.",
    ),
    "consistency": (
        "Image to edit",
        "",
        "Describe the edit. This adapter helps keep the original composition.",
    ),
}


def profile(picks, catalog):
    modes = []
    for name, _ in picks:
        repo = catalog[name].repo.lower()
        if repo == "alissonerdx/bfs-best-face-swap":
            modes.append(
                "selective"
                if "selective" in name.lower()
                else "body"
                if "body" in name.lower()
                else "head"
            )
        else:
            mode = {
                "viggle/viggle-image-swap": "viggle",
                "ausboss/qwen-image-2.1-outfit-swap-consistency-lora": "outfit",
                "ausboss/qwen-image-2.1-consistency-lora": "consistency",
                "ausboss/qwen-image-2.1-outpaint-lora": "outpaint",
                "prunaai/p-q-image-2.1-remove-object": "remove",
                "mnjk68/qwen-image-2.1-multiple-angles-lora": "angles",
            }.get(repo)
            if mode:
                modes.append(mode)
    return next((m for m in modes if m != "consistency"), modes[0] if modes else "")


def background(refs):
    if not refs:
        return None
    first = refs[0]
    path = first[0] if isinstance(first, (tuple, list)) else first
    with Image.open(path) as photo:
        return photo.convert("RGBA")


def painted_mask(editor):
    """Only brush opacity selects pixels. The photo and composite are never masks."""
    result = None
    for layer in (editor or {}).get("layers") or []:
        if layer is None or "A" not in layer.getbands():
            continue
        alpha = layer.getchannel("A")
        result = alpha if result is None else ImageChops.lighter(result, alpha)
    if result is None or not result.getbbox():
        return None
    return result.point(lambda value: 255 if value else 0)


def _decoded(value, mode):
    if value is None or isinstance(value, Image.Image):
        return value
    with Image.open(value) as image:
        return ImageOps.exif_transpose(image).convert(mode)


def preview_mask(editor, uploaded):
    uploaded = _decoded(uploaded, "L")
    painted = painted_mask(editor)
    if painted is not None and uploaded is not None:
        raise gr.Error(
            "Clear the uploaded mask or erase your brush strokes to use only one mask."
        )
    if painted is None and uploaded is None:
        raise gr.Error("Paint on the photo or upload a mask first.")
    return painted if painted is not None else uploaded


def controls():
    refs = gr.Gallery(
        label=DEFAULT,
        elem_id="qwen-refs",
        type="filepath",
        columns=5,
        height=180,
        interactive=True,
    )
    note = gr.Textbox(
        label="Active LoRAs and input order", interactive=False, visible=False
    )
    with gr.Group(visible=False) as masking:
        gr.Markdown(
            "**Paint a mask** · Upload the source photo above, then brush over the target here. Use the eraser to correct it."
        )
        editor = gr.ImageEditor(
            label="Paint on the first photo",
            elem_id="qwen-mask-editor",
            type="pil",
            image_mode="RGBA",
            format="png",
            interactive=True,
            height=420,
            sources=[],
            transforms=(),
            layers=False,
            brush=gr.Brush(colors=["#ff00ff"], color_mode="fixed"),
        )
        refs.change(
            background, refs, editor, show_progress="hidden", api_visibility="private"
        )
        with gr.Accordion("Use a separate mask file instead", open=False):
            mask = gr.Image(
                label="White selects, black preserves",
                type="filepath" if photo_history.enabled() else "pil",
                image_mode="L",
                interactive=True,
                visible=True,
                height=180,
            )
        preview = gr.Button("Preview mask", size="sm")
        result = gr.Image(
            label="Mask preview",
            interactive=False,
            visible=False,
            height=180,
            format="png",
        )
        preview.click(
            lambda art, upload: gr.update(
                value=preview_mask(art, upload), visible=True
            ),
            [editor, mask],
            result,
            api_visibility="private",
        )
        gr.on(
            [editor.change, mask.change],
            lambda: gr.update(visible=False, value=None),
            outputs=result,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
    second = gr.Image(
        label="Second reference",
        type="filepath" if photo_history.enabled() else "pil",
        interactive=True,
        visible=False,
        height=220,
    )
    with gr.Row(visible=False) as padding:
        borders = [
            gr.Number(
                value=0, label=side + " (px)", precision=0, minimum=0, maximum=2048
            )
            for side in ("Left", "Top", "Right", "Bottom")
        ]
    return refs, note, second, masking, padding, borders, mask, editor


def updates(picks, catalog):
    mode = profile(picks, catalog)
    first, other, help_text = ROLES.get(mode, (DEFAULT, "", ""))
    if mode:
        first += " · required"
    if other:
        other += " · required"
    summary = ", ".join(f"{n} × {w:g}" for n, w in picks)
    return (
        gr.update(label=first),
        gr.update(visible=bool(picks), value=(summary + "\n" + help_text).strip()),
        gr.update(visible=bool(other), label=other or "Second reference"),
        gr.update(visible=mode in ("remove", "selective")),
        gr.update(visible=mode == "outpaint"),
    )


def prepare(mode, images, prompt, second, mask, borders, editor=None):
    if not mode:
        return images, prompt
    second, mask = _decoded(second, "RGB"), _decoded(mask, "L")
    first, other, _ = ROLES[mode]
    images = list(images)
    if not images:
        raise gr.Error(f"Add the {first.lower()} first.")
    if other and second is not None:
        images.append(second.convert("RGB"))
    if mode in ("selective", "remove") and editor:
        painted = painted_mask(editor)
        if painted is not None:
            if mask is not None:
                raise gr.Error(
                    "Use either the painted mask or the uploaded mask. Clear the other one."
                )
            mask = painted
    if mode == "selective" and len(images) == 3 and mask is None and second is None:
        return images, prompt  # already prepared in the gallery
    if other and (len(images) < 2 or (mode != "viggle" and len(images) != 2)):
        raise gr.Error(f"Provide {first.lower()} followed by {other.lower()}.")
    if mode in ("remove", "outpaint") and len(images) != 1:
        raise gr.Error("This edit takes one source photo.")
    if mode == "selective" and mask is None:
        raise gr.Error(
            "Paint over the person to replace or upload a white-on-black mask."
        )
    if mode in ("remove", "selective") and mask is not None:
        base = images[0]
        area = (
            mask.convert("L")
            .resize(base.size, Image.Resampling.NEAREST)
            .point(lambda p: 255 if p > 127 else 0)
        )
        if not area.getbbox():
            raise gr.Error("The mask needs a white target region.")
        if mode == "selective":
            tinted = Image.blend(base, Image.new("RGB", base.size, "#ff00ff"), 0.3)
            images.insert(1, Image.composite(tinted, base, area))
        else:
            outline = ImageChops.subtract(area, area.filter(ImageFilter.MinFilter(7)))
            images[0] = Image.composite(
                Image.new("RGB", base.size, "red"), base, outline
            )
    if mode == "outpaint":
        if any(not 0 <= x <= 2048 for x in borders):
            raise gr.Error("Each border must be between 0 and 2048 pixels.")
        images[0] = ImageOps.expand(images[0], tuple(map(int, borders)), fill="#808080")
        if not prompt.lower().startswith("outpaint"):
            prompt = (
                "Outpaint the image: extend the scene over the gray borders and preserve the original. "
                + prompt
            )
    if mode == "angles" and not prompt.startswith("<mva>"):
        prompt = "<mva> " + prompt
    return images, prompt
