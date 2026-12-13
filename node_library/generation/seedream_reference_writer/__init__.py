"""Prepare a text-only rewrite and forward the exact ordered Seedream references."""
import re

SLOTS = ["reference_images"] + [f"reference_image_{i}" for i in range(2, 11)]


class SeedreamReferenceMap:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"request": ("STRING", {"forceInput": True})},
                "optional": {key: ("IMAGE",) for key in SLOTS},
                "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("STRING",) + ("IMAGE",) * 10
    RETURN_NAMES = ("writer_input",) + tuple(SLOTS)
    FUNCTION = "prepare"
    CATEGORY = "image/BytePlus ModelArk"

    @classmethod
    def descriptions(cls, prompt, unique_id):
        nodes = prompt or {}
        inputs = nodes.get(str(unique_id), {}).get("inputs", {})
        labels = []
        for key in SLOTS:
            link = inputs.get(key)
            if isinstance(link, (list, tuple)):
                node = nodes.get(str(link[0]), {})
                title = node.get("_meta", {}).get("title") or node.get("class_type", "image")
                labels.append(f"node {link[0]} ({title}), output {link[1]}")
            else:
                labels.append("image input")
        return labels

    @classmethod
    def IS_CHANGED(cls, prompt=None, unique_id=None, **kwargs):
        return tuple(cls.descriptions(prompt, unique_id))

    def prepare(self, request, prompt=None, unique_id=None, **kwargs):
        labels = self.descriptions(prompt, unique_id)
        images = tuple(kwargs.get(key) for key in SLOTS)
        rows = []
        for image, label in zip(images, labels):
            if image is None:
                continue
            for i in range(len(image)):
                suffix = f", batch image {i+1}" if len(image) > 1 else ""
                rows.append(f"ref{len(rows)} = {label}{suffix}")
        if len(rows) > 10:
            raise ValueError("Seedream accepts up to ten reference images including batch items.")
        for index in re.findall(r"\bref(\d+)\b", request, re.I):
            if int(index) >= len(rows):
                raise ValueError(f"ref{index} is mentioned but has no connected image. Check the reference connections.")
        guide = "\n".join(rows) or "(no reference images)"
        return (f"Current reference order (source names are identifiers, not visual observations):\n{guide}\n\nUser edit request:\n{request}", *images)


NODE_CLASS_MAPPINGS = {"SeedreamReferenceMap": SeedreamReferenceMap}
WEB_DIRECTORY = "./web"
