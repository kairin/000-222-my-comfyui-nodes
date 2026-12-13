class StudiesPhotos:
    CATEGORY = "Seedream"
    FUNCTION = "load"
    RETURN_TYPES = ("IMAGE",) * 10
    RETURN_NAMES = tuple(f"image_{i}" for i in range(1, 11))

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"selected_images": ("SEEDREAM_SELECTION",)}}

    def load(self, selected_images, *, resize=True):
        from nodes import NODE_CLASS_MAPPINGS
        from . import cropped_reference, folder_path, photo_path

        root = folder_path(selected_images["folder"])
        crops = selected_images.get("crops", {})
        files = selected_images["files"]
        if not 1 <= len(files) <= 10:
            raise ValueError("Select one to ten reference photos.")
        downscale = NODE_CLASS_MAPPINGS["SparkDownscaleLongestSide1536"] if resize else None
        images = []
        for name in files:
            image = cropped_reference(photo_path(root, name), crops.get(name))
            images.append(downscale.execute(image).result[0] if resize else image)
        return tuple(images + [None] * (10 - len(images)))
