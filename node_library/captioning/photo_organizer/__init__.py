from threading import Lock
from time import monotonic
from weakref import ref

from comfy_execution.utils import get_executing_context
from server import PromptServer

from .dinov3 import DinoTensorRT, DinoTensorRTLoader, LARGEST_ENGINE
from .organizer import organize_images
from .run_report import RunObservation
from .uploads import resolve_source


class _OrganizerRun:
    def __init__(self):
        self.observation = None
        self.resolved = None
        self.probed = False
        self.selection_seconds = None

    def select(self, loader, backend, dynprompt):
        if backend == PhotoFolderOrganizer.CLIP or not isinstance(loader, DinoTensorRT):
            return None
        if not self.probed:
            start = monotonic()
            if loader.engine == LARGEST_ENGINE:
                try:
                    self.resolved = loader.resolve_largest()
                except RuntimeError:
                    if backend != PhotoFolderOrganizer.AUTO:
                        raise
            elif backend != PhotoFolderOrganizer.AUTO or loader.is_compatible(dynprompt):
                self.resolved = loader
            self.probed = True
            self.selection_seconds = monotonic() - start
        return self.resolved


class PhotoFolderOrganizer:
    CLIP = "CLIP ViT-H/14"
    DINO = "DINOv3 TensorRT"
    AUTO = "Auto (prefer TensorRT)"
    FOLDER_REQUIRED = "Use Choose local folder… or enter a folder on the ComfyUI server. Then run Preview."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": ("STRING", {"default": "", "tooltip": cls.FOLDER_REQUIRED}),
                "similarity": ("FLOAT", {
                    "default": 0.8, "min": 0.0, "max": 0.98, "step": 0.01,
                    "tooltip": "Lower values make broader groups. Preview again after changing the cutoff or engine.",
                }),
                "action": (["Preview", "Move into theme folders"], {"default": "Preview"}),
            },
            "optional": {
                "clip_vision": ("CLIP_VISION", {"lazy": True}),
                "vision_backend": ([cls.CLIP, cls.DINO, cls.AUTO], {"default": cls.CLIP}),
                "dinov3_vision": ("PHOTO_ORGANIZER_EMBEDDER", {"lazy": True}),
                "use_tensorrt": ("BOOLEAN", {"default": False, "label_on": "TensorRT", "label_off": "CLIP"}),
            },
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("groups", "contact_sheet")
    FUNCTION = "organize"
    CATEGORY = "image/organize"
    DESCRIPTION = "Group photos with visual embeddings and preview them before moving the originals."

    @classmethod
    def VALIDATE_INPUTS(cls, folder):
        if isinstance(folder, str) and not folder.strip():
            return cls.FOLDER_REQUIRED
        return True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def __init__(self):
        self._runs = {}
        self._run_lock = Lock()

    def _run(self, dynprompt, node_id):
        context = get_executing_context()
        key = (context.prompt_id, node_id, context.list_index) if context is not None else None
        if key is None and dynprompt is not None and node_id is not None:
            key = (id(dynprompt), node_id, None)
        with self._run_lock:
            if key is not None and key in self._runs:
                return key, self._runs[key]
            run = _OrganizerRun()
            owner, state = ref(self), ref(run)

            def abandon():
                node = owner()
                if node is not None:
                    node._discard(key, state())

            queue = getattr(PromptServer.instance, "prompt_queue", None)
            active = None
            if queue is not None and context is not None:
                prompt_id = context.prompt_id

                def active():
                    running, _ = queue.get_current_queue_volatile()
                    return any(item[1] == prompt_id for item in running)

            run.observation = RunObservation(key=key[:2] if key else None, prompt=dynprompt,
                                             is_active=active, on_abandon=abandon)
            if key is not None:
                self._runs[key] = run
        run.observation.start()
        return key, run

    def _discard(self, key, run):
        with self._run_lock:
            if key is not None and self._runs.get(key) is run:
                self._runs.pop(key, None)

    def _finish(self, key, run):
        self._discard(key, run)
        run.observation.finish()

    def check_lazy_status(
        self, clip_vision=None, vision_backend=CLIP, dinov3_vision=None, dynprompt=None, unique_id=None,
        use_tensorrt=None, **kwargs
    ):
        key, run = self._run(dynprompt, unique_id)
        try:
            if use_tensorrt is not None:
                vision_backend = self.DINO if use_tensorrt else self.CLIP
            if vision_backend == self.AUTO:
                inputs = dynprompt.get_node(unique_id)["inputs"] if dynprompt is not None else {}
                if dinov3_vision is None and "dinov3_vision" in inputs:
                    return ["dinov3_vision"]
                if dinov3_vision is not None and not run.probed and kwargs.get("folder"):
                    progress = self.preview_progress(kwargs["folder"], unique_id)
                    if progress:
                        progress("timing", active_step="engine_selection", timings={})
                if run.select(dinov3_vision, vision_backend, dynprompt) is not None:
                    return []
                return ["clip_vision"] if clip_vision is None and "clip_vision" in inputs else []
            if vision_backend == self.DINO:
                return ["dinov3_vision"] if dinov3_vision is None else []
            return ["clip_vision"] if clip_vision is None else []
        except BaseException:
            self._finish(key, run)
            raise
        finally:
            if key is None:
                run.observation.finish()

    def organize(
        self, folder, similarity, action, clip_vision=None, vision_backend=CLIP, dinov3_vision=None,
        dynprompt=None, unique_id=None, use_tensorrt=None,
    ):
        key, run = self._run(dynprompt, unique_id)
        try:
            if not folder or not folder.strip():
                raise ValueError(self.FOLDER_REQUIRED)
            if use_tensorrt is not None:
                vision_backend = self.DINO if use_tensorrt else self.CLIP
            progress = self.preview_progress(folder, unique_id)
            if not run.probed and isinstance(dinov3_vision, DinoTensorRT) and vision_backend != self.CLIP and progress:
                progress("timing", active_step="engine_selection", timings={})
            resolved = run.select(dinov3_vision, vision_backend, dynprompt)
            backend = vision_backend
            if backend == self.AUTO:
                backend = self.DINO if resolved is not None else self.CLIP
            encoder = (resolved or dinov3_vision) if backend == self.DINO else clip_vision
            if encoder is None:
                if vision_backend == self.AUTO:
                    raise ValueError("Auto could not open the TensorRT engine. Install a compatible engine or select an installed CLIP Vision model for fallback.")
                raise ValueError(f"Connect a loader for {backend}.")
            root, upload_id = resolve_source(folder)
            selection = dinov3_vision.engine if isinstance(dinov3_vision, DinoTensorRT) else None
            return organize_images(root, encoder, similarity, action, upload_id, backend, vision_backend,
                                   requested_engine=selection, status=progress, observation=run.observation,
                                   selection_seconds=run.selection_seconds)
        finally:
            self._finish(key, run)

    @staticmethod
    def preview_progress(folder, node_id):
        server = PromptServer.instance
        context = get_executing_context()
        client_id = server.client_id
        if context is None or client_id is None or node_id is None:
            return None
        last_stage = None
        last_update = 0.0

        def send(stage, **counts):
            nonlocal last_stage, last_update
            now = monotonic()
            complete = "done" in counts and counts["done"] == counts.get("total")
            if stage != "timing" and stage == last_stage and now - last_update < 0.3 and not complete:
                return
            last_stage, last_update = stage, now
            server.send_sync("photo_organizer.preview_progress", {
                "prompt_id": context.prompt_id, "node": node_id, "folder": folder, "stage": stage, **counts,
            }, sid=client_id)

        return send


class PhotoOrganizerProgress:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"groups": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("groups",)
    FUNCTION = "show"
    CATEGORY = "image/organize"

    def show(self, groups):
        return (groups,)


WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {
    "PhotoFolderOrganizer": PhotoFolderOrganizer,
    "PhotoOrganizerDinoLoader": DinoTensorRTLoader,
    "PhotoOrganizerProgress": PhotoOrganizerProgress,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PhotoFolderOrganizer": "Organize Photos by Visual Similarity",
    "PhotoOrganizerDinoLoader": "Load DINOv3 ViT-7B (TensorRT)",
    "PhotoOrganizerProgress": "Photo Organizer Progress",
}
