"""Single-worker native ComfyUI encoder. Run with the ComfyUI root on PYTHONPATH."""

import json
import logging
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .wire import LIMIT, PORT, ROUTE, encode_result, unpack


class Encoder:
    def __init__(self, profiles):
        self.profiles = profiles
        self.lock = threading.Lock()
        self.last = {}
        self.running = None
        self.active = None
        self.clip = self.magic = None

    def status(self):
        import torch

        return {
            "device": torch.cuda.get_device_name()
            if torch.cuda.is_available()
            else "CPU",
            "active": self.active,
            "running": self.running,
            "last": self.last,
            "profiles": {
                name: {
                    "type": spec["type"],
                    "files": [Path(path).name for path in spec["files"]],
                    "lora": Path(spec["magic_lora"]).name
                    if spec.get("magic_lora")
                    else None,
                }
                for name, spec in self.profiles.items()
            },
        }

    def load(self, profile):
        import comfy.sd
        import comfy.utils

        if self.active == profile:
            return
        spec = self.profiles[profile]
        kind = comfy.sd.CLIPType[spec["type"]]
        self.active = self.clip = self.magic = None
        self.clip = comfy.sd.load_clip(ckpt_paths=spec["files"], clip_type=kind)
        if spec.get("magic_lora"):
            if kind != comfy.sd.CLIPType.IDEOGRAM4:
                raise ValueError("Magic Prompt requires Ideogram")
            weights = comfy.utils.load_torch_file(spec["magic_lora"], safe_load=True)
            _, self.magic = comfy.sd.load_lora_for_models(
                None, self.clip, weights, 0, 1
            )
        self.active = profile

    def run(self, options, tensors):
        self.running = {
            "start": time.monotonic(),
            "profile": options["profile"],
            "magic": options["magic_prompt"],
        }
        try:
            return self._encode(options, tensors)
        finally:
            self.running = None

    def _encode(self, options, tensors):
        import torch

        text = options["text"]
        if (
            not isinstance(text, str)
            or len(text) > 32768
            or options["profile"] not in self.profiles
        ):
            raise ValueError("Invalid profile or prompt")
        image = tensors.get("image")
        if image is not None and (
            image.ndim != 4
            or image.shape[-1] != 3
            or image.numel() > 48000000
            or not image.is_floating_point()
        ):
            raise ValueError("Expected an RGB image batch")
        with torch.inference_mode():
            self.load(options["profile"])
            if options["magic_prompt"]:
                from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt

                if self.magic is None:
                    raise ValueError("Profile has no Magic Prompt LoRA")
                text = Ideogram46MagicPrompt.execute(
                    self.magic,
                    text,
                    options["seed"],
                    width=options["width"],
                    height=options["height"],
                    max_length=8192,
                    images={"image1": image} if image is not None else None,
                )[0]
            conditions = self.clip.encode_from_tokens_scheduled(
                self.clip.tokenize(text)
            )
            body = encode_result(conditions, text)
            self.last = {
                "profile": options["profile"],
                "magic": options["magic_prompt"],
                "shape": list(conditions[0][0].shape),
                "bytes": len(body),
                "seconds": round(time.monotonic() - self.running["start"], 2),
                "timestamp": int(time.time()),
            }
            return body


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(300)

    def do_GET(self):
        if self.path == "/v1/status":
            data = json.dumps(self.server.encoder.status()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path != "/health":
            return self.send_error(404)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ready")

    def do_POST(self):
        if (
            self.path != ROUTE
            or self.headers.get("Content-Type") != "application/octet-stream"
        ):
            return self.send_error(400)
        if not self.server.encoder.lock.acquire(blocking=False):
            return self.send_error(503)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= LIMIT:
                return self.send_error(413)
            raw = self.rfile.read(size)
            if len(raw) != size:
                return self.send_error(400)
            options, tensors = unpack(raw)
            result = self.server.encoder.run(options, tensors)
        except Exception as exc:  # noqa: BLE001 - isolate native failures without logging prompts
            logging.getLogger(__name__).error(
                "Encoder failed (%s) %s",
                type(exc).__name__,
                [
                    (frame.name, frame.lineno)
                    for frame in traceback.extract_tb(exc.__traceback__)
                ],
            )
            return self.send_error(500)
        finally:
            self.server.encoder.lock.release()
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)


if __name__ == "__main__":
    import comfy.model_management
    import comfy.sd  # noqa: F401 - initialize native encoder runtime

    profiles = json.loads(Path(os.environ["SPARK_ENCODER_CONFIG"]).read_text())
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        server.encoder = Encoder(profiles)
        server.serve_forever()
