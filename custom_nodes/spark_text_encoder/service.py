"""Single-worker native ComfyUI encoder. Run with the ComfyUI root on PYTHONPATH."""

import hashlib
import json
import logging
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .wire import (
    LIMIT,
    PORT,
    ROUTE,
    _validate_verified,
    bind_result,
    encode_result,
    unpack,
    validate_identity,
)


class Encoder:
    def __init__(self, profiles, worker=None, release=None):
        self.profiles = profiles
        self.worker = worker
        self.release = release
        self.lock = threading.Lock()
        self.last = {}
        self.running = None
        self.active = None
        self.clip = self.magic = None
        self._identity_cache = {}
        self._invalid_profiles = set()
        if self.worker:
            # Hash once at service start. Later probes only stat artifacts.
            for profile in self.profiles:
                self._identity(profile)

    def _artifact_stamp(self, profile):
        spec = self.profiles[profile]
        paths = [*spec["files"]]
        if spec.get("magic_lora"):
            paths.append(spec["magic_lora"])
        try:
            stamps = []
            for path in paths:
                st = Path(path).stat()
                stamps.append(
                    (
                        str(path),
                        st.st_dev,
                        st.st_ino,
                        st.st_size,
                        st.st_mtime_ns,
                    )
                )
            return tuple(stamps)
        except OSError:
            self._invalid_profiles.add(profile)
            return None

    def _identity(self, profile):
        if not self.worker:
            return None
        if profile in self._invalid_profiles:
            return None
        spec = self.profiles[profile]
        stamp = self._artifact_stamp(profile)
        if stamp is None:
            return None
        cached = self._identity_cache.get(profile)
        if cached:
            if cached[0] == stamp:
                return cached[1]
            # A replacement after startup is never silently trusted or rehashed.
            self._invalid_profiles.add(profile)
            return None
        hashes = []
        for path in spec["files"]:
            digest = hashlib.sha256()
            with open(path, "rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
            hashes.append(digest.hexdigest())
        lora_hash = None
        if spec.get("magic_lora"):
            digest = hashlib.sha256()
            with open(spec["magic_lora"], "rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
            lora_hash = digest.hexdigest()
        identity = validate_identity(
            {
                "version": 1,
                "worker": self.worker,
                "release": self.release or "unknown",
                "type": spec["type"],
                "sha256": hashes or [hashlib.sha256(b"").hexdigest()],
                "lora_sha256": lora_hash,
            }
        )
        self._identity_cache[profile] = (stamp, identity)
        return identity

    def verify(self, profile, verified):
        if not self.worker:
            raise ValueError("Verified mode unavailable")
        verified = _validate_verified(verified)
        if verified["profile"] != profile:
            raise ValueError("Verified request mismatch")
        expected = self._identity(profile)
        if expected is None:
            raise ValueError("Verified worker identity unavailable")
        if verified["identity"] != expected:
            raise ValueError("Verified worker identity mismatch")
        return expected

    def status(self):
        import torch

        status = {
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
        if self.worker:
            status["busy"] = self.lock.locked()
            status["identities"] = {
                name: identity
                for name in self.profiles
                if (identity := self._identity(name)) is not None
            }
        return status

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
            result = self._encode(options, tensors)
            if options.get("verified") is not None:
                self.verify(options["profile"], options["verified"])
                return bind_result(result, options["verified"])
            return result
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
            self.send_response(503)
            self.send_header("X-Spark-Admission", "busy")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= LIMIT:
                return self.send_error(413)
            raw = self.rfile.read(size)
            if len(raw) != size:
                return self.send_error(400)
            options, tensors = unpack(raw)
            if options.get("verified") is not None:
                try:
                    self.server.encoder.verify(
                        options.get("profile"), options["verified"]
                    )
                except ValueError:
                    # Only this check proves the encoder never started.
                    self.send_response(409)
                    self.send_header("X-Spark-Admission", "identity-rejected")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            result = self.server.encoder.run(options, tensors)
        except ValueError:
            self.send_response(409)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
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
        if options.get("verified") is not None:
            self.send_header("X-Spark-SHA256", hashlib.sha256(result).hexdigest())
        self.end_headers()
        self.wfile.write(result)


if __name__ == "__main__":
    import comfy.model_management
    import comfy.sd  # noqa: F401 - initialize native encoder runtime

    profiles = json.loads(Path(os.environ["SPARK_ENCODER_CONFIG"]).read_text())
    worker = os.environ.get("SPARK_ENCODER_WORKER") or None
    release = None
    if worker:
        import comfyui_version

        release = comfyui_version.__version__
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        server.encoder = Encoder(profiles, worker=worker, release=release)
        server.serve_forever()
