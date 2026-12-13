"""ComfyUI client for a loopback SSH forward to the Spark encoder."""

import sys
from http.client import HTTPConnection

from .wire import LIMIT, PORT, ROUTE, decode_result, pack


def remote(options, image):
    data = pack(options, {} if image is None else {"image": image})
    conn = HTTPConnection("127.0.0.1", PORT, timeout=300)
    try:
        conn.request("POST", ROUTE, data, {"Content-Type": "application/octet-stream"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(
                f"Spark encoder HTTP {response.status}. Check the encoder service log."
            )
        return decode_result(response.read(LIMIT + 1))
    finally:
        conn.close()


class SparkTextEncode:
    CATEGORY = "Spark/conditioning"
    FUNCTION = "encode"
    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "expanded_text")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "profile": ("STRING", {"default": "ideogram46"}),
                "magic_prompt": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**63 - 1}),
                "width": ("INT", {"default": 1024, "min": 1, "max": 16384}),
                "height": ("INT", {"default": 1024, "min": 1, "max": 16384}),
            },
            "optional": {"image": ("IMAGE",)},
        }

    def encode(self, text, profile, magic_prompt, seed, width, height, image=None):
        try:
            return remote(
                {
                    "text": text,
                    "profile": profile,
                    "magic_prompt": magic_prompt,
                    "seed": seed,
                    "width": width,
                    "height": height,
                },
                image,
            )
        except OSError as exc:
            raise RuntimeError(
                "Spark encoder unavailable. Check the SSH forward and service or use the local workflow."
            ) from exc


NODE_CLASS_MAPPINGS = {"SparkTextEncode": SparkTextEncode}
NODE_DISPLAY_NAME_MAPPINGS = {"SparkTextEncode": "Spark Text Encode"}

WEB_DIRECTORY = "./web"


def register_status():
    import aiohttp
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/spark-text-encoder/status")
    async def status(request):
        try:
            timeout = aiohttp.ClientTimeout(total=4)
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.get(
                    f"http://127.0.0.1:{PORT}/v1/status", allow_redirects=False
                ) as response,
            ):
                response.raise_for_status()
                return web.json_response(
                    await response.json(), headers={"Cache-Control": "no-store"}
                )
        except (aiohttp.ClientError, OSError, ValueError):
            return web.json_response({"offline": True}, status=503)


if "server" in sys.modules and hasattr(
    getattr(sys.modules["server"], "PromptServer", None), "instance"
):
    register_status()
