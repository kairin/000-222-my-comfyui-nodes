"""ComfyUI client for a loopback SSH forward to the Spark encoder."""

import sys
from http.client import HTTPConnection

from .routing import client_status, load_routes, verified_remote
from .wire import LIMIT, PORT, ROUTE, decode_result, pack


def remote(options, image):
    routes = load_routes()
    if routes:
        return verified_remote(options, image, routes)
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


def _parse_port(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 1 <= value <= 65535 else None
    if isinstance(value, str) and value.isdigit():
        parsed = int(value)
        return parsed if 1 <= parsed <= 65535 else None
    return None


def resolve_status_port(outcome: dict, profile: str | None = None) -> int | None:
    if outcome.get("mode") != "verified":
        return PORT
    if outcome.get("state") == "misconfigured":
        return None
    routes = outcome.get("routes")
    if not isinstance(routes, dict) or not routes:
        return None

    def ports_for(name: str) -> list[int]:
        candidates = routes.get(name)
        if not isinstance(candidates, list):
            return []
        ports: list[int] = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            parsed = _parse_port(candidate.get("port"))
            if parsed is not None:
                ports.append(parsed)
        return ports

    all_ports = [port for name in routes for port in ports_for(name)]
    if not all_ports:
        return None

    outcome_port = _parse_port(outcome.get("port"))
    if profile:
        profile_ports = ports_for(profile)
        if profile_ports:
            if (
                outcome_port is not None
                and outcome.get("profile") == profile
                and outcome_port in profile_ports
            ):
                return outcome_port
            return profile_ports[0]

    if outcome_port is not None and outcome_port in all_ports:
        return outcome_port
    return all_ports[0]


async def collect_status_payload(
    profile: str | None = None, fetcher=None
) -> tuple[dict, int]:
    outcome = client_status()
    port = resolve_status_port(outcome, profile=profile)
    if port is None:
        return {"offline": True, "client": outcome}, 503
    if fetcher is not None:
        try:
            payload = await fetcher(port)
            if not isinstance(payload, dict):
                raise TypeError("Invalid status payload")
            result = dict(payload)
            result["client"] = outcome
            return result, 200
        except (OSError, TypeError, ValueError, TimeoutError, RuntimeError):
            return {"offline": True, "client": outcome}, 503

    import aiohttp

    try:
        timeout = aiohttp.ClientTimeout(total=4)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.get(
                f"http://127.0.0.1:{port}/v1/status", allow_redirects=False
            ) as response,
        ):
            response.raise_for_status()
            payload = await response.json()
            if not isinstance(payload, dict):
                raise TypeError("Invalid status payload")
            payload["client"] = outcome
            return payload, 200
    except (aiohttp.ClientError, OSError, TypeError, ValueError, TimeoutError):
        return {"offline": True, "client": outcome}, 503


def register_status():
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/spark-text-encoder/status")
    async def status(request):
        payload, code = await collect_status_payload(
            profile=request.query.get("profile")
        )
        return web.json_response(
            payload, status=code, headers={"Cache-Control": "no-store"}
        )


if "server" in sys.modules and hasattr(
    getattr(sys.modules["server"], "PromptServer", None), "instance"
):
    register_status()
