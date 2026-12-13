"""Estimate one Seedream sheet versus separate inputs without transferring user content."""
import asyncio
import math
import os
from pathlib import Path
import re
import time

URL = "https://api.comfy.org/v2/models/byteplus/seedream-5-5-261028/estimate"


def payload(size, count):
    if type(count) is not int or not 1 <= count <= 10 or not isinstance(size, str):
        raise ValueError
    if size not in ("1K", "1.5K", "2K"):
        match = re.fullmatch(r"([1-9][0-9]{1,4})x([1-9][0-9]{1,4})", size)
        if not match:
            raise ValueError
        w, h = map(int, match.groups())
        if not (921600 <= w*h <= 8294400 and 1/16 <= w/h <= 16):
            raise ValueError
    images = [f"https://example.invalid/ref{i}.jpg" for i in range(count)]
    return dict(size=size, prompt="Reference price estimate", output_format="png",
                response_format="url", image=images[0] if count == 1 else images)


def price(data):
    if data.get("currency") != "USD" or data.get("source") not in ("exact", "estimated"):
        raise ValueError
    low, high = float(data["min_amount"]), float(data["max_amount"])
    if not (0 <= low <= high and math.isfinite(high)):
        raise ValueError
    return dict(low=low, high=high, source=data["source"])


def register(routes):
    from aiohttp import ClientSession, ClientTimeout, web

    cache = {}
    lock = asyncio.Lock()

    async def quote(size, count, refresh):
        body = payload(size, count)
        async with lock:
            now = time.monotonic()
            saved = cache.get((size, count))
            if saved and now - saved[0] < (5 if refresh else 300):
                return saved[1]
            key = os.getenv("COMFY_API_KEY") or (Path.home()/".config/comfyui/comfy-api-key").read_text().strip()
            if not key:
                raise ValueError
            async with ClientSession(timeout=ClientTimeout(total=12)) as session:
                async with session.post(URL, headers={"X-API-Key": key}, json=body,
                                        allow_redirects=False) as response:
                    if response.status != 200:
                        raise web.HTTPBadGateway(text=f"Router estimate unavailable ({response.status})")
                    result = price(await response.json())
            if len(cache) >= 128:
                cache.pop(next(iter(cache)))
            cache[size, count] = now, result
            return result

    @routes.post("/spark/seedream/estimate")
    async def estimate(request):
        try:
            args = await request.json()
            size, count = args["size"], args["count"]
            payload(size, count)
        except (ValueError, TypeError, KeyError):
            raise web.HTTPBadRequest(text="Check the resolution and active references.") from None
        try:
            refresh = args.get("refresh") is True
            sheet = await quote(size, 1, refresh)
            separate = sheet if count == 1 else await quote(size, count, refresh)
            return web.json_response(dict(sheet=sheet, separate=separate))
        except web.HTTPException:
            raise
        except Exception:
            raise web.HTTPBadGateway(text="No Router quote available.") from None
