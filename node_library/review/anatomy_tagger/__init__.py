"""ComfyUI registration for the anatomy folder review workflow."""

from .comfy import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

# ComfyUI supplies the HTTP server when loading the node pack.
try:
    from server import PromptServer
except ModuleNotFoundError as exc:
    if exc.name != "server":
        raise
else:
    import asyncio
    from aiohttp import web
    from .comfy import _image_lists

    @PromptServer.instance.routes.get("/anatomy_tagger/image_lists")
    async def image_lists(request):
        return web.json_response(await asyncio.to_thread(_image_lists),
                                 headers={"Cache-Control": "no-store"})
