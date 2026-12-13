"""ComfyUI custom-node entry point for the passive V2 trace hook."""
import logging

from .hook import WORKFLOW_ID, install, uninstall

try:
    install()
except Exception as exc:
    # A trace integration issue must not block ComfyUI startup.
    logging.getLogger(__name__).warning("V2 trace hook unavailable (%s)", type(exc).__name__)

__all__ = ["WORKFLOW_ID", "install", "uninstall"]
