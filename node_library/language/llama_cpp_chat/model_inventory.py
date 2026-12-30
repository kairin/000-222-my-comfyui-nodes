"""Read-only Spark inventory shared by the editor and request validators."""

import requests

SERVER = "http://127.0.0.1:18200"
DEFAULT = "krea-qwen27b"
INHERIT = "Use dashboard default"


def inventory(payload):
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise TypeError("Invalid Spark inventory")
    models = {}
    for row in rows:
        name = row.get("id") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name.strip() or name in models:
            raise ValueError("Invalid or duplicate Spark model ID")
        architecture = row.get("architecture")
        modes = architecture.get("input_modalities") if isinstance(architecture, dict) else None
        if isinstance(modes, list) and modes and "text" not in modes:
            continue
        models[name] = row
    return dict(sorted(models.items(), key=lambda item: (item[0] != DEFAULT, item[0])))


def vision(row):
    architecture = row.get("architecture")
    modes = architecture.get("input_modalities") if isinstance(architecture, dict) else None
    return isinstance(modes, list) and "image" in modes


def model_status(row):
    status = row.get("status") if isinstance(row, dict) else None
    value = status.get("value") if isinstance(status, dict) else None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized:
            return normalized
    return "unknown"


def editor_inventory(models):
    entries = [{"id": name, "status": model_status(row)} for name, row in models.items()]
    return {"models": entries, "vision_models": [name for name, row in models.items() if vision(row)]}


def fetch_models():
    with requests.Session() as session:
        session.trust_env = False
        response = session.get(f"{SERVER}/v1/models", timeout=3, allow_redirects=False)
        response.raise_for_status()
        return inventory(response.json())


def available_models(vision_only=False):
    try:
        models = fetch_models()
    except (requests.RequestException, TypeError, ValueError):
        return ["Server unavailable — refresh models"]
    return [name for name, row in models.items() if not vision_only or vision(row)] or ["No models available"]


def validate_model(model, vision_required=False, *, models=None):
    if models is None:
        try:
            models = fetch_models()
        except (requests.RequestException, TypeError, ValueError) as exc:
            raise RuntimeError(f"Cannot verify Spark model {model}. Refresh models and retry.") from exc
    if model not in models:
        raise ValueError(f"Spark model {model} is unavailable. Select another model.")
    if vision_required and not vision(models[model]):
        raise ValueError(f"Spark model {model} has no verified image input. Choose a vision model.")
