"""A downstream output for native PNG savers. It never searches for the newest file."""

import json
import re
from pathlib import Path
from time import perf_counter

from PIL import Image

from .formatter import SAVERS, export


def resource_info(category, name):
    """Use existing local SHA-256 records. Never fetch models or contact Civitai."""
    import folder_paths

    if Path(name).is_absolute() or ".." in Path(name).parts:
        return {}
    path = folder_paths.get_full_path(category, name)
    if not path:
        return {}
    model = Path(path)
    try:
        record = json.loads(
            model.with_suffix(".metadata.json").read_text(encoding="utf-8")
        )
        digest = record.get("sha256")
        if record.get("size") in (None, model.stat().st_size) and re.fullmatch(
            "[a-fA-F0-9]{64}", digest or ""
        ):
            info = {"hash": digest.lower()}
            version = (record.get("civitai") or {}).get("id")
            if type(version) is int and version > 0:
                info["version"] = version
            return info
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return {}


def describe_export(item, report):
    def resource(data):
        digest = data.get("hash", "")[:10] or "unavailable"
        return f"SHA-256 prefix {digest} · Civitai version {data.get('version', 'unavailable')}"

    if "provider" in report:
        provider = report["provider"]
        return "\n".join(
            [
                f"Original · {item['original']}",
                f"Copy · {item['copy']}",
                f"Provider model · {provider['model']}",
                provider["positive"],
                *report["warnings"],
            ]
        )
    base = report["passes"][0]
    lines = [
        "PNG FILES",
        f"Original · {item['original']}",
        f"Copy · {item['copy']}",
        f"{item['width']} × {item['height']} · {item['input_bytes']:,} → {item['output_bytes']:,} bytes",
        f"Save Image #{report['save_node']} · {item['passes']} passes · {item['elapsed_ms']} ms to format",
        "",
        "POSITIVE PROMPT",
        base["positive"] or "(empty)",
        "",
        "NEGATIVE PROMPT",
        base["negative"] or "(empty)",
        "",
        "GENERATION PASSES",
    ]
    for i, stage in enumerate(report["passes"], 1):
        lines.extend(
            [
                "",
                f"Pass {i} · {stage['sampler']} #{stage['node']}",
                stage["model"] or "Unknown model",
                resource(stage),
                f"{stage['sampler_name']} · {stage['scheduler']} · {stage['steps']} steps · CFG {stage['cfg'] if stage['cfg'] is not None else 'unavailable'}",
                f"Seed {stage.get('seed', stage.get('noise_seed'))} · denoise {stage.get('denoise', 'n/a')}",
            ]
        )
        for key in ("positive", "negative"):
            if stage[key] != base[key]:
                lines.append(f"Changed {key} prompt · {stage[key] or '(empty)'}")
        if "start_at_step" in stage:
            lines.append(
                f"Step range {stage['start_at_step']} to {stage['end_at_step']}"
            )
        if not stage["loras"]:
            lines.append("No LoRAs detected")
        for lora in stage["loras"]:
            lines.append(
                f"LoRA · {lora['file']} · model {lora['weight']} · CLIP {lora['clip']}"
            )
            lines.append(resource(lora))
    lines.extend(
        [
            "",
            "EMBEDDED IN THE COPY",
            "parameters · prompts, pass notes and Civitai settings",
            "spark_civitai · full detected pass records",
            "prompt and workflow · preserved from the original",
            "",
            "CHECKS",
            "Warnings · " + (" / ".join(report["warnings"]) or "none"),
        ]
    )
    return "\n".join(lines)


class SparkCivitaiExport:
    CATEGORY = "Spark/Image"
    FUNCTION = "format_saved"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("details", "report", "civitai_parameters")
    DESCRIPTION = "Connect directly to Save Image. Writes separate Civitai PNG copies without uploading."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"images": ("IMAGE",)},
            "optional": {
                name: ("STRING", {"forceInput": True})
                for name in (
                    "positive_prompt",
                    "negative_prompt",
                    "prompt_enhancer",
                    "first_prompt",
                    "model",
                    "generated_text",
                    "generation_prompt",
                    "base_positive",
                    "base_negative",
                    "refiner_positive",
                    "refiner_negative",
                    "caption_report",
                )
            },
            "hidden": {
                "dynprompt": "DYNPROMPT",
                "unique_id": "UNIQUE_ID",
                "execution_list": "EXECUTION_LIST",
            },
        }

    def format_saved(self, images, dynprompt, unique_id, execution_list, **context):
        import folder_paths
        from comfy.cli_args import args

        if args.disable_metadata:
            raise ValueError("Metadata is disabled on the server.")
        parent, slot = dynprompt.get_node(unique_id)["inputs"]["images"]
        if slot != 0 or dynprompt.get_node(parent)["class_type"] not in SAVERS:
            raise ValueError(
                "Connect the images output of a native Save Image node directly."
            )
        entry = execution_list.get_cache(parent, unique_id)
        files = entry.ui["output"]["images"] if entry and entry.ui else []
        if not files or len(files) != len(images):
            raise ValueError(
                "Cannot match the saver receipt to this batch. No files selected."
            )
        root = Path(folder_paths.get_output_directory()).resolve()
        sources = []
        for item in files:
            path = (root / item["subfolder"] / item["filename"]).resolve(strict=True)
            if (
                item["type"] != "output"
                or not path.is_relative_to(root)
                or path.suffix.lower() != ".png"
            ):
                raise ValueError("Expected a native PNG in the output folder.")
            sources.append(path)
        previews, details, reports, texts = [], [], [], []

        def scalar(node_id, slot):
            cache = getattr(execution_list, "output_cache", None)
            if not hasattr(cache, "get_local"):
                return None
            entry = cache.get_local(node_id)
            if entry is not None and 0 <= slot < len(entry.outputs):
                values = entry.outputs[slot]
                if isinstance(values, (list, tuple)) and len(values) == 1:
                    return values[0]
            return None

        for path in sources:
            destination = (path.parent / "Civitai").resolve()
            if not destination.is_relative_to(root):
                raise ValueError("Export folder must stay inside the output directory.")
            started = perf_counter()
            try:
                copy, report = export(
                    path, destination, str(parent), resource_info, context, scalar
                )
            except (
                KeyError,
                IndexError,
                ValueError,
                TypeError,
                AttributeError,
                StopIteration,
            ) as error:
                reason = (
                    str(error)
                    if type(error) is ValueError
                    and str(error).startswith(
                        (
                            "Cannot recover",
                            "Cannot resolve",
                            "No supported",
                            "PNG ",
                            "Invalid link",
                            "Cyclic",
                            "Identify the exact",
                        )
                    )
                    else "Unresolved generation settings"
                )
                label = str(path.relative_to(root))
                details.append({"original": label, "copy": None, "warnings": [reason]})
                reports.append(
                    f"Original retained · {label}\nCivitai copy skipped · {reason}"
                )
                texts.append("No parameters written · " + reason)
                continue
            elapsed = round((perf_counter() - started) * 1000, 1)
            # The formatter places the parameters chunk before image data.
            with Image.open(copy) as png:
                width, height = png.size
                texts.append(png.info["parameters"])
            previews.append(
                {
                    "filename": copy.name,
                    "subfolder": str(destination.relative_to(root)),
                    "type": "output",
                }
            )
            details.append(
                {
                    "original": str(path.relative_to(root)),
                    "copy": str(copy.relative_to(root)),
                    "passes": len(report["passes"]),
                    "width": width,
                    "height": height,
                    "input_bytes": path.stat().st_size,
                    "output_bytes": copy.stat().st_size,
                    "elapsed_ms": elapsed,
                    "warnings": report["warnings"],
                }
            )
            reports.append(describe_export(details[-1], report))

        def batch_preview(values):
            if len(values) == 1:
                return values[0]
            return "\n\n".join(
                f"━━ IMAGE {i} OF {len(values)} ━━\n{value}"
                for i, value in enumerate(values, 1)
            )

        summary = batch_preview(reports)
        return {
            "ui": {
                "images": previews,
                "export_report": [summary],
                "png_parameters": texts,
            },
            "result": (
                json.dumps(details, ensure_ascii=False, indent=2),
                summary,
                batch_preview(texts),
            ),
        }


NODE_CLASS_MAPPINGS = {"SparkCivitaiExport": SparkCivitaiExport}
NODE_DISPLAY_NAME_MAPPINGS = {"SparkCivitaiExport": "Civitai · Format Saved PNG"}
