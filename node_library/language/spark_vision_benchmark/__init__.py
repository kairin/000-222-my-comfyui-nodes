import base64
import csv
import hashlib
import io
import json
import time
from datetime import datetime
from pathlib import Path

import folder_paths
import requests
from PIL import Image, ImageOps


SERVER = "http://127.0.0.1:18200"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def vision_models(session):
    response = session.get(SERVER + "/v1/models", timeout=10)
    response.raise_for_status()
    return [item["id"] for item in response.json()["data"]
            if item.get("source") == "preset"
            and "image" in item.get("architecture", {}).get("input_modalities", [])]


def image_data(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    data = buffer.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii"), hashlib.sha256(data).hexdigest()


class SparkVisionBenchmark:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image_folder": ("STRING", {"default": str(Path(folder_paths.get_input_directory()) / "vision-benchmark")}),
            "models": ("STRING", {"default": "all", "multiline": True, "tooltip": "Enter all or one llama.cpp model ID per line."}),
            "instructions": ("STRING", {"default": "Describe the visible contents accurately. Do not guess about details you cannot see.", "multiline": True}),
            "max_tokens": ("INT", {"default": 384, "min": 32, "max": 2048}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("results_folder",)
    FUNCTION = "run"
    CATEGORY = "llama.cpp/benchmark"
    OUTPUT_NODE = True

    def run(self, image_folder, models, instructions, max_tokens):
        folder = Path(image_folder).expanduser()
        if not folder.is_dir():
            raise ValueError(f"Image folder does not exist: {folder}")
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not images:
            raise ValueError(f"No JPG, PNG, or WebP images found in {folder}")
        session = requests.Session()
        session.trust_env = False
        available = vision_models(session)
        chosen = available if models.strip().lower() == "all" else [x.strip() for x in models.splitlines() if x.strip()]
        if not chosen:
            raise ValueError("No image-capable models were selected.")
        unknown = [model for model in chosen if model not in available]
        if unknown:
            raise ValueError("Unknown or non-vision models: " + ", ".join(unknown))
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        destination = Path(folder_paths.get_output_directory()) / "vision-benchmarks" / stamp
        destination.mkdir(parents=True, exist_ok=False)
        details = {"image_folder": str(folder.resolve()), "models": chosen, "instructions": instructions,
                   "max_tokens": max_tokens, "temperature": 0, "images": [p.name for p in images]}
        (destination / "settings.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
        results = destination / "descriptions.csv"
        count = 0
        with results.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=["model", "image", "image_sha256", "description", "status", "error", "seconds", "correct_facts", "incorrect_claims", "missed_facts", "notes"])
            writer.writeheader()
            output.flush()
            for model in chosen:
                for path in images:
                    start = time.monotonic()
                    row = {"model": model, "image": path.name}
                    try:
                        encoded, row["image_sha256"] = image_data(path)
                        body = {"model": model, "messages": [{"role": "user", "content": [
                            {"type": "text", "text": instructions},
                            {"type": "image_url", "image_url": {"url": encoded}}]}],
                            "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none"}
                        response = session.post(SERVER + "/v1/chat/completions", json=body, timeout=(5, 600))
                        response.raise_for_status()
                        choice = response.json()["choices"][0]
                        row["description"] = choice["message"].get("content") or ""
                        row["status"] = "truncated" if choice.get("finish_reason") == "length" else "ok"
                        if not row["description"].strip():
                            row["status"] = "error"
                            row["error"] = "Empty response"
                    except Exception as error:
                        row["status"] = "error"
                        row["error"] = str(error)[:500]
                    row["seconds"] = round(time.monotonic() - start, 2)
                    writer.writerow(row)
                    output.flush()
                    count += 1
        text = f"Saved {count} model-image results to {results}. Add manual scores before calculating accuracy."
        return {"ui": {"text": [text]}, "result": (str(destination),)}


class SparkVisionBenchmarkScores:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"results_folder": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("summary",)
    FUNCTION = "score"
    CATEGORY = "llama.cpp/benchmark"
    OUTPUT_NODE = True

    def score(self, results_folder):
        path = Path(results_folder) / "descriptions.csv"
        groups = {}
        with path.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                group = groups.setdefault(row["model"], {"reviewed": 0, "unreviewed": 0, "errors": 0, "correct": 0, "incorrect": 0, "missed": 0})
                if row["status"] != "ok":
                    group["errors"] += 1
                    continue
                values = [row.get(name, "").strip() for name in ("correct_facts", "incorrect_claims", "missed_facts")]
                if any(not value for value in values):
                    group["unreviewed"] += 1
                    continue
                try:
                    correct, incorrect, missed = [int(value) for value in values]
                except ValueError as error:
                    raise ValueError(f"Scores must be whole numbers: {row['model']} / {row['image']}") from error
                if min(correct, incorrect, missed) < 0:
                    raise ValueError(f"Scores must not be negative: {row['model']} / {row['image']}")
                group["reviewed"] += 1
                group["correct"] += correct
                group["incorrect"] += incorrect
                group["missed"] += missed
        lines = ["Manual review results: factual precision = correct / (correct + incorrect); fact recall = correct / (correct + missed)."]
        for model, group in groups.items():
            c, i, m = group["correct"], group["incorrect"], group["missed"]
            precision = f"{100*c/(c+i):.1f}%" if c+i else "n/a"
            recall = f"{100*c/(c+m):.1f}%" if c+m else "n/a"
            lines.append(f"{model}: precision {precision}, recall {recall}; reviewed {group['reviewed']}, unreviewed {group['unreviewed']}, errors/truncated {group['errors']}.")
        summary = "\n".join(lines)
        (path.parent / "summary.txt").write_text(summary + "\n", encoding="utf-8")
        return {"ui": {"text": [summary]}, "result": (summary,)}


NODE_CLASS_MAPPINGS = {"SparkVisionBenchmark": SparkVisionBenchmark, "SparkVisionBenchmarkScores": SparkVisionBenchmarkScores}
NODE_DISPLAY_NAME_MAPPINGS = {"SparkVisionBenchmark": "llama.cpp Vision Benchmark", "SparkVisionBenchmarkScores": "llama.cpp Vision Benchmark Scores"}
