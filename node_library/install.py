"""Preview or install selected packages into an existing ComfyUI custom_nodes directory."""

import argparse
import json
import shutil
from pathlib import Path

LIB = Path(__file__).resolve().parent
ROOT = LIB.parent
LEGACY_OUTPUT = "ComfyUI-Civitai-Two-Pass"


def plan(names):
    packages = json.loads((LIB / "inventory.json").read_text())
    paths = {"custom_nodes/spark_node_details"}
    for name in names:
        if name == LEGACY_OUTPUT:
            name = "spark_image_output"
        selected = [
            entry for key, entry in packages.items() if name in (key, entry["group"])
        ]
        if not selected:
            raise ValueError(f"Unknown package or group: {name}")
        for entry in selected:
            paths.update(entry["sources"])
    result = []
    for path in sorted(paths):
        source = ROOT / path
        if not source.exists() or not source.resolve().is_relative_to(ROOT):
            raise ValueError(f"Missing or external package: {path}")
        result.append(source)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("custom_nodes", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not args.custom_nodes.is_dir() or args.custom_nodes.name != "custom_nodes":
        parser.error("Specify the existing custom_nodes directory")
    try:
        sources = plan(args.names)
    except ValueError as exc:
        parser.error(str(exc))
    for source in sources:
        target = args.custom_nodes / source.name
        legacy = args.custom_nodes / LEGACY_OUTPUT
        if source.name == "spark_image_output" and (legacy.exists() or legacy.is_symlink()):
            print("KEEP", legacy, "Review and rename the original package before installing spark_image_output.")
            continue
        if target.exists() or target.is_symlink():
            print("KEEP", target)
            continue
        print("INSTALL" if args.apply else "PREVIEW", target)
        if not args.apply:
            continue
        if source.is_dir():
            shutil.copytree(
                source,
                target,
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    ".ruff_cache",
                    "*.pyc",
                    ".pytest_cache",
                    ".git",
                    ".env*",
                    "*.log",
                ),
            )
        else:
            with source.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)


if __name__ == "__main__":
    main()
