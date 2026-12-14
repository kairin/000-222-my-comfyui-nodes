"""Rehearse the 48 public-fixture cases offline with no server or image access.

Run from the repository root with
`uv run --no-project python -m scripts.auto_remove_replace.rehearse`.
Use a fresh output folder. This never prepares a private photo or a live command.
"""

import argparse
import io
import json
import shlex
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path

from . import build, graph, run

PREFIX = build.CHECK_FILENAME_PREFIX
REMOVE = "2 · REMOVE  (one item per line, loose words are fine)"
REPLACE = "3 · REPLACE  (old > new, or just the old item)"
PAINT = "Use painted area for anatomy"
PHOTO = "1 · Photo to edit.image"
FILL = "Use fast fill for background clutter.value"
B = "autoedit-check-b.png"
C = "autoedit-check-c.png"
R = "autoedit-check-r.png"
PAINTED = "autoedit-check-a-painted.png"


def override(api, settings):
    """Catch misspelled inputs before the runner can silently insert them."""
    for key in settings:
        title, field = key.rsplit(".", 1)
        matches = [
            node["inputs"]
            for node in api.values()
            if node.get("_meta", {}).get("title") == title
        ]
        if len(matches) != 1 or field not in matches[0]:
            raise ValueError(f"Expected one existing input for {key!r}")
    return run.apply_overrides(
        api, [f"{key}={value}" for key, value in settings.items()]
    )


def lists(remove="", replace=""):
    return {REMOVE + ".value": remove, REPLACE + ".value": replace}


def cases():
    profile = json.loads(build.DEFAULT_PROFILE.read_text())
    catalogue = build._load_catalogue()
    for name in "bcr":
        yield (
            f"image-{name}",
            build._build_test_image_api(name, profile, catalogue),
            "Confirm 1024×1024 and all prompt items and counts in test_images.json.",
        )
    for probe, rule in [("2a", "Contains score."), ("2b", "No score.")]:
        yield f"probe-{probe}", build._build_probe_api(probe, profile, catalogue), rule

    builder = build.GraphBuilder(catalogue, profile)
    build._populate_builder(builder, graph, profile)
    _, api = builder.build()
    full = override(
        api,
        {
            "Prefix: edited.value": PREFIX,
            "Prefix: not edited.value": PREFIX + "_NOT_EDITED",
        },
    )
    yield (
        "probe-3",
        override(full, lists()),
        "NOT_EDITED with no planner, detector, fill or sampler execution.",
    )
    planner = build._prune_planner_only(api)
    for index, changes in enumerate(
        [
            {},
            {PHOTO: B, **lists("red ceramic mug", "yellow tennis ball > orange")},
            {PHOTO: C, **lists("straw sun hat", "soccer ball > watermelon")},
            {PHOTO: B, **lists("pair of sunglasses", "blue watering can > flower pot")},
        ],
        1,
    ):
        for i in range(1, 6):
            yield (
                f"P{index}-{i}",
                override(planner, changes),
                "SC-003 across 20 calls per contracts/planner-plan.md, including ≥4/5 counts in P4.",
            )

    def checked(settings, phrases=()):
        prompt = deepcopy(full)
        build._add_check_outputs(prompt, len(phrases))
        slots = {
            f"MEASURE phrase {i}.value": phrase for i, phrase in enumerate(phrases, 1)
        }
        return override(prompt, settings | slots)

    for i in range(1, 4):
        yield (
            f"S1-{i}",
            checked({}, ("eyes", "sunglasses")),
            "Eyes and no fill 3/3, sunglasses ≤10% remaining 2/3, ≤0.5% outside +16 px. Check both sizes once (S7).",
        )
    empty = "NOT_EDITED, zero changes, nothing asked."
    yield "S2", checked(lists()), empty
    yield (
        "S3",
        checked(lists("", "swimming pool > a koi pond")),
        "Replacement EDITED in ≤60 s warm.",
    )
    yield (
        "S4",
        checked(
            {"llama.cpp · PLAN the edit (reads photo + your lists).max_tokens": 20}
        ),
        "NOT_EDITED, zero changes, raw answer and no usable targets.",
    )
    yield (
        "S5",
        checked(lists("zebra")),
        "Notes name zebra, NOT_EDITED naming target or ≤0.1% changed.",
    )
    yield "S6", checked(lists("  \n ")), empty
    for i in range(1, 4):
        yield (
            f"G1-{i}",
            checked({FILL: True, "Fast fill targets.on_true": "sunglasses"}, ("eyes",)),
            "No guarded pixels changed in fill, eyes found, guard warning 3/3.",
        )
    for i in range(1, 5):
        if i <= 2:
            photo = B
            first = "pair of sunglasses" if i == 1 else "pairs of sunglasses"
            items = [
                "sunglasses:8",
                "red ceramic mug",
                "yellow tennis ball",
                "blue watering can",
                "wooden bench",
                "garden wall",
            ]
        else:
            photo = C
            first = "green glass bottle" if i == 3 else "green glass bottles"
            items = [
                "green glass bottle:8",
                "straw sun hat",
                "red cooler box",
                "soccer ball",
                "folded blue umbrella",
                "picnic table",
            ]
        yield (
            f"C{i}",
            checked({PHOTO: photo, **lists("\n".join([first, *items[1:]]))}, items),
            "≥5/6 lose ≥80% area, repeated item loses ≥90%, ≤0.5% outside +16 px.",
        )
    for i in (5, 6):
        yield (
            f"C{i}",
            checked(
                {
                    PHOTO: C,
                    FILL: True,
                    **lists("straw sun hat\nred cooler box\nsoccer ball"),
                }
            ),
            "Hat excluded from fill and both free-standing items gone.",
        )
    yield (
        "C7",
        checked({PHOTO: C, FILL: True, **lists("red cooler box\nsoccer ball")}),
        "Zero changes outside pasted fill area, record raw count too.",
    )
    for i, photo in enumerate((profile["photo"], B, PAINTED, B), 1):
        settings = {
            PHOTO: photo,
            "Anatomy reference.image": R,
            "Anatomy from reference.value": True,
            PAINT + ".value": i >= 3,
            **lists(),
        }
        rule = "≥30 words, part named, ≤0.5% outside +16 px, no halo at 2×."
        if i == 3:
            rule += " Painted overlap ≥0.95."
        if i == 4:
            rule = "NOT_EDITED, zero changes, nothing painted warning."
        yield f"A{i}", checked(settings), rule


def prepare(root):
    api_dir = root / "api"
    window = root / "window.md"
    if window.exists():
        raise FileExistsError(window)
    api_dir.mkdir(parents=True, exist_ok=False)
    rows = [
        "# Offline rehearsal with public placeholders only",
        "",
        f"Reserved names are {B}, {C}, {R} and {PAINTED}. No files uploaded or photos prepared.",
        "",
    ]
    for case, prompt, rule in cases():
        path = api_dir / f"{case}.json"
        with path.open("x") as stream:
            json.dump(prompt, stream, ensure_ascii=False, indent=2)
        args = ["--api", str(path), "--case", case, "--dry-run"]
        output = io.StringIO()
        with redirect_stdout(output):
            code = run.main(args, client_factory=reject_client)
        result = json.loads(output.getvalue()) if not code else {}
        if (
            not result.get("dry_run")
            or result.get("prompt") != prompt
            or result.get("case") != case
        ):
            raise RuntimeError(f"Rehearsal failed for {case} (exit {code})")
        rows.append(
            f"- {case} `uv run --no-project python scripts/auto_remove_replace/run.py {shlex.join(args)}` — {rule}"
        )
    with window.open("x") as stream:
        stream.write("\n".join(rows) + "\n")


def reject_client(*args, **kwargs):
    raise RuntimeError("Offline rehearsal cannot create a server client")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tmp/auto-remove-replace"))
    prepare(parser.parse_args().out)
