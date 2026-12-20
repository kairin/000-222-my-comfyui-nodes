"""Photo culling: what the tab shows (galleries, tables, the review panel, the inspection crops). Not a tab.

No colours or CSS here (ui_style only): scores are text ("8.6 / 10"), the comparison is a Markdown table with arrows,
and the only drawn overlays (face and object boxes, inside the image) use the design's safelight colour.
"""
import os
import tempfile

import pandas as pd
from PIL import Image, ImageDraw

import ui_style as ui
from tabs import cull_ingest as ingest
from tabs.cull_score import burst_label, lede, out_of_ten

CROP_MAX = 1600        # the face crop is shown at native resolution, up to this long edge
FULL_MAX = 2048        # the whole frame, down to this long edge
SPAN_MAX = 0.55        # faces spanning more of the frame than this: show the whole photo instead of a crop


def save_jpeg(image: Image.Image, prefix: str = "cull_") -> str:
    """Save to a new temporary JPEG (one file per call) and return its path."""
    fd, path = tempfile.mkstemp(suffix=".jpg", prefix=prefix)
    os.close(fd)
    image.convert("RGB").save(path, quality=90)
    return path


# ---- the Scan sub-tab ----
def keeper_items(scored: pd.DataFrame) -> list[tuple[str, str]]:
    """(proxy, caption) for each keeper, the largest groups first."""
    win = scored[scored["is_winner"]].sort_values(["group_size", "group_id"], ascending=[False, True])
    return [(r.proxy, f"G{r.group_id} · {r.group_size} photo{'s' if r.group_size > 1 else ''} · "
                      f"{out_of_ten(r.score)} · {r.name}") for r in win.itertuples()]


def group_items(scored: pd.DataFrame) -> list[tuple[str, str]]:
    """(proxy, caption) for every photo, by group (largest first), best first inside a group."""
    df = scored.sort_values(["group_size", "group_id", "is_winner", "rank"], ascending=[False, True, False, True])
    return [(r.proxy, f"G{r.group_id} · {'★ keeper' if r.is_winner else f'#{r.rank}'} · {r.name}")
            for r in df.itertuples()]


def rejected_items(scored: pd.DataFrame) -> list[tuple[str, str]]:
    """(proxy, caption) for every rejected photo: the audit (a good frame here is a wrong call)."""
    df = scored[~scored["is_winner"]].sort_values(["group_id", "rank"])
    return [(r.proxy, f"G{r.group_id} · #{r.rank} · {out_of_ten(r.score)} · {r.reason}") for r in df.itertuples()]


def table(scored: pd.DataFrame, captions: dict | None = None) -> pd.DataFrame:
    """The scan table: one row per photo, by group."""
    df = scored.sort_values(["group_size", "group_id", "is_winner", "rank"], ascending=[False, True, False, True])
    out = pd.DataFrame({
        "group": df["group_id"], "file": df["name"], "keeper": df["is_winner"],
        "score /10": [round(float(v) * 10, 1) for v in df["score"]],
        "reason": df["reason"],
        "subject": df["subject"].round(1), "sharpness": df["sharpness"].round(1),
        "exposure": df["exposure"].round(3), "contrast": df["contrast"].round(1),
        "eyes": [round(float(e), 2) if m else None for e, m in zip(df["eyes"], df["has_landmarks"], strict=True)],
        "faces": [len(f) for f in df["faces"]],
        "time": [t.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(t) else "" for t in pd.to_datetime(df["timestamp"])],
    })
    if df["context"].astype(float).abs().sum() > 0:
        out["context"] = df["context"].astype(float).round(3)
    if captions:
        out["caption"] = [captions.get(i, "") for i in df["id"]]
    return out


def counts(scored: pd.DataFrame) -> str:
    """"N photos · G groups (B bursts, S singles) · K keepers"."""
    sizes = scored.groupby("group_id").size()
    return (f"{len(scored)} photos · {len(sizes)} groups ({int((sizes > 1).sum())} bursts, "
            f"{int((sizes == 1).sum())} singles) · {int(scored['is_winner'].sum())} keepers")


# ---- the Review sub-tab ----
def burst_order(block: pd.DataFrame) -> pd.DataFrame:
    """THE order of a burst on screen, best first (keeper first): the gallery and the click handler both use it."""
    return block.sort_values(["is_winner", "score", "id"], ascending=[False, False, True])


def burst_items(block: pd.DataFrame, selected: str | None) -> list[tuple[str, str]]:
    """(proxy, caption) of a burst, best first: "★ 8.6 · KEPT" / "#2 7.9 · eyes closed, ..."; ▶ marks the selected."""
    items = []
    for pos, r in enumerate(burst_order(block).itertuples(), start=1):
        cap = f"★ {out_of_ten(r.score)} · KEPT" if r.is_winner else f"#{pos} {out_of_ten(r.score)} · {r.reason}"
        if r.id == selected and not r.is_winner:
            cap = "▶ " + cap
        items.append((r.proxy, cap))
    return items


def burst_choices(scored: pd.DataFrame, order: list[int]) -> list[tuple[str, int]]:
    return [(burst_label(scored, g), int(g)) for g in order]


def headline(block: pd.DataFrame, gid: int, pos: int, total: int, selected) -> str:
    """The burst's first lines: what was kept, its place in the queue, and the lede (what decided it)."""
    ordered = burst_order(block)
    win = ordered.iloc[0]
    rival = selected if selected is not None and selected["id"] != win["id"] else ordered.iloc[1]
    return (f"**Burst {gid}** · {len(block)} shots · kept `{win['name']}` ({out_of_ten(win['score'])} / 10) · "
            f"{pos} of {total} in the queue\n\n{lede(win, rival, float(win['margin']))}")


ROWS = [("Subject / face sharpness", "subject_n"), ("Eyes open", "eyes"), ("Exposure", "exposure"),
        ("Whole-frame sharpness", "sharpness_n"), ("Contrast", "contrast_n")]


def metric_panel(row, win, prompt_on: bool) -> str:
    """The selected frame's measures out of 10, against the keeper (a Markdown table)."""
    rows = ROWS + ([("Context match", "context_n")] if prompt_on else [])
    lines = [f"Selected `{row['name']}`: **{out_of_ten(row['score'])}** / 10 (keeper "
             f"{out_of_ten(win['score'])})", "", "| measure | this | keeper | vs keeper |", "|---|---:|---:|---:|"]
    for label, col in rows:
        a, b = float(win[col]), float(row[col])
        if col == "eyes" and not (row["has_landmarks"] and win["has_landmarks"]):
            this = out_of_ten(b) if row["has_landmarks"] else "—"
            keep = out_of_ten(a) if win["has_landmarks"] else "—"
            lines.append(f"| {label} | {this} | {keep} | n/a |")
            continue
        d = (b - a) * 10
        arrow = "—" if abs(d) < 0.05 else (f"▲ {d:+.1f}" if d > 0 else f"▼ {d:+.1f}")
        lines.append(f"| {label} | {out_of_ten(b)} | {out_of_ten(a)} | {arrow} |")
    notes = []
    if not row["has_landmarks"]:
        notes.append("No face confirmed in this frame: the eyes score is neutral, not measured.")
    if row["detected"] or (prompt_on and float(row["context"]) > 0):
        notes.append(f"Context value {float(row['context']):.3f}.")
    when = pd.to_datetime(row["timestamp"])
    notes.append(f"{ingest.exif_line(row)}" + (f" · {when:%Y-%m-%d %H:%M:%S}" if pd.notna(when) else ""))
    if not row["is_winner"]:
        notes.append(f"Why it lost: {row['reason']}.")
    return "\n".join(lines) + "\n\n" + "  \n".join(notes)


# ---- inspection: the original file, not the proxy ----
def _draw(img: Image.Image, boxes, width: int) -> None:
    d = ImageDraw.Draw(img)
    for (x0, y0, x1, y1) in boxes:
        d.rectangle([x0 * img.width, y0 * img.height, x1 * img.width - 1, y1 * img.height - 1],
                    outline=ui.SAFELIGHT.c500, width=width)


def inspect(row, detections: dict | None = None) -> tuple[str | None, str, str | None]:
    """The face crop at native resolution and the whole frame (with face and object boxes drawn in), from the
    ORIGINAL file: a 512 px proxy cannot answer "is it in focus" or "are the eyes open".

    Returns:
        (crop path, crop label, whole-frame path). All confirmed faces are framed together; if they span more than
        55 % of the frame (or none was confirmed) the crop is the whole photo.
    """
    try:
        img = ingest.open_upright(row["path"])
    except Exception:  # noqa: BLE001 - the original went away (a temporary upload): use the proxy
        img = Image.open(row["proxy"]).convert("RGB")
    w, h = img.size
    faces = [f["box"] for f in (row["faces"] or [])]
    crop, label = None, f"{row['name']}: whole frame (no face confirmed)"
    if faces:
        x0 = min(b[0] for b in faces) * w
        y0 = min(b[1] for b in faces) * h
        x1 = max(b[2] for b in faces) * w
        y1 = max(b[3] for b in faces) * h
        pad = 0.3 * max(max((b[2] - b[0]) * w, (b[3] - b[1]) * h) for b in faces)
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        if (x1 - x0) > SPAN_MAX * w or (y1 - y0) > SPAN_MAX * h:
            label = f"{row['name']}: whole frame ({len(faces)} faces span most of it)"
        else:
            crop = img.crop((int(x0), int(y0), int(x1), int(y1)))
            label = (f"{row['name']}: {'face' if len(faces) == 1 else f'{len(faces)} faces'} at native "
                     f"resolution ({crop.width} x {crop.height} px of {w} x {h})")
    if crop is None:
        crop = img.copy()
    if max(crop.size) > CROP_MAX:
        crop.thumbnail((CROP_MAX, CROP_MAX), Image.Resampling.LANCZOS)
    full = img
    if max(full.size) > FULL_MAX:
        full = full.copy()
        full.thumbnail((FULL_MAX, FULL_MAX), Image.Resampling.LANCZOS)
    else:
        full = full.copy()
    line = max(2, round(max(full.size) / 500))
    _draw(full, faces, line)
    if detections:
        _draw(full, [b[:4] for b in detections.get("boxes", [])], line)
    return save_jpeg(crop, "cull_crop_"), label, save_jpeg(full, "cull_full_")
