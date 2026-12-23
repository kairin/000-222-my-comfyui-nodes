"""Photo culling: the Export sub-tab's files (a CSV report, a JSON summary, a zip of the keepers, a copy into the
app's output folder). Not a tab. Nothing is ever deleted: the rejected photos stay where they were, and the report
says why each one lost.

Keepers are the ORIGINAL files (not the proxies), under unique names. With captions, each keeper gets a .txt file of
the same name (the image + caption layout that LoRA training tools read).
"""
import json
import os
import shutil
import tempfile
import zipfile
from datetime import datetime

import pandas as pd

REPORT_NAME = "culling_report.csv"
OUTPUT_SUBFOLDER = "culling"
FREE_FLOOR = 1 * 1024**3          # leave at least 1 GB free in the output folder
COLUMNS = ["file", "status", "group_id", "group_size", "rank", "score", "margin", "reason", "timestamp", "subject",
           "subject_n", "has_face", "eyes", "has_landmarks", "faces", "sharpness", "sharpness_n", "exposure",
           "contrast", "contrast_n", "context", "context_n", "detected", "iso", "focal", "aperture", "shutter",
           "width", "height", "caption"]


def report(scored: pd.DataFrame, captions: dict | None = None, source: str = "upload") -> pd.DataFrame:
    """One row per photo: kept or rejected, the scores, the measures, why it lost, EXIF and the caption."""
    df = scored.sort_values(["group_id", "rank"]).copy()
    df["file"] = df["name"]
    df["status"] = df["is_winner"].map({True: "kept", False: "rejected"})
    df["score"] = df["score"].astype(float).round(4)
    df["margin"] = df["margin"].astype(float).round(4)
    df["faces"] = [len(f) for f in df["faces"]]
    df["eyes"] = [round(float(e), 3) if m else None for e, m in zip(df["eyes"], df["has_landmarks"], strict=True)]
    df["caption"] = [(captions or {}).get(i, "") for i in df["id"]]
    for col in ("subject", "sharpness", "contrast"):
        df[col] = df[col].astype(float).round(2)
    for col in ("subject_n", "sharpness_n", "contrast_n", "context", "context_n", "exposure"):
        df[col] = df[col].astype(float).round(4)
    cols = [c for c in COLUMNS if c in df.columns]
    if source == "folder":
        cols.insert(1, "path")
    return df[cols].reset_index(drop=True)


def _folder(prefix: str) -> str:
    return tempfile.mkdtemp(prefix=prefix)


def write_csv(rep: pd.DataFrame, folder: str | None = None) -> str:
    path = os.path.join(folder or _folder("photo_cull_"), REPORT_NAME)
    rep.to_csv(path, index=False)
    return path


def write_summary(scored: pd.DataFrame, meta: dict, captions: dict | None = None) -> list[str]:
    """The Scan sub-tab's files: the CSV report and a JSON summary (settings, groups, keepers, members)."""
    folder = _folder("photo_cull_")
    rep = report(scored, captions, meta.get("source", "upload"))
    csv_path = write_csv(rep, folder)
    groups = []
    for gid, block in scored.sort_values(["group_id", "rank"]).groupby("group_id", sort=True):
        win = block[block["is_winner"]]
        groups.append({"group": int(gid), "size": len(block),
                       "keeper": str(win["name"].iloc[0]) if len(win) else None,
                       "margin": round(float(block["margin"].iloc[0]), 4),
                       "members": [{"file": r.name, "keeper": bool(r.is_winner), "rank": int(r.rank),
                                    "score": round(float(r.score), 4), "reason": r.reason}
                                   for r in block.itertuples()]})
    json_path = os.path.join(folder, "photo_cull.json")
    with open(json_path, "w") as f:
        json.dump({**meta, "photos": len(scored), "groups": groups}, f, indent=1, default=str)
    return [csv_path, json_path]


def _keeper_files(scored: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(original path, file name to write, photo id) for each keeper."""
    win = scored[scored["is_winner"]].sort_values(["group_id"])
    return [(r.path, r.name, r.id) for r in win.itertuples()]


def zip_keepers(scored: pd.DataFrame, rep: pd.DataFrame, captions: dict | None = None) -> tuple[str, int, list[str]]:
    """A zip of the keepers' original files (stored, not recompressed), their caption .txt files and the report.

    Returns:
        (zip path, keepers written, names that could not be read).
    """
    folder = _folder("photo_cull_zip_")
    path = os.path.join(folder, f"keepers_{datetime.now():%Y%m%d-%H%M%S}.zip")
    written, missing = 0, []
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for src, name, pid in _keeper_files(scored):
            if not src or not os.path.isfile(src):
                missing.append(name)
                continue
            z.write(src, f"keepers/{name}")
            text = (captions or {}).get(pid)
            if text:
                z.writestr(f"keepers/{os.path.splitext(name)[0]}.txt", text + "\n")
            written += 1
        z.writestr(REPORT_NAME, rep.to_csv(index=False))
    return path, written, missing


def output_root() -> str | None:
    """QWEN_OUTPUT_DIR (the Colab app sets it to its Google Drive output folder), or None if it is not set."""
    value = os.environ.get("QWEN_OUTPUT_DIR", "").strip()
    return os.path.expanduser(value) if value else None


def save_to_output(scored: pd.DataFrame, rep: pd.DataFrame, captions: dict | None = None) -> tuple[str, int, list]:
    """Copy the keepers (originals), their captions and the report to QWEN_OUTPUT_DIR/culling/<date-time>/.

    Refuses if that would leave less than 1 GB free there (on Colab the free space is the runtime's disk).

    Returns:
        (folder, keepers copied, names that could not be read).
    """
    root = output_root()
    if not root:
        raise ValueError("QWEN_OUTPUT_DIR is not set.")
    files = _keeper_files(scored)
    need = sum(os.path.getsize(src) for src, _, _ in files if src and os.path.isfile(src))
    os.makedirs(root, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free - need < FREE_FLOOR:
        raise ValueError(f"Not enough free space in {root}: {need / 1e9:.2f} GB to copy, {free / 1e9:.2f} GB free "
                         f"(at least {FREE_FLOOR / 1024**3:.0f} GB must stay free).")
    dest = os.path.join(root, OUTPUT_SUBFOLDER, datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(dest, exist_ok=True)
    copied, missing = 0, []
    for src, name, pid in files:
        if not src or not os.path.isfile(src):
            missing.append(name)
            continue
        shutil.copy2(src, os.path.join(dest, name))
        text = (captions or {}).get(pid)
        if text:
            with open(os.path.join(dest, os.path.splitext(name)[0] + ".txt"), "w", encoding="utf-8") as f:
                f.write(text + "\n")
        copied += 1
    rep.to_csv(os.path.join(dest, REPORT_NAME), index=False)
    return dest, copied, missing
