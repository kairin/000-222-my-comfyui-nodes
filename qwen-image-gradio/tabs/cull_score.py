"""Photo culling, steps 4 and 5: burst grouping and the weighted score (pure numpy/pandas; no model, no GPU).

Not a tab (no TAB_ID). Used by tabs/photo_cull.py. A port of the reference's cluster.py and score.compose()
(Jayasurya23/photo-culling):

- `group()`: a time split first (a gap longer than `time_gap` seconds between capture times starts a new block; photos
  without a capture time form one block of their own), then average-linkage clustering on cosine distance inside each
  block, cut at `threshold`. Group numbers follow capture order.
- `compose()`: each measure is min-max normalised WITHIN its group (sharpness only compares near-identical frames),
  weighted, summed, and divided by the sum of the weights (so a score is always 0..1, shown out of 10); the best frame
  of each group is its keeper; margin = keeper - runner-up (how sure the pick is); rank; a reason in words.
  Without a context prompt the context weight moves to subject sharpness. With object detection and the hard gate,
  only frames where the object was found can win (if none of a group has it, the best frame wins anyway).
- Manual picks (`apply_picks`) are keyed by the group's members, so they survive a re-weighting, and a regrouping that
  leaves the group as it was.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

DEFAULT_WEIGHTS = {"subject": 0.45, "sharp": 0.05, "expo": 0.20, "eyes": 0.15, "contrast": 0.05, "context": 0.10}
WEIGHT_LABELS = {"subject": "Subject sharpness", "eyes": "Eyes open", "sharp": "Whole-frame sharpness",
                 "expo": "Exposure", "contrast": "Contrast", "context": "Context match"}
TOO_CLOSE, CLEAR = 0.02, 0.10      # margins: below TOO_CLOSE "too close to call"; above CLEAR "clear"


# ---- grouping ----
def capture_order(df: pd.DataFrame) -> list[int]:
    """Row positions in capture order: photos with a time by time (then name), then the others by name."""
    ts = pd.to_datetime(df["timestamp"])
    timed = [i for i in range(len(df)) if pd.notna(ts.iloc[i])]
    untimed = [i for i in range(len(df)) if pd.isna(ts.iloc[i])]
    timed.sort(key=lambda i: (ts.iloc[i], df["name"].iloc[i]))
    untimed.sort(key=lambda i: df["name"].iloc[i])
    return timed + untimed


def time_blocks(df: pd.DataFrame, time_gap: float) -> list[list[int]]:
    """Blocks of row positions: a gap longer than time_gap seconds starts a new block. A gap of exactly 0 stays in the
    block (EXIF times are often whole seconds). Photos with no time: one block of their own. time_gap 0 (or less):
    no time split, every photo in one block."""
    ts = pd.to_datetime(df["timestamp"])
    order = capture_order(df)
    if time_gap <= 0:
        return [order]
    timed = [i for i in order if pd.notna(ts.iloc[i])]
    untimed = [i for i in order if pd.isna(ts.iloc[i])]
    blocks, current = [], []
    for i in timed:
        if current and time_gap > 0 and (ts.iloc[i] - ts.iloc[current[-1]]).total_seconds() > time_gap:
            blocks.append(current)
            current = []
        current.append(i)
    if current:
        blocks.append(current)
    if untimed:
        blocks.append(untimed)
    return blocks


def group(df: pd.DataFrame, vectors: np.ndarray, threshold: float, time_gap: float) -> np.ndarray:
    """A group number (1, 2, ... in capture order) for each row: time split, then a visual split inside each block."""
    labels = np.zeros(len(df), dtype=int)
    next_id = 1
    for block in time_blocks(df, time_gap):
        if len(block) == 1:
            sub = np.zeros(1, dtype=int)
        else:
            sub = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                          distance_threshold=float(threshold)).fit_predict(vectors[block])
        remap: dict[int, int] = {}
        for pos, lab in zip(block, sub, strict=True):   # block is in capture order: numbers follow it
            if lab not in remap:
                remap[lab] = next_id
                next_id += 1
            labels[pos] = remap[lab]
    return labels


# ---- scoring ----
def _norm(values: np.ndarray) -> np.ndarray:
    """Min-max within a group; one value, or all equal, scores 1."""
    span = float(np.ptp(values)) if len(values) else 0.0
    return np.ones_like(values, dtype=float) if len(values) == 1 or span < 1e-9 else (values - values.min()) / span


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def effective_weights(weights: dict, prompt_on: bool) -> dict:
    """The weights compose() uses: without a context prompt the context weight moves to subject sharpness."""
    w = {k: max(0.0, float(weights.get(k, DEFAULT_WEIGHTS[k]))) for k in DEFAULT_WEIGHTS}
    if not prompt_on:
        w["subject"] += w["context"]
        w["context"] = 0.0
    return w


def _reason(r: dict, win: dict, sharp_rank: int, n: int, is_winner: bool, prompt_on: bool, detecting: bool) -> str:
    """Why a frame placed where it did, in words (the reference's wording)."""
    if n == 1:
        return "only frame in its group"
    where = "on the face" if r["has_face"] else "on the subject"
    if is_winner:
        return f"sharpest {where} of {n}" if sharp_rank == 1 else "best overall balance"
    if detecting and win["detected"] and not r["detected"]:
        return f"object not detected, {_ordinal(sharp_rank)} sharpest {where}"
    if r["eyes"] < win["eyes"] - 0.15:
        blink = "eyes closed" if r["eyes"] < 0.2 else "eyes half shut"
        return f"{blink}, {_ordinal(sharp_rank)} sharpest {where}"
    parts = [f"{_ordinal(sharp_rank)} sharpest {where}"]
    deltas = [(win["exposure"] - r["exposure"], "darker exposure"), (win["contrast_n"] - r["contrast_n"],
                                                                      "flatter contrast")]
    if prompt_on:
        deltas.append((win["context_n"] - r["context_n"], "lower context match"))
    biggest, label = max(deltas, key=lambda d: d[0])
    if biggest > 0.03:
        parts.append(label)
    return ", ".join(parts)


def compose(df: pd.DataFrame, groups: np.ndarray, weights: dict, context: np.ndarray | None = None,
            detected: np.ndarray | None = None, hard_gate: bool = False) -> pd.DataFrame:
    """The weight pass: normalise within groups, weight, pick the keepers. Pure arithmetic (milliseconds).

    Args:
        df: the measured photos (sharpness, subject, exposure, contrast, eyes, has_face columns).
        groups: a group number per row (from group()).
        weights: subject, sharp, expo, eyes, contrast, context (any scale; the score is divided by their sum).
        context: a context value per photo (SigLIP similarity or OWLv2 confidence), or None without a prompt.
        detected: per photo, whether OWLv2 found the object (object detection only), else None.
        hard_gate: with detection, only frames with the object can win (a group with none keeps its best frame).

    Returns:
        A copy of df with group_id, group_size, the *_n columns, context, detected, score (0..1), is_winner, margin,
        rank and reason.
    """
    out = df.copy()
    n = len(out)
    prompt_on = context is not None
    detecting = detected is not None
    w = effective_weights(weights, prompt_on)
    total = sum(w.values()) or 1.0

    out["group_id"] = np.asarray(groups, dtype=int)
    out["context"] = np.asarray(context, dtype=float) if prompt_on else 0.0
    out["detected"] = np.asarray(detected, dtype=bool) if detecting else False
    codes, uniques = pd.factorize(out["group_id"].to_numpy())
    members = [np.flatnonzero(codes == g) for g in range(len(uniques))]

    cols = {k: out[k].to_numpy(dtype=float) for k in ("sharpness", "subject", "contrast", "context")}
    normed = {k: np.zeros(n) for k in cols}
    for p in members:
        for k in cols:
            normed[k][p] = _norm(cols[k][p]) if (k != "context" or prompt_on) else 0.0
    out["sharpness_n"], out["subject_n"] = normed["sharpness"], normed["subject"]
    out["contrast_n"], out["context_n"] = normed["contrast"], normed["context"]
    eyes = out["eyes"].to_numpy(dtype=float)
    expo = out["exposure"].to_numpy(dtype=float)
    score = (w["subject"] * normed["subject"] + w["sharp"] * normed["sharpness"] + w["expo"] * expo
             + w["eyes"] * eyes + w["contrast"] * normed["contrast"] + w["context"] * normed["context"]) / total
    out["score"] = score

    is_winner = np.zeros(n, dtype=bool)
    margin = np.zeros(n)
    rank = np.zeros(n, dtype=int)
    size = np.zeros(n, dtype=int)
    reasons = [""] * n
    det = out["detected"].to_numpy(dtype=bool)
    rows = out[["has_face", "eyes", "exposure"]].to_dict("records")
    for i, r in enumerate(rows):
        r.update(contrast_n=normed["contrast"][i], context_n=normed["context"][i], detected=bool(det[i]))
    for p in members:
        order = p[np.argsort(-score[p], kind="stable")]
        win = order[0]
        if hard_gate and detecting:
            hits = [i for i in order if det[i]]
            win = hits[0] if hits else order[0]
        is_winner[win] = True
        ordered = [win] + [i for i in order if i != win]
        rank[ordered] = np.arange(1, len(ordered) + 1)
        margin[p] = score[win] - (score[ordered[1]] if len(ordered) > 1 else 0.0)   # after the gate: the pick made
        size[p] = len(p)
        by_subject = list(p[np.argsort(-normed["subject"][p], kind="stable")])
        for i in p:
            reasons[i] = _reason(rows[i], rows[win], by_subject.index(i) + 1, len(p), i == win, prompt_on, detecting)
    out["group_size"] = size
    out["is_winner"] = is_winner
    out["margin"] = margin
    out["rank"] = rank
    out["reason"] = reasons
    return out


# ---- manual picks ----
def signature(scored: pd.DataFrame, gid: int) -> str:
    """A group's identity for manual picks: its members' ids, sorted."""
    return "|".join(sorted(scored.loc[scored["group_id"] == gid, "id"].astype(str)))


def apply_picks(scored: pd.DataFrame, picks: dict) -> pd.DataFrame:
    """Manual keepers ({signature: id}) over the computed ones, for the groups that are still the same."""
    if not picks:
        return scored
    out = scored.copy()
    for gid in out.loc[out["group_size"] > 1, "group_id"].unique():
        pick = picks.get(signature(out, gid))
        block = out["group_id"] == gid
        if pick is not None and (block & (out["id"] == pick)).any():
            out.loc[block, "is_winner"] = out.loc[block, "id"] == pick
    return out


# ---- the review queue ----
def order_queue(scored: pd.DataFrame, how: str) -> list[int]:
    """The bursts (groups of 2 or more) in review order: "tight" (smallest margin first: the calls a person should
    check), "capture" (capture order) or "largest" (most shots first). A single frame has nothing to review."""
    sizes = scored.groupby("group_id").size()
    multi = sizes[sizes > 1]
    if multi.empty:
        return []
    if how == "largest":
        return [int(g) for g in multi.sort_values(ascending=False, kind="stable").index]
    if how == "capture":
        return [int(g) for g in sorted(multi.index)]
    marg = scored.groupby("group_id")["margin"].first()
    return [int(g) for g in marg[multi.index].sort_values(kind="stable").index]


def out_of_ten(v: float) -> str:
    """A 0..1 score as "8.6" (out of 10, one decimal)."""
    return f"{max(0.0, min(1.0, float(v))) * 10:.1f}"


def blink_caught(block: pd.DataFrame) -> bool:
    """Someone blinked in a rejected frame and the keeper has open eyes."""
    win = block[block["is_winner"]]
    if win.empty:
        return False
    shut = block["has_landmarks"].astype(bool) & (block["eyes"] < 0.35) & ~block["is_winner"]
    return bool(shut.any()) and float(win["eyes"].iloc[0]) > 0.8


def burst_label(scored: pd.DataFrame, gid: int) -> str:
    """The queue line of a burst: "burst 12 · 5 shots · +0.08" ("too close" under 0.02), "· blink caught"."""
    block = scored[scored["group_id"] == gid]
    m = float(block["margin"].iloc[0])
    tag = "too close" if m < TOO_CLOSE else f"+{m:.2f}"
    return f"burst {gid} · {len(block)} shots · {tag}" + (" · blink caught" if blink_caught(block) else "")


def lede(win, rival, margin: float) -> str:
    """One sentence naming the measure that decided the burst, and how sure the pick is."""
    gaps = {"subject sharpness": float(win["subject_n"]) - float(rival["subject_n"]),
            "eyes open": float(win["eyes"]) - float(rival["eyes"]),
            "exposure": float(win["exposure"]) - float(rival["exposure"]),
            "whole-frame sharpness": float(win["sharpness_n"]) - float(rival["sharpness_n"]),
            "contrast": float(win["contrast_n"]) - float(rival["contrast_n"]),
            "context match": float(win["context_n"]) - float(rival["context_n"])}
    metric, gap = max(gaps.items(), key=lambda kv: kv[1])
    conf = ("**too close to call**: worth your eyes" if margin < TOO_CLOSE
            else "clear" if margin > CLEAR else "moderate")
    if gap <= 0.01:
        return (f"Margin **{margin:+.3f}** ({conf}). No single measure separates these: the pick is the sum of small "
                "differences.")
    return f"Decided by **{metric}** (+{gap:.2f} over the runner-up). Margin **{margin:+.3f}** ({conf})."
