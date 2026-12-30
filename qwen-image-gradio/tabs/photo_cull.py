"""Culling tab: group a shoot into bursts, score every frame, pick and explain the keeper of each burst, let a person
overrule it, map the groups, caption the keepers and export them. A port of every feature of the Space
Jayasurya23/photo-culling ("BLIP: Burst Localisation & Image Pruning"), inside the lab's design, for curating datasets
from one's own photos. Four sub-tabs:

- Scan (the public API, `photo_cull`): photos in (uploads; a local folder where the app is not public), EXIF capture
  times, one decode per photo; pixel measures on the CPU (cull_measure); DINOv3 vectors on the GPU (dinov3_model);
  burst grouping (a time split, then a visual split; cull_score); an optional context prompt (SigLIP scene similarity
  or OWLv2 object detection, cull_models); the weighted score and one keeper per group.
- Review: the bursts in a queue (tightest calls first), each frame best first with its score out of 10 and the reason
  it placed; click a frame to compare it with the keeper (a crop of the face from the ORIGINAL file), keep it instead,
  undo. Weight sliders re-rank at once (no model run).
- Map: the DINOv3 vectors in 2D (UMAP, or t-SNE without umap-learn) and a burst's similarity heatmap (cull_map).
- Export: local captions of the keepers (Florence-2 or BLIP), a CSV report, a zip of the keepers (originals, caption
  .txt files), and a copy into QWEN_OUTPUT_DIR/culling when that is set (cull_export). Nothing is deleted.

The template for a tool module: see tabs/README.md and tabs/yolo26.py.
"""
import concurrent.futures
import hashlib
import os
import tempfile
import time

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

import ui_style as ui
from tabs import cull_export as export
from tabs import cull_ingest as ingest
from tabs import cull_map as cmap
from tabs import cull_measure as measure
from tabs import cull_models as models
from tabs import cull_score as score
from tabs import cull_views as views
from tabs import dinov3_model as dm
from tabs import photo_history

TAB_ID = "photo_cull"
TAB_LABEL = "Culling"

MAX_PHOTOS = ingest.MAX_PHOTOS
THRESHOLD_RANGE = (0.02, 0.60)
TUNED = {"ViT-B/16": 0.275}     # the reference's measured in-block threshold (4 shoots, 3 cameras)
TIME_GAP_RANGE = (0.0, 60.0)
DEFAULT_TIME_GAP = 2.0
SIGLIP_MODE = "Scene similarity (SigLIP)"
DETECT_MODE = "Object detection (OWLv2)"
SORTS = {"Tightest calls first": "tight", "Capture order": "capture", "Largest bursts first": "largest"}
W = score.DEFAULT_WEIGHTS
WORKERS = max(1, min(8, os.cpu_count() or 2))


def default_threshold(key: str) -> float:
    """The grouping threshold a backbone starts at: 0.275 for ViT-B/16 (measured by the reference, inside time
    blocks); the others scale the lab's first guesses by the same factor (not measured)."""
    if key in TUNED:
        return TUNED[key]
    base = getattr(dm.BACKBONES.get(key), "threshold", 0.15)
    return round(base * TUNED["ViT-B/16"] / 0.15 / 0.005) * 0.005


def _weights(subject, eyes, sharp, expo, contrast, context) -> dict:
    return {"subject": float(subject), "eyes": float(eyes), "sharp": float(sharp), "expo": float(expo),
            "contrast": float(contrast), "context": float(context)}


def _fingerprint(paths: list[str], backbone: str) -> str:
    """The same files (path, size, modification time) with the same backbone: the last scan can be reused."""
    parts = []
    for p in paths:
        try:
            st = os.stat(p)
            parts.append(f"{p}|{st.st_size}|{int(st.st_mtime)}")
        except OSError:
            parts.append(p)
    return hashlib.sha1(("\n".join(parts) + "\n" + backbone).encode()).hexdigest()


def _open_and_measure(paths: list[str], source: str, progress) -> tuple[pd.DataFrame, list[Image.Image], list[str]]:
    """Open every photo once (thread pool), measure it, save its proxy. Returns (photos, proxies, skipped names)."""
    folder = tempfile.mkdtemp(prefix="photo_cull_")
    names = ingest.unique_names(paths)
    measure.prepare()   # the landmark model, in the main process (downloaded once)

    def work(i: int):
        work_img, proxy, exif, size = ingest.open_photo(paths[i])
        m = measure.measure(work_img, proxy)
        proxy_path = os.path.join(folder, f"{i:03d}_{os.path.splitext(names[i])[0][:60]}.jpg")
        proxy.save(proxy_path, quality=ingest.PROXY_QUALITY)
        return proxy, exif, size, m, proxy_path

    results: dict[int, tuple] = {}
    skipped = []
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(work, i): i for i in range(len(paths))}
        for done, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            i = futures[fut]
            if done % 8 == 0 or done == len(paths):
                progress(0.05 + 0.55 * done / len(paths), desc=f"Opening and measuring {done}/{len(paths)}")
            try:
                results[i] = fut.result()
            except Exception:  # noqa: BLE001 - not an image, or a format Pillow cannot read (RAW; HEIC without pi-heif)
                skipped.append(names[i])
    rows, proxies = [], []
    for i in sorted(results):
        proxy, exif, size, m, proxy_path = results[i]
        stamp, how = exif["timestamp"], "exif"
        if stamp is None and source == "folder":
            stamp, how = ingest.file_time(paths[i]), "file"
        rows.append({"id": names[i], "name": names[i], "path": paths[i], "proxy": proxy_path,
                     "timestamp": pd.Timestamp(stamp) if stamp else pd.NaT, "time_source": how if stamp else "",
                     "iso": exif["iso"], "focal": exif["focal"], "aperture": exif["aperture"],
                     "shutter": exif["shutter"], "width": size[0], "height": size[1], **m})
        proxies.append(proxy)
    if not rows:
        raise gr.Error("None of the files could be read as a photo"
                       + (f" (for example {', '.join(skipped[:3])})." if skipped else "."))
    return pd.DataFrame(rows), proxies, skipped


def _proxies(state: dict) -> list[Image.Image]:
    return [Image.open(p).convert("RGB") for p in state["photos"]["proxy"]]


def _context(state: dict, prompt: str, mode: str, progress) -> dict | None:
    """The context values for the prompt (cached in the state per mode and prompt), or None without a prompt."""
    prompt = (prompt or "").strip()
    if not prompt:
        return None
    if mode not in (SIGLIP_MODE, DETECT_MODE):
        raise gr.Error(f"Pick a context method: {SIGLIP_MODE} or {DETECT_MODE}.")
    key = [mode, prompt]
    cached = state.get("context")
    if cached and cached["key"] == key:
        return cached
    if mode == DETECT_MODE:
        if not models.detection_available():
            raise gr.Error("Object detection needs a GPU (OWLv2 takes minutes per photo batch on a CPU). Use scene "
                           "similarity, or set ALLOW_CPU_DETECTION=1 to try anyway.")
        queries = models.parse_queries(prompt)
        dets = models.owl(_proxies(state), queries, progress)
        scores = np.array([d["score"] for d in dets], dtype=float)
        ctx = {"key": key, "scores": scores, "detected": scores > 0, "boxes": [d["boxes"] for d in dets],
               "model": "OWLv2"}
    else:
        progress(0.75, desc="Matching the context prompt (SigLIP)")
        need = state.get("siglip") is None
        img, txt = models.siglip(_proxies(state) if need else None, [prompt])
        if need:
            state["siglip"] = img
        ctx = {"key": key, "scores": state["siglip"] @ txt[0], "detected": None, "boxes": None, "model": "SigLIP"}
    state["context"] = ctx
    return ctx


def _apply(state: dict, threshold, time_gap, prompt, mode, gate, weights: dict, progress) -> dict:
    """Group, add the context, score, keep the manual picks, and set the review queue. Returns a new state."""
    lo, hi = THRESHOLD_RANGE
    if not lo <= float(threshold) <= hi:
        raise gr.Error(f"The grouping threshold must be between {lo} and {hi}.")
    if not TIME_GAP_RANGE[0] <= float(time_gap) <= TIME_GAP_RANGE[1]:
        raise gr.Error(f"The time gap must be between {TIME_GAP_RANGE[0]:g} and {TIME_GAP_RANGE[1]:g} seconds.")
    state = dict(state)
    ctx = _context(state, prompt, mode, progress)
    t = time.perf_counter()
    groups = score.group(state["photos"], state["vectors"], float(threshold), float(time_gap))
    detecting = ctx is not None and ctx["detected"] is not None
    scored = score.compose(state["photos"], groups, weights, ctx["scores"] if ctx else None,
                           ctx["detected"] if detecting else None, bool(gate) and detecting)
    scored = score.apply_picks(scored, state.get("picks", {}))
    order = score.order_queue(scored, state.get("sort", "tight"))
    gid = state.get("gid") if state.get("gid") in order else (order[0] if order else None)
    state.update(scored=scored, order=order, gid=gid, rival=None,
                 settings={"threshold": float(threshold), "time_gap": float(time_gap), "prompt": (prompt or "").strip(),
                           "mode": mode, "hard_gate": bool(gate) and detecting, "weights": weights})
    state["timings"] = {**state.get("timings", {}), "group+score": time.perf_counter() - t}
    return state


def _meta(state: dict) -> dict:
    s = state["settings"]
    return {"backbone": state["backbone"], "repo": dm.BACKBONES[state["backbone"]].repo, "source": state["source"],
            "threshold": s["threshold"], "time_gap_s": s["time_gap"], "context_prompt": s["prompt"],
            "context_method": s["mode"] if s["prompt"] else None, "hard_gate": s["hard_gate"],
            "weights": s["weights"], "skipped": state["skipped"]}


def _status(state: dict) -> str:
    """The result line: models | what was found | seconds."""
    scored, photos = state["scored"], state["photos"]
    n = len(photos)
    used = [dm.short_name(state["backbone"])]
    ctx = state.get("context") if state["settings"]["prompt"] else None
    if ctx:
        used.append(ctx["model"])
    eye = measure.landmark_status()
    if eye is None:
        used.append("Face Mesh V2")
    timed = photos["timestamp"].notna()
    found = [views.counts(scored)]
    if timed.any():
        ts = pd.to_datetime(photos.loc[timed, "timestamp"])
        found.append(f"capture time on {int(timed.sum())}/{n} ({ts.min():%d %b %H:%M} to {ts.max():%d %b %H:%M})")
    else:
        found.append("no capture times (visual grouping only)")
    found.append(f"faces confirmed on {int(photos['has_face'].sum())}/{n}" if eye is None
                 else f"eye check unavailable: {eye}")
    if ctx is not None and ctx["detected"] is not None:
        found.append(f"object found on {int(np.sum(ctx['detected']))}/{n}")
    if state["skipped"]:
        found.append(f"could not read {len(state['skipped'])}: {', '.join(state['skipped'][:3])}")
    secs = ", ".join(f"{k} {v:.1f}s" for k, v in state.get("timings", {}).items())
    return f"{' + '.join(used)} | {'; '.join(found)} | {secs}"


def _scan_outputs(state: dict):
    scored = state["scored"]
    captions = state.get("captions", {})
    reports = export.write_summary(scored, _meta(state), captions)
    if photo_history.enabled() and state["source"] == "upload":
        photo_history.record("photo_cull", state["photos"]["path"].tolist(),
                             {"report.csv": reports[0], "summary.json": reports[1]}, state["settings"])
    return (views.keeper_items(scored), views.group_items(scored), views.table(scored, captions),
            reports, _status(state))


def photo_cull(files: list[str] | None, backbone: str = dm.DEFAULT_BACKBONE, threshold: float = TUNED["ViT-B/16"],
               time_gap: float = DEFAULT_TIME_GAP, context_prompt: str = "", context_mode: str = SIGLIP_MODE,
               hard_gate: bool = False, w_subject: float = W["subject"], w_eyes: float = W["eyes"],
               w_sharpness: float = W["sharp"], w_exposure: float = W["expo"], w_contrast: float = W["contrast"],
               w_context: float = W["context"], folder: str = "", state: dict | None = None,
               progress=gr.Progress()):
    """Group burst shots and near-duplicates, score every frame and pick the best of each group.

    Each photo is opened once (EXIF capture time, a 512 px proxy) and measured on the CPU: subject sharpness (on a
    face confirmed by a landmark model, else the centre half), eyes open (eye aspect ratio), whole-frame sharpness,
    exposure and contrast. DINOv3 turns each photo into a vector. Groups: a capture-time split, then average-linkage
    clustering on cosine distance inside each time block. In each group the measures are normalised, weighted and
    summed; the best frame is the keeper. Nothing is deleted.

    Args:
        files: up to 200 photos (JPEG, PNG, WebP, TIFF; HEIC with pi-heif). LAB_CULL_MAX_PHOTOS can raise the limit.
        backbone: the DINOv3 model: ViT-S+/16, ViT-B/16 (default), ViT-L/16, ViT-L/16 satellite, ViT-H+/16,
            ConvNeXt tiny, ConvNeXt base, ConvNeXt large (and ViT-7B/16 where the app offers it).
        threshold: the grouping distance inside a time block (cosine distance, 0.02 to 0.6): higher makes bigger
            groups. 0.275 for ViT-B/16 (measured by the reference); about 0.22 for the ConvNeXts.
        time_gap: seconds between capture times that start a new block (0 to 60; 0 turns the time split off, so
            look-alikes taken at any time can group). Photos without an EXIF time form one block.
        context_prompt: optional. Scene similarity: a description ("a person smiling at the camera"), a soft
            tie-breaker. Object detection: short noun phrases, comma separated ("a cricket ball, a bat").
        context_mode: "Scene similarity (SigLIP)" or "Object detection (OWLv2)" (needs a GPU).
        hard_gate: object detection only: frames where nothing was found cannot be the keeper (a group with no hit
            keeps its best frame).
        w_subject: weight of subject (face) sharpness. Default 0.45.
        w_eyes: weight of eyes open. Default 0.15.
        w_sharpness: weight of whole-frame sharpness. Default 0.05.
        w_exposure: weight of exposure (unclipped pixels). Default 0.20.
        w_contrast: weight of contrast. Default 0.05.
        w_context: weight of the context match (moves to subject sharpness when there is no prompt). Default 0.10.
        folder: a local folder of photos instead of uploads (only where the app is not public, never on a Space).
        state: (set by the app) this session's last scan, reused for the same photos and backbone. Not in the API.
        progress: (set by Gradio) a progress bar.

    Returns:
        The keepers (a gallery captioned "G<n> · <size> photos · <score> · <file>"), all photos by group (captioned
        "G<n> · ★ keeper" or "G<n> · #<rank>"), a table (group, file, keeper, score out of 10, reason, measures,
        capture time), the report as CSV and JSON files, and a status line.
    """
    dm.backbone(backbone)
    weights = _weights(w_subject, w_eyes, w_sharpness, w_exposure, w_contrast, w_context)
    if sum(weights.values()) <= 0 or min(weights.values()) < 0:
        raise gr.Error("The weights must be 0 or more, and not all 0.")
    progress(0, desc="Collecting the photos")
    paths, source = ingest.collect(files, folder, MAX_PHOTOS)
    fp = _fingerprint(paths, backbone)
    if state and state.get("fp") == fp:
        state = dict(state)
        state["timings"] = {"reused scan": 0.0}
    else:
        t = time.perf_counter()
        photos, proxies, skipped = _open_and_measure(paths, source, progress)
        opened = time.perf_counter() - t
        progress(0.62, desc=f"Embedding {len(proxies)} photos ({dm.short_name(backbone)})")
        vectors, secs = dm.embed(backbone, proxies)
        state = {"fp": fp, "backbone": backbone, "source": source, "photos": photos, "vectors": vectors,
                 "skipped": skipped, "siglip": None, "context": None, "xy": None, "xy_method": None,
                 "picks": {}, "history": [], "gid": None, "rival": None, "sort": "tight", "captions": {},
                 "timings": {"open+measure": opened, "embed": secs}}
    state = _apply(state, threshold, time_gap, context_prompt, context_mode, hard_gate, weights, progress)
    return (*_scan_outputs(state), state)


# ---- private events (UI only) ----
def _no_scan(n: int, message: str = "Ready. Run the scan first."):
    return (*([gr.skip()] * (n - 1)), message)


def _rescore(state, threshold, time_gap, prompt, mode, gate, w_subject, w_eyes, w_sharp, w_expo, w_contrast,
             w_context, progress=gr.Progress()):
    """A setting moved (threshold, time gap, weights, gate, prompt): regroup and rescore the last photos. The
    photos are not opened or embedded again; a new prompt runs only SigLIP's text side or OWLv2."""
    if not state:
        return (*_no_scan(5, "Ready. Run the scan first; then the settings apply at once."), state)
    weights = _weights(w_subject, w_eyes, w_sharp, w_expo, w_contrast, w_context)
    if sum(weights.values()) <= 0:
        raise gr.Error("At least one weight must be above 0.")
    state = _apply(state, threshold, time_gap, prompt, mode, gate, weights, progress)
    return (*_scan_outputs(state), state)


def _stage(state: dict):
    """Everything the Review sub-tab shows for the burst on stage."""
    scored, gid, order = state["scored"], state.get("gid"), state.get("order", [])
    stats = views.counts(scored)
    if gid is None:
        return (stats, "No bursts at these settings: every group is a single photo, so there is nothing to compare. "
                       "Raise the grouping threshold or the time gap.", [], "",
                gr.update(value="Keep this frame instead", interactive=False), gr.update(choices=[], value=None),
                gr.update(value=None, label="Selected frame"), None)
    block = scored[scored["group_id"] == gid]
    ordered = views.burst_order(block)
    win = ordered.iloc[0]
    sel_id = state.get("rival") if state.get("rival") in set(block["id"]) else win["id"]
    sel = block[block["id"] == sel_id].iloc[0]
    prompt_on = bool(state["settings"]["prompt"])
    ctx = state.get("context") if prompt_on else None
    dets = None
    if ctx is not None and ctx.get("boxes") is not None:
        dets = {"boxes": ctx["boxes"][int(np.flatnonzero(state["photos"]["id"].to_numpy() == sel_id)[0])]}
    crop, crop_label, full = views.inspect(sel, dets)
    is_keeper = bool(sel["is_winner"])
    pos = order.index(gid) + 1 if gid in order else 0
    return (stats, views.headline(block, gid, pos, len(order), sel if not is_keeper else None),
            views.burst_items(block, sel_id), views.metric_panel(sel, win, prompt_on),
            gr.update(value="This is the keeper" if is_keeper else f"Keep {sel['name']} instead",
                      interactive=not is_keeper),
            gr.update(choices=views.burst_choices(scored, order), value=int(gid)),
            gr.update(value=crop, label=crop_label), full)


REVIEW_N = 8


def _review(state):
    """Show the burst on stage (after a scan or a new setting)."""
    if not state or state.get("scored") is None:
        return (state, "Run the scan first.", *([gr.skip()] * (REVIEW_N - 1)))
    return (state, *_stage(state))


def _with(state, **changes):
    if not state or state.get("scored") is None:
        return (state, "Run the scan first.", *([gr.skip()] * (REVIEW_N - 1)))
    state = {**state, **changes}
    return (state, *_stage(state))


def _pick_burst(state, gid):
    """A burst was chosen in the queue."""
    if gid is None:
        return (state, *([gr.skip()] * REVIEW_N))
    return _with(state, gid=int(gid), rival=None)


def _step(state, delta: int):
    if not state or not state.get("order"):
        return _with(state)
    order = state["order"]
    i = order.index(state["gid"]) if state.get("gid") in order else 0
    return _with(state, gid=order[(i + delta) % len(order)], rival=None)


def _prev(state):
    """The previous burst in the queue."""
    return _step(state, -1)


def _next(state):
    """The next burst in the queue."""
    return _step(state, 1)


def _pick_frame(state, evt: gr.SelectData):
    """A frame was clicked: compare it with the keeper (the gallery is in views.burst_order, best first)."""
    if not state or state.get("gid") is None:
        return _with(state)
    block = views.burst_order(state["scored"][state["scored"]["group_id"] == state["gid"]])
    idx = evt.index if isinstance(evt.index, int) else (evt.index[0] if evt.index else 0)
    if not 0 <= idx < len(block):
        return _with(state)
    return _with(state, rival=block.iloc[idx]["id"])


def _keep(state):
    """Keep the selected frame instead of the keeper. The pick survives re-weighting (and regrouping that leaves the
    burst as it was)."""
    if not state or state.get("gid") is None or not state.get("rival"):
        return _with(state)
    scored, gid, new_id = state["scored"].copy(), state["gid"], state["rival"]
    block = scored["group_id"] == gid
    prev = scored.loc[block & scored["is_winner"], "id"].iloc[0]
    if new_id == prev:
        return _with(state)
    scored.loc[block, "is_winner"] = scored.loc[block, "id"] == new_id
    sig = score.signature(scored, gid)
    picks = {**state.get("picks", {}), sig: new_id}
    history = [*state.get("history", []), [sig, prev]]
    return _with(state, scored=scored, picks=picks, history=history, rival=prev)


def _undo(state):
    """Undo the last keep."""
    if not state or not state.get("history"):
        return _with(state)
    sig, prev = state["history"][-1]
    scored = state["scored"].copy()
    gids = [g for g in scored["group_id"].unique() if score.signature(scored, g) == sig]
    picks = {k: v for k, v in state.get("picks", {}).items() if k != sig}
    changes = {"picks": picks, "history": state["history"][:-1], "rival": None}
    if gids:
        block = scored["group_id"] == gids[0]
        scored.loc[block, "is_winner"] = scored.loc[block, "id"] == prev
        changes.update(scored=scored, gid=int(gids[0]))
    return _with(state, **changes)


def _sort(state, label):
    """A new queue order."""
    if not state or state.get("scored") is None:
        return _with(state)
    how = SORTS.get(label, "tight")
    order = score.order_queue(state["scored"], how)
    return _with(state, sort=how, order=order, gid=order[0] if order else None, rival=None)


def _scan_refresh(state):
    """The Scan sub-tab after a keep or an undo."""
    if not state or state.get("scored") is None:
        return _no_scan(5)
    return _scan_outputs(state)


def _map(state):
    """Draw the map (the projection is computed once per scan)."""
    if not state or state.get("scored") is None:
        return state, None, gr.update(choices=[], value=None), "Run the scan first.", None
    state = dict(state)
    if state.get("xy") is None:
        state["xy"], state["xy_method"] = cmap.project(state["vectors"])
    scored = state["scored"]
    sizes = scored.groupby("group_id").size()
    bursts = [int(g) for g in sizes.sort_values(ascending=False, kind="stable").index if sizes[g] > 1]
    first = bursts[0] if bursts else int(sizes.index[0])
    choices = [(f"group {g} ({int(sizes[g])} shots)", int(g)) for g in (bursts or [first])]
    return (state, cmap.scatter(scored, state["xy"], state["xy_method"]), gr.update(choices=choices, value=first),
            cmap.stats_line(scored) + f" · projection: {state['xy_method']}",
            cmap.heatmap(scored, state["vectors"], first))


def _heat(state, gid):
    """The heatmap of the chosen group."""
    if not state or state.get("scored") is None or gid is None:
        return None
    return cmap.heatmap(state["scored"], state["vectors"], int(gid))


def _keepers_for_captions(state: dict, how_many: int) -> pd.DataFrame:
    win = state["scored"][state["scored"]["is_winner"]]
    return win.sort_values(["group_size", "score"], ascending=False).head(max(1, int(how_many)))


def _caption(state, key, length, how_many, progress=gr.Progress()):
    """Caption the keepers (largest bursts first) with a local model; the captions go into the table, the report
    and the zip (one .txt per photo)."""
    if not state or state.get("scored") is None:
        return state, [], "Run the scan first."
    t = time.perf_counter()
    rows = _keepers_for_captions(state, how_many)
    images = []
    for r in rows.itertuples():
        try:
            images.append(ingest.open_upright(r.path, models.CAPTION_EDGE))
        except Exception:  # noqa: BLE001 - the original went away: caption the proxy
            images.append(Image.open(r.proxy).convert("RGB"))
    texts = models.caption(key, images, length, progress)
    captions = {**state.get("captions", {}), **dict(zip(rows["id"], texts, strict=True))}
    state = {**state, "captions": captions}
    items = [(r.proxy, f"{r.name}: {captions.get(r.id, '')}") for r in rows.itertuples()]
    total = int(state["scored"]["is_winner"].sum())
    return state, items, (f"{key} | captioned {len(rows)} of {total} keepers (largest bursts first) | "
                          f"{time.perf_counter() - t:.1f}s")


def _export(state):
    """The CSV report and a zip of the keepers (originals, caption .txt files, the report)."""
    if not state or state.get("scored") is None:
        return None, None, [], "Run the scan first."
    t = time.perf_counter()
    scored, captions = state["scored"], state.get("captions", {})
    rep = export.report(scored, captions, state["source"])
    csv_path = export.write_csv(rep)
    zip_path, written, missing = export.zip_keepers(scored, rep, captions)
    mb = os.path.getsize(zip_path) / 1e6
    line = (f"zip | {written} keepers ({mb:.0f} MB, originals), {len(rep) - int(scored['is_winner'].sum())} "
            f"rejected listed in the report, {len(captions)} captions | {time.perf_counter() - t:.1f}s")
    if missing:
        line += f" | could not read {len(missing)}: {', '.join(missing[:3])}"
    return csv_path, zip_path, views.rejected_items(scored), line


def _save_output(state):
    """Copy the keepers into QWEN_OUTPUT_DIR/culling/<date-time>/ (the Colab app's Drive folder)."""
    if not state or state.get("scored") is None:
        return "Run the scan first."
    scored, captions = state["scored"], state.get("captions", {})
    try:
        dest, copied, missing = export.save_to_output(scored, export.report(scored, captions, state["source"]),
                                                      captions)
    except (ValueError, OSError) as e:
        raise gr.Error(str(e)) from e
    line = f"saved | {copied} keepers, their captions and the report in {dest}"
    return line + (f" | could not read {len(missing)}: {', '.join(missing[:3])}" if missing else "")


def _backbone_changed(key: str):
    """A new backbone: its note and its starting threshold."""
    return dm.backbone_note(key), default_threshold(key) if key in dm.BACKBONES else gr.skip()


def _mode_note(mode: str) -> str:
    if mode == DETECT_MODE:
        return ("OWLv2 finds the objects named (short noun phrases, comma separated) and reports a confidence (0 when "
                "absent): a real answer to \"is the ball in frame\". Needs a GPU; about "
                f"{models.OWL_MB} MB on first use. The checkbox keeps only frames with a hit.")
    return ("SigLIP compares the whole scene with the prompt: inside a burst the differences are tiny, so it only "
            f"breaks ties (it cannot reject a frame). About {models.SIGLIP_MB} MB on first use.")


def _captioner_note(key: str) -> str:
    c = models.CAPTIONERS.get(key)
    if c is None:
        return ""
    size = f"{c.size_mb / 1000:.1f} GB" if c.size_mb >= 1000 else f"{c.size_mb} MB"
    return f"`{c.repo}` ({c.license}, {size} download): {c.note}."


_FOLDER_NOTE = " or give a local folder" if ingest.folder_allowed() else ""
DETAILS = f"""
Upload up to {MAX_PHOTOS} photos (JPEG, PNG, WebP, TIFF; HEIC with pi-heif){_FOLDER_NOTE}. A port of every feature of
[Jayasurya23/photo-culling](https://huggingface.co/spaces/Jayasurya23/photo-culling) ("BLIP: Burst Localisation & Image
Pruning"), with local models only. Nothing is deleted: the result is a report, a zip of the keepers, and on Colab a
copy in the output folder.

**Scan.** Each photo is opened once: its EXIF capture time and camera settings, a 512 px proxy and a 1024 px working
copy. Pixel measures run on the CPU: **subject sharpness** (variance of the Laplacian on a confirmed face, padded to
include hair and shoulders, else the centre half; always resampled to 112 px, because the measure depends on scale),
**eyes open** (eye aspect ratio from 478 face landmarks: 0.12 closed, 0.30 open; not measured without a face, shown as
a dash, never as 10/10), **whole-frame sharpness**, **exposure** (unclipped pixels) and **contrast**. Faces: OpenCV's
Haar cascade proposes boxes, Google's MediaPipe Face Mesh V2 landmark model confirms each one (its face-presence
score); a Haar box on patterned fabric is not a face. DINOv3 then turns each photo into a vector (the only GPU step
of a plain scan).

**Groups.** First by capture time: a gap longer than the time gap (2 s, as in the reference) starts a new block;
photos without a time form one block; 0 turns the time split off (look-alikes taken at any time can group). Then by
look inside each block: average-linkage clustering on cosine distance, cut at the threshold (0.275 for ViT-B/16,
measured by the reference on four shoots; the others are scaled guesses). Settings apply at once on release: no model
runs again.

**Score.** Each measure is normalised within its group, weighted (subject 0.45, eyes 0.15, exposure 0.20, context
0.10, whole-frame sharpness 0.05, contrast 0.05) and divided by the sum of the weights: a score out of 10. The best
frame keeps; the **margin** to the runner-up says how sure the pick is (under 0.02: too close to call). Without a
prompt the context weight goes to subject sharpness.

**Context prompt** (optional). Scene similarity: SigLIP's cosine between the prompt and each photo, a soft tie-breaker.
Object detection: OWLv2 finds the named objects (needs a GPU); "keep only frames with the object" makes it a gate (a
burst with no hit keeps its best frame anyway).

**Review.** Bursts in a queue (tightest calls first, capture order, or largest first). Frames best first, each with
its score and why it placed. Click one: its scores against the keeper, the face cropped from the ORIGINAL file at
native resolution (all confirmed faces framed; the whole photo when they span more than 55 % of it), and the whole
frame with face and object boxes. Keep it instead, or undo. Picks survive weight changes.

**Map.** The DINOv3 vectors in 2D (UMAP if umap-learn is installed, else t-SNE), one colour per large burst, stars
for keepers; and the cosine similarity inside a group.

**Export.** Optional local captions of the keepers (Florence-2 base or large, MIT; BLIP large, BSD-3-Clause; no API,
no key): they go into the table, the report and the zip as one .txt per photo (the layout LoRA tools read). The CSV
report has one row per photo (kept or rejected, scores, measures, reason, EXIF, caption). The zip holds the keepers'
original files. With QWEN_OUTPUT_DIR set (the Colab app), the keepers can also be copied to its culling folder.

**Models.** DINOv3 (gated, DINOv3 License), Face Mesh V2 landmarks ({measure.LANDMARK_MB} MB ONNX, Apache-2.0, on the
CPU), and on demand SigLIP base ({models.SIGLIP_MB} MB, Apache-2.0), OWLv2 base ({models.OWL_MB} MB, Apache-2.0) and
the captioner. Not ported: OpenAI or Ollama captions (no external APIs), the reference's hashtags and alt-text styles,
its bundled example photos and its animated "snap" (the rejected frames are shown on the Export sub-tab instead).

{dm.DETAILS}
"""


def build() -> dict:
    """The Culling tab (called inside its gr.Tab). A batch of photos in, no single image input: returns {}."""
    ui.tool_header("Photo culling", "Group bursts and near-duplicates, pick and explain the best frame of each, review, "
                   "caption and export the keepers.",
                   chips=["DINOv3", "Face Mesh V2", "SigLIP", "OWLv2", "Florence-2", ("DINOv3 License", "warn")],
                   details=DETAILS)
    state = gr.State(None)
    detect_ok = models.detection_available()
    with gr.Tabs():
        with gr.Tab("Scan"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    files = gr.File(file_count="multiple", file_types=["image", ".heic", ".heif"], type="filepath",
                                    label=f"Photos (up to {MAX_PHOTOS})")
                    folder = gr.Textbox("", label="Or a local folder (its photos, not its subfolders)",
                                        placeholder="/content/drive/MyDrive/ComfyUI/Photos", visible=ingest.folder_allowed())
                    with gr.Group():
                        backbone = gr.Dropdown(dm.choices(), value=dm.DEFAULT_BACKBONE, label="Backbone")
                        threshold = gr.Slider(*THRESHOLD_RANGE, value=default_threshold(dm.DEFAULT_BACKBONE),
                                              step=0.005, label="Grouping threshold (inside a time block)",
                                              info="Higher makes bigger groups. Applies at once on release.")
                        time_gap = gr.Slider(*TIME_GAP_RANGE, value=DEFAULT_TIME_GAP, step=0.5,
                                             label="Time gap (seconds)",
                                             info="A longer gap between capture times starts a new block. 0 turns "
                                                  "the time split off.")
                    backbone_note = ui.note(dm.backbone_note(dm.DEFAULT_BACKBONE))
                    with gr.Accordion("Context prompt (optional)", open=False):
                        with gr.Group():
                            prompt = gr.Textbox("", label="Context prompt", placeholder="a cricket ball, a bat")
                            mode = gr.Radio([SIGLIP_MODE, DETECT_MODE] if detect_ok else [SIGLIP_MODE],
                                            value=SIGLIP_MODE,
                                            label="Context method" + ("" if detect_ok else
                                                                      " (object detection needs a GPU)"))
                            gate = gr.Checkbox(False, label="Keep only frames with the object (object detection)")
                        mode_note = ui.note(_mode_note(SIGLIP_MODE))
                        apply_prompt = gr.Button("Apply the prompt", variant="secondary")
                    run = ui.run_button("Group and pick keepers")
                with gr.Column():
                    keepers = gr.Gallery(label="Keepers (one per group, largest groups first)", columns=4, height=440,
                                         object_fit="contain", interactive=False)
                    status = ui.status()
                    groups = gr.Gallery(label="All photos by group", columns=5, height=440, object_fit="contain",
                                        interactive=False)
                    table = gr.Dataframe(label="Photos, groups and scores", interactive=False, max_height=360)
                    summary = gr.File(label="Report (CSV and JSON)", file_count="multiple", interactive=False)

        with gr.Tab("Review"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=260):
                    rv_stats = ui.status("Run the scan first.")
                    sort = gr.Dropdown(list(SORTS), value=list(SORTS)[0], label="Order bursts by")
                    bursts = gr.Radio([], label="Bursts", interactive=True)
                    with gr.Accordion("Weights", open=True):
                        with gr.Group():
                            w_subject = gr.Slider(0, 1, value=W["subject"], step=0.05, label="Subject sharpness")
                            w_eyes = gr.Slider(0, 1, value=W["eyes"], step=0.05, label="Eyes open")
                            w_sharp = gr.Slider(0, 1, value=W["sharp"], step=0.05, label="Whole-frame sharpness")
                            w_expo = gr.Slider(0, 1, value=W["expo"], step=0.05, label="Exposure")
                            w_contrast = gr.Slider(0, 1, value=W["contrast"], step=0.05, label="Contrast")
                            w_context = gr.Slider(0, 1, value=W["context"], step=0.05, label="Context match")
                        ui.note("Weight changes re-rank at once (no model run). Without a prompt the context weight "
                                "goes to subject sharpness.")
                with gr.Column(scale=3, min_width=380):
                    with gr.Row():
                        prev_btn = gr.Button("Previous burst", variant="secondary")
                        next_btn = gr.Button("Next burst", variant="secondary")
                    headline = gr.Markdown()
                    ui.note("Best first. Click a frame to compare it with the keeper: the scores and a face crop from "
                            "the original file appear on the right.")
                    burst = gr.Gallery(show_label=False, columns=2, height=640, object_fit="contain",
                                       allow_preview=False, interactive=False)
                with gr.Column(scale=2, min_width=300):
                    crop = gr.Image(label="Selected frame", type="filepath", height=300, interactive=False)
                    panel = gr.Markdown()
                    with gr.Row():
                        keep_btn = gr.Button("Keep this frame instead", variant="secondary", interactive=False)
                        undo_btn = gr.Button("Undo", variant="secondary")
                    with gr.Accordion("Whole frame (original, faces and objects boxed)", open=False):
                        full = gr.Image(show_label=False, type="filepath", interactive=False)

        with gr.Tab("Map") as map_tab:
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    scatter = gr.Plot(label="Embedding space")
                    map_stats = ui.status("Run the scan first, then open this tab or draw the map.")
                with gr.Column(scale=2):
                    draw = gr.Button("Draw the map", variant="secondary")
                    heat_group = gr.Dropdown(choices=[], label="Group for the similarity heatmap", interactive=True)
                    heat = gr.Plot(label="Similarity inside the group")

        with gr.Tab("Export"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    ui.label("Captions (optional, local)")
                    with gr.Group():
                        captioner = gr.Dropdown(list(models.CAPTIONERS), value=models.DEFAULT_CAPTIONER,
                                                label="Captioner")
                        length = gr.Radio(list(models.CAPTION_LENGTHS), value="Detailed",
                                          label="Caption length (Florence-2; BLIP writes one short caption)")
                        how_many = gr.Slider(1, MAX_PHOTOS, value=MAX_PHOTOS, step=1,
                                             label="Keepers to caption (largest bursts first)")
                    captioner_note = ui.note(_captioner_note(models.DEFAULT_CAPTIONER))
                    caption_btn = gr.Button("Caption the keepers", variant="secondary")
                    ui.label("Downloads")
                    export_btn = gr.Button("Prepare the report and the zip of keepers", variant="secondary")
                    save_btn = gr.Button(f"Save the keepers to {export.output_root() or ''}/{export.OUTPUT_SUBFOLDER}",
                                         variant="secondary", visible=export.output_root() is not None)
                    ui.note("Nothing is deleted. The zip holds the keepers' original files and, with captions, one .txt "
                            "per photo; the report lists every photo and why each rejected one lost.")
                with gr.Column():
                    ex_status = ui.status()
                    report_file = gr.File(label="Report (CSV)", interactive=False)
                    zip_file = gr.File(label="Keepers (zip)", interactive=False)
                    captions_out = gr.Gallery(label="Captions", columns=3, height=360, object_fit="contain",
                                              interactive=False)
                    rejected = gr.Gallery(label="Rejected frames: a good one here is a wrong call", columns=5,
                                          height=360, object_fit="contain", interactive=False)

    weights = [w_subject, w_eyes, w_sharp, w_expo, w_contrast, w_context]
    scan_out = [keepers, groups, table, summary, status]
    review_out = [state, rv_stats, headline, burst, panel, keep_btn, bursts, crop, full]
    settings = [threshold, time_gap, prompt, mode, gate, *weights]
    private = {"api_visibility": "private"}

    run.click(photo_cull, [files, backbone, threshold, time_gap, prompt, mode, gate, *weights, folder, state],
              [*scan_out, state], api_name="photo_cull").then(_review, state, review_out, **private)
    for trigger in (threshold.release, time_gap.release, gate.input, mode.input, prompt.submit, apply_prompt.click,
                    *(w.release for w in weights)):
        trigger(_rescore, [state, *settings], [*scan_out, state], **private).then(_review, state, review_out,
                                                                               **private)
    backbone.change(_backbone_changed, backbone, [backbone_note, threshold], **private)
    mode.change(_mode_note, mode, mode_note, **private)

    bursts.input(_pick_burst, [state, bursts], review_out, **private)
    sort.input(_sort, [state, sort], review_out, **private)
    prev_btn.click(_prev, state, review_out, **private)
    next_btn.click(_next, state, review_out, **private)
    burst.select(_pick_frame, state, review_out, **private)
    keep_btn.click(_keep, state, review_out, **private).then(_scan_refresh, state, scan_out, **private)
    undo_btn.click(_undo, state, review_out, **private).then(_scan_refresh, state, scan_out, **private)

    map_out = [state, scatter, heat_group, map_stats, heat]
    draw.click(_map, state, map_out, **private)
    map_tab.select(_map, state, map_out, **private)
    heat_group.input(_heat, [state, heat_group], heat, **private)

    captioner.change(_captioner_note, captioner, captioner_note, **private)
    caption_btn.click(_caption, [state, captioner, length, how_many], [state, captions_out, ex_status],
                      **private).then(_scan_refresh, state, scan_out, **private)
    export_btn.click(_export, state, [report_file, zip_file, rejected, ex_status], **private)
    save_btn.click(_save_output, state, ex_status, **private)
    return {}
