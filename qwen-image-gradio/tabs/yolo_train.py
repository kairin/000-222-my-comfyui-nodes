"""Train tab: fine-tune Ultralytics YOLO26 on a dataset from the Dataset tab (or an uploaded YOLO dataset zip).

Training runs in a background thread, so the page stays usable; the Train button streams its progress (epoch,
losses, mAP, ETA) every few seconds from a small progress file that Ultralytics callbacks write. Stop ends the run
cleanly at the end of the current epoch (an Ultralytics callback sets trainer.stop). Output goes to the data folder's
runs/<name>/ (weights/best.pt and last.pt, results.csv, the results and confusion-matrix plots), on Google Drive in
the Colab app.

GPU: on Colab (no `spaces` package) training uses the real GPU directly and does not take gpu.HEAVY_LOCK (it can run
for hours, next to a loaded Qwen-Image or Ideogram): the batch size defaults to AutoBatch (batch=-1, 60% of the free
GPU memory). On ZeroGPU one run must fit in one @GPU call: its duration is estimated from images x epochs x model
size and capped (ZERO_MAX_SECONDS), epochs are cut to fit, a time limit ends training before the GPU is taken back,
and dataloader workers are 0 (the GPU call runs in a forked process). Real training belongs on Colab.

Ultralytics code and weights are AGPL-3.0; so are models trained with them, unless you hold an Ultralytics license.
"""
import contextvars
import csv
import importlib.util
import json
import math
import os
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import gradio as gr

import ui_style as ui
from tabs import lab_data as ld
from tabs.common import path_of
from tabs.gpu import GPU
from tabs import yolo26

TAB_ID = "train"
TAB_LABEL = "Train"

ZERO_GPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
# The longest single GPU call we ask ZeroGPU for. Hugging Face does not publish a per-call maximum ("not officially
# documented ... around a few couple minutes"); the spaces client rejects a request larger than the caller's daily
# quota ("The requested GPU duration (Ns) is larger than the maximum allowed") and bills the `large` GPU at 1.5x the
# requested seconds (spaces/zero/configs.json duration_factor). 600 s = 15 min of quota: fits a PRO / Team / Enterprise
# account (40-60 min a day) but not a free one (5 min): those can lower "Time limit". LAB_ZEROGPU_MAX_SECONDS overrides.
ZERO_MAX_SECONDS = int(os.environ.get("LAB_ZEROGPU_MAX_SECONDS", "600"))
ZERO_QUOTA_FACTOR = 1.5
POLL_SECONDS = 3.0
OPTIMIZERS = ["auto", "MuSGD", "SGD", "AdamW", "Adam", "Adamax", "NAdam", "RAdam", "RMSprop"]
IMG_SIZES = [160, 224, 320, 416, 480, 640, 800, 960, 1280]
# A first guess of the seconds per training image at imgsz 640 on a ZeroGPU half Blackwell (model only), plus the
# CPU's data loading and augmentation per image (workers=0 in the forked GPU process). To be tuned from real runs.
GPU_PER_IMAGE = {"n": 0.004, "s": 0.006, "m": 0.012, "l": 0.016, "x": 0.028}
LOAD_PER_IMAGE = 0.012
OVERHEAD_SECONDS = 45   # model load, dataset scan, AMP check, plots
MAIN_METRICS = {
    "detect": ("metrics/mAP50(B)", "metrics/mAP50-95(B)"),
    "obb": ("metrics/mAP50(B)", "metrics/mAP50-95(B)"),
    "segment": ("metrics/mAP50(M)", "metrics/mAP50-95(M)"),
    "pose": ("metrics/mAP50(P)", "metrics/mAP50-95(P)"),
    "classify": ("metrics/accuracy_top1", "metrics/accuracy_top5"),
}

_jobs: list = []                 # every job of this process, newest last
_jobs_lock = threading.Lock()


# ---- the training itself (runs in a thread on Colab, in the forked GPU process on ZeroGPU) ----

def _train_worker(cfg: dict) -> dict:
    """Train one model. cfg holds plain values only (it crosses into the ZeroGPU process): the model file, the
    Ultralytics train arguments, the progress and stop files, the run folder and an optional time limit (seconds).

    Ultralytics callbacks write the progress file (every ~2 s, and at each epoch end), end the epoch loop when the stop
    file appears (at the end of the epoch) and stop mid-epoch at the time limit. Returns a plain dict (never raises)."""
    t0 = time.time()
    prog, stop_file = Path(cfg["progress_file"]), Path(cfg["stop_file"])
    deadline = t0 + cfg["time_limit"] if cfg.get("time_limit") else None
    st = {"phase": "loading", "epoch": 0, "epochs": cfg["args"]["epochs"], "batch": 0, "batches": 0, "losses": {},
          "metrics": {}, "t0": t0, "train_start": None, "time": t0, "stop": "", "batch_size": None, "device": ""}
    last = [0.0]

    def write(force: bool = False) -> None:
        now = time.time()
        if not force and now - last[0] < 2.0:
            return
        last[0] = st["time"] = now
        tmp = prog.with_name(prog.name + ".tmp")
        tmp.write_text(json.dumps(st), encoding="utf-8")
        os.replace(tmp, prog)

    def on_train_start(tr):
        st.update(phase="training", batches=len(tr.train_loader), batch_size=int(tr.batch_size),
                  epochs=int(tr.epochs), device=str(tr.device), train_start=time.time())
        write(True)

    def on_train_epoch_start(tr):
        st.update(epoch=int(tr.epoch) + 1, batch=0, phase="training")
        write()

    def on_train_batch_end(tr):
        st["batch"] += 1
        if tr.tloss:
            st["losses"] = {k: round(float(v), 4) for k, v in tr.tloss.items()}
        if deadline and time.time() > deadline and not tr.stop:
            tr.stop, st["stop"] = True, "time limit"   # Ultralytics breaks the batch loop, validates and saves
        write()

    def on_train_epoch_end(tr):
        if stop_file.exists() and not tr.stop:
            tr.stop, st["stop"] = True, "stop"           # validated and saved, then the epoch loop ends
        st["phase"] = "validating"
        write(True)

    def on_fit_epoch_end(tr):
        st["metrics"] = {k: round(float(v), 5) for k, v in (tr.metrics or {}).items()
                         if isinstance(v, (int, float)) or hasattr(v, "__float__")}
        st["phase"] = "training"
        write(True)

    def on_train_end(tr):
        st["phase"] = "finishing"
        write(True)

    res = {"ok": False, "error": "", "metrics": {}}
    try:
        from ultralytics import YOLO

        model = YOLO(cfg["model"])
        for event, fn in (("on_train_start", on_train_start), ("on_train_epoch_start", on_train_epoch_start),
                          ("on_train_batch_end", on_train_batch_end), ("on_train_epoch_end", on_train_epoch_end),
                          ("on_fit_epoch_end", on_fit_epoch_end), ("on_train_end", on_train_end)):
            model.add_callback(event, fn)
        model.train(**cfg["args"])
        m = getattr(model, "metrics", None)
        rd = getattr(m, "results_dict", None) or (m if isinstance(m, dict) else {})
        res.update(ok=True, metrics={k: float(v) for k, v in rd.items() if isinstance(v, (int, float)) or
                                     hasattr(v, "__float__")})
    except Exception as err:   # noqa: BLE001 - reported to the user, never raised across the process boundary
        text = f"{type(err).__name__}: {err}"
        if "out of memory" in text.lower() or "CUBLAS_STATUS_ALLOC_FAILED" in text:
            text = ("CUDA out of memory. Choose a smaller batch (Settings > Batch, for example 8), a smaller "
                    "image size or a smaller model size, or free the GPU (another tab's model may hold most of it). "
                    f"Details: {text[:300]}")
        res["error"] = text
    finally:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:   # noqa: BLE001
            pass
    run_dir = Path(cfg["run_dir"])
    best, last_pt = run_dir / "weights" / "best.pt", run_dir / "weights" / "last.pt"
    st["phase"] = "done"
    write(True)
    res.update(best=str(best) if best.is_file() else "", last=str(last_pt) if last_pt.is_file() else "",
               seconds=time.time() - t0, stop=st["stop"], epochs_done=st["epoch"], batch_size=st["batch_size"],
               device=st["device"])
    return res


def _gpu_seconds(cfg: dict, *args, **kwargs) -> int:
    return int(cfg["gpu_seconds"])


@GPU(duration=_gpu_seconds)
def _train_on_zerogpu(cfg: dict) -> dict:
    """On ZeroGPU: the whole training run inside one GPU call (see ZERO_MAX_SECONDS)."""
    return _train_worker(cfg)


# ---- jobs ----

class _Job:
    """One training run started from this process: its thread, files and result."""

    def __init__(self, name: str, run_dir: Path, info: dict):
        folder = Path(tempfile.gettempdir()) / "vision-lab-train"
        folder.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex[:8]
        self.name, self.run_dir, self.info = name, run_dir, info
        self.progress_file = folder / f"{name}-{token}.json"
        self.stop_file = folder / f"{name}-{token}.stop"
        self.started = time.time()
        self.done = threading.Event()
        self.result: dict | None = None

    def progress(self) -> dict:
        try:
            return json.loads(self.progress_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def run(self, cfg: dict) -> None:
        try:
            self.result = (_train_on_zerogpu if ZERO_GPU else _train_worker)(cfg)
        except Exception as err:   # noqa: BLE001 - a ZeroGPU scheduling error (quota, illegal duration) lands here
            self.result = {"ok": False, "error": f"{type(err).__name__}: {err}", "metrics": {}, "best": "",
                           "last": "", "seconds": time.time() - self.started, "stop": ""}
        finally:
            _finish_run_file(self)
            self.done.set()


def _active_job():
    with _jobs_lock:
        return next((j for j in reversed(_jobs) if not j.done.is_set()), None)


def _latest_job():
    with _jobs_lock:
        return _jobs[-1] if _jobs else None


def _write_run_file(run_dir: Path, data: dict) -> None:
    path = run_dir / "lab_run.json"
    old = {}
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
    path.write_text(json.dumps({**old, **data}, indent=1, default=str), encoding="utf-8")


def _finish_run_file(job: "_Job") -> None:
    r = job.result or {}
    status = "failed" if not r.get("ok") else ("stopped" if r.get("stop") else "done")
    try:
        _write_run_file(job.run_dir, {"status": status, "finished": datetime.now().isoformat(timespec="seconds"),
                                      "metrics": r.get("metrics", {}), "error": r.get("error", ""),
                                      "epochs_done": r.get("epochs_done"), "seconds": round(r.get("seconds", 0))})
    except OSError:
        pass


# ---- planning a run ----

def _device() -> str:
    """Where to train: LAB_TRAIN_DEVICE if set (for example cpu), else GPU 0 when CUDA is there, else the CPU."""
    if os.environ.get("LAB_TRAIN_DEVICE"):
        return os.environ["LAB_TRAIN_DEVICE"]
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def _size_of(base: str) -> str:
    """The YOLO26 size letter of a weights file name (yolo26s-seg.pt -> s); m if it is not known."""
    stem = Path(base).name
    return stem[6] if stem.startswith("yolo26") and len(stem) > 6 and stem[6] in GPU_PER_IMAGE else "m"


def zerogpu_plan(n_train: int, n_val: int, epochs: int, size: str, imgsz: int, limit_seconds: float = 0) -> dict:
    """The ZeroGPU budget of a run: GPU seconds to ask for (at most ZERO_MAX_SECONDS, or the time limit), the epochs
    that fit, and the training time limit that leaves room for the final validation and plots."""
    per_img = GPU_PER_IMAGE.get(size, 0.028) * max(0.25, (imgsz / 640) ** 2) + LOAD_PER_IMAGE
    val_s = 5 + n_val * per_img * 0.6
    per_epoch = n_train * per_img + val_s
    need = OVERHEAD_SECONDS + val_s + epochs * per_epoch * 1.2
    cap = min(ZERO_MAX_SECONDS, limit_seconds) if limit_seconds else ZERO_MAX_SECONDS
    if need <= cap:   # it fits: every epoch, and the GPU time rounded up (not down: that would cut an epoch)
        seconds, fit = int(min(cap, max(60, math.ceil(need)))), epochs
    else:
        seconds = int(cap)
        fit = max(1, int((seconds - OVERHEAD_SECONDS - val_s) / (per_epoch * 1.2)))
    return {"seconds": seconds, "epochs": min(epochs, fit), "time_limit": max(20, seconds - 15 - 2 * val_s - 10),
            "estimate": math.ceil(need), "per_epoch": per_epoch}


def _train_args(ds: ld.Dataset, run: str, epochs: int, imgsz: int, batch: float, patience: int, freeze: int,
                lr0: float, optimizer: str, augment: bool, seed: int, device: str) -> dict:
    """Ultralytics train arguments."""
    on_gpu = device not in ("cpu", "mps")
    if batch and float(batch) > 0:
        bs = float(batch) if float(batch) < 1 else int(batch)
    else:
        bs = -1 if on_gpu else 8   # AutoBatch: 60% of the free GPU memory (Qwen or Ideogram may hold the rest)
    args = dict(data=ds.data_arg(), epochs=int(epochs), imgsz=int(imgsz), batch=bs, patience=int(patience),
                lr0=float(lr0), optimizer=optimizer if optimizer in OPTIMIZERS else "auto", seed=int(seed),
                deterministic=False,   # deterministic mode is global torch state: it would slow the other tabs
                project=str(ld.runs_dir()), name=run, exist_ok=True, device=device, plots=True, val=True,
                workers=0 if (ZERO_GPU or not on_gpu) else min(4, os.cpu_count() or 1), verbose=False)
    if freeze and int(freeze) > 0:
        args["freeze"] = int(freeze)
    if not augment:
        args.update(mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, fliplr=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
                    translate=0.0, scale=0.0, erasing=0.0, close_mosaic=0)
        if ds.classify:
            args["auto_augment"] = None
    return args


# ---- public API ----

def yolo_train(dataset: str, start: str, size: str, run_from: str, epochs: float, imgsz: float, batch: float,
               patience: float, freeze: float, lr0: float, optimizer: str, augment: bool, seed: float,
               time_limit: float, run_name: str):
    """Fine-tune Ultralytics YOLO26 on a dataset of the Dataset tab, streaming the progress.

    Training runs in a background thread; this call follows it until it ends (Stop ends it after the current epoch).
    On ZeroGPU a run must fit in one GPU call (at most 10 minutes): epochs are cut to fit.

    Args:
        dataset: the dataset name (the task follows the dataset: detect, segment, classify, obb or pose).
        start: pretrained (YOLO26 weights of this size) or run (continue from a trained run's best.pt).
        size: the pretrained model size: n, s, m, l or x.
        run_from: the run to continue from, when start is run.
        epochs: the number of epochs.
        imgsz: the training image size (classify: 224 is usual).
        batch: the batch size; 0 for automatic (AutoBatch on a GPU, 8 on the CPU); a value below 1 is a share of
            the GPU memory.
        patience: stop after this many epochs without improvement (0: never).
        freeze: freeze the first N layers (0: none).
        lr0: the initial learning rate (ignored by optimizer auto, which picks its own).
        optimizer: auto, MuSGD, SGD, AdamW, Adam, Adamax, NAdam, RAdam or RMSprop.
        augment: use Ultralytics' augmentation (mosaic, flips, colour, scale); off trains on the images as they are.
        seed: the random seed.
        time_limit: stop after this many minutes (0: no limit; on ZeroGPU the limit is at most 10 minutes).
        run_name: the run folder's name ("" for dataset-size-date).

    Yields:
        The progress text, the loss and metric plots, the epoch table, the results plot, the confusion matrix, best.pt
        and a status line.
    """
    if not _start_lock.acquire(blocking=False):
        raise gr.Error("Another training run is being started: wait a moment.")
    try:
        job = _start(dataset, start, size, run_from, epochs, imgsz, batch, patience, freeze, lr0, optimizer, augment,
                     seed, time_limit, run_name)
    finally:
        _start_lock.release()
    yield from _follow(job)


_start_lock = threading.Lock()


def _start(dataset, start, size, run_from, epochs, imgsz, batch, patience, freeze, lr0, optimizer, augment, seed,
           time_limit, run_name) -> "_Job":
    active = _active_job()
    if active is not None:
        raise gr.Error(f"Run {active.name} is training: stop it or wait for it (Show the running job).")
    ds = ld.Dataset(dataset)
    notes = []
    c = ld.counts(ds)
    if c["val"] == 0 and c["train"] >= 2:
        s = ds.meta.get("split", {})
        n_train, n_val = ld.split_dataset(ds, float(s.get("val", 0.2)) or 0.2, int(s.get("seed", 0)))
        notes.append(f"val was empty: split {n_train} train / {n_val} val")
        c = ld.counts(ds)
    ld.check(ds)
    if c[ld.UNLABELED]:
        notes.append(f"{c[ld.UNLABELED]} unlabeled images are not used")
    if start == "run":
        info = ld.get_run(run_from)
        wfile = info["best"] or info["last"]
        if not wfile:
            raise gr.Error(f"Run {info['name']} has no weights.")
        if info["task"] != ds.task:
            raise gr.Error(f"Run {info['name']} is a {info['task']} model; dataset {ds.name} is {ds.task}.")
        base, size_letter = f"{info['name']}/{Path(wfile).name}", _size_of(info.get("base") or "")
        tag = f"from-{info['name']}"
    else:
        if size not in yolo26.SIZES:
            raise gr.Error(f"Pick a size: {', '.join(yolo26.SIZES)}.")
        base = yolo26.model_name(ds.task, size)
        wfile, size_letter, tag = yolo26.weights(base), size, Path(base).stem
    epochs, imgsz = int(max(1, epochs or 1)), int(imgsz or 640)
    device = _device()
    run = ld.unique_name(ld.runs_dir(), ld.clean_name(run_name or f"{ds.name}-{tag}-{datetime.now():%m%d-%H%M}",
                                                      "run"))
    args = _train_args(ds, run, epochs, imgsz, batch, int(patience or 0), int(freeze or 0), float(lr0 or 0.01),
                       optimizer, bool(augment), int(seed or 0), device)
    limit = float(time_limit or 0) * 60
    gpu_seconds = 0
    if ZERO_GPU:
        plan = zerogpu_plan(c["train"], c["val"], epochs, size_letter, imgsz, limit)
        if plan["epochs"] < epochs:
            notes.append(f"ZeroGPU: {epochs} epochs would take about {plan['estimate'] // 60 + 1} min; cut to "
                         f"{plan['epochs']} to fit one GPU call of {plan['seconds']} s. Train on Colab for real runs")
            args["epochs"] = epochs = plan["epochs"]
        gpu_seconds, limit = plan["seconds"], plan["time_limit"]
        notes.append(f"ZeroGPU call of {gpu_seconds} s (about {round(gpu_seconds * ZERO_QUOTA_FACTOR / 60)} min of "
                     "daily GPU quota)")
    run_dir = ld.runs_dir() / run
    run_dir.mkdir(parents=True, exist_ok=True)
    where = "ZeroGPU" if ZERO_GPU else ("CPU" if device == "cpu" else _gpu_name())
    info = {"dataset": ds.name, "task": ds.task, "classes": ds.classes, "base": base, "epochs": epochs,
            "imgsz": imgsz, "where": where, "notes": notes, "started": datetime.now().isoformat(timespec="seconds")}
    _write_run_file(run_dir, {**info, "status": "running"})
    job = _Job(run, run_dir, info)
    cfg = {"model": wfile, "args": args, "progress_file": str(job.progress_file), "stop_file": str(job.stop_file),
           "run_dir": str(run_dir), "time_limit": limit, "gpu_seconds": gpu_seconds}
    ctx = contextvars.copy_context()   # ZeroGPU reads the Gradio request (user, quota) from context variables
    thread = threading.Thread(target=ctx.run, args=(job.run, cfg), name=f"train-{run}", daemon=True)
    with _jobs_lock:
        _jobs.append(job)
    thread.start()
    return job


def _gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0)
    except Exception:   # noqa: BLE001
        return "GPU"


def yolo_train_stop() -> str:
    """Stop the running training cleanly at the end of the current epoch (it is validated and saved first).

    Returns:
        A status line.
    """
    job = _active_job()
    if job is None:
        return "No training is running."
    job.stop_file.touch()
    return f"Stopping {job.name} at the end of this epoch (after its validation)..."


def _follow_latest():
    """Follow the running (or the last) training job of this process again, for example after a page reload."""
    job = _active_job() or _latest_job()
    if job is None:
        raise gr.Error("No training has been started since the app started.")
    yield from _follow(job)


# ---- progress view ----

def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        with open(path, encoding="utf-8", newline="") as f:
            rows = []
            for row in csv.DictReader(f):
                clean = {}
                for k, v in row.items():
                    try:
                        clean[(k or "").strip()] = float(v)
                    except (TypeError, ValueError):
                        continue
                rows.append(clean)
            return rows
    except OSError:
        return []


def _clock(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or not math.isfinite(seconds):
        return "?"
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}" if seconds >= 3600 else \
        f"{seconds // 60}:{seconds % 60:02d}"


def _short(key: str) -> str:
    return key.replace("metrics/", "").replace("train/", "train ").replace("val/", "val ")


def _frames(rows: list[dict], task: str):
    """Long-format frames for the two plots (losses; validation metrics) and the epoch table."""
    import pandas as pd

    losses, metrics = [], []
    for r in rows:
        ep = int(r.get("epoch", 0))
        for k, v in r.items():
            if (k.startswith("train/") or k.startswith("val/")) and "loss" in k:
                losses.append({"epoch": ep, "value": v, "series": _short(k)})
            elif k.startswith("metrics/") and ("mAP" in k or "accuracy" in k):
                metrics.append({"epoch": ep, "value": v, "series": _short(k)})
    empty = pd.DataFrame({"epoch": [], "value": [], "series": []})
    lf = pd.DataFrame(losses) if losses else empty
    mf = pd.DataFrame(metrics) if metrics else empty
    keys = [k for k in (rows[-1] if rows else {}) if k.startswith("train/")] + \
        [k for k in MAIN_METRICS.get(task, ()) if rows and k in rows[-1]]
    table = pd.DataFrame([{"epoch": int(r.get("epoch", 0)), **{_short(k): round(r.get(k, float("nan")), 4)
                                                               for k in keys}} for r in rows[-12:]])
    return lf, mf, table


def _snapshot(job: "_Job", final: bool):
    """The outputs for one moment of a job."""
    info, p, r = job.info, job.progress(), job.result if final else None
    rows = _read_csv(job.run_dir / "results.csv")
    lf, mf, table = _frames(rows, info["task"])
    m50, m95 = MAIN_METRICS.get(info["task"], ("", ""))
    lines = [f"Run {job.name}: {info['task']} on {info['dataset']} | base {info['base']} | {info['epochs']} epochs | "
             f"imgsz {info['imgsz']} | {info['where']}"
             + (f" | batch {p['batch_size']}" if p.get("batch_size") else "")]
    lines += [f"Note: {n}" for n in info.get("notes", [])]
    now = time.time()
    if p.get("phase") in ("training", "validating", "finishing") and not final:
        ep, eps, b, nb = p.get("epoch", 0), p.get("epochs", info["epochs"]), p.get("batch", 0), p.get("batches", 0)
        done = (ep - 1) + (b / nb if nb else 0)
        start = p.get("train_start") or job.started
        eta = (now - start) / done * (eps - done) if done > 0 else None
        what = "validating" if p["phase"] == "validating" else f"batch {b}/{nb}"
        lines.append(f"Epoch {ep}/{eps} | {what} | elapsed {_clock(now - job.started)} | ETA {_clock(eta)}")
    elif not final:
        lines.append(f"Preparing (loading the model, scanning the dataset) | elapsed {_clock(now - job.started)}")
    if p.get("losses"):
        lines.append("Losses: " + " | ".join(f"{k.replace('_loss', '')} {v:.3f}" for k, v in p["losses"].items()))
    if rows:
        last = rows[-1]
        best = max(rows, key=lambda x: x.get(m95, x.get(m50, 0)))
        lines.append(f"Epoch {int(last.get('epoch', 0))}: {_short(m50)} {last.get(m50, float('nan')):.3f} | "
                     f"{_short(m95)} {last.get(m95, float('nan')):.3f} | best {_short(m95)} "
                     f"{best.get(m95, float('nan')):.3f} (epoch {int(best.get('epoch', 0))})")
    if final:
        if r.get("ok"):
            why = {"stop": "stopped at the end of an epoch (Stop)", "time limit": "stopped at the time limit"}.get(
                r.get("stop"), "finished")
            lines.append(f"Done: {why} after {r.get('epochs_done')} epochs in {_clock(r.get('seconds'))}.")
            mt = r.get("metrics", {})
            if m50 in mt:
                lines.append(f"best.pt on val: {_short(m50)} {mt[m50]:.3f} | {_short(m95)} {mt.get(m95, 0):.3f}")
        else:
            lines.append(f"Failed: {r.get('error')}")
        lines.append(f"best.pt: {r.get('best') or '(none)'}")
        lines.append(f"last.pt: {r.get('last') or '(none)'}")
    text = "\n".join(lines)
    if not final:
        line = f"{job.name} | training | epoch {p.get('epoch', 0)}/{p.get('epochs', info['epochs'])}"
        # None, not gr.skip(): they are empty while a run goes, and an update (skip) makes Gradio rebuild the image
        # component from its arguments, which brings back the SVG watermark toast (see _plot_image).
        return text, lf, mf, table, None, None, None, line
    cm = _plot(job.run_dir, "confusion_matrix_normalized", "confusion_matrix")
    mt = r.get("metrics", {})
    line = f"{job.name} | " + ("failed" if not r.get("ok") else
                                f"{_short(m95)} {mt.get(m95, 0):.3f} | {r.get('epochs_done')} epochs") + \
        f" | {_clock(r.get('seconds'))}"
    return (text, lf, mf, table, ld.servable(_plot(job.run_dir, "results")), ld.servable(cm),
            ld.servable(r.get("best") or r.get("last")), line)


def _plot_image(label: str) -> gr.Image:
    """An image for Ultralytics' SVG plots. Gradio 6.34 gives every gr.Image a default WatermarkOptions() and then
    shows a "Watermarking for SVG images is currently not supported" toast for each SVG; None (the constructor's
    own default) avoids that. Raster images are not affected."""
    img = gr.Image(label=label, type="filepath", interactive=False)
    img.watermark = None
    return img


def _plot(folder: Path, *stems: str) -> Path | None:
    """The first plot found: Ultralytics 8.4.250 writes .svg plots (gr.Image shows them inline), older versions .png."""
    for stem in stems:
        for ext in (".png", ".svg", ".jpg"):
            if (folder / f"{stem}{ext}").is_file():
                return folder / f"{stem}{ext}"
    return None


def _follow(job: "_Job"):
    first = _snapshot(job, False)
    yield (*first[:4], None, None, None, first[7])   # clear the previous run's images
    while not job.done.wait(POLL_SECONDS):
        yield _snapshot(job, False)
    yield _snapshot(job, True)


# ---- validation and export ----

def _val_seconds(weights_file, data, imgsz, out_dir, n_images, *args, **kwargs) -> int:
    return int(min(300, 30 + n_images * 0.05 * max(1.0, (imgsz / 640) ** 2)))


@GPU(duration=_val_seconds)
def _val_worker(weights_file: str, data: str, imgsz: int, out_dir: str, n_images: int) -> dict:
    """On the GPU: Ultralytics validation. Returns plain data: the metrics, the per-class rows and the output folder."""
    from ultralytics import YOLO

    device = _device()
    m = YOLO(weights_file).val(data=data, imgsz=imgsz, batch=16, device=device, workers=0, plots=True,
                               project=out_dir, name="val", exist_ok=True, verbose=False)
    rows = []
    try:
        for row in m.summary():
            rows.append({k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in row.items()})
    except Exception:   # noqa: BLE001 - the per-class table is a bonus
        rows = []
    return {"metrics": {k: float(v) for k, v in m.results_dict.items()}, "rows": rows, "save_dir": str(m.save_dir)}


def yolo_validate(run: str, dataset: str = ""):
    """Validate a trained run's best.pt on its dataset (or another dataset of the same task).

    Args:
        run: the run name (a folder in the data folder's runs/).
        dataset: the dataset to validate on ("" for the run's own dataset).

    Returns:
        A status line, the confusion matrix image and a per-class table.
    """
    import pandas as pd

    info = ld.get_run(run)
    wfile = info["best"] or info["last"]
    if not wfile:
        raise gr.Error(f"Run {info['name']} has no weights yet.")
    name = dataset or info["dataset"]
    if not name:
        raise gr.Error("Pick the dataset to validate on.")
    ds = ld.Dataset(name)
    if info["task"] != ds.task:
        raise gr.Error(f"Run {info['name']} is a {info['task']} model; dataset {ds.name} is {ds.task}.")
    ld.check(ds)
    t = time.perf_counter()
    res = _val_worker(wfile, ds.data_arg(), int(info["imgsz"]), info["dir"], ld.counts(ds)["val"])
    m50, m95 = MAIN_METRICS.get(ds.task, ("", ""))
    mt = res["metrics"]
    folder = Path(res["save_dir"])
    cm = _plot(folder, "confusion_matrix_normalized", "confusion_matrix")
    line = (f"{info['name']}/{Path(wfile).name} on {ds.name} val | {_short(m50)} {mt.get(m50, 0):.3f} | "
            f"{_short(m95)} {mt.get(m95, 0):.3f} | {time.perf_counter() - t:.1f}s | plots in {folder}")
    return line, ld.servable(cm), pd.DataFrame(res["rows"])


def yolo_export(run: str, fmt: str = "onnx"):
    """Export a trained run's best.pt to ONNX or TorchScript (on the CPU).

    Args:
        run: the run name (a folder in the data folder's runs/).
        fmt: onnx or torchscript.

    Returns:
        The exported file (also kept next to best.pt) and a status line.
    """
    info = ld.get_run(run)
    wfile = info["best"] or info["last"]
    if not wfile:
        raise gr.Error(f"Run {info['name']} has no weights yet.")
    if fmt not in ("onnx", "torchscript"):
        raise gr.Error("Pick onnx or torchscript.")
    kwargs = {}
    if fmt == "onnx":
        if importlib.util.find_spec("onnx") is None:   # checked here: Ultralytics would try to pip-install it
            raise gr.Error("ONNX export needs the onnx package (and onnxslim for a simplified graph).")
        kwargs["simplify"] = bool(importlib.util.find_spec("onnxslim") and importlib.util.find_spec("onnxruntime"))
    from ultralytics import YOLO

    t = time.perf_counter()
    path = YOLO(wfile).export(format=fmt, imgsz=int(info["imgsz"]), device="cpu", **kwargs)
    size = Path(path).stat().st_size / 1e6
    note = "" if fmt != "onnx" or kwargs["simplify"] else " (not simplified: onnxslim/onnxruntime missing)"
    return ld.servable(path), f"{Path(path).name} | {size:.1f} MB{note} | {path} | {time.perf_counter() - t:.1f}s"


# ---- UI helpers ----

def _ds_note(dataset: str | None) -> str:
    if not dataset:
        return "No dataset yet: make one in the Dataset tab, or upload a YOLO dataset zip. " + ld.root_note()
    ds = ld.Dataset(dataset)
    c = ld.counts(ds)
    note = (f"**{ds.name}**: {ld.TASKS[ds.task]}, {len(ds.classes)} classes | train {c['train']}, val {c['val']} "
            f"images" + (f" ({c[ld.UNLABELED]} unlabeled, not used)" if c[ld.UNLABELED] else "") + ".")
    return note + " " + ld.root_note()


def _base_note(dataset: str | None, start: str, size: str, run_from: str | None) -> str:
    task = ld.Dataset(dataset).task if dataset else "detect"
    if start == "run":
        if not run_from:
            return "Pick a trained run of the same task: training starts from its best.pt (new run folder)."
        info = ld.get_run(run_from)
        extra = "" if info["task"] == task else f" It is a {info['task']} model: pick a {task} run."
        return f"Starts from `{info['name']}/weights/best.pt` ({info['task']}).{extra}"
    note = f"Starts from the pretrained `{yolo26.model_name(task, size)}` (downloaded once)."
    if ZERO_GPU:
        note += (f" ZeroGPU: one run must fit in one GPU call of at most {ZERO_MAX_SECONDS // 60} min (about "
                 f"{round(ZERO_MAX_SECONDS * ZERO_QUOTA_FACTOR / 60)} min of daily quota): epochs are cut to fit. "
                 "Train on Colab for real runs.")
    return note


def _ds_update(current: str | None):
    choices = ld.dataset_choices()
    names = [v for _, v in choices]
    return gr.Dropdown(choices=choices, value=current if current in names else (names[0] if names else None))


def _runs_update(current: str | None, task_of: str | None = None):
    task = ld.Dataset(task_of).task if task_of else None
    choices = ld.run_choices(task)
    names = [v for _, v in choices]
    return gr.Dropdown(choices=choices, value=current if current in names else (names[0] if names else None))


def _import(zip_file, current):
    path = path_of(zip_file)
    if not path:
        raise gr.Error("Add a dataset zip first.")
    ds, report = ld.import_zip(path)
    return gr.Dropdown(choices=ld.dataset_choices(), value=ds.name), report


DETAILS = f"""
Fine-tunes [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) with `YOLO(...).train(...)`
([train settings](https://docs.ultralytics.com/modes/train/)) on a dataset of the **Dataset** tab; the task (boxes,
outlines, classify, rotated boxes, pose) follows the dataset. Start from the pretrained YOLO26 weights of a size, or
from a run you trained before (its best.pt). Output: `runs/<name>/` in the data folder (`weights/best.pt`,
`weights/last.pt`, `results.csv`, the results and confusion-matrix plots: SVG files in Ultralytics 8.4). The YOLO26
tab can then use best.pt ("Weights"), and the Dataset tab can auto-label with it.

**Settings.** Batch 0 is automatic: AutoBatch on a GPU (60% of the free memory, so a loaded image model can stay),
8 on the CPU. Optimizer *auto* picks AdamW for short runs (up to 10,000 iterations) and **MuSGD** (SGD with Muon,
YOLO26's optimizer) for long ones, with its own learning rate. Patience stops a run that no longer improves.
**Stop** ends the run at the end of the current epoch (validated and saved). A CUDA out-of-memory error in the first
epoch halves the batch by itself (up to 3 times); later, choose a smaller batch or model.

**Where it runs.** Colab: on the GPU, in the background, as long as the runtime lives. ZeroGPU: one run must fit in
one GPU call of at most {ZERO_MAX_SECONDS // 60} minutes (billed as {round(ZERO_MAX_SECONDS * ZERO_QUOTA_FACTOR / 60)}
minutes of daily quota on the default GPU size; a free account has 5): the epochs are cut to fit and a time limit
ends training in time, so these are short trial runs; train for real on Colab. Models trained with Ultralytics are
under the [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) unless you hold an Ultralytics
license.
"""


def build() -> dict:
    """The Train tab (called inside its gr.Tab)."""
    chips = ["Ultralytics", "YOLO26", ("AGPL-3.0", "warn")] + ([("ZeroGPU: short runs", "warn")] if ZERO_GPU else [])
    ui.tool_header("Train", "Fine-tune YOLO26 on a dataset from the Dataset tab, with live progress.", chips=chips,
                   details=DETAILS)
    choices = ld.dataset_choices()
    first = choices[0][1] if choices else None
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            with gr.Row(equal_height=True):
                ds_dd = gr.Dropdown(choices=choices, value=first, label="Dataset", scale=4, allow_custom_value=True)
                refresh = gr.Button("Refresh", variant="secondary", scale=1, min_width=90)
            ds_note = ui.note(_ds_note(first) if first else _ds_note(None))
            with gr.Accordion("Or upload a YOLO dataset zip", open=False):
                zip_in = gr.File(file_types=[".zip"], label="Dataset zip (data.yaml + images/labels, or class folders)")
                imp_btn = gr.Button("Import", variant="secondary")
            with gr.Group():
                start = gr.Radio([("Pretrained YOLO26", "pretrained"), ("A trained run (its best.pt)", "run")],
                                 value="pretrained", label="Start from")
                size = gr.Radio([(label, key) for key, label in yolo26.SIZES.items()], value="n", label="Size")
            with gr.Row(equal_height=True):
                run_from = gr.Dropdown(choices=ld.run_choices(), label="Trained run to start from", scale=4,
                                       allow_custom_value=True)
                rrefresh = gr.Button("Refresh", variant="secondary", scale=1, min_width=90)
            base_note = ui.note(_base_note(first, "pretrained", "n", None) if first else "")
            with gr.Row():
                epochs = gr.Number(value=50, precision=0, minimum=1, maximum=2000, label="Epochs")
                imgsz = gr.Dropdown(IMG_SIZES, value=640, label="Image size")
            with gr.Accordion("Settings", open=False):
                with gr.Row():
                    batch = gr.Number(value=0, minimum=0, label="Batch (0 = auto)")
                    patience = gr.Number(value=20, precision=0, minimum=0, label="Patience (epochs)")
                    freeze = gr.Number(value=0, precision=0, minimum=0, label="Freeze first layers")
                with gr.Row():
                    optimizer = gr.Dropdown(OPTIMIZERS, value="auto", label="Optimizer")
                    lr0 = gr.Number(value=0.01, minimum=0, label="Learning rate lr0 (not used by auto)")
                with gr.Row():
                    seed = gr.Number(value=0, precision=0, label="Seed")
                    time_limit = gr.Number(value=0, minimum=0, label="Time limit (minutes, 0 = none)")
                augment = gr.Checkbox(value=True, label="Augmentation (mosaic, flips, colour, scale)")
                run_name = gr.Textbox(label="Run name (empty: dataset-model-date)")
            train_btn = ui.run_button("Train")
            with gr.Row():
                stop_btn = gr.Button("Stop after this epoch", variant="secondary")
                watch_btn = gr.Button("Show the running job", variant="secondary")
            with gr.Accordion("Validate or export a run", open=False):
                with gr.Row(equal_height=True):
                    runs_dd = gr.Dropdown(choices=ld.run_choices(), label="Run", scale=4, allow_custom_value=True)
                    rrefresh2 = gr.Button("Refresh", variant="secondary", scale=1, min_width=90)
                val_ds = gr.Dropdown(choices=[("The run's own dataset", "")] + choices, value="",
                                     label="Validate on", allow_custom_value=True)
                val_btn = gr.Button("Validate", variant="secondary")
                with gr.Row(equal_height=True):
                    fmt = gr.Radio([("ONNX", "onnx"), ("TorchScript", "torchscript")], value="onnx",
                                   label="Export format", scale=3)
                    export_btn = gr.Button("Export", variant="secondary", scale=1)
                export_file = gr.File(label="Exported model", interactive=False)
        with gr.Column(scale=7):
            progress = gr.Textbox(label="Progress", lines=9, max_lines=16, interactive=False,
                                  elem_classes=["sl-statusbox"])
            with gr.Row():
                loss_plot = gr.LinePlot(x="epoch", y="value", color="series", title="Losses", height=260)
                metric_plot = gr.LinePlot(x="epoch", y="value", color="series", title="Validation", height=260)
            table = gr.Dataframe(label="Last epochs", interactive=False, max_height=260)
            with gr.Row():
                results_img = _plot_image("Results (results.svg)")
                cm_img = _plot_image("Confusion matrix")
            best_file = gr.File(label="best.pt", interactive=False)
            status = ui.status()
            val_table = gr.Dataframe(label="Validation per class", interactive=False, max_height=260)

    private = {"api_visibility": "private"}
    outs = [progress, loss_plot, metric_plot, table, results_img, cm_img, best_file, status]
    note_in = [ds_dd, start, size, run_from]

    ds_dd.change(_ds_note, ds_dd, ds_note, **private).then(_base_note, note_in, base_note, **private)
    gr.on([start.change, size.change, run_from.change], _base_note, note_in, base_note, **private)
    refresh.click(_ds_update, ds_dd, ds_dd, **private).then(_ds_note, ds_dd, ds_note, **private)
    rrefresh.click(_runs_update, [run_from, ds_dd], run_from, **private)
    rrefresh2.click(_runs_update, runs_dd, runs_dd, **private)
    imp_btn.click(_import, [zip_in, ds_dd], [ds_dd, status], **private)
    # No queue limit on the two streams: a run can take hours, and a second click must get "already training" at once
    # instead of waiting in the queue (only one run starts: see _start_lock and _active_job).
    train_btn.click(yolo_train, [ds_dd, start, size, run_from, epochs, imgsz, batch, patience, freeze, lr0, optimizer,
                                 augment, seed, time_limit, run_name], outs, concurrency_limit=None) \
        .then(_runs_update, [runs_dd], runs_dd, **private).then(_runs_update, [run_from, ds_dd], run_from, **private)
    stop_btn.click(yolo_train_stop, None, status, concurrency_limit=None)
    watch_btn.click(_follow_latest, None, outs, concurrency_limit=None, **private)
    val_btn.click(yolo_validate, [runs_dd, val_ds], [status, cm_img, val_table])
    export_btn.click(yolo_export, [runs_dd, fmt], [export_file, status])

    parent = ld.parent_tab()
    if parent is not None:   # fresh menus each time the tab is opened (datasets and runs change in other tabs)
        parent.select(_ds_update, ds_dd, ds_dd, **private).then(_ds_note, ds_dd, ds_note, **private) \
            .then(_runs_update, [run_from, ds_dd], run_from, **private) \
            .then(_runs_update, runs_dd, runs_dd, **private) \
            .then(lambda: gr.Dropdown(choices=[("The run's own dataset", "")] + ld.dataset_choices()), None, val_ds,
                  **private)
    return {}
