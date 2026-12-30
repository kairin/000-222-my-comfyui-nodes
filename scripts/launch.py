"""Notebook entry points. No installs, public endpoints or automatic shutdown."""

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError("HOLD — " + message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _atomic_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def config(
    inventory,
    extras,
    models,
    run_name,
    approved=False,
    *,
    root="/content/drive/MyDrive/ComfyUI/Ideogram",
    worker="/content/worker",
    results_id=None,
    review_zip="Review/target-review.zip",
    review_sha256=None,
    ring_sha256=None,
    output_dir=None,
):
    """Build a run config. Supply results_id (Drive Results folder ID) for Drive API sync checks, or drive_root in c for local stubs."""
    require(
        all(
            isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)
            for s in (inventory, extras, models)
        ),
        "Fill the three trusted digests first",
    )
    require(
        isinstance(run_name, str) and re.fullmatch("[A-Za-z0-9_-]+", run_name),
        "Choose a simple run name",
    )
    require(isinstance(approved, bool), "approved must be a boolean")
    if results_id is not None:
        require(
            isinstance(results_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", results_id),
            "Invalid Drive folder ID",
        )
    if review_sha256 is not None:
        require(
            isinstance(review_sha256, str)
            and re.fullmatch("[0-9a-f]{64}", review_sha256),
            "Invalid review digest",
        )
    if ring_sha256 is not None:
        require(
            isinstance(ring_sha256, str) and re.fullmatch("[0-9a-f]{64}", ring_sha256),
            "Invalid ring digest",
        )
    rz = Path(review_zip)
    require(
        not rz.is_absolute() and ".." not in rz.parts,
        "review_zip must stay inside root",
    )
    resolved_output_dir = None
    if output_dir is not None:
        require(
            isinstance(output_dir, (str, os.PathLike))
            and bool(str(output_dir).strip()),
            "Invalid output_dir",
        )
        out_path = Path(output_dir)
        require(
            out_path.is_absolute()
            and ".." not in out_path.parts
            and not out_path.is_symlink(),
            "output_dir must be an absolute non-symlink path",
        )
        resolved_output_dir = str(out_path.resolve())
    return {
        "root": str(root),
        "worker": str(worker),
        "nonce": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "inventory_sha256": inventory,
        "extras_sha256": extras,
        "manifest_sha256": models,
        "results_id": results_id,
        "review_zip": review_zip,
        "review_sha256": review_sha256,
        "ring_sha256": ring_sha256,
        "run_name": run_name,
        "approved": approved,
        "output_dir": resolved_output_dir,
        "scripts_dir": str(Path(__file__).resolve().parent),
    }


def resolve_output_dir(c):
    """Return the configured ComfyUI output directory for startup and history lookup."""
    override = c.get("output_dir")
    if override is not None:
        require(
            isinstance(override, (str, os.PathLike)) and bool(str(override).strip()),
            "Invalid output_dir",
        )
        out_path = Path(override)
        require(
            out_path.is_absolute()
            and ".." not in out_path.parts
            and not out_path.is_symlink(),
            "output_dir must be an absolute non-symlink path",
        )
        return out_path.resolve()
    raw = Path(c["root"]) / "Results" / c["run_name"] / "Raw"
    require(not raw.is_symlink(), "Linked output directory")
    return raw


def state(c, name):
    data = json.loads((Path(c["worker"]) / "state" / (name + ".json")).read_text())
    require(
        data.get("status") == "ok" and data.get("nonce") == c["nonce"],
        name + " missing or stale",
    )
    for field in ("inventory_sha256", "extras_sha256", "manifest_sha256"):
        if field in data:
            require(data[field] == c[field], "Changed runtime pins")
    return data


def stage(c, name):
    require(c["approved"] is True, "Confirm the runtime and compute budget first")
    require(os.path.ismount("/content/drive"), "Mount Drive first")
    require(
        c["nonce"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "Reconnect to the original VM",
    )
    require(name in ("env", "models", "batch"), "Unknown stage")
    if name != "env":
        state(c, "env")
    if name == "models":
        require(
            Path(c["worker"], "extras/packages").is_dir(), "Stage verified extras first"
        )
        require(
            not (Path(c["worker"]) / "ComfyUI/models").is_symlink(),
            "Linked model directory",
        )
    if name == "batch":
        state(c, "models")
        check_server(c)
        require(
            c.get("generate") is True, "Review jobs and explicitly enable generation"
        )
    if name == "batch":
        result = run_jobs(c)
        if result == 10:
            review(c)
            print(
                "HOLD — review completed jobs and inspect interrupted jobs. No automatic shutdown."
            )
            return
    else:
        result = importlib.import_module(name + "_stage").run(c)
    if name == "env" and result == 0:
        import shutil

        import colab_preflight

        extras = Path(c["worker"]) / "extras"
        if not extras.exists():
            shutil.copytree(Path(c["root"]) / "Runtime/extras", extras, symlinks=True)
        colab_preflight.verify(extras, c["extras_sha256"])
        packages = str(extras / "packages")
        if packages not in sys.path:
            sys.path.append(packages)
        os.environ["PYTHONPATH"] = packages
    require(
        result == 0, f"{name} returned {result}. Check state and logs before resuming"
    )
    if name != "batch":
        state(c, name)
    print("PASS", name)


def request(route):
    with urllib.request.urlopen("http://127.0.0.1:8188/" + route, timeout=6) as f:
        return json.load(f)


def _runtime_graphs(c):
    """Derive dependencies from the approved route, retaining batch defaults."""
    if "required_stages" in c:
        from colab_stage_pipeline import build_stage_prompt

        require(c["required_stages"], "Choose at least one required stage")
        return [
            build_stage_prompt(stage, "source.png") for stage in c["required_stages"]
        ]

    from character_batch import detect
    from character_graph import build

    return [detect("a", "b"), build("a", "b", "c", "edit", 1, "test")]


def check_server(c):
    proc = json.loads((Path(c["worker"]) / "state/server.json").read_text())
    require(
        proc["nonce"] == c["nonce"] and proc["run"] == c["run_name"],
        "Different server session or run",
    )
    cmd = Path("/proc", str(proc["pid"]), "cmdline").read_bytes().split(b"\x00")
    require(
        str(resolve_output_dir(c)).encode() in cmd,
        "Output directory mismatch",
    )
    require(not any(request("queue").values()), "Queue busy")
    needed = {n["class_type"] for g in _runtime_graphs(c) for n in g.values()}
    if "required_stages" not in c:
        needed.update({"CropMask", "ImageCrop", "ImageToMask"})
    missing = needed - set(request("object_info"))
    require(not missing, "Missing nodes " + str(sorted(missing)))
    print("PASS local server, queue and nodes")


def start(c):
    from colab_persistence import guard

    state(c, "env")
    state(c, "models")
    verify_runtime(c)
    require(c["approved"] is True, "Confirm runtime")
    worker = Path(c["worker"])
    run = Path(c["root"]) / "Results" / c["run_name"]
    guard(run)
    marker = worker / "state/server.json"
    if marker.exists():
        return check_server(c)
    import socket

    with socket.socket() as sock:
        require(sock.connect_ex(("127.0.0.1", 8188)) != 0, "Port in use")
    raw = resolve_output_dir(c)
    raw.mkdir(parents=True, exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GOOGLE_APPLICATION_CREDENTIALS")
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with (worker / "server.log").open("ab") as log:
        p = subprocess.Popen(
            [
                sys.executable,
                "main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                "8188",
                "--output-directory",
                str(raw),
            ],
            cwd=worker / "ComfyUI",
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
    marker.write_text(
        json.dumps({"nonce": c["nonce"], "pid": p.pid, "run": c["run_name"]})
    )
    for _ in range(180):
        require(p.poll() is None, "Check private worker/server.log")
        try:
            request("queue")
        except OSError:
            time.sleep(1)
        else:
            return check_server(c)
    raise TimeoutError("Check server.log before retry")


def materialize(c):
    """Stage only masks and records for explicitly listed jobs."""
    root = Path(c["root"])
    require(c["approved"] is True, "Confirm runtime before staging inputs")
    from reference_set import expand

    original = json.loads((root / "jobs.json").read_text())
    require(isinstance(original, list) and original, "Empty job list")
    jobs = expand(root, original)
    require(isinstance(jobs, list) and jobs, "Empty job list")
    require(
        all(j.get("authorized") is True for j in jobs), "Review each job before staging"
    )
    c.pop("jobs_digest", None)
    c.pop("reviewed", None)
    c["generate"] = False
    job_hash = digest(root / "jobs.json")
    c["variants"] = sorted(
        {j["variation_mode"] for j in jobs if "variation_mode" in j}
        | ({"jewellery"} if any("jewellery_reference" in j for j in jobs) else set())
    )
    require(
        set(c["variants"]) <= {"training", "comparison", "jewellery"}, "Unknown variant"
    )
    wanted = set()
    for j in jobs:
        for key in ("source", "reference", "mask", "jewellery_reference"):
            if key in j:
                f = (root / j[key]).resolve()
                require(
                    f.is_relative_to(root.resolve()) and f.is_file(),
                    "Missing or external " + key,
                )
        if "variation_mode" in j:
            stem = Path(j["source"]).stem
            require(
                re.fullmatch(r"Target-[0-9]{4}", stem)
                and j["boxes"] == f"Review/{stem}/boxes.json",
                "Target record mismatch",
            )
            wanted.add(stem)
    archive = root / c.get("review_zip", "Review/target-review.zip")
    review_sha = c.get("review_sha256")
    if review_sha is not None:
        require(
            archive.is_file() and digest(archive) == review_sha,
            "Review archive mismatch",
        )
    if wanted and archive.is_file():
        if review_sha is None:
            print(
                "NOTE materializing review zip without a pinned digest; set review_sha256 to enforce"
            )
        with zipfile.ZipFile(archive) as z:
            for stem in sorted(wanted):
                rec = json.loads(z.read(stem + "/boxes.json"))
                require(
                    rec["source"]
                    == next(
                        Path(j["source"]).name
                        for j in jobs
                        if Path(j["source"]).stem == stem
                    ),
                    "Target name mismatch",
                )
                for name in ["boxes.json", *[b["mask"] for b in rec["boxes"]]]:
                    require(Path(name).name == name, "Unexpected mask path")
                    path = root / "Review" / stem / name
                    require(
                        path.resolve().is_relative_to((root / "Review").resolve()),
                        "Invalid path",
                    )
                    path.parent.mkdir(exist_ok=True)
                    payload = z.read(stem + "/" + name)
                    if not path.exists():
                        with path.open("xb") as f:
                            f.write(payload)
                    require(path.read_bytes() == payload, "Conflicting review record")
    c["jobs_digest"] = job_hash
    c["expanded_digest"] = hashlib.sha256(
        json.dumps(jobs, sort_keys=True).encode()
    ).hexdigest()
    total = sum(
        6 if j.get("variation_mode") in ("training", "comparison") else 1 for j in jobs
    )
    print(
        "PLAN",
        len(original),
        "entries →",
        len(jobs),
        "character jobs → at most",
        total,
        "final candidates. Jewellery adds separate sampling.",
    )
    print("PASS", len(jobs), "job entries,", len(wanted), "shared detection sets")


def final_check(c):
    check_server(c)
    sync = state(c, "sync")
    require(
        sync.get("run_name") == c["run_name"] and sync.get("shutdown_ready") is True,
        "Review incomplete",
    )
    require(
        c.get("jobs_digest")
        == digest(Path(c.get("jobs_path", Path(c["root"]) / "jobs.json"))),
        "Changed jobs",
    )
    run_pin_file = Path(c["root"]) / "Results" / c["run_name"] / "run-pins.json"
    require(run_pin_file.is_file(), "run-pins.json missing for this run")
    run_pins = json.loads(run_pin_file.read_text())
    require(
        run_pins.get("jobs_digest") == c.get("jobs_digest"),
        "run-pins.json jobs_digest does not match current plan; batch was not run for this plan",
    )
    worker_state = Path(c["worker"]) / "state"
    ledger_p = worker_state / "ledger.json"
    sync_p = worker_state / "sync.json"
    require(
        ledger_p.is_file() and sync_p.is_file(), "Worker ledger or sync file missing"
    )
    run_dir = Path(c["root"]) / "Results" / c["run_name"]
    expected_l_name = f"ledger-{digest(ledger_p)}.json"
    expected_s_name = f"sync-{digest(sync_p)}.json"
    l_copy = run_dir / expected_l_name
    s_copy = run_dir / expected_s_name
    require(
        l_copy.is_file() and s_copy.is_file(),
        "Current worker ledger/sync receipts missing from run folder",
    )
    sync_bytes = sync_p.read_bytes()
    require(
        s_copy.read_bytes() == sync_bytes
        and json.loads(sync_bytes).get("shutdown_ready") is True
        and l_copy.read_bytes() == ledger_p.read_bytes(),
        "Receipt bytes differ from current worker records or shutdown_ready not true",
    )
    import batch_stage

    batch_stage._verify_persistence(
        run_dir, c, state_for_review(c), None, c["scripts_dir"]
    )
    if c.get("results_id"):
        print(
            "Drive verification complete. Review held jobs and results before manually disconnecting."
        )
    else:
        print(
            "Local persistence stub re-verified. Review held jobs and results before manually disconnecting."
        )


def _stub_run_dir(c):
    """Resolve existing local stub run directory (nested Results/<run> or flat <run>) without creating it."""
    stub_base = Path(c["drive_root"])
    nested = stub_base / "Results" / c["run_name"]
    flat = stub_base / c["run_name"]
    chosen = nested if nested.is_dir() else flat
    require(chosen.is_dir(), "Stub run folder missing")
    return chosen


def run_jobs(c):
    import batch_stage
    import character_batch
    from colab_persistence import guard, verify

    require(
        (isinstance(c.get("results_id"), str) and bool(c["results_id"]))
        or (isinstance(c.get("drive_root"), str) and bool(c["drive_root"])),
        "Supply a non-empty results_id or drive_root before generation",
    )
    root = Path(c["root"])
    run = root / "Results" / c["run_name"]
    guard(run)
    worker = Path(c["worker"])
    jobs = Path(c.get("jobs_path", root / "jobs.json"))
    require(
        c.get("jobs_digest") == digest(jobs),
        "Review the current jobs file before generation",
    )
    if "expanded_digest" in c:
        from reference_set import expand

        current = expand(root, json.loads(jobs.read_text()))
        require(
            hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
            == c["expanded_digest"],
            "Reference set changed",
        )
    if not (worker / "state" / "ledger.json").is_file():
        from colab_persistence import has_sync_receipts

        prior_local = False
        for _base, _dirs, _files in os.walk(run):
            for _fn in _files:
                if re.fullmatch(
                    r"(?:ledger|sync)-[0-9a-f]{64}\.json", _fn
                ) or re.fullmatch(r"submission-\d{4}\.json", _fn):
                    prior_local = True
                    break
            if prior_local:
                break
        prior_api = bool(c.get("results_id")) and has_sync_receipts(
            c["results_id"], c["run_name"]
        )
        prior_stub = False
        if c.get("drive_root"):
            try:
                sdir = _stub_run_dir(c)
            except RuntimeError:
                sdir = None
            if sdir is not None:
                prior_stub = any(
                    (
                        re.fullmatch(r"(?:ledger|sync)-[0-9a-f]{64}\.json", p.name)
                        or re.fullmatch(r"submission-\d{4}\.json", p.name)
                    )
                    for p in sdir.rglob("*")
                    if p.is_file()
                )
        require(
            not (prior_local or prior_api or prior_stub),
            "Prior batch sync receipts exist on Drive without local worker ledger; reconcile or use a new run_name",
        )
    pin = run / "run-pins.json"
    frozen = {
        k: c[k]
        for k in (
            "inventory_sha256",
            "extras_sha256",
            "manifest_sha256",
            "jobs_digest",
            "run_name",
        )
    }
    if "expanded_digest" in c:
        frozen["expanded_digest"] = c["expanded_digest"]
    if not pin.exists():
        with pin.open("x") as f:
            json.dump(frozen, f)
    if c.get("drive_root") and not c.get("results_id"):
        sdir = _stub_run_dir(c)
        spin = sdir / "run-pins.json"
        if not spin.exists():
            with spin.open("xb") as f:
                f.write(pin.read_bytes())
    require(
        json.loads(pin.read_text()) == frozen,
        "Changed jobs or model pins. Use a fresh run",
    )
    if c.get("results_id"):
        verify(run, c["results_id"])

    def invoke(job, folder, variant, key):
        guard(folder)
        require(digest(jobs) == c["jobs_digest"], "Changed jobs")
        if "character_sha256" in job:
            require(
                digest(root / job["reference"]) == job["character_sha256"],
                "Character changed",
            )
        if job.get("jewellery_reference") and job.get("jewellery_sha256"):
            require(
                digest(root / job["jewellery_reference"]) == job["jewellery_sha256"],
                "Jewellery reference changed",
            )
        payload = dict(job, assets=root, comfy=worker / "ComfyUI", raw=folder / "Raw")
        if variant in ("comparison", "training"):
            if "target_sha256" in job:
                payload["report_file"] = (
                    folder / "Analysis" / job["target_sha256"] / (key + ".json")
                )
            return character_batch.variations(payload, folder)
        return character_batch.process(job["source"], job["reference"], payload, folder)

    previous = worker / "state/ledger.json"
    if previous.exists():
        prior = json.loads(previous.read_text())
        require(
            prior.get("run_name") == c["run_name"] and prior.get("nonce") == c["nonce"],
            "Previous ledger belongs to another session",
        )
    result = batch_stage.run(c, runner=invoke)
    if result == 0:
        sync_path = worker / "state" / "sync.json"
        try:
            for name in ("ledger", "sync"):
                p = worker / "state" / (name + ".json")
                if p.exists():
                    record = json.loads(p.read_text())
                    require(
                        record["run_name"] == c["run_name"]
                        and record["nonce"] == c["nonce"],
                        "Stale run record",
                    )
                    copy = run / (name + "-" + digest(p) + ".json")
                    if not copy.exists():
                        with copy.open("xb") as f:
                            f.write(p.read_bytes())
                    require(digest(copy) == digest(p), "Record mismatch")
                    if c.get("drive_root") and not c.get("results_id"):
                        stub_base = Path(c["drive_root"])
                        stub_run = stub_base / "Results" / c["run_name"]
                        if (
                            not stub_run.is_dir()
                            and (stub_base / c["run_name"]).is_dir()
                        ):
                            stub_run = stub_base / c["run_name"]
                        require(
                            stub_run.is_dir(),
                            "Stub run folder missing for receipt mirror",
                        )
                        scopy = stub_run / copy.name
                        if not scopy.exists():
                            with scopy.open("xb") as f:
                                f.write(copy.read_bytes())
                        require(digest(scopy) == digest(copy), "Stub record mismatch")
            batch_stage._verify_persistence(
                run, c, state_for_review(c), None, c["scripts_dir"]
            )
            # Only after receipts verify on Drive/stub do we mark shutdown_ready and record the final sync receipt.
            sync_rec = json.loads(sync_path.read_text())
            sync_rec["shutdown_ready"] = True
            _atomic_json(sync_path, sync_rec)
            final_copy = run / ("sync-" + digest(sync_path) + ".json")
            if not final_copy.exists():
                with final_copy.open("xb") as f:
                    f.write(sync_path.read_bytes())
            require(
                digest(final_copy) == digest(sync_path), "Final sync receipt mismatch"
            )
            if c.get("drive_root") and not c.get("results_id"):
                stub_base = Path(c["drive_root"])
                stub_run = stub_base / "Results" / c["run_name"]
                if not stub_run.is_dir() and (stub_base / c["run_name"]).is_dir():
                    stub_run = stub_base / c["run_name"]
                require(
                    stub_run.is_dir(),
                    "Stub run folder missing for final receipt mirror",
                )
                sfc = stub_run / final_copy.name
                if not sfc.exists():
                    with sfc.open("xb") as f:
                        f.write(final_copy.read_bytes())
                require(
                    digest(sfc) == digest(final_copy), "Final stub receipt mismatch"
                )
            batch_stage._verify_persistence(
                run, c, state_for_review(c), None, c["scripts_dir"]
            )
        except Exception:
            fail_rec = json.loads(sync_path.read_text()) if sync_path.exists() else {}
            fail_rec["shutdown_ready"] = False
            _atomic_json(sync_path, fail_rec)
            raise
    return result


def review(c):
    ledger = json.loads((Path(c["worker"]) / "state/ledger.json").read_text())
    for key, job in ledger["jobs"].items():
        print(key, job["state"], job.get("review_status"))
    print("Review results in Drive. Copy only approved job keys into the review cell.")


def verify_runtime(c):
    import colab_preflight
    from colab_models import check

    worker = Path(c["worker"])
    colab_preflight.verify(worker / "extras", c["extras_sha256"])
    inventory = worker / "SHA256SUMS.json"
    original = Path(c["root"]) / "inventory.json"
    require(digest(original) == c["inventory_sha256"], "Inventory changed")
    manifest = json.loads(original.read_text())
    require(json.loads(inventory.read_text()) == manifest, "Worker inventory changed")
    for row in manifest["files"]:
        f = worker / row["path"]
        require(
            f.resolve().is_relative_to(worker.resolve()) and digest(f) == row["sha256"],
            "Worker file changed",
        )
    model_file = Path(c["root"]) / "models.json"
    require(digest(model_file) == c["manifest_sha256"], "Weight manifest changed")
    targets = set()
    for row in json.loads(model_file.read_text()):
        check(worker / "ComfyUI/models" / row["target"], row)
        targets.add(row["target"])
    loaders = {
        "CheckpointLoaderSimple": ("ckpt_name", ("checkpoints",)),
        "UNETLoader": ("unet_name", ("unet", "diffusion_models")),
        "UnetLoaderGGUF": ("unet_name", ("unet", "diffusion_models")),
        "CLIPLoader": ("clip_name", ("clip", "text_encoders")),
        "VAELoader": ("vae_name", ("vae",)),
        "LoraLoaderModelOnly": ("lora_name", ("loras",)),
        "KandinskyImageSR2Loader": ("model_name", ("diffusion_models",)),
    }
    for graph in _runtime_graphs(c):
        for node in graph.values():
            if node["class_type"] in loaders:
                field, groups = loaders[node["class_type"]]
                name = node["inputs"][field]
                require(
                    any(group + "/" + name in targets for group in groups),
                    "Missing verified loader file " + name,
                )


def accept(c, keys):
    require(isinstance(keys, list) and keys, "Supply reviewed job IDs")
    ledger = state_for_review(c)
    require(
        all(ledger["jobs"].get(k, {}).get("state") == "done" for k in keys),
        "Only completed IDs may be approved",
    )
    c["reviewed"] = keys
    stage(c, "batch")
    if "target_folder" in c:
        from colab_persistence import verify
        from folder_batch import archive_completed

        archive_completed(c, state_for_review(c), verify)


def state_for_review(c):
    ledger = json.loads((Path(c["worker"]) / "state/ledger.json").read_text())
    require(
        ledger["run_name"] == c["run_name"] and ledger["nonce"] == c["nonce"],
        "Wrong review session",
    )
    return ledger


def accept_all(c, confirmed=False):
    require(confirmed is True, "Review the results first")
    ledger = state_for_review(c)
    accept(c, [k for k, v in ledger["jobs"].items() if v.get("state") == "done"])
