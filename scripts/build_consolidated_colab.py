"""Generate notebooks/consolidated_comfy_colab.ipynb offline.

Writes to argv[1] when supplied, or to notebooks/consolidated_comfy_colab.ipynb.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

MODULE_REPO = "kairin/000-222-my-comfyui-nodes"
SPARK_FILE = "node_library/geometry/spark_downscale_1536.py"
REQUIREMENTS_FILE = "scripts/colab-session-requirements.txt"
PINNED_KANDINSKY_NODE_REV = "9babb2e8287bc2fefd7b975825925318fba1414f"
PINNED_MODULES = (
    "batch_stage.py",
    "character_batch.py",
    "character_graph.py",
    "colab_models.py",
    "colab_persistence.py",
    "colab_preflight.py",
    "colab_prepare.py",
    "colab_session.py",
    "colab_stage_pipeline.py",
    "env_stage.py",
    "folder_batch.py",
    "kandinsky_graph.py",
    "krea_edit.py",
    "launch.py",
    "models_stage.py",
    "reference_set.py",
    "subject_depth.py",
    "subject_export.py",
)


def compute_module_sha256(scripts_dir: Path | None = None) -> dict[str, str]:
    """Compute SHA-256 digests for all pinned modules in deterministic order."""
    base = scripts_dir if scripts_dir is not None else Path(__file__).resolve().parent
    digests: dict[str, str] = {}
    for fname in sorted(PINNED_MODULES):
        path = base / fname
        if not path.is_file():
            raise FileNotFoundError(f"Pinned module missing: {path}")
        with path.open("rb") as stream:
            digests[fname] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def build_notebook(scripts_dir: Path | None = None) -> nbformat.NotebookNode:
    """Build and validate the consolidated ComfyUI Colab notebook."""
    module_sha256 = compute_module_sha256(scripts_dir)
    root = (scripts_dir or Path(__file__).resolve().parent).parent
    assets = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in (SPARK_FILE, REQUIREMENTS_FILE)
    }
    cells = []

    def add(cell: nbformat.NotebookNode, cid: str) -> None:
        cell["id"] = cid
        cells.append(cell)

    def md(cid: str, text: str) -> None:
        add(new_markdown_cell(text.strip("\n")), cid)

    def code(cid: str, src: str, tags: list[str] | None = None) -> None:
        cell = new_code_cell(src.strip("\n"))
        if tags:
            cell["metadata"]["tags"] = tags
        cell["metadata"]["environment"] = ["local", "notebook"]
        add(cell, cid)

    md(
        "title",
        """
# ComfyUI on Colab

**First launch** · Choose `launch` below, tick `approved`, then select **Runtime → Run all**.
Leave `release_channel` on `release-v-*` to follow the highest numbered stable GitHub release.
You can also enter an exact published tag. For the unmerged review branch only, select `preview`.
A standard CPU runtime works for the canvas, Spark downscaling and canvas padding.
The server uses VM storage and Colab’s private port link. Download results before disconnecting.

**Super Resolution** · Select a GPU before starting, allow notebook access to `HF_TOKEN` in Colab Secrets,
and tick `load_kandinsky`. Review the two files (about 8.3 GB) and type `DOWNLOAD` when prompted.
Choose **Kandinsky** in the image tool form to run a 2× test. GPU time can incur charges.
Always finish with **Runtime → Disconnect and delete runtime**.

**Review first** · Step 2 downloads the runtime files from the verified GitHub commit
and checks every SHA-256 before importing code. The default `check` mode builds a sample graph
without starting ComfyUI, reading secrets or downloading models. It needs GitHub access unless
you set `module_source_dir` to the matching checkout’s `scripts` folder.

**Prepared batch** · `execute` requires an approved Drive batch with private manifests, a source digest and a Results folder ID.
It does not install dependencies. Never put credentials in a notebook cell.
Vision Lab uses its own notebook with `HF_TOKEN` and `QWEN_APP_PASSWORD`.
""",
    )

    code(
        "parameters",
        """
#@title 1 · Main { display-mode: "form" }
phase = "check" #@param ["check", "launch", "execute"]
release_channel = "release-v-*" #@param ["release-v-*", "preview"] {allow-input: true}
approved = False #@param {type:"boolean"}
load_kandinsky = False #@param {type:"boolean"}
#@markdown **Prepared batch only** · Expand the code for private parameters or use Papermill.
run_name = "run-01"
drive_root_path = "/content/drive/MyDrive/ComfyUI/Ideogram"
stage_order = ["super_resolution"]
sr_scale = 2
sr_creativity = 2
sr_model_name = "kandinsky_imagesr2_bf16.safetensors"
sr_vae_name = "z_image_vae.safetensors"
enable_gnm = False
module_source_dir = ""
approval_policy = "interactive"
drive_layout_hint = "unified"
results_id = ""
inventory_sha256 = ""
extras_sha256 = ""
models_sha256 = ""
source_image_name = "sample_96x64.png"
source_image_path = ""
source_sha256 = ""
output_dir = ""
""",
        tags=["parameters"],
    )

    code(
        "params-validate",
        """
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

VERIFIED_SESSION = None
RELEASE_VERIFIED = None
if not isinstance(release_channel, str):
    raise SystemExit("Choose a release or preview for release_channel.")

VALID_TOOLS = (
    "face_landmarks",
    "subject_extract",
    "ideogram_edit",
    "krea_edit",
    "inpaint",
    "outpaint",
    "super_resolution",
    "gnm_reconstruct",
)

PARAM_ERRORS = []
if not isinstance(run_name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
    PARAM_ERRORS.append("run_name must use only letters, digits, hyphens, or underscores")
if phase not in ("check", "launch", "execute"):
    PARAM_ERRORS.append("phase must be check, launch or execute")
if not isinstance(load_kandinsky, bool):
    PARAM_ERRORS.append("load_kandinsky must be a boolean")
if not isinstance(drive_root_path, str) or not drive_root_path.strip():
    PARAM_ERRORS.append("drive_root_path must be a non-empty path")
if approval_policy not in ("interactive", "preapproved"):
    PARAM_ERRORS.append("approval_policy must be interactive or preapproved")

if isinstance(stage_order, str):
    STAGE_LIST = [item.strip() for item in stage_order.split(",") if item.strip()]
elif isinstance(stage_order, (list, tuple)):
    STAGE_LIST = list(stage_order)
else:
    STAGE_LIST = []
if not STAGE_LIST or not all(isinstance(s, str) and s in VALID_TOOLS for s in STAGE_LIST):
    PARAM_ERRORS.append("stage_order must name one or more supported tools")

if not isinstance(sr_scale, int) or isinstance(sr_scale, bool) or sr_scale not in (1, 2, 4):
    PARAM_ERRORS.append("sr_scale must be 1, 2, or 4")
if not isinstance(sr_creativity, int) or isinstance(sr_creativity, bool) or not 0 <= sr_creativity <= 8:
    PARAM_ERRORS.append("sr_creativity must be an integer from 0 to 8")
if not isinstance(sr_model_name, str) or not sr_model_name.strip():
    PARAM_ERRORS.append("sr_model_name must be a non-empty runtime alias")
if not isinstance(sr_vae_name, str) or not sr_vae_name.strip():
    PARAM_ERRORS.append("sr_vae_name must be a non-empty runtime alias")
if not isinstance(enable_gnm, bool):
    PARAM_ERRORS.append("enable_gnm must be a boolean")
if not isinstance(approved, bool):
    PARAM_ERRORS.append("approved must be a boolean")
if not isinstance(module_source_dir, str):
    PARAM_ERRORS.append("module_source_dir must be a string")
if not isinstance(source_image_name, str) or Path(source_image_name).name != source_image_name:
    PARAM_ERRORS.append("source_image_name must be a bare filename")
if not isinstance(source_image_path, str):
    PARAM_ERRORS.append("source_image_path must be a string")
if not isinstance(output_dir, str):
    PARAM_ERRORS.append("output_dir must be a string")
elif output_dir.strip():
    _out_p = Path(output_dir.strip())
    if not _out_p.is_absolute() or ".." in _out_p.parts:
        PARAM_ERRORS.append("output_dir must be an absolute path without '..'")
if source_sha256 and not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
    PARAM_ERRORS.append("source_sha256 must be empty or a 64-character hex digest")

try:
    ON_REMOTE = importlib.util.find_spec("google.colab") is not None
except ModuleNotFoundError:
    ON_REMOTE = False

if phase == "launch":
    if not ON_REMOTE:
        PARAM_ERRORS.append("launch requires a hosted Google Colab notebook")
    if approved is not True:
        PARAM_ERRORS.append("review runtime use and tick approved before launch")
if phase == "execute":
    if not ON_REMOTE:
        PARAM_ERRORS.append("execute phase requires a Colab runtime")
    if approved is not True:
        PARAM_ERRORS.append("execute phase requires approved=True")
    if not all(
        isinstance(d, str) and re.fullmatch(r"[0-9a-f]{64}", d)
        for d in (inventory_sha256, extras_sha256, models_sha256)
    ):
        PARAM_ERRORS.append("execute phase requires three 64-character hex digests")
    if not isinstance(results_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", results_id):
        PARAM_ERRORS.append("execute phase requires a valid Drive results_id")
    if not source_image_path.strip():
        PARAM_ERRORS.append("execute phase requires non-empty source_image_path")
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        PARAM_ERRORS.append("execute phase requires a 64-character hex source_sha256")

if PARAM_ERRORS:
    raise SystemExit("Parameter check failed: " + "; ".join(PARAM_ERRORS))

WORK = Path(tempfile.mkdtemp(prefix="comfy-stage-"))
LOG_PATH = WORK / "events.jsonl"
_REDACT_FN = None


def log_event(stage, status, **extra):
    rec = {"t": round(time.time(), 3), "stage": stage, "status": status, "phase": phase}
    rec.update(extra)
    if _REDACT_FN is not None:
        rec = _REDACT_FN(rec)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\\n")


log_event("params", "ok", stages=STAGE_LIST)
print("Mode:", phase)
""",
    )

    code(
        "release-check",
        """#@title Verify the notebook and pin the session { display-mode: "form" }
import ast

VERIFIED_SESSION = None
RELEASE_VERIFIED = None
MODULE_REPO = "REPO_PLACEHOLDER"
NOTEBOOK_PATH = "notebooks/consolidated_comfy_colab.ipynb"
RELEASE_RESOLVER_CODE

def notebook_text(notebook):
    # Colab changes the source when a form is edited. Compare all code except
    # literal parameter values. Ignore execution counts, outputs and cell IDs.
    cells = []
    for cell in notebook["cells"]:
        text = "".join(cell["source"]).replace("\\r\\n", "\\n").rstrip()
        if cell["cell_type"] == "code" and text.startswith(("#@title 1 · Main", "#@title 5 · Image tools")):
            tree = ast.parse(text)
            for stmt in tree.body:
                if not isinstance(stmt, ast.Assign):
                    break
                ast.literal_eval(stmt.value)
                stmt.value = ast.Constant(None)
            text = ast.dump(tree)
        cells.append((cell["cell_type"], text))
    return cells

def open_notebook():
    try:
        from google.colab import _message
        return _message.blocking_request("get_ipynb", timeout_sec=30)["ipynb"]
    except Exception:
        if not os.environ.get("COMFY_NOTEBOOK_FILE"):
            raise SystemExit("Cannot read the open notebook. Reopen it in Colab and run all cells.") from None
        return json.loads(Path(os.environ["COMFY_NOTEBOOK_FILE"]).read_text())

def check_release():
    try:
        version, head = resolve_release(MODULE_REPO, release_channel)
    except ValueError as error:
        raise SystemExit(f"STOP: {error}") from None
    except Exception as error:
        raise SystemExit(f"Cannot resolve GitHub {release_channel} ({type(error).__name__}). Retry the check.") from None
    link = f"https://colab.research.google.com/github/{MODULE_REPO}/blob/{head}/{NOTEBOOK_PATH}"
    try:
        with urllib.request.urlopen(
            f"https://raw.githubusercontent.com/{MODULE_REPO}/{head}/{NOTEBOOK_PATH}", timeout=30
        ) as response:
            latest = json.load(response)
        matches = notebook_text(open_notebook()) == notebook_text(latest)
    except Exception as error:
        raise SystemExit(f"Cannot verify GitHub {version} ({type(error).__name__}). Retry or reopen {link}") from None
    if not matches:
        raise SystemExit(f"STOP: This notebook differs from {version} at {head[:12]}. Open the matching copy: {link}")
    print(f"Verified notebook against {version} at {head}")
    print(f"Review the runtime: https://github.com/{MODULE_REPO}/tree/{head}/scripts")
    return version, head

if phase == "check" and module_source_dir:
    print("Offline check of local files only. No release has been verified.")
    RELEASE_NAME, MODULE_REF = "offline", None
else:
    if release_channel == "preview":
        print("PREVIEW · Checking the unmerged review branch.")
    RELEASE_NAME, MODULE_REF = check_release()
RELEASE_VERIFIED = (phase, release_channel, module_source_dir, MODULE_REF)
""".replace("REPO_PLACEHOLDER", MODULE_REPO).replace(
            "RELEASE_RESOLVER_CODE",
            (root / "scripts/colab_release.py").read_text(encoding="utf-8"),
        ),
    )

    pins_block = (
        '#@title 2 · Fetch and verify the pinned runtime { display-mode: "form" }\n'
        f"PINNED_KANDINSKY_NODE_REV = {PINNED_KANDINSKY_NODE_REV!r}\n"
        f"MODULE_SHA256 = {json.dumps(module_sha256, indent=2, sort_keys=True)}\n"
        f"SPARK_FILE = {SPARK_FILE!r}\n"
        f"REQUIREMENTS_FILE = {REQUIREMENTS_FILE!r}\n"
        f"ASSET_SHA256 = {json.dumps(assets, indent=2, sort_keys=True)}\n"
    )

    code(
        "modules-verify",
        pins_block
        + """
VERIFIED_SESSION = None
if not globals().get("RELEASE_VERIFIED") or RELEASE_VERIFIED != (phase, release_channel, module_source_dir, MODULE_REF):
    raise SystemExit("Run the notebook version check before loading the runtime.")

def verified_file(path, expected):
    if module_source_dir:
        folder = Path(module_source_dir)
        src_file = folder / path.removeprefix("scripts/") if path.startswith("scripts/") else folder.parent / path
        if not src_file.is_file():
            raise SystemExit(f"Missing pinned module or asset: {src_file}")
        payload = src_file.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/{MODULE_REPO}/{MODULE_REF}/{path}"
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                payload = response.read()
        except OSError as error:
            raise SystemExit(
                f"Cannot download {path} at {MODULE_REF[:12]} ({error}). "
                "Check GitHub access and rerun step 2, or set module_source_dir."
            ) from None
    got = hashlib.sha256(payload).hexdigest()
    if got != expected:
        raise SystemExit(f"Module SHA-256 mismatch for {path}: expected {expected}, got {got}")
    return payload

# Only put the new directory on Python's import path after every file verifies.
print("Reading runtime files from", module_source_dir or f"{MODULE_REPO}@{MODULE_REF}")
MODULES_DIR = Path(tempfile.mkdtemp(prefix="comfy-mods-"))
for fname, expected in MODULE_SHA256.items():
    (MODULES_DIR / fname).write_bytes(verified_file("scripts/" + fname, expected))
SPARK_SOURCE = verified_file(SPARK_FILE, ASSET_SHA256[SPARK_FILE]).decode("utf-8")
REQUIREMENTS = verified_file(REQUIREMENTS_FILE, ASSET_SHA256[REQUIREMENTS_FILE]).decode("utf-8")

for mod_name in sorted(fname[:-3] for fname in MODULE_SHA256):
    sys.modules.pop(mod_name, None)
sys.path.insert(0, str(MODULES_DIR))
importlib.invalidate_caches()

LOADED_MODULES = {
    mod_name: importlib.import_module(mod_name)
    for mod_name in sorted(fname[:-3] for fname in MODULE_SHA256)
}
kandinsky_graph = LOADED_MODULES["kandinsky_graph"]
colab_stage_pipeline = LOADED_MODULES["colab_stage_pipeline"]
colab_persistence = LOADED_MODULES["colab_persistence"]
colab_models = LOADED_MODULES["colab_models"]
colab_preflight = LOADED_MODULES["colab_preflight"]
character_batch = LOADED_MODULES["character_batch"]
krea_edit = LOADED_MODULES["krea_edit"]
launch = LOADED_MODULES["launch"]
colab_session = LOADED_MODULES["colab_session"]

_REDACT_FN = colab_stage_pipeline.redact_event_log
log_event("modules", "verified", count=len(MODULE_SHA256), commit=MODULE_REF, release=RELEASE_NAME)
VERIFIED_SESSION = (phase, release_channel)
print(f"Verified {len(MODULE_SHA256)} modules, Spark downscaler and dependency list")
""",
    )

    code(
        "offline-plan-smoke",
        """
#@title 3 · Validate the plan { display-mode: "form" }
if phase != "execute":
    fixture_path = WORK / source_image_name
    if not fixture_path.exists():
        try:
            from PIL import Image

            Image.new("RGB", (96, 64), (48, 96, 144)).save(fixture_path, "PNG")
        except ImportError:
            fixture_path.write_bytes(b"synthetic-96x64-fixture")
    effective_source_path = str(fixture_path)
    effective_source_sha = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    colab_stage_pipeline.verify_immutable_source(fixture_path, effective_source_sha)
else:
    fixture_path = None
    effective_source_path = source_image_path.strip()
    effective_source_sha = source_sha256

run_cfg = colab_stage_pipeline.build_run_config(
    effective_source_path,
    effective_source_sha,
    drive_root_path,
    approval_policy=approval_policy,
    run_name=run_name,
)

for tool_name in STAGE_LIST:
    stage_settings = {}
    if tool_name == "super_resolution":
        stage_settings = {
            "model_name": sr_model_name,
            "vae_name": sr_vae_name,
            "scale": sr_scale,
            "creativity": sr_creativity,
            "node_revision": PINNED_KANDINSKY_NODE_REV,
        }
    is_optional = tool_name == "gnm_reconstruct" or (
        tool_name == "krea_edit" and len(STAGE_LIST) > 1
    )
    colab_stage_pipeline.add_stage(
        run_cfg,
        tool_name,
        stage_settings,
        optional=is_optional,
    )

if not enable_gnm:
    try:
        colab_stage_pipeline.build_stage_prompt(
            {"stage_id": "gnm-check", "tool": "gnm_reconstruct", "settings": {}},
            Path(effective_source_path).name,
            gnm_verified=False,
        )
    except colab_stage_pipeline.StageHoldError:
        gnm_status = "held-unverified"
    else:
        raise AssertionError("GNM must remain held when unverified")
else:
    gnm_status = "requested"

if phase != "execute":
    synthetic_object_info = {
        "LoadImage": {},
        "SaveImage": {},
        "diffusion_models": [sr_model_name],
        "KandinskyImageSR2Loader": {
            "input": {"required": {"model_name": [[sr_model_name]]}}
        },
        "KandinskyImageSR2Upscale": {},
        "VAELoader": {"input": {"required": {"vae_name": [[sr_vae_name]]}}},
    }
    resolved_aliases = colab_stage_pipeline.resolve_kandinsky_aliases(
        synthetic_object_info, sr_model_name, sr_vae_name
    )
    sr_stage = next(
        (s for s in run_cfg["stages"] if s["tool"] == "super_resolution"),
        {
            "stage_id": "super_resolution-smoke",
            "tool": "super_resolution",
            "settings": {
                "model_name": sr_model_name,
                "vae_name": sr_vae_name,
                "scale": sr_scale,
                "creativity": sr_creativity,
                "node_revision": PINNED_KANDINSKY_NODE_REV,
            },
        },
    )
    sr_prompt = colab_stage_pipeline.build_stage_prompt(
        sr_stage,
        source_image_name,
        object_info=synthetic_object_info,
    )
    class_types = {node["class_type"] for node in sr_prompt.values()}
    assert {
        "LoadImage",
        "KandinskyImageSR2Loader",
        "VAELoader",
        "KandinskyImageSR2Upscale",
        "SaveImage",
    } <= class_types
    colab_stage_pipeline.verify_immutable_source(fixture_path, effective_source_sha)
    sample_manifest = colab_stage_pipeline.build_run_manifest(
        run_cfg,
        outputs=[],
        node_revision=PINNED_KANDINSKY_NODE_REV,
    )
    log_event(
        "plan",
        "ok",
        stage_count=len(run_cfg["stages"]),
        gnm_status=gnm_status,
        config_sha256=sample_manifest["config_sha256"],
    )
    print(
        "sample graph ok | stages:",
        [s["stage_id"] for s in run_cfg["stages"]],
        "| aliases:",
        resolved_aliases["model_name"],
        resolved_aliases["vae_name"],
        "| gnm:",
        gnm_status,
    )
else:
    resolved_aliases = None
    sr_prompt = None
    sample_manifest = None
    log_event(
        "plan",
        "ready",
        stage_count=len(run_cfg["stages"]),
        gnm_status=gnm_status,
    )
    print(
        "execute plan ready | stages:",
        [s["stage_id"] for s in run_cfg["stages"]],
        "| gnm:",
        gnm_status,
    )
""",
    )

    code(
        "launch-session",
        """
#@title 4 · Start or reconnect to ComfyUI { display-mode: "form" }
if phase == "launch":
    if not ON_REMOTE or approved is not True:
        raise SystemExit("Select a Colab runtime and approve the launch first.")
    from google.colab import output
    comfy_session = colab_session.open_session(
        globals().get("comfy_session"),
        parent="/content",
        spark_source=SPARK_SOURCE,
        requirements=REQUIREMENTS,
        with_models=load_kandinsky,
    )
    print("ComfyUI ready ·", len(comfy_session["info"]), "nodes")
    print("Tools · Downscale, Pad canvas" + (", Kandinsky" if load_kandinsky else ""))
    print("Results folder:", comfy_session["root"] / "ComfyUI/output")
    try:
        output.serve_kernel_port_as_window(8188, anchor_text="Open ComfyUI")
    except Exception:
        print("The port link is unavailable. Use the image tool below.")
""",
    )

    md(
        "tools-md",
        """
## Image tools

Upload a photo through the Colab **Files** sidebar and paste its VM path below.
Leave the path blank for the 96 × 64 test image. Choose a tool, then run just this cell.
Downscale fits the long side within 1536 pixels. Pad canvas adds 64 pixels on each edge
for outpainting. Kandinsky uses the scale and creativity settings below.
The preview becomes part of the cell output. Clear outputs before sharing your notebook.
""",
    )

    code(
        "session-tools",
        """
#@title 5 · Image tools and Super Resolution { display-mode: "form" }
tool = "Choose a tool" #@param ["Choose a tool","Downscale","Pad canvas","Kandinsky","Stop server"]
image_path = "" #@param {type:"string"}
scale = 2 #@param [1,2,4] {type:"raw"}
creativity = 2 #@param {type:"slider", min:0, max:8, step:1}
download_result = True #@param {type:"boolean"}

if phase == "launch" and tool != "Choose a tool":
    if not globals().get("comfy_session"):
        raise SystemExit("Start the session in step 4 first.")
    if tool == "Stop server":
        colab_session.stop(comfy_session["process"])
        comfy_session = None
        print("Server stopped. Disconnect and delete the runtime to end billing.")
    elif approved is True and input(f"Run {tool} once? Type RUN to confirm: ").strip() == "RUN":
        from google.colab import files
        from IPython.display import display
        from PIL import Image
        result_path = colab_session.run_tool(
            comfy_session, tool, image_path.strip(), scale=int(scale), creativity=creativity
        )
        print("Saved in the VM:", result_path)
        with Image.open(result_path) as preview:
            preview.thumbnail((1024, 1024))
            display(preview.copy())
        if download_result:
            files.download(str(result_path))
    else:
        print("No prompt submitted.")
""",
    )

    md(
        "execute-setup-md",
        """
## Advanced · Prepared Drive batch

This cell runs only when `phase == "execute"` and `approved == True`.
Skip the remaining cells for ordinary interactive sessions. Use a fresh VM for a prepared batch.
Set `approval_policy = "preapproved"` only for a reviewed plan. Headless interactive plans pause before submission.
""",
    )

    code(
        "execute-setup",
        """
#@title Batch setup { display-mode: "form" }
EXECUTION_STATE = "not_started"
COMPLETED_REQUIRED_STAGES = []
HELD_REASON = ""
HELD_STATE_PATH = None
REQUIRED_STAGE_IDS = [s["stage_id"] for s in run_cfg["stages"] if not s.get("optional")]
approved_outputs = []
staged_inputs = []
runtime_cfg = None
drive_layout = None
live_object_info = None
verified_source_path = None
_FALLBACK_REQUIRED_NODES = frozenset(
    {
        "BasicGuider",
        "CLIPTextEncode",
        "CLIPLoader",
        "CheckpointLoaderSimple",
        "CropMask",
        "GNMReconstruct",
        "GetImageSize",
        "Ideogram4Scheduler",
        "ImageCompositeMasked",
        "ImageCrop",
        "ImagePadForOutpaint",
        "ImageToMask",
        "KSamplerSelect",
        "KandinskyImageSR2Loader",
        "KandinskyImageSR2Upscale",
        "LoadImage",
        "LoadImageMask",
        "MaskToImage",
        "RandomNoise",
        "ReferenceMultiLatent",
        "SAM3_Detect",
        "SamplerCustomAdvanced",
        "SaveImage",
        "UNETLoader",
        "UnetLoaderGGUF",
        "VAEDecode",
        "VAEEncodeForInpaint",
        "VAELoader",
    }
)
try:
    KNOWN_REQUIRED_NODES = frozenset(
        _FALLBACK_REQUIRED_NODES
        | {
            node
            for nodes in colab_stage_pipeline.TOOL_REQUIRED_NODES.values()
            for node in nodes
        }
        | {
            n["class_type"]
            for g in (
                character_batch.detect("a.png", "b"),
                LOADED_MODULES["character_graph"].build(
                    "a.png", "b.png", "c.png", "edit", 1, "test"
                ),
            )
            for n in g.values()
        }
    )
except Exception:
    KNOWN_REQUIRED_NODES = _FALLBACK_REQUIRED_NODES


def _atomic_write_bytes(target, raw_bytes):
    target = Path(target)
    if target.is_symlink():
        raise OSError("Refusing symlinked target file")
    tmp = target.with_name(f".{target.name}.tmp")
    if tmp.is_symlink():
        raise OSError("Refusing symlinked temp file")
    try:
        tmp.write_bytes(raw_bytes)
        tmp.replace(target)
    except OSError:
        try:
            if tmp.exists() and not tmp.is_symlink():
                tmp.unlink()
        except OSError:
            pass
        raise
    return target


def _try_persist_held_on_drive(run_dir, raw_bytes):
    try:
        drive_anchor = None
        candidate = None
        if (
            isinstance(drive_layout, dict)
            and drive_layout.get("mount_root")
            and drive_layout.get("ideogram_results")
        ):
            anchor = Path(drive_layout["mount_root"])
            if anchor.is_dir() and not anchor.is_symlink():
                drive_anchor = anchor
                candidate = (
                    Path(run_dir)
                    if run_dir is not None
                    else Path(drive_layout["ideogram_results"]) / run_name
                )
        else:
            drive_root = Path(drive_root_path)
            drive_mount = Path(os.environ.get("COLAB_DRIVE_MOUNT", "/content/drive"))
            if drive_root.is_dir() and not drive_root.is_symlink():
                drive_anchor = drive_root
                candidate = (
                    Path(run_dir)
                    if run_dir is not None
                    else drive_root / "Results" / run_name
                )
            elif (
                drive_mount.is_dir()
                and not drive_mount.is_symlink()
                and (drive_mount / "MyDrive").is_dir()
                and not (drive_mount / "MyDrive").is_symlink()
            ):
                drive_anchor = drive_mount / "MyDrive"
                layout_parent = {
                    "unified": drive_anchor / "ComfyUI",
                    "colab-data": drive_anchor / "colab-data",
                }.get(drive_layout_hint, drive_anchor)
                candidate = (
                    Path(run_dir)
                    if run_dir is not None
                    else layout_parent / "Ideogram" / "Results" / run_name
                )

        if drive_anchor is None or candidate is None:
            return None
        anchor_resolved = drive_anchor.resolve()
        cur = candidate
        while True:
            if cur.is_symlink():
                raise OSError("Refusing symlinked Drive path")
            if cur == drive_anchor or cur == cur.parent:
                break
            cur = cur.parent
        candidate.mkdir(parents=True, exist_ok=True)
        if not candidate.resolve().is_relative_to(anchor_resolved):
            raise OSError("Held directory escapes Drive anchor")
        return _atomic_write_bytes(candidate / "held-state.json", raw_bytes)
    except OSError:
        return None


def write_held_state(
    reason,
    run_dir,
    *,
    paused_stage_id=None,
    incomplete_stage=None,
    missing_nodes=None,
    stage_error=None,
):
    global EXECUTION_STATE, HELD_REASON, HELD_STATE_PATH
    safe_reason = colab_stage_pipeline.sanitize_held_text(str(reason))
    safe_error = (
        colab_stage_pipeline.sanitize_held_text(str(stage_error), max_len=80)
        if stage_error is not None
        else None
    )
    EXECUTION_STATE = "held"
    HELD_REASON = safe_reason
    safe_outputs = [
        {
            "stage_id": item.get("stage_id", ""),
            "filename": Path(str(item.get("path", ""))).name,
            "sha256": item.get("sha256", ""),
        }
        for item in approved_outputs
    ]
    payload = {
        "schema_version": colab_stage_pipeline.SCHEMA_VERSION,
        "run_name": run_name,
        "state": "held",
        "execution_state": "held",
        "reason": safe_reason,
        "held_reason": safe_reason,
        "paused_stage_id": paused_stage_id,
        "incomplete_stage": incomplete_stage or paused_stage_id,
        "required_stages": list(REQUIRED_STAGE_IDS),
        "completed_stages": list(COMPLETED_REQUIRED_STAGES),
        "completed_required_stages": list(COMPLETED_REQUIRED_STAGES),
        "approved_outputs": safe_outputs,
        "source_sha256": effective_source_sha,
    }
    if missing_nodes is not None:
        filtered_missing = [
            str(node) for node in missing_nodes if str(node) in KNOWN_REQUIRED_NODES
        ]
        if filtered_missing:
            payload["missing_nodes"] = filtered_missing
    if safe_error is not None:
        payload["stage_error"] = safe_error
    payload = colab_stage_pipeline.redact_event_log(payload)
    raw_bytes = (json.dumps(payload, indent=2, sort_keys=True) + "\\n").encode("utf-8")
    held_target = _try_persist_held_on_drive(run_dir, raw_bytes)
    if held_target is None:
        WORK.mkdir(parents=True, exist_ok=True)
        held_target = _atomic_write_bytes(WORK / "held-state.json", raw_bytes)
    HELD_STATE_PATH = held_target
    log_event(
        "execution",
        "held",
        reason=safe_reason,
        paused_stage_id=paused_stage_id,
        incomplete_stage=payload["incomplete_stage"],
        held_state_file=held_target.name,
    )


if phase != "execute":
    print("Batch mode off. Skipped prepared batch setup.")
else:
    run_dir = None
    first_required = REQUIRED_STAGE_IDS[0] if REQUIRED_STAGE_IDS else None
    try:
        drive_mount = Path(os.environ.get("COLAB_DRIVE_MOUNT", "/content/drive"))
        if not os.path.ismount(drive_mount):
            drive_mod = importlib.import_module("google.colab.drive")
            drive_mod.mount(str(drive_mount))
        drive_layout = colab_stage_pipeline.resolve_drive_layout(
            drive_mount,
            layout_hint=(drive_layout_hint or None),
        )
        run_dir = Path(drive_layout["ideogram_results"]) / run_name
        raw_source = Path(effective_source_path)
        if not raw_source.is_absolute():
            ideogram_root = Path(drive_layout["ideogram"]).resolve()
            candidate = (ideogram_root / raw_source).resolve()
            if not candidate.is_relative_to(ideogram_root):
                write_held_state(
                    "Source image path escapes Ideogram root",
                    run_dir,
                    incomplete_stage=first_required,
                    stage_error="invalid_source_path",
                )
                raise SystemExit(
                    "HOLD source_image_path must stay inside the Ideogram root"
                )
            raw_source = ideogram_root / raw_source
        colab_stage_pipeline.verify_immutable_source(raw_source, effective_source_sha)
        verified_source_path = raw_source

        worker_dir = os.environ.get("COLAB_WORKER_DIR", "/content/worker")
        vm_disk_target = "/content" if Path("/content").is_dir() else str(WORK)
        vm_free_gb = shutil.disk_usage(vm_disk_target).free / (1024**3)
        drive_free_gb = shutil.disk_usage(drive_layout["mount_root"]).free / (1024**3)
        if vm_free_gb < 12.0:
            write_held_state(
                "Insufficient VM free space for runtime setup",
                run_dir,
                incomplete_stage=first_required,
                stage_error="insufficient_vm_space",
            )
            raise SystemExit(f"HOLD Insufficient VM free space: {vm_free_gb:.1f} GB")
        configured_output_dir = (
            output_dir.strip() or os.environ.get("COMFY_OUTPUT_DIR", "").strip()
        )
        runtime_cfg = launch.config(
            inventory_sha256,
            extras_sha256,
            models_sha256,
            run_name,
            approved=approved,
            root=drive_layout["ideogram"],
            worker=worker_dir,
            results_id=results_id,
            output_dir=(configured_output_dir or None),
        )
        runtime_cfg["required_stages"] = [
            s for s in run_cfg["stages"] if not s["optional"]
        ]
        try:
            launch.stage(runtime_cfg, "env")
            launch.stage(runtime_cfg, "models")
            launch.start(runtime_cfg)
            live_object_info = launch.request("object_info")
        except Exception as exc:
            msg = str(exc)
            missing_match = re.search(r"Missing nodes\\s+\\[([^\\]]+)\\]", msg)
            if missing_match:
                parsed_missing = [
                    tok
                    for tok in re.findall(
                        r"[A-Za-z_][A-Za-z0-9_]*", missing_match.group(1)
                    )
                    if tok in KNOWN_REQUIRED_NODES
                ]
                write_held_state(
                    "ComfyUI server missing required nodes",
                    run_dir,
                    incomplete_stage=first_required,
                    missing_nodes=parsed_missing,
                    stage_error="server_missing_required_nodes",
                )
                raise SystemExit("HOLD ComfyUI server missing required nodes") from None
            raise

        sr_stages = [s for s in run_cfg["stages"] if s["tool"] == "super_resolution"]
        if sr_stages:
            sr_stage_id = sr_stages[0]["stage_id"]
            sr_avail = colab_stage_pipeline.check_optional_tool_availability(
                "super_resolution", live_object_info
            )
            if not sr_avail["available"]:
                write_held_state(
                    "Kandinsky required nodes missing from ComfyUI",
                    run_dir,
                    incomplete_stage=sr_stage_id,
                    missing_nodes=sr_avail["missing"],
                    stage_error="kandinsky_missing_required_nodes",
                )
                raise SystemExit("HOLD Kandinsky required nodes missing from ComfyUI")
            try:
                colab_stage_pipeline.resolve_kandinsky_aliases(
                    live_object_info, sr_model_name, sr_vae_name
                )
            except colab_stage_pipeline.StageValidationError:
                write_held_state(
                    "Kandinsky loader or VAE alias validation failed",
                    run_dir,
                    incomplete_stage=sr_stage_id,
                    stage_error="kandinsky_alias_validation_failed",
                )
                raise SystemExit(
                    "HOLD Kandinsky loader or VAE alias validation failed"
                ) from None

        log_event(
            "setup",
            "ok",
            layout=drive_layout["layout"],
            vm_free_gb=round(vm_free_gb, 2),
            drive_free_gb=round(drive_free_gb, 2),
        )
    except SystemExit as exc:
        if (
            isinstance(exc.code, str)
            and exc.code.startswith("HOLD ")
            and EXECUTION_STATE == "held"
            and HELD_STATE_PATH is not None
        ):
            raise
        write_held_state(
            "unexpected_system_exit",
            run_dir,
            incomplete_stage=first_required,
            stage_error="unexpected_system_exit",
        )
        raise SystemExit("HOLD unexpected_system_exit") from None
    except Exception as exc:
        if EXECUTION_STATE != "held" or HELD_STATE_PATH is None:
            write_held_state(
                f"Runtime setup halted ({type(exc).__name__})",
                run_dir,
                incomplete_stage=first_required,
                stage_error=type(exc).__name__,
            )
        raise SystemExit(f"HOLD Runtime setup halted ({type(exc).__name__})") from None
""",
    )

    md(
        "execute-run-md",
        """
## Execute phase: run approved stages on local ComfyUI

Each stage reads its verified input from the ComfyUI input folder and writes outputs to the configured ComfyUI output folder.
The loop records `held-state.json` and stops at unapproved review checkpoints unless `approval_policy == "preapproved"`.
""",
    )

    code(
        "execute-run",
        """
#@title Batch execution { display-mode: "form" }
def resolve_comfy_output_dir(cfg_runtime):
    return launch.resolve_output_dir(cfg_runtime)


def resolve_history_outputs(entry, output_root):
    out_root = Path(output_root).resolve()
    paths = []
    for node_out in (entry.get("outputs") or {}).values():
        for image in node_out.get("images", []):
            name = image.get("filename", "")
            if not name or Path(name).name != name:
                raise ValueError("Unexpected image filename in history")
            sub = image.get("subfolder") or ""
            if Path(sub).is_absolute() or ".." in Path(sub).parts:
                raise ValueError("Unexpected image subfolder in history")
            resolved = (out_root / sub / name).resolve()
            if (
                not resolved.is_relative_to(out_root)
                or resolved.is_symlink()
                or not resolved.is_file()
            ):
                raise ValueError(
                    f"Output file missing or outside output directory: {resolved}"
                )
            paths.append(resolved)
    return paths


def stage_comfy_input(src_path, expected_sha256, input_dir, label):
    src = Path(src_path)
    colab_stage_pipeline.verify_immutable_source(src, expected_sha256)
    target_dir = Path(input_dir)
    if target_dir.is_symlink():
        raise SystemExit(f"Refusing symlinked ComfyUI input directory: {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix or ".png"
    safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", label)
    staged_name = f"{run_name}_{safe_label}_{expected_sha256[:12]}{suffix}"
    dest = target_dir / staged_name
    if dest.is_symlink():
        raise SystemExit(f"Refusing symlinked ComfyUI input file: {dest}")
    if dest.exists():
        colab_stage_pipeline.verify_immutable_source(dest, expected_sha256)
    else:
        tmp = target_dir / f".{staged_name}.tmp"
        shutil.copyfile(src, tmp, follow_symlinks=False)
        os.replace(tmp, dest)
        colab_stage_pipeline.verify_immutable_source(dest, expected_sha256)
    staged_inputs.append(str(dest))
    return dest.name


if phase != "execute":
    print("Batch mode off. Skipped ComfyUI stage execution")
else:
    run_dir = None
    active_stage_id = REQUIRED_STAGE_IDS[0] if REQUIRED_STAGE_IDS else None
    try:
        run_dir = (
            Path(drive_layout["ideogram_results"]) / run_name
            if isinstance(drive_layout, dict) and drive_layout.get("ideogram_results")
            else None
        )
        if EXECUTION_STATE == "held":
            if HELD_STATE_PATH is None:
                write_held_state(
                    HELD_REASON or "Execution blocked after setup hold",
                    run_dir,
                    incomplete_stage=active_stage_id,
                    stage_error="setup_held",
                )
            raise SystemExit(f"HOLD execution blocked after setup hold: {HELD_REASON}")
        if (
            runtime_cfg is None
            or verified_source_path is None
            or live_object_info is None
        ):
            write_held_state(
                "Runtime setup state missing before stage execution",
                run_dir,
                incomplete_stage=active_stage_id,
                stage_error="setup_incomplete",
            )
            raise SystemExit("HOLD Runtime setup state missing before stage execution")
        comfy_input_dir = Path(runtime_cfg["worker"]) / "ComfyUI" / "input"
        comfy_output_dir = resolve_comfy_output_dir(runtime_cfg)
        colab_stage_pipeline.verify_immutable_source(
            verified_source_path, effective_source_sha
        )
        current_input = stage_comfy_input(
            verified_source_path, effective_source_sha, comfy_input_dir, "source"
        )
        current_sha = effective_source_sha
        for stage_rec in run_cfg["stages"]:
            active_stage_id = stage_rec["stage_id"]
            avail = colab_stage_pipeline.check_optional_tool_availability(
                stage_rec["tool"], live_object_info
            )
            if not avail["available"]:
                if stage_rec["optional"]:
                    log_event(
                        "stage_skip",
                        "optional_missing",
                        stage_id=stage_rec["stage_id"],
                        missing=avail["missing"],
                    )
                    continue
                reason = (
                    f"Required tool {stage_rec['tool']} missing nodes: {avail['missing']}"
                )
                write_held_state(
                    reason,
                    run_dir,
                    incomplete_stage=stage_rec["stage_id"],
                    missing_nodes=avail["missing"],
                )
                raise SystemExit(f"HOLD {reason}")
            if colab_stage_pipeline.can_resume_stage(
                stage_rec,
                expected_input_sha256=current_sha,
                expected_settings=stage_rec["settings"],
                verify_output_fn=colab_stage_pipeline.verify_immutable_source,
            ):
                resumed_path = Path(stage_rec["output_path"])
                resumed_sha = stage_rec["output_sha256"]
                approved_outputs.append(
                    {
                        "stage_id": stage_rec["stage_id"],
                        "path": str(resumed_path),
                        "sha256": resumed_sha,
                        "size": resumed_path.stat().st_size,
                    }
                )
                if not stage_rec.get("optional") and stage_rec.get("approved") is True:
                    COMPLETED_REQUIRED_STAGES.append(stage_rec["stage_id"])
                current_input = stage_comfy_input(
                    resumed_path, resumed_sha, comfy_input_dir, stage_rec["stage_id"]
                )
                current_sha = resumed_sha
                log_event("stage", "resumed", stage_id=stage_rec["stage_id"])
                continue
            if colab_stage_pipeline.requires_checkpoint_pause(
                run_cfg, stage_rec["stage_id"], headless=True
            ):
                write_held_state(
                    f"Review checkpoint paused before stage {stage_rec['stage_id']}",
                    run_dir,
                    paused_stage_id=stage_rec["stage_id"],
                    incomplete_stage=stage_rec["stage_id"],
                )
                print("HOLD paused for review at stage:", stage_rec["stage_id"])
                break
            prompt = colab_stage_pipeline.build_stage_prompt(
                stage_rec,
                current_input,
                object_info=live_object_info,
                gnm_verified=False,
            )
            entry = krea_edit.submit_and_wait(prompt)
            paths = resolve_history_outputs(entry, comfy_output_dir)
            if not paths:
                reason = f"No output images returned for {stage_rec['stage_id']}"
                write_held_state(
                    reason,
                    run_dir,
                    incomplete_stage=stage_rec["stage_id"],
                    stage_error="empty_stage_outputs",
                )
                raise SystemExit(f"HOLD {reason}")
            out_path = paths[0]
            out_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
            try:
                from PIL import Image

                with Image.open(out_path) as out_img:
                    out_dims = list(out_img.size)
            except Exception:
                out_dims = [1, 1]
            if approval_policy == "preapproved":
                colab_stage_pipeline.approve_stage(
                    run_cfg,
                    stage_rec["stage_id"],
                    output_path=str(out_path),
                    output_sha256=out_sha,
                    dimensions=out_dims,
                    input_sha256=current_sha,
                    runtime_revision=PINNED_KANDINSKY_NODE_REV,
                    verification_status="verified",
                )
            approved_outputs.append(
                {
                    "stage_id": stage_rec["stage_id"],
                    "path": str(out_path),
                    "sha256": out_sha,
                    "size": out_path.stat().st_size,
                    "dimensions": out_dims,
                }
            )
            if not stage_rec.get("optional") and stage_rec.get("approved") is True:
                COMPLETED_REQUIRED_STAGES.append(stage_rec["stage_id"])
            current_input = stage_comfy_input(
                out_path, out_sha, comfy_input_dir, stage_rec["stage_id"]
            )
            current_sha = out_sha
            log_event(
                "stage",
                "complete",
                stage_id=stage_rec["stage_id"],
                output_sha256=out_sha,
            )

        if EXECUTION_STATE not in ("held", "failed"):
            missing_required = [
                s["stage_id"]
                for s in run_cfg["stages"]
                if not s.get("optional")
                and (
                    s["stage_id"] not in COMPLETED_REQUIRED_STAGES
                    or s.get("approved") is not True
                    or s.get("status") != "approved"
                )
            ]
            if not COMPLETED_REQUIRED_STAGES or missing_required:
                write_held_state(
                    f"Required stages incomplete or unapproved: {missing_required}",
                    run_dir,
                    incomplete_stage=(missing_required[0] if missing_required else None),
                )
            else:
                EXECUTION_STATE = "completed"
                log_event(
                    "execution",
                    "completed",
                    completed_required=list(COMPLETED_REQUIRED_STAGES),
                )
    except SystemExit as exc:
        if (
            isinstance(exc.code, str)
            and exc.code.startswith("HOLD ")
            and EXECUTION_STATE == "held"
            and HELD_STATE_PATH is not None
        ):
            raise
        write_held_state(
            "unexpected_system_exit",
            run_dir,
            incomplete_stage=active_stage_id,
            stage_error="unexpected_system_exit",
        )
        raise SystemExit("HOLD unexpected_system_exit") from None
    except Exception as exc:
        if EXECUTION_STATE != "held" or HELD_STATE_PATH is None:
            write_held_state(
                f"Stage execution interrupted ({type(exc).__name__})",
                run_dir,
                incomplete_stage=active_stage_id,
                stage_error=type(exc).__name__,
            )
        raise SystemExit(
            f"HOLD Stage execution interrupted ({type(exc).__name__})"
        ) from None
""",
    )

    md(
        "execute-verify-md",
        """
## Execute phase: copy approved outputs and verify through the Drive API

Copy approved outputs and the JSON manifest to `Ideogram/Results/<run_name>` only when all required stages are completed and approved.
Keep source files and VM outputs intact if execution is held or Drive verification fails.
""",
    )

    code(
        "execute-verify",
        """
#@title Verify batch delivery { display-mode: "form" }
if phase != "execute":
    print("Batch mode off. Skipped Drive transfer and API verification")
else:
    incomplete_required = [
        s["stage_id"]
        for s in run_cfg["stages"]
        if not s.get("optional")
        and (
            s["stage_id"] not in COMPLETED_REQUIRED_STAGES
            or s.get("approved") is not True
            or s.get("status") != "approved"
        )
    ]
    if (
        EXECUTION_STATE != "completed"
        or not COMPLETED_REQUIRED_STAGES
        or incomplete_required
    ):
        run_dir = (
            Path(drive_layout["ideogram_results"]) / run_name
            if isinstance(drive_layout, dict) and drive_layout.get("ideogram_results")
            else None
        )
        if HELD_STATE_PATH is None:
            write_held_state(
                HELD_REASON
                or f"Completion blocked before required stages finished: {incomplete_required}",
                run_dir,
                incomplete_stage=(
                    incomplete_required[0] if incomplete_required else None
                ),
            )
        log_event(
            "drive_verify",
            "blocked",
            execution_state=EXECUTION_STATE,
            held_reason=HELD_REASON,
            incomplete_required=incomplete_required,
        )
        raise SystemExit(
            f"HOLD completion verification blocked "
            f"(state={EXECUTION_STATE}, incomplete={incomplete_required}, reason={HELD_REASON})"
        )
    run_dir = Path(drive_layout["ideogram_results"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    colab_persistence.guard(run_dir)
    for item in approved_outputs:
        krea_edit.copy_verified(Path(item["path"]), run_dir)
    manifest = colab_stage_pipeline.build_run_manifest(
        run_cfg,
        outputs=approved_outputs,
        node_revision=PINNED_KANDINSKY_NODE_REV,
    )
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\\n").encode(
        "utf-8"
    )
    manifest_path = run_dir / "run-manifest.json"
    tmp_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp_manifest.write_bytes(manifest_bytes)
    os.replace(tmp_manifest, manifest_path)
    if os.environ.get("COLAB_RELEASE_TAG"):
        from google.colab import auth
        auth.authenticate_user()
    colab_persistence.verify(run_dir, results_id)
    log_event("drive_verify", "verified", outputs=len(approved_outputs))
    print("PASS Drive API verification for", run_name)
""",
    )

    md(
        "changelog",
        """
## Changelog

### Unreleased

- Select the newest stable `release-v-*` version or enter an exact published tag. Preview uses the review branch only when you choose it.
- Check the open notebook and fetch all runtime files from one commit. Verify the hashes before importing any modules.
- Start ComfyUI on a fresh VM and use Downscale, Pad canvas or Kandinsky. Only Kandinsky needs a GPU and `HF_TOKEN` in this mode.

### Earlier changes

- [Storage update](https://github.com/kairin/000-222-my-comfyui-nodes/pull/171) moved the prepared batch defaults under `MyDrive/ComfyUI`.
- [Initial notebook](https://github.com/kairin/000-222-my-comfyui-nodes/pull/170) added ordered stages, approval checks and Kandinsky Super Resolution.

[Repository changelog](https://github.com/kairin/000-222-my-comfyui-nodes/blob/main/CHANGELOG.md)
""",
    )

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    # A failed check must also stop a later cell run by hand in the same kernel.
    for cell in cells:
        if cell.id in {
            "launch-session",
            "session-tools",
            "execute-setup",
            "execute-run",
            "execute-verify",
        }:
            # Keep Colab form assignments together at the top of the tool cell.
            header, body = cell.source.split(
                "\n\n" if cell.id == "session-tools" else "\n", 1
            )
            cell.source = (
                header + "\n"
                'if globals().get("VERIFIED_SESSION") != (phase, release_channel):\n'
                '    raise SystemExit("Run all cells to verify the notebook and runtime first.")\n'
                + body
            )
    for cell in cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    nbformat.validate(nb)
    return nb


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    default_out = (
        Path(__file__).resolve().parents[1]
        / "notebooks"
        / "consolidated_comfy_colab.ipynb"
    )
    out_path = Path(args[0]) if args else default_out
    nb = build_notebook()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(out_path))
    print("wrote", out_path, len(nb.cells), "cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
