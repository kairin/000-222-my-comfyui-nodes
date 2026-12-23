"""The model list: Hugging Face URLs for the pieces of Qwen-Image-2.1, downloaded with the LoRA downloader's rules.

One URL per line in a text file on Drive (plain URLs, like the LoRA list). A URL is one of:
  https://huggingface.co/OWNER/REPO                       the whole repo (the full pipeline)
  https://huggingface.co/OWNER/REPO/tree/main/FOLDER      one folder (for example text_encoder)
  https://huggingface.co/OWNER/REPO/blob/main/PATH        one file

Rules that follow the LoRA downloader:
  * The expected size and sha256 of every file come from Hugging Face (`hf models ls`); files come from `hf download`.
  * A ledger (verified.json) records files that were hash-checked once: sha256 + size. A file is skipped, with no
    download and no hashing, when it exists, its size matches, and Hugging Face still publishes the same size and sha256.
    The modified time is not used. A file is recorded only after it passed the hash check.
  * Each root (Drive, Colab disk) has its own ledger, so only files that persist can be skipped. A new Colab session
    starts with an empty disk, so Colab-disk files are downloaded again; Drive files are not.
  * A file that fails the check is deleted and downloaded once more.

Where a file goes: pipeline components named in DRIVE_COMPONENTS (default: vae) go to Drive, everything else goes to the
Colab disk, whatever its size. Later lines override earlier lines for a component. A folder or repo that provides a
component is used only if that folder has a .json config (a diffusers folder); anything else is kept but not used.
One exception: a single-file VAE (vae/*.safetensors, ComfyUI style) is converted once into a diffusers folder next to
it and offered in the app as an extra VAE choice, to compare with the original. The original stays the default.

Model variants: a line [name] in the same list starts a model variant (such as an 8-step checkpoint); the URLs after it
are the parts that differ from the standard model (read_sections). A variant never overrides the standard model. Its
files are downloaded and checked with the same rules, and assemble_variant() links them, plus the standard model's other
parts, into a second pipeline folder that the app offers as a model choice. Every download URL is in the list file.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import time

COMPONENTS = ("transformer", "text_encoder", "vae", "processor", "scheduler")  # folders of the pipeline the app loads
# Written to Drive when the list file is missing. The code names no model: every model and file is a URL in that file.
DEFAULT_LIST = """# Model list: one Hugging Face URL per line, # = comment. Every model URL of the Gradio notebook is in this file on your
# Drive; the notebook and the app name no model.
# The standard model: the first URL is the full pipeline (https://huggingface.co/OWNER/REPO). Later lines override a
# component (a folder URL such as https://huggingface.co/OWNER/REPO/tree/main/text_encoder).
# Files that are not a pipeline component are downloaded and kept, but the app does not use them.
# A single-file VAE (https://huggingface.co/OWNER/REPO/blob/main/vae/NAME.safetensors) is converted and offered as an
# extra VAE choice in the app; the original VAE stays the default.
# A model variant: a line [name], then only the parts that differ from the standard model (folder URLs such as
# .../tree/main/transformer, .../tree/main/vae, .../tree/main/scheduler, and the file .../blob/main/model_index.json).
# The app offers it as a model choice named [name]; its other parts come from the standard model. To turn a variant off,
# put a # before each of its lines (the [name] line and its URLs).
"""

# Model variants: a second pipeline next to the standard one, offered in the app as a model choice. A variant lists only
# the parts it changes; assemble_variant() takes every other part from the standard pipeline.
STANDARD_LABEL = "Standard model"   # the URLs before the first [name] line of the list

_URL = re.compile(r"https?://huggingface\.co/([^/]+/[^/?#]+)(?:/(?:blob|resolve|tree)/[^/]+/?(.*?))?/?(?:[?#].*)?$")


def parse(url: str) -> dict:
    m = _URL.match(url.strip())
    if not m:
        raise ValueError(f"not a Hugging Face URL: {url}")
    repo, path = m.group(1), (m.group(2) or "").strip("/")
    kind = "repo" if not path else ("file" if "." in path.rsplit("/", 1)[-1] else "folder")
    return dict(url=url.strip(), repo=repo, name=repo.split("/")[-1], path=path, kind=kind)


def read_list(text: str) -> list[dict]:
    lines = [re.split(r"\s+#", line.strip())[0].strip() for line in text.splitlines()]
    return [parse(u) for u in lines if u and not u.startswith("#")]


def read_sections(text: str) -> tuple[list[dict], dict[str, list[dict]]]:
    """The model list file: (the standard model's URLs, {variant name: its URLs}).

    The URLs before the first line [name] are the standard model. Each line [name] starts a model variant, and the URLs
    after it are the parts that differ from the standard model. A variant with no URL left (every line of it starts
    with #) is skipped."""
    standard: list[dict] = []
    variants: dict[str, list[dict]] = {}
    current = None
    for line in text.splitlines():
        u = re.split(r"\s+#", line.strip())[0].strip()
        if not u or u.startswith("#"):
            continue
        if u.startswith("[") and u.endswith("]"):
            current = u[1:-1].strip()
            if not current or current in variants or current == STANDARD_LABEL:
                raise ValueError(f"the model list has [{current}] twice, empty, or as the standard model's name")
            variants[current] = []
        elif current is None:
            standard.append(parse(u))
        else:
            variants[current].append(parse(u))
    return standard, {name: urls for name, urls in variants.items() if urls}


def component_of(path: str) -> str | None:
    first = path.split("/", 1)[0] if "/" in path else None
    return first if first in COMPONENTS else None


def select(target: dict, siblings: list[dict]) -> list[dict]:
    """The files a URL stands for. siblings: [{path, size, sha256}] as Hugging Face lists them."""
    if target["kind"] == "file":
        sel = [s for s in siblings if s["path"] == target["path"]]
    elif target["kind"] == "folder":
        sel = [s for s in siblings if s["path"].startswith(target["path"] + "/")]
    else:
        sel = list(siblings)
    if not sel:
        raise ValueError(f"nothing matches {target['url']}")
    return [dict(s) for s in sel]


def place(target: dict, files: list[dict], drive_root: str, local_root: str, drive_components=("vae",)) -> list[dict]:
    """Give every file its component, its root (Drive or Colab disk) and its local path."""
    out = []
    for f in files:
        comp = component_of(f["path"])
        root = drive_root if comp in drive_components else local_root
        out.append(dict(f, repo=target["repo"], name=target["name"], component=comp, root=root,
                        local_path=os.path.join(root, target["name"], f["path"]), key=f"{target['name']}/{f['path']}"))
    return out


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Ledger:
    """Files already checked against Hugging Face: sha256 + size. Same rules as the LoRA downloader's verified.json."""

    def __init__(self, path: str):
        self.path = path
        self.data: dict = {}
        if os.path.exists(path):
            with open(path) as fh:
                self.data = json.load(fh)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path + ".tmp", "w") as fh:
            json.dump(self.data, fh, indent=1)
        os.replace(self.path + ".tmp", self.path)

    def why(self, f: dict, force: bool = False) -> str | None:
        """None = the ledger vouches for this file. Otherwise the reason it needs work."""
        e, p = self.data.get(f["key"]), f["local_path"]
        if force:
            return "FORCE_REVERIFY"
        if not e:
            return "never verified (not in the ledger)"
        if not os.path.isfile(p):
            return "missing"
        if os.path.getsize(p) != f["size"]:
            return f"size on disk {os.path.getsize(p)} != {f['size']}"
        if e["size"] != f["size"] or e["sha256"] != f["sha256"]:
            return "changed on Hugging Face since it was verified"
        return None

    def record(self, f: dict) -> None:
        self.data[f["key"]] = dict(sha256=f["sha256"], size=f["size"])


def check(f: dict, ledger: Ledger, force: bool = False) -> tuple[str, str | None]:
    """(status, actual sha256). A status starting with 'ok' passed. A file that passes a hash check is recorded and saved."""
    p = f["local_path"]
    if ledger.why(f, force) is None:
        return "ok (ledger)", f["sha256"]
    if not os.path.isfile(p):
        return "MISSING", None
    if os.path.getsize(p) != f["size"]:
        return "WRONG SIZE", None
    if f["sha256"] is None:
        ledger.record(f)
        return "ok (small non-LFS file: size matches)", None
    actual = sha256_of(p)
    if actual != f["sha256"]:
        return "HASH MISMATCH", actual
    ledger.record(f)
    ledger.save()  # hashed files are saved at once, so a cancel keeps the progress
    return "ok", actual


def sync(files: list[dict], ledgers: dict[str, Ledger], download, force: bool = False, log=print) -> list[dict]:
    """Make every file present and verified. download(f) must put the file at f['local_path'] (and may raise).

    Returns one record per file: key, status, seconds. A file the ledger vouches for is neither downloaded nor hashed.
    """
    records = []
    for f in files:
        ledger, t0 = ledgers[f["root"]], time.time()
        reason = ledger.why(f, force)
        if reason is None:
            records.append(dict(key=f["key"], status="ok (ledger)", seconds=0))
            continue
        log(f"  {f['key']} ({f['size'] / 1e6:.1f} MB): {reason}")
        ledger.data.pop(f["key"], None)  # a file we are about to (re)download is always hashed afresh
        status = "download failed"
        for attempt in (1, 2):
            try:
                if not (os.path.isfile(f["local_path"]) and os.path.getsize(f["local_path"]) == f["size"]):
                    download(f)
                status, _ = check(f, ledger, force=True)
            except Exception as e:  # noqa: BLE001 - report and retry once
                status = f"download failed: {type(e).__name__}"
                log(f"     !! attempt {attempt}: {e}")
            if status.startswith("ok"):
                break
            # A COMPLETE download that failed its check is deleted and fetched once more. A download error deletes nothing
            # here: the files that finished stay (and stay in the ledger), so the next run fetches only the failed ones.
            if status in ("WRONG SIZE", "HASH MISMATCH") and os.path.isfile(f["local_path"]) and attempt == 1:
                os.remove(f["local_path"])
                log(f"     !! {status}; deleted this copy, downloading once more")
        ledger.save()
        records.append(dict(key=f["key"], status=status, seconds=round(time.time() - t0)))
    return records


# ---- the hf CLI (downloads and file lists) ------------------------------------------------------------------------
# The notebook runs the latest hf CLI through uv, never the huggingface_hub of Colab's own Python. It passes its own
# command (HF_CLI, resolved once per session); this is the fallback.
HF_CLI_DEFAULT = ("uvx", "--from", "huggingface_hub@latest", "hf")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _tail(text: str, n: int = 8) -> str:
    """The last n lines of the CLI's output, indented, with any Hugging Face token value replaced by ***."""
    lines = [ln.rstrip() for ln in text.replace("\r", "\n").splitlines() if ln.strip()][-n:]
    out = "\n".join("     | " + ln for ln in lines) or "     | (no output)"
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(name) or ""
        if len(value) >= 8:
            out = out.replace(value, "***")
    return out


def _stop(proc: subprocess.Popen) -> None:
    """Stop the CLI's whole process group: SIGINT first (hf stops at once and deletes its unfinished file), SIGKILL
    for anything still there after 20 s. The group, not only uvx: uvx starts hf as a child process, and a SIGKILL to
    uvx alone (what subprocess.run does on KeyboardInterrupt) leaves hf running and downloading on its own."""
    for sig, wait in ((signal.SIGINT, 20), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        end = time.time() + wait
        while time.time() < end:
            proc.poll()
            try:
                os.killpg(proc.pid, 0)  # is any process of the group left?
            except ProcessLookupError:
                return
            time.sleep(0.05)
    proc.poll()


def run_hf(args: list[str], hf_cli=None, what: str = "hf", on_wait=None, every: float = 30) -> str:
    """Run the hf CLI with `args` and return its stdout. Progress bars are off (HF_HUB_DISABLE_PROGRESS_BARS=1).

    The CLI reads the token from the HF_TOKEN environment variable (the notebook's step 4 sets it). Raises
    RuntimeError, which names `what` and shows the CLI's last lines, if the CLI cannot start or exits with an error.
    on_wait() is called every `every` seconds while the CLI runs. If this call is interrupted (the cell's stop
    button), the CLI's whole process group is stopped."""
    cmd = [*(hf_cli or HF_CLI_DEFAULT), *args]
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                                start_new_session=True)
    except OSError as e:
        raise RuntimeError(f"{what}: cannot start {cmd[0]!r} ({type(e).__name__}: {e})") from None
    try:
        while True:
            try:
                out, err = proc.communicate(timeout=every if on_wait else None)
                break
            except subprocess.TimeoutExpired:  # retrying communicate() loses no output
                on_wait()
    except BaseException:
        _stop(proc)
        raise
    if proc.returncode:
        raise RuntimeError(f"{what} failed (exit code {proc.returncode}). The last lines from hf:\n{_tail(out + chr(10) + err)}")
    return out


def hf_version(hf_cli=None) -> str:
    """The huggingface_hub version of the hf CLI (`hf version --format json`)."""
    out = run_hf(["version", "--format", "json"], hf_cli, "hf version")
    try:
        return str(json.loads(out)["version"])
    except (ValueError, KeyError, TypeError):
        raise RuntimeError(f"hf version: unexpected output {out.strip()[:200]!r}") from None


def parse_hf_ls(text: str) -> list[dict]:
    """[{path, size, sha256}] from the output of `hf models ls REPO --recursive --format json`.

    Folders (no size) are left out. For an LFS file, size and sha256 are the LFS ones; a small file kept in git has
    sha256 None (check() then checks its size only), the same as HfApi().model_info(files_metadata=True) gives."""
    try:
        items = json.loads(text) if text.strip() else []
    except ValueError:
        raise RuntimeError(f"hf models ls: the output is not JSON: {text.strip()[:200]!r}") from None
    if not isinstance(items, list) or not all(isinstance(i, dict) and isinstance(i.get("path"), str) for i in items):
        raise RuntimeError(f"hf models ls: unexpected JSON (a list of files with a path was expected): {text.strip()[:200]!r}")
    files = []
    for i in items:
        if "size" not in i:
            continue  # a folder
        lfs = i.get("lfs") or {}
        sha = lfs.get("sha256")
        if sha is not None and not _SHA256.fullmatch(str(sha)):
            raise RuntimeError(f"hf models ls: {i['path']} has an invalid sha256 {sha!r}")
        files.append({"path": i["path"], "size": int(lfs.get("size") or i["size"] or 0), "sha256": sha})
    return files


def hf_list(repo: str, hf_cli=None) -> list[dict]:
    """Every file in a Hugging Face model repo, with its size and sha256 (see parse_hf_ls), from the hf CLI."""
    return parse_hf_ls(run_hf(["models", "ls", repo, "--recursive", "--format", "json"], hf_cli, f"hf models ls {repo}"))


PROGRESS_EVERY = 30  # seconds between two progress lines of one file that is still downloading


def hf_download(f: dict, hf_cli=None, log=print, every: float = PROGRESS_EVERY) -> None:
    """Download one file from Hugging Face to f['local_path'] with the hf CLI:
    hf download REPO PATH --local-dir <root>/<repo name> --format agent

    Plain text for logs, no progress bars: a line every `every` seconds while the file downloads (the bytes in hf's
    temporary file so far; with Xet storage they reach the disk in large blocks, so this count can lag far behind)
    and one line when it is done.
    hf writes into a temporary file in <root>/<repo name>/.cache/huggingface/download/ and moves it into place only
    when it is complete, so a file at local_path is always a whole download. In huggingface_hub 1.33 and 2.8 that
    temporary file gets a new name for each attempt and is deleted when the download fails, so a failed file starts
    again from its beginning; finished files stay. Raises RuntimeError naming the file if hf fails.
    A file of the wrong size is deleted first: hf would keep it while its metadata in .cache still matches. (Not
    --force-download: with it, hf reports every failed lookup, even a missing file, as "Force download failed".)"""
    p, local_dir = f["local_path"], os.path.join(f["root"], f["name"])
    if os.path.isfile(p) and os.path.getsize(p) != f["size"]:
        os.remove(p)
    # hf names the temporary file <hash>.<etag>.<random>.incomplete; for an LFS file the etag is its sha256
    pattern = os.path.join(glob.escape(os.path.join(local_dir, ".cache", "huggingface", "download", os.path.dirname(f["path"]))),
                           f"*.{f['sha256']}.*.incomplete" if f.get("sha256") else "*.incomplete")
    t0 = time.time()

    def progress() -> None:
        s = time.time() - t0
        try:
            got = os.path.getsize(max(glob.glob(pattern), key=os.path.getmtime))
        except (OSError, ValueError):  # no temporary file (yet), or it just moved into place
            got = 0
        if got:
            log(f"     ... {got / 1e6:,.1f} of {f['size'] / 1e6:,.1f} MB on disk after {s:,.0f} s")
        else:
            log(f"     ... still downloading after {s:,.0f} s")

    run_hf(["download", f["repo"], f["path"], "--local-dir", local_dir, "--format", "agent"],
           hf_cli, f"hf download {f['repo']} {f['path']}", on_wait=progress, every=every)
    s = max(time.time() - t0, 0.001)
    log(f"     done: {f['size'] / 1e6:,.1f} MB in {s:,.0f} s ({f['size'] / 1e6 / s:,.1f} MB/s)")


def clean_cache(files: list[dict]) -> list[str]:
    """Remove hf's download metadata (<repo folder>/.cache: metadata, locks, temporary files left by a killed download)
    inside each repo folder we wrote to, never the model files. Returns what was removed."""
    removed = []
    for d in sorted({os.path.join(f["root"], f["name"], ".cache") for f in files}):
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d)
    return removed


def space_needed(files: list[dict], ledgers: dict[str, Ledger], force: bool = False) -> dict[str, int]:
    """Bytes still to download per root (files the ledger vouches for need nothing)."""
    need: dict[str, int] = {}
    for f in files:
        if ledgers[f["root"]].why(f, force) is not None:
            have = os.path.getsize(f["local_path"]) if os.path.isfile(f["local_path"]) else 0
            need[f["root"]] = need.get(f["root"], 0) + max(f["size"] - have, 0)
    return need


def is_single_file_vae(target: dict, f: dict) -> bool:
    """A listed file URL under vae/ that is one .safetensors file (ComfyUI style), not a diffusers vae folder."""
    return target["kind"] == "file" and f["component"] == "vae" and f["path"].endswith(".safetensors")


def uv_python(python_cmd: list[str]) -> list[str]:
    """A copy of `python_cmd`, the command prefix that starts Python through uv (AGENTS.md: no unwrapped python).

    The notebook passes UV_APP from its step 6, for example
    ['uvx', '--torch-backend', 'auto', '--python', '/usr/bin/python3', '--with-requirements', REQS, 'python']: Python in
    the app's isolated uv environment, which has diffusers. No venv and no other interpreter is used."""
    cmd = list(python_cmd)
    if not cmd or os.path.basename(cmd[0]) not in ("uv", "uvx"):
        raise ValueError(f"the Python command must start with uv or uvx (no unwrapped python), not {cmd!r}")
    return cmd


def uv_convert(python_cmd: list[str], script: str):
    """convert(src, config, out) -> (returncode, output): runs the converter (tools/convert_comfy_vae.py) with
    `python_cmd` (see uv_python), in the app's uv environment. Colab's own Python is not used."""
    cmd = uv_python(python_cmd)

    def convert(src: str, config: str, out: str) -> tuple[int, str]:
        r = subprocess.run([*cmd, script, "--input", src, "--config", config, "--output", out],
                           capture_output=True, text=True, check=False)
        return r.returncode, (r.stdout + r.stderr).strip()

    return convert


def uv_strict_check(python_cmd: list[str]):
    """check(folder) -> {missing_keys: n, unexpected_keys: n, mismatched_keys: n, error_msgs: n}, from a strict load
    of the folder into AutoencoderKLQwenImage21, run with `python_cmd` (see uv_python) in the app's uv environment."""
    cmd = uv_python(python_cmd)
    code = (
        "import json, sys; from diffusers import AutoencoderKLQwenImage21 as M; "
        "_, i = M.from_pretrained(sys.argv[1], output_loading_info=True, low_cpu_mem_usage=True); "
        "print('STRICT ' + json.dumps({k: len(v) for k, v in i.items()}))"
    )

    def check(folder: str) -> dict:
        r = subprocess.run([*cmd, "-c", code, folder], capture_output=True, text=True, check=False)
        line = next((x for x in r.stdout.splitlines() if x.startswith("STRICT ")), None)
        if r.returncode != 0 or line is None:
            raise ValueError(f"the strict load check could not run: {(r.stdout + r.stderr).strip()[-300:]}")
        return json.loads(line[len("STRICT "):])

    return check


def _vae_jobs(placed: list[tuple[dict, list[dict]]], base_vae_config: str, converter_sha256: str) -> list[tuple]:
    """[(label, file, folder, wanted record, reusable)] for each listed single-file VAE.

    The record names everything the converted folder depends on: the input (key, sha256, size; sync() verified it against
    Hugging Face), the converter (sha256 of the script) and the base VAE config it copies (sha256). A folder is reusable
    only if its converted.json still matches and its weights still have the recorded size."""
    config_sha256 = sha256_of(base_vae_config) if os.path.isfile(base_vae_config) else ""
    jobs = []
    for target, files in placed:
        for f in files:
            if not is_single_file_vae(target, f):
                continue
            stem = os.path.splitext(os.path.basename(f["path"]))[0]
            out = os.path.join(f["local_path"][: -len(f["path"])], "vae_diffusers", stem)
            want = {"input": f["key"], "input_sha256": f["sha256"], "input_size": f["size"],
                    "converter_sha256": converter_sha256, "config_sha256": config_sha256}
            try:
                with open(os.path.join(out, "converted.json")) as fh:
                    stamp = json.load(fh)
            except (OSError, ValueError):
                stamp = {}
            weights = os.path.join(out, "diffusion_pytorch_model.safetensors")
            reusable = ({k: stamp.get(k) for k in want} == want and os.path.isfile(weights)
                        and os.path.getsize(weights) == stamp.get("output_size"))
            jobs.append((f"{stem} ({target['name']})", f, out, want, reusable))
    return jobs


def vae_conversions_needed(placed: list[tuple[dict, list[dict]]], base_vae_config: str,
                           converter_sha256: str = "") -> list[str]:
    """Keys of the listed single-file VAEs that convert_single_file_vaes would convert (and so write about 0.7 GB each).
    Empty when every one is reused: then nothing is written."""
    return [f["key"] for _, f, _, _, reusable in _vae_jobs(placed, base_vae_config, converter_sha256) if not reusable]


def convert_single_file_vaes(placed: list[tuple[dict, list[dict]]], base_vae_config: str, convert, check,
                             log=print, converter_sha256: str = "") -> dict[str, str]:
    """Make a diffusers VAE folder for each listed single-file VAE and return {label: folder}.

    These are EXTRA choices for the app (to compare with the original VAE). assemble() and the default VAE do not change.
    The folder is <root>/<repo name>/vae_diffusers/<file stem>/ (on Drive for the default DRIVE_COMPONENTS), with
    config.json, diffusion_pytorch_model.safetensors and converted.json (see _vae_jobs for what it records). A folder
    whose record still matches is reused: nothing is converted or hashed again (the same trust rule as the ledger).
    A new conversion is written to <folder>.tmp and replaces the old folder only after a strict load (0 missing,
    0 unexpected, 0 mismatched keys). Whatever fails (the converter, the check, or the check itself raising), the .tmp
    folder is removed and the old folder is left as it was. convert and check: see uv_convert and uv_strict_check.
    """
    found: dict[str, str] = {}
    for label, f, out, want, reusable in _vae_jobs(placed, base_vae_config, converter_sha256):
        if reusable:
            log(f"  VAE {label}: converted before, reused")
        else:
            log(f"  VAE {label}: converting ...")
            tmp = out + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            try:
                code, text = convert(f["local_path"], base_vae_config, tmp)
                if code != 0:
                    raise ValueError(f"cannot convert {f['key']}: {text[-300:]}")
                info = check(tmp)
                if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
                    raise ValueError(f"the converted {f['key']} does not load strictly: {info}")
                shutil.rmtree(out, ignore_errors=True)  # the old folder goes only now, after the new one passed
                os.replace(tmp, out)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)  # nothing half-made stays on Drive
            weights = os.path.join(out, "diffusion_pytorch_model.safetensors")
            want.update(output_size=os.path.getsize(weights), strict_load=info)
            with open(os.path.join(out, "converted.json"), "w") as fh:
                json.dump(want, fh, indent=1)
            log(f"  VAE {label}: converted, strict load OK")
        found[label] = out
    return found


def assemble(pipeline_dir: str, targets: list[tuple[dict, list[dict]]]) -> dict[str, str]:
    """Build the folder the app loads, from symlinks. targets: [(target, placed files)] in list order.

    A whole repo or a folder URL provides a component if that folder holds a .json config; later lines win.
    model_index.json comes from the first repo that has one. Returns {component: source folder}.
    """
    chosen: dict[str, str] = {}
    index = None
    for target, files in targets:
        if target["kind"] == "file":
            continue  # a single file is kept but never a whole component
        by_comp: dict[str, list[dict]] = {}
        for f in files:
            if f["component"]:
                by_comp.setdefault(f["component"], []).append(f)
            elif f["path"] == "model_index.json" and index is None:
                index = f["local_path"]
        for comp, fs in by_comp.items():
            if any(f["path"].endswith(".json") for f in fs):
                repo_dir = fs[0]["local_path"][: -len(fs[0]["path"])]  # <root>/<repo name>/
                chosen[comp] = os.path.join(repo_dir, comp)
    if index is None:
        raise ValueError("no model_index.json in the list: its first URL must be the full pipeline (https://huggingface.co/OWNER/REPO)")
    missing = [c for c in COMPONENTS if c not in chosen]
    if missing:
        raise ValueError(f"the list does not provide: {', '.join(missing)}")
    _link_folder(pipeline_dir, index, chosen)
    return chosen


def _link_folder(pipeline_dir: str, index: str, chosen: dict[str, str]) -> None:
    shutil.rmtree(pipeline_dir, ignore_errors=True)
    os.makedirs(pipeline_dir)
    os.symlink(index, os.path.join(pipeline_dir, "model_index.json"))
    for comp, src in chosen.items():
        os.symlink(src, os.path.join(pipeline_dir, comp))


def _target_of(link: str) -> str:
    to = os.readlink(link)
    return to if os.path.isabs(to) else os.path.join(os.path.dirname(link), to)


def variant_dir(local_root: str, label: str) -> str:
    """The folder of a variant's pipeline, next to <local_root>/pipeline: [Fast (8 steps)] -> <local_root>/pipeline-fast."""
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower().split("(")[0]).strip("-") or "variant"
    return os.path.join(local_root, f"pipeline-{slug}")


def assemble_variant(pipeline_dir: str, standard_dir: str, targets: list[tuple[dict, list[dict]]]) -> dict[str, str]:
    """Build the folder of a model variant ([name] in the list) from symlinks, next to the standard one.

    standard_dir is the folder assemble() made. A component comes from the variant when the variant's URLs provide it as
    a folder with a .json config (a whole folder URL); every other component comes from the standard pipeline (for example
    the text encoder). model_index.json comes from the variant when it is listed (it may hold a saved sigma schedule),
    else from the standard pipeline. Both must name the same pipeline class. Returns {component: source folder} with
    the key "model_index.json" for the index file.
    """
    chosen = {c: _target_of(os.path.join(standard_dir, c)) for c in COMPONENTS}
    standard_index = index = _target_of(os.path.join(standard_dir, "model_index.json"))
    for target, files in targets:
        by_comp: dict[str, list[dict]] = {}
        for f in files:
            if f["component"]:
                by_comp.setdefault(f["component"], []).append(f)
            elif f["path"] == "model_index.json":
                index = f["local_path"]
        for comp, fs in by_comp.items():
            if target["kind"] != "file" and any(f["path"].endswith(".json") for f in fs):
                chosen[comp] = os.path.join(fs[0]["local_path"][: -len(fs[0]["path"])], comp)
    with open(standard_index) as a, open(index) as b:
        want, got = json.load(a).get("_class_name"), json.load(b).get("_class_name")
    if want != got:
        raise ValueError(f"the variant is a {got}, not a {want} like the standard model: {index}")
    _link_folder(pipeline_dir, index, chosen)
    return {**chosen, "model_index.json": index}
