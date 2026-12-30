"""Open the Qwen Gradio app on THIS computer only: a Colab GPU runtime made by the colab CLI, plus an SSH tunnel.

Run it on your own computer (not in Colab), from the repository root:

    uv run --no-project python -I qwen-image-gradio/tools/colab_ssh_launch.py --dry-run     # show the plan, run nothing
    uv run --no-project python -I qwen-image-gradio/tools/colab_ssh_launch.py               # do it
    uv run --no-project python -I qwen-image-gradio/tools/colab_ssh_launch.py --reconnect   # tunnel again, same runtime
    uv run --no-project python -I qwen-image-gradio/tools/colab_ssh_launch.py --stop        # stop the runtime

What a normal run does, in this order:
 1. Checks that `colab` (google-colab-cli) and `ssh` are installed and prints their versions. Checks the SSH key. Picks
    the port on this computer: 7860, or a free one if 7860 is in use.
 2. Downloads the released Gradio notebook from GitHub (the file that LATEST_GRADIO_NOTEBOOK.txt names) and checks that
    the notebook it will run has the same version (the hash of scripts/notebook_version.py). Nothing is started on
    Colab before these checks pass.
 3. `colab sessions` and `colab usage` (what runs and bills now), then `colab new` makes the GPU runtime. The launcher
    names it (qwen-DATE-TIME) and records the name in ~/.local/state/qwen-colab-ssh/last-session.json, so --reconnect
    and --stop find it without a name. (--session NAME of a runtime that the colab CLI already lists: that one is used.)
 4. `colab drivemount`: you approve Google Drive access at this terminal.
 5. `colab upload` puts that exact notebook file on the runtime. A small launcher cell, run with `colab exec --env`,
    sets QWEN_NOTEBOOK_FILE (step 0 checks that file against GitHub), QWEN_ACCESS=ssh and QWEN_LOCAL_PORT in the
    kernel's environment. Then the notebook's code cells run one by one with `colab exec` (steps 0 to 8), then step 9:
    the app listens on 127.0.0.1 inside the Colab machine and keeps running. The launcher reads the app's real port
    from its log line "Running on local URL".
 6. Checks over SSH that the app answers, checks with `colab sessions` that the runtime is still listed, then opens
    `ssh -N -L 127.0.0.1:LOCAL:127.0.0.1:REMOTE` through `colab ssh --proxy-mode -s NAME`. The app is then at
    http://localhost:LOCAL, on this computer only. A tunnel that drops while the runtime is still listed is opened again.
 7. On EVERY exit (Ctrl+C, an error in any step, the time limit, the tunnel or the runtime ending): `colab stop`, then
    `colab sessions` (the runtime must not be listed) and `colab usage` ('Active assignments' must not count it).

`colab sessions` (what the Colab server says) is the truth. The recorded name is only a hint: the server can release a
runtime on its own. `colab ssh --proxy-mode -s NAME` MAKES a new runtime when NAME is unknown, so the launcher starts
ssh only right after `colab sessions` lists NAME.

Standard library only. How to use it, costs and limits: qwen-image-gradio/docs/ssh-access.md.
Exit codes: 0 = planned end (--max-hours) or --stop done, 1 = an error, or the app, the tunnel or the runtime ended,
2 = a check failed before anything was started or changed, 130 = Ctrl+C, 3 = the launcher could NOT confirm that the
runtime is stopped (it may still bill).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

GITHUB_REPO = "kairin/000-222-my-comfyui-nodes"
POINTER = "LATEST_GRADIO_NOTEBOOK.txt"
REMOTE_PORT = 7860  # PORT in notebook step 9; the real port is read from the app's log
DEFAULT_LOCAL_PORT = 7860  # tried first on this computer; if it is in use, a free port is picked
REMOTE_DIR = "/content"  # where the notebook file is uploaded on the runtime
READY_MARKER = "APP READY (ssh access)"  # step 9 prints this (ACCESS = 'ssh') once the app answers
GPUS = ("T4", "L4", "G4", "H100", "A100")  # `colab new --gpu` choices (colab CLI 0.8.1)
SSH_HOST = "root@colab-runtime"  # user root, any host name: the ProxyCommand decides where it goes (official form)
DEFAULT_KEYS = ("id_ed25519.pub", "id_ecdsa.pub")  # the keys `colab ssh` sends by default (it refuses RSA keys)
STEP7, STEP9 = "#@title 7)", "#@title 9)"
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
REF_RE = re.compile(r"preview|release-v-(?:\*|[0-9]+\.[0-9]+\.[0-9]+)")
NOTEBOOK_RE = re.compile(r"qwen-image-gradio_[A-Za-z0-9._-]+\.ipynb")
# `colab sessions` (colab CLI 0.8.1, commands/session.py _format_session_line):
#   [name] endpoint | Hardware: X | Shape: Y | Variant: Z[ | Status: W]     name "?" = no local record (not controllable)
SESSION_LINE_RE = re.compile(r"^\[(?P<name>[^\]]*)\] (?P<endpoint>\S+) \| Hardware: (?P<hardware>[^|]*?)\s*(?:\|.*)?$")
ASSIGNMENTS_RE = re.compile(r"^Active assignments:\s*(\d+)\s*$", re.MULTILINE)  # `colab usage` (consumption.py)
LOCAL_URL_RE = re.compile(r"Running on local URL:\s*https?://([^\s/:]+):(\d+)")  # Gradio's own log line
READY_PORT_RE = re.compile(re.escape(READY_MARKER) + r".*? answers on ([^\s:]+):(\d+)")  # step 9's ssh line
PROBE_TRIES, PROBE_PAUSE = 6, 10.0  # app check over SSH: tries, seconds between tries
TUNNEL_WAIT = 60.0  # seconds for the local end of the tunnel to open
TUNNEL_REOPENS = 3  # a tunnel that closes while the runtime is still listed is opened again, at most this often
LAUNCHER_CELL_TIMEOUT = 120  # idle limit for the launcher's own small cells

DRIVE_MOUNTED = """\
# Added by tools/colab_ssh_launch.py (not a notebook cell): is Google Drive mounted?
import os
if not os.path.isdir('/content/drive/MyDrive'):
    raise SystemExit('STOP: Google Drive is not mounted at /content/drive (colab drivemount did not finish). The notebook needs Drive.')
print('Drive is mounted: /content/drive/MyDrive')
"""

# Run with `colab exec --env QWEN_NOTEBOOK_FILE=... --env QWEN_ACCESS=ssh --env QWEN_LOCAL_PORT=...`: the --env values go
# into the kernel's os.environ, which keeps them for every later cell (same kernel).
RUN_SETTINGS = """\
# Added by tools/colab_ssh_launch.py (not a notebook cell): the settings of this run, in the kernel's environment.
# colab exec --env set them just before this cell; they stay for the later cells (steps 0 to 9 run in the same kernel).
import hashlib, os
for key in ('QWEN_NOTEBOOK_FILE', 'QWEN_ACCESS', 'QWEN_LOCAL_PORT'):
    print(f'{{key}}={{os.environ.get(key)}}')
path = os.environ.get('QWEN_NOTEBOOK_FILE', '')
if not os.path.isfile(path):
    raise SystemExit(f'STOP: the uploaded notebook {{path!r}} is not on the runtime.')
got = hashlib.sha256(open(path, 'rb').read()).hexdigest()
if got != '{sha256}':
    raise SystemExit(f'STOP: the uploaded notebook {{path}} is not the file that the launcher checked (sha256 {{got[:12]}}).')
print('the uploaded notebook is the checked file (sha256 {sha256_short})')
"""

# Run after step 7, so step 8 uses it. Step 7 defines CHECK_DRIVE_SPACE and drive_space() (PR #156).
DRIVE_SPACE_CHECK = {
    "stop": """\
# Added by tools/colab_ssh_launch.py after step 7 (not a notebook cell): --drive-space-check stop (the default).
# Step 8 reads your Drive free space through google.colab.auth, which signs in through the browser page. A runtime made
# by the colab CLI has no browser page, so that sign-in cannot finish. So step 8 stops instead, if it must write to Drive.
def drive_space():
    raise SystemExit('STOP (SSH launcher): this run must write to your Drive, but on a runtime made by the colab CLI '
                     'the launcher cannot read your Drive free space (the sign-in needs the browser page). Nothing '
                     'more was written to Drive. Either run the notebook once in the browser (it checks the space and '
                     'puts these files on Drive, so later SSH runs write nothing there), or run the launcher again '
                     'with --drive-space-check off (then there is no free-space check).')
print('SSH launcher: your Drive free space cannot be read on this runtime. If step 8 must write to Drive, it stops and says why.')
""",
    "off": """\
# Added by tools/colab_ssh_launch.py after step 7 (not a notebook cell): --drive-space-check off.
CHECK_DRIVE_SPACE = False
print('WARNING (SSH launcher): CHECK_DRIVE_SPACE = False. Step 8 does NOT check your Drive free space '
      '(MIN_FREE_GB is not enforced) before it writes the VAE files to MyDrive/ComfyUI/colab-data/models/.')
""",
}

STEP_HINTS = {
    "0": "Step 0 checks that the notebook is the GitHub version. There is no browser page on this runtime, so it "
    "checks the uploaded copy that QWEN_NOTEBOOK_FILE names.",
    "2": "colab drivemount already mounted Drive, so step 2 only checks it.",
    "4": "Colab secrets (HF_TOKEN) cannot be read on a runtime made by the colab CLI. Step 4 waits about 10 s, then "
    "uses anonymous downloads (the model and the LoRAs are public).",
    "8": "Step 8 downloads the models to the Colab disk (about 10 minutes in the 2026-12-20 test). It can be quiet for minutes.",
}


class PreflightError(Exception):
    """A check failed before anything was started or changed on Colab."""


class StepFailed(Exception):
    """A step failed after the runtime was requested."""


class Signalled(BaseException):
    """SIGTERM or SIGHUP: stop like Ctrl+C."""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


@dataclass
class Cell:
    label: str
    path: Path
    source: str
    hint: str = ""
    step: str = ""  # the notebook step number ('' for a launcher cell)


@dataclass
class Plan:
    drive_mounted: Cell
    cells: list[Cell]  # steps 0 to 8, plus the drive-space cell after step 7
    step9: Cell


def cell_source(cell: dict) -> str:
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def repo_script(name):
    """Load a checked-in helper under the launcher's isolated Python interpreter."""
    path = repo_root() / "scripts" / f"{name}.py"
    if not path.is_file():
        raise PreflightError(f"{path} is missing: run the launcher from a checkout of the repository")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def notebook_version(nb: dict) -> str:
    """Use the same hash as step 0 and the version cell."""
    return repo_script("notebook_version").notebook_version(nb)


def step_label(source: str) -> tuple[str, str]:
    """('3', '3) Check the LoRAs on Drive') from a '#@title 3) ... { display-mode: "form" }' first line."""
    first = source.splitlines()[0] if source else ""
    m = re.match(r"#\s*@title\s+((\d+)\)[^{]*)", first)
    if not m:
        return "", (first[:60] or "(cell without a title)")
    return m.group(2), m.group(1).strip()


def set_github_ref(src: str, ref: str, label: str) -> str:
    """Step 0's GITHUB_REF line (ignored by the version hash) names the GitHub ref that step 0 and step 5 use."""
    lines = src.split("\n")
    hits = [i for i, line in enumerate(lines) if line.startswith("GITHUB_REF = 'release-v-*'")]
    if len(hits) != 1:
        raise PreflightError(f"cannot pin GITHUB_REF in {label}: {len(hits)} release settings")
    lines[hits[0]] = "GITHUB_REF = " + repr(ref)
    return "\n".join(lines)


def make_plan(nb: dict, cells_dir: Path, ref: str, drive_space_check: str) -> Plan:
    """The cells to run, in notebook order: every code cell up to step 9 (later cells never run: step 9 does not end)."""
    cells: list[Cell] = []
    step9 = None
    seen_step7 = False
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        src = cell_source(c)
        num, label = step_label(src)
        if ref != "release-v-*" and any(line.startswith("GITHUB_REF =") for line in src.split("\n")):
            src = set_github_ref(src, ref, label)
        cell = Cell(f"step {label}", cells_dir / f"{len(cells) + 2:02d}-step-{num or 'x'}.py", src,
                    STEP_HINTS.get(num, ""), num)
        if src.startswith(STEP9):
            step9 = cell
            break
        cells.append(cell)
        if src.startswith(STEP7):
            seen_step7 = True
            if "def drive_space" not in src or "CHECK_DRIVE_SPACE" not in src:
                raise PreflightError("step 7 has no drive_space() / CHECK_DRIVE_SPACE: this launcher does not fit this notebook")
            cells.append(Cell(f"launcher: Drive free-space check = {drive_space_check}",
                              cells_dir / f"{len(cells) + 2:02d}-launcher-drive-space.py",
                              DRIVE_SPACE_CHECK[drive_space_check]))
    if step9 is None:
        raise PreflightError("the notebook has no step 9 (#@title 9) cell)")
    if "QWEN_ACCESS" not in step9.source or READY_MARKER not in step9.source:
        raise PreflightError("step 9 of this notebook has no SSH access mode (it does not read QWEN_ACCESS). "
                             "Use a notebook released with qwen-image-gradio/tools/colab_ssh_launch.py (see --ref).")
    if not seen_step7:
        raise PreflightError("the notebook has no step 7 (#@title 7) cell)")
    drive = Cell("launcher: check that Drive is mounted", cells_dir / "00-launcher-drive-mounted.py", DRIVE_MOUNTED)
    return Plan(drive, cells, step9)


def run_settings_cell(cells_dir: Path, sha256: str) -> Cell:
    return Cell("launcher: settings of this run (QWEN_NOTEBOOK_FILE, QWEN_ACCESS, QWEN_LOCAL_PORT)",
                cells_dir / "01-launcher-settings.py", RUN_SETTINGS.format(sha256=sha256, sha256_short=sha256[:12]))


def parse_sessions(out: str) -> list[dict]:
    """The runtimes in `colab sessions` output: name ('?' = not controllable by the CLI), endpoint, hardware."""
    found = []
    for line in out.splitlines():
        m = SESSION_LINE_RE.match(line.strip())
        if m:
            found.append({"name": m["name"], "endpoint": m["endpoint"], "hardware": m["hardware"].strip(),
                          "line": line.strip()})
    return found


def parse_assignments(out: str) -> int | None:
    """'Active assignments: N' from `colab usage` output (None when it is not there)."""
    m = ASSIGNMENTS_RE.search(out)
    return int(m.group(1)) if m else None


def port_free(port: int) -> bool:
    """Can a listener open on 127.0.0.1:port? SO_REUSEADDR as ssh's own -L listener: old closed connections
    (TIME_WAIT) do not count, a program that listens there does."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def free_local_port() -> int:
    """A port that is free on 127.0.0.1 now (the system picks it)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def choose_local_port(explicit: int | None) -> tuple[int, str]:
    """(port, note). --local-port P must be free. Without it: DEFAULT_LOCAL_PORT, or a free port if that is in use."""
    if explicit is not None:
        if not port_free(explicit):
            raise PreflightError(f"port {explicit} on this computer (--local-port) is in use. Stop the program that "
                                 "uses it, or leave out --local-port (then a free port is picked).")
        return explicit, ""
    if port_free(DEFAULT_LOCAL_PORT):
        return DEFAULT_LOCAL_PORT, ""
    port = free_local_port()
    return port, f"Port {DEFAULT_LOCAL_PORT} on this computer is in use, so the tunnel uses port {port} instead."


def default_session_name() -> str:
    return "qwen-" + time.strftime("%Y%m%d-%H%M%S")


def state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(Path.home(), ".local", "state")
    return Path(base) / "qwen-colab-ssh"


def state_path() -> Path:
    """The launcher's record of its last runtime: a hint for --reconnect and --stop; `colab sessions` decides."""
    return state_dir() / "last-session.json"


def read_state() -> dict:
    try:
        data = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and isinstance(data.get("session"), str) else {}


def default_run_dir(name: str) -> Path:
    return state_dir() / "runs" / name


def end_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(10)


class Launcher:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.name = args.session or ""  # a new run names it in main_steps; --reconnect/--stop pick it from `colab sessions`
        self.colab_bin = shutil.which("colab") or "colab"
        self.ssh_bin = shutil.which("ssh") or "ssh"
        self.env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.lock = threading.Lock()
        self.log = None
        self.notebook_file: Path | None = None  # the checked notebook, saved locally under its released name
        self.runtime_requested = False  # True from `colab new` (or from picking an existing runtime) on: stop it at the end
        self.adopted = False  # --session NAME named a runtime that already existed: no `colab new`
        self.recorded = False  # this run wrote the state file for self.name
        self.endpoint = ""
        self.local_port = args.local_port or DEFAULT_LOCAL_PORT
        self.remote_port = REMOTE_PORT
        self.t_start = 0.0
        self.app: subprocess.Popen | None = None
        self.tunnel: subprocess.Popen | None = None
        self.released: bool | None = None

    @property
    def run_dir(self) -> Path:
        return Path(self.args.run_dir).expanduser() if self.args.run_dir else default_run_dir(self.name or "unnamed")

    @property
    def cells_dir(self) -> Path:
        return self.run_dir / "cells"

    @property
    def log_path(self) -> Path:
        return self.run_dir / "launcher.log"

    # ----- output -------------------------------------------------------------------------------------------------
    def emit(self, data: bytes) -> None:
        with self.lock:
            try:
                sys.stdout.flush()
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
            except (OSError, ValueError):  # the terminal is gone (SIGHUP): keep going, the log still gets it
                pass
            if self.log:
                try:
                    self.log.write(data)
                    self.log.flush()
                except (OSError, ValueError):
                    pass

    def say(self, msg: str) -> None:
        self.emit("".join(f"[launcher] {line}\n" for line in msg.split("\n")).encode())

    def pump(self, stream, on_line=None, collect: list | None = None) -> None:
        """Copy a child's output to the terminal and the log as it comes; call on_line for each complete line."""
        pending = b""
        fd = stream.fileno()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            self.emit(chunk)
            if collect is not None:
                collect.append(chunk)
            if on_line:
                pending += chunk
                *done, pending = pending.split(b"\n")
                for line in done:
                    on_line(line.decode("utf-8", "replace"))
        if on_line and pending:
            on_line(pending.decode("utf-8", "replace"))

    def open_log(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = open(self.log_path, "ab")  # noqa: SIM115 -- closed in cleanup()
        self.say(f"Run folder: {self.run_dir} (full log: {self.log_path})")

    # ----- commands -----------------------------------------------------------------------------------------------
    def colab(self, *args: str) -> list[str]:
        return [self.colab_bin, *args]

    def identity_args(self) -> list[str]:
        return ["--identity", self.args.identity] if self.args.identity else []

    def remote_notebook(self, name: str) -> str:
        return f"{REMOTE_DIR}/{name}"

    def cmd_new(self) -> list[str]:
        return self.colab("new", "-s", self.name, "--gpu", self.args.gpu, *(["--high-mem"] if self.args.high_mem else []))

    def cmd_drivemount(self) -> list[str]:
        return self.colab("drivemount", "-s", self.name)

    def cmd_upload(self, local: Path) -> list[str]:
        return self.colab("upload", "-s", self.name, str(local), self.remote_notebook(local.name))

    def cmd_exec(self, path: Path, idle_timeout: float, env: tuple[str, ...] = ()) -> list[str]:
        cmd = self.colab("exec", "-s", self.name, "--timeout", f"{idle_timeout:g}")
        for item in env:
            cmd += ["--env", item]
        return cmd + ["-f", str(path)]

    def run_env(self, notebook_name: str) -> tuple[str, ...]:
        return (f"QWEN_NOTEBOOK_FILE={self.remote_notebook(notebook_name)}", "QWEN_ACCESS=ssh",
                f"QWEN_LOCAL_PORT={self.local_port}")

    def cmd_probe(self, force: bool = False) -> list[str]:
        # `colab ssh -s NAME -- CMD` runs CMD on an EXISTING session (it never makes one) and exits with CMD's status.
        return self.colab("ssh", "-s", self.name, *self.identity_args(), *(["--force"] if force else []), "--",
                          "curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "10",
                          f"http://127.0.0.1:{self.remote_port}/")

    def proxy_command(self, force: bool = False) -> str:
        # The official form: ProxyCommand colab ssh --proxy-mode -s NAME. With -s NAME, `colab ssh --proxy-mode` MAKES
        # the runtime if no session of that name exists, so the launcher starts ssh only after `colab sessions` lists it.
        # --rm (option): the proxy stops the runtime when the tunnel ends. --force: after HTTP 429 (a dead client).
        argv = [self.colab_bin, "ssh", "--proxy-mode", "-s", self.name, *self.identity_args(),
                *(["--rm"] if self.args.rm else []), *(["--force"] if force else [])]
        return shlex.join(argv).replace("%", "%%")  # ssh expands %-tokens in ProxyCommand: a literal % is written %%

    def ssh_identity(self) -> list[str]:
        if not self.args.identity:
            return []
        key = os.path.expanduser(self.args.identity)
        if key.endswith(".pub") and os.path.exists(key[:-4]):
            key = key[:-4]
        return ["-i", key]

    def cmd_tunnel(self, force: bool = False) -> list[str]:
        # The official Colab form (ProxyCommand + StrictHostKeyChecking=no + UserKnownHostsFile=/dev/null, user root,
        # any host name): every runtime has a new host key, and the colab CLI's login authenticates the endpoint, so a
        # known_hosts file adds nothing. Plus: -N -L (forward only), bound to 127.0.0.1 on this computer;
        # ExitOnForwardFailure (no half-open tunnel); ServerAliveInterval (a dead tunnel is noticed);
        # -F /dev/null (nothing from ~/.ssh/config, so no extra forwards; that file is never read or changed).
        return [self.ssh_bin, "-N", "-T", "-F", "/dev/null",
                "-o", "ExitOnForwardFailure=yes",
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
                "-o", f"ProxyCommand={self.proxy_command(force)}",
                *self.ssh_identity(),
                "-L", f"127.0.0.1:{self.local_port}:127.0.0.1:{self.remote_port}",
                SSH_HOST]

    def cmd_stop(self) -> list[str]:
        return self.colab("stop", "-s", self.name)

    # ----- running ------------------------------------------------------------------------------------------------
    def stream(self, cmd: list[str], collect: bool = False) -> tuple[int, str]:
        """Run a command in the foreground; its output goes to the terminal and the log as it comes."""
        self.say("$ " + shlex.join(cmd))
        chunks: list = []
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=self.env)
        try:
            self.pump(p.stdout, collect=chunks if collect else None)
            rc = p.wait()
        except BaseException:
            end_process(p)
            raise
        return rc, b"".join(chunks).decode("utf-8", "replace")

    def interactive(self, cmd: list[str]) -> int:
        """Run a command that talks to you at this terminal (its output is not in the log)."""
        self.say("$ " + shlex.join(cmd))
        return subprocess.call(cmd, env=self.env)

    def captured(self, cmd: list[str], timeout: float = 120, new_session: bool = False) -> tuple[int, str, str]:
        """Run a short command and return its output. new_session: a second Ctrl+C at the terminal cannot reach it."""
        self.say("$ " + shlex.join(cmd))
        try:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", check=False,
                               timeout=timeout, env=self.env, start_new_session=new_session)
        except subprocess.TimeoutExpired:
            return 124, "", f"(no answer within {timeout:g} s)\n"
        except OSError as e:
            return 127, "", f"({type(e).__name__}: {e})\n"
        return r.returncode, r.stdout, r.stderr

    def show(self, out: str, err: str = "") -> None:
        text = (out + err).rstrip("\n")
        if text:
            self.emit((text + "\n").encode())

    def time_up(self) -> bool:
        return bool(self.args.max_hours) and time.monotonic() - self.t_start > self.args.max_hours * 3600

    # ----- what the Colab server says -----------------------------------------------------------------------------
    def list_sessions(self, new_session: bool = False) -> list[dict] | None:
        """The runtimes that `colab sessions` lists (None when the command failed)."""
        rc, out, err = self.captured(self.colab("sessions"), timeout=120, new_session=new_session)
        self.show(out, err)
        return None if rc else parse_sessions(out)

    def is_ours(self, s: dict) -> bool:
        return s["name"] == self.name or (bool(self.endpoint) and s["endpoint"] == self.endpoint)

    def session_state(self, new_session: bool = False) -> str:
        """'ours' (listed) | 'none' (nothing listed) | 'others' (only other runtimes) | 'unknown' (the command failed)."""
        listed = self.list_sessions(new_session)
        if listed is None:
            return "unknown"
        if any(self.is_ours(s) for s in listed):
            return "ours"
        return "others" if listed else "none"

    def usage(self, new_session: bool = False) -> int | None:
        """'Active assignments' from `colab usage` (None when it cannot be read)."""
        rc, out, err = self.captured(self.colab("usage"), timeout=120, new_session=new_session)
        self.show(out, err)
        return None if rc else parse_assignments(out)

    def gone_message(self) -> str:
        return (f"The runtime {self.name} is no longer listed by `colab sessions`. The Colab server released it (Colab "
                "can release a runtime on its own, for example when it is idle), or it was stopped somewhere else. "
                "The app was on it, so the app is gone too.")

    def still_listed(self) -> bool:
        """Is the runtime still listed? If not, say why it matters and show `colab usage`."""
        state = self.session_state()
        if state == "ours":
            return True
        if state == "unknown":
            self.say(f"`colab sessions` failed, so the launcher cannot tell whether {self.name} still runs.")
        else:
            self.say(self.gone_message())
            self.usage()
        return False

    def require_listed(self) -> None:
        """Before ssh starts `colab ssh --proxy-mode -s NAME`: that command MAKES a new runtime when NAME is unknown."""
        if not self.still_listed():
            raise StepFailed(f"{self.name} is not listed, so the tunnel is not opened (`colab ssh --proxy-mode -s "
                             f"{self.name}` would make a NEW runtime, which bills).")

    def record(self, status: str) -> None:
        """Write the state file: the runtime's name, so --reconnect and --stop find it without a name."""
        data = {"session": self.name, "status": status, "endpoint": self.endpoint, "local_port": self.local_port,
                "remote_port": self.remote_port, "run_dir": str(self.run_dir),
                "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            state_path().parent.mkdir(parents=True, exist_ok=True)
            tmp = state_path().with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
            tmp.replace(state_path())
            self.recorded = True
        except OSError as e:
            self.say(f"WARNING: cannot write {state_path()} ({e}). --reconnect and --stop then need --session {self.name}.")

    # ----- the steps ----------------------------------------------------------------------------------------------
    def check_tools(self, need_ssh: bool = True) -> None:
        if not shutil.which("colab"):
            raise PreflightError("the colab CLI is not installed. Install it with: uv tool install google-colab-cli")
        if need_ssh and not shutil.which("ssh"):
            raise PreflightError("the OpenSSH client (ssh) is not installed. On Ubuntu: sudo apt install openssh-client")
        rc, out, err = self.captured(self.colab("version"), timeout=60)
        self.show(out, err)
        if rc:
            raise PreflightError(f"`colab version` failed (exit code {rc})")
        if need_ssh:
            rc, out, err = self.captured([self.ssh_bin, "-V"], timeout=30)
            self.show(out, err)
            if rc:
                raise PreflightError(f"`ssh -V` failed (exit code {rc})")

    def check_key(self) -> None:
        if self.args.identity:
            key = Path(self.args.identity).expanduser()
            pub = key if key.suffix == ".pub" else key.with_name(key.name + ".pub")
            if not (pub.exists() or key.exists()):
                raise PreflightError(f"the SSH key {key} does not exist")
            self.say(f"SSH key: {key}")
            return
        for name in DEFAULT_KEYS:
            if (Path.home() / ".ssh" / name).exists():
                self.say(f"SSH key: ~/.ssh/{name} (colab ssh sends this public key to the runtime)")
                return
        raise PreflightError("no SSH key in ~/.ssh (id_ed25519 or id_ecdsa). Make one with: ssh-keygen -t ed25519 "
                             "(Colab refuses RSA keys), or name one with --identity")

    def check_local_port(self) -> None:
        self.local_port, note = choose_local_port(self.args.local_port)
        if note:
            self.say(note)

    def released_notebook(self) -> tuple[str, bytes]:
        """(file name, bytes) of the released notebook: the file that LATEST_GRADIO_NOTEBOOK.txt names on GitHub."""
        if self.args.release_source:  # tests only: a local folder that stands in for GitHub
            folder = Path(self.args.release_source)
            name = (folder / POINTER).read_text().strip()
            if not NOTEBOOK_RE.fullmatch(name):
                raise PreflightError(f"{POINTER} in {folder} names an unexpected file: {name[:80]!r}")
            return name, (folder / name).read_bytes()
        try:
            selected, commit = repo_script("colab_release").resolve_release(GITHUB_REPO, self.args.ref)
        except (OSError, TypeError, ValueError, subprocess.SubprocessError) as error:
            raise PreflightError(f"Cannot verify the selected GitHub release: {error}") from None
        self.say(f"Using {selected} at {commit}")
        self.args.ref = commit  # Passed unchanged to step 0 and to the app downloader.
        base = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{commit}/"
        self.say(f"Downloading {base}{POINTER} and the notebook it names")
        try:
            name = urllib.request.urlopen(base + POINTER, timeout=30).read().decode().strip()
            if not NOTEBOOK_RE.fullmatch(name):
                raise PreflightError(f"{POINTER} on GitHub ({self.args.ref}) names an unexpected file: {name[:80]!r}")
            data = urllib.request.urlopen(base + urllib.parse.quote(name), timeout=60).read()
        except OSError as e:
            raise PreflightError(f"cannot download the released notebook from GitHub ({type(e).__name__}: {e})") from e
        return name, data

    def get_notebook(self) -> tuple[dict, str]:
        """The notebook to run, checked BEFORE any runtime is made: its version must be the released one's."""
        name, released = self.released_notebook()
        try:
            released_nb = json.loads(released)
        except json.JSONDecodeError as e:
            raise PreflightError(f"the released notebook {name} is not valid JSON: {e}") from e
        want = notebook_version(released_nb)
        data, origin = released, f"{name} from GitHub {self.args.ref}"
        if self.args.notebook:
            path = Path(self.args.notebook).expanduser()
            data = path.read_bytes()
            origin = f"local file {path}"
        try:
            nb = json.loads(data)
        except json.JSONDecodeError as e:
            raise PreflightError(f"the notebook ({origin}) is not valid JSON: {e}") from e
        got = notebook_version(nb)
        if got != want:
            raise PreflightError(f"the notebook to run ({origin}, version {got}) is not the released one: GitHub "
                                 f"{self.args.ref} has {name} (version {want}). Leave out --notebook to use the GitHub "
                                 f"copy, or update your copy.")
        self.notebook_file = self.run_dir / name  # saved under its released name: step 0 compares this exact file
        self.notebook_file.write_bytes(data)
        self.say(f"Notebook checked: {origin}, version {got} = the released version on GitHub {self.args.ref}.")
        return nb, origin

    def write_cells(self, plan: Plan, settings: Cell) -> None:
        self.cells_dir.mkdir(parents=True, exist_ok=True)
        for cell in (plan.drive_mounted, settings, *plan.cells, plan.step9):
            cell.path.write_text(cell.source, encoding="utf-8")

    def before(self) -> None:
        """What runs now. A runtime named with --session that is already listed is used instead of a new one."""
        listed = self.list_sessions()
        if listed is None:
            raise PreflightError("`colab sessions` failed. Is the colab CLI signed in? Run `colab sessions` yourself to see why.")
        mine = [s for s in listed if s["name"] == self.name]
        if mine:
            if not self.args.session:
                raise PreflightError(f"a runtime named {self.name} already exists. Run the launcher again.")
            hardware = mine[0]["hardware"]
            if hardware.upper() not in GPUS:
                raise PreflightError(f"the runtime {self.name} has Hardware: {hardware}. The notebook needs an NVIDIA GPU "
                                     "(step 1 stops without one). Nothing was changed. Leave out --session to make a "
                                     "new GPU runtime.")
            self.adopted = True
            self.endpoint = mine[0]["endpoint"]
            self.say(f"The runtime {self.name} ({hardware}) already exists, so it is used instead of making a new one. "
                     f"When this launcher ends, it STOPS {self.name}. (If the app already runs there, use --reconnect.)")
        if any(s["name"] != self.name for s in listed):
            self.say("Note: other runtimes are active (listed above). They bill too. This launcher does not touch them.")
        self.usage()

    def run_launcher_cell(self, cell: Cell, env: tuple[str, ...] = ()) -> None:
        self.say(f"== {cell.label} ==")
        rc, _ = self.stream(self.cmd_exec(cell.path, LAUNCHER_CELL_TIMEOUT, env))
        if rc:
            raise StepFailed(f"{cell.label} failed (exit code {rc}). The reason is in the output above.")

    def run_cells(self, plan: Plan, settings: Cell) -> None:
        self.run_launcher_cell(plan.drive_mounted)
        rc, _ = self.stream(self.cmd_upload(self.notebook_file))
        if rc:
            raise StepFailed(f"colab upload of the notebook failed (exit code {rc})")
        self.run_launcher_cell(settings, self.run_env(self.notebook_file.name))
        for cell in plan.cells:
            if cell.label.startswith("launcher"):
                self.run_launcher_cell(cell)
                continue
            self.say(f"== {cell.label} ==")
            if cell.hint:
                self.say(cell.hint)
            rc, out = self.stream(self.cmd_exec(cell.path, self.args.idle_timeout), collect=cell.step == "0")
            if rc and cell.step == "0":
                raise StepFailed("step 0 (the version check) stopped: the notebook on the runtime is not the GitHub "
                                 "version, or the check could not run. Nothing else was run. The reason is in the "
                                 "output above.")
            if rc:
                raise StepFailed(f"{cell.label} failed (exit code {rc}). The reason is in the output above "
                                 f"(also in {self.log_path}).")
            if cell.step == "0" and "COULD NOT CHECK" in out.upper():
                self.say("WARNING: step 0 could not check the version on the runtime. The launcher's own check (before "
                         "the runtime was made) passed, and the cells that run come from that checked file.")

    def start_app(self, step9: Cell) -> None:
        self.say(f"== {step9.label} ==")
        self.say(f"Step 9 starts the app and keeps running. The launcher waits until it prints {READY_MARKER!r} "
                 f"(at most --ready-timeout {self.args.ready_timeout:g} s).")
        cmd = self.cmd_exec(step9.path, 0)  # 0 = no idle limit: the app can be quiet for hours
        self.say("$ " + shlex.join(cmd))
        ready = threading.Event()
        seen: dict[str, tuple[str, int]] = {}
        self.app = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env=self.env)

        def on_line(line: str) -> None:
            for key, regex in (("app", LOCAL_URL_RE), ("ready", READY_PORT_RE)):
                m = regex.search(line)
                if m and key not in seen:
                    seen[key] = (m.group(1), int(m.group(2)))
            if READY_MARKER in line:
                ready.set()

        reader = threading.Thread(target=self.pump, args=(self.app.stdout, on_line), daemon=True)
        reader.start()
        until = time.monotonic() + self.args.ready_timeout
        while not ready.is_set():
            if self.app.poll() is not None:
                reader.join(5)
                if ready.is_set():
                    break
                raise StepFailed(f"step 9 ended before the app was ready (exit code {self.app.returncode}). "
                                 "The reason is in the output above.")
            if time.monotonic() > until:
                raise StepFailed(f"the app did not say it was ready within {self.args.ready_timeout:g} s (--ready-timeout)")
            if self.time_up():
                raise StepFailed(f"the time limit (--max-hours {self.args.max_hours:g}) was reached before the app was ready")
            time.sleep(0.5)
        # The app's own log line is the truth for its port; step 9's line is the port that step 9 checked.
        host, port = seen.get("app") or seen.get("ready") or ("127.0.0.1", REMOTE_PORT)
        self.remote_port = port
        where = "its log line 'Running on local URL'" if "app" in seen else (
            "step 9's ready line" if "ready" in seen else "the default")
        self.say(f"The app listens on {host}:{port} inside the Colab machine (from {where}).")
        if host not in ("127.0.0.1", "localhost"):
            self.say(f"WARNING: the app listens on {host}, not on 127.0.0.1 only. Step 9 should bind 127.0.0.1 with "
                     "QWEN_ACCESS=ssh. This computer still reaches it only through the tunnel.")
        self.record("running")

    def probe(self, tries: int = PROBE_TRIES) -> bool:
        """Does the app answer on the runtime? Checked over SSH (`colab ssh -s NAME -- curl`)."""
        force = False
        for attempt in range(1, tries + 1):
            rc, out, err = self.captured(self.cmd_probe(force), timeout=120)
            code = out.strip()[-3:]
            if rc == 0 and re.fullmatch(r"[23]\d\d", code):
                self.say(f"The app answers on the Colab machine (port {self.remote_port}, HTTP {code}, checked over SSH).")
                return True
            self.show("", err)
            self.say(f"Check {attempt}/{tries}: no answer over SSH yet (exit code {rc}"
                     f"{', HTTP ' + code if code else ''}).")
            if "429" in err and not force:
                force = True
                self.say("HTTP 429: an old SSH connection still holds the runtime. The next check uses --force, "
                         "which ends the old SSH connections on the runtime.")
            if attempt < tries:
                time.sleep(PROBE_PAUSE)
        return False

    def start_tunnel(self, force: bool) -> tuple[bool, str]:
        """Start ssh -N -L and wait for the local end. (True, '') when it is open; (False, its output) when ssh ended."""
        if not port_free(self.local_port):
            if self.args.local_port is not None:
                raise StepFailed(f"port {self.local_port} on this computer (--local-port) is now in use by another program")
            old, self.local_port = self.local_port, free_local_port()
            self.say(f"Port {old} on this computer is now in use, so the tunnel uses port {self.local_port} instead.")
        cmd = self.cmd_tunnel(force)
        self.say("$ " + shlex.join(cmd))
        self.tunnel = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       env=self.env)
        lines: list[str] = []
        reader = threading.Thread(target=self.pump, args=(self.tunnel.stdout, lines.append), daemon=True)
        reader.start()
        until = time.monotonic() + TUNNEL_WAIT
        while True:
            if self.tunnel.poll() is not None:
                reader.join(5)
                return False, "\n".join(lines)
            try:
                with socket.create_connection(("127.0.0.1", self.local_port), timeout=2):
                    return True, ""
            except OSError:
                pass
            if time.monotonic() > until:
                raise StepFailed(f"the local end of the SSH tunnel did not open within {TUNNEL_WAIT:g} s")
            time.sleep(0.5)

    def open_tunnel(self) -> str:
        self.require_listed()
        ok, output = self.start_tunnel(force=False)
        if not ok and "429" in output:
            self.say("HTTP 429: an old SSH connection still holds the runtime. Trying again with --force, which ends "
                     "the old SSH connections on the runtime.")
            self.require_listed()
            ok, output = self.start_tunnel(force=True)
        if not ok:
            raise StepFailed(f"the SSH tunnel did not start (ssh exit code {self.tunnel.returncode}). "
                             "The reason is in the output above.")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through an HTTP proxy
        try:
            with opener.open(f"http://127.0.0.1:{self.local_port}/", timeout=30) as r:
                self.say(f"Checked: the app answers through the tunnel (HTTP {r.status}).")
        except Exception as e:  # noqa: BLE001 -- only a warning; the owner can still try the browser
            self.say(f"WARNING: the tunnel is open, but a first request through it failed ({type(e).__name__}: {e}). "
                     f"Try the address below in your browser. If it does not work, press Ctrl+C.")
        self.record("running")
        return f"http://localhost:{self.local_port}"

    def serve(self, url: str) -> int:
        limit = ""
        if self.args.max_hours:
            left = self.args.max_hours * 3600 - (time.monotonic() - self.t_start)
            at = time.strftime("%H:%M", time.localtime(time.time() + left))
            limit = f"\n Time limit: the runtime is stopped at {at} at the latest (--max-hours {self.args.max_hours:g})."
        bar = "=" * 78
        self.say(f"{bar}\n The app is ready. Open  {url}  in your browser on this computer.\n"
                 f" Only this computer can reach it (the tunnel listens on 127.0.0.1 only).\n"
                 f" The Colab runtime {self.name} bills until it is stopped. To stop: press Ctrl+C here. The launcher\n"
                 f" then stops the runtime and checks with `colab sessions` and `colab usage` that it is gone.{limit}\n{bar}")
        reopened = 0
        while True:
            if self.time_up():
                self.say(f"Time limit reached (--max-hours {self.args.max_hours:g}).")
                return 0
            if self.app is not None and self.app.poll() is not None:
                self.say(f"The app's log stream (step 9, colab exec) ended (exit code {self.app.returncode}).")
                self.app = None
                if not self.still_listed():
                    return 1
                if not self.probe(tries=2):
                    self.say("The app no longer answers on the runtime.")
                    return 1
                self.say("The app still answers on the runtime. Its log is no longer shown here. Keep using "
                         f"{url}; press Ctrl+C here to stop.")
            if self.tunnel.poll() is not None:
                self.say(f"The SSH tunnel closed (ssh exit code {self.tunnel.returncode}).")
                if not self.still_listed():
                    return 1
                if reopened >= TUNNEL_REOPENS:
                    self.say(f"It closed {reopened + 1} times: giving up.")
                    return 1
                reopened += 1
                self.say(f"The runtime is still listed: opening the tunnel again ({reopened}/{TUNNEL_REOPENS}).")
                try:
                    url = self.open_tunnel()
                    self.say(f"The app is at {url} again.")
                except StepFailed as e:
                    self.say(f"ERROR: {e}")
                    return 1
            time.sleep(0.5)

    def resolve_existing(self, purpose: str) -> bool:
        """--reconnect / --stop: pick the runtime from `colab sessions` (the truth). The state file is only a hint."""
        listed = self.list_sessions()
        if listed is None:
            raise PreflightError("`colab sessions` failed. Is the colab CLI signed in? Run `colab sessions` yourself to see why.")
        usable = [s for s in listed if s["name"] != "?"]
        if len(usable) < len(listed):
            self.say(f"{len(listed) - len(usable)} runtime(s) above are shown as [?]: the colab CLI has no record of "
                     f"them (for example, runtimes started in the browser), so it cannot {purpose} them. Skipped.")
        names = [s["name"] for s in usable]
        rec = read_state()
        recorded = rec.get("session", "")
        if self.args.session:
            if self.args.session not in names:
                self.say(f"No runtime named {self.args.session} is listed by `colab sessions`.")
                return False
            self.name = self.args.session
            self.say(f"Using {self.name} (--session).")
        elif recorded in names:
            self.name = recorded
            self.say(f"Using {self.name}: the runtime that the launcher recorded in {state_path()}.")
        else:
            if recorded:
                when = rec.get("updated", "?")
                self.say(f"The launcher stopped {recorded} at {when}." if rec.get("status") == "released" else
                         f"The recorded runtime {recorded} (last seen {when}) is no longer listed by `colab sessions`: "
                         "the Colab server released it (Colab can release a runtime on its own, for example when it "
                         "is idle), or it was stopped somewhere else.")
            if len(usable) > 1:
                raise PreflightError(f"{len(usable)} runtimes are listed ({', '.join(names)}). Choose one with "
                                     "--session NAME. Nothing was changed.")
            if not usable:
                self.say(f"No runtime is listed that the colab CLI can {purpose}.")
                return False
            self.name = names[0]
            self.say(f"Using {self.name}: the only runtime listed that the colab CLI can {purpose}.")
        chosen = next(s for s in usable if s["name"] == self.name)
        self.endpoint = chosen["endpoint"]
        port = rec.get("remote_port") if recorded == self.name else None
        self.remote_port = port if isinstance(port, int) and 0 < port < 65536 else REMOTE_PORT
        return True

    def reconnect_steps(self) -> int:
        """--reconnect: open only the tunnel again, to a runtime where the app still runs."""
        self.check_tools()
        self.check_key()
        if not self.resolve_existing("reconnect to"):
            raise PreflightError("there is no runtime to reconnect to, so nothing was started. Run the launcher "
                                 "without --reconnect to make a new one.")
        self.open_log()
        self.check_local_port()
        self.runtime_requested = True  # from here on, every exit path stops the runtime, as in the first run
        self.t_start = time.monotonic()
        self.say(f"Reconnecting to {self.name}. When this launcher ends, it stops {self.name}, like the first run. "
                 "The app's log is not shown here: it stays in the notebook kernel on the runtime.")
        if not self.probe():
            raise StepFailed(f"the app does not answer on {self.name} (port {self.remote_port}). Stop the runtime "
                             "(this launcher does it now) and run the launcher without --reconnect.")
        return self.serve(self.open_tunnel())

    def stop_steps(self) -> int:
        """--stop: stop the runtime (the recorded one, or the only one listed) and confirm it is gone."""
        self.check_tools(need_ssh=False)
        if not self.resolve_existing("stop"):
            return 0  # cleanup() says that nothing was stopped and shows `colab usage`
        self.open_log()
        self.runtime_requested = True
        return 0

    def main_steps(self) -> int:
        a = self.args
        if a.stop:
            return self.stop_steps()
        if a.reconnect:
            return self.reconnect_steps()
        self.name = a.session or default_session_name()
        self.open_log()
        self.check_tools()
        self.check_key()
        self.check_local_port()
        if not sys.stdin.isatty():
            self.say("WARNING: no terminal. colab drivemount may ask you to approve Drive access and press Enter here.")
        nb, _ = self.get_notebook()
        plan = make_plan(nb, self.cells_dir, a.ref, a.drive_space_check)
        settings = run_settings_cell(self.cells_dir, hashlib.sha256(self.notebook_file.read_bytes()).hexdigest())
        self.write_cells(plan, settings)
        self.say(f"Cells to run: {self.cells_dir}")
        if a.drive_space_check == "off":
            self.say("WARNING: --drive-space-check off: step 8 will NOT check your Drive free space before it writes to Drive.")
        if a.rm:
            self.say("--rm: if the SSH tunnel ends for any reason, the runtime is stopped at once (and the models must "
                     "download again next time).")
        self.before()
        self.runtime_requested = True  # from here on, every exit path stops the runtime
        self.t_start = time.monotonic()
        if not self.adopted:
            self.record("starting")
            rc, _ = self.stream(self.cmd_new())
            if rc:
                raise StepFailed(f"colab new failed (exit code {rc}). If it says quota, entitlement or capacity, try "
                                 "later or another --gpu.")
            listed = self.list_sessions() or []
            self.endpoint = next((s["endpoint"] for s in listed if s["name"] == self.name), "")
        self.record("running")
        self.usage()
        self.say("'Usage rate' above is what ALL your running Colab runtimes cost now, in compute units per hour.")
        self.say("Approve Google Drive access: colab drivemount prints a link (and may open your browser). "
                 "Approve it with the same Google account as the colab CLI, then press Enter here if it asks.")
        rc = self.interactive(self.cmd_drivemount())
        if rc:
            raise StepFailed(f"colab drivemount failed (exit code {rc})")
        self.run_cells(plan, settings)
        self.start_app(plan.step9)
        if not self.probe():
            raise StepFailed("the app did not answer over SSH. If a message above says HTTP 429, another SSH client is "
                             "connected to the runtime; if it is about a key, see qwen-image-gradio/docs/ssh-access.md.")
        return self.serve(self.open_tunnel())

    def run(self) -> int:
        def on_signal(signum, frame):
            raise Signalled(signum)

        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, on_signal)
        rc = 1
        try:
            try:
                rc = self.main_steps()
            except PreflightError as e:
                self.say(f"STOP: {e}")
                rc = 2
            except StepFailed as e:
                self.say(f"ERROR: {e}")
                rc = 1
            except KeyboardInterrupt:
                self.say("Ctrl+C: stopping.")
                rc = 130
            except Signalled as e:
                self.say(f"{signal.Signals(e.signum).name}: stopping.")
                rc = 128 + e.signum
            except Exception as e:  # noqa: BLE001 -- any error: report it, then the finally stops the runtime
                self.say(f"ERROR: {type(e).__name__}: {e}")
                rc = 1
        finally:
            self.cleanup()
        return rc if self.released else 3

    # ----- the end ------------------------------------------------------------------------------------------------
    def cleanup(self) -> None:
        """Stop the runtime and confirm it is gone. Runs once, on every exit path; Ctrl+C cannot interrupt it."""
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        if self.released is not None:
            return
        for proc, what in ((self.tunnel, "SSH tunnel"), (self.app, "step 9 output (colab exec)")):
            if proc is not None and proc.poll() is None:
                self.say(f"Closing the {what} ...")
            end_process(proc)
        bar = "=" * 78
        if not self.runtime_requested:
            if self.args.stop:
                n = self.usage(new_session=True)
                if n == 0:
                    self.say(f"{bar}\n Nothing to stop. `colab usage` shows 0 active assignments: nothing bills now.\n{bar}")
                else:
                    self.say(f"{bar}\n Nothing was stopped. `colab usage` shows {'?' if n is None else n} active "
                             "assignment(s): runtimes that the colab CLI cannot control (in the browser: Runtime >\n"
                             f" Disconnect and delete runtime), or run `colab sessions` and `colab usage` again.\n{bar}")
            else:
                self.say("No Colab runtime was made or used, so there is nothing to stop.")
            self.released = True
            self._close_log()
            return
        self.say(f"Stopping the runtime {self.name}. Ctrl+C is ignored until this is done.")
        state, others = "unknown", 0
        for attempt in range(1, 4):
            _, out, err = self.captured(self.cmd_stop(), timeout=180, new_session=True)
            self.show(out, err)
            listed = self.list_sessions(new_session=True)
            if listed is None:
                state = "unknown"
            else:
                others = sum(not self.is_ours(s) for s in listed)
                state = "ours" if others < len(listed) else ("others" if listed else "none")
            if state in ("none", "others"):
                break
            if attempt < 3:
                self.say(f"Not confirmed yet ({state}); trying again in 10 s ({attempt}/3).")
                time.sleep(10)
        assignments = self.usage(new_session=True)
        for _ in range(2):  # the count can lag a little behind `colab sessions`
            if state not in ("none", "others") or assignments is None or assignments <= others:
                break
            self.say(f"`colab usage` still counts {assignments} active assignment(s) ({others} expected); checking again in 10 s.")
            time.sleep(10)
            assignments = self.usage(new_session=True)
        gone = state in ("none", "others")
        counted = assignments is not None and assignments <= others
        if gone and counted:
            more = "" if state == "none" else (
                f"\n Other runtimes are still active ({others}, listed above) and still bill. This launcher leaves them\n"
                " alone: stop them with `colab stop -s NAME`, or in the browser with Runtime > Disconnect and delete runtime.")
            self.say(f"{bar}\n Release confirmed: `colab sessions` no longer lists {self.name}, and `colab usage` shows "
                     f"{assignments} active assignment(s).{' Nothing bills now.' if state == 'none' else ''}{more}\n{bar}")
        elif gone:
            self.say(f"{bar}\n WARNING: `colab sessions` no longer lists {self.name}, but `colab usage` shows "
                     f"{'nothing readable' if assignments is None else f'{assignments} active assignment(s)'} "
                     f"({others} expected).\n Something may still bill. Run `colab sessions` and `colab usage` again "
                     f"in a minute; 'Active assignments' must be {others}.\n{bar}")
        else:
            self.say(f"{bar}\n WARNING: the launcher could NOT confirm that {self.name} is stopped. It may still bill.\n"
                     f" Run:  colab stop -s {self.name}\n then: colab sessions   (it must not list {self.name})\n"
                     f" and:  colab usage      ('Active assignments' counts every runtime that still bills)\n{bar}")
        self.released = gone and counted
        if self.recorded or read_state().get("session") == self.name:
            self.record("released" if gone else "not confirmed")
        self._close_log()

    def _close_log(self) -> None:
        if self.log:
            self.log.close()
            self.log = None


def dry_run(args: argparse.Namespace) -> int:
    """Print every command in order. Runs nothing, downloads nothing, writes nothing."""
    la = Launcher(args)
    lines: list[str] = []
    count = [0]

    def add(cmd, note: str = "") -> None:
        text = cmd if isinstance(cmd, str) else shlex.join(cmd)
        count[0] += 1
        lines.append(f"{count[0]:3d}. {text}" + (f"    # {note}" if note else ""))

    rec = read_state()
    try:
        la.local_port, port_note = choose_local_port(args.local_port)
    except PreflightError as e:
        port_note = f"STOP: {e}"
    head = [f"State file (the last runtime's name, a hint only): {state_path()}"
            + (f" = {rec['session']} ({rec.get('status', '?')}, {rec.get('updated', '?')})" if rec else " (none yet)")]
    if port_note and not args.stop:
        head.append(port_note)
    tail_note = "'Active assignments' must not count {name}"
    if args.stop or args.reconnect:
        la.name = args.session or "NAME"
        how = (f"--session {args.session}" if args.session else
               f"the recorded {rec['session']} if listed, else the only runtime listed" if rec else
               "the only runtime listed")
        add(la.colab("version"), "prints the colab CLI version")
        if args.reconnect:
            add([la.ssh_bin, "-V"], "prints the ssh version")
        add(la.colab("sessions"), f"picks NAME: {how}; [?] lines are skipped; stops if none (or several)")
        if args.reconnect:
            add(la.cmd_probe(), f"checks over SSH that the app answers (up to {PROBE_TRIES} tries)")
            add(la.colab("sessions"), "NAME must still be listed: `colab ssh --proxy-mode -s NAME` makes a NEW runtime otherwise")
            add(la.cmd_tunnel(), f"the app is then at http://localhost:{la.local_port} again (after HTTP 429: with --force)")
            lines.append("     then, on every exit (Ctrl+C, an error, the time limit, the tunnel or the runtime ending):")
        add(la.cmd_stop())
        add(la.colab("sessions"), "confirms that NAME is no longer listed")
        add(la.colab("usage"), tail_note.format(name="NAME"))
        print(f"DRY RUN ({'--stop' if args.stop else '--reconnect'}): nothing is run. These commands would run, in "
              "this order:\n" + "\n".join(head + lines))
        return 0
    la.name = args.session or default_session_name()
    add(la.colab("version"), "prints the colab CLI version")
    add([la.ssh_bin, "-V"], "prints the ssh version")
    if not args.release_source:
        add(f"(resolve) {args.ref} to one verified commit before creating the runtime")
    base = (str(Path(args.release_source)) + "/" if args.release_source
            else f"https://raw.githubusercontent.com/{GITHUB_REPO}/<commit>/")
    add(f"(download) {base}{POINTER} and the notebook it names",
        "the notebook to run must have the same version; it is saved in " + str(la.run_dir))
    nb, source, name = None, "", "<the released file name>"
    if args.notebook:
        nb = json.loads(Path(args.notebook).expanduser().read_text(encoding="utf-8"))
        source = f"local file {args.notebook}"
    else:
        local = repo_root() / POINTER
        if local.is_file():
            name = local.read_text().strip()
            nb = json.loads((repo_root() / name).read_text(encoding="utf-8"))
            source = f"the local copy {repo_root() / name} (the real run uses the GitHub copy)"
    add(la.colab("sessions"), f"what runs now; with --session: a listed GPU runtime {la.name} is used instead of colab new")
    add(la.colab("usage"))
    add(la.cmd_new(), f"records {la.name} in the state file; from here on, every exit stops the runtime")
    add(la.colab("sessions"), "shows the new runtime")
    add(la.colab("usage"), "'Usage rate' = what all your runtimes cost now, per hour")
    add(la.cmd_drivemount(), "you approve Drive access at this terminal")
    settings = run_settings_cell(la.cells_dir, "0" * 64)
    if nb is not None:
        plan = make_plan(nb, la.cells_dir, args.ref, args.drive_space_check)
        add(la.cmd_exec(plan.drive_mounted.path, LAUNCHER_CELL_TIMEOUT), plan.drive_mounted.label)
        add(la.cmd_upload(la.run_dir / name), "the checked notebook file; step 0 compares it with GitHub")
        add(la.cmd_exec(settings.path, LAUNCHER_CELL_TIMEOUT, la.run_env(name)), settings.label)
        for cell in plan.cells:
            idle = LAUNCHER_CELL_TIMEOUT if cell.label.startswith("launcher") else args.idle_timeout
            add(la.cmd_exec(cell.path, idle), cell.label)
        add(la.cmd_exec(plan.step9.path, 0), f"{plan.step9.label}: keeps running, until {READY_MARKER!r}")
    else:
        add(la.cmd_exec(la.cells_dir / "00-launcher-drive-mounted.py", LAUNCHER_CELL_TIMEOUT))
        add(la.cmd_upload(la.run_dir / name))
        add(la.cmd_exec(settings.path, LAUNCHER_CELL_TIMEOUT, la.run_env(name)), settings.label)
        add(la.cmd_exec(la.cells_dir / "NN-step-K.py", args.idle_timeout), "once per code cell, steps 0 to 8")
        add(la.cmd_exec(la.cells_dir / "NN-step-9.py", 0), f"keeps running, until {READY_MARKER!r}")
    add(la.cmd_probe(), f"checks over SSH that the app answers (up to {PROBE_TRIES} tries); the port "
        f"({REMOTE_PORT} here) is the one in the app's log line 'Running on local URL'")
    add(la.colab("sessions"), f"{la.name} must still be listed: `colab ssh --proxy-mode -s NAME` makes a NEW runtime otherwise")
    add(la.cmd_tunnel(), f"the app is then at http://localhost:{la.local_port}, on this computer only")
    lines.append("     then, on every exit (Ctrl+C, an error, the time limit, the tunnel or the runtime ending):")
    add(la.cmd_stop())
    add(la.colab("sessions"), f"confirms that {la.name} is no longer listed")
    add(la.colab("usage"), tail_note.format(name=la.name))
    print("DRY RUN: nothing is run, downloaded or written. These commands would run, in this order"
          + (f" (cells from {source}):" if source else ":"))
    print("\n".join(head + lines))
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the Qwen Gradio notebook on a Colab GPU runtime made by the colab CLI, and open the app on "
        "this computer only, through an SSH tunnel. See qwen-image-gradio/docs/ssh-access.md.")
    p.add_argument("--dry-run", action="store_true", help="print every command in order, run nothing")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--reconnect", action="store_true",
                      help="open only the tunnel again, to the runtime where the app still runs (the recorded one, "
                      "or the only one listed; --session to choose). On exit it stops that runtime, like the first run")
    mode.add_argument("--stop", action="store_true",
                      help="stop the runtime (the recorded one, or the only one listed; --session to choose) and "
                      "confirm with `colab sessions` and `colab usage`")
    p.add_argument("--session", help="runtime name. Default: a new run names it qwen-DATE-TIME; --reconnect and --stop "
                   "find it. A new run with the name of a listed GPU runtime uses that runtime instead of a new one")
    p.add_argument("--gpu", default="A100", type=str.upper, choices=GPUS, help="GPU type (default: A100)")
    p.add_argument("--no-high-mem", dest="high_mem", action="store_false",
                   help="do not ask for the high-RAM machine shape (default: ask for it)")
    p.add_argument("--ref", default="release-v-*",
                   help="Newest stable release (default), exact release-v-X.Y.Z tag or preview")
    p.add_argument("--notebook", help="run this local notebook file; it must have the released notebook's version")
    p.add_argument("--local-port", type=int,
                   help=f"port on this computer (default: {DEFAULT_LOCAL_PORT}, or a free port if it is in use)")
    p.add_argument("--identity", help="SSH key (default: ~/.ssh/id_ed25519, else ~/.ssh/id_ecdsa)")
    p.add_argument("--drive-space-check", choices=sorted(DRIVE_SPACE_CHECK), default="stop",
                   help="stop (default): step 8 stops if it must write to Drive, because the Drive free space cannot "
                   "be read on this runtime. off: no free-space check (a warning is printed)")
    p.add_argument("--idle-timeout", type=float, default=1800,
                   help="steps 0-8: stop if a step prints nothing for this many seconds (default: 1800)")
    p.add_argument("--ready-timeout", type=float, default=1800,
                   help="step 9: stop if the app is not ready after this many seconds (default: 1800)")
    p.add_argument("--max-hours", type=float, default=4,
                   help="stop the runtime after this many hours at the latest, counted from `colab new` (or from "
                   "--reconnect) (default: 4; 0 = no limit)")
    p.add_argument("--rm", action="store_true",
                   help="also let the SSH proxy stop the runtime when the tunnel ends (colab ssh --proxy-mode --rm). "
                   "Off by default: the launcher stops the runtime itself on every exit, and without --rm a dropped "
                   "tunnel can be opened again without downloading the models again")
    p.add_argument("--run-dir", help="folder for the log and the cell files "
                   "(default: ~/.local/state/qwen-colab-ssh/runs/NAME)")
    p.add_argument("--release-source", help=argparse.SUPPRESS)  # tests: a local folder instead of GitHub
    args = p.parse_args(argv)
    if args.session is not None and not NAME_RE.fullmatch(args.session):
        p.error("--session: use letters, digits, '.', '_' and '-' only (at most 63)")
    if not REF_RE.fullmatch(args.ref):
        p.error("--ref must be release-v-*, a published release-v-X.Y.Z tag or preview")
    if args.local_port is not None and not 1 <= args.local_port <= 65535:
        p.error("--local-port must be 1-65535")
    if args.max_hours < 0 or args.idle_timeout <= 0 or args.ready_timeout <= 0:
        p.error("--max-hours must be >= 0; --idle-timeout and --ready-timeout must be > 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return dry_run(args)
    launcher = Launcher(args)
    rc = 1
    try:
        rc = launcher.run()
    except KeyboardInterrupt:
        rc = 130
    except Signalled as e:
        rc = 128 + e.signum
    finally:
        launcher.cleanup()  # does nothing when run() already finished it
    return rc if launcher.released else 3


if __name__ == "__main__":
    sys.exit(main())
