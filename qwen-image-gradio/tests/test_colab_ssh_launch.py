"""tools/colab_ssh_launch.py and the access switch of Gradio step 9, offline.

The launcher runs as a real process against FAKE `colab` and `ssh` executables (small scripts that log their
arguments and answer like the real ones). PATH holds only the fake folder and /usr/bin:/bin, and every test checks that
`colab` resolves to the fake before it runs anything, so no test can reach the real colab CLI (it is in ~/.local/bin).
HOME is a temporary folder too, so the launcher's state file and run folders never touch the real ones.
"""
import ast
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "qwen-image-gradio" / "tools" / "colab_ssh_launch.py"
spec = importlib.util.spec_from_file_location("colab_ssh_launch", TOOL)
cl = importlib.util.module_from_spec(spec)
sys.modules["colab_ssh_launch"] = cl
spec.loader.exec_module(cl)

NB_NAME = (ROOT / "LATEST_GRADIO_NOTEBOOK.txt").read_text().strip()
NB_BYTES = (ROOT / NB_NAME).read_bytes()
NB = json.loads(NB_BYTES)
SESSION = "qwen-test"
TAIL = ["colab stop", "colab sessions", "colab usage"]

FAKE_COLAB = r'''
import json, os, re, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGINT, lambda *a: os._exit(130))
d = Path(os.environ["FAKE_DIR"])
argv = sys.argv[1:]
with open(d / "calls.jsonl", "a") as fh:
    fh.write(json.dumps(["colab", *argv]) + "\n")
def load(name, default):
    p = d / name
    return json.loads(p.read_text()) if p.exists() else default
def sessions():
    return load("sessions.json", [])
def save(s):
    (d / "sessions.json").write_text(json.dumps(s))
def opt(flag):
    return argv[argv.index(flag) + 1] if flag in argv else None
fail = os.environ.get("FAKE_FAIL", "")
app_port = os.environ.get("FAKE_APP_PORT", "7860")
cmd = argv[0]
if cmd == "version":
    print("Version: 0.8.1 (fake)")
elif cmd == "sessions":
    if (d / "pruned").exists():
        (d / "pruned").unlink()
        print("[colab] Pruned 1 stale local session(s).")
    hw, orphans = load("hardware.json", {}), load("orphans.json", [])
    if not sessions() and not orphans:
        print("[colab] No active sessions found on server.")
    for n in sessions():
        print(f"[{n}] ep-{n} | Hardware: {hw.get(n, 'A100')} | Shape: High-RAM | Variant: GPU")
    for ep in orphans:
        print(f"[?] {ep} | Hardware: T4 | Shape: Standard | Variant: GPU")
elif cmd == "usage":
    n = len(sessions()) + len(load("orphans.json", []))
    print(f"Current balance: 100.00 compute units\nUsage rate: {n:.2f}/hr\nActive assignments: {n}")
elif cmd == "new":
    if fail == "new":
        print("[colab] Backend rejected accelerator 'a100'.", file=sys.stderr)
        sys.exit(1)
    save(sessions() + [opt("-s")])
    print("[colab] Session READY.")
elif cmd == "drivemount":
    sys.exit(1 if fail == "drivemount" else 0)
elif cmd == "upload":
    (d / "uploaded.bin").write_bytes(Path(argv[-2]).read_bytes())
    (d / "uploaded.to").write_text(argv[-1])
    print("[colab] Uploaded")
elif cmd == "exec":
    code = Path(opt("-f")).read_text()
    m = re.match(r"#@title (\d+)\)", code)
    step = m.group(1) if m else "launcher"
    env = [argv[i + 1] for i, a in enumerate(argv) if a == "--env"]
    if env:
        (d / "env.json").write_text(json.dumps(env))
    print(f"ran {step}", flush=True)
    if fail == f"step:{step}":
        print("STOP: boom", file=sys.stderr)
        sys.exit(1)
    if step == "9":
        (d / "app.pid").write_text(str(os.getpid()))
        print(f"* Running on local URL:  http://127.0.0.1:{app_port}", flush=True)
        print(f"{os.environ['FAKE_READY_MARKER']}: the app answers on 127.0.0.1:{app_port} inside the Colab machine "
              "only. On your computer, open http://localhost:7860 ...", flush=True)
        t0 = time.time()
        while True:
            time.sleep(0.1)
            if os.environ.get("FAKE_VANISH") and time.time() - t0 > float(os.environ["FAKE_VANISH"]):
                save([n for n in sessions() if n != opt("-s")])   # the server released the runtime
                (d / "pruned").write_text("1")
                print("[colab] Error: the connection to the runtime was lost.", file=sys.stderr, flush=True)
                sys.exit(1)
            if os.environ.get("FAKE_STREAM_DROP") and time.time() - t0 > float(os.environ["FAKE_STREAM_DROP"]):
                print("[colab] websocket closed", file=sys.stderr, flush=True)
                sys.exit(1)
elif cmd == "ssh":
    name = opt("-s")
    if name not in sessions():
        print(f"[colab] session '{name}' not found.", file=sys.stderr)
        sys.exit(2)
    if argv[-1] != f"http://127.0.0.1:{app_port}/":
        print("000", end="")
        sys.exit(7)
    print("200", end="")
elif cmd == "stop":
    time.sleep(float(os.environ.get("FAKE_STOP_DELAY", "0")))
    s, name = sessions(), opt("-s")
    if name not in s:
        print(f"[colab] Session '{name}' not found.", file=sys.stderr)
        sys.exit(1)
    s.remove(name)
    save(s)
    print("[colab] Session terminated.")
else:
    sys.exit(f"fake colab: unexpected command {argv}")
'''

FAKE_SSH = r'''
import json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
signal.signal(signal.SIGINT, lambda *a: os._exit(130))
d = Path(os.environ["FAKE_DIR"])
argv = sys.argv[1:]
with open(d / "calls.jsonl", "a") as fh:
    fh.write(json.dumps(["ssh", *argv]) + "\n")
if argv == ["-V"]:
    print("OpenSSH_fake", file=sys.stderr)
    sys.exit(0)
fail = os.environ.get("FAKE_FAIL")
proxy = next(argv[i + 1] for i, a in enumerate(argv) if a == "-o" and argv[i + 1].startswith("ProxyCommand="))
words = proxy.split()
name = words[words.index("-s") + 1]
if fail == "tunnel":
    print("fake ssh: connect failed", file=sys.stderr)
    sys.exit(255)
if fail == "tunnel429" and "--force" not in words:
    print("[colab] Already-active SSH session (HTTP 429): another `colab ssh` is connected. If the previous client "
          "died, retry with `--force`.", file=sys.stderr)
    sys.exit(255)
bind, lport, _rhost, _rport = argv[argv.index("-L") + 1].split(":")
class App(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"fake app")
    def log_message(self, *a):
        pass
server = HTTPServer((bind, int(lport)), App)   # listens exactly where -L says
threading.Thread(target=server.serve_forever, daemon=True).start()
(d / "ssh.pid").write_text(str(os.getpid()))
t0 = time.time()
drop = os.environ.get("FAKE_TUNNEL_DROP")
while True:
    time.sleep(0.1)
    if name not in json.loads((d / "sessions.json").read_text()):
        print("Connection to colab-runtime closed by remote host.", file=sys.stderr)
        sys.exit(255)
    if drop and not (d / "tunnel-dropped").exists() and time.time() - t0 > float(drop):
        (d / "tunnel-dropped").write_text("1")
        print("client_loop: send disconnect: Broken pipe", file=sys.stderr)
        sys.exit(255)
'''


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def lan_ip() -> str | None:
    """This computer's address on its network (not loopback), or None. A UDP connect sends no packet."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
        except OSError:
            return None
        ip = s.getsockname()[0]
    return None if ip.startswith("127.") or ip == "0.0.0.0" else ip


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie is dead too
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


class Box:
    """A fake colab + ssh, a fake HOME with an SSH key, and a local folder that stands in for GitHub."""

    def __init__(self, tmp: Path, notebook_bytes: bytes = NB_BYTES, sessions: list | None = None):
        self.tmp = tmp
        self.bin = tmp / "bin"
        self.fake = tmp / "fake"
        self.home = tmp / "home"
        self.release = tmp / "release"
        self.run_dir = tmp / "run"
        for p in (self.bin, self.fake, self.home / ".ssh", self.release):
            p.mkdir(parents=True)
        (self.home / ".ssh" / "id_ed25519.pub").write_text("ssh-ed25519 AAAAfake test\n")
        for name, body in (("colab", FAKE_COLAB), ("ssh", FAKE_SSH)):
            path = self.bin / name
            path.write_text(f"#!{sys.executable} -I\n{body}")
            path.chmod(0o755)
        (self.release / "LATEST_GRADIO_NOTEBOOK.txt").write_text(NB_NAME + "\n")
        (self.release / NB_NAME).write_bytes(notebook_bytes)
        (self.fake / "sessions.json").write_text(json.dumps(sessions or []))
        self.port = free_port()
        self.env = dict(os.environ, PATH=f"{self.bin}:/usr/bin:/bin", HOME=str(self.home), FAKE_DIR=str(self.fake),
                        FAKE_READY_MARKER=cl.READY_MARKER)
        self.env.pop("XDG_STATE_HOME", None)
        self.state_file = self.home / ".local" / "state" / "qwen-colab-ssh" / "last-session.json"
        # safety: the launcher must find the fakes, never the real colab CLI
        assert shutil.which("colab", path=self.env["PATH"]) == str(self.bin / "colab")
        assert shutil.which("ssh", path=self.env["PATH"]) == str(self.bin / "ssh")

    def write(self, name: str, data) -> None:
        (self.fake / name).write_text(json.dumps(data))

    def record(self, **data) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(data))

    def argv(self, *extra: str, new_run: bool = True) -> list[str]:
        base = [sys.executable, "-I", str(TOOL), "--run-dir", str(self.run_dir), "--release-source", str(self.release)]
        if new_run and "--session" not in extra:
            base += ["--session", SESSION]
        if "--local-port" not in extra:
            base += ["--local-port", str(self.port)]
        return base + list(extra)

    def run(self, *extra: str, new_run: bool = True, **env) -> subprocess.CompletedProcess:
        return subprocess.run(self.argv(*extra, new_run=new_run), env={**self.env, **env}, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=120, check=False)

    def start(self, *extra: str, **env):
        p = subprocess.Popen(self.argv(*extra), env={**self.env, **env}, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        out: list[str] = []
        threading.Thread(target=lambda: out.extend(p.stdout), daemon=True).start()
        return p, out

    def calls(self) -> list[list[str]]:
        path = self.fake / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def steps(self) -> list[str]:
        """Each call as a short word: 'colab new', 'exec:3', 'exec:00-launcher-drive-mounted', 'ssh tunnel', ..."""
        words = []
        for c in self.calls():
            if c[0] == "ssh":
                words.append("ssh -V" if c[1:] == ["-V"] else "ssh tunnel")
            elif c[1] == "exec":
                path = Path(c[c.index("-f") + 1])
                num, _ = cl.step_label(path.read_text())
                words.append(f"exec:{num or path.stem}")
            else:
                words.append(f"colab {c[1]}")
        return words

    def tunnels(self) -> list[list[str]]:
        return [c[1:] for c in self.calls() if c[0] == "ssh" and c[1:] != ["-V"]]

    def sessions(self) -> list[str]:
        return json.loads((self.fake / "sessions.json").read_text())

    def assert_colab_ssh_always_named(self) -> None:
        """Bare `colab ssh` (no -s) makes a runtime when none exists: the launcher must never run it."""
        for c in self.calls():
            if c[0] == "colab" and c[1] == "ssh":
                assert "-s" in c and c[c.index("-s") + 1], c
        for argv in self.tunnels():
            proxy = next(argv[i + 1] for i, a in enumerate(argv) if a == "-o" and argv[i + 1].startswith("ProxyCommand="))
            words = proxy.split()
            assert words[1:4] == ["ssh", "--proxy-mode", "-s"] and words[4], proxy

    def wait_for(self, out: list[str], text: str, timeout: float = 60) -> None:
        until = time.time() + timeout
        while time.time() < until:
            if any(text in line for line in list(out)):
                return
            time.sleep(0.1)
        raise AssertionError(f"{text!r} not seen; output:\n" + "".join(out))


def notebook_steps(tmp: Path) -> list[str]:
    """The exec words of a run: the notebook's code cells up to step 8, the launcher cell after step 7, then step 9."""
    plan = cl.make_plan(NB, tmp, "release-v-*", "stop")
    return [f"exec:{c.step or c.path.stem}" for c in plan.cells] + ["exec:9"]


HEAD = ["colab version", "ssh -V", "colab sessions", "colab usage", "colab new", "colab sessions", "colab usage",
        "colab drivemount", "exec:00-launcher-drive-mounted", "colab upload", "exec:01-launcher-settings"]


@pytest.fixture(scope="module")
def normal_run(tmp_path_factory):
    """One full run that ends normally (the --max-hours limit) after the tunnel is open. The app reports port 7861."""
    box = Box(tmp_path_factory.mktemp("normal"))
    r = box.run("--max-hours", "0.003", FAKE_APP_PORT="7861")  # 10.8 s
    return box, r, tmp_path_factory.mktemp("plan")


def test_normal_end_runs_the_steps_in_order_and_releases_the_runtime(normal_run):
    box, r, plan_dir = normal_run
    assert r.returncode == 0, r.stdout + r.stderr
    tail = ["colab ssh", "colab sessions", "ssh tunnel"]
    assert box.steps() == HEAD + notebook_steps(plan_dir) + tail + TAIL
    assert box.sessions() == []
    assert "Time limit reached" in r.stdout
    assert "Release confirmed" in r.stdout and "shows 0 active assignment(s). Nothing bills now." in r.stdout
    assert f"Open  http://localhost:{box.port}  in your browser" in r.stdout
    for pidfile in ("app.pid", "ssh.pid"):  # the app stream and the tunnel were closed
        assert not alive(int((box.fake / pidfile).read_text()))
    assert (box.run_dir / "launcher.log").read_text().count("Release confirmed") == 1
    box.assert_colab_ssh_always_named()


def test_the_launcher_records_the_name_it_chose(normal_run):
    box, _, _ = normal_run
    rec = json.loads(box.state_file.read_text())
    assert rec["session"] == SESSION and rec["status"] == "released" and rec["remote_port"] == 7861
    assert rec["endpoint"] == f"ep-{SESSION}" and rec["local_port"] == box.port


def test_the_app_port_comes_from_the_app_log(normal_run):
    box, r, _ = normal_run
    probe = next(c for c in box.calls() if c[:2] == ["colab", "ssh"])
    assert probe[-1] == "http://127.0.0.1:7861/"
    assert box.tunnels()[0][box.tunnels()[0].index("-L") + 1] == f"127.0.0.1:{box.port}:127.0.0.1:7861"
    assert "The app listens on 127.0.0.1:7861 inside the Colab machine (from its log line 'Running on local URL')" in r.stdout


def test_the_released_notebook_is_uploaded_and_named_before_step_0(normal_run):
    box, _, _ = normal_run
    assert (box.fake / "uploaded.bin").read_bytes() == NB_BYTES     # the exact released file
    remote = f"/content/{NB_NAME}"
    assert (box.fake / "uploaded.to").read_text() == remote
    env = json.loads((box.fake / "env.json").read_text())
    assert env == [f"QWEN_NOTEBOOK_FILE={remote}", "QWEN_ACCESS=ssh", f"QWEN_LOCAL_PORT={box.port}"]
    calls = box.calls()
    with_env = [i for i, c in enumerate(calls) if "--env" in c]
    step0 = [i for i, c in enumerate(calls)
             if c[1] == "exec" and Path(c[c.index("-f") + 1]).read_text().startswith("#@title 0)")]
    upload = [i for i, c in enumerate(calls) if c[1] == "upload"]
    assert len(with_env) == len(step0) == len(upload) == 1 and upload[0] < with_env[0] < step0[0]


def test_the_tunnel_listens_on_127_0_0_1_only_and_goes_through_the_colab_login(normal_run):
    box, r, _ = normal_run
    assert len(box.tunnels()) == 1
    argv = box.tunnels()[0]
    assert [a for a in argv if a in ("-L", "-R", "-D", "-g", "-W")] == ["-L"]
    assert argv[argv.index("-L") + 1].startswith(f"127.0.0.1:{box.port}:127.0.0.1:")
    assert argv[argv.index("-F") + 1] == "/dev/null"     # no forwards from ~/.ssh/config
    opts = [argv[i + 1] for i, a in enumerate(argv) if a == "-o"]
    assert "ExitOnForwardFailure=yes" in opts and not any(o.lower().startswith("gatewayports") for o in opts)
    assert {"StrictHostKeyChecking=no", "UserKnownHostsFile=/dev/null", "ServerAliveInterval=30"} <= set(opts)
    proxy = [o for o in opts if o.startswith("ProxyCommand=")]
    # the official form: the colab CLI (signed in with the owner's Google account) is the only way to the runtime
    assert proxy == [f"ProxyCommand={box.bin / 'colab'} ssh --proxy-mode -s {SESSION}"]
    assert argv[-1] == "root@colab-runtime" and "-N" in argv
    assert "the app answers through the tunnel (HTTP 200)" in r.stdout   # the fake listened exactly where -L said


def test_dry_run_prints_every_command_and_runs_nothing(tmp_path):
    box = Box(tmp_path)
    r = box.run("--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert box.calls() == [] and not box.run_dir.exists() and not box.state_file.exists()
    out = r.stdout
    order = ["colab version", "ssh -V", "LATEST_GRADIO_NOTEBOOK.txt", "colab sessions",
             f"colab new -s {SESSION} --gpu A100 --high-mem", f"colab drivemount -s {SESSION}",
             "00-launcher-drive-mounted.py", f"colab upload -s {SESSION}",
             f"--env QWEN_NOTEBOOK_FILE=/content/{NB_NAME} --env QWEN_ACCESS=ssh", "-step-0.py",
             "-launcher-drive-space.py", "-step-8.py", "--timeout 0 -f", "-- curl", "must still be listed",
             f"-L 127.0.0.1:{box.port}:127.0.0.1:7860", f"colab stop -s {SESSION}"]
    at = [out.index(s) for s in order]
    assert at == sorted(at), order
    assert out.rindex("colab sessions") > out.index("colab stop") and out.rindex("colab usage") > out.index("colab stop")


@pytest.mark.parametrize("mode", ["--stop", "--reconnect"])
def test_dry_run_of_stop_and_reconnect_runs_nothing(tmp_path, mode):
    box = Box(tmp_path)
    box.record(session="qwen-old", status="running", updated="2026-12-20 10:00:00")
    r = box.run("--dry-run", mode, new_run=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert box.calls() == []
    assert "the recorded qwen-old if listed, else the only runtime listed" in r.stdout
    assert "colab stop -s NAME" in r.stdout


@pytest.mark.parametrize("fail, last_before_tail, message", [
    ("new", "colab new", "colab new failed"),
    ("drivemount", "colab drivemount", "colab drivemount failed"),
    ("step:0", "exec:0", "step 0 (the version check) stopped"),
    ("step:8", "exec:8", "step 8) Download and verify the models failed"),
    ("tunnel", "ssh tunnel", "the SSH tunnel did not start"),
])
def test_an_error_in_any_step_stops_the_runtime(tmp_path, fail, last_before_tail, message):
    box = Box(tmp_path)
    r = box.run(FAKE_FAIL=fail)
    assert r.returncode == 1, r.stdout + r.stderr
    assert box.steps()[-4:] == [last_before_tail] + TAIL
    assert box.sessions() == []
    assert message in r.stdout and "Release confirmed" in r.stdout
    if (box.fake / "app.pid").exists():
        assert not alive(int((box.fake / "app.pid").read_text()))


def test_ctrl_c_stops_the_runtime_and_the_app_is_reachable_from_this_computer_only(tmp_path):
    box = Box(tmp_path)
    p, out = box.start()
    box.wait_for(out, "The app is ready")
    with socket.create_connection(("127.0.0.1", box.port), timeout=5):
        pass                                # the local end of the tunnel answers on loopback ...
    ip = lan_ip()
    if ip:                                  # ... and not on this computer's network address
        with pytest.raises(OSError), socket.create_connection((ip, box.port), timeout=2):
            pass
    os.kill(p.pid, signal.SIGINT)          # to the launcher only: it must close the tunnel and the app stream itself
    assert p.wait(60) == 130
    time.sleep(0.2)
    assert box.steps()[-3:] == TAIL and box.sessions() == []
    assert "Release confirmed" in "".join(out)
    for pidfile in ("app.pid", "ssh.pid"):
        assert not alive(int((box.fake / pidfile).read_text()))


def test_a_second_ctrl_c_at_the_terminal_cannot_break_the_release(tmp_path):
    box = Box(tmp_path)
    p, out = box.start(FAKE_STOP_DELAY="1.5")
    box.wait_for(out, "The app is ready")
    os.killpg(p.pid, signal.SIGINT)        # like Ctrl+C at a terminal: the whole process group
    box.wait_for(out, "Ctrl+C is ignored")
    os.killpg(p.pid, signal.SIGINT)        # again, while `colab stop` runs
    assert p.wait(60) == 130
    time.sleep(0.2)
    assert box.sessions() == [] and "Release confirmed" in "".join(out)


def test_sigterm_stops_the_runtime(tmp_path):
    box = Box(tmp_path)
    p, out = box.start()
    box.wait_for(out, "The app is ready")
    p.terminate()
    assert p.wait(60) == 128 + signal.SIGTERM
    time.sleep(0.2)
    assert box.steps()[-3:] == TAIL and box.sessions() == []


def test_a_runtime_that_vanishes_on_the_server_is_reported_and_never_recreated(tmp_path):
    box = Box(tmp_path)
    r = box.run("--max-hours", "0.01", FAKE_VANISH="1.5")
    assert r.returncode == 1, r.stdout + r.stderr
    assert f"The runtime {SESSION} is no longer listed by `colab sessions`. The Colab server released it" in r.stdout
    assert len(box.tunnels()) == 1                  # no new `colab ssh --proxy-mode -s NAME`: it would make a runtime
    steps = box.steps()
    assert steps[-3:] == TAIL and steps[-5:-3] == ["colab sessions", "colab usage"]   # checked and shown, then the end
    assert "colab new" not in steps[steps.index("ssh tunnel"):]
    assert "Release confirmed" in r.stdout and box.sessions() == []
    assert json.loads(box.state_file.read_text())["status"] == "released"


def test_a_dropped_tunnel_is_opened_again_while_the_runtime_is_listed(tmp_path):
    box = Box(tmp_path)
    r = box.run("--max-hours", "0.004", FAKE_TUNNEL_DROP="1")
    assert r.returncode == 0, r.stdout + r.stderr
    steps = box.steps()
    first, second = [i for i, s in enumerate(steps) if s == "ssh tunnel"]
    assert "colab sessions" in steps[first:second]            # listed again before the second ProxyCommand
    assert "opening the tunnel again (1/3)" in r.stdout and "Release confirmed" in r.stdout
    box.assert_colab_ssh_always_named()


def test_a_lost_app_log_stream_is_fine_while_the_app_still_answers(tmp_path):
    box = Box(tmp_path)
    r = box.run("--max-hours", "0.004", FAKE_STREAM_DROP="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "The app's log stream (step 9, colab exec) ended" in r.stdout and "The app still answers" in r.stdout
    assert box.sessions() == []


def test_http_429_on_the_tunnel_retries_with_force(tmp_path):
    box = Box(tmp_path)
    r = box.run("--max-hours", "0.003", FAKE_FAIL="tunnel429")
    assert r.returncode == 0, r.stdout + r.stderr
    proxies = [next(a for a in t if a.startswith("ProxyCommand=")) for t in box.tunnels()]
    assert len(proxies) == 2 and "--force" not in proxies[0] and proxies[1].endswith("--force")


def test_rm_is_passed_to_the_proxy_only_when_asked(tmp_path):
    box = Box(tmp_path)
    r = box.run("--dry-run", "--rm")
    assert f"--proxy-mode -s {SESSION} --rm'" in r.stdout
    assert "--rm" not in box.run("--dry-run").stdout.split("ProxyCommand=")[1].split("'")[0]


def test_a_notebook_that_is_not_the_released_one_stops_before_any_runtime(tmp_path):
    box = Box(tmp_path)
    nb = json.loads(NB_BYTES)
    nb["cells"][0]["source"] = cl.cell_source(nb["cells"][0]) + "\nedited"
    local = tmp_path / "edited.ipynb"
    local.write_text(json.dumps(nb))
    r = box.run("--notebook", str(local))
    assert r.returncode == 2, r.stdout + r.stderr
    assert "is not the released one" in r.stdout
    assert box.steps() == ["colab version", "ssh -V"]


def test_the_same_notebook_from_a_local_file_is_accepted(tmp_path):
    box = Box(tmp_path)
    local = tmp_path / "copy.ipynb"
    local.write_bytes(NB_BYTES)
    r = box.run("--notebook", str(local), "--dry-run")
    assert r.returncode == 0 and box.calls() == []


def test_checks_before_the_runtime_stop_without_making_one(tmp_path):
    box = Box(tmp_path)
    (box.home / ".ssh" / "id_ed25519.pub").unlink()
    r = box.run()
    assert r.returncode == 2 and "ssh-keygen -t ed25519" in r.stdout
    assert "colab new" not in box.steps() and "nothing to stop" in r.stdout


def test_a_busy_local_port_given_with_local_port_stops_before_anything(tmp_path):
    box = Box(tmp_path)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", box.port))
        busy.listen()
        r = box.run()
    assert r.returncode == 2 and f"port {box.port} on this computer (--local-port) is in use" in r.stdout
    assert "colab new" not in box.steps()


def test_a_listed_gpu_runtime_named_with_session_is_used_instead_of_a_new_one(tmp_path):
    box = Box(tmp_path, sessions=["qwen-mine"])
    r = box.run("--session", "qwen-mine", "--max-hours", "0.003")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "colab new" not in box.steps() and "already exists, so it is used" in r.stdout
    assert box.steps()[-3:] == TAIL and box.sessions() == []


def test_a_cpu_runtime_named_with_session_is_refused_and_left_alone(tmp_path):
    box = Box(tmp_path, sessions=["772683"])
    box.write("hardware.json", {"772683": "CPU"})
    r = box.run("--session", "772683")
    assert r.returncode == 2 and "has Hardware: CPU" in r.stdout
    assert "colab stop" not in box.steps() and box.sessions() == ["772683"]


def test_a_notebook_without_the_ssh_mode_is_refused(tmp_path):
    nb = json.loads(NB_BYTES)
    for c in nb["cells"]:
        if cl.cell_source(c).startswith(cl.STEP9):
            c["source"] = "#@title 9) Launch the Gradio app\nprint('old step 9')\n"
    box = Box(tmp_path, json.dumps(nb).encode())
    r = box.run()
    assert r.returncode == 2 and "no SSH access mode" in r.stdout
    assert "colab new" not in box.steps()


# ----- --reconnect and --stop: the name comes from `colab sessions` -----------------------------------------------

def test_reconnect_uses_the_recorded_runtime(tmp_path):
    box = Box(tmp_path, sessions=["qwen-old", "other"])
    box.record(session="qwen-old", status="running", remote_port=7861, updated="2026-12-20 10:00:00")
    r = box.run("--reconnect", "--max-hours", "0.001", new_run=False, FAKE_APP_PORT="7861")
    assert r.returncode == 0, r.stdout + r.stderr
    assert box.steps() == ["colab version", "ssh -V", "colab sessions", "colab ssh", "colab sessions", "ssh tunnel", *TAIL]
    assert "Using qwen-old: the runtime that the launcher recorded" in r.stdout
    assert box.tunnels()[0][box.tunnels()[0].index("-L") + 1].endswith(":127.0.0.1:7861")
    assert box.sessions() == ["other"]       # only the recorded runtime was stopped
    box.assert_colab_ssh_always_named()


def test_reconnect_when_the_recorded_runtime_is_gone_uses_the_only_one_left(tmp_path):
    box = Box(tmp_path, sessions=["qwen-new"])
    box.write("orphans.json", ["m-s-browser-1"])
    (box.fake / "pruned").write_text("1")
    box.record(session="qwen-old", status="running", updated="2026-12-20 10:00:00")
    r = box.run("--reconnect", "--max-hours", "0.001", new_run=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "The recorded runtime qwen-old (last seen 2026-12-20 10:00:00) is no longer listed" in r.stdout
    assert "1 runtime(s) above are shown as [?]" in r.stdout
    assert "Using qwen-new: the only runtime listed that the colab CLI can reconnect to" in r.stdout
    assert box.sessions() == [] and "Other runtimes are still active (1" in r.stdout   # the [?] one is not touched


def test_reconnect_with_several_runtimes_asks_for_a_name(tmp_path):
    box = Box(tmp_path, sessions=["a1", "b2"])
    r = box.run("--reconnect", new_run=False)
    assert r.returncode == 2 and "2 runtimes are listed (a1, b2). Choose one with --session NAME" in r.stdout
    assert box.steps() == ["colab version", "ssh -V", "colab sessions"] and box.sessions() == ["a1", "b2"]


def test_reconnect_with_nothing_listed_never_starts_the_proxy(tmp_path):
    box = Box(tmp_path)
    box.record(session="qwen-old", status="running", updated="2026-12-20 10:00:00")
    r = box.run("--reconnect", new_run=False)
    assert r.returncode == 2 and "there is no runtime to reconnect to" in r.stdout
    assert box.steps() == ["colab version", "ssh -V", "colab sessions"]     # no colab ssh, no proxy, no colab new


def test_stop_finds_the_recorded_runtime(tmp_path):
    box = Box(tmp_path, sessions=["qwen-old", "other"])
    box.record(session="qwen-old", status="running", updated="2026-12-20 10:00:00")
    r = box.run("--stop", new_run=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert box.steps() == ["colab version", "colab sessions", *TAIL] and box.sessions() == ["other"]
    assert "Release confirmed: `colab sessions` no longer lists qwen-old" in r.stdout
    assert json.loads(box.state_file.read_text())["status"] == "released"


def test_stop_with_a_name(tmp_path):
    box = Box(tmp_path, sessions=["a1", "b2"])
    r = box.run("--stop", "--session", "b2", new_run=False)
    assert r.returncode == 0 and box.sessions() == ["a1"]


def test_stop_with_nothing_listed_confirms_with_usage(tmp_path):
    box = Box(tmp_path)
    r = box.run("--stop", new_run=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert box.steps() == ["colab version", "colab sessions", "colab usage"]
    assert "Nothing to stop. `colab usage` shows 0 active assignments" in r.stdout


def test_stop_with_several_runtimes_stops_none(tmp_path):
    box = Box(tmp_path, sessions=["a1", "b2"])
    r = box.run("--stop", new_run=False)
    assert r.returncode == 2 and "colab stop" not in box.steps() and box.sessions() == ["a1", "b2"]


# ----- small parts ----------------------------------------------------------------------------------------------

def test_parse_sessions_and_usage():
    assert cl.parse_sessions("[colab] No active sessions found on server.\n") == []
    out = ("[colab] Pruned 1 stale local session(s).\n"
           "[772683] m-s-usc1b5-2k9gp75w94t8 | Hardware: CPU | Shape: Standard | Variant: DEFAULT\n"
           "[qwen-1] m-s-abc | Hardware: A100 | Shape: High-RAM | Variant: GPU | Status: RUNNING\n"
           "[?] m-s-orphan | Hardware: T4 | Shape: Standard | Variant: GPU\n")
    got = [(s["name"], s["endpoint"], s["hardware"]) for s in cl.parse_sessions(out)]
    assert got == [("772683", "m-s-usc1b5-2k9gp75w94t8", "CPU"), ("qwen-1", "m-s-abc", "A100"), ("?", "m-s-orphan", "T4")]
    assert cl.parse_assignments("Current balance: 4796.32 compute units\nUsage rate: 0.00/hr\nActive assignments: 0") == 0
    assert cl.parse_assignments("Active assignments: 3\n") == 3 and cl.parse_assignments("error") is None


def test_a_busy_default_local_port_is_replaced_by_a_free_one(monkeypatch):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        monkeypatch.setattr(cl, "DEFAULT_LOCAL_PORT", taken)   # stands in for a busy 7860
        port, note = cl.choose_local_port(None)
        assert port != taken and cl.port_free(port) and f"Port {taken} on this computer is in use" in note
        with pytest.raises(cl.PreflightError, match="in use"):
            cl.choose_local_port(taken)
    free = free_port()
    monkeypatch.setattr(cl, "DEFAULT_LOCAL_PORT", free)
    assert cl.choose_local_port(None) == (free, "")


def test_plan_runs_every_code_cell_up_to_step_9_in_order(tmp_path):
    plan = cl.make_plan(NB, tmp_path, "release-v-*", "stop")
    titles = [c.source.splitlines()[0] for c in plan.cells if not c.label.startswith("launcher")]
    expected = []
    for c in NB["cells"]:
        src = cl.cell_source(c)
        if c["cell_type"] == "code":
            if src.startswith(cl.STEP9):
                break
            expected.append(src.splitlines()[0])
    assert titles == expected and plan.step9.source.startswith(cl.STEP9)
    first_code = next(c for c in NB["cells"] if c["cell_type"] == "code")
    assert plan.cells[0].source == cl.cell_source(first_code)     # cells run unchanged
    i7 = next(i for i, c in enumerate(plan.cells) if c.source.startswith(cl.STEP7))
    assert plan.cells[i7 + 1].source == cl.DRIVE_SPACE_CHECK["stop"]
    names = [c.path.name for c in (plan.drive_mounted, *plan.cells, plan.step9)]
    assert names == sorted(names) and len(set(names)) == len(names)


def test_ref_sets_only_the_github_ref_line(tmp_path):
    main = cl.make_plan(NB, tmp_path, "release-v-*", "stop")
    other = cl.make_plan(NB, tmp_path, "a" * 40, "stop")
    changed = [(a.source, b.source) for a, b in zip(main.cells, other.cells) if a.source != b.source]
    assert len(changed) == 1
    old, new = changed[0]
    setting = next(line for line in old.splitlines() if line.startswith("GITHUB_REF ="))
    assert old.replace(setting, "GITHUB_REF = " + repr("a" * 40), 1) == new


def test_settings_cell_checks_the_uploaded_file(tmp_path, monkeypatch, capsys):
    import hashlib
    f = tmp_path / "nb.ipynb"
    f.write_bytes(NB_BYTES)
    cell = cl.run_settings_cell(tmp_path, hashlib.sha256(NB_BYTES).hexdigest())
    monkeypatch.setenv("QWEN_NOTEBOOK_FILE", str(f))
    exec(cell.source, {})  # noqa: S102 -- the launcher's own cell text
    assert "the uploaded notebook is the checked file" in capsys.readouterr().out
    f.write_bytes(NB_BYTES + b" ")
    with pytest.raises(SystemExit, match="not the file that the launcher checked"):
        exec(cell.source, {})  # noqa: S102


def step7_helpers() -> dict:
    """Step 7's Drive helpers (MIN_FREE_GB, CHECK_DRIVE_SPACE, drive_space, drive_room), from the released notebook."""
    src = next(cl.cell_source(c) for c in NB["cells"] if cl.cell_source(c).startswith(cl.STEP7))
    names = ("MIN_FREE_GB", "CHECK_DRIVE_SPACE", "drive_space", "drive_room")
    nodes = [n for n in ast.parse(src).body
             if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in names)
             or (isinstance(n, ast.FunctionDef) and n.name in names)]
    assert len(nodes) == 4
    g: dict = {}
    exec(compile(ast.Module(nodes, []), "step7", "exec"), g)  # noqa: S102 -- the notebook's own text
    return g


def test_drive_space_stop_never_signs_in_and_stops_only_when_drive_is_written(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.colab", None)   # any sign-in attempt would fail loudly
    g = step7_helpers()
    exec(cl.DRIVE_SPACE_CHECK["stop"], g)  # noqa: S102
    assert g["drive_room"](0) == (True, "Drive: nothing to write")
    with pytest.raises(SystemExit, match="STOP \\(SSH launcher\\)"):
        g["drive_room"](1)


def test_drive_space_off_writes_without_a_check(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "google.colab", None)
    g = step7_helpers()
    exec(cl.DRIVE_SPACE_CHECK["off"], g)  # noqa: S102
    ok, note = g["drive_room"](2**30)
    assert ok and "NOT checked" in note
    assert "WARNING (SSH launcher)" in capsys.readouterr().out


# ----- the notebook: step 9's access switch and the intro -----------------------------------------------------------

def step9_source() -> str:
    return next(cl.cell_source(c) for c in NB["cells"] if cl.cell_source(c).startswith(cl.STEP9))


def access_settings(env_value) -> dict:
    tree = ast.parse(step9_source())
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in ("ACCESS", "SHARE", "BIND", "PORT"))
            or (isinstance(n, ast.If) and "ACCESS not in" in ast.unparse(n.test))]
    fake_os = types.SimpleNamespace(environ={} if env_value is None else {"QWEN_ACCESS": env_value})
    g = {"os": fake_os}
    exec(compile(ast.Module(keep, []), "step9", "exec"), g)  # noqa: S102 -- the notebook's own text
    return g


@pytest.mark.parametrize("value, share, bind", [(None, True, "127.0.0.1"), ("https", True, "127.0.0.1"),
                                                ("frame", False, "0.0.0.0"), ("ssh", False, "127.0.0.1")])
def test_access_switch(value, share, bind):
    g = access_settings(value)
    assert (g["ACCESS"], g["SHARE"], g["BIND"]) == (value or "https", share, bind)


def test_unknown_access_value_stops():
    with pytest.raises(SystemExit, match="ACCESS must be"):
        access_settings("public")
    with pytest.raises(SystemExit, match="'share' .a link with no password. was removed"):
        access_settings("share")


def test_the_app_binds_where_access_says_and_never_shares_by_default():
    src = step9_source()
    assert "GRADIO_SERVER_NAME=BIND" in src and "GRADIO_SERVER_NAME='0.0.0.0'" not in src
    assert "BIND = '0.0.0.0' if ACCESS == 'frame' else '127.0.0.1'" in src
    assert "QWEN_SHARE='1' if SHARE else '0'" in src and "SHARE = ACCESS == 'https'" in src
    assert "os.environ.get('QWEN_ACCESS', 'https')" in src


def ready_block() -> ast.Module:
    tree = ast.parse(step9_source())
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "port_open(PORT)" in ast.unparse(n.test)]
    assert len(hits) == 1
    return ast.Module([hits[0]], [])


@pytest.mark.parametrize("access", ["frame", "ssh", "https"])
def test_ready_message_says_where_the_app_is(access, monkeypatch, capsys):
    frames = []
    output = types.ModuleType("google.colab.output")
    output.serve_kernel_port_as_iframe = lambda port, height=None: frames.append(port)
    colab = types.ModuleType("google.colab")
    colab.output = output
    google = types.ModuleType("google")
    google.colab = colab
    for name, mod in {"google": google, "google.colab": colab, "google.colab.output": output}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    bind = "0.0.0.0" if access == "frame" else "127.0.0.1"
    g = {"os": types.SimpleNamespace(environ={"QWEN_LOCAL_PORT": "7861"}), "ACCESS": access, "BIND": bind, "PORT": 7860,
         "shown": False, "port_open": lambda port: True}
    exec(compile(ready_block(), "step9", "exec"), g)  # noqa: S102 -- the notebook's own text
    out = capsys.readouterr().out
    assert g["shown"] is True
    assert f"http://{bind}:7860 in the app log" in out and "INSIDE the Colab machine" in out
    assert frames == ([7860] if access == "frame" else [])
    assert (cl.READY_MARKER in out) == (access == "ssh")
    if access == "ssh":
        assert "http://localhost:7861" in out          # the exact local URL of the tunnel
        m = cl.READY_PORT_RE.search(out)
        assert m and m.groups() == ("127.0.0.1", "7860")  # the launcher reads the port from this line
    if access == "https":
        assert "The https link comes next" in out


def test_intro_puts_the_https_link_first_then_the_ssh_launcher_and_names_files_that_exist():
    intro = cl.cell_source(NB["cells"][0])
    access = intro[intro.index("**Access (only you):**"):]
    assert access.index("`ACCESS = 'https'`") < access.index("colab_ssh_launch.py") < access.index("`ACCESS = 'frame'`")
    assert "`ACCESS = 'share'`" not in access and "QWEN_APP_PASSWORD" in access and "its own browser tab" in access
    assert "`ACCESS = 'ssh'`" in access and "http://0.0.0.0:7860" in access and "inside the Colab machine" in access
    for rel in ("qwen-image-gradio/tools/colab_ssh_launch.py", "qwen-image-gradio/docs/ssh-access.md"):
        assert rel in intro and (ROOT / rel).is_file()
    assert "**Link:**" not in intro and "SHARE = " not in intro


def test_launcher_and_notebook_agree_on_the_marker_and_the_port():
    src = step9_source()
    assert cl.READY_MARKER in src and f"PORT = {cl.REMOTE_PORT}" in src
    assert "QWEN_LOCAL_PORT" in src
