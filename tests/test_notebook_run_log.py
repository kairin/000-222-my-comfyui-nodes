"""The run log (R6), run from the released notebooks' own cell text in a real IPython shell (text and test cannot drift).

Step 0 of both notebooks starts a log of everything the cells print and every error with its full traceback (also the
notebook's own SystemExit stops and KeyboardInterrupt), on the Colab disk. After the Drive mount, a copy goes to Drive
at the end of every cell and, from the Gradio app step's loop, at most once a minute with one GPU line. The log of an
earlier kernel (a restart or a crash) is kept and copied too.

Each "kernel" below is a separate Python process with IPython's InteractiveShell, so a restart is a new process. With
colab_like=True the shell sends tracebacks to the frontend instead of stdout (as ipykernel and Colab's shell do) and runs
`!` lines through a pty whose output goes through sys.stdout (as google.colab._system_commands does).

IPython is not a dependency of this repo, so add it:
  uv run --no-project --with pytest --with huggingface_hub --with ipython python -m pytest -q -p no:cacheprovider \
      tests/test_notebook_run_log.py
Without IPython the shell tests are skipped and only the text checks run.
"""
import json
import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
START, END = "# --- run log (same in both notebooks) ---\n", "# --- end run log ---\n"


def notebook(pointer: str) -> dict:
    return json.loads((ROOT / (ROOT / pointer).read_text().strip()).read_text())


def text(c: dict) -> str:
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def only(nb: dict, needle: str) -> str:
    hits = [text(c) for c in nb["cells"] if c["cell_type"] == "code" and needle in text(c)]
    assert len(hits) == 1, needle
    return hits[0]


GRADIO = notebook("LATEST_GRADIO_NOTEBOOK.txt")
DOWNLOADER = notebook("LATEST_NOTEBOOK.txt")
NOTEBOOKS = {"gradio": GRADIO, "downloader": DOWNLOADER}
LOCAL_NAME = {"gradio": "qwen_run.log", "downloader": "lora_run.log"}
DRIVE_DIR = {"gradio": "ComfyUI/colab-data/models/_logs", "downloader": "ComfyUI/colab-data/loras/_logs"}


def step0(nb):
    return only(nb, START)


def block(nb):
    s = step0(nb)
    return s[s.index(START): s.index(END) + len(END)]


def mount(nb):
    return only(nb, "drive.mount('/content/drive')")


def app_step(nb):
    return only(nb, "if globals().get('run_log'): run_log.tick(busy=bool(line))")


# ---------------------------------------------------------------- the text


def test_the_block_is_the_same_in_both_notebooks_and_starts_step_0():
    assert block(GRADIO) == block(DOWNLOADER)
    for which, nb in NOTEBOOKS.items():
        s = step0(nb)
        assert s.startswith("#@title 0) Check this notebook is the GitHub version")
        assert s.count(START) == 1 and s.count(END) == 1
        before, after = s.split(START)
        # the per-notebook settings sit outside the block, before it; the version check comes after it
        assert f"RUN_LOG_FILE = '/content/{LOCAL_NAME[which]}'" in before
        assert f"RUN_LOG_COPY = '/content/drive/MyDrive/{DRIVE_DIR[which]}/run-{{start}}.log'" in before
        assert after.index(END) < after.index("GITHUB_REF = 'release-v-*'") < after.index("raise SystemExit(")
        # the very top of step 0: its #@title line, the two settings, the block; then step 0's own lines
        assert [line.split(" = ")[0] for line in before.splitlines()[1:]] == ["RUN_LOG_FILE", "RUN_LOG_COPY"]
        assert after.split(END)[1].startswith("# Run this first, before mounting Drive.")


def test_the_drive_mount_turns_on_the_copy_and_the_app_loop_ticks():
    for nb in NOTEBOOKS.values():
        m = mount(nb)
        assert m.index("drive.mount('/content/drive')") < m.index("run_log.use_drive()")
        assert "if globals().get('run_log') and os.path.isdir('/content/drive/MyDrive'): run_log.use_drive()" in m
    s9 = app_step(GRADIO)
    loop = s9[s9.index("    while True:\n"): s9.index("finally:")]
    assert "        if globals().get('run_log'): run_log.tick(busy=bool(line))" in loop
    assert "print('app stopped, exit code', proc.returncode)" in s9      # the app's exit code reaches the log
    assert "stderr=subprocess.STDOUT" in s9                              # and so does its stderr (tracebacks)


def test_the_drive_copy_stays_in_the_notebooks_own_drive_folder():
    for which, nb in NOTEBOOKS.items():
        copy = re.search(r"RUN_LOG_COPY = '([^']*)'", step0(nb)).group(1)
        assert copy.startswith(f"/content/drive/MyDrive/{DRIVE_DIR[which]}/")


# ---------------------------------------------------------------- a real IPython shell

KERNEL = textwrap.dedent(r'''
    import codecs, json, os, pty, subprocess, sys
    from IPython.core.interactiveshell import InteractiveShell
    spec = json.load(open(sys.argv[1]))
    sh = InteractiveShell.instance()
    if spec['colab_like']:
        def system(cmd):    # like google.colab._system_commands: a pty, and its output goes through sys.stdout
            parent, child = pty.openpty()
            p = subprocess.Popen(cmd, shell=True, executable='/bin/bash', stdin=subprocess.DEVNULL, stdout=child,
                                 stderr=child, close_fds=True)
            os.close(child)
            dec = codecs.getincrementaldecoder('utf-8')(errors='replace')
            while True:
                try: data = os.read(parent, 64)
                except OSError: break
                if not data: break
                sys.stdout.write(dec.decode(data))
            os.close(parent); p.wait(); sys.stdout.flush()
        sh.system = system
        sh._showtraceback = lambda etype, evalue, stb: None   # like ipykernel: the traceback goes to the frontend, not stdout
    for cell in spec['cells']:
        sh.run_cell(cell, store_history=True)
''')

FAKE_GPU = "#!/bin/sh\necho '0, 1234, 40960, 7'\n"


class Colab:
    """Paths of one fake Colab machine: /content and the mounted Drive, in a temp dir."""

    def __init__(self, tmp: Path, which: str = "gradio"):
        self.tmp, self.which, self.nb = tmp, which, NOTEBOOKS[which]
        self.content, self.mydrive, self.bin = tmp / "content", tmp / "MyDrive", tmp / "bin"
        for d in (self.content, self.mydrive, self.bin, tmp / "ipython"):
            d.mkdir(exist_ok=True)
        (self.bin / "nvidia-smi").write_text(FAKE_GPU)
        (self.bin / "nvidia-smi").chmod(0o755)
        self.log = self.content / LOCAL_NAME[which]
        self.drive_logs = self.mydrive / DRIVE_DIR[which]
        self.runs = 0

    def patch(self, cell: str) -> str:
        return cell.replace("/content/drive/MyDrive", str(self.mydrive)).replace("'/content/", f"'{self.content}/")

    @property
    def step0(self):
        # Step 0's release check has separate browser and CLI tests. Exercise the
        # real logging block here with a verified release and no network.
        return self.patch(step0(self.nb).split("GITHUB_REF = 'release-v-*'")[0] + "NOTEBOOK_VERIFIED = True")

    @property
    def mount(self):
        return self.patch(mount(self.nb))

    def kernel(self, *cells, colab_like=True, env=None):
        self.runs += 1
        spec = self.tmp / f"spec{self.runs}.json"
        spec.write_text(json.dumps({"colab_like": colab_like, "cells": list(cells)}))
        e = dict(os.environ, PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}", IPYTHONDIR=str(self.tmp / "ipython"),
                 PYTHONUNBUFFERED="1", **(env or {}))
        k = self.tmp / "kernel.py"
        k.write_text(KERNEL)
        return subprocess.run([sys.executable, str(k), str(spec)], capture_output=True, text=True, env=e, timeout=120, check=False)

    def drive_copies(self):
        return sorted(self.drive_logs.glob("run-*.log"))


def start_of(log: str) -> str:
    return re.match(r"run log start (\d{8}T\d{6}Z) \(UTC\)", log).group(1)


@pytest.fixture
def ipython():
    pytest.importorskip("IPython")


@pytest.mark.parametrize("which", ["gradio", "downloader"])
def test_a_session_logs_every_cell_and_every_error_and_copies_to_drive(tmp_path, ipython, which):
    c = Colab(tmp_path, which)
    guard = c.mount.splitlines()[1]
    assert guard.startswith("if globals().get('NOTEBOOK_VERIFIED') is not True: raise SystemExit(")
    r = c.kernel(
        c.step0,
        c.mount,
        "print('hello from a cell')",
        "!printf 'from a shell line\\n'; for i in 1 2 3 4 5; do printf '\\rshell progress %s/5' $i; done; echo",
        "import sys\nfor i in range(1001): sys.stdout.write(f'\\rpython progress {i / 10:.0f}%')\nprint()\nprint('\\x1b[31mred\\x1b[0m')",
        "1/0",
        "NOTEBOOK_VERIFIED = False",
        c.mount,                                            # the notebook's own stop: SystemExit from the guard line
        "NOTEBOOK_VERIFIED = True",
        "raise KeyboardInterrupt",                          # what the stop button raises
        "def broken(:",
        c.step0,                                            # step 0 again: no second tee, no second log
        "print('after the rerun')",
        "import shutil\n_cf = shutil.copyfile\ndef _no(*a, **k): raise OSError(107, 'Transport endpoint is not connected')\n"
        "shutil.copyfile = _no\nprint('drive copy broken')",
        "print('still running')",
        "shutil.copyfile = _cf\nprint('drive copy works again')",
        "run_log.tick()",                                   # one GPU line (fake nvidia-smi)
        "_w = shutil.which\nshutil.which = lambda n, *a, **k: None if n == 'nvidia-smi' else _w(n, *a, **k)\n"
        "run_log.last_tick = 0\nrun_log.tick()\nshutil.which = _w",   # no nvidia-smi: no GPU line
    )
    assert r.returncode == 0, r.stderr
    log = c.log.read_text()
    print(log)
    lines = log.splitlines()
    # the cell output is still there (the tee also writes to the original streams)
    assert "hello from a cell" in r.stdout and "from a shell line" in r.stdout and "after the rerun" in r.stdout
    assert f"run log: {c.log} on the Colab disk" in r.stdout
    start = start_of(log)
    assert f"run log copy on Drive: {c.drive_logs}/run-{start}.log (updated after every cell)" in r.stdout
    assert f"run log: {c.log} (on since {start}, UTC)" in r.stdout                    # the rerun of step 0
    # each cell: its first line and UTC start time, and its end
    starts = [ln for ln in lines if ln.startswith("=== CELL START ")]
    ends = [ln for ln in lines if ln.startswith("=== CELL END ")]
    assert len(starts) == len(ends) == 18
    assert re.fullmatch(r"=== CELL START \d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC \| #@title 0\) Check this notebook is the GitHub version "
                        r"\(run this first\) ===", starts[0])
    assert re.search(r"\| #@title \d\) Mount Google Drive ===$", starts[1])
    assert re.fullmatch(r"=== CELL END .* UTC \| ok \| \d+\.\d s ===", ends[0])
    # every printed line once, also after step 0 ran again
    for s in ("hello from a cell", "from a shell line", "after the rerun", "still running", "red"):
        assert lines.count(s) == 1, s
    # progress bars: only the last state, and no \r or colour codes in the file
    assert lines.count("shell progress 5/5") == 1 and not any("progress 4/5" in ln for ln in lines)
    assert lines.count("python progress 100%") == 1 and sum("python progress" in ln for ln in lines) == 1
    assert "\r" not in log and "\x1b" not in log
    # errors: the full traceback, and the cell's end says ERROR
    tracebacks = log.split("=== ERROR ")[1:]
    assert len(tracebacks) == 4
    assert "Traceback (most recent call last)" in tracebacks[0] and "1/0" in tracebacks[0]
    assert "ZeroDivisionError: division by zero" in tracebacks[0]
    assert "raise SystemExit('STOP: step 0 found that this notebook is not the GitHub version" in tracebacks[1]
    assert "SystemExit: STOP: step 0 found that this notebook is not the GitHub version." in tracebacks[1]
    assert "KeyboardInterrupt" in tracebacks[2]
    assert "SyntaxError" in tracebacks[3] and "def broken(:" in tracebacks[3]
    errors = [e.split(" | ")[1] for e in ends if " | ERROR" in e]
    assert errors[:3] == ["ERROR ZeroDivisionError: division by zero",
                          "ERROR SystemExit: STOP: step 0 found that this notebook is not the GitHub version. Reload it from GitHub.",
                          "ERROR KeyboardInterrupt"]
    assert len(errors) == 4 and errors[3].startswith("ERROR SyntaxError")
    # a failed Drive copy: one warning, the cells go on
    assert lines.count("run log: could not copy the log to Drive (OSError: [Errno 107] Transport endpoint is not connected); "
                       f"it is still on the Colab disk: {c.log}") == 1
    assert r.stderr.count("run log: could not copy the log to Drive") == 1
    assert all(e.split(" | ")[1] == "ok" for e in ends[11:])
    # GPU: one line from the fake nvidia-smi, none without it
    assert [ln for ln in lines if ln.startswith("--- GPU")] == [ln for ln in lines if re.fullmatch(
        r"--- GPU 0 \d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC: 1234 / 40960 MiB used, 7 % busy", ln)]
    assert sum(ln.startswith("--- GPU") for ln in lines) == 1
    # the kernel's exit is logged, and the Drive copy is the whole log
    assert lines[-1].startswith("=== KERNEL EXIT ")
    assert [p.name for p in c.drive_copies()] == [f"run-{start}.log"]
    assert c.drive_copies()[0].read_text() == log
    assert list(c.content.iterdir()) == [c.log]                                # one log file: the rerun made no second one


def test_a_plain_shell_that_prints_tracebacks_itself_logs_each_once(tmp_path, ipython):
    c = Colab(tmp_path)
    r = c.kernel(c.step0, "1/0", "raise SystemExit('stop here')", "print('done')", colab_like=False)
    assert r.returncode == 0, r.stderr
    log = c.log.read_text()
    assert log.count("Traceback (most recent call last)") == 2      # the shell printed them too, but they are logged once
    out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", r.stdout)
    assert "ZeroDivisionError" in out and "division by zero" in out   # and the cell output still shows them
    assert "SystemExit: stop here" in log and "done" in log.splitlines()


@pytest.mark.parametrize("how", ["SIGKILL", "SIGSEGV"])
def test_the_log_of_a_kernel_that_died_is_kept_and_copied_to_drive(tmp_path, ipython, how):
    c = Colab(tmp_path)
    die = ("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)" if how == "SIGKILL"   # like the out-of-memory killer
           else "import faulthandler\nfaulthandler._sigsegv()")                         # a crash inside the kernel
    r1 = c.kernel(c.step0, c.mount, "print('before the crash')", f"print('last words')\n{die}")
    assert r1.returncode in (-9, -11), (r1.returncode, r1.stderr)
    first = c.log.read_text()
    s1 = start_of(first)
    on_drive = (c.drive_logs / f"run-{s1}.log").read_text()
    assert "before the crash" in on_drive and "last words" not in on_drive   # the crashed cell never ended: no copy yet
    if how == "SIGSEGV":
        assert "Fatal Python error: Segmentation fault" in first             # faulthandler wrote the crash to the log
    time.sleep(1.1)                                                          # a new start time for the next kernel
    r2 = c.kernel(c.step0, c.mount, "print('second kernel')")
    assert r2.returncode == 0, r2.stderr
    kept = c.content / f"qwen_run-{s1}.log"
    assert f"run log: the log of an earlier kernel is kept as {kept} (it goes to Drive too)" in r2.stdout
    assert f"and the log of an earlier kernel: {kept} -> {c.drive_logs}/run-{s1}.log" in r2.stdout
    assert kept.read_text() == first and "last words" in first
    second = c.log.read_text()
    s2 = start_of(second)
    assert s2 != s1 and "second kernel" in second and "last words" not in second
    assert [p.name for p in c.drive_copies()] == sorted([f"run-{s1}.log", f"run-{s2}.log"])
    assert (c.drive_logs / f"run-{s1}.log").read_text() == first             # now complete on Drive
    assert (c.drive_logs / f"run-{s2}.log").read_text() == second


FAKE_APP = textwrap.dedent('''
    import os, sys, time
    print('* Running on local URL:  http://127.0.0.1:7860', flush=True)
    time.sleep(0.3)
    print('Traceback (most recent call last):', file=sys.stderr)
    print('  File "/content/app/app.py", line 71, in load', file=sys.stderr)
    print('    pipe.to("cuda")', file=sys.stderr)
    print('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB.', file=sys.stderr, flush=True)
    time.sleep(2.0)                      # the step's loop copies the log to Drive meanwhile (every 0.2 s in this test, but
                                         # an idle loop runs once a second: it waits up to 1 s for an app line)
    copies = [os.path.join(d, f) for d, _, fs in os.walk(os.environ['DRIVE_LOGS']) for f in fs]
    print('drive copy has the error:', any('CUDA out of memory' in open(p).read() for p in copies), flush=True)
    sys.exit(3)
''')


def test_the_app_step_logs_the_apps_errors_its_exit_code_and_gpu_lines(tmp_path, ipython):
    c = Colab(tmp_path)
    (tmp_path / "fake_app.py").write_text(FAKE_APP)
    s9 = app_step(GRADIO)
    loop = s9[s9.index("try:\n    while True:\n"):]                  # the step's own loop, from the released notebook
    setup = textwrap.dedent(f'''
        import os, sys, queue, subprocess, threading
        PORT = 7860
        def port_open(port): return False
        proc = subprocess.Popen([sys.executable, {str(tmp_path / "fake_app.py")!r}], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        lines = queue.Queue()
        def pump():
            for line in proc.stdout: lines.put(line)
            lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        ACCESS = 'https'
        linked = False
        shown = True
        run_log.every = 0.2
    ''')
    r = c.kernel(c.step0, c.mount, setup, loop, env={"DRIVE_LOGS": str(c.drive_logs)})
    assert r.returncode == 0, r.stderr
    log = c.log.read_text()
    print(log)
    lines = log.splitlines()
    i = lines.index("Traceback (most recent call last):")
    assert lines[i: i + 4] == ["Traceback (most recent call last):", '  File "/content/app/app.py", line 71, in load',
                               '    pipe.to("cuda")', "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB."]
    assert "drive copy has the error: True" in lines                 # tick() copied it to Drive while the app ran
    assert "app stopped, exit code 3" in lines
    assert sum(ln.startswith("--- GPU 0 ") and ln.endswith(": 1234 / 40960 MiB used, 7 % busy") for ln in lines) >= 3
    assert "app stopped, exit code 3" in r.stdout                    # still in the cell output too
    # the app stopped by itself with an error, so the step fails (an error in the log, not a quiet "done")
    assert "SystemExit: FAILED: the app stopped by itself with exit code 3." in log
    assert re.search(r"=== CELL END .* \| ERROR SystemExit: FAILED: the app stopped by itself with exit code 3\.", log)
