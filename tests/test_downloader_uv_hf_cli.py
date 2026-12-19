"""The LoRA downloader runs the hf CLI through uv, never Colab's own Python; checked on the released notebook's own text.

- No pip, no `huggingface_hub` import: login, file list and downloads all run the command in HF_CLI (step 1 sets it).
- Step 5 lists files with `hf models ls REPO --recursive --json`: dict(path, size, sha256), folders dropped.
- Step 6 runs `hf download` with plain-text output (no progress bars) and stops the whole process group on the stop
  button: killing `uvx` alone leaves `hf` running (checked with uv 0.11 and 0.14).
- Step numbers in titles, headings and "in step N" hints agree.
"""
import ast
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = json.loads((ROOT / (ROOT / "LATEST_NOTEBOOK.txt").read_text().strip()).read_text())
SRC = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in NB["cells"]]
CODE = [s for c, s in zip(NB["cells"], SRC) if c["cell_type"] == "code"]
FALLBACK = "hf_cli = globals().get('HF_CLI') or ['uvx', '--from', 'huggingface_hub@latest', 'hf']"


def step(n: int) -> str:
    hits = [s for s in CODE if re.match(rf"(#@title|#) {n}\) ", s)]
    assert len(hits) == 1, n
    return hits[0]


def functions(src: str, *names: str, **env) -> dict:
    """The named top-level functions of a cell, defined in a namespace that holds `env`."""
    nodes = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in nodes) == sorted(names)
    g = dict(env)
    exec(compile(ast.Module(nodes, []), "cell", "exec"), g)  # noqa: S102 -- the notebook's own text
    return g


def own_steps() -> str:
    """Steps 2-7: this notebook's own cells (steps 0 and 1 are blocks shared with the Gradio notebook)."""
    return "\n".join(step(n) for n in range(2, 8))


def test_nothing_runs_in_colabs_own_python():
    text = own_steps()
    for banned in (r"\bpip install\b", r"^\s*!\s*pip\b", r"^\s*import huggingface_hub\b", r"^\s*from huggingface_hub\b", r"\bHfApi\b"):
        assert not re.search(banned, text, re.MULTILINE), banned


def test_every_hf_command_comes_from_hf_cli():
    text = own_steps()
    assert not re.search(r"""\[\s*['"]hf['"]\s*,""", text)          # no bare ['hf', ...] command
    for n in (4, 5, 6):
        assert FALLBACK in step(n), n
    assert "hf_cli + ['auth', 'whoami'" in step(4)
    assert "hf_cli + ['models', 'ls', repo, '--recursive', '--json']" in step(5)
    assert "cmd = hf_cli + ['download', t['repo']]" in step(6)
    assert step(6).count("rc = hf_run(cmd, t, todo)") == 2 and "subprocess.run(cmd)" not in step(6)
    assert "'--format', 'agent'" in step(6)


def test_titles_headings_and_step_hints_agree():
    seen = []
    for (c, s), (d, t) in zip(zip(NB["cells"], SRC), zip(NB["cells"][1:], SRC[1:])):
        m = re.match(r"#+ (\d+)\) ", s)
        if c["cell_type"] == "markdown" and m and int(m[1]) >= 2 and d["cell_type"] == "code":   # 0 and 1 are shared steps
            assert re.match(rf"(#@title|#) {m[1]}\) ", t), (s, t[:60])
            seen.append(int(m[1]))
    assert seen == [2, 3, 4, 5, 6, 7]
    settings = next(n for n in range(10) if any(re.match(rf"(#@title|#) {n}\) ", x) and "\nMIN_FREE_GB = " in x for x in CODE))
    assert f"lower MIN_FREE_GB in step {settings}." in step(5)
    assert f"EXTRA_URLS in step {settings})" in step(5)
    assert f"`MIN_FREE_GB` (step {settings})" in SRC[0] and f"`CHECK_DRIVE_SPACE = False` in step {settings}" in SRC[0]


LISTING = [{"path": "vae", "tree_id": "t", "last_commit": {}},                                      # a folder
           {"path": "vae/config.json", "size": 591, "blob_id": "b"},                               # small, not LFS
           {"path": "vae/w.safetensors", "size": 19484, "blob_id": "c",
            "lfs": {"size": 19484, "sha256": "89" * 32, "pointer_size": 131}, "xet_hash": "x"}]


def listing_env(stdout="", rc=0, stderr=""):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, rc, stdout, stderr)
    return calls, functions(step(5), "repo_files", subprocess=types.SimpleNamespace(run=run), json=json,
                            hf_cli=["uvx", "--from", "huggingface_hub==2.8.0", "hf"], _listing={})


def test_step5_lists_files_through_the_hf_cli():
    calls, g = listing_env(json.dumps(LISTING))
    files = g["repo_files"]("o/r")
    assert files == [{"path": "vae/config.json", "size": 591, "sha256": None},
                     {"path": "vae/w.safetensors", "size": 19484, "sha256": "89" * 32}]
    assert g["repo_files"]("o/r") is files                                     # one listing per repo per run
    assert calls == [["uvx", "--from", "huggingface_hub==2.8.0", "hf", "models", "ls", "o/r", "--recursive", "--json"]]


def test_step5_stops_with_the_cli_error():
    _, g = listing_env(rc=1, stderr="Error: Model 'o/r' not found.")
    with pytest.raises(SystemExit, match="Model 'o/r' not found"):
        g["repo_files"]("o/r")


def runner(tmp_path, every):
    lines = []
    g = functions(step(6), "size_text", "hf_run", os=os, subprocess=subprocess, time=time, signal=signal,
                  tempfile=tempfile, PROGRESS_EVERY=every, log=lines.append)
    t = {"dest": str(tmp_path / "dest")}
    todo = [{"path": "w.safetensors", "size": 3_000_000}]
    return g["hf_run"], t, todo, lines


FAKE_HF = """
import os, sys, time
dest = sys.argv[1]
part = os.path.join(dest, '.cache/huggingface/download')
os.makedirs(part, exist_ok=True)
print('bars disabled:', os.environ.get('HF_HUB_DISABLE_PROGRESS_BARS'), flush=True)
with open(os.path.join(part, 'x.etag.1234.incomplete'), 'wb') as f:
    f.write(b'w' * 1_000_000); f.flush(); time.sleep(0.8)
    f.write(b'w' * 2_000_000)
os.replace(os.path.join(part, 'x.etag.1234.incomplete'), os.path.join(dest, 'w.safetensors'))
print('path=' + os.path.join(dest, 'w.safetensors'), end='')     # last line without a newline
sys.exit(3)
"""


def test_step6_plain_text_progress_and_hf_output(tmp_path):
    hf_run, t, todo, lines = runner(tmp_path, every=0.25)
    os.makedirs(f"{t['dest']}/.cache/huggingface/download")
    Path(f"{t['dest']}/.cache/huggingface/download/old.etag.abcd.incomplete").write_bytes(b"s" * 5_000_000)  # stale
    assert hf_run([sys.executable, "-c", FAKE_HF, t["dest"]], t, todo) == 3
    assert "     hf: bars disabled: 1" in lines
    assert lines[-1] == f"     hf: path={t['dest']}/w.safetensors"
    progress = [x for x in lines if x.startswith("     ... ")]
    assert progress and all(re.fullmatch(r"     \.\.\. \d+\.\d MB of 3\.0 MB on disk after \d+s", x) for x in progress)
    assert "     ... 1.0 MB of 3.0 MB on disk" in " ".join(progress)         # the partial file, not the stale 5 MB one


LEADER = """
import os, signal, subprocess, sys, time
kid = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)'])
open(sys.argv[1], 'w').write(str(kid.pid))
time.sleep(60)
"""


def gone(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] in "ZX"
    except OSError:
        return True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="process groups + /proc")
def test_step6_stop_button_stops_the_whole_process_group(tmp_path):
    """Like `uvx` -> `hf`: the leader dies on SIGINT, its child ignores SIGINT and must be killed as well."""
    hf_run, t, todo, _ = runner(tmp_path, every=0.2)
    pidfile = tmp_path / "kid.pid"

    def stop(*a):
        raise KeyboardInterrupt
    old = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, 1.5)
        with pytest.raises(KeyboardInterrupt):
            hf_run([sys.executable, "-c", LEADER, str(pidfile)], t, todo)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    kid = int(pidfile.read_text())
    deadline = time.time() + 5
    while not gone(kid) and time.time() < deadline:
        time.sleep(0.1)
    assert gone(kid)
