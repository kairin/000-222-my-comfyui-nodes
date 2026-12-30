"""The tool check (step 1) and the app's uv environment (Gradio step 6), run from the released notebook cells themselves.

- No venv and no pip in the Gradio notebook: the app, the VAE converter and its strict-load check start with UV_APP, the
  uv command that step 6 defines (uvx = uv tool run, an isolated environment in uv's cache).
- The tool check is ONE block, the same in both notebooks, between two marker lines. It runs here against stub tools
  (uv, uvx, git, curl, nvidia-smi as small shell scripts), so its output and its stops are checked without a network.
- Step 6 runs here against a stub uv / uvx: which torch build it asks for, the command it hands to steps 8 and 9, and when
  it stops.
"""
import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
START, END = "# --- tool check (same in both notebooks) ---\n", "# --- end tool check ---\n"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the stub tools are POSIX shell scripts")


def notebook(pointer: str) -> dict:
    return json.loads((ROOT / (ROOT / pointer).read_text().strip()).read_text())


def text(c: dict) -> str:
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def code_cells(nb: dict) -> list[str]:
    return [text(c) for c in nb["cells"] if c["cell_type"] == "code"]


def cell(nb: dict, title: str) -> str:
    hits = [s for s in code_cells(nb) if s.startswith(title)]
    assert len(hits) == 1, title
    return hits[0]


GRADIO = notebook("LATEST_GRADIO_NOTEBOOK.txt")
DOWNLOADER = notebook("LATEST_NOTEBOOK.txt")


def tool_cell(nb: dict) -> str:
    hits = [s for s in code_cells(nb) if START in s]
    assert len(hits) == 1
    return hits[0]


def block(nb: dict) -> str:
    s = tool_cell(nb)
    assert s.count(START) == 1 and s.count(END.rstrip("\n")) == 1
    return s[s.index(START):s.index(END.rstrip("\n")) + len(END.rstrip("\n"))]


def settings(nb: dict, **replace) -> dict:
    """The cell's own lines before the block (title, step-0 guard, per-notebook settings), executed."""
    head = tool_cell(nb).split(START)[0]
    for old, new in replace.items():
        assert head.count(old) == 1
        head = head.replace(old, new)
    g: dict = {"NOTEBOOK_VERIFIED": True}
    exec(compile(head, "settings", "exec"), g)  # noqa: S102 -- the notebook's own text
    return g


# ---------------------------------------------------------------------------------------------------- no venv, no pip

def test_no_venv_and_no_pip_in_the_gradio_notebook():
    code = "\n".join(code_cells(GRADIO))
    for banned in ("uv venv", "VENV", "/content/venv", "--system-site-packages", "pip install", "venv_convert",
                   "venv_strict_check"):
        assert banned not in code, banned
    # Colab's own Python imports none of the app's packages (they are imported only inside the uv environment)
    for src in code_cells(GRADIO):
        for node in ast.walk(ast.parse(src)):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not [n for n in names if n.split(".")[0] in ("torch", "torchvision", "diffusers", "transformers", "gradio")], names


def test_steps_8_and_9_run_through_the_command_from_step_6():
    s6, s8, s9 = cell(GRADIO, "#@title 6)"), cell(GRADIO, "#@title 8)"), cell(GRADIO, "#@title 9)")
    assert "\nUV_APP = [*UVX, '--torch-backend', TORCH_BACKEND, '--python', sys.executable, '--with-requirements', REQS, 'python']\n" in s6
    assert "ml.uv_convert(UV_APP, CONVERTER)" in s8 and "ml.uv_strict_check(UV_APP)" in s8
    assert "proc = subprocess.Popen([*UV_APP, 'app.py']," in s9
    # a download-only run stops before the app starts, and before it reads MODEL_DIR (step 8 does not set it then)
    stop = s9.index("if globals().get('DOWNLOAD_ONLY'):")
    assert stop < s9.index("MODEL_DIR") and stop < s9.index("subprocess.Popen(")


def test_the_app_requirements_are_the_local_project_dependencies_unpinned():
    tree = ast.parse(cell(GRADIO, "#@title 6)"))
    reqs = next(n.value.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "REQUIREMENTS")
    lines = [line.strip() for line in reqs.splitlines() if line.strip()]
    assert "diffusers @ git+https://github.com/huggingface/diffusers" in lines   # QwenImage21Pipeline
    assert not any("==" in line for line in lines)                              # the newest versions each session
    name = lambda r: re.match(r"[A-Za-z0-9_.-]+", r).group(0).lower()
    project = tomllib.loads((ROOT / "qwen-image-gradio" / "pyproject.toml").read_text())["project"]["dependencies"]
    assert sorted(map(name, lines)) == sorted(map(name, project))


# ---------------------------------------------------------------------------------------------------------- tool check

def test_the_tool_check_is_the_same_block_in_both_notebooks():
    assert block(GRADIO) == block(DOWNLOADER)
    assert "GPU_INFO, HF_CLI, UVX = check_tools(NEED_GPU, NO_GPU_HINT, FETCHED_LATER)" in block(GRADIO)
    assert "APP" not in block(GRADIO) and "app.py" not in block(GRADIO)       # nothing Gradio-specific inside the block


def test_the_downloader_never_needs_a_gpu_and_gradio_only_with_download_only_false():
    # A CPU runtime does not stop the Gradio notebook: DOWNLOAD_ONLY = 'auto' (the default) makes it a download-only run.
    assert settings(DOWNLOADER)["NEED_GPU"] is False
    g = settings(GRADIO)
    assert g["DOWNLOAD_ONLY"] == "auto" and g["NEED_GPU"] is False and "DOWNLOAD_ONLY = 'auto'" in g["NO_GPU_HINT"]
    assert settings(GRADIO, **{"\nDOWNLOAD_ONLY = 'auto'": "\nDOWNLOAD_ONLY = True"})["NEED_GPU"] is False
    assert settings(GRADIO, **{"\nDOWNLOAD_ONLY = 'auto'": "\nDOWNLOAD_ONLY = False"})["NEED_GPU"] is True
    with pytest.raises(SystemExit, match=r"DOWNLOAD_ONLY \(step 1\) must be 'auto', True or False, not 'yes'"):
        settings(GRADIO, **{"\nDOWNLOAD_ONLY = 'auto'": "\nDOWNLOAD_ONLY = 'yes'"})
    dl = [c for c in DOWNLOADER["cells"] if c.get("id") in ("cell-tools-md", "cell-tools")]
    assert [c["cell_type"] for c in dl] == ["markdown", "code"]
    assert text(dl[1]).startswith('#@title 1) Check the tools { display-mode: "form" }\n')
    ids = [c.get("id") for c in DOWNLOADER["cells"]]
    assert ids.index("cell-tools-md") == ids.index("cell-check") + 1


# What `hf version` prints, as seen with hf 2.8.0 and 1.33.0 outside an AI agent (on Colab): the plain output has the
# version on its SECOND line (a live Colab run stopped on that: the check read only the first line); with --format json
# it is one JSON line. (Inside an AI agent, hf prints `version=X` instead, so a local run alone does not show this.)
HF_VERSION_OUTPUT = ('case "$*" in *"--format json"*) echo \'{"version": "VERSION"}\';;\n'
                     '  *) printf \'\\033[32m\\342\\234\\223 hf version\\033[0m\\n  version: VERSION\\n\';; esac\n')


def stub(path: Path, body: str) -> None:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


@pytest.fixture
def tools(tmp_path, monkeypatch):
    """A PATH with stub tools only. `colab` holds the preinstalled uv / hf; the fake installer (curl) puts the 'latest'
    uv and uvx into $UV_UNMANAGED_INSTALL. Returns a function that adds or removes a stub."""
    home, sbin, colab = tmp_path / "home", tmp_path / "bin", tmp_path / "colab"
    for d in (home, sbin, colab):
        d.mkdir()
    for name in ("sh", "env", "mkdir", "chmod", "cat"):
        os.symlink(next(p for p in (f"/bin/{name}", f"/usr/bin/{name}") if os.path.exists(p)), sbin / name)
    # Like astral's install.sh: UV_INSTALL_DIR wins, then CARGO_DIST_FORCE_INSTALL_DIR, then UV_UNMANAGED_INSTALL.
    latest = ('d="${UV_INSTALL_DIR:-${CARGO_DIST_FORCE_INSTALL_DIR:-$UV_UNMANAGED_INSTALL}}"\n'
              'mkdir -p "$d"\n'
              'printf \'#!/bin/sh\\necho "uv 9.0.0 (fake latest)"\\n\' > "$d/uv"\n'
              'cat > "$d/uvx" <<\'UVX\'\n#!/bin/sh\n' + HF_VERSION_OUTPUT.replace("VERSION", "9.9.9") + 'UVX\n'
              'chmod +x "$d/uv" "$d/uvx"\n')
    scripts = {
        sbin / "git": 'echo "git version 2.34.1"\n',
        sbin / "curl": ('case "$1" in --version) echo "curl 7.81.0 (fake)";; *) cat <<\'EOF\'\n' + latest + "EOF\n;; esac\n"),
        sbin / "nvidia-smi": ('case "$1" in --query-gpu*) echo "NVIDIA A100-SXM4-40GB, 580.95.05, 40960";;\n'
                              '*) echo "| NVIDIA-SMI 580.95.05   Driver Version: 580.95.05   CUDA Version: 13.0 |";; esac\n'),
        colab / "uv": 'echo "uv 0.13.17 (colab)"\n',
        colab / "uvx": HF_VERSION_OUTPUT.replace("VERSION", "9.9.9"),
        colab / "hf": HF_VERSION_OUTPUT.replace("VERSION", "1.33.0"),
    }
    for p, body in scripts.items():
        stub(p, body)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{sbin}{os.pathsep}{colab}")

    def change(name, body=None, where=sbin):
        if body is None:
            (where / name).unlink()
        else:
            stub(where / name, body)
    change.home = home
    return change


def run_block(nb=GRADIO, need_gpu=True, hint="(hint)") -> dict:
    g = {"NEED_GPU": need_gpu, "NO_GPU_HINT": hint, "FETCHED_LATER": ["(later)"]}
    exec(compile(block(nb), "tool check", "exec"), g)  # noqa: S102 -- the notebook's own text
    return g


def test_all_tools_found_with_a_gpu(tools, capsys):
    g = run_block()
    out = capsys.readouterr().out
    local_bin = str(tools.home / ".local" / "bin")
    assert g["GPU_INFO"] == {"name": "NVIDIA A100-SXM4-40GB", "count": 1, "driver": "580.95.05", "cuda": "13.0", "memory_gib": 40.0}
    assert g["HF_CLI"] == ["uvx", "--from", "huggingface_hub==9.9.9", "hf"] and g["UVX"] == ["uvx"]
    assert os.environ["PATH"].split(os.pathsep)[0] == local_bin            # the latest uv comes first
    assert f"{local_bin}/uv  uv 9.0.0 (fake latest)" in out
    assert "uv 0.13.17 (colab)  (preinstalled; not used" in out and "huggingface_hub 1.33.0  (preinstalled; not used" in out
    assert "huggingface_hub 9.9.9  (HF_CLI)" in out and "MISSING" not in out
    for line in ("git version 2.34.1", "curl 7.81.0", "(later)", "driver 580.95.05 | CUDA 13.0", "memory 40.0 GiB", "Tool check passed."):
        assert line in out
    run_block()                                                             # a second run: same PATH, no second fetch
    assert os.environ["PATH"].split(os.pathsep).count(local_bin) == 1


def test_the_latest_uv_goes_to_local_bin_even_when_the_runtime_sets_an_install_dir(tools, capsys, monkeypatch):
    # As on Colab: the installer would prefer these over UV_UNMANAGED_INSTALL and replace the runtime's own uv.
    colab = Path(os.environ["PATH"].split(os.pathsep)[-1])
    monkeypatch.setenv("UV_INSTALL_DIR", str(colab))
    monkeypatch.setenv("CARGO_DIST_FORCE_INSTALL_DIR", str(colab))
    g = run_block()
    out = capsys.readouterr().out
    local_bin = tools.home / ".local" / "bin"
    assert (local_bin / "uv").is_file() and f"{local_bin}/uv  uv 9.0.0 (fake latest)" in out
    assert "uv 0.13.17 (colab)" in (colab / "uv").read_text()          # the runtime's own uv is left alone
    assert "WARNING: this is not the latest uv" not in out
    assert g["HF_CLI"] == ["uvx", "--from", "huggingface_hub==9.9.9", "hf"]


def test_hf_version_is_read_from_its_json_not_from_the_first_line_of_its_plain_output(tools):
    # The plain output starts with "✓ hf version" (no number); the check must not depend on it.
    g = run_block()
    assert g["HF_CLI"][2] == "huggingface_hub==9.9.9"
    plain = subprocess.run(["uvx", "--from", "huggingface_hub@latest", "hf", "version"],
                           capture_output=True, text=True, check=False).stdout
    assert plain.splitlines()[0].endswith("hf version\x1b[0m") and "version: 9.9.9" in plain.splitlines()[1]


def test_no_gpu_stops_only_where_a_gpu_is_needed(tools, capsys):
    tools("nvidia-smi")
    with pytest.raises(SystemExit, match=r"no GPU: Runtime > Change runtime type > A100 GPU.*DOWNLOAD_ONLY = 'auto'"):
        run_block(need_gpu=True, hint=settings(GRADIO)["NO_GPU_HINT"])
    assert run_block(need_gpu=settings(GRADIO)["NEED_GPU"])["GPU_INFO"] is None   # Gradio's default: no stop
    g = run_block(nb=DOWNLOADER, need_gpu=settings(DOWNLOADER)["NEED_GPU"])
    assert g["GPU_INFO"] is None and "none (no nvidia-smi: a CPU runtime)" in capsys.readouterr().out


def test_a_gpu_without_a_memory_figure(tools):
    tools("nvidia-smi", 'case "$1" in --query-gpu*) echo "NVIDIA GB10, 580.196.07, [N/A]";; *) echo "CUDA Version: 13.0";; esac\n')
    assert run_block()["GPU_INFO"]["memory_gib"] is None


def test_missing_git_says_what_to_do(tools):
    tools("git")
    with pytest.raises(SystemExit, match=r"git: run  !apt-get -qq install -y git"):
        run_block()


def test_without_curl_colabs_uv_is_used_with_a_warning(tools, capsys):
    tools("curl")
    g = run_block()
    out = capsys.readouterr().out
    assert "WARNING: this is not the latest uv" in out and "uv 0.13.17 (colab)" in out
    assert g["HF_CLI"] == ["uvx", "--from", "huggingface_hub==9.9.9", "hf"]


def test_no_uv_at_all_stops(tools):
    tools("curl")
    for name in ("uv", "uvx"):
        tools(name, where=Path(os.environ["PATH"].split(os.pathsep)[-1]))
    with pytest.raises(SystemExit, match=r"uv: not found, and the latest could not be fetched"):
        run_block()


def test_hf_cli_failure_stops(tools):
    tools("curl", 'case "$1" in --version) echo "curl 7.81.0";; *) exit 22;; esac\n')   # no latest uv: Colab's is used
    tools("uvx", 'echo "error: no network" >&2; exit 2\n', where=Path(os.environ["PATH"].split(os.pathsep)[-1]))
    with pytest.raises(SystemExit, match=r"hf CLI: uvx could not run the latest hf CLI"):
        run_block()


# -------------------------------------------------------------------------------------------------------------- step 6

@pytest.fixture
def fake_uv(tmp_path, monkeypatch):
    """Stub uv (pip compile writes a pins file) and uvx (prints a CHECK line); every call is logged."""
    log, sbin = tmp_path / "calls.log", tmp_path / "bin"
    sbin.mkdir()
    record = "for a in \"$@\"; do printf '%s\\037' \"$a\"; done >> \"$LOG\"; printf '\\036' >> \"$LOG\"\n"
    stub(sbin / "uv", record + 'out=""; prev=""\nfor a in "$@"; do [ "$prev" = "--output-file" ] && out="$a"; prev="$a"; done\n'
                      '[ -n "$out" ] && printf \'torch==2.16.0+fake\\ndiffusers @ git+https://github.com/huggingface/diffusers@abc\\n\' > "$out"\n'
                      'exit ${FAKE_COMPILE_EXIT:-0}\n')
    stub(sbin / "uvx", record + 'echo "torch 2.16.0+fake"\necho "CHECK {\\"cuda\\": ${FAKE_CUDA:-false}, \\"leak\\": ${FAKE_LEAK:-[]}}"\n')
    monkeypatch.setenv("LOG", str(log))
    monkeypatch.setenv("PATH", f"{sbin}{os.pathsep}/usr/bin{os.pathsep}/bin")
    app = tmp_path / "app"
    app.mkdir()

    def run(gpu=None, **env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        log.write_text("")
        g = {"NOTEBOOK_VERIFIED": True, "APP": str(app), "GPU_INFO": gpu, "UVX": ["uvx"]}
        try:
            exec(compile(cell(GRADIO, "#@title 6)"), "step 6", "exec"), g)  # noqa: S102 -- the notebook's own text
        finally:
            g["calls"] = [c.split("\x1f")[:-1] for c in log.read_text().split("\x1e") if c]
        return g

    return run


A100 = {"name": "NVIDIA A100-SXM4-40GB", "count": 1, "driver": "580.95.05", "cuda": "13.0", "memory_gib": 40.0}


def test_step6_without_a_gpu_asks_for_the_cpu_build(fake_uv, capsys):
    g = fake_uv(None)
    compile_call, check_call = g["calls"]
    assert compile_call[:3] == ["pip", "compile", "--upgrade"] and compile_call[compile_call.index("--torch-backend") + 1] == "cpu"
    reqs = compile_call[compile_call.index("--output-file") + 1]
    assert g["UV_APP"] == ["uvx", "--torch-backend", "cpu", "--python", sys.executable, "--with-requirements", reqs, "python"]
    assert check_call[:len(g["UV_APP"]) - 1] == g["UV_APP"][1:] and check_call[len(g["UV_APP"]) - 1] == "-c"
    out = capsys.readouterr().out
    assert "TORCH_BACKEND = 'cpu' (no GPU)" in out and "resolved 2 packages" in out and "torch 2.16.0+fake" in out
    assert "app environment ready" in out


def test_step6_with_a_gpu_lets_uv_pick_the_cuda_build(fake_uv, capsys):
    g = fake_uv(A100, FAKE_CUDA="true")
    assert g["TORCH_BACKEND"] == "auto" and g["calls"][0][g["calls"][0].index("--torch-backend") + 1] == "auto"
    assert "driver 580.95.05, CUDA 13.0" in capsys.readouterr().out


def test_step6_stops_when_the_gpu_is_not_usable(fake_uv):
    with pytest.raises(SystemExit, match=r"this torch cannot use the GPU \(driver 580.95.05, CUDA 13.0\).*TORCH_BACKEND"):
        fake_uv(A100, FAKE_CUDA="false")


def test_step6_stops_when_outside_packages_are_visible(fake_uv):
    with pytest.raises(SystemExit, match=r"sees packages from outside it"):
        fake_uv(None, FAKE_LEAK='["/usr/local/lib/python3.13/dist-packages"]')


def test_step6_stops_when_uv_cannot_resolve(fake_uv):
    with pytest.raises(SystemExit, match=r"uv could not resolve the packages"):
        fake_uv(None, FAKE_COMPILE_EXIT="1")


def test_step6_needs_step_1():
    with pytest.raises(SystemExit, match=r"run step 1 first"):
        exec(compile(cell(GRADIO, "#@title 6)"), "step 6", "exec"), {"NOTEBOOK_VERIFIED": True, "APP": "/nowhere"})  # noqa: S102
