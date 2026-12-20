"""Step 9's default ACCESS = 'https': the app in its own browser tab at a gradio.live https link, behind a user name and
password, not inside the notebook cell (the owner asked for this more than once). The link can be reached from the
internet, so the password matters: it comes from the Colab secret QWEN_APP_PASSWORD or is made new for the run, it goes
only to the app process, and it is shown with IPython display output, never print(): step 0's run log copies printed
text to Drive. These tests run the notebook's own cell text."""

import ast
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GRADIO = json.loads((ROOT / (ROOT / "LATEST_GRADIO_NOTEBOOK.txt").read_text().strip()).read_text())


def text(c: dict) -> str:
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


STEP9 = next(text(c) for c in GRADIO["cells"] if text(c).startswith("#@title 9) Launch the Gradio app"))
TREE = ast.parse(STEP9)


def nodes(pred) -> ast.Module:
    return ast.Module([n for n in ast.walk(TREE) if pred(n)], [])


def run(module: ast.Module, g: dict) -> dict:
    exec(compile(module, "step 9", "exec"), g)  # noqa: S102 -- the notebook's own text
    return g


def password_part(access: str) -> dict:
    module = nodes(lambda n: n in TREE.body and (
        (isinstance(n, ast.Assign) and "APP_PASSWORD" in ast.unparse(n.targets[0]))
        or (isinstance(n, ast.If) and ast.unparse(n.test) == "ACCESS == 'https'")
        or (isinstance(n, ast.FunctionDef) and n.name == "show_link")))
    assert len(module.body) == 3
    return run(module, {"ACCESS": access})


def fake_modules(monkeypatch, secret=None, shown=None):
    userdata = types.ModuleType("google.colab.userdata")

    def get(name):
        assert name == "QWEN_APP_PASSWORD"
        if secret is None:
            raise RuntimeError("SecretNotFoundError")
        return secret
    userdata.get = get
    colab = types.ModuleType("google.colab")
    colab.userdata = userdata
    google = types.ModuleType("google")
    google.colab = colab
    display = types.ModuleType("IPython.display")
    display.HTML = lambda s: s
    display.display = lambda s: shown.append(s)
    ipython = types.ModuleType("IPython")
    ipython.display = display
    for name, mod in {"google": google, "google.colab": colab, "google.colab.userdata": userdata,
                      "IPython": ipython, "IPython.display": display}.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_the_default_is_the_https_link():
    assert "ACCESS = os.environ.get('QWEN_ACCESS', 'https')" in STEP9 and "SHARE = ACCESS == 'https'" in STEP9


def test_a_new_password_is_shown_with_the_link_but_never_printed(monkeypatch, capsys):
    shown = []
    fake_modules(monkeypatch, secret=None, shown=shown)
    g = password_part("https")
    pw = g["APP_PASSWORD"]
    assert len(pw) >= 16 and g["PASSWORD_FROM"] == "" and g["APP_USER"] == "qwen"
    g["show_link"]("https://abc123.gradio.live")
    out = capsys.readouterr().out
    assert len(shown) == 1 and "https://abc123.gradio.live" in shown[0] and pw in shown[0] and "QWEN_APP_PASSWORD" in shown[0]
    assert pw not in out                                           # printed text goes to the run log on Drive
    assert "APP READY (https): open https://abc123.gradio.live in its own browser tab" in out


def test_the_colab_secret_is_used_and_not_shown(monkeypatch, capsys):
    shown = []
    fake_modules(monkeypatch, secret="my-own-secret-pw", shown=shown)
    g = password_part("https")
    assert g["APP_PASSWORD"] == "my-own-secret-pw" and g["PASSWORD_FROM"] == "your Colab secret QWEN_APP_PASSWORD"
    g["show_link"]("https://abc123.gradio.live")
    assert "my-own-secret-pw" not in shown[0] and "your Colab secret QWEN_APP_PASSWORD" in shown[0]
    assert "my-own-secret-pw" not in capsys.readouterr().out


@pytest.mark.parametrize("access", ["frame", "ssh"])
def test_other_access_modes_have_no_password(access, monkeypatch):
    fake_modules(monkeypatch, secret="unused", shown=[])
    assert password_part(access)["APP_PASSWORD"] == ""


def test_only_the_app_process_gets_the_password():
    popen = next(n for n in ast.walk(TREE) if isinstance(n, ast.Call) and ast.unparse(n.func) == "subprocess.Popen")
    env = next(k.value for k in popen.keywords if k.arg == "env")
    assert "'QWEN_APP_PASSWORD': APP_PASSWORD" in ast.unparse(env) and "'QWEN_APP_USER': APP_USER" in ast.unparse(env)
    update = next(n for n in ast.walk(TREE) if isinstance(n, ast.Call) and ast.unparse(n.func) == "os.environ.update")
    assert "QWEN_APP_PASSWORD" not in ast.unparse(update)          # the kernel's own environment never holds it


LINK = nodes(lambda n: isinstance(n, ast.If) and "not linked" in ast.unparse(n.test))


@pytest.mark.parametrize(("line", "url", "says"), [
    ("* Running on public URL: https://abc123.gradio.live\n", "https://abc123.gradio.live", None),
    ("Could not create share link. Please check your internet connection.\n", None, "NO LINK"),
    ("* Running on local URL:  http://127.0.0.1:7860\n", None, None),
])
def test_the_link_is_taken_from_the_app_log(line, url, says, capsys):
    assert len(LINK.body) == 2
    links = []
    g = run(LINK, {"ACCESS": "https", "linked": False, "line": line, "show_link": links.append})
    assert links == ([url] if url else [])
    assert g["linked"] is bool(url or says)
    out = capsys.readouterr().out
    assert (says in out) if says else out == ""
