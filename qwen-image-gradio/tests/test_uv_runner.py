"""model_list.uv_python / uv_convert / uv_strict_check: the VAE converter and its strict-load check run through uv.

The notebook passes UV_APP from its step 6 (a command prefix that starts Python in the app's uv environment, for
example ['uvx', '--torch-backend', 'auto', '--python', '/usr/bin/python3', '--with-requirements', REQS, 'python']).
Here the prefix is `uv run --no-project --python <this Python> python`, so the child processes are real: a fake
converter script and a fake diffusers module.
"""
import json
import sys

import model_list as ml
import pytest

GOOD = {"missing_keys": 0, "unexpected_keys": 0, "mismatched_keys": 0, "error_msgs": 0}
UV_TEST = ["uv", "run", "--no-project", "--python", sys.executable, "python"]
UV_APP = ["uvx", "--torch-backend", "auto", "--python", "/usr/bin/python3", "--with-requirements", "/content/app/requirements.txt",
          "python"]


def test_the_subprocesses_start_with_the_given_uv_command(monkeypatch):
    seen = []

    class Done:
        returncode, stdout, stderr = 0, "STRICT " + json.dumps(GOOD), ""

    monkeypatch.setattr(ml.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or Done())
    ml.uv_convert(UV_APP, "conv.py")("in", "cfg", "out")
    ml.uv_strict_check(UV_APP)("folder")
    assert len(seen) == 2
    assert seen[0] == [*UV_APP, "conv.py", "--input", "in", "--config", "cfg", "--output", "out"]
    assert seen[1][:len(UV_APP) + 1] == [*UV_APP, "-c"] and seen[1][-1] == "folder"


@pytest.mark.parametrize("bad", [[], ["python"], ["/content/venv/bin/python", "-m", "x"], ["pip", "run"]])
def test_a_command_that_does_not_start_with_uv_is_refused(bad):
    for wrapper in (lambda c: ml.uv_convert(c, "conv.py"), ml.uv_strict_check):
        with pytest.raises(ValueError, match="must start with uv or uvx"):
            wrapper(bad)


def test_the_command_is_copied_so_a_later_change_to_it_does_not_leak_in(monkeypatch):
    seen = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(ml.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or Done())
    cmd = list(UV_APP)
    convert = ml.uv_convert(cmd, "conv.py")
    cmd.append("--surprise")
    convert("in", "cfg", "out")
    assert "--surprise" not in seen[0]
    assert ml.uv_python(["/home/me/.local/bin/uv", "run", "python"])[0].endswith("/uv")   # a full path to uv is fine


def test_uv_convert_runs_the_script_and_returns_its_exit_code(tmp_path):
    script = tmp_path / "fake_convert.py"
    script.write_text("import sys\nargs = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
                      "print('converting', args['--input'])\nsys.exit(0 if args['--config'] == 'ok.json' else 2)\n")
    convert = ml.uv_convert(UV_TEST, str(script))
    code, text = convert("in.safetensors", "ok.json", str(tmp_path / "out"))
    assert code == 0 and "converting in.safetensors" in text
    assert convert("in.safetensors", "bad.json", str(tmp_path / "out"))[0] == 2


def test_uv_strict_check_reads_the_counts_from_the_child(tmp_path, monkeypatch):
    fake = tmp_path / "fake" / "diffusers"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text(
        "class AutoencoderKLQwenImage21:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, **kw):\n"
        "        bad = path.endswith('bad')\n"
        "        return None, {'missing_keys': ['x'] if bad else [], 'unexpected_keys': [], 'mismatched_keys': [], 'error_msgs': []}\n")
    monkeypatch.setenv("PYTHONPATH", str(fake.parent))
    check = ml.uv_strict_check(UV_TEST)
    assert check(str(tmp_path / "good")) == GOOD
    assert check(str(tmp_path / "bad"))["missing_keys"] == 1
    (fake / "__init__.py").write_text("raise ImportError('this diffusers has no AutoencoderKLQwenImage21')\n")
    with pytest.raises(ValueError, match="(?s)could not run.*no AutoencoderKLQwenImage21"):
        check(str(tmp_path / "good"))
