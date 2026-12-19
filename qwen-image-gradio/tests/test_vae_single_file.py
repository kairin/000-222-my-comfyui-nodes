"""model_list.convert_single_file_vaes: a listed single-file VAE becomes an EXTRA VAE choice; the default does not change.

The converter and the strict check are stubbed, except in the two tests of the subprocess wrappers, which run a fake
converter script and a fake diffusers module in a real child process.
"""
import json
import os
import sys
from pathlib import Path

import model_list as ml
import pytest

BASE = "https://huggingface.co/Qwen/Qwen-Image-2.1"
VAE = "https://huggingface.co/someone/community/blob/main/vae/small_vae_bf16.safetensors"
GOOD = {"missing_keys": 0, "unexpected_keys": 0, "mismatched_keys": 0, "error_msgs": 0}
LABEL = "small_vae_bf16 (community)"


def _placed(tmp_path):
    drive, local = str(tmp_path / "drive"), str(tmp_path / "local")
    base_t, vae_t = ml.parse(BASE), ml.parse(VAE)
    base_sib = [{"path": p, "size": 2, "sha256": None} for p in
                ("model_index.json", "transformer/config.json", "text_encoder/config.json",
                 "processor/preprocessor_config.json", "scheduler/scheduler_config.json", "vae/config.json",
                 "vae/diffusion_pytorch_model.safetensors")]
    vae_sib = [{"path": "vae/small_vae_bf16.safetensors", "size": 9, "sha256": "a" * 64}]
    placed = [(base_t, ml.place(base_t, ml.select(base_t, base_sib), drive, local)),
              (vae_t, ml.place(vae_t, ml.select(vae_t, vae_sib), drive, local))]
    for _, fs in placed:
        for f in fs:
            os.makedirs(os.path.dirname(f["local_path"]), exist_ok=True)
            Path(f["local_path"]).write_text("{}")
    cfg = next(f["local_path"] for f in placed[0][1] if f["path"] == "vae/config.json")
    return placed, cfg


class FakeConvert:
    def __init__(self, code=0):
        self.calls, self.code = [], code

    def __call__(self, src, config, out):
        self.calls.append((src, config, out))
        if self.code == 0:
            os.makedirs(out, exist_ok=True)
            Path(out, "config.json").write_text("{}")
            Path(out, "diffusion_pytorch_model.safetensors").write_bytes(b"converted")
        return self.code, "REFUSED: unmapped tensor: x" if self.code else "ok"


def quiet(*_):
    pass


def test_converts_once_then_reuses(tmp_path):
    placed, cfg = _placed(tmp_path)
    conv, logs = FakeConvert(), []
    first = ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=logs.append)
    second = ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=logs.append)
    assert len(conv.calls) == 1, "the second run must reuse the converted folder"
    assert "converting" in logs[0] and "reused" in logs[-1]
    assert first == second and list(first) == [LABEL]
    folder = first[LABEL]
    assert folder.startswith(str(tmp_path / "drive")), "the VAE lives on Drive, so the converted folder does too"
    stamp = json.loads(Path(folder, "converted.json").read_text())
    assert stamp["input_sha256"] == "a" * 64 and stamp["output_size"] == len(b"converted") and stamp["strict_load"] == GOOD


def test_the_default_vae_stays_the_original(tmp_path):
    placed, cfg = _placed(tmp_path)
    ml.convert_single_file_vaes(placed, cfg, FakeConvert(), lambda d: GOOD, log=quiet)
    chosen = ml.assemble(str(tmp_path / "pipeline"), placed)
    assert chosen["vae"].endswith(os.path.join("Qwen-Image-2.1", "vae"))


def test_a_changed_input_is_converted_again(tmp_path):
    placed, cfg = _placed(tmp_path)
    conv = FakeConvert()
    ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet)
    placed[1][1][0]["sha256"] = "b" * 64  # Hugging Face now publishes a different file
    ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet)
    assert len(conv.calls) == 2


def test_a_damaged_output_is_converted_again(tmp_path):
    placed, cfg = _placed(tmp_path)
    conv = FakeConvert()
    folder = ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet)[LABEL]
    with open(os.path.join(folder, "diffusion_pytorch_model.safetensors"), "ab") as fh:
        fh.write(b"x")  # the size no longer matches
    ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet)
    assert len(conv.calls) == 2


def test_a_failed_strict_load_keeps_nothing(tmp_path):
    placed, cfg = _placed(tmp_path)
    conv = FakeConvert()
    with pytest.raises(ValueError, match="does not load strictly"):
        ml.convert_single_file_vaes(placed, cfg, conv, lambda d: dict(GOOD, missing_keys=3), log=quiet)
    assert not list(tmp_path.glob("drive/**/vae_diffusers/*")), "no folder (and no stamp) may be left to reuse"
    ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet)
    assert len(conv.calls) == 2, "the next run converts again"


def test_a_converter_refusal_stops_the_run_and_keeps_nothing(tmp_path):
    placed, cfg = _placed(tmp_path)
    with pytest.raises(ValueError, match="cannot convert.*REFUSED"):
        ml.convert_single_file_vaes(placed, cfg, FakeConvert(code=2), lambda d: GOOD, log=quiet)
    assert not list(tmp_path.glob("drive/**/vae_diffusers/*"))


def test_a_raising_strict_check_leaves_no_tmp_and_keeps_the_old_folder(tmp_path):
    """diffusers RAISES on a shape mismatch (it does not count it), so the realistic failure is a check that raises."""
    placed, cfg = _placed(tmp_path)
    conv = FakeConvert()
    folder = ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet)[LABEL]
    placed[1][1][0]["sha256"] = "b" * 64  # a new input forces a new conversion

    def broken_check(folder):
        raise ValueError("the strict load check could not run: Cannot load ... expected shape")

    with pytest.raises(ValueError, match="could not run"):
        ml.convert_single_file_vaes(placed, cfg, conv, broken_check, log=quiet)
    assert not list(tmp_path.glob("drive/**/vae_diffusers/*.tmp")), "no half-made folder may stay on Drive"
    assert Path(folder, "diffusion_pytorch_model.safetensors").read_bytes() == b"converted", \
        "the old folder stays until a new one has passed"


def test_conversions_needed_is_empty_when_everything_is_reused(tmp_path):
    placed, cfg = _placed(tmp_path)
    key = placed[1][1][0]["key"]
    assert ml.vae_conversions_needed(placed, cfg, "c" * 64) == [key]
    ml.convert_single_file_vaes(placed, cfg, FakeConvert(), lambda d: GOOD, log=quiet, converter_sha256="c" * 64)
    assert ml.vae_conversions_needed(placed, cfg, "c" * 64) == [], "a reuse run writes nothing, so it needs no free space"
    assert ml.vae_conversions_needed(placed[:1], cfg, "c" * 64) == []


def test_a_new_converter_or_base_config_converts_again(tmp_path):
    placed, cfg = _placed(tmp_path)
    conv = FakeConvert()
    ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet, converter_sha256="c" * 64)
    ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet, converter_sha256="c" * 64)
    assert len(conv.calls) == 1
    ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet, converter_sha256="d" * 64)
    assert len(conv.calls) == 2, "a fixed converter must convert again"
    Path(cfg).write_text('{"changed": 1}')
    ml.convert_single_file_vaes(placed, cfg, conv, lambda d: GOOD, log=quiet, converter_sha256="d" * 64)
    assert len(conv.calls) == 3, "a new base VAE config must convert again"


def test_a_single_file_target_never_becomes_the_default_vae_even_with_a_config(tmp_path):
    """assemble() must skip file targets as such, not only because a single file has no .json beside it."""
    placed, _ = _placed(tmp_path)
    vae_t, files = placed[1]
    cfg_file = dict(files[0], path="vae/config.json",
                    key=files[0]["key"].replace("small_vae_bf16.safetensors", "config.json"),
                    local_path=files[0]["local_path"].replace("small_vae_bf16.safetensors", "config.json"))
    Path(cfg_file["local_path"]).write_text("{}")
    placed[1] = (vae_t, files + [cfg_file])
    chosen = ml.assemble(str(tmp_path / "pipeline"), placed)
    assert chosen["vae"].endswith(os.path.join("Qwen-Image-2.1", "vae"))


def test_the_subprocesses_run_through_uv(monkeypatch):
    seen = []

    class Done:
        returncode, stdout, stderr = 0, "STRICT " + json.dumps(GOOD), ""

    monkeypatch.setattr(ml.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or Done())
    ml.venv_convert("/v/bin/python", "conv.py")("in", "cfg", "out")
    ml.venv_strict_check("/v/bin/python")("folder")
    assert len(seen) == 2
    assert all(cmd[:6] == ["uv", "run", "--python", "/v/bin/python", "--no-project", "python"] for cmd in seen)


def test_nothing_to_do_without_a_single_file_vae(tmp_path):
    placed, cfg = _placed(tmp_path)
    conv = FakeConvert()
    assert ml.convert_single_file_vaes(placed[:1], cfg, conv, lambda d: GOOD, log=quiet) == {} and not conv.calls


def test_venv_convert_runs_the_script_and_returns_its_exit_code(tmp_path):
    script = tmp_path / "fake_convert.py"
    script.write_text("import sys\nargs = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
                      "print('converting', args['--input'])\nsys.exit(0 if args['--config'] == 'ok.json' else 2)\n")
    convert = ml.venv_convert(sys.executable, str(script))
    code, text = convert("in.safetensors", "ok.json", str(tmp_path / "out"))
    assert code == 0 and "converting in.safetensors" in text
    assert convert("in.safetensors", "bad.json", str(tmp_path / "out"))[0] == 2


def test_venv_strict_check_reads_the_counts_from_the_child(tmp_path, monkeypatch):
    fake = tmp_path / "fake" / "diffusers"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text(
        "class AutoencoderKLQwenImage21:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, **kw):\n"
        "        bad = path.endswith('bad')\n"
        "        return None, {'missing_keys': ['x'] if bad else [], 'unexpected_keys': [], 'mismatched_keys': [], 'error_msgs': []}\n")
    monkeypatch.setenv("PYTHONPATH", str(fake.parent))
    check = ml.venv_strict_check(sys.executable)
    assert check(str(tmp_path / "good")) == GOOD
    assert check(str(tmp_path / "bad"))["missing_keys"] == 1
    (fake / "__init__.py").write_text("raise ImportError('this diffusers has no AutoencoderKLQwenImage21')\n")
    with pytest.raises(ValueError, match="(?s)could not run.*no AutoencoderKLQwenImage21"):
        check(str(tmp_path / "good"))
