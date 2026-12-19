"""Downloads and file lists through the hf CLI (model_list.run_hf / hf_list / hf_download), offline.

A fake `hf` executable on PATH logs its arguments, serves files from a folder and fails or hangs on request. Like the
real hf, it keeps a file that is already at the destination (the real one does so while its .cache metadata matches).
"""
import ast
import hashlib
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import model_list as ml
import pytest

APP = Path(__file__).resolve().parents[1]
FAKE_HF = r"""#!/bin/sh
# fake hf: one log line per call = the progress-bar setting, then each argument after a tab
printf '%s' "$HF_HUB_DISABLE_PROGRESS_BARS" >> "$FAKE_HF_DIR/calls"
for a in "$@"; do printf '\t%s' "$a" >> "$FAKE_HF_DIR/calls"; done
printf '\n' >> "$FAKE_HF_DIR/calls"
case "$1" in
  version) echo '{"version": "9.9.9"}'; exit 0 ;;
  models) cat "$FAKE_HF_DIR/ls.json"; exit 0 ;;
  download) ;;
  *) echo "Error: unknown command $1" >&2; exit 2 ;;
esac
path=$3; dir=
shift 3
while [ $# -gt 0 ]; do [ "$1" = --local-dir ] && dir=$2; shift; done
if [ -f "$FAKE_HF_DIR/hang" ] && grep -qxF "$path" "$FAKE_HF_DIR/hang"; then
  echo $$ > "$FAKE_HF_DIR/child.pid"; exec sleep 60
fi
mkdir -p "$dir/.cache/huggingface/download"
if [ -f "$FAKE_HF_DIR/slow" ] && grep -qxF "$path" "$FAKE_HF_DIR/slow"; then
  # like hf: bytes go to <hash>.<sha256>.<random>.incomplete first, then the file moves into place
  inc="$dir/.cache/huggingface/download/$(dirname "$path")/h.$(sha256sum "$FAKE_HF_DIR/data/$path" | cut -d" " -f1).1a2b3c4d.incomplete"
  mkdir -p "$(dirname "$inc")" "$dir/$(dirname "$path")"
  head -c 100 "$FAKE_HF_DIR/data/$path" > "$inc"; sleep 1
  mv "$inc" "$dir/$path"; cp "$FAKE_HF_DIR/data/$path" "$dir/$path"
fi
if [ -f "$FAKE_HF_DIR/fail" ] && grep -qxF "$path" "$FAKE_HF_DIR/fail"; then
  printf 'part' > "$dir/.cache/huggingface/download/x.$$.incomplete"
  i=1; while [ $i -le 12 ]; do echo "noise line $i" >&2; i=$((i+1)); done
  echo "token was $HF_TOKEN" >&2
  echo "Error: connection reset while downloading $path" >&2
  exit 3
fi
if [ ! -f "$dir/$path" ]; then
  mkdir -p "$dir/$(dirname "$path")"
  cp "$FAKE_HF_DIR/data/$path" "$dir/$path"
fi
echo "path=$dir/$path"
"""
FAKE_UVX = r"""#!/bin/sh
printf '%s\n' "$*" >> "$FAKE_HF_DIR/uvx_calls"
[ "$1 $2 $3" = "--from huggingface_hub@latest hf" ] || { echo "unexpected uvx call: $*" >&2; exit 9; }
shift 3
hf "$@"            # like uvx: hf runs as a child process
exit $?
"""
DATA = {"model_index.json": b"{}", "transformer/w.safetensors": b"t" * 300, "vae/config.json": b'{"a": 1}',
        "vae/w.safetensors": b"v" * 200}
LFS = {p for p in DATA if p.endswith(".safetensors")}


def ls_json(data: dict) -> str:
    """What `hf models ls REPO --recursive --format json` prints (huggingface_hub 2.8.0 field names)."""
    items = [{"path": d, "tree_id": "0" * 40, "last_commit": None} for d in sorted({p.split("/")[0] for p in data if "/" in p})]
    for p, b in data.items():
        e = {"path": p, "size": len(b), "blob_id": hashlib.sha1(b).hexdigest(), "last_commit": None}
        if p in LFS:
            e.update(lfs={"size": len(b), "sha256": hashlib.sha256(b).hexdigest(), "pointer_size": 131}, xet_hash="x" * 64)
        items.append(e)
    return json.dumps(items, indent=2)


class Hub:
    def __init__(self, root: Path):
        self.dir = root / "fake-hf"
        (self.dir / "bin").mkdir(parents=True)
        for name, text in (("hf", FAKE_HF), ("uvx", FAKE_UVX)):
            p = self.dir / "bin" / name
            p.write_text(text)
            p.chmod(0o755)
        for path, b in DATA.items():
            (self.dir / "data" / path).parent.mkdir(parents=True, exist_ok=True)
            (self.dir / "data" / path).write_bytes(b)
        (self.dir / "ls.json").write_text(ls_json(DATA))

    def calls(self) -> list[tuple[str, list[str]]]:
        p = self.dir / "calls"
        lines = p.read_text().splitlines() if p.exists() else []
        return [(ln.split("\t")[0], ln.split("\t")[1:]) for ln in lines]

    def downloads(self) -> list[str]:
        return [args[2] for _, args in self.calls() if args[:1] == ["download"]]

    def fail(self, *paths: str) -> None:
        (self.dir / "fail").write_text("".join(p + "\n" for p in paths))


@pytest.fixture
def hub(tmp_path, monkeypatch):
    h = Hub(tmp_path)
    monkeypatch.setenv("FAKE_HF_DIR", str(h.dir))
    monkeypatch.setenv("PATH", str(h.dir / "bin") + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    return h


@pytest.fixture
def placed(tmp_path, hub):
    drive, local = str(tmp_path / "drive"), str(tmp_path / "local")
    files = ml.place(ml.parse("https://huggingface.co/o/repo"), ml.hf_list("o/repo", ["hf"]), drive, local, ("vae",))
    leds = {drive: ml.Ledger(f"{drive}/_logs/verified.json"), local: ml.Ledger(f"{local}/_logs/verified.json")}
    return files, leds


def sync(files, leds, lines=None):
    log = lines.append if lines is not None else (lambda *_: None)
    return ml.sync(files, leds, lambda f: ml.hf_download(f, ["hf"], log=log), log=log)


# ---- the file list ------------------------------------------------------------------------------------------------

def test_the_list_has_path_size_and_lfs_sha256_and_skips_folders(hub):
    got = ml.hf_list("o/repo", ["hf"])
    assert hub.calls() == [("1", ["models", "ls", "o/repo", "--recursive", "--format", "json"])]
    want = [{"path": p, "size": len(b), "sha256": hashlib.sha256(b).hexdigest() if p in LFS else None} for p, b in DATA.items()]
    assert got == want                                   # the shape HfApi().model_info(files_metadata=True) gave


def test_the_list_parser_refuses_output_it_does_not_understand():
    assert ml.parse_hf_ls("") == [] and ml.parse_hf_ls("[]") == []
    for bad in ("(empty)", '{"path": "a"}', '[{"size": 3}]',
                json.dumps([{"path": "w", "size": 3, "lfs": {"size": 3, "sha256": "xyz"}}])):
        with pytest.raises(RuntimeError, match="hf models ls"):
            ml.parse_hf_ls(bad)


def test_version_and_the_default_command_is_the_latest_hf_through_uvx(hub):
    assert ml.HF_CLI_DEFAULT == ("uvx", "--from", "huggingface_hub@latest", "hf")
    assert ml.hf_version() == "9.9.9"                    # no command given: the default, through the fake uvx
    assert (hub.dir / "uvx_calls").read_text().splitlines() == ["--from huggingface_hub@latest hf version --format json"]
    assert ml.hf_version(["hf"]) == "9.9.9"


def test_a_cli_that_cannot_start_is_a_clear_error(hub):
    with pytest.raises(RuntimeError, match="cannot start 'no-such-hf-command'"):
        ml.hf_version(["no-such-hf-command"])


# ---- downloads ----------------------------------------------------------------------------------------------------

def test_one_cli_call_per_file_with_plain_text_output(hub, placed):
    files, leds = placed
    lines = []
    records = sync(files, leds, lines)
    assert [r["status"][:2] for r in records] == ["ok"] * len(DATA)
    calls = [c for c in hub.calls() if c[1][:1] == ["download"]]
    # progress bars off; plain output; --local-dir is <root>/<repo name> (vae/ under the Drive root, the rest local)
    assert calls == [("1", ["download", "o/repo", f["path"], "--local-dir", os.path.join(f["root"], "repo"), "--format", "agent"])
                     for f in files]
    assert {f["path"]: f["root"] for f in files}["vae/w.safetensors"].endswith("drive")
    done = [ln for ln in lines if ln.strip().startswith("done:")]
    assert len(done) == len(files) and all(" MB in " in ln and "MB/s" in ln for ln in done)   # one line per file
    assert not any("\r" in ln or "\x1b" in ln for ln in lines)
    for f in files:
        assert Path(f["local_path"]).read_bytes() == DATA[f["path"]]


def test_a_second_run_downloads_nothing(hub, placed):
    files, leds = placed
    sync(files, leds)
    n = len(hub.downloads())
    lines = []
    records = sync(files, leds, lines)
    assert [r["status"] for r in records] == ["ok (ledger)"] * len(files)
    assert len(hub.downloads()) == n and lines == []     # no CLI call, no hashing, nothing printed


def test_a_failed_download_names_the_file_and_shows_the_cli_last_lines(hub, placed, monkeypatch):
    files, _ = placed
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value_1234")
    hub.fail("transformer/w.safetensors")
    f = next(x for x in files if x["path"] == "transformer/w.safetensors")
    with pytest.raises(RuntimeError) as e:
        ml.hf_download(f, ["hf"], log=lambda *_: None)
    msg = str(e.value)
    assert msg.startswith("hf download o/repo transformer/w.safetensors failed (exit code 3)")
    assert "Error: connection reset while downloading transformer/w.safetensors" in msg
    assert "noise line 12" in msg and "noise line 1\n" not in msg          # only the last lines
    assert "hf_secret_value_1234" not in msg and "token was ***" in msg      # a token is never shown


def test_a_failure_keeps_what_finished_and_the_next_run_fetches_only_the_failed_file(hub, placed):
    files, leds = placed
    hub.fail("transformer/w.safetensors")
    lines = []
    records = {r["key"]: r["status"] for r in sync(files, leds, lines)}
    assert records.pop("repo/transformer/w.safetensors") == "download failed: RuntimeError"
    assert all(s.startswith("ok") for s in records.values())
    assert sum("!! attempt" in ln for ln in lines) == 2 and any("connection reset" in ln for ln in lines)   # logged, retried once
    local_repo = Path(next(f for f in files if f["path"] == "transformer/w.safetensors")["root"]) / "repo"
    assert list((local_repo / ".cache").rglob("*.incomplete"))       # step 8 cleans .cache only when every file is ok
    first = len(hub.downloads())
    hub.fail()                                                       # the network is back
    records = sync(files, leds)
    assert all(r["status"].startswith("ok") for r in records)
    assert hub.downloads()[first:] == ["transformer/w.safetensors"]  # only the failed file again
    assert ml.clean_cache(files) and not (local_repo / ".cache").exists()


def test_a_wrong_size_file_is_replaced_in_one_call(hub, placed):
    files, leds = placed
    f = next(x for x in files if x["path"] == "transformer/w.safetensors")
    Path(f["local_path"]).parent.mkdir(parents=True)
    Path(f["local_path"]).write_bytes(b"old")            # hf itself would keep this file (its metadata still matches)
    records = ml.sync([f], leds, lambda g: ml.hf_download(g, ["hf"], log=lambda *_: None), log=lambda *_: None)
    assert records[0]["status"] == "ok" and hub.downloads() == ["transformer/w.safetensors"]


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"
    except (OSError, IndexError):   # gone (the read can also fail with ESRCH while the process ends)
        return False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_stopping_the_cell_stops_the_whole_cli_process_group(hub, placed):
    files, _ = placed
    (hub.dir / "hang").write_text("transformer/w.safetensors\n")
    f = next(x for x in files if x["path"] == "transformer/w.safetensors")
    main = threading.main_thread().ident
    timer = threading.Timer(1.0, lambda: signal.pthread_kill(main, signal.SIGINT))   # the stop button
    timer.start()
    t0 = time.time()
    try:
        with pytest.raises(KeyboardInterrupt):
            ml.hf_download(f, None, log=lambda *_: None)  # the default command: the fake uvx runs hf as its child
    finally:
        timer.cancel()
    hf = int((hub.dir / "child.pid").read_text())        # hf, the child of uvx
    assert not _alive(hf) and time.time() - t0 < 10      # gone at once (SIGINT to the group), no 20 s SIGKILL wait


def test_a_long_download_prints_plain_progress_lines(hub, placed):
    files, _ = placed
    (hub.dir / "slow").write_text("transformer/w.safetensors\n")
    f = next(x for x in files if x["path"] == "transformer/w.safetensors")
    lines = []
    ml.hf_download(f, ["hf"], log=lines.append, every=0.3)
    assert any(ln.startswith("     ... 0.0 of 0.0 MB on disk after ") for ln in lines[:-1])   # 100 of 300 bytes so far
    assert lines[-1].startswith("     done: 0.0 MB in ") and len(lines) >= 2
    assert Path(f["local_path"]).read_bytes() == DATA[f["path"]]


# ---- the module and the notebook ----------------------------------------------------------------------------------

def test_model_list_needs_only_the_standard_library():
    tree = ast.parse((APP / "model_list.py").read_text())
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert mods - {"__future__"} <= set(sys.stdlib_module_names)


def test_notebook_step8_lists_and_downloads_through_the_cli():
    root = APP.parent
    nb = json.loads((root / (root / "LATEST_GRADIO_NOTEBOOK.txt").read_text().strip()).read_text())
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    s8 = next(s for s in src if s.startswith("#@title 8)"))
    assert "huggingface_hub import" not in s8 and "HfApi" not in s8 and "hf_hub_download" not in s8
    assert "HF = globals().get('HF_CLI') or ['uvx', '--from', 'huggingface_hub@latest', 'hf']" in s8
    assert "ml.hf_list(t['repo'], HF)" in s8 and "ml.hf_download(f, HF)" in s8 and "ml.hf_version(HF)" in s8
    assert s8.index("ml.sync(") < s8.index("ml.clean_cache(files)")
