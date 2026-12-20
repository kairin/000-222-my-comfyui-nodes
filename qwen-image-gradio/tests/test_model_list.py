"""Model list: URL parsing, placement, the verified ledger (skip what is already verified) and assembling the pipeline."""
import hashlib
import os
from pathlib import Path

import pytest

import model_list as ml


def sib(path, data=b"x"):
    """A file as Hugging Face lists it, plus the bytes it would have."""
    return dict(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest(), _data=data)


def clean(files):
    return [{k: v for k, v in f.items() if k != "_data"} for f in files]


class FakeHub:
    """download(f) writes the bytes HF would serve; counts calls."""

    def __init__(self, siblings):
        self.data = {s["path"]: s["_data"] for s in siblings}
        self.calls = []
        self.corrupt = set()  # paths served wrong once

    def __call__(self, f):
        self.calls.append(f["key"])
        os.makedirs(os.path.dirname(f["local_path"]), exist_ok=True)
        data = self.data[f["path"]]
        if f["path"] in self.corrupt:
            self.corrupt.discard(f["path"])
            data = b"y" * len(data)
        with open(f["local_path"], "wb") as fh:
            fh.write(data)


@pytest.fixture
def roots(tmp_path):
    drive, local = str(tmp_path / "drive"), str(tmp_path / "local")
    return drive, local


def ledgers(drive, local):
    return {drive: ml.Ledger(f"{drive}/_logs/verified.json"), local: ml.Ledger(f"{local}/_logs/verified.json")}


# ---- URLs and the list -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("url,repo,path,kind", [
    ("https://huggingface.co/owner/model", "owner/model", "", "repo"),
    ("https://huggingface.co/owner/model/tree/main/text_encoder", "owner/model", "text_encoder", "folder"),
    ("https://huggingface.co/a/b/blob/main/vae/x.safetensors", "a/b", "vae/x.safetensors", "file"),
    ("https://huggingface.co/a/b/resolve/main/m.gguf?download=true", "a/b", "m.gguf", "file"),
])
def test_parse(url, repo, path, kind):
    t = ml.parse(url)
    assert (t["repo"], t["path"], t["kind"]) == (repo, path, kind) and t["name"] == repo.split("/")[1]


def test_parse_rejects_other_hosts():
    with pytest.raises(ValueError):
        ml.parse("https://example.com/a/b")


def test_read_list_skips_comments_and_blank_lines():
    text = "# c\n\nhttps://huggingface.co/a/b  # trailing\n  https://huggingface.co/c/d/blob/main/f.bin\n"
    assert [t["repo"] for t in ml.read_list(text)] == ["a/b", "c/d"]
    # the list written to a new Drive names no model: instructions only, with OWNER/REPO placeholders
    assert ml.read_sections(ml.DEFAULT_LIST) == ([], {})
    assert "huggingface.co/" not in ml.DEFAULT_LIST.replace("huggingface.co/OWNER/REPO", "")


def test_a_name_line_starts_a_variant_and_a_variant_with_every_line_commented_is_skipped():
    text = "https://huggingface.co/a/b\n[Fast]\nhttps://huggingface.co/a/f/tree/main/vae\n[Off]\n# https://huggingface.co/a/o\n"
    standard, variants = ml.read_sections(text)
    assert [t["repo"] for t in standard] == ["a/b"] and list(variants) == ["Fast"]
    assert variants["Fast"][0]["path"] == "vae"
    with pytest.raises(ValueError, match=r"\[Fast\] twice"):
        ml.read_sections("[Fast]\nhttps://huggingface.co/a/f\n[Fast]\nhttps://huggingface.co/a/g\n")
    with pytest.raises(ValueError, match="standard model's name"):
        ml.read_sections(f"[{ml.STANDARD_LABEL}]\nhttps://huggingface.co/a/f\n")


def test_select_by_kind():
    s = clean([sib("vae/c.json"), sib("vae/w.safetensors"), sib("transformer/w.safetensors"), sib("model_index.json")])
    assert len(ml.select(ml.parse("https://huggingface.co/a/b"), s)) == 4
    assert len(ml.select(ml.parse("https://huggingface.co/a/b/tree/main/vae"), s)) == 2
    assert len(ml.select(ml.parse("https://huggingface.co/a/b/blob/main/model_index.json"), s)) == 1
    with pytest.raises(ValueError):
        ml.select(ml.parse("https://huggingface.co/a/b/tree/main/nope"), s)


def test_vae_goes_to_drive_everything_else_to_the_colab_disk(roots):
    drive, local = roots
    t = ml.parse("https://huggingface.co/a/b")
    placed = ml.place(t, clean([sib("vae/c.json"), sib("transformer/w.safetensors"), sib("text_encoder/t.safetensors"),
                                sib("model_index.json"), sib("README.md")]), drive, local, ("vae",))
    where = {f["path"]: f["root"] for f in placed}
    assert where["vae/c.json"] == drive
    assert all(r == local for p, r in where.items() if not p.startswith("vae/"))   # whatever the size


# ---- the ledger: what is skipped -------------------------------------------------------------------------------

def placed_one(roots, data=b"hello"):
    drive, local = roots
    s = sib("vae/w.safetensors", data)
    return ml.place(ml.parse("https://huggingface.co/a/b"), clean([s]), drive, local, ("vae",))[0], s


def test_ledger_reasons(roots):
    f, s = placed_one(roots)
    led = ml.Ledger(os.path.join(roots[0], "_logs", "verified.json"))
    assert "never verified" in led.why(f)
    os.makedirs(os.path.dirname(f["local_path"]))
    open(f["local_path"], "wb").write(s["_data"])
    assert "never verified" in led.why(f)             # present, but nobody has checked it yet
    led.record(f)
    assert led.why(f) is None                          # verified once -> vouched
    assert led.why(f, force=True) == "FORCE_REVERIFY"
    open(f["local_path"], "wb").write(b"sh")
    assert "size on disk" in led.why(f)
    os.remove(f["local_path"])
    assert led.why(f) == "missing"
    f2 = dict(f, sha256="0" * 64)
    open(f["local_path"], "wb").write(s["_data"])
    assert "changed on Hugging Face" in led.why(f2)    # HF now publishes another hash


def test_first_run_downloads_and_hashes_second_run_skips_everything(roots):
    drive, local = roots
    sibs = [sib("vae/c.json", b"{}"), sib("vae/w.safetensors", b"w" * 100), sib("transformer/w.safetensors", b"t" * 200)]
    placed = ml.place(ml.parse("https://huggingface.co/a/b"), clean(sibs), drive, local, ("vae",))
    hub, leds = FakeHub(sibs), ledgers(drive, local)
    r1 = ml.sync(placed, leds, hub, log=lambda *_: None)
    assert [r["status"][:2] for r in r1] == ["ok"] * 3 and len(hub.calls) == 3
    r2 = ml.sync(placed, leds, hub, log=lambda *_: None)
    assert [r["status"] for r in r2] == ["ok (ledger)"] * 3 and len(hub.calls) == 3   # nothing downloaded or hashed again
    assert ml.space_needed(placed, leds) == {}


def test_a_new_session_keeps_drive_files_and_downloads_the_colab_disk_again(roots, tmp_path):
    drive, local = roots
    sibs = [sib("vae/w.safetensors", b"w" * 100), sib("transformer/w.safetensors", b"t" * 200)]
    placed = ml.place(ml.parse("https://huggingface.co/a/b"), clean(sibs), drive, local, ("vae",))
    ml.sync(placed, ledgers(drive, local), FakeHub(sibs), log=lambda *_: None)
    import shutil
    shutil.rmtree(local)                                    # a new Colab session: the VM disk is empty, Drive is not
    hub = FakeHub(sibs)
    r = ml.sync(placed, ledgers(drive, local), hub, log=lambda *_: None)
    assert hub.calls == ["b/transformer/w.safetensors"]     # only the big one is fetched again
    assert {x["key"]: x["status"] for x in r}["b/vae/w.safetensors"] == "ok (ledger)"
    need = ml.space_needed(placed, ledgers(drive, local))
    assert need == {}                                       # after the sync everything is vouched


def test_changed_on_huggingface_is_downloaded_again(roots):
    drive, local = roots
    old = [sib("vae/w.safetensors", b"a" * 50)]
    hub, leds = FakeHub(old), ledgers(drive, local)
    ml.sync(ml.place(ml.parse("https://huggingface.co/a/b"), clean(old), drive, local, ("vae",)), leds, hub, log=lambda *_: None)
    new = [sib("vae/w.safetensors", b"b" * 50)]               # same size, different content, new published hash
    hub2 = FakeHub(new)
    r = ml.sync(ml.place(ml.parse("https://huggingface.co/a/b"), clean(new), drive, local, ("vae",)), leds, hub2, log=lambda *_: None)
    assert hub2.calls and r[0]["status"] == "ok"


def test_a_corrupt_download_is_deleted_and_fetched_once_more(roots):
    drive, local = roots
    sibs = [sib("transformer/w.safetensors", b"t" * 64)]
    hub = FakeHub(sibs)
    hub.corrupt.add("transformer/w.safetensors")             # the first copy is wrong
    placed = ml.place(ml.parse("https://huggingface.co/a/b"), clean(sibs), drive, local, ("vae",))
    r = ml.sync(placed, ledgers(drive, local), hub, log=lambda *_: None)
    assert r[0]["status"] == "ok" and len(hub.calls) == 2


def test_a_file_that_stays_wrong_fails_and_is_not_recorded(roots):
    drive, local = roots
    sibs = [sib("transformer/w.safetensors", b"t" * 64)]

    def always_wrong(f):
        os.makedirs(os.path.dirname(f["local_path"]), exist_ok=True)
        open(f["local_path"], "wb").write(b"z" * 64)

    placed = ml.place(ml.parse("https://huggingface.co/a/b"), clean(sibs), drive, local, ("vae",))
    leds = ledgers(drive, local)
    r = ml.sync(placed, leds, always_wrong, log=lambda *_: None)
    assert r[0]["status"] == "HASH MISMATCH" and placed[0]["key"] not in leds[local].data


def test_a_failed_download_keeps_the_partial_file_for_resume(roots):
    drive, local = roots
    data = b"p" * 100
    sibs = [sib("transformer/w.safetensors", data)]
    seen = []

    def drop_then_resume(f):
        os.makedirs(os.path.dirname(f["local_path"]), exist_ok=True)
        if not seen:
            seen.append(None)
            with open(f["local_path"], "wb") as fh:
                fh.write(data[:50])
            raise ConnectionError("network dropped halfway")
        seen.append(Path(f["local_path"]).read_bytes() if os.path.exists(f["local_path"]) else None)
        with open(f["local_path"], "wb") as fh:
            fh.write(data)

    placed = ml.place(ml.parse("https://huggingface.co/a/b"), clean(sibs), drive, local, ("vae",))
    r = ml.sync(placed, ledgers(drive, local), drop_then_resume, log=lambda *_: None)
    assert seen == [None, data[:50]]
    assert r[0]["status"] == "ok"


def test_a_wrong_size_download_is_deleted_and_fetched_once_more(roots):
    drive, local = roots
    data = b"q" * 100
    sibs = [sib("transformer/w.safetensors", data)]
    seen = []

    def short_then_full(f):
        os.makedirs(os.path.dirname(f["local_path"]), exist_ok=True)
        seen.append(os.path.exists(f["local_path"]))
        with open(f["local_path"], "wb") as fh:
            fh.write(data[:50] if len(seen) == 1 else data)

    placed = ml.place(ml.parse("https://huggingface.co/a/b"), clean(sibs), drive, local, ("vae",))
    r = ml.sync(placed, ledgers(drive, local), short_then_full, log=lambda *_: None)
    assert seen == [False, False]
    assert r[0]["status"] == "ok"


def test_small_non_lfs_file_passes_on_size_alone(roots):
    drive, local = roots
    f = ml.place(ml.parse("https://huggingface.co/a/b"), [dict(path="vae/config.json", size=2, sha256=None)], drive, local, ("vae",))[0]
    os.makedirs(os.path.dirname(f["local_path"]))
    open(f["local_path"], "wb").write(b"{}")
    status, _ = ml.check(f, ml.Ledger(os.path.join(drive, "_logs", "verified.json")))
    assert status.startswith("ok (small non-LFS")


def test_ledger_survives_a_restart(roots):
    drive, local = roots
    sibs = [sib("vae/w.safetensors", b"w" * 10)]
    placed = ml.place(ml.parse("https://huggingface.co/a/b"), clean(sibs), drive, local, ("vae",))
    ml.sync(placed, ledgers(drive, local), FakeHub(sibs), log=lambda *_: None)
    assert ml.Ledger(f"{drive}/_logs/verified.json").why(placed[0]) is None   # read back from disk


# ---- assembling the folder the app loads -----------------------------------------------------------------------

def make_target(url, files, roots, drive_components=("vae",)):
    drive, local = roots
    t = ml.parse(url)
    placed = ml.place(t, clean(files), drive, local, drive_components)
    for f in placed:
        os.makedirs(os.path.dirname(f["local_path"]), exist_ok=True)
        open(f["local_path"], "wb").write(b"x")
    return t, placed


BASE = [sib("model_index.json"), sib("scheduler/scheduler_config.json"), sib("processor/preprocessor_config.json"),
        sib("transformer/config.json"), sib("transformer/w.safetensors"), sib("text_encoder/config.json"),
        sib("text_encoder/t.safetensors"), sib("vae/config.json"), sib("vae/diffusion_pytorch_model.safetensors")]


def test_assemble_links_every_component_and_the_vae_comes_from_drive(roots, tmp_path):
    drive, local = roots
    base = make_target("https://huggingface.co/owner/model", BASE, roots)
    out = str(tmp_path / "pipeline")
    chosen = ml.assemble(out, [base])
    assert sorted(os.listdir(out)) == sorted(("model_index.json",) + ml.COMPONENTS)
    assert os.path.realpath(os.path.join(out, "vae")).startswith(os.path.realpath(drive))
    assert os.path.realpath(os.path.join(out, "transformer")).startswith(os.path.realpath(local))
    assert set(chosen) == set(ml.COMPONENTS)


def test_a_later_folder_url_overrides_a_component(roots, tmp_path):
    base = make_target("https://huggingface.co/owner/model", BASE, roots)
    other = make_target("https://huggingface.co/me/better-te/tree/main/text_encoder",
                        [sib("text_encoder/config.json"), sib("text_encoder/t.safetensors")], roots)
    out = str(tmp_path / "pipeline")
    ml.assemble(out, [base, other])
    assert "/better-te/text_encoder" in os.path.realpath(os.path.join(out, "text_encoder"))
    assert "/model/transformer" in os.path.realpath(os.path.join(out, "transformer"))


def test_single_files_and_non_diffusers_folders_are_kept_but_not_used(roots, tmp_path):
    base = make_target("https://huggingface.co/owner/model", BASE, roots)
    single = make_target("https://huggingface.co/x/y/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors",
                         [sib("vae/qwen_image_2.1_vae_bf16.safetensors")], roots)       # a lone ComfyUI-style file
    comfy_repo = make_target("https://huggingface.co/x/y", [sib("vae/only_weights.safetensors"), sib("m.gguf")], roots)  # no .json
    out = str(tmp_path / "pipeline")
    ml.assemble(out, [base, single, comfy_repo])
    assert "/model/vae" in os.path.realpath(os.path.join(out, "vae"))          # still the base VAE
    assert os.path.exists(single[1][0]["local_path"]) and os.path.exists(comfy_repo[1][1]["local_path"])   # still downloaded


def test_assemble_errors_are_clear(roots, tmp_path):
    only_folder = make_target("https://huggingface.co/me/te/tree/main/text_encoder",
                              [sib("text_encoder/config.json")], roots)
    with pytest.raises(ValueError, match="model_index.json"):
        ml.assemble(str(tmp_path / "p"), [only_folder])
    incomplete = make_target("https://huggingface.co/owner/model", [sib("model_index.json"), sib("vae/config.json")], roots)
    with pytest.raises(ValueError, match="does not provide"):
        ml.assemble(str(tmp_path / "p"), [incomplete])


# ---- model variants (an 8-step checkpoint, say) ---------------------------------------------------------------------------------

FAST = "https://huggingface.co/owner/model-fast"
FAST_URLS = "\n".join([FAST + "/tree/main/transformer", FAST + "/tree/main/vae", FAST + "/tree/main/scheduler",
                       FAST + "/tree/main/processor", FAST + "/blob/main/model_index.json"])


def write_index(target, cls="QwenImage21Pipeline"):
    for f in target[1]:
        if f["path"] == "model_index.json":
            Path(f["local_path"]).write_text(f'{{"_class_name": "{cls}"}}')


def standard_pipeline(roots, tmp_path):
    base = make_target("https://huggingface.co/owner/model", BASE, roots)
    write_index(base)
    out = str(tmp_path / "pipeline")
    ml.assemble(out, [base])
    return out


def fast_targets(roots):
    files = {"transformer": [sib("transformer/config.json"), sib("transformer/w-00001-of-00002.safetensors")],
             "vae": [sib("vae/config.json"), sib("vae/diffusion_pytorch_model.safetensors")],
             "scheduler": [sib("scheduler/scheduler_config.json")],
             "processor": [sib("processor/tokenizer.json"), sib("processor/processor_config.json")]}
    targets = []
    for t in ml.read_list(FAST_URLS):
        sibs = [sib("model_index.json")] if t["kind"] == "file" else files[t["path"]]
        targets.append(make_target(t["url"], sibs, roots))
    write_index(targets[-1])
    return targets


def test_variant_dir_is_next_to_the_standard_pipeline():
    assert ml.variant_dir("/content/models", "Fast (8 steps)") == "/content/models/pipeline-fast"
    assert ml.variant_dir("/m", "Something Else (x)") == "/m/pipeline-something-else"


def test_assemble_variant_takes_the_variant_parts_and_the_standard_text_encoder(roots, tmp_path):
    drive, _local = roots
    standard = standard_pipeline(roots, tmp_path)
    out = str(tmp_path / "pipeline-fast")
    chosen = ml.assemble_variant(out, standard, fast_targets(roots))
    real = lambda d, name: os.path.realpath(os.path.join(d, name))
    assert sorted(os.listdir(out)) == sorted(("model_index.json",) + ml.COMPONENTS)
    for comp in ("transformer", "vae", "scheduler", "processor"):
        assert "/model-fast/" + comp in real(out, comp)
    assert real(out, "vae").startswith(os.path.realpath(drive))              # the variant's VAE is on Drive, like the standard one
    assert real(out, "text_encoder") == real(standard, "text_encoder")       # the 17.5 GB text encoder is shared
    assert "/model-fast/model_index.json" in real(out, "model_index.json")   # the variant's sigma schedule
    assert "/model/transformer" in real(standard, "transformer")    # the standard pipeline is unchanged
    assert set(chosen) == set(ml.COMPONENTS) | {"model_index.json"}


def test_assemble_variant_uses_the_standard_index_and_ignores_parts_without_a_config(roots, tmp_path):
    standard = standard_pipeline(roots, tmp_path)
    weights_only = make_target(FAST + "/tree/main/transformer", [sib("transformer/w.safetensors")], roots)   # no config.json
    out = str(tmp_path / "pipeline-x")
    ml.assemble_variant(out, standard, [weights_only])
    real = lambda d, name: os.path.realpath(os.path.join(d, name))
    assert real(out, "transformer") == real(standard, "transformer")
    assert real(out, "model_index.json") == real(standard, "model_index.json")


def test_assemble_variant_refuses_another_pipeline(roots, tmp_path):
    standard = standard_pipeline(roots, tmp_path)
    other = make_target("https://huggingface.co/x/other/blob/main/model_index.json", [sib("model_index.json")], roots)
    write_index(other, "FluxPipeline")
    with pytest.raises(ValueError, match="FluxPipeline"):
        ml.assemble_variant(str(tmp_path / "p"), standard, [other])
