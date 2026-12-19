"""One row per LoRA found: discovery with repos, rescan, selection and unloading (no GPU, no model)."""
import json

import pytest

import app
import qwen_lora


def make_loras(tmp_path, entries):
    """entries: [(repo, file)] -> creates the files and a manifest; returns (glob, manifest path)."""
    manifest = []
    for repo, file in entries:
        d = tmp_path / repo.replace("/", "__")
        d.mkdir(exist_ok=True)
        (d / file).write_bytes(b"")
        manifest.append({"file": file, "repo": repo, "path_in_repo": file})
    mpath = tmp_path / "lora_manifest.json"
    mpath.write_text(json.dumps(manifest))
    return str(tmp_path / "**" / "*.safetensors"), str(mpath)


def test_discover_carries_the_repo_from_the_manifest(tmp_path):
    g, m = make_loras(tmp_path, [("o/a", "x.safetensors"), ("o/b", "y.safetensors")])
    found = qwen_lora.discover([g], m)
    assert {n: i.repo for n, i in found.items()} == {"x": "o/a", "y": "o/b"}


def test_discover_without_manifest_has_no_repo(tmp_path):
    g, _ = make_loras(tmp_path, [("o/a", "x.safetensors")])
    (tmp_path / "lora_manifest.json").unlink()
    found = qwen_lora.discover([g], str(tmp_path / "missing.json"))
    assert {n: i.repo for n, i in found.items()} == {"x": ""}


@pytest.mark.parametrize("count", [0, 1, 10, 20])
def test_one_entry_per_lora_found(tmp_path, monkeypatch, count):
    g, m = make_loras(tmp_path, [(f"o/r{i}", f"l{i}.safetensors") for i in range(count)])
    monkeypatch.setenv("QWEN_LORA_GLOBS", g)
    monkeypatch.setenv("QWEN_LORA_MANIFEST", m)
    assert len(app.rescan()) == count


def test_rescan_picks_up_a_new_lora_without_restart(tmp_path, monkeypatch):
    g, m = make_loras(tmp_path, [("o/a", "x.safetensors")])
    monkeypatch.setenv("QWEN_LORA_GLOBS", g)
    monkeypatch.setenv("QWEN_LORA_MANIFEST", m)
    assert list(app.rescan()) == ["x"]
    make_loras(tmp_path, [("o/a", "x.safetensors"), ("o/b", "new.safetensors")])   # the list grew on Drive
    assert list(app.rescan()) == ["x", "new"]


def test_selected_picks_keeps_only_switched_on_and_existing():
    state = {"a": [True, 0.5], "b": [False, 1.0], "gone": [True, 1.0]}
    assert app.selected_picks(state, {"a", "b"}) == [("a", 0.5)]
    assert app.selected_picks({}, {"a"}) == []


class FakePipe:
    def __init__(self):
        self.calls = []

    def delete_adapters(self, names): self.calls.append(("delete", sorted(names)))
    def disable_lora(self): self.calls.append(("disable",))
    def enable_lora(self): self.calls.append(("enable",))
    def set_adapters(self, names, adapter_weights): self.calls.append(("set", names, adapter_weights))


@pytest.fixture
def fake_loaded(monkeypatch):
    app._loaded.clear()

    def ensure(pipe, name):
        app._loaded[name] = {"modules": 1, "fused_mlp_split": 0, "unmatched": []}
        return app._loaded[name]

    monkeypatch.setattr(app, "ensure_lora", ensure)
    yield
    app._loaded.clear()


def test_switched_off_loras_are_unloaded(fake_loaded):
    pipe = FakePipe()
    app.apply_loras(pipe, [("a", 1.0), ("b", 0.5)])
    assert set(app._loaded) == {"a", "b"}
    app.apply_loras(pipe, [("b", 0.5)])                       # a switched off
    assert ("delete", ["a"]) in pipe.calls and set(app._loaded) == {"b"}
    app.apply_loras(pipe, [])                                 # all off
    assert ("delete", ["b"]) in pipe.calls and ("disable",) in pipe.calls and not app._loaded


def test_many_active_loras_gives_a_warning(fake_loaded):
    note = app.apply_loras(FakePipe(), [(f"l{i}", 1.0) for i in range(app.WARN_ACTIVE + 1)])
    assert "WARNING" in note
    assert "WARNING" not in app.apply_loras(FakePipe(), [("l0", 1.0)])


def test_app_builds_with_the_dynamic_rows(tmp_path, monkeypatch):
    g, m = make_loras(tmp_path, [("o/a", "x.safetensors"), ("o/b", "y.safetensors")])
    monkeypatch.setenv("QWEN_LORA_GLOBS", g)
    monkeypatch.setenv("QWEN_LORA_MANIFEST", m)
    app.rescan()
    demo = app.build()
    cfg = demo.get_config_file()
    assert any(r for r in cfg["components"] if r.get("props", {}).get("label") == "Generate" or r.get("props", {}).get("value") == "Generate")
    assert any("renderable" in str(d).lower() or d.get("render_id") is not None for d in cfg["dependencies"] if isinstance(d, dict)) or demo.renderables
