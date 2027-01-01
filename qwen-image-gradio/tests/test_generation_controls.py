import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import app
import gradio as gr
import pytest
from gradio.context import LocalContext
from PIL import Image
from tabs import cull_ingest, generation, ideogram


def test_sizes():
    assert generation.dimensions("16:9", "2K") == (2048, 1152)
    assert generation.dimensions("9:16", "1.5K") == (864, 1536)
    for ratio in generation.RATIOS:
        for key, edge in generation.SIZES.items():
            w, h = generation.dimensions(ratio, key)
            assert max(w, h) == edge and min(w, h) >= 256
            assert w % 32 == h % 32 == 0


def test_destination_rejects_escape(tmp_path):
    root = tmp_path / "outputs"
    assert generation.output_dir(root, "one/two") == root / "one/two"
    (root / "link").symlink_to(tmp_path)
    for folder in ("../other", "link/other", str(tmp_path)):
        with pytest.raises(gr.Error):
            generation.output_dir(root, folder)
    assert not (tmp_path / "other").exists()


def test_qwen_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "OUT_DIR", tmp_path)

    updates = []

    def fake(*args, target, **kwargs):
        assert target == tmp_path / "project"
        kwargs["progress"](1, desc="Done")
        return f"{args[7]}.png", "ok"

    monkeypatch.setattr(app, "generate", fake)
    outputs = list(
        app.qwen_batch(
            4,
            "project",
            "test",
            "",
            [],
            1024,
            1024,
            40,
            1,
            7,
            {},
            "original",
            "standard",
            None,
            None,
            0,
            0,
            0,
            0,
            None,
            progress=lambda value, desc: updates.append((value, desc)),
        )
    )
    assert [item[0] for item in outputs] == ["7.png", "8.png", "9.png", "10.png"]
    assert [len(item[2]["value"]) for item in outputs] == [1, 2, 3, 4]
    assert updates == [(i / 4, f"Image {i}/4 · Done") for i in range(1, 5)]
    for bad in (0, 17, 1.1):
        with pytest.raises(gr.Error):
            generation.seeds(bad, 1, False, 100)


def test_ideogram_batches_and_comparisons(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(
        ideogram, "_run", lambda *a: (Image.new("RGB", (32, 32)), "", {"image": 1.0})
    )
    monkeypatch.setattr(
        ideogram, "save_png", lambda img, prefix: str(tmp_path / "example.png")
    )
    args = (2, "examples", "test", [], 512, 512, 1024, 12, 7, False, True, False)
    outputs = list(ideogram.batch(*args, "Stock", [], 1.0, ""))
    assert [r[1] for r in outputs] == [7, 8]
    compare = list(
        ideogram.compare_batch(*args, list(ideogram.ENCODERS)[:2], [], 1.0, "")
    )
    assert len(compare[-1][0]) == 4
    files = sorted((tmp_path / "examples").rglob("*.png"))
    assert len(files) == 6
    assert len({f.parent for f in files}) == 6
    assert all(f.with_suffix(".md").is_file() for f in files)
    assert (
        sorted(
            json.loads(Path(f).with_suffix(".json").read_text())["seed"] for f in files
        )
        == [7] * 3 + [8] * 3
    )


def test_folder_picker_lists_only_output_folders(tmp_path):
    root = tmp_path / "outputs"
    generation.output_dir(root, "one/two")
    (root / "outside").symlink_to(tmp_path)
    (root / "ignore.png").touch()
    assert generation.folder_choices(root) == ["one"]
    assert generation.folder_choices(root / "one") == ["two"]


def test_private_home_browser_and_public_boundary(tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / "outputs"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GRADIO_SERVER_NAME", "127.0.0.1")
    monkeypatch.setenv("QWEN_SHARE", "0")
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("HOSTED", raising=False)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    pictures = home / "Pictures" / "My project"
    assert generation.output_dir(root, str(pictures)) == pictures
    (pictures / "example.jpg").touch()
    assert cull_ingest.collect([], str(pictures)) == ([str(pictures / "example.jpg")], "folder")
    assert generation.folder_choices(home) == ["Pictures"]
    with pytest.raises(gr.Error):
        generation.allowed_folder(root, str(home / ".config"))
    monkeypatch.setenv("QWEN_SHARE", "1")
    with pytest.raises(gr.Error):
        generation.allowed_folder(root, str(pictures))
    assert generation.output_dir(root, "project") == root / "project"


@pytest.mark.parametrize(
    ("setting", "value"),
    [("QWEN_SHARE", "1"), ("GRADIO_SERVER_NAME", "0.0.0.0"), ("SPACE_ID", "owner/app"), ("HOSTED", "1")],
)
def test_shared_servers_reject_local_folders(tmp_path, monkeypatch, setting, value):
    for name in ("QWEN_SHARE", "GRADIO_SERVER_NAME", "SPACE_ID", "HOSTED", "COLAB_RELEASE_TAG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(setting, value)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert not generation.home_enabled()
    with pytest.raises(gr.Error):
        generation.allowed_folder(tmp_path / "outputs", str(tmp_path / "Pictures"))
    assert not cull_ingest.folder_allowed()
    with pytest.raises(gr.Error, match="upload the photos"):
        cull_ingest.collect([], str(tmp_path))
    assert cull_ingest.collect(["photo.jpg"]) == (["photo.jpg"], "upload")


def test_frame_preview_tracks_actual_pixel_dimensions():
    assert "3:4 · Portrait" in generation.frame_preview(768, 1024)
    assert "width:84.00px;height:112.00px" in generation.frame_preview(768, 1024)
    assert "4:3 · Landscape" in generation.frame_preview(1024, 768)
    assert "1:1 · Square" in generation.frame_preview(2048, 2048)
    assert "reference" in generation.frame_preview(0, 0)


def test_selection_state_helpers_and_sha256(tmp_path):
    empty = generation.new_selection_state()
    assert empty == {
        "items": [],
        "active_index": None,
        "locked": False,
        "downstream_approved": False,
        "cleared": False,
        "revision": 0,
    }
    assert generation.selection_summary(empty) == "No active selection"

    file_path = tmp_path / "sample.png"
    pil_img = Image.new("RGB", (16, 16), (12, 34, 56))
    pil_img.save(file_path)
    expected_file_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
    assert generation.sha256_of_item(file_path) == expected_file_sha
    assert generation.sha256_of_item(str(file_path)) == expected_file_sha
    assert len(generation.sha256_of_item(pil_img)) == 64
    assert (
        generation.sha256_of_item("synthetic-2.png")
        == hashlib.sha256(b"synthetic-2.png").hexdigest()
    )

    s1, img1, sum1 = generation.record_stream_item(empty, "synthetic-1.png", 101)
    assert empty["items"] == []
    assert img1 == "synthetic-1.png"
    assert s1["active_index"] == 0 and not s1["locked"] and s1["downstream_approved"]
    assert "Active item 1/1 · seed 101" in sum1

    s2, img2, _ = generation.record_stream_item(s1, str(file_path), 102)
    assert len(s1["items"]) == 1
    assert img2 == str(file_path)
    assert s2["active_index"] == 1

    locked, selected_img, locked_sum = generation.select_item(s2, 1)
    assert not s2["locked"]
    assert selected_img == str(file_path)
    assert locked["active_index"] == 1 and locked["locked"] and locked["downstream_approved"]
    assert expected_file_sha[:12] in locked_sum

    s3, active_after_3, sum3 = generation.record_stream_item(locked, "synthetic-3.png", 103)
    assert len(s3["items"]) == 3
    assert s3["items"][2]["image"] == "synthetic-3.png"
    assert s3["items"][2]["seed"] == 103
    assert active_after_3 == str(file_path)
    assert s3["active_index"] == 1 and s3["locked"] and s3["downstream_approved"]
    assert f"Active item 2/3 · seed 102 · sha256 {expected_file_sha[:12]} · storage: saved" == sum3

    for bad_index in (-1, 3, True):
        with pytest.raises(gr.Error):
            generation.select_item(s3, bad_index)


def test_qwen_batch_with_selection_preserves_locked_image_and_send(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "OUT_DIR", tmp_path)
    colors = {7: (255, 0, 0), 8: (0, 255, 0), 9: (0, 0, 255), 10: (255, 255, 0)}

    def fake(*args, target, **kwargs):
        seed_val = args[7]
        path = target / f"qwen-{seed_val}.png"
        Image.new("RGB", (16, 16), colors[seed_val]).save(path)
        kwargs["progress"](1, desc="Done")
        return str(path), "ok"

    monkeypatch.setattr(app, "generate", fake)

    stream = app.qwen_batch_with_selection(
        generation.new_selection_state(),
        3,
        "project",
        "test",
        "",
        [],
        1024,
        1024,
        40,
        1,
        7,
        {},
        "original",
        "standard",
        None,
        None,
        0,
        0,
        0,
        0,
        None,
        progress=lambda value, desc: None,
    )
    active1, _, gal1, st1, _ = next(stream)
    active2, _, gal2, st2, _ = next(stream)
    assert active1.endswith("qwen-7.png") and st1["active_index"] == 0
    assert active2.endswith("qwen-8.png") and st2["active_index"] == 1
    assert len(gal1["value"]) == 1 and len(gal2["value"]) == 2

    locked_state, locked_img, _ = generation.select_item(st2, 1)
    assert locked_img == active2
    active3, _, gal3, st3, sum3 = stream.send(locked_state)

    sha2 = generation.sha256_of_item(active2)
    assert active3 == active2
    assert st3["active_index"] == 1 and st3["locked"] and st3["downstream_approved"]
    assert len(st3["items"]) == 3
    assert st3["items"][1]["seed"] == 8 and st3["items"][1]["source_sha256"] == sha2
    assert st3["items"][2]["image"].endswith("qwen-9.png") and st3["items"][2]["seed"] == 9
    assert [row[0] for row in gal3["value"]] == [item["image"] for item in st3["items"]]
    assert f"Active item 2/3 · seed 8 · sha256 {sha2[:12]}" in sum3

    lay = app.layout.Layout(
        outer=None,
        inner={},
        parts={},
        group_of={"ideogram": "g-make", "yolo": "g-find"},
    )
    sent_single, group, tab = app._sender(lay, "yolo", as_list=False)(st3["items"][2]["image"], st3)
    assert sent_single == active2 and group.selected == "g-find" and tab.selected == "yolo"
    sent_list, _, _ = app._sender(lay, "ideogram", as_list=True)(st3["items"][2]["image"], st3)
    assert sent_list == [active2]

    token = LocalContext.request.set(gr.Request(session_hash="qwen-midstream-session"))
    try:
        def fake_concurrent(*args, target, **kwargs):
            seed_val = args[7]
            if seed_val == 9:
                generation.atomic_select_item(
                    generation.session_key("qwen"),
                    generation.new_selection_state(),
                    1,
                )
            return fake(*args, target=target, **kwargs)

        monkeypatch.setattr(app, "generate", fake_concurrent)
        results = list(
            app.qwen_batch_with_selection(
                generation.new_selection_state(),
                3,
                "project-live",
                "test",
                "",
                [],
                1024,
                1024,
                40,
                1,
                7,
                {},
                "original",
                "standard",
                None,
                None,
                0,
                0,
                0,
                0,
                None,
                progress=lambda value, desc: None,
            )
        )
        final_img, _, final_gal, final_state, final_summary = results[-1]
        assert final_img.endswith("qwen-8.png")
        assert final_state["active_index"] == 1 and final_state["locked"]
        assert len(final_state["items"]) == 3 and len(final_gal["value"]) == 3
        assert "Active item 2/3 · seed 8" in final_summary
    finally:
        LocalContext.request.reset(token)


def test_ideogram_batch_with_selection_preserves_locked_image_for_edit_add_send(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_OUTPUT_DIR", str(tmp_path))
    palette = [(200, 10, 10), (10, 200, 10), (10, 10, 200)]
    calls = {"n": 0}

    def fake_run(*a):
        color = palette[calls["n"] % len(palette)]
        calls["n"] += 1
        return Image.new("RGB", (32, 32), color), f"cap-{calls['n']}", {"image": 1.0}

    saved = {"n": 0}

    def fake_save_png(img, prefix):
        saved["n"] += 1
        out_path = tmp_path / f"{prefix}{saved['n']}.png"
        img.save(out_path)
        return str(out_path)

    monkeypatch.setattr(ideogram, "_run", fake_run)
    monkeypatch.setattr(ideogram, "save_png", fake_save_png)

    args = (3, "examples", "test", [], 512, 512, 1024, 12, 7, False, True, False)
    stream = ideogram.batch_with_selection(generation.new_selection_state(), *args, "Stock", [], 1.0, "")

    out1, seed1, _, _, _, _, gal1, st1, _ = next(stream)
    out2, seed2, _, _, _, _, gal2, st2, _ = next(stream)
    assert seed1 == 7 and st1["active_index"] == 0
    assert seed2 == 8 and st2["active_index"] == 1
    assert len(gal1["value"]) == 1 and len(gal2["value"]) == 2

    locked_state, locked_img, _ = generation.select_item(st2, 1)
    assert locked_img == out2
    out3, seed3, _, _, history3, _, gal3, st3, sum3 = stream.send(locked_state)

    sha2 = generation.sha256_of_item(out2)
    path3 = st3["items"][2]["image"]
    assert out3 == out2
    assert seed3 == 8
    assert st3["active_index"] == 1 and st3["locked"] and st3["downstream_approved"]
    assert len(st3["items"]) == 3 and len(gal3["value"]) == 3
    assert st3["items"][1]["seed"] == 8 and st3["items"][1]["source_sha256"] == sha2
    assert st3["items"][2]["seed"] == 9 and path3 != out2
    assert f"Active item 2/3 · seed 8 · sha256 {sha2[:12]}" in sum3

    assert ideogram._edit_selected(path3, st3) == ([out2], "")
    assert ideogram._add_selected_ref(path3, ["existing.png"], st3) == ["existing.png", out2]

    lay = app.layout.Layout(
        outer=None,
        inner={},
        parts={},
        group_of={"qwen": "g-make", "yolo": "g-find"},
    )
    sent_to_qwen, _, _ = app._sender(lay, "qwen", as_list=True)(path3, st3)
    assert sent_to_qwen == [out2]
    sent_to_yolo, _, _ = app._sender(lay, "yolo", as_list=False)(path3, st3)
    assert sent_to_yolo == out2

    hist_state, hist_img, hist_sum = ideogram._show_history(history3, st3, SimpleNamespace(index=2))
    assert hist_img == out1
    assert hist_state["active_index"] == 0 and hist_state["locked"] and hist_state["downstream_approved"]
    assert "Active item 1/3 · seed 7" in hist_sum

    extra_img = tmp_path / "compare-only.png"
    Image.new("RGB", (16, 16), (99, 88, 77)).save(extra_img)
    hist_extra, extra_active, extra_sum = ideogram._show_history(
        [(str(extra_img), "Heretic: test"), *history3],
        hist_state,
        SimpleNamespace(index=0),
    )
    assert extra_active == str(extra_img)
    assert len(hist_extra["items"]) == 4 and hist_extra["active_index"] == 3 and hist_extra["locked"]
    assert generation.sha256_of_item(extra_img)[:12] in extra_sum

    prelocked_args = (1, "examples-locked", "test", [], 512, 512, 1024, 12, 15, False, True, False)
    prelocked_out = list(
        ideogram.batch_with_selection(st3, *prelocked_args, "Stock", history3, 1.0, "")
    )
    pl_img, pl_seed, _, _, _, _, pl_gal, pl_state, pl_sum = prelocked_out[-1]
    assert pl_img == out2 and pl_seed == 8
    assert pl_state["active_index"] == 1 and pl_state["locked"]
    assert len(pl_state["items"]) == 4 and len(pl_gal["value"]) == 4
    assert f"Active item 2/4 · seed 8 · sha256 {sha2[:12]}" in pl_sum


def test_clear_selection_invalidates_downstream_keeps_history_and_reselect_restores():
    state = generation.new_selection_state()
    state, img1, _ = generation.record_stream_item(state, "item-1.png", 11)
    state, img2, _ = generation.record_stream_item(state, "item-2.png", 12)
    state, img3, _ = generation.record_stream_item(state, "item-3.png", 13)
    state, _, _ = generation.select_item(state, 1)

    cleared, preview, clear_summary = generation.clear_selection(state)
    assert preview is None
    assert cleared["active_index"] is None
    assert cleared["locked"] is False
    assert cleared["downstream_approved"] is False
    assert [item["image"] for item in cleared["items"]] == [img1, img2, img3]
    assert "Selection cleared" in clear_summary and "3 item(s) kept in history" in clear_summary

    with pytest.raises(gr.Error, match="Select an image first"):
        generation.resolve_selected_image(cleared, fallback=img2)

    lay = app.layout.Layout(outer=None, inner={}, parts={}, group_of={"yolo": "g-find"})
    with pytest.raises(gr.Error, match="Select an image first"):
        app._sender(lay, "yolo", as_list=False)(img2, cleared)
    with pytest.raises(gr.Error, match="Select an image first"):
        ideogram._edit_selected(img2, cleared)
    with pytest.raises(gr.Error, match="Select an image first"):
        ideogram._add_selected_ref(img2, [], cleared)

    restored, restored_img, restored_summary = generation.select_item(cleared, 1)
    assert restored_img == img2
    assert restored["active_index"] == 1 and restored["locked"] and restored["downstream_approved"]
    assert generation.resolve_selected_image(restored, fallback=img3) == img2
    assert app._sender(lay, "yolo", as_list=False)(img3, restored)[0] == img2
    assert "Active item 2/3 · seed 12" in restored_summary


def test_build_exposes_selection_state_for_qwen_and_ideogram():
    demo = app.build()
    clear_buttons = [
        b for b in demo.blocks.values()
        if b.__class__.__name__ == "Button" and getattr(b, "value", None) == "Clear selection"
    ]
    assert len(clear_buttons) == 2
    with gr.Blocks():
        parts = ideogram.build(send_to=[("qwen", "Qwen-Image 2.1")])
    assert "selection" in parts and isinstance(parts["selection"], gr.State)


def test_concurrent_atomic_stream_and_select_preserves_lock_and_all_items():
    key = ("race-select-session", "qwen")
    state = generation.atomic_reset_batch(key, generation.new_selection_state())
    stale_rev_1 = dict(state)
    state, _, _ = generation.atomic_record_stream_item(key, state, "base-0.png", 10)
    state, _, _ = generation.atomic_record_stream_item(key, state, "base-1.png", 11)
    start_rev = state["revision"]

    barrier = threading.Barrier(9)
    revisions = []
    errors = []
    results_lock = threading.Lock()

    def run_select():
        try:
            barrier.wait(timeout=5)
            updated, active_img, _ = generation.atomic_select_item(key, stale_rev_1, 1)
            with results_lock:
                revisions.append(updated["revision"])
            assert active_img == "base-1.png"
        except Exception as exc:  # noqa: BLE001
            with results_lock:
                errors.append(exc)

    def run_stream(idx):
        try:
            barrier.wait(timeout=5)
            updated, _, _ = generation.atomic_record_stream_item(
                key, stale_rev_1, f"wave1-{idx}.png", 100 + idx
            )
            with results_lock:
                revisions.append(updated["revision"])
        except Exception as exc:  # noqa: BLE001
            with results_lock:
                errors.append(exc)

    threads = [threading.Thread(target=run_select)] + [
        threading.Thread(target=run_stream, args=(i,)) for i in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors

    wave2_barrier = threading.Barrier(6)
    wave2_actives = []

    def run_stream_after_lock(idx):
        try:
            wave2_barrier.wait(timeout=5)
            updated, active_img, _ = generation.atomic_record_stream_item(
                key, stale_rev_1, f"wave2-{idx}.png", 200 + idx
            )
            with results_lock:
                revisions.append(updated["revision"])
                wave2_actives.append(active_img)
        except Exception as exc:  # noqa: BLE001
            with results_lock:
                errors.append(exc)

    wave2_threads = [threading.Thread(target=run_stream_after_lock, args=(i,)) for i in range(6)]
    for thread in wave2_threads:
        thread.start()
    for thread in wave2_threads:
        thread.join(timeout=5)
    assert not errors

    assert sorted(revisions) == list(range(start_rev + 1, start_rev + 16))
    assert wave2_actives == ["base-1.png"] * 6

    final_state = generation.latest_session_selection(key, generation.new_selection_state())
    assert final_state["revision"] == start_rev + 15
    assert len(final_state["items"]) == 16
    assert [item["index"] for item in final_state["items"]] == list(range(16))
    assert final_state["active_index"] == 1
    assert final_state["locked"] is True
    assert final_state["downstream_approved"] is True
    assert final_state["cleared"] is False


def test_concurrent_atomic_clear_never_resurrects_downstream_approval():
    session_hash = "race-clear-session"
    key = (session_hash, "ideogram")
    state = generation.atomic_reset_batch(key, generation.new_selection_state())
    state, _, _ = generation.atomic_record_stream_item(key, state, "init-0.png", 20)
    pre_clear_state, _, _ = generation.atomic_record_stream_item(key, state, "init-1.png", 21)
    start_rev = pre_clear_state["revision"]

    barrier = threading.Barrier(7)
    revisions = []
    errors = []
    results_lock = threading.Lock()

    def run_clear():
        try:
            barrier.wait(timeout=5)
            updated, preview, _ = generation.atomic_clear_selection(key, pre_clear_state)
            with results_lock:
                revisions.append(updated["revision"])
            assert preview is None
        except Exception as exc:  # noqa: BLE001
            with results_lock:
                errors.append(exc)

    def run_stream(idx):
        try:
            barrier.wait(timeout=5)
            updated, _, _ = generation.atomic_record_stream_item(
                key, pre_clear_state, f"race-clear-{idx}.png", 300 + idx
            )
            with results_lock:
                revisions.append(updated["revision"])
        except Exception as exc:  # noqa: BLE001
            with results_lock:
                errors.append(exc)

    threads = [threading.Thread(target=run_clear)] + [
        threading.Thread(target=run_stream, args=(i,)) for i in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors

    post_clear_barrier = threading.Barrier(4)
    post_clear_results = []

    def run_after_clear(idx):
        try:
            post_clear_barrier.wait(timeout=5)
            updated, active_img, _ = generation.atomic_record_stream_item(
                key, pre_clear_state, f"post-clear-{idx}.png", 400 + idx
            )
            with results_lock:
                revisions.append(updated["revision"])
                post_clear_results.append((active_img, updated["downstream_approved"], updated["cleared"]))
        except Exception as exc:  # noqa: BLE001
            with results_lock:
                errors.append(exc)

    after_threads = [threading.Thread(target=run_after_clear, args=(i,)) for i in range(4)]
    for thread in after_threads:
        thread.start()
    for thread in after_threads:
        thread.join(timeout=5)
    assert not errors

    assert sorted(revisions) == list(range(start_rev + 1, start_rev + 12))
    assert post_clear_results == [(None, False, True)] * 4

    final_state = generation.latest_session_selection(key, pre_clear_state)
    assert final_state["revision"] == start_rev + 11
    assert len(final_state["items"]) == 12
    assert final_state["active_index"] is None
    assert final_state["locked"] is False
    assert final_state["downstream_approved"] is False
    assert final_state["cleared"] is True

    token = LocalContext.request.set(gr.Request(session_hash=session_hash))
    try:
        lay = app.layout.Layout(outer=None, inner={}, parts={}, group_of={"yolo": "g-find"})
        with pytest.raises(gr.Error, match="Select an image first"):
            generation.resolve_selected_image(final_state, fallback="init-1.png")
        with pytest.raises(gr.Error, match="Select an image first"):
            ideogram._edit_selected("init-1.png", pre_clear_state)
        with pytest.raises(gr.Error, match="Select an image first"):
            ideogram._add_selected_ref("init-1.png", [], pre_clear_state)
        with pytest.raises(gr.Error, match="Select an image first"):
            app._sender(lay, "yolo", as_list=False, source_scope="ideogram")("init-1.png", pre_clear_state)

        reselected, active_img, _ = generation.atomic_select_item(key, pre_clear_state, 5)
        assert reselected["revision"] == final_state["revision"] + 1
        assert reselected["active_index"] == 5
        assert reselected["locked"] is True
        assert reselected["downstream_approved"] is True
        assert reselected["cleared"] is False
        assert active_img == reselected["items"][5]["image"]
        assert ideogram._edit_selected("init-1.png", pre_clear_state) == ([active_img], "")
        assert app._sender(lay, "yolo", as_list=False, source_scope="ideogram")(
            "init-1.png", pre_clear_state
        )[0] == active_img
    finally:
        LocalContext.request.reset(token)

    cleared_again, _, _ = generation.atomic_clear_selection(key, pre_clear_state)
    assert cleared_again["cleared"] is True and cleared_again["downstream_approved"] is False
    next_batch = generation.atomic_reset_batch(key, cleared_again)
    assert next_batch["cleared"] is False and len(next_batch["items"]) == 12
    resumed, resumed_img, _ = generation.atomic_record_stream_item(key, next_batch, "new-batch-0.png", 500)
    assert resumed_img == "new-batch-0.png"
    assert resumed["active_index"] == 12 and resumed["downstream_approved"] is True


def test_qwen_midstream_clear_keeps_downstream_blocked(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "OUT_DIR", tmp_path)

    def fake_with_midstream_clear(*args, target, **kwargs):
        seed_val = args[7]
        if seed_val == 9:
            generation.atomic_clear_selection(
                generation.session_key("qwen"),
                generation.new_selection_state(),
            )
        path = target / f"clear-{seed_val}.png"
        Image.new("RGB", (16, 16), (seed_val * 10 % 255, 50, 100)).save(path)
        kwargs["progress"](1, desc="Done")
        return str(path), "ok"

    monkeypatch.setattr(app, "generate", fake_with_midstream_clear)
    token = LocalContext.request.set(gr.Request(session_hash="qwen-midstream-clear"))
    try:
        results = list(
            app.qwen_batch_with_selection(
                generation.new_selection_state(),
                3,
                "project-clear",
                "test",
                "",
                [],
                1024,
                1024,
                40,
                1,
                7,
                {},
                "original",
                "standard",
                None,
                None,
                0,
                0,
                0,
                0,
                None,
                progress=lambda value, desc: None,
            )
        )
        final_img, _, final_gal, final_state, final_summary = results[-1]
        assert final_img is None
        assert final_state["active_index"] is None
        assert final_state["downstream_approved"] is False
        assert final_state["cleared"] is True
        assert len(final_state["items"]) == 3 and len(final_gal["value"]) == 3
        assert "Selection cleared" in final_summary and "3 item(s) kept in history" in final_summary
        lay = app.layout.Layout(outer=None, inner={}, parts={}, group_of={"yolo": "g-find"})
        with pytest.raises(gr.Error, match="Select an image first"):
            app._sender(lay, "yolo", as_list=False, source_scope="qwen")("clear-9.png", results[1][3])
    finally:
        LocalContext.request.reset(token)


def test_three_way_concurrent_race_monotonic_revisions_and_no_lost_items():
    key = ("three-way-race", "qwen")
    state = generation.atomic_reset_batch(key, generation.new_selection_state())
    state, _, _ = generation.atomic_record_stream_item(key, state, "seed-0.png", 1)
    stale, _, _ = generation.atomic_record_stream_item(key, state, "seed-1.png", 2)
    start_rev = stale["revision"]

    barrier = threading.Barrier(12)
    revisions = []
    errors = []
    lock = threading.Lock()

    def worker(fn):
        try:
            barrier.wait(timeout=5)
            updated, _, _ = fn()
            with lock:
                revisions.append(updated["revision"])
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)

    tasks = (
        [
            lambda i=i: generation.atomic_record_stream_item(
                key, stale, f"three-way-{i}.png", 10 + i
            )
            for i in range(8)
        ]
        + [lambda: generation.atomic_select_item(key, stale, 0)]
        + [lambda: generation.atomic_select_item(key, stale, 1)]
        + [lambda: generation.atomic_clear_selection(key, stale)]
        + [lambda: generation.atomic_clear_selection(key, stale)]
    )
    threads = [threading.Thread(target=worker, args=(fn,)) for fn in tasks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert not errors
    assert sorted(revisions) == list(range(start_rev + 1, start_rev + 13))
    final_state = generation.latest_session_selection(key, stale)
    assert final_state["revision"] == start_rev + 12
    assert len(final_state["items"]) == 10
    assert [item["index"] for item in final_state["items"]] == list(range(10))
