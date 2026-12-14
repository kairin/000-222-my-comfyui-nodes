"""Failing unit tests for workflow_migrate (Feature 009 T041, T086, T087, T089)."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import pathlib
import shutil
import threading
import time

import pytest

from custom_nodes.comfygo_model_registry import workflow_migrate

FIXTURES_DIR = pathlib.Path(__file__).resolve().parent / "fixtures" / "native_migration"
RECORD_PATH = FIXTURES_DIR / "migrate_record.json"
MODES_WIDGETS_PATH = FIXTURES_DIR / "migrate_graph_modes_widgets.json"
SUBGRAPHS_FANOUT_PATH = FIXTURES_DIR / "migrate_subgraphs_fanout.json"
ID_REFS_REROUTES_PATH = FIXTURES_DIR / "migrate_id_refs_reroutes.json"
LARGE_PATH = FIXTURES_DIR / "migrate_large.json"

REPORT_KEYS = {
    "class_name",
    "input_sha256",
    "output",
    "replaced",
    "skipped",
    "links_reconnected",
    "links_removed",
    "check",
    "checkpoint_id",
    "dry_run",
}


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_fixture(
    src: pathlib.Path, tmp_path: pathlib.Path, name: str | None = None
) -> pathlib.Path:
    dst = tmp_path / (name or src.name)
    shutil.copy2(src, dst)
    return dst


def _nodes_by_id(graph: dict) -> dict[int, dict]:
    return {n["id"]: n for n in graph["nodes"]}


def test_modes_widgets_and_unused_inputs(tmp_path: pathlib.Path) -> None:
    wf_in = _copy_fixture(MODES_WIDGETS_PATH, tmp_path, "wf_modes.json")
    wf_out = tmp_path / "wf_modes.migrated.json"
    before_hash = _sha256(wf_in)

    code, report = workflow_migrate.migrate_workflow_file(
        wf_in,
        "DemoWidgetSwap",
        output_path=wf_out,
        record_path=RECORD_PATH,
        checkpoint_base=tmp_path,
    )

    assert code == 0
    assert _sha256(wf_in) == before_hash
    assert wf_out.is_file()
    assert set(report.keys()) >= REPORT_KEYS
    assert report["class_name"] == "DemoWidgetSwap"
    assert report["input_sha256"] == before_hash
    assert report["output"] == str(wf_out)
    assert report["dry_run"] is False
    assert report["checkpoint_id"]
    assert report["check"]["ok"] is True

    replaced_ids = {item["node_id"] for item in report["replaced"]}
    assert replaced_ids == {10, 11, 12, 13, 14}

    skipped_by_id = {item["node_id"]: item["reason"] for item in report["skipped"]}
    assert set(skipped_by_id.keys()) == {15, 16, 17, 18, 19, 20, 21}
    assert "bypassed node forwards unused input" in skipped_by_id[15]
    for reason in skipped_by_id.values():
        assert reason.strip()

    removed_links = {
        (item["link_id"], item["node_id"], item["input"])
        for item in report["links_removed"]
    }
    assert (3, 12, "unused_opt") in removed_links
    assert (5, 13, "unused_opt") in removed_links

    out_data = json.loads(wf_out.read_text(encoding="utf-8"))
    remaining_ids = {n["id"] for n in out_data["nodes"]}
    for old_id in replaced_ids:
        assert old_id not in remaining_ids
    for kept_id in skipped_by_id:
        assert kept_id in remaining_ids

    link_ids_present = {link[0] for link in out_data["links"]}
    assert 3 not in link_ids_present
    assert 5 not in link_ids_present
    assert 4 in link_ids_present
    assert 6 in link_ids_present

    new_nodes = [n for n in out_data["nodes"] if n["type"] == "DemoBuiltinText"]
    assert len(new_nodes) == 5
    by_text = {n["widgets_values_named"]["value"]: n for n in new_nodes}
    assert "named_wins" in by_text
    assert "wrong_pos" not in by_text
    assert "from_pos" in by_text
    assert "reversed_order" in by_text
    assert by_text["muted_node"]["mode"] == 2
    assert by_text["bypass_ok"]["mode"] == 4
    for node in new_nodes:
        assert node["widgets_values"] == [node["widgets_values_named"]["value"]]


def test_linked_mapped_widget_lacking_target_socket_skips(
    tmp_path: pathlib.Path,
) -> None:
    wf_in = tmp_path / "no_socket.json"
    wf_out = tmp_path / "no_socket.migrated.json"
    wf_in.write_text(
        json.dumps(
            {
                "last_node_id": 2,
                "last_link_id": 1,
                "nodes": [
                    {
                        "id": 1,
                        "type": "DemoProducer",
                        "pos": [0, 0],
                        "size": [140, 60],
                        "flags": {},
                        "order": 0,
                        "mode": 0,
                        "inputs": [],
                        "outputs": [{"name": "out", "type": "*", "links": [1]}],
                        "properties": {},
                        "widgets_values": [],
                    },
                    {
                        "id": 2,
                        "type": "DemoNoSocketSwap",
                        "pos": [200, 0],
                        "size": [200, 100],
                        "flags": {},
                        "order": 1,
                        "mode": 0,
                        "inputs": [
                            {
                                "name": "text",
                                "type": "STRING",
                                "widget": {"name": "text"},
                                "link": 1,
                            }
                        ],
                        "outputs": [
                            {
                                "name": "out_str",
                                "type": "STRING",
                                "links": None,
                            }
                        ],
                        "properties": {},
                        "widgets_values": ["x"],
                        "widgets_values_named": {"text": "x"},
                    },
                ],
                "links": [[1, 1, 0, 2, 0, "*"]],
                "groups": [],
                "config": {},
                "extra": {},
                "version": 0.4,
            }
        ),
        encoding="utf-8",
    )

    code, report = workflow_migrate.migrate_workflow_file(
        wf_in,
        "DemoNoSocketSwap",
        output_path=wf_out,
        record_path=RECORD_PATH,
        checkpoint_base=tmp_path,
    )
    assert code == 0
    assert report["replaced"] == []
    assert len(report["skipped"]) == 1
    assert report["skipped"][0]["node_id"] == 2


def test_subgraphs_fanout_and_boundary_counters(tmp_path: pathlib.Path) -> None:
    wf_in = _copy_fixture(SUBGRAPHS_FANOUT_PATH, tmp_path)
    wf_out = tmp_path / "subgraphs_out.json"

    code, report = workflow_migrate.migrate_workflow_file(
        wf_in,
        "DemoFanoutSwap",
        output_path=wf_out,
        record_path=RECORD_PATH,
        checkpoint_base=tmp_path,
    )
    assert code == 0
    assert report["check"]["ok"] is True

    replaced = {(item["graph"], item["node_id"]) for item in report["replaced"]}
    assert replaced == {("root", 2), ("sub-outer", 10), ("sub-inner", 21)}
    skipped = {(item["graph"], item["node_id"]) for item in report["skipped"]}
    assert skipped == {("sub-inner", 22)}

    out_data = json.loads(wf_out.read_text(encoding="utf-8"))
    assert out_data["last_node_id"] > 10
    assert out_data["last_link_id"] > 7

    # Root output fan-out to 3 consumers (links 3, 4, 5) preserved
    root_links = {link[0]: link for link in out_data["links"]}
    assert {3, 4, 5}.issubset(root_links.keys())
    consumer_targets = {root_links[lid][3] for lid in (3, 4, 5)}
    assert consumer_targets == {3, 4, 5}

    subs = {sg["id"]: sg for sg in out_data["definitions"]["subgraphs"]}
    sub_outer = subs["sub-outer"]
    assert sub_outer["state"]["lastNodeId"] > 20
    assert sub_outer["state"]["lastLinkId"] > 105
    # Boundary -10 input linkIds should include original 101 plus new fan-out link id
    in_img_links = sub_outer["inputs"][0]["linkIds"]
    assert 101 in in_img_links
    assert len(in_img_links) >= 2
    assert all(isinstance(lk, dict) for lk in sub_outer["links"])

    # Muted node 21 in sub-inner sets mode 2 on BOTH layout nodes (DemoBuiltinScale & DemoBuiltinSelect)
    sub_inner = subs["sub-inner"]
    inner_nodes = sub_inner["nodes"]
    assert any(n["id"] == 22 and n["type"] == "DemoFanoutSwap" for n in inner_nodes)
    new_inner = [
        n for n in inner_nodes if n["type"] in {"DemoBuiltinScale", "DemoBuiltinSelect"}
    ]
    assert len(new_inner) == 2
    assert all(n["mode"] == 2 for n in new_inner)


def test_ruling_r4_id_references_and_reroutes(tmp_path: pathlib.Path) -> None:
    wf_in = _copy_fixture(ID_REFS_REROUTES_PATH, tmp_path)
    wf_out = tmp_path / "id_refs_out.json"

    code, report = workflow_migrate.migrate_workflow_file(
        wf_in,
        "DemoWidgetSwap",
        output_path=wf_out,
        record_path=RECORD_PATH,
        checkpoint_base=tmp_path,
    )
    assert code == 0
    assert report["check"]["ok"] is True

    # Node 99 has link 2 (not in extra.links_added_by_ue) even though 99 is in links_added_by_ue
    replaced = {(item["graph"], item["node_id"]) for item in report["replaced"]}
    assert replaced == {("root", 99)}

    skipped = {
        (item["graph"], item["node_id"]): item["reason"] for item in report["skipped"]
    }
    expected_skipped = {
        ("root", 42): "properties",
        ("root", 43): "properties",
        ("root", 44): "properties",
        ("root", 45): "proxyWidgets",
        ("root", 46): "seed_widgets",
        ("root", 47): "ue_links",
        ("root", 48): "links_added_by_ue",
        ("root", 50): "reroute",
        ("sub-ref-a", 70): "widgets",
        ("sub-ref-b", 80): "proxyWidgets",
        ("sub-ref-b", 81): "proxyWidgets",
    }
    assert set(skipped.keys()) == set(expected_skipped.keys())
    for key, expected_substr in expected_skipped.items():
        assert expected_substr.lower() in skipped[key].lower()


def test_refusals_and_protected_roots(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wf_in = _copy_fixture(MODES_WIDGETS_PATH, tmp_path, "wf.json")
    wf_out = tmp_path / "wf.out.json"
    before_hash = _sha256(wf_in)

    for bad_class in ("MissingClass", "DemoUnverified", "DemoBlocked"):
        code, _ = workflow_migrate.migrate_workflow_file(
            wf_in,
            bad_class,
            output_path=wf_out,
            record_path=RECORD_PATH,
            checkpoint_base=tmp_path,
        )
        assert code == 2
        assert not wf_out.exists()
        assert _sha256(wf_in) == before_hash

    # output == input refused
    code_same, _ = workflow_migrate.migrate_workflow_file(
        wf_in,
        "DemoWidgetSwap",
        output_path=wf_in,
        record_path=RECORD_PATH,
        checkpoint_base=tmp_path,
    )
    assert code_same == 2
    assert _sha256(wf_in) == before_hash

    # COMFYGO_PROTECTED_ROOTS (T086)
    protected_dir = tmp_path / "protected_live"
    protected_dir.mkdir()
    protected_in = _copy_fixture(MODES_WIDGETS_PATH, protected_dir, "live.json")
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    monkeypatch.setenv(
        "COMFYGO_PROTECTED_ROOTS", f"{other_dir}{os.pathsep}{protected_dir}"
    )

    code_prot_in, _ = workflow_migrate.migrate_workflow_file(
        protected_in,
        "DemoWidgetSwap",
        output_path=tmp_path / "safe_out.json",
        record_path=RECORD_PATH,
        checkpoint_base=tmp_path,
    )
    assert code_prot_in == 2
    assert not (tmp_path / "safe_out.json").exists()

    code_prot_out, _ = workflow_migrate.migrate_workflow_file(
        wf_in,
        "DemoWidgetSwap",
        output_path=protected_dir / "out.json",
        record_path=RECORD_PATH,
        checkpoint_base=tmp_path,
    )
    assert code_prot_out == 2
    assert not (protected_dir / "out.json").exists()


def test_dry_run_writes_nothing_and_no_checkpoint(tmp_path: pathlib.Path) -> None:
    wf_in = _copy_fixture(MODES_WIDGETS_PATH, tmp_path, "dry.json")
    wf_out = tmp_path / "dry.migrated.json"
    ckpt_base = tmp_path / "ckpt"
    before_hash = _sha256(wf_in)

    code, report = workflow_migrate.migrate_workflow_file(
        wf_in,
        "DemoWidgetSwap",
        output_path=wf_out,
        dry_run=True,
        record_path=RECORD_PATH,
        checkpoint_base=ckpt_base,
    )
    assert code == 0
    assert report["dry_run"] is True
    assert report["input_sha256"] == before_hash
    assert not wf_out.exists()
    assert not ckpt_base.exists()


def test_host_get_object_info_only(tmp_path: pathlib.Path) -> None:
    wf_in = _copy_fixture(SUBGRAPHS_FANOUT_PATH, tmp_path, "host_test.json")
    wf_out = tmp_path / "host_test.migrated.json"
    object_info = {
        "DemoBuiltinScale": {
            "input": {
                "required": {
                    "image": ["IMAGE"],
                    "method": [["nearest", "bilinear", "bicubic", "area"]],
                }
            },
            "output": ["IMAGE"],
        },
        "DemoBuiltinSelect": {
            "input": {
                "required": {"a": ["IMAGE"], "b": ["IMAGE"], "cond": ["BOOLEAN"]}
            },
            "output": ["IMAGE"],
        },
    }
    requests_seen: list[tuple[str, str]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests_seen.append(("GET", self.path))
            if self.path == "/object_info":
                body = json.dumps(object_info).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            requests_seen.append(("POST", self.path))
            self.send_response(405)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host = f"http://127.0.0.1:{server.server_address[1]}"
        code, report = workflow_migrate.migrate_workflow_file(
            wf_in,
            "DemoFanoutSwap",
            output_path=wf_out,
            host=host,
            record_path=RECORD_PATH,
            checkpoint_base=tmp_path,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert code == 0
    assert report["check"]["ok"] is True
    assert requests_seen == [("GET", "/object_info")]


def test_large_fixture_under_5_seconds(tmp_path: pathlib.Path) -> None:
    wf_in = _copy_fixture(LARGE_PATH, tmp_path, "large.json")
    wf_out = tmp_path / "large.migrated.json"

    start = time.monotonic()
    code, report = workflow_migrate.migrate_workflow_file(
        wf_in,
        "DemoWidgetSwap",
        output_path=wf_out,
        record_path=RECORD_PATH,
        checkpoint_base=tmp_path,
    )
    elapsed = time.monotonic() - start

    assert code == 0
    assert report["check"]["ok"] is True
    assert len(report["replaced"]) == 150
    assert elapsed < 5.0
