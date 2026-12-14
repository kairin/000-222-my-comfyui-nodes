"""Offline unit tests for scripts/native_editor_check.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from custom_nodes.comfygo_model_registry import native_record
from scripts import native_editor_check


class FakeDevToolsTransport:
    """In-memory DevTools transport recording evaluated JS expressions."""

    def __init__(self, response: Any) -> None:
        self.response = response
        self.expressions: list[str] = []

    def evaluate(self, expression: str) -> Any:
        self.expressions.append(expression)
        return self.response


def _minimal_record() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "reference_versions": {"comfyui": "0.48.2", "frontend": "1.61.13"},
        "editor_reference": {"comfyui": "0.0.0", "frontend": "0.0.0"},
        "editor_templates": {},
        "decisions": [
            {
                "id": "OD-1",
                "state": "in_force",
                "text": "Synthetic test decision.",
            }
        ],
        "entries": [
            {
                "class_name": "DemoOwnText",
                "kind": "own",
                "pack": "demo_pack",
                "map_verdict": "native_node",
                "workflows": 1,
                "instances": 1,
                "replacement_type": "builtin_layout",
                "layout": {
                    "nodes": [
                        {
                            "key": "prim",
                            "class_type": "PrimitiveStringMultiline",
                            "values": {},
                        }
                    ],
                    "links": [],
                    "inputs": {},
                    "unused_inputs": [],
                    "outputs": {"0": "prim.0"},
                    "widgets": {"text": "prim.value"},
                    "dropped_widgets": {},
                    "bypass": "keep_mode",
                },
                "builtin_nodes": [
                    {
                        "name": "PrimitiveStringMultiline",
                        "flag": "none",
                        "inputs": ["value"],
                    }
                ],
                "behaviours": {
                    "bypass": {"kept": "yes"},
                    "mute": {"kept": "yes"},
                    "missing_input": {"kept": "yes"},
                    "browser_script": {"kept": "not_applicable"},
                },
                "tests": [],
                "status": "candidate",
                "blocked_by": [],
                "updated": "2026-12-13",
            }
        ],
    }


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://192.168.1.50:9222",
        "http://example.com:9222",
        "ws://0.0.0.0:9222/devtools/page/1",
        "ftp://127.0.0.1:9222",
        "",
    ],
)
def test_rejects_non_loopback_cdp_url_with_exit_2(bad_url: str, tmp_path: Path) -> None:
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(_minimal_record()), encoding="utf-8")
    rc = native_editor_check.main(
        ["capture", "--cdp-url", bad_url, "--record", str(rec_path)]
    )
    assert rc == 2


@pytest.mark.parametrize("bad_port", ["0", "65536", "-1"])
def test_rejects_invalid_port_with_exit_2(bad_port: str, tmp_path: Path) -> None:
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(_minimal_record()), encoding="utf-8")
    rc = native_editor_check.main(
        ["capture", "--port", bad_port, "--record", str(rec_path)]
    )
    assert rc == 2


@pytest.mark.parametrize(
    "good_url",
    [
        "http://127.0.0.1:9222",
        "http://localhost:9222",
        "http://[::1]:9222",
        "ws://127.0.0.1:9222/devtools/page/abc",
    ],
)
def test_accepts_loopback_cdp_urls(good_url: str) -> None:
    assert native_editor_check.validate_loopback_cdp_url(good_url) == good_url


def test_normalize_editor_template_strips_fields_and_zeroes_links() -> None:
    raw_node = {
        "id": 42,
        "pos": [100, 200],
        "order": 3,
        "type": "ImageScale",
        "inputs": [
            {"name": "image", "type": "IMAGE", "link": 99},
            {
                "name": "width",
                "type": "INT",
                "link": 100,
                "widget": {"name": "width"},
            },
        ],
        "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [101, 102]}],
        "widgets_values": [512],
        "widgets_values_named": {"width": 512},
    }
    tpl = native_editor_check.normalize_editor_template(
        "ImageScale", raw_node, ["width"]
    )
    assert set(tpl.keys()) == {"class_type", "node", "widget_names"}
    assert tpl["class_type"] == "ImageScale"
    assert tpl["widget_names"] == ["width"]
    for forbidden in ("id", "pos", "order"):
        assert forbidden not in tpl["node"]
    assert all(inp["link"] is None for inp in tpl["node"]["inputs"])
    assert all(out["links"] is None for out in tpl["node"]["outputs"])


def test_normalize_rejects_widget_count_mismatch() -> None:
    raw_node = {
        "inputs": [{"name": "value", "type": "STRING", "widget": {"name": "value"}}],
        "outputs": [{"name": "STRING", "type": "STRING", "links": None}],
        "widgets_values": ["a", "extra"],
    }
    with pytest.raises(native_editor_check.EditorCheckError):
        native_editor_check.normalize_editor_template("DemoNode", raw_node, ["value"])


def test_normalize_rejects_named_widget_key_mismatch() -> None:
    raw_node = {
        "inputs": [],
        "outputs": [],
        "widgets_values": ["a"],
        "widgets_values_named": {"other": "a"},
    }
    with pytest.raises(native_editor_check.EditorCheckError):
        native_editor_check.normalize_editor_template("DemoNode", raw_node, ["value"])


def test_capture_updates_record_atomically_and_passes_check_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(_minimal_record()), encoding="utf-8")

    fake_response = {
        "templates": {
            "DemoOwnText": {
                "class_type": "DemoOwnText",
                "serialized": {
                    "id": 1,
                    "pos": [0, 0],
                    "order": 0,
                    "inputs": [
                        {
                            "name": "text",
                            "type": "STRING",
                            "link": 5,
                            "widget": {"name": "text"},
                        }
                    ],
                    "outputs": [{"name": "STRING", "type": "STRING", "links": [6]}],
                    "widgets_values": ["hello"],
                    "widgets_values_named": {"text": "hello"},
                },
                "widget_names": ["text"],
            },
            "PrimitiveStringMultiline": {
                "class_type": "PrimitiveStringMultiline",
                "serialized": {
                    "id": 2,
                    "pos": [10, 20],
                    "order": 1,
                    "inputs": [
                        {
                            "name": "value",
                            "type": "STRING",
                            "link": None,
                            "widget": {"name": "value"},
                        }
                    ],
                    "outputs": [{"name": "STRING", "type": "STRING", "links": []}],
                    "widgets_values": [""],
                    "widgets_values_named": {"value": ""},
                },
                "widget_names": ["value"],
            },
        },
        "errors": [],
        "versions": {"comfyui": "0.48.2", "frontend": "1.61.13"},
    }
    transport = FakeDevToolsTransport(fake_response)

    rc = native_editor_check.main(
        ["--capture", "--port", "9222", "--record", str(rec_path)],
        client=transport,
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["captured"] == ["DemoOwnText", "PrimitiveStringMultiline"]

    updated = native_record.load_record(rec_path)
    assert updated["editor_reference"] == {
        "comfyui": "0.48.2",
        "frontend": "1.61.13",
    }
    assert set(updated["editor_templates"].keys()) == {
        "DemoOwnText",
        "PrimitiveStringMultiline",
    }
    assert native_record.check_record(updated) == []

    # Verify JS never clicks Run or queues prompts
    expr = transport.expressions[0]
    assert "w.serialize !== false" in expr
    assert "/prompt" not in expr
    assert "queuePrompt" not in expr
    assert ".click()" not in expr


def test_check_mode_passes_with_links_widgets_and_muted_omission(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wf_path = tmp_path / "workflow.json"
    wf_path.write_text(json.dumps({"nodes": [], "links": []}), encoding="utf-8")

    expected_path = tmp_path / "expected.json"
    expected_path.write_text(
        json.dumps(
            {
                "links": [
                    {
                        "origin_id": 1,
                        "origin_slot": 0,
                        "target_id": 2,
                        "target_slot": 0,
                    }
                ],
                "widgets": {"1": {"value": "synthetic"}},
                "api_prompt_links": [
                    {
                        "origin_id": "1",
                        "origin_slot": 0,
                        "target_id": "2",
                        "input_name": "source",
                    }
                ],
                "absent_in_prompt": [{"target_id": "4", "input_name": "source"}],
            }
        ),
        encoding="utf-8",
    )

    transport = FakeDevToolsTransport(
        {
            "missing_nodes": [],
            "nodes": [
                {
                    "id": 1,
                    "type": "PrimitiveStringMultiline",
                    "mode": 0,
                    "widgets": {"value": "synthetic"},
                },
                {"id": 2, "type": "PreviewAny", "mode": 0, "widgets": {}},
                {
                    "id": 3,
                    "type": "PrimitiveStringMultiline",
                    "mode": 2,
                    "widgets": {"value": "muted"},
                },
                {"id": 4, "type": "PreviewAny", "mode": 0, "widgets": {}},
            ],
            "links": [
                {
                    "id": 10,
                    "origin_id": 1,
                    "origin_slot": 0,
                    "target_id": 2,
                    "target_slot": 0,
                    "type": "STRING",
                },
                {
                    "id": 11,
                    "origin_id": 3,
                    "origin_slot": 0,
                    "target_id": 4,
                    "target_slot": 0,
                    "type": "STRING",
                },
            ],
            "api_prompt": {
                "1": {
                    "class_type": "PrimitiveStringMultiline",
                    "inputs": {"value": "synthetic"},
                },
                "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
                "4": {"class_type": "PreviewAny", "inputs": {}},
            },
        }
    )

    rc = native_editor_check.main(
        [
            "check",
            "--cdp-url",
            "http://127.0.0.1:9222",
            "--workflow",
            str(wf_path),
            "--expected",
            str(expected_path),
        ],
        client=transport,
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["missing_nodes"] == []
    assert report["muted_omissions_ok"] is True
    assert report["widgets_by_node"]["1"] == {"value": "synthetic"}
    assert report["muted_nodes_checked"][0]["outgoing_graph_links"] == 1
    assert report["muted_nodes_checked"][0]["present_in_api_prompt"] == 0

    expr = transport.expressions[0]
    assert "/prompt" not in expr
    assert "queuePrompt" not in expr
    assert ".click()" not in expr


def test_check_mode_fails_on_missing_node_and_muted_leak(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wf_path = tmp_path / "workflow.json"
    wf_path.write_text(json.dumps({"nodes": [], "links": []}), encoding="utf-8")

    transport = FakeDevToolsTransport(
        {
            "missing_nodes": [{"id": 9, "type": "NonExistentNode"}],
            "nodes": [
                {"id": 3, "type": "PrimitiveString", "mode": 2, "widgets": {}},
                {"id": 4, "type": "PreviewAny", "mode": 0, "widgets": {}},
            ],
            "links": [
                {
                    "id": 11,
                    "origin_id": 3,
                    "origin_slot": 0,
                    "target_id": 4,
                    "target_slot": 0,
                    "type": "STRING",
                }
            ],
            "api_prompt": {
                "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}}
            },
        }
    )

    rc = native_editor_check.main(
        [
            "--check",
            "--cdp-url",
            "http://localhost:9222",
            "--workflow",
            str(wf_path),
        ],
        client=transport,
    )
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["muted_omissions_ok"] is False
    assert len(report["missing_nodes"]) == 1
    assert len(report["mismatches"]) >= 2
