"""Offline unit tests for Auto Remove-Replace v2 (T004-T010, D15)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
import uuid
import zlib
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "auto_remove_replace"
BUILD_PY = SCRIPTS_DIR / "build.py"
RUN_PY = SCRIPTS_DIR / "run.py"
MEASURE_PY = SCRIPTS_DIR / "measure.py"
CATALOGUE_JSON = SCRIPTS_DIR / "catalogue.json"
PUBLIC_PROFILE = SCRIPTS_DIR / "profile.public.json"
LOCAL_PROFILE = REPO_ROOT / "tmp" / "auto-remove-replace" / "profile.local.json"
PROMPTS_DIR = SCRIPTS_DIR / "prompts"
V1_SCRATCH_WF = (
    REPO_ROOT
    / "tmp"
    / "auto-remove-replace"
    / "v1-scratch"
    / "Auto_Remove_Replace.json"
)

IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
HOME_RE = re.compile(r"/home/[A-Za-z0-9._-]+")
PLAN_KEYS = {"lama_targets", "edit_targets", "anatomy_target", "edit_caption", "notes"}


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _write_rgb_png(
    path: Path, width: int, height: int, pixels: list[tuple[int, int, int]]
) -> None:
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        row_start = y * width
        for x in range(width):
            r, g, b = pixels[row_start + x]
            rows.extend((r, g, b))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _write_gray_png(path: Path, width: int, height: int, pixels: list[int]) -> None:
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        row_start = y * width
        rows.extend(pixels[row_start : row_start + width])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(bytes(rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


class _FakeResp:
    def __init__(self, status: int, data: Any) -> None:
        self.status = status
        self._data = (
            data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        )

    def read(self) -> bytes:
        return self._data


class _FakeHttpClient:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str]] = []

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> _FakeResp:
        self.calls.append((method, path))
        return self._handler(method, path, body, headers)

    def ws_track(self, client_id: str, prompt_id: str, timeout: float) -> list[str]:
        return ["1", "2"]

    def close(self) -> None:
        return None


def _run_uv(
    args: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    merged.pop("COMFYUI_URL", None)
    if env:
        merged.update(env)
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise RuntimeError("uv executable not found on PATH")
    return subprocess.run(
        [uv_bin, "run", "--no-project", *args],
        cwd=REPO_ROOT,
        env=merged,
        capture_output=True,
        text=True,
        check=False,
    )


class TestBuildAndGraph(unittest.TestCase):
    """T004 & T007: generator determinism, sample graph, and v1-parity checks."""

    def test_sample_graph_deterministic_and_subgraph_counted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sample_graph = tmp / "sample_graph.py"
            sample_graph.write_text(
                """EXPECTED_COUNTS = (0, 0)
def build_graph(b, p):
    b.add_subgraph_definition({
        "id": "11111111-1111-4111-8111-111111111111",
        "name": "Sub",
        "inputs": [],
        "outputs": [],
        "nodes": [
            {
                "id": 1,
                "type": "PreviewAny",
                "pos": [0, 0],
                "size": [200, 100],
                "inputs": [{"name": "source", "type": "*", "link": None}],
                "outputs": [],
                "widgets_values": [],
            }
        ],
        "links": [],
    })
    b.n("img", "LoadImage", pos=(0, 0), vals={"image": p["photo"]})
    b.n("scale", "ImageScaleToTotalPixels", pos=(400, 0), vals={"upscale_method": "lanczos", "megapixels": 2.0, "resolution_steps": 1}, links={"image": ("img", 0)})
    b.n("save", "SaveImage", pos=(800, 0), vals={"filename_prefix": "out"}, links={"images": ("scale", 0)})
    b.group("Main", ["img", "scale", "save"])
""",
                encoding="utf-8",
            )
            out1 = tmp / "out1.json"
            out2 = tmp / "out2.json"

            chk = _run_uv(
                ["python", str(BUILD_PY), "--graph", str(sample_graph), "--check"]
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)
            summary = json.loads(chk.stdout.strip())
            self.assertEqual(summary["nodes"], 4)

            b1 = _run_uv(
                [
                    "python",
                    str(BUILD_PY),
                    "--graph",
                    str(sample_graph),
                    "--out",
                    str(out1),
                ]
            )
            b2 = _run_uv(
                [
                    "python",
                    str(BUILD_PY),
                    "--graph",
                    str(sample_graph),
                    "--out",
                    str(out2),
                ]
            )
            self.assertEqual(b1.returncode, 0, b1.stderr)
            self.assertEqual(b2.returncode, 0, b2.stderr)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())

    def test_sample_broken_link_and_check_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ungrouped_graph = tmp / "ungrouped_graph.py"
            ungrouped_graph.write_text(
                """EXPECTED_COUNTS = (0, 0)
def build_graph(b, p):
    b.n("save", "SaveImage", pos=(0, 0), vals={"filename_prefix": "out"})
""",
                encoding="utf-8",
            )
            bad = _run_uv(
                ["python", str(BUILD_PY), "--graph", str(ungrouped_graph), "--check"]
            )
            self.assertEqual(bad.returncode, 1)
            self.assertEqual(
                len([ln for ln in bad.stderr.splitlines() if ln.strip()]), 1
            )

            build_mod = _load_module("arr_build_test", BUILD_PY)
            catalogue = build_mod._load_catalogue(CATALOGUE_JSON)
            profile = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))
            b = build_mod.GraphBuilder(catalogue, profile)
            b.n("img", "LoadImage", pos=(0, 0), vals={"image": profile["photo"]})
            b.n(
                "save",
                "SaveImage",
                pos=(400, 0),
                vals={"filename_prefix": "out"},
                links={"images": ("img", 0)},
            )
            b.group("Main", ["img", "save"])
            wf, _ = b.build()
            wf["links"][0][3] = 9999  # break target node id
            errs, _ = build_mod.run_checks(wf, catalogue, expected_counts=None)
            self.assertGreaterEqual(len(errs), 1)

    def test_unreadable_profile_exits_two(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_prof = _run_uv(
                [
                    "python",
                    str(BUILD_PY),
                    "--profile",
                    str(Path(td) / "does_not_exist.json"),
                    "--check",
                ]
            )
            self.assertEqual(missing_prof.returncode, 2)

    def test_v2_graph_check_and_public_profile(self) -> None:
        chk = _run_uv(["python", str(BUILD_PY), "--check"])
        self.assertEqual(chk.returncode, 0, chk.stderr)
        summary = json.loads(chk.stdout.strip())
        self.assertEqual(summary["third_party"], 4)
        self.assertEqual(summary["own"], 3)

        pub = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))
        for key in (
            "unet",
            "text_encoder",
            "vae",
            "detector_checkpoint",
            "photo",
            "anatomy_reference",
        ):
            self.assertNotIn("/", pub[key])
            self.assertNotIn("\\", pub[key])
        if LOCAL_PROFILE.is_file():
            loc = json.loads(LOCAL_PROFILE.read_text(encoding="utf-8"))
            self.assertNotEqual(pub["photo"], loc["photo"])
            self.assertNotEqual(pub["anatomy_reference"], loc["anatomy_reference"])

        with tempfile.TemporaryDirectory() as td:
            out_wf = Path(td) / "wf.json"
            res = _run_uv(["python", str(BUILD_PY), "--out", str(out_wf)])
            self.assertEqual(res.returncode, 0, res.stderr)
            wf = json.loads(out_wf.read_text(encoding="utf-8"))
            sg_names = [
                sg.get("name") for sg in wf.get("definitions", {}).get("subgraphs", [])
            ]
            self.assertIn("Civitai · Format saved PNG", sg_names)
            if V1_SCRATCH_WF.is_file():
                v1 = json.loads(V1_SCRATCH_WF.read_text(encoding="utf-8"))
                v1_sg_ids = {
                    sg["id"] for sg in v1.get("definitions", {}).get("subgraphs", [])
                }
                v2_sg_ids = {
                    sg["id"] for sg in wf.get("definitions", {}).get("subgraphs", [])
                }
                v1_types = Counter(
                    n["type"] for n in v1["nodes"] if n["type"] not in v1_sg_ids
                )
                v2_types = Counter(
                    n["type"] for n in wf["nodes"] if n["type"] not in v2_sg_ids
                )
                for typ, cnt in v1_types.items():
                    self.assertGreaterEqual(v2_types[typ], cnt)


class TestPromptsAndProbes(unittest.TestCase):
    """T005, T006 & T010: prompt contracts and --probe API generation."""

    def test_planner_prompts_rules_and_json_examples(self) -> None:
        off_txt = (PROMPTS_DIR / "planner_off.txt").read_text(encoding="utf-8")
        on_txt = (PROMPTS_DIR / "planner_on.txt").read_text(encoding="utf-8")

        for txt in (off_txt, on_txt):
            for key in PLAN_KEYS:
                self.assertIn(f'"{key}"', txt)
            self.assertIn("phrase:N", txt)
            self.assertIn("sunglasses", txt)
            self.assertIn("Return the JSON object and nothing else", txt)

        self.assertIn('always ""', off_txt)
        self.assertIn("free-standing", on_txt)

        def _extract_examples(txt: str) -> list[dict[str, Any]]:
            examples = []
            for line in txt.splitlines():
                s = line.strip()
                if s.startswith("{") and s.endswith("}"):
                    obj = json.loads(s)
                    self.assertEqual(set(obj.keys()), PLAN_KEYS)
                    for val in obj.values():
                        self.assertIsInstance(val, str)
                    examples.append(obj)
            return examples

        off_examples = _extract_examples(off_txt)
        on_examples = _extract_examples(on_txt)
        self.assertGreaterEqual(len(off_examples), 2)
        self.assertGreaterEqual(len(on_examples), 2)
        for ex in off_examples:
            self.assertEqual(ex["lama_targets"], "")
        self.assertTrue(any(ex["lama_targets"] != "" for ex in on_examples))

    def test_describe_and_test_images_prompts(self) -> None:
        desc = (PROMPTS_DIR / "describe.txt").read_text(encoding="utf-8").lower()
        for phrase in (
            "body part",
            "shape",
            "size relative to the body",
            "pose",
            "skin tone",
            "40 to 80 words",
            "no judgement",
        ):
            self.assertIn(phrase, desc)

        ti = json.loads((PROMPTS_DIR / "test_images.json").read_text(encoding="utf-8"))
        self.assertEqual(set(ti.keys()), {"b", "c", "r"})
        for key in ("b", "c", "r"):
            self.assertIsInstance(ti[key]["prompt"], str)
            self.assertTrue(ti[key]["prompt"].strip())
            self.assertIsInstance(ti[key]["contains"], list)

    def test_probes_deterministic_builtin_and_invalid(self) -> None:
        catalogue = {
            e["type"]: e for e in json.loads(CATALOGUE_JSON.read_text(encoding="utf-8"))
        }
        pub = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for name in ("1a", "1b", "2a", "2b", "2c"):
                p1 = tmp / f"{name}_1.json"
                p2 = tmp / f"{name}_2.json"
                r1 = _run_uv(
                    ["python", str(BUILD_PY), "--probe", name, "--api-out", str(p1)]
                )
                r2 = _run_uv(
                    ["python", str(BUILD_PY), "--probe", name, "--api-out", str(p2)]
                )
                self.assertEqual(r1.returncode, 0, r1.stderr)
                self.assertEqual(r2.returncode, 0, r2.stderr)
                self.assertEqual(p1.read_bytes(), p2.read_bytes())

                api = json.loads(p1.read_text(encoding="utf-8"))
                for node in api.values():
                    self.assertEqual(catalogue[node["class_type"]]["kind"], "builtin")
                if name in ("2a", "2b"):
                    joined = json.dumps(api)
                    self.assertIn(pub["photo"], joined)
                    self.assertIn(pub["detector_checkpoint"], joined)

            bad = _run_uv(
                [
                    "python",
                    str(BUILD_PY),
                    "--probe",
                    "invalid",
                    "--api-out",
                    str(tmp / "bad.json"),
                ]
            )
            self.assertEqual(bad.returncode, 2)

    def test_probe_payloads_v3_resize_and_2c_wiring(self) -> None:
        build_mod = _load_module("arr_build_probe_test", BUILD_PY)
        catalogue = build_mod._load_catalogue(CATALOGUE_JSON)
        profile = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))

        for name in ("1a", "1b"):
            api = build_mod._build_probe_api(name, profile, catalogue)
            resize_nodes = [
                n for n in api.values() if n["class_type"] == "ResizeImageMaskNode"
            ]
            self.assertEqual(len(resize_nodes), 1)
            rin = resize_nodes[0]["inputs"]
            self.assertEqual(rin["resize_type"], "scale dimensions")
            self.assertEqual(rin["resize_type.width"], 1)
            self.assertEqual(rin["resize_type.height"], 1)
            self.assertEqual(rin["resize_type.crop"], "disabled")
            self.assertEqual(rin["scale_method"], "area")

        for name in ("2a", "2b"):
            api = build_mod._build_probe_api(name, profile, catalogue)
            bbox_nodes = [
                n for n in api.values() if n["class_type"] == "PrimitiveBoundingBox"
            ]
            self.assertEqual(len(bbox_nodes), 1)
            self.assertGreaterEqual(bbox_nodes[0]["inputs"]["width"], 1)
            self.assertGreaterEqual(bbox_nodes[0]["inputs"]["height"], 1)

        api_2c = build_mod._build_probe_api("2c", profile, catalogue)
        for node in api_2c.values():
            self.assertEqual(catalogue[node["class_type"]]["kind"], "builtin")
        switches = [n for n in api_2c.values() if n["class_type"] == "ComfySwitchNode"]
        self.assertEqual(len(switches), 1)
        sw_in = switches[0]["inputs"]
        self.assertIs(sw_in["switch"], False)
        on_false_node = api_2c[sw_in["on_false"][0]]
        on_true_node = api_2c[sw_in["on_true"][0]]
        self.assertEqual(on_false_node["class_type"], "PrimitiveBoundingBox")
        self.assertEqual(on_true_node["class_type"], "PrimitiveBoundingBox")
        self.assertGreaterEqual(on_false_node["inputs"]["width"], 1)
        self.assertGreaterEqual(on_false_node["inputs"]["height"], 1)
        self.assertGreaterEqual(on_true_node["inputs"]["width"], 1)
        self.assertGreaterEqual(on_true_node["inputs"]["height"], 1)
        previews = [n for n in api_2c.values() if n["class_type"] == "PreviewAny"]
        self.assertGreaterEqual(len(previews), 1)
        contains = [n for n in api_2c.values() if n["class_type"] == "StringContains"]
        self.assertEqual(len(contains), 1)
        self.assertEqual(contains[0]["inputs"]["substring"], "score")


class TestRunToolOffline(unittest.TestCase):
    """T008: offline fake-HTTP tests for run.py (zero sockets)."""

    def setUp(self) -> None:
        self.run_mod = _load_module("arr_run_test", RUN_PY)
        self.old_url = os.environ.get("COMFYUI_URL")

    def tearDown(self) -> None:
        if self.old_url is None:
            os.environ.pop("COMFYUI_URL", None)
        else:
            os.environ["COMFYUI_URL"] = self.old_url

    def test_dry_run_sends_no_request(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            api_path = tmp / "api.json"
            api_path.write_text(
                json.dumps(
                    {
                        "1": {
                            "_meta": {"title": "Prefix: edited"},
                            "inputs": {"filename_prefix": ["2", 0]},
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.environ["COMFYUI_URL"] = "https://192.0.2.10:8188"
            rc_dry = self.run_mod.main(
                [
                    "--api",
                    str(api_path),
                    "--case",
                    "DRY",
                    "--set",
                    "Prefix: edited.filename_prefix=val",
                    "--dry-run",
                ],
                client_factory=lambda *_: (_ for _ in ()).throw(
                    AssertionError("no network allowed")
                ),
            )
            self.assertEqual(rc_dry, 0)

    def test_non_loopback_without_live_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            api_path = tmp / "api.json"
            api_path.write_text(
                json.dumps(
                    {
                        "1": {
                            "_meta": {"title": "Prefix: edited"},
                            "inputs": {"filename_prefix": ["2", 0]},
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.environ["COMFYUI_URL"] = "https://192.0.2.10:8188"
            rc_non_lb = self.run_mod.main(
                [
                    "--api",
                    str(api_path),
                    "--case",
                    "NLB",
                    "--records",
                    str(tmp / "rec.jsonl"),
                ],
                client_factory=lambda *_: (_ for _ in ()).throw(
                    AssertionError("no network allowed")
                ),
            )
            self.assertEqual(rc_non_lb, 2)

    def test_busy_queue_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            api_path = tmp / "api.json"
            api_path.write_text(
                json.dumps({"1": {"_meta": {"title": "N"}, "inputs": {}}}),
                encoding="utf-8",
            )
            os.environ["COMFYUI_URL"] = "http://127.0.0.1:8188"
            client = _FakeHttpClient(
                lambda m, p, b, h: _FakeResp(
                    200, {"queue_running": [["job"]], "queue_pending": []}
                )
            )
            rc = self.run_mod.main(
                [
                    "--api",
                    str(api_path),
                    "--case",
                    "BUSY",
                    "--records",
                    str(tmp / "rec.jsonl"),
                ],
                client_factory=lambda *_: client,
            )
            self.assertEqual(rc, 3)
            self.assertEqual(client.calls, [("GET", "/queue")])

    def test_save_workflow_requires_confirm_and_v2_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wf_path = Path(td) / "wf.json"
            wf_path.write_text("{}", encoding="utf-8")
            os.environ["COMFYUI_URL"] = "http://127.0.0.1:8188"

            rc_noconf = self.run_mod.main(
                ["--save-workflow", str(wf_path), "--name", self.run_mod.FIXED_V2_NAME],
                client_factory=lambda *_: (_ for _ in ()).throw(
                    AssertionError("no network")
                ),
            )
            self.assertEqual(rc_noconf, 2)

            rc_badname = self.run_mod.main(
                [
                    "--save-workflow",
                    str(wf_path),
                    "--name",
                    "Wrong Name",
                    "--confirm-save",
                ],
                client_factory=lambda *_: (_ for _ in ()).throw(
                    AssertionError("no network")
                ),
            )
            self.assertEqual(rc_badname, 2)

    def test_save_workflow_existing_name_exits_three(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wf_path = Path(td) / "wf.json"
            wf_path.write_text("{}", encoding="utf-8")
            os.environ["COMFYUI_URL"] = "http://127.0.0.1:8188"

            client = _FakeHttpClient(
                lambda m, p, b, h: _FakeResp(
                    200, [f"{self.run_mod.FIXED_V2_NAME}.json"]
                )
            )
            rc_exists = self.run_mod.main(
                [
                    "--save-workflow",
                    str(wf_path),
                    "--name",
                    self.run_mod.FIXED_V2_NAME,
                    "--confirm-save",
                ],
                client_factory=lambda *_: client,
            )
            self.assertEqual(rc_exists, 3)
            self.assertTrue(all(m == "GET" for m, _ in client.calls))

    def test_set_replaces_link_download_and_upload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            api_path = tmp / "api.json"
            api_path.write_text(
                json.dumps(
                    {
                        "1": {
                            "_meta": {"title": "Prefix: edited"},
                            "inputs": {"filename_prefix": ["99", 0]},
                        },
                        "2": {"_meta": {"title": "CHECK fill raw"}, "inputs": {}},
                    }
                ),
                encoding="utf-8",
            )
            rec_path = tmp / "records.jsonl"
            up_path = tmp / "img.png"
            up_path.write_bytes(b"PNG")
            os.environ["COMFYUI_URL"] = "http://127.0.0.1:8188"

            seen_prompt: dict[str, Any] = {}

            def handler(
                m: str, p: str, b: bytes | None, h: dict[str, str] | None
            ) -> _FakeResp:
                if p == "/queue":
                    return _FakeResp(200, {"queue_running": [], "queue_pending": []})
                if p == "/prompt":
                    seen_prompt.update(
                        json.loads((b or b"{}").decode("utf-8"))["prompt"]
                    )
                    return _FakeResp(200, {"prompt_id": "p1"})
                if p == "/history/p1":
                    return _FakeResp(
                        200,
                        {
                            "p1": {
                                "status": {"status_str": "success"},
                                "outputs": {
                                    "1": {
                                        "images": [
                                            {
                                                "filename": "AutoEdit_check_01.png",
                                                "subfolder": "",
                                                "type": "output",
                                            }
                                        ]
                                    },
                                    "2": {
                                        "images": [
                                            {
                                                "filename": "check_fill_01.png",
                                                "subfolder": "",
                                                "type": "temp",
                                            }
                                        ]
                                    },
                                },
                            }
                        },
                    )
                if p.startswith("/view?"):
                    return _FakeResp(200, b"IMGDATA")
                if p == "/upload/image":
                    return _FakeResp(200, {"name": "img.png"})
                raise AssertionError(f"Unexpected call {m} {p}")

            rc = self.run_mod.main(
                [
                    "--api",
                    str(api_path),
                    "--case",
                    "OK1",
                    "--set",
                    "Prefix: edited.filename_prefix=Ideogram 4.6/AutoEdit_check",
                    "--download",
                    "CHECK fill raw",
                    "--records",
                    str(rec_path),
                ],
                client_factory=lambda *_: _FakeHttpClient(handler),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                seen_prompt["1"]["inputs"]["filename_prefix"],
                "Ideogram 4.6/AutoEdit_check",
            )
            self.assertTrue((tmp / "AutoEdit_check_01.png").is_file())
            self.assertTrue((tmp / "check_fill_01.png").is_file())

            up_client = _FakeHttpClient(handler)
            rc_up = self.run_mod.main(
                ["--upload", str(up_path)], client_factory=lambda *_: up_client
            )
            self.assertEqual(rc_up, 0)
            self.assertEqual(up_client.calls, [("POST", "/upload/image")])

    def test_error_history_stops_immediately_and_writes_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            api_path = tmp / "api.json"
            api_path.write_text(
                json.dumps({"1": {"_meta": {"title": "N"}, "inputs": {}}}),
                encoding="utf-8",
            )
            rec_path = tmp / "records.jsonl"
            os.environ["COMFYUI_URL"] = "http://127.0.0.1:8188"

            def handler(
                m: str, p: str, b: bytes | None, h: dict[str, str] | None
            ) -> _FakeResp:
                if p == "/queue":
                    return _FakeResp(200, {"queue_running": [], "queue_pending": []})
                if p == "/prompt":
                    return _FakeResp(200, {"prompt_id": "p_err"})
                if p == "/history/p_err":
                    return _FakeResp(
                        200,
                        {
                            "p_err": {
                                "status": {
                                    "status_str": "error",
                                    "completed": False,
                                    "messages": [
                                        [
                                            "execution_error",
                                            {
                                                "node_type": "ResizeImageMaskNode",
                                                "exception_type": "TypeError",
                                                "exception_message": "missing resize_type",
                                            },
                                        ]
                                    ],
                                },
                                "outputs": {},
                            }
                        },
                    )
                raise AssertionError(f"Unexpected call {m} {p}")

            rc = self.run_mod.main(
                [
                    "--api",
                    str(api_path),
                    "--case",
                    "ERR1",
                    "--timeout",
                    "10",
                    "--records",
                    str(rec_path),
                ],
                client_factory=lambda *_: _FakeHttpClient(handler),
            )
            self.assertEqual(rc, 1)
            lines = rec_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["status"], "error")
            self.assertEqual(rec["state"], "ERROR")
            self.assertIs(rec["pass"], False)
            self.assertLess(rec["seconds"], 2.0)
            self.assertTrue(0 < len(rec["raw_answer"]) <= 500)
            self.assertIn("missing resize_type", rec["raw_answer"])

    def test_ws_error_without_history_stops_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            api_path = tmp / "api.json"
            api_path.write_text(
                json.dumps({"1": {"_meta": {"title": "N"}, "inputs": {}}}),
                encoding="utf-8",
            )
            rec_path = tmp / "records.jsonl"
            os.environ["COMFYUI_URL"] = "http://127.0.0.1:8188"

            class _WsErrorClient(_FakeHttpClient):
                def __init__(self, handler_fn: Any) -> None:
                    super().__init__(handler_fn)
                    self._ws_error = ""
                    self.ws_opened = False

                def ws_open(self, client_id: str, timeout: float) -> None:
                    self.ws_opened = True
                    self._ws_error = ""

                def ws_track(
                    self, client_id: str, prompt_id: str, timeout: float
                ) -> list[str]:
                    self._ws_error = (
                        "ResizeImageMaskNode: TypeError: missing resize_type"
                    )
                    return ["1"]

            def handler(
                m: str, p: str, b: bytes | None, h: dict[str, str] | None
            ) -> _FakeResp:
                if p == "/queue":
                    return _FakeResp(200, {"queue_running": [], "queue_pending": []})
                if p == "/prompt":
                    return _FakeResp(200, {"prompt_id": "p_ws_err"})
                if p == "/history/p_ws_err":
                    return _FakeResp(200, {})
                raise AssertionError(f"Unexpected call {m} {p}")

            ws_client = _WsErrorClient(handler)
            rc = self.run_mod.main(
                [
                    "--api",
                    str(api_path),
                    "--case",
                    "WSERR1",
                    "--timeout",
                    "0.1",
                    "--records",
                    str(rec_path),
                ],
                client_factory=lambda *_: ws_client,
            )
            self.assertTrue(ws_client.ws_opened)
            self.assertEqual(rc, 1)
            lines = rec_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["status"], "error")
            self.assertEqual(rec["state"], "ERROR")
            self.assertIs(rec["pass"], False)
            self.assertLess(rec["seconds"], 2.0)
            self.assertEqual(
                rec["raw_answer"],
                "ResizeImageMaskNode: TypeError: missing resize_type",
            )
            self.assertEqual(rec["output_nodes"], [])
            self.assertEqual(rec["execution_evidence"], "verified")

    def test_preview_only_history_with_empty_ws_track_keeps_evidence_unknown(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            api_path = tmp / "api.json"
            api_path.write_text(
                json.dumps({"7": {"_meta": {"title": "Preview"}, "inputs": {}}}),
                encoding="utf-8",
            )
            rec_path = tmp / "records.jsonl"
            os.environ["COMFYUI_URL"] = "http://127.0.0.1:8188"

            class _EmptyWsClient(_FakeHttpClient):
                def ws_track(
                    self, client_id: str, prompt_id: str, timeout: float
                ) -> list[str]:
                    return []

            def handler(
                m: str, p: str, b: bytes | None, h: dict[str, str] | None
            ) -> _FakeResp:
                if p == "/queue":
                    return _FakeResp(200, {"queue_running": [], "queue_pending": []})
                if p == "/prompt":
                    return _FakeResp(200, {"prompt_id": "p_prev"})
                if p == "/history/p_prev":
                    return _FakeResp(
                        200,
                        {
                            "p_prev": {
                                "status": {"status_str": "success"},
                                "outputs": {
                                    "7": {
                                        "images": [
                                            {
                                                "filename": "preview_only_01.png",
                                                "subfolder": "",
                                                "type": "temp",
                                            }
                                        ]
                                    }
                                },
                            }
                        },
                    )
                if p.startswith("/view?"):
                    return _FakeResp(200, b"PREVIEWDATA")
                raise AssertionError(f"Unexpected call {m} {p}")

            rc = self.run_mod.main(
                [
                    "--api",
                    str(api_path),
                    "--case",
                    "PREV1",
                    "--records",
                    str(rec_path),
                ],
                client_factory=lambda *_: _EmptyWsClient(handler),
            )
            self.assertEqual(rc, 0)
            rec = json.loads(rec_path.read_text(encoding="utf-8").strip())
            self.assertEqual(rec["executed_nodes"], [])
            self.assertEqual(rec["output_nodes"], ["7"])
            self.assertEqual(rec["execution_evidence"], "unknown")
            self.assertEqual((tmp / "preview_only_01.png").read_bytes(), b"PREVIEWDATA")

    def test_delayed_history_polls_until_populated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            api_path = tmp / "api.json"
            api_path.write_text(
                json.dumps({"2": {"_meta": {"title": "Save"}, "inputs": {}}}),
                encoding="utf-8",
            )
            rec_path = tmp / "records.jsonl"
            os.environ["COMFYUI_URL"] = "http://127.0.0.1:8188"
            history_polls = 0

            def handler(
                m: str, p: str, b: bytes | None, h: dict[str, str] | None
            ) -> _FakeResp:
                nonlocal history_polls
                if p == "/queue":
                    return _FakeResp(200, {"queue_running": [], "queue_pending": []})
                if p == "/prompt":
                    return _FakeResp(200, {"prompt_id": "p_delay"})
                if p == "/history/p_delay":
                    history_polls += 1
                    if history_polls == 1:
                        return _FakeResp(200, {})
                    return _FakeResp(
                        200,
                        {
                            "p_delay": {
                                "status": {"status_str": "success"},
                                "outputs": {
                                    "2": {
                                        "images": [
                                            {
                                                "filename": "AutoEdit_delay_01.png",
                                                "subfolder": "",
                                                "type": "output",
                                            }
                                        ]
                                    }
                                },
                            }
                        },
                    )
                if p.startswith("/view?"):
                    return _FakeResp(200, b"DELAYDATA")
                raise AssertionError(f"Unexpected call {m} {p}")

            with patch.object(self.run_mod.time, "sleep") as sleep_mock:
                rc = self.run_mod.main(
                    [
                        "--api",
                        str(api_path),
                        "--case",
                        "DELAY1",
                        "--timeout",
                        "5",
                        "--records",
                        str(rec_path),
                    ],
                    client_factory=lambda *_: _FakeHttpClient(handler),
                )
            self.assertEqual(rc, 0)
            self.assertEqual(history_polls, 2)
            sleep_mock.assert_called_once()
            rec = json.loads(rec_path.read_text(encoding="utf-8").strip())
            self.assertEqual(rec["status"], "success")
            self.assertEqual(rec["executed_nodes"], ["1", "2"])
            self.assertEqual(rec["output_nodes"], ["2"])
            self.assertEqual(rec["execution_evidence"], "verified")
            self.assertEqual((tmp / "AutoEdit_delay_01.png").read_bytes(), b"DELAYDATA")

    def test_terminal_execution_error_recorded_cleanly_with_exit_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            api_path = tmp / "api.json"
            api_path.write_text(
                json.dumps({"1": {"_meta": {"title": "N"}, "inputs": {}}}),
                encoding="utf-8",
            )
            rec_path = tmp / "records.jsonl"
            os.environ["COMFYUI_URL"] = "http://127.0.0.1:8188"

            class _EmptyWsClient(_FakeHttpClient):
                def ws_track(
                    self, client_id: str, prompt_id: str, timeout: float
                ) -> list[str]:
                    return []

            def handler(
                m: str, p: str, b: bytes | None, h: dict[str, str] | None
            ) -> _FakeResp:
                if p == "/queue":
                    return _FakeResp(200, {"queue_running": [], "queue_pending": []})
                if p == "/prompt":
                    return _FakeResp(200, {"prompt_id": "p_term_err"})
                if p == "/history/p_term_err":
                    return _FakeResp(
                        200,
                        {
                            "p_term_err": {
                                "status": {
                                    "status_str": "error",
                                    "completed": False,
                                    "messages": [
                                        [
                                            "execution_error",
                                            {
                                                "node_type": "KSampler",
                                                "exception_type": "RuntimeError",
                                                "exception_message": "CUDA out of memory",
                                            },
                                        ]
                                    ],
                                },
                                "outputs": {"1": {"text": ["partial"]}},
                            }
                        },
                    )
                raise AssertionError(f"Unexpected call {m} {p}")

            rc = self.run_mod.main(
                [
                    "--api",
                    str(api_path),
                    "--case",
                    "TERMERR1",
                    "--timeout",
                    "10",
                    "--records",
                    str(rec_path),
                ],
                client_factory=lambda *_: _EmptyWsClient(handler),
            )
            self.assertEqual(rc, 1)
            rec = json.loads(rec_path.read_text(encoding="utf-8").strip())
            self.assertEqual(rec["status"], "error")
            self.assertEqual(rec["state"], "ERROR")
            self.assertIs(rec["pass"], False)
            self.assertEqual(rec["executed_nodes"], [])
            self.assertEqual(rec["output_nodes"], ["1"])
            self.assertEqual(rec["execution_evidence"], "unknown")
            self.assertEqual(
                rec["raw_answer"], "KSampler (RuntimeError): CUDA out of memory"
            )


class TestMeasureToolAndLeakScan(unittest.TestCase):
    """T009 measure.py checks and D15 repository leak scan."""

    def test_measure_inside_outside_mismatch_overlap_item_and_records(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            w, h = 64, 64
            zeros = [(0, 0, 0)] * (w * h)
            after_in = list(zeros)
            after_out = list(zeros)
            mask = [0] * (w * h)
            for y in range(25, 35):
                for x in range(25, 35):
                    after_in[y * w + x] = (200, 200, 200)
                    mask[y * w + x] = 255
            for y in range(10):
                for x in range(10):
                    after_out[y * w + x] = (200, 200, 200)

            _write_rgb_png(tmp / "before.png", w, h, zeros)
            _write_rgb_png(tmp / "after_in.png", w, h, after_in)
            _write_rgb_png(tmp / "after_out.png", w, h, after_out)
            _write_gray_png(tmp / "mask.png", w, h, mask)
            _write_rgb_png(tmp / "small.png", 32, 32, [(0, 0, 0)] * (32 * 32))

            base_cmd = [
                "--with",
                "pillow",
                "--with",
                "numpy",
                "python",
                str(MEASURE_PY),
            ]

            r1 = _run_uv(
                [
                    *base_cmd,
                    "--before",
                    str(tmp / "before.png"),
                    "--after",
                    str(tmp / "after_in.png"),
                    "--mask",
                    str(tmp / "mask.png"),
                ]
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            d1 = json.loads(r1.stdout)
            self.assertEqual(d1["changed_px"], 100)
            self.assertEqual(d1["changed_outside_px"], 0)

            r2 = _run_uv(
                [
                    *base_cmd,
                    "--before",
                    str(tmp / "before.png"),
                    "--after",
                    str(tmp / "after_out.png"),
                    "--mask",
                    str(tmp / "mask.png"),
                    "--grow",
                    "4",
                ]
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(json.loads(r2.stdout)["changed_outside_pct"], 100.0)

            r3 = _run_uv(
                [
                    *base_cmd,
                    "--before",
                    str(tmp / "before.png"),
                    "--after",
                    str(tmp / "small.png"),
                ]
            )
            self.assertEqual(r3.returncode, 2)

            rec_path = tmp / "records.jsonl"
            r4 = _run_uv(
                [
                    *base_cmd,
                    "--before",
                    str(tmp / "before.png"),
                    "--after",
                    str(tmp / "after_in.png"),
                    "--mask",
                    str(tmp / "mask.png"),
                    "--painted",
                    str(tmp / "mask.png"),
                    "--item",
                    f"item1={tmp / 'mask.png'},{tmp / 'mask.png'}",
                    "--records",
                    str(rec_path),
                    "--case",
                    "M1",
                ]
            )
            self.assertEqual(r4.returncode, 0, r4.stderr)
            d4 = json.loads(r4.stdout)
            self.assertEqual(d4["overlap"], 1.0)
            self.assertEqual(
                d4["items"], [{"name": "item1", "before_px": 100, "after_px": 100}]
            )
            rec = json.loads(rec_path.read_text(encoding="utf-8").strip())
            self.assertEqual(rec["check"], "measure")
            self.assertEqual(rec["case"], "M1")

    def test_d15_repo_leak_scan(self) -> None:
        scan_files: list[Path] = []
        for root in (SCRIPTS_DIR, REPO_ROOT / "specs" / "008-auto-remove-replace"):
            for p in root.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    scan_files.append(p)
        for p in (REPO_ROOT / "docs").glob("auto-remove-replace.*"):
            if p.is_file():
                scan_files.append(p)

        local_secrets: list[str] = []
        if LOCAL_PROFILE.is_file():
            loc = json.loads(LOCAL_PROFILE.read_text(encoding="utf-8"))
            for k in ("photo", "anatomy_reference"):
                if loc.get(k):
                    local_secrets.append(str(loc[k]))
            for k in ("unet", "text_encoder", "vae", "detector_checkpoint"):
                val = str(loc.get(k, ""))
                if "/" in val:
                    local_secrets.append(val)

        for p in scan_files:
            txt = p.read_text(encoding="utf-8", errors="replace")
            for ip in IPV4_RE.findall(txt):
                self.assertEqual(
                    ip, "127.0.0.1", f"Non-loopback IP in {p.relative_to(REPO_ROOT)}"
                )
            self.assertIsNone(
                HOME_RE.search(txt), f"Home path in {p.relative_to(REPO_ROOT)}"
            )
            for secret in local_secrets:
                self.assertNotIn(
                    secret,
                    txt,
                    f"Local profile value leaked in {p.relative_to(REPO_ROOT)}",
                )


class TestUS1RouteAndContent(unittest.TestCase):
    """T013: US1 route and content tests (expected to FAIL before T014/T015)."""

    @classmethod
    def setUpClass(cls) -> None:
        build_mod = _load_module("arr_build_us1", BUILD_PY)
        graph_mod = _load_module("arr_graph_us1", SCRIPTS_DIR / "graph.py")
        catalogue = build_mod._load_catalogue(CATALOGUE_JSON)
        profile = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))
        builder = build_mod.GraphBuilder(catalogue, profile)
        build_mod._populate_builder(builder, graph_mod, profile)
        cls.wf, cls.api = builder.build()

    def _nodes_by_title(self, title: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (nid, node)
            for nid, node in self.api.items()
            if (node.get("_meta") or {}).get("title") == title
        ]

    def _nodes_by_type(self, class_type: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (nid, node)
            for nid, node in self.api.items()
            if node.get("class_type") == class_type
        ]

    def _source_id(self, val: Any) -> str | None:
        if isinstance(val, list) and len(val) == 2:
            return str(val[0])
        return None

    def _upstream_ids(self, start_id: str) -> set[str]:
        seen: set[str] = set()
        stack = [start_id]
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in self.api:
                continue
            seen.add(cur)
            for val in self.api[cur].get("inputs", {}).values():
                src = self._source_id(val)
                if src is not None:
                    stack.append(src)
        return seen

    def test_fill_switch_off_as_built(self) -> None:
        matches = self._nodes_by_title("Use fast fill for background clutter")
        self.assertEqual(len(matches), 1)
        _, node = matches[0]
        self.assertEqual(node["class_type"], "PrimitiveBoolean")
        self.assertIs(node["inputs"]["value"], False)

    def test_fill_target_switch_has_constant_empty_on_false(self) -> None:
        fill_sw_matches = self._nodes_by_title("Use fast fill for background clutter")
        self.assertEqual(len(fill_sw_matches), 1)
        fill_sw_id = fill_sw_matches[0][0]

        found = False
        for _, node in self._nodes_by_type("ComfySwitchNode"):
            inp = node["inputs"]
            if self._source_id(inp.get("switch")) != fill_sw_id:
                continue
            false_id = self._source_id(inp.get("on_false"))
            true_id = self._source_id(inp.get("on_true"))
            if false_id is None or true_id is None:
                continue
            false_node = self.api[false_id]
            if (
                false_node["class_type"]
                in ("PrimitiveString", "PrimitiveStringMultiline")
                and false_node["inputs"].get("value") == ""
            ):
                true_up = self._upstream_ids(true_id)
                if any(
                    self.api[uid]["class_type"] == "JsonExtractString"
                    and self.api[uid]["inputs"].get("key") == "lama_targets"
                    for uid in true_up
                ):
                    found = True
                    break
        self.assertTrue(
            found,
            "Expected ComfySwitchNode routing lama_targets with constant '' on on_false",
        )

    def test_edit_target_switch_joins_both_keys_when_fill_off(self) -> None:
        fill_sw_matches = self._nodes_by_title("Use fast fill for background clutter")
        self.assertEqual(len(fill_sw_matches), 1)
        fill_sw_id = fill_sw_matches[0][0]

        found = False
        for _, node in self._nodes_by_type("ComfySwitchNode"):
            inp = node["inputs"]
            if self._source_id(inp.get("switch")) != fill_sw_id:
                continue
            false_id = self._source_id(inp.get("on_false"))
            true_id = self._source_id(inp.get("on_true"))
            if false_id is None or true_id is None:
                continue
            false_node = self.api[false_id]
            true_up = self._upstream_ids(true_id)
            has_edit_true = any(
                self.api[uid]["class_type"] == "JsonExtractString"
                and self.api[uid]["inputs"].get("key") == "edit_targets"
                for uid in true_up
            )
            if has_edit_true and false_node["class_type"] == "StringConcatenate":
                false_up = self._upstream_ids(false_id)
                keys = {
                    self.api[uid]["inputs"].get("key")
                    for uid in false_up
                    if self.api[uid]["class_type"] == "JsonExtractString"
                }
                if {"edit_targets", "lama_targets"} <= keys:
                    found = True
                    break
        self.assertTrue(
            found,
            "Expected ComfySwitchNode joining edit_targets + lama_targets when fill is off",
        )

    def test_target_texts_tested_with_regex_has_content(self) -> None:
        regex_nodes = [
            node
            for _, node in self._nodes_by_type("RegexMatch")
            if node["inputs"].get("regex_pattern") == r"[^\s,]"
        ]
        self.assertGreaterEqual(
            len(regex_nodes),
            2,
            "Expected at least 2 RegexMatch nodes with pattern [^\\s,]",
        )

    def test_no_output_node_upstream_of_lazy_switch_and_found_edit_gated(self) -> None:
        output_types = {
            "PreviewImage",
            "PreviewAny",
            "SaveImage",
            "ImageCompare",
        }
        sg_ids = {
            sg["id"] for sg in self.wf.get("definitions", {}).get("subgraphs", [])
        }
        output_ids = {
            nid
            for nid, node in self.api.items()
            if node["class_type"] in output_types or node["class_type"] in sg_ids
        }

        found_edit = self._nodes_by_title("Found: edit")
        self.assertEqual(len(found_edit), 1)
        _fe_id, fe_node = found_edit[0]
        self.assertEqual(fe_node["class_type"], "PreviewAny")
        src_id = self._source_id(fe_node["inputs"].get("source"))
        self.assertIsNotNone(src_id)
        self.assertEqual(self.api[src_id]["class_type"], "ComfySwitchNode")

        # No output node may sit upstream of any lazy ComfySwitchNode data input
        def _upstream_data_ids(start_id: str) -> set[str]:
            seen: set[str] = set()
            stack = [start_id]
            while stack:
                cur = stack.pop()
                if cur in seen or cur not in self.api:
                    continue
                seen.add(cur)
                cnode = self.api[cur]
                for key, val in cnode.get("inputs", {}).items():
                    if cnode["class_type"] == "ComfySwitchNode" and key == "switch":
                        continue
                    src = self._source_id(val)
                    if src is not None:
                        stack.append(src)
            return seen

        for sw_id, sw_node in self._nodes_by_type("ComfySwitchNode"):
            for branch in ("on_true", "on_false"):
                b_src = self._source_id(sw_node["inputs"].get(branch))
                if b_src is not None:
                    up = _upstream_data_ids(b_src)
                    self.assertFalse(
                        up & output_ids,
                        f"Output node upstream of ComfySwitchNode {sw_id}.{branch}",
                    )

    def test_fill_switch_selects_planner_prompts_and_blur_radius_eight(self) -> None:
        fill_sw_matches = self._nodes_by_title("Use fast fill for background clutter")
        self.assertEqual(len(fill_sw_matches), 1)
        fill_sw_id = fill_sw_matches[0][0]

        off_txt = (PROMPTS_DIR / "planner_off.txt").read_text(encoding="utf-8")
        on_txt = (PROMPTS_DIR / "planner_on.txt").read_text(encoding="utf-8")

        planners = self._nodes_by_type("LlamaCppChat")
        self.assertGreaterEqual(len(planners), 1)

        matched_prompt_switch = False
        for sw_id, node in self._nodes_by_type("ComfySwitchNode"):
            inp = node["inputs"]
            if self._source_id(inp.get("switch")) != fill_sw_id:
                continue
            false_id = self._source_id(inp.get("on_false"))
            true_id = self._source_id(inp.get("on_true"))
            if false_id is None or true_id is None:
                continue
            if (
                self.api[false_id]["inputs"].get("value") == off_txt
                and self.api[true_id]["inputs"].get("value") == on_txt
                and any(
                    sw_id
                    in self._upstream_ids(
                        self._source_id(p["inputs"].get("instructions")) or ""
                    )
                    for _, p in planners
                )
            ):
                matched_prompt_switch = True
                break
        self.assertTrue(
            matched_prompt_switch,
            "Expected ComfySwitchNode selecting planner_off.txt / planner_on.txt into LlamaCppChat.instructions",
        )

        blur_nodes = self._nodes_by_type("GrowMaskWithBlur")
        self.assertEqual(len(blur_nodes), 1)
        self.assertEqual(blur_nodes[0][1]["inputs"].get("blur_radius"), 8.0)


class TestUS2StateAndStatus(unittest.TestCase):
    """T016: US2 state and status tests (expected to FAIL before T017/T018)."""

    @classmethod
    def setUpClass(cls) -> None:
        build_mod = _load_module("arr_build_us2", BUILD_PY)
        graph_mod = _load_module("arr_graph_us2", SCRIPTS_DIR / "graph.py")
        catalogue = build_mod._load_catalogue(CATALOGUE_JSON)
        profile = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))
        builder = build_mod.GraphBuilder(catalogue, profile)
        build_mod._populate_builder(builder, graph_mod, profile)
        cls.wf, cls.api = builder.build()

    def _nodes_by_title(self, title: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (nid, node)
            for nid, node in self.api.items()
            if (node.get("_meta") or {}).get("title") == title
        ]

    def _nodes_by_type(self, class_type: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (nid, node)
            for nid, node in self.api.items()
            if node.get("class_type") == class_type
        ]

    def _source_id(self, val: Any) -> str | None:
        if isinstance(val, list) and len(val) == 2:
            return str(val[0])
        return None

    def _upstream_ids(self, start_id: str) -> set[str]:
        seen: set[str] = set()
        stack = [start_id]
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in self.api:
                continue
            seen.add(cur)
            for val in self.api[cur].get("inputs", {}).values():
                src = self._source_id(val)
                if src is not None:
                    stack.append(src)
        return seen

    def _find_save_prefix_switch(self) -> tuple[str, dict[str, Any]]:
        saves = self._nodes_by_type("SaveImage")
        self.assertGreaterEqual(len(saves), 1)
        sw_id = self._source_id(saves[0][1]["inputs"].get("filename_prefix"))
        self.assertIsNotNone(sw_id)
        sw_node = self.api[sw_id]
        self.assertEqual(sw_node["class_type"], "ComfySwitchNode")
        return sw_id, sw_node

    def test_save_prefixes_and_switch_on_edited(self) -> None:
        ed = self._nodes_by_title("Prefix: edited")
        ned = self._nodes_by_title("Prefix: not edited")
        self.assertEqual(len(ed), 1)
        self.assertEqual(len(ned), 1)
        ed_id, ed_node = ed[0]
        ned_id, ned_node = ned[0]
        self.assertEqual(ed_node["inputs"].get("value"), "Ideogram 4.6/Auto Edit")
        self.assertEqual(
            ned_node["inputs"].get("value"), "Ideogram 4.6/AutoEdit_NOT_EDITED"
        )

        _, sw_node = self._find_save_prefix_switch()
        self.assertEqual(self._source_id(sw_node["inputs"].get("on_true")), ed_id)
        self.assertEqual(self._source_id(sw_node["inputs"].get("on_false")), ned_id)
        edited_id = self._source_id(sw_node["inputs"].get("switch"))
        self.assertIsNotNone(edited_id)
        self.assertEqual(self.api[edited_id]["class_type"], "ComfyOrNode")

    def test_lanes_edited_inputs_and_not_routed_via_plan_usable(self) -> None:
        _, sw_node = self._find_save_prefix_switch()
        edited_id = self._source_id(sw_node["inputs"].get("switch"))
        self.assertIsNotNone(edited_id)
        edited_node = self.api[edited_id]
        self.assertEqual(edited_node["class_type"], "ComfyOrNode")

        lane_titles = {
            "Lane active: fast fill",
            "Lane active: edit",
            "Lane active: anatomy",
        }
        connected_titles: set[str] = set()
        for key, val in edited_node["inputs"].items():
            if not key.startswith("values."):
                continue
            src_id = self._source_id(val)
            self.assertIsNotNone(src_id)
            title = (self.api[src_id].get("_meta") or {}).get("title")
            self.assertIn(title, lane_titles)
            connected_titles.add(str(title))
        self.assertEqual(connected_titles, lane_titles)

    def test_status_texts_and_edit_found_none_line(self) -> None:
        status_nodes = self._nodes_by_title("STATUS")
        self.assertEqual(len(status_nodes), 1)
        st_id, st_node = status_nodes[0]
        self.assertEqual(st_node["class_type"], "PreviewAny")

        up_ids = self._upstream_ids(st_id)
        all_strings: list[str] = []
        for uid in up_ids:
            for val in self.api[uid].get("inputs", {}).values():
                if isinstance(val, str):
                    all_strings.append(val)
        joined = "\n".join(all_strings)

        for expected in (
            "EDITED. Lanes: ",
            "NOT_EDITED: nothing was asked. Both lists are empty and anatomy is off.",
            "NOT_EDITED: the planner's answer had no usable targets. See the raw answer.",
            "NOT_EDITED: no target was found.",
            "Edit found none of these targets: ",
        ):
            self.assertIn(expected, joined)

    def test_asked_gate_raw_answer_and_notes_previews(self) -> None:
        raw_nodes = self._nodes_by_title("Planner: raw answer")
        notes_nodes = self._nodes_by_title("Planner: notes")
        self.assertEqual(len(raw_nodes), 1)
        self.assertEqual(len(notes_nodes), 1)
        self.assertEqual(raw_nodes[0][1]["class_type"], "PreviewAny")
        self.assertEqual(notes_nodes[0][1]["class_type"], "PreviewAny")

        sw_id = self._source_id(raw_nodes[0][1]["inputs"].get("source"))
        self.assertIsNotNone(sw_id)
        sw_node = self.api[sw_id]
        self.assertEqual(sw_node["class_type"], "ComfySwitchNode")

        false_id = self._source_id(sw_node["inputs"].get("on_false"))
        true_id = self._source_id(sw_node["inputs"].get("on_true"))
        asked_id = self._source_id(sw_node["inputs"].get("switch"))
        self.assertIsNotNone(false_id)
        self.assertIsNotNone(true_id)
        self.assertIsNotNone(asked_id)

        self.assertIn(
            self.api[false_id]["class_type"],
            ("PrimitiveString", "PrimitiveStringMultiline"),
        )
        self.assertEqual(self.api[false_id]["inputs"].get("value"), "")

        true_up = self._upstream_ids(true_id)
        self.assertTrue(
            any(self.api[uid]["class_type"] == "LlamaCppChat" for uid in true_up)
        )

        self.assertEqual(self.api[asked_id]["class_type"], "ComfyOrNode")
        asked_up = self._upstream_ids(asked_id)
        self.assertGreaterEqual(
            sum(
                1
                for uid in asked_up
                if self.api[uid]["class_type"] == "RegexMatch"
                and self.api[uid]["inputs"].get("regex_pattern") == r"[^\s,]"
            ),
            2,
        )

    def test_working_megapixels_and_size_line_reduced_switch(self) -> None:
        ws_nodes = self._nodes_by_title("Working size (megapixels)")
        self.assertEqual(len(ws_nodes), 1)
        self.assertEqual(ws_nodes[0][1]["class_type"], "ImageScaleToTotalPixels")
        self.assertEqual(ws_nodes[0][1]["inputs"].get("megapixels"), 2.0)

        status_nodes = self._nodes_by_title("STATUS")
        self.assertEqual(len(status_nodes), 1)
        up_ids = self._upstream_ids(status_nodes[0][0])

        found_reduced_sw = False
        for uid in up_ids:
            node = self.api[uid]
            if node["class_type"] != "ComfySwitchNode":
                continue
            false_id = self._source_id(node["inputs"].get("on_false"))
            true_id = self._source_id(node["inputs"].get("on_true"))
            sw_src = self._source_id(node["inputs"].get("switch"))
            if false_id is None or true_id is None or sw_src is None:
                continue
            if self.api[false_id]["inputs"].get("value") != "":
                continue
            true_up = self._upstream_ids(true_id)
            true_strs = "\n".join(
                str(v)
                for tid in true_up
                for v in self.api[tid].get("inputs", {}).values()
                if isinstance(v, str)
            )
            sw_up = self._upstream_ids(sw_src)
            has_math = any(
                self.api[mid]["class_type"] == "ComfyMathExpression" for mid in sw_up
            )
            has_size = (
                sum(1 for gid in sw_up if self.api[gid]["class_type"] == "GetImageSize")
                >= 2
            )
            if (
                "Result " in true_strs
                and " is smaller than the photo " in true_strs
                and has_math
                and has_size
            ):
                found_reduced_sw = True
                break
        self.assertTrue(
            found_reduced_sw,
            "Expected ComfySwitchNode selecting size line via ComfyMathExpression + GetImageSize",
        )


class TestUS3AnatomyLane(unittest.TestCase):
    """T019: US3 anatomy lane tests (active tests FAIL before T020; T021 held)."""

    @classmethod
    def setUpClass(cls) -> None:
        build_mod = _load_module("arr_build_us3", BUILD_PY)
        graph_mod = _load_module("arr_graph_us3", SCRIPTS_DIR / "graph.py")
        catalogue = build_mod._load_catalogue(CATALOGUE_JSON)
        profile = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))
        builder = build_mod.GraphBuilder(catalogue, profile)
        build_mod._populate_builder(builder, graph_mod, profile)
        cls.wf, cls.api = builder.build()

    def _nodes_by_title(self, title: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (nid, node)
            for nid, node in self.api.items()
            if (node.get("_meta") or {}).get("title") == title
        ]

    def _nodes_by_type(self, class_type: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (nid, node)
            for nid, node in self.api.items()
            if node.get("class_type") == class_type
        ]

    def _source_id(self, val: Any) -> str | None:
        if isinstance(val, list) and len(val) == 2:
            return str(val[0])
        return None

    def _upstream_ids(self, start_id: str) -> set[str]:
        seen: set[str] = set()
        stack = [start_id]
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in self.api:
                continue
            seen.add(cur)
            for val in self.api[cur].get("inputs", {}).values():
                src = self._source_id(val)
                if src is not None:
                    stack.append(src)
        return seen

    def test_anatomy_target_extracted_and_grow_48(self) -> None:
        extractors = [
            (nid, node)
            for nid, node in self._nodes_by_type("JsonExtractString")
            if node["inputs"].get("key") == "anatomy_target"
        ]
        self.assertEqual(len(extractors), 1)
        ex_id, ex_node = extractors[0]
        src_id = self._source_id(ex_node["inputs"].get("json_string"))
        self.assertIsNotNone(src_id)
        self.assertEqual(self.api[src_id]["class_type"], "ComfySwitchNode")

        grow48 = [
            node
            for _, node in self._nodes_by_type("GrowMask")
            if node["inputs"].get("expand") == 48
        ]
        self.assertGreaterEqual(len(grow48), 1)
        found_on_anatomy_path = False
        for gnode in grow48:
            m_src = self._source_id(gnode["inputs"].get("mask"))
            if m_src is None:
                continue
            up = self._upstream_ids(m_src)
            if ex_id in up and any(
                self.api[uid]["class_type"] == "SAM3_Detect" for uid in up
            ):
                found_on_anatomy_path = True
                break
        self.assertTrue(
            found_on_anatomy_path,
            "Expected GrowMask(expand=48) downstream of anatomy_target SAM3_Detect",
        )

    def test_anatomy_found_box_list_through_lazy_switch_before_preview(self) -> None:
        found_anat = self._nodes_by_title("Found: anatomy")
        self.assertEqual(len(found_anat), 1)
        fa_id, fa_node = found_anat[0]
        self.assertEqual(fa_node["class_type"], "PreviewAny")
        sw_id = self._source_id(fa_node["inputs"].get("source"))
        self.assertIsNotNone(sw_id)
        sw_node = self.api[sw_id]
        self.assertEqual(sw_node["class_type"], "ComfySwitchNode")

        false_id = self._source_id(sw_node["inputs"].get("on_false"))
        true_id = self._source_id(sw_node["inputs"].get("on_true"))
        self.assertIsNotNone(false_id)
        self.assertIsNotNone(true_id)
        self.assertEqual(self.api[false_id]["class_type"], "PrimitiveBoundingBox")
        self.assertTrue(
            any(
                self.api[uid]["class_type"] == "SAM3_Detect"
                for uid in self._upstream_ids(true_id)
            )
        )

        # StringContains("score") consumes Found: anatomy PreviewAny output
        contains_score = [
            node
            for _, node in self._nodes_by_type("StringContains")
            if node["inputs"].get("substring") == "score"
            and self._source_id(node["inputs"].get("string")) == fa_id
        ]
        self.assertGreaterEqual(len(contains_score), 1)

        output_types = {"PreviewImage", "PreviewAny", "SaveImage", "ImageCompare"}
        sg_ids = {
            sg["id"] for sg in self.wf.get("definitions", {}).get("subgraphs", [])
        }
        output_ids = {
            nid
            for nid, node in self.api.items()
            if node["class_type"] in output_types or node["class_type"] in sg_ids
        }
        def _upstream_data_ids(start_id: str) -> set[str]:
            seen: set[str] = set()
            stack = [start_id]
            while stack:
                cur = stack.pop()
                if cur in seen or cur not in self.api:
                    continue
                seen.add(cur)
                cnode = self.api[cur]
                for key, val in cnode.get("inputs", {}).items():
                    if cnode["class_type"] == "ComfySwitchNode" and key == "switch":
                        continue
                    src = self._source_id(val)
                    if src is not None:
                        stack.append(src)
            return seen

        for _, snode in self._nodes_by_type("ComfySwitchNode"):
            for branch in ("on_true", "on_false"):
                b_src = self._source_id(snode["inputs"].get(branch))
                if b_src is not None:
                    self.assertFalse(_upstream_data_ids(b_src) & output_ids)

    def test_anatomy_description_and_reference_gated_by_anatomy_on(self) -> None:
        anat_sw_matches = self._nodes_by_title("Anatomy from reference")
        anat_ref_matches = self._nodes_by_title("Anatomy reference")
        anat_desc_matches = self._nodes_by_title("Anatomy description")
        self.assertEqual(len(anat_sw_matches), 1)
        self.assertEqual(len(anat_ref_matches), 1)
        self.assertEqual(len(anat_desc_matches), 1)

        anat_sw_id, anat_sw_node = anat_sw_matches[0]
        anat_ref_id, anat_ref_node = anat_ref_matches[0]
        _anat_desc_id, anat_desc_node = anat_desc_matches[0]
        self.assertEqual(anat_sw_node["class_type"], "PrimitiveBoolean")
        self.assertIs(anat_sw_node["inputs"]["value"], False)
        self.assertEqual(anat_ref_node["class_type"], "LoadImage")
        self.assertEqual(anat_desc_node["class_type"], "PreviewAny")

        desc_src = self._source_id(anat_desc_node["inputs"].get("source"))
        self.assertIsNotNone(desc_src)
        desc_up = self._upstream_ids(desc_src)
        gated_desc = any(
            self.api[uid]["class_type"] == "ComfySwitchNode"
            and self._source_id(self.api[uid]["inputs"].get("switch")) == anat_sw_id
            and any(
                self.api[tid]["class_type"] == "LlamaCppChat"
                for tid in self._upstream_ids(
                    self._source_id(self.api[uid]["inputs"].get("on_true")) or ""
                )
            )
            for uid in desc_up
        )
        self.assertTrue(
            gated_desc,
            "Expected Anatomy description gated by Anatomy from reference ComfySwitchNode",
        )

        # Every path from any output node to Anatomy reference must pass through
        # on_true of a ComfySwitchNode controlled by Anatomy from reference.
        output_types = {"PreviewImage", "PreviewAny", "SaveImage", "ImageCompare"}
        sg_ids = {
            sg["id"] for sg in self.wf.get("definitions", {}).get("subgraphs", [])
        }
        output_ids = [
            nid
            for nid, node in self.api.items()
            if node["class_type"] in output_types or node["class_type"] in sg_ids
        ]

        def _has_ungated_path(cur_id: str, visited: set[str]) -> bool:
            if cur_id == anat_ref_id:
                return True
            if cur_id in visited or cur_id not in self.api:
                return False
            visited = visited | {cur_id}
            node = self.api[cur_id]
            is_anat_gate = (
                node["class_type"] == "ComfySwitchNode"
                and self._source_id(node["inputs"].get("switch")) == anat_sw_id
            )
            for key, val in node.get("inputs", {}).items():
                if is_anat_gate and key == "on_true":
                    continue
                src = self._source_id(val)
                if src is not None and _has_ungated_path(src, visited):
                    return True
            return False

        for oid in output_ids:
            self.assertFalse(
                _has_ungated_path(oid, set()),
                f"Output node {oid} reaches Anatomy reference without Anatomy from reference on_true gate",
            )

    def test_anatomy_area_joined_to_edit_area_and_lane_active_not_constant(
        self,
    ) -> None:
        crops = self._nodes_by_type("ImageCropByMaskAndResize")
        self.assertGreaterEqual(len(crops), 1)
        crop_mask_src = self._source_id(crops[0][1]["inputs"].get("mask"))
        self.assertIsNotNone(crop_mask_src)

        join_found = False
        for uid in self._upstream_ids(crop_mask_src):
            node = self.api[uid]
            if node["class_type"] != "MaskComposite":
                continue
            if node["inputs"].get("operation") not in ("or", "add"):
                continue
            up = self._upstream_ids(uid)
            has_24 = any(
                self.api[gid]["class_type"] == "GrowMask"
                and self.api[gid]["inputs"].get("expand") == 24
                for gid in up
            )
            has_48 = any(
                self.api[gid]["class_type"] == "GrowMask"
                and self.api[gid]["inputs"].get("expand") == 48
                for gid in up
            )
            if has_24 and has_48:
                join_found = True
                break
        self.assertTrue(
            join_found,
            "Expected MaskComposite(or/add) joining GrowMask(24) and GrowMask(48) into crop mask",
        )

        lane_anat = self._nodes_by_title("Lane active: anatomy")
        self.assertEqual(len(lane_anat), 1)
        self.assertNotEqual(lane_anat[0][1]["class_type"], "PrimitiveBoolean")

    def test_painted_anatomy_option(self) -> None:
        painted_sw = self._nodes_by_title("Use painted area for anatomy")
        self.assertEqual(len(painted_sw), 1)
        self.assertEqual(painted_sw[0][1]["class_type"], "PrimitiveBoolean")
        self.assertIs(painted_sw[0][1]["inputs"]["value"], False)
        resize_match = [
            node
            for _, node in self._nodes_by_type("ResizeImageMaskNode")
            if node["inputs"].get("resize_type") == "match size"
        ]
        self.assertGreaterEqual(len(resize_match), 1)
        lane_anat = self._nodes_by_title("Lane active: anatomy")
        self.assertEqual(len(lane_anat), 1)
        self.assertEqual(lane_anat[0][1]["class_type"], "ComfyOrNode")
        prim_strings = [
            node["inputs"].get("value")
            for _, node in self._nodes_by_type("PrimitiveString")
        ]
        self.assertIn(
            "Anatomy did not run: nothing is painted on the photo.",
            prim_strings,
        )


class TestUS4FillAndGuard(unittest.TestCase):
    """T022: US4 fast fill, paste-back, person/animal guard, and stage1/final wiring."""

    @classmethod
    def setUpClass(cls) -> None:
        build_mod = _load_module("arr_build_us4", BUILD_PY)
        graph_mod = _load_module("arr_graph_us4", SCRIPTS_DIR / "graph.py")
        catalogue = build_mod._load_catalogue(CATALOGUE_JSON)
        profile = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))
        builder = build_mod.GraphBuilder(catalogue, profile)
        build_mod._populate_builder(builder, graph_mod, profile)
        cls.wf, cls.api = builder.build()

    def _nodes_by_title(self, title: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (nid, node)
            for nid, node in self.api.items()
            if (node.get("_meta") or {}).get("title") == title
        ]

    def _nodes_by_type(self, class_type: str) -> list[tuple[str, dict[str, Any]]]:
        return [
            (nid, node)
            for nid, node in self.api.items()
            if node.get("class_type") == class_type
        ]

    def _source_id(self, val: Any) -> str | None:
        if isinstance(val, list) and len(val) == 2:
            return str(val[0])
        return None

    def _upstream_ids(self, start_id: str) -> set[str]:
        seen: set[str] = set()
        stack = [start_id]
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in self.api:
                continue
            seen.add(cur)
            for val in self.api[cur].get("inputs", {}).values():
                src = self._source_id(val)
                if src is not None:
                    stack.append(src)
        return seen

    def test_fill_grow_8_and_paste_back(self) -> None:
        lama_nodes = self._nodes_by_type("AILab_LamaRemover")
        self.assertEqual(len(lama_nodes), 1)
        lama_id, lama_node = lama_nodes[0]
        lama_mask_src = self._source_id(lama_node["inputs"].get("masks"))
        self.assertIsNotNone(lama_mask_src)
        grow8 = [
            (nid, node)
            for nid, node in self._nodes_by_type("GrowMask")
            if node["inputs"].get("expand") == 8
            and nid in self._upstream_ids(lama_mask_src)
        ]
        self.assertGreaterEqual(len(grow8), 1)

        work_nodes = self._nodes_by_title("Working size (megapixels)")
        self.assertEqual(len(work_nodes), 1)
        work_id = work_nodes[0][0]

        composites = self._nodes_by_type("ImageCompositeMasked")
        self.assertGreaterEqual(len(composites), 1)
        matched = False
        for _, node in composites:
            inp = node["inputs"]
            if (
                inp.get("x") == 0
                and inp.get("y") == 0
                and inp.get("resize_source") is False
                and self._source_id(inp.get("destination")) == work_id
                and self._source_id(inp.get("source")) == lama_id
            ):
                mask_src = self._source_id(inp.get("mask"))
                if mask_src is not None and any(
                    self.api[uid]["class_type"] == "MaskComposite"
                    and self.api[uid]["inputs"].get("operation") == "subtract"
                    for uid in self._upstream_ids(mask_src)
                ):
                    matched = True
                    break
        self.assertTrue(
            matched,
            "Expected ImageCompositeMasked(x=0, y=0, resize_source=False) pasting AILab_LamaRemover onto Working size with subtracted guard mask",
        )

    def test_lane_active_fast_fill_and_found_none_status(self) -> None:
        lane_fill = self._nodes_by_title("Lane active: fast fill")
        self.assertEqual(len(lane_fill), 1)
        self.assertEqual(lane_fill[0][1]["class_type"], "ComfyAndNode")

        status_nodes = self._nodes_by_title("STATUS")
        self.assertEqual(len(status_nodes), 1)
        up_ids = self._upstream_ids(status_nodes[0][0])
        all_strings = [
            val
            for uid in up_ids
            for val in self.api[uid].get("inputs", {}).values()
            if isinstance(val, str)
        ]
        self.assertTrue(
            any("Fast fill found none of these targets: " in s for s in all_strings)
        )

    def test_guard_person_animal_subtract_and_status(self) -> None:
        all_strings = [
            val
            for node in self.api.values()
            for val in node.get("inputs", {}).values()
            if isinstance(val, str)
        ]
        self.assertIn("person:8, animal:8", all_strings)

        lane_fill = self._nodes_by_title("Lane active: fast fill")
        self.assertEqual(len(lane_fill), 1)
        lane_fill_id = lane_fill[0][0]

        subtracts = [
            (nid, node)
            for nid, node in self._nodes_by_type("MaskComposite")
            if node["inputs"].get("operation") == "subtract"
        ]
        self.assertGreaterEqual(len(subtracts), 1)

        guard_ok = False
        for _, sub_node in subtracts:
            dst_src = self._source_id(sub_node["inputs"].get("destination"))
            src_src = self._source_id(sub_node["inputs"].get("source"))
            if dst_src is None or src_src is None:
                continue
            dst_up = self._upstream_ids(dst_src)
            src_up = self._upstream_ids(src_src)
            has_fill_grow8 = any(
                self.api[uid]["class_type"] == "GrowMask"
                and self.api[uid]["inputs"].get("expand") == 8
                for uid in dst_up
            )
            has_guard_grow16 = any(
                self.api[uid]["class_type"] == "GrowMask"
                and self.api[uid]["inputs"].get("expand") == 16
                for uid in src_up
            )
            has_lazy_gate = any(
                self.api[uid]["class_type"] == "ComfySwitchNode"
                and self._source_id(self.api[uid]["inputs"].get("switch")) == lane_fill_id
                and self._source_id(self.api[uid]["inputs"].get("on_true")) is not None
                for uid in src_up
            )
            if has_fill_grow8 and has_guard_grow16 and has_lazy_gate:
                guard_ok = True
                break
        self.assertTrue(
            guard_ok,
            "Expected MaskComposite(subtract) subtracting GrowMask(16) gated by Lane active: fast fill from fill GrowMask(8)",
        )

        status_nodes = self._nodes_by_title("STATUS")
        self.assertEqual(len(status_nodes), 1)
        status_strings = [
            val
            for uid in self._upstream_ids(status_nodes[0][0])
            for val in self.api[uid].get("inputs", {}).values()
            if isinstance(val, str)
        ]
        self.assertIn(
            "A fast-fill target touches a person or an animal and was left unchanged there.",
            status_strings,
        )

    def test_final_result_switches_on_stage2_active_with_stage1_on_false(self) -> None:
        final_nodes = self._nodes_by_title(
            "Result (skips Ideogram when nothing needs a generative edit)"
        )
        self.assertEqual(len(final_nodes), 1)
        final_node = final_nodes[0][1]
        self.assertEqual(final_node["class_type"], "ComfySwitchNode")

        stage2_nodes = self._nodes_by_title("Stage 2 active?")
        stage1_nodes = self._nodes_by_title("Photo after small removals")
        self.assertEqual(len(stage2_nodes), 1)
        self.assertEqual(len(stage1_nodes), 1)

        self.assertEqual(
            self._source_id(final_node["inputs"].get("switch")),
            stage2_nodes[0][0],
        )
        self.assertEqual(
            self._source_id(final_node["inputs"].get("on_false")),
            stage1_nodes[0][0],
        )


class TestUS5RepeatAndSafety(unittest.TestCase):
    """T025: Repeatability, fixed v4 UUID, node-kind safety, and D11 Ideogram parity."""

    def test_two_builds_identical_sha256_and_fixed_uuid4(self) -> None:
        graph_mod = _load_module("arr_graph_us5", SCRIPTS_DIR / "graph.py")
        with tempfile.TemporaryDirectory() as td:
            out1 = Path(td) / "wf1.json"
            out2 = Path(td) / "wf2.json"
            r1 = _run_uv(["python", str(BUILD_PY), "--out", str(out1)])
            r2 = _run_uv(["python", str(BUILD_PY), "--out", str(out2)])
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(r2.returncode, 0, r2.stderr)

            b1 = out1.read_bytes()
            b2 = out2.read_bytes()
            self.assertEqual(
                hashlib.sha256(b1).hexdigest(),
                hashlib.sha256(b2).hexdigest(),
            )
            wf = json.loads(b1.decode("utf-8"))
            self.assertEqual(wf["id"], graph_mod.WORKFLOW_ID)
            self.assertEqual(uuid.UUID(wf["id"]).version, 4)

    def test_node_kinds_and_counts_with_subgraphs(self) -> None:
        build_mod = _load_module("arr_build_us5", BUILD_PY)
        graph_mod = _load_module("arr_graph_us5_k", SCRIPTS_DIR / "graph.py")
        catalogue = build_mod._load_catalogue(CATALOGUE_JSON)
        profile = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))
        builder = build_mod.GraphBuilder(catalogue, profile)
        build_mod._populate_builder(builder, graph_mod, profile)
        wf, _ = builder.build()

        sg_ids = {sg["id"] for sg in wf.get("definitions", {}).get("subgraphs", [])}
        all_nodes = list(wf["nodes"])
        for sg in wf.get("definitions", {}).get("subgraphs", []):
            all_nodes.extend(sg.get("nodes", []))

        tp_count = 0
        own_count = 0
        for node in all_nodes:
            typ = node["type"]
            if typ in sg_ids:
                continue
            self.assertIn(typ, catalogue)
            kind = catalogue[typ]["kind"]
            if kind == "third-party":
                tp_count += 1
            elif kind == "own":
                own_count += 1

        self.assertEqual(tp_count, 4)
        self.assertEqual(own_count, 3)

        if V1_SCRATCH_WF.is_file():
            v1 = json.loads(V1_SCRATCH_WF.read_text(encoding="utf-8"))
            v1_sg_ids = {
                sg["id"] for sg in v1.get("definitions", {}).get("subgraphs", [])
            }
            v1_types = {
                n["type"] for n in v1["nodes"] if n["type"] not in v1_sg_ids
            }
            for sg in v1.get("definitions", {}).get("subgraphs", []):
                v1_types.update(n["type"] for n in sg.get("nodes", []))
            for node in all_nodes:
                typ = node["type"]
                if typ in sg_ids or typ in v1_types:
                    continue
                self.assertIn(catalogue[typ]["kind"], {"builtin", "frontend"})

    def test_lanes_active_no_primitive_boolean_and_d11_parity(self) -> None:
        build_mod = _load_module("arr_build_us5_d11", BUILD_PY)
        graph_mod = _load_module("arr_graph_us5_d11", SCRIPTS_DIR / "graph.py")
        catalogue = build_mod._load_catalogue(CATALOGUE_JSON)
        profile = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))
        builder = build_mod.GraphBuilder(catalogue, profile)
        build_mod._populate_builder(builder, graph_mod, profile)
        _wf, api = builder.build()

        lanes_active = [
            node
            for node in api.values()
            if (node.get("_meta") or {}).get("title") == "Lanes active?"
        ]
        self.assertEqual(len(lanes_active), 1)
        self.assertEqual(lanes_active[0]["class_type"], "ComfyOrNode")
        for key, val in lanes_active[0]["inputs"].items():
            if not key.startswith("values."):
                continue
            self.assertIsInstance(val, list)
            src_node = api[str(val[0])]
            self.assertNotEqual(src_node["class_type"], "PrimitiveBoolean")

        by_type: dict[str, list[dict[str, Any]]] = {}
        for node in api.values():
            by_type.setdefault(node["class_type"], []).append(node)

        self.assertGreaterEqual(len(by_type.get("BasicGuider", [])), 1)
        sched = by_type["Ideogram4Scheduler"][0]["inputs"]
        self.assertEqual(sched["steps"], 12)
        self.assertEqual(sched["mu"], 1.25)
        self.assertEqual(sched["std"], 2.25)
        self.assertEqual(sched["alpha"], 0.25)

        ksel = by_type["KSamplerSelect"][0]["inputs"]
        self.assertEqual(ksel["sampler_name"], "euler")

        for ref in by_type["ReferenceMultiLatent"]:
            self.assertEqual(ref["inputs"]["resolution"], "keep resolution")

        snap = by_type["Ideogram46Snapback"][0]["inputs"]
        self.assertEqual(snap["change_threshold"], 15)
        self.assertEqual(snap["blur"], 8)
        self.assertEqual(snap["feather"], 60)
        self.assertIs(snap["shade_match"], True)


class TestPhase8BuildFlags(unittest.TestCase):
    """T029 & T030: --test-image, --planner-only, --with-check-outputs, --measure."""

    def test_test_image_flags_and_invalid(self) -> None:
        ti_prompts = json.loads(
            (PROMPTS_DIR / "test_images.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for key in ("b", "c", "r"):
                p1 = tmp / f"ti_{key}_1.json"
                p2 = tmp / f"ti_{key}_2.json"
                r1 = _run_uv(
                    ["python", str(BUILD_PY), "--test-image", key, "--api-out", str(p1)]
                )
                r2 = _run_uv(
                    ["python", str(BUILD_PY), "--test-image", key, "--api-out", str(p2)]
                )
                self.assertEqual(r1.returncode, 0, r1.stderr)
                self.assertEqual(r2.returncode, 0, r2.stderr)
                self.assertEqual(p1.read_bytes(), p2.read_bytes())

                api = json.loads(p1.read_text(encoding="utf-8"))
                types = {n["class_type"] for n in api.values()}
                self.assertNotIn("Ideogram46Snapback", types)

                empty_lat = [
                    n for n in api.values() if n["class_type"] == "EmptyFlux2LatentImage"
                ]
                self.assertEqual(len(empty_lat), 1)
                self.assertEqual(empty_lat[0]["inputs"]["width"], 1024)
                self.assertEqual(empty_lat[0]["inputs"]["height"], 1024)

                sched = [
                    n for n in api.values() if n["class_type"] == "Ideogram4Scheduler"
                ]
                self.assertEqual(len(sched), 1)
                self.assertEqual(sched[0]["inputs"]["steps"], 12)
                self.assertEqual(sched[0]["inputs"]["mu"], 1.25)
                self.assertEqual(sched[0]["inputs"]["std"], 2.25)
                self.assertEqual(sched[0]["inputs"]["alpha"], 0.25)

                ksel = [n for n in api.values() if n["class_type"] == "KSamplerSelect"]
                self.assertEqual(len(ksel), 1)
                self.assertEqual(ksel[0]["inputs"]["sampler_name"], "euler")

                saves = [n for n in api.values() if n["class_type"] == "SaveImage"]
                self.assertEqual(len(saves), 1)
                self.assertEqual(
                    saves[0]["inputs"]["filename_prefix"], "Ideogram 4.6/AutoEdit_check"
                )

                clip_enc = [
                    n for n in api.values() if n["class_type"] == "CLIPTextEncode"
                ]
                self.assertTrue(
                    any(
                        n["inputs"].get("text") == ti_prompts[key]["prompt"]
                        for n in clip_enc
                    )
                )

            bad = _run_uv(
                [
                    "python",
                    str(BUILD_PY),
                    "--test-image",
                    "z",
                    "--api-out",
                    str(tmp / "bad.json"),
                ]
            )
            self.assertEqual(bad.returncode, 2)

    def test_planner_only_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            api_path = Path(td) / "planner_only.json"
            res = _run_uv(
                [
                    "python",
                    str(BUILD_PY),
                    "--planner-only",
                    "--api-out",
                    str(api_path),
                ]
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            api = json.loads(api_path.read_text(encoding="utf-8"))
            types = {n["class_type"] for n in api.values()}
            titles = {(n.get("_meta") or {}).get("title") for n in api.values()}
            self.assertIn("LlamaCppChat", types)
            self.assertIn("Planner: raw answer", titles)
            self.assertNotIn("SAM3_Detect", types)
            self.assertNotIn("AILab_LamaRemover", types)
            self.assertNotIn("SamplerCustomAdvanced", types)
            self.assertNotIn("Ideogram4Scheduler", types)

    def test_with_check_outputs_and_measure_flags(self) -> None:
        expected_checks = {
            "CHECK working image",
            "CHECK fill raw",
            "CHECK fill pasted",
            "CHECK fill area",
            "CHECK guard area",
            "CHECK edit area",
            "CHECK painted area",
        }
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ui_plain = tmp / "ui_plain.json"
            ui_chk = tmp / "ui_chk.json"
            api_chk = tmp / "api_chk.json"
            api_m3 = tmp / "api_m3.json"

            r_plain = _run_uv(["python", str(BUILD_PY), "--out", str(ui_plain)])
            r_chk = _run_uv(
                [
                    "python",
                    str(BUILD_PY),
                    "--with-check-outputs",
                    "--out",
                    str(ui_chk),
                    "--api-out",
                    str(api_chk),
                ]
            )
            self.assertEqual(r_plain.returncode, 0, r_plain.stderr)
            self.assertEqual(r_chk.returncode, 0, r_chk.stderr)
            self.assertEqual(ui_plain.read_bytes(), ui_chk.read_bytes())

            wf = json.loads(ui_chk.read_text(encoding="utf-8"))
            for node in wf["nodes"]:
                t = str(node.get("title") or "")
                self.assertFalse(t.startswith("CHECK"))
                self.assertFalse(t.startswith("MEASURE"))

            api = json.loads(api_chk.read_text(encoding="utf-8"))
            api_titles = {(n.get("_meta") or {}).get("title") for n in api.values()}
            self.assertTrue(expected_checks <= api_titles)

            r_m3 = _run_uv(
                [
                    "python",
                    str(BUILD_PY),
                    "--with-check-outputs",
                    "--measure",
                    "3",
                    "--api-out",
                    str(api_m3),
                ]
            )
            self.assertEqual(r_m3.returncode, 0, r_m3.stderr)
            m3 = json.loads(api_m3.read_text(encoding="utf-8"))
            m3_titles = {(n.get("_meta") or {}).get("title") for n in m3.values()}
            for i in (1, 2, 3):
                self.assertIn(f"MEASURE phrase {i}", m3_titles)
                self.assertIn(f"MEASURE {i} before", m3_titles)
                self.assertIn(f"MEASURE {i} after", m3_titles)

            bad_m = _run_uv(
                [
                    "python",
                    str(BUILD_PY),
                    "--with-check-outputs",
                    "--measure",
                    "9",
                    "--api-out",
                    str(tmp / "bad_m.json"),
                ]
            )
            self.assertEqual(bad_m.returncode, 2)


def _make_solid_image(
    w: int, h: int, color: tuple[int, int, int] = (100, 120, 140)
) -> dict[str, Any]:
    return {"w": w, "h": h, "pixels": [[color for _ in range(w)] for _ in range(h)]}


def _make_mask(
    w: int, h: int, rect: tuple[int, int, int, int] | None = None
) -> dict[str, Any]:
    data = [[0.0 for _ in range(w)] for _ in range(h)]
    if rect is not None:
        x0, y0, x1, y1 = rect
        for y in range(max(0, y0), min(h, y1)):
            for x in range(max(0, x0), min(w, x1)):
                data[y][x] = 1.0
    return {"w": w, "h": h, "data": data}


def _grow_mask(mask: dict[str, Any], expand: int) -> dict[str, Any]:
    w, h = mask["w"], mask["h"]
    src = mask["data"]
    if expand <= 0:
        return {"w": w, "h": h, "data": [row[:] for row in src]}
    out = [[0.0 for _ in range(w)] for _ in range(h)]
    for y in range(h):
        y0 = max(0, y - expand)
        y1 = min(h, y + expand + 1)
        for x in range(w):
            x0 = max(0, x - expand)
            x1 = min(w, x + expand + 1)
            mx = 0.0
            for yy in range(y0, y1):
                for xx in range(x0, x1):
                    mx = max(mx, src[yy][xx])
            out[y][x] = mx
    return {"w": w, "h": h, "data": out}


def _is_truthy(val: Any) -> bool:
    if isinstance(val, dict) and "data" in val:
        return any(v > 0.0 for row in val["data"] for v in row)
    return bool(val)


class _LazyComfyEvaluator:
    """Pure-Python offline lazy evaluator for ComfyUI API graphs."""

    def __init__(
        self,
        api: dict[str, Any],
        *,
        images: dict[str, dict[str, Any]] | None = None,
        painted_masks: dict[str, dict[str, Any]] | None = None,
        planner_response: str = "{}",
        describe_response: str = "A realistic body part description of fifty words.",
        detect_fn: Any = None,
    ) -> None:
        self.api = api
        self.images = images or {}
        self.painted_masks = painted_masks or {}
        self.planner_response = planner_response
        self.describe_response = describe_response
        self.detect_fn = detect_fn or (
            lambda query, img: (_make_mask(img["w"], img["h"]), [])
        )
        self.cache: dict[str, tuple[Any, ...]] = {}
        self.executed_nodes: list[str] = []
        self.previews: dict[str, str] = {}
        self.saved_images: list[dict[str, Any]] = []
        self.detect_queries: list[str] = []

    def set_by_title(self, title: str, input_name: str, value: Any) -> None:
        matched = False
        for node in self.api.values():
            if (node.get("_meta") or {}).get("title") == title:
                node["inputs"][input_name] = value
                matched = True
        if not matched:
            raise AssertionError(f"No node matched title {title!r}")

    def _eval_input(self, node_id: str, name: str, default: Any = None) -> Any:
        val = self.api[node_id]["inputs"].get(name, default)
        if isinstance(val, list) and len(val) == 2:
            src_id, slot = str(val[0]), int(val[1])
            return self.eval_node(src_id)[slot]
        return val

    def eval_node(self, node_id: str) -> tuple[Any, ...]:
        if node_id in self.cache:
            return self.cache[node_id]

        node = self.api[node_id]
        ct = node["class_type"]
        title = (node.get("_meta") or {}).get("title") or ct

        # ComfySwitchNode MUST evaluate ONLY switch, then ONLY the selected branch.
        if ct == "ComfySwitchNode":
            sw = self._eval_input(node_id, "switch")
            branch = "on_true" if _is_truthy(sw) else "on_false"
            res = (self._eval_input(node_id, branch),)
            self.executed_nodes.append(f"{node_id}:{ct}:{title}")
            self.cache[node_id] = res
            return res

        # Evaluate all linked/widget inputs for eager nodes.
        inp = {
            k: self._eval_input(node_id, k)
            for k in node.get("inputs", {})
        }
        self.executed_nodes.append(f"{node_id}:{ct}:{title}")

        res: tuple[Any, ...]
        if ct in ("PrimitiveBoolean", "PrimitiveString", "PrimitiveStringMultiline", "PrimitiveInt", "PrimitiveFloat"):
            res = (inp["value"],)
        elif ct == "PrimitiveBoundingBox":
            res = (
                {
                    "x": inp.get("x", 0),
                    "y": inp.get("y", 0),
                    "width": inp.get("width", 1),
                    "height": inp.get("height", 1),
                },
            )
        elif ct == "RegexMatch":
            flags = re.IGNORECASE if inp.get("case_insensitive") else 0
            if inp.get("multiline"):
                flags |= re.MULTILINE
            if inp.get("dotall"):
                flags |= re.DOTALL
            m = re.search(str(inp["regex_pattern"]), str(inp["string"]), flags)
            res = (m is not None,)
        elif ct == "StringContains":
            hay = str(inp["string"])
            sub = str(inp["substring"])
            if not inp.get("case_sensitive", True):
                hay, sub = hay.lower(), sub.lower()
            res = (sub in hay,)
        elif ct == "StringCompare":
            res = (str(inp["string_a"]) == str(inp["string_b"]),)
        elif ct == "StringConcatenate":
            a = str(inp.get("string_a", ""))
            b = str(inp.get("string_b", ""))
            delim = str(inp.get("delimiter", ""))
            if a and b:
                out = f"{a}{delim}{b}"
            else:
                out = a or b
            res = (out,)
        elif ct == "StringFormat":
            vals = {
                k.split(".", 1)[1]: v
                for k, v in inp.items()
                if k.startswith("values.")
            }
            res = (str(inp["f_string"]).format(**vals),)
        elif ct == "JsonExtractString":
            key = str(inp["key"])
            raw = str(inp["json_string"])
            parsed: Any = None
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                m = re.search(r"\{.*\}", raw, re.DOTALL)
                if m:
                    try:
                        parsed = json.loads(m.group(0))
                    except json.JSONDecodeError:
                        parsed = None
            val = ""
            if isinstance(parsed, dict) and key in parsed and isinstance(parsed[key], str):
                val = parsed[key]
            res = (val,)
        elif ct == "ComfyAndNode":
            vals = [v for k, v in sorted(inp.items()) if k.startswith("values.")]
            res = (all(_is_truthy(v) for v in vals),)
        elif ct == "ComfyOrNode":
            vals = [v for k, v in sorted(inp.items()) if k.startswith("values.")]
            res = (any(_is_truthy(v) for v in vals),)
        elif ct == "ComfyNotNode":
            res = (not _is_truthy(inp["value"]),)
        elif ct == "ComfyMathExpression":
            expr = str(inp["expression"]).strip()
            env = {k.split(".", 1)[1]: v for k, v in inp.items() if k.startswith("values.")}
            if expr == "a > b":
                b_val = bool(env["a"] > env["b"])
            else:
                b_val = bool(eval(expr, {"__builtins__": {}}, env))
            res = (int(b_val), float(b_val), b_val)
        elif ct == "LoadImage":
            name = str(inp["image"])
            img = self.images.get(name, _make_solid_image(32, 32))
            mask = self.painted_masks.get(name, _make_mask(img["w"], img["h"]))
            res = (img, mask)
        elif ct == "ImageScaleToTotalPixels":
            img = inp["image"]
            res = ({"w": img["w"], "h": img["h"], "pixels": [row[:] for row in img["pixels"]]},)
        elif ct == "GetImageSize":
            img = inp["image"]
            res = (img["w"], img["h"], 1)
        elif ct == "SolidMask":
            res = (_make_mask(int(inp["width"]), int(inp["height"])),)
        elif ct == "GrowMask":
            res = (_grow_mask(inp["mask"], int(inp["expand"])),)
        elif ct == "GrowMaskWithBlur":
            res = (_grow_mask(inp["mask"], int(inp.get("expand", 0))), inp["mask"])
        elif ct == "MaskComposite":
            dst = inp["destination"]
            src = inp["source"]
            op = inp["operation"]
            w, h = dst["w"], dst["h"]
            out = [[0.0 for _ in range(w)] for _ in range(h)]
            for y in range(h):
                for x in range(w):
                    d = dst["data"][y][x]
                    s = src["data"][y][x] if y < src["h"] and x < src["w"] else 0.0
                    if op == "or":
                        out[y][x] = max(d, s)
                    elif op == "add":
                        out[y][x] = min(1.0, d + s)
                    elif op == "subtract":
                        out[y][x] = max(0.0, d - s)
                    elif op == "and":
                        out[y][x] = min(d, s)
                    else:
                        out[y][x] = d
            res = ({"w": w, "h": h, "data": out},)
        elif ct == "ResizeImageMaskNode":
            src = inp["input"]
            rt = inp.get("resize_type")
            if "data" in src:
                if rt == "scale dimensions" and inp.get("resize_type.width") == 1 and inp.get("resize_type.height") == 1:
                    total = sum(v for row in src["data"] for v in row)
                    mean = total / max(1, src["w"] * src["h"])
                    res = ({"w": 1, "h": 1, "data": [[float(mean > 0.0)]]},)
                elif rt == "match size":
                    ref = inp["resize_type.reference"]
                    tw, th = ref["w"], ref["h"]
                    out = [
                        [
                            src["data"][min(src["h"] - 1, y * src["h"] // th)][
                                min(src["w"] - 1, x * src["w"] // tw)
                            ]
                            for x in range(tw)
                        ]
                        for y in range(th)
                    ]
                    res = ({"w": tw, "h": th, "data": out},)
                else:
                    res = (src,)
            else:
                res = (src,)
        elif ct == "ImageCompositeMasked":
            dst = inp["destination"]
            src = inp["source"]
            mask = inp["mask"]
            w, h = dst["w"], dst["h"]
            out_px = []
            for y in range(h):
                row = []
                for x in range(w):
                    m = mask["data"][y][x] if y < mask["h"] and x < mask["w"] else 0.0
                    if m <= 0.0:
                        row.append(dst["pixels"][y][x])
                    else:
                        dr, dg, db = dst["pixels"][y][x]
                        sr, sg, sb = src["pixels"][y][x]
                        row.append(
                            (
                                round(m * sr + (1.0 - m) * dr),
                                round(m * sg + (1.0 - m) * dg),
                                round(m * sb + (1.0 - m) * db),
                            )
                        )
                out_px.append(row)
            res = ({"w": w, "h": h, "pixels": out_px},)
        elif ct == "MaskToImage":
            m = inp["mask"]
            px = [
                [(int(v * 255), int(v * 255), int(v * 255)) for v in row]
                for row in m["data"]
            ]
            res = ({"w": m["w"], "h": m["h"], "pixels": px},)
        elif ct == "ImageBlend":
            res = (inp["image1"],)
        elif ct == "LlamaCppChat":
            if "body part" in str(inp.get("instructions", "")).lower():
                res = (self.describe_response,)
            else:
                res = (self.planner_response,)
        elif ct == "CLIPTextEncode":
            res = ({"text": str(inp.get("text", ""))},)
        elif ct == "SAM3_Detect":
            query = str((inp.get("conditioning") or {}).get("text", ""))
            self.detect_queries.append(query)
            mask, boxes = self.detect_fn(query, inp["image"])
            res = (mask, boxes)
        elif ct == "AILab_LamaRemover":
            img = inp["images"]
            # Paint entire image magenta to prove ImageCompositeMasked enforces mask boundaries
            res = (_make_solid_image(img["w"], img["h"], (255, 0, 255)),)
        elif ct == "ImageCropByMaskAndResize":
            img = inp["image"]
            res = (img, inp["mask"], [0, 0, img["w"], img["h"]])
        elif ct in ("CheckpointLoaderSimple", "UNETLoader", "CLIPLoader", "VAELoader", "KSamplerSelect", "RandomNoise"):
            res = ({"type": ct}, {"type": ct + "_CLIP"})
        elif ct in ("BasicGuider", "Ideogram4Scheduler", "SamplerCustomAdvanced", "VAEDecode"):
            res = ({"type": ct},)
        elif ct == "ReferenceMultiLatent":
            res = ({"type": "COND"}, {"type": "NEG"}, {"type": "LATENT"})
        elif ct == "Ideogram46Snapback":
            res = (inp["reference"],)
        elif ct == "ImageUncropByMask":
            dst = inp["destination"]
            src = inp["source"]
            mask = inp["mask"]
            w, h = dst["w"], dst["h"]
            out_px = []
            for y in range(h):
                row = []
                for x in range(w):
                    m = mask["data"][y][x] if y < mask["h"] and x < mask["w"] else 0.0
                    row.append(dst["pixels"][y][x] if m <= 0.0 else src["pixels"][y][x])
                out_px.append(row)
            res = ({"w": w, "h": h, "pixels": out_px},)
        elif ct == "PreviewAny":
            val = inp.get("source")
            txt = val if isinstance(val, str) else json.dumps(val)
            self.previews[title] = txt
            res = (txt,)
        elif ct == "SaveImage":
            self.saved_images.append(
                {
                    "title": title,
                    "filename_prefix": inp.get("filename_prefix", ""),
                    "image": inp.get("images"),
                }
            )
            res = ()
        elif ct in ("PreviewImage", "ImageCompare"):
            res = ()
        else:
            raise AssertionError(f"Unhandled node type in lazy evaluator: {ct}")

        self.cache[node_id] = res
        return res

    def run(self) -> None:
        output_types = {"SaveImage", "PreviewAny", "PreviewImage", "ImageCompare"}
        for nid, node in self.api.items():
            if node["class_type"] in output_types:
                self.eval_node(nid)

    def executed_types(self) -> set[str]:
        return {entry.split(":", 2)[1] for entry in self.executed_nodes}


class TestSyntheticGraphValidation(unittest.TestCase):
    """Offline lazy ComfyUI evaluator validating 7 synthetic end-to-end scenarios."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.build_mod = _load_module("arr_build_synth", BUILD_PY)
        cls.graph_mod = _load_module("arr_graph_synth", SCRIPTS_DIR / "graph.py")
        cls.catalogue = cls.build_mod._load_catalogue(CATALOGUE_JSON)
        cls.profile = json.loads(PUBLIC_PROFILE.read_text(encoding="utf-8"))

    def _fresh_api(self) -> dict[str, Any]:
        builder = self.build_mod.GraphBuilder(self.catalogue, self.profile)
        self.build_mod._populate_builder(builder, self.graph_mod, self.profile)
        _wf, api = builder.build()
        return api

    def test_scenario_1_fill_off_misbehaving_planner(self) -> None:
        api = self._fresh_api()
        plan = json.dumps(
            {
                "lama_targets": "sunglasses",
                "edit_targets": "mug",
                "anatomy_target": "",
                "edit_caption": "Remove the sunglasses and mug.",
                "notes": "",
            }
        )

        def detect(query: str, img: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            if "sunglasses" in query:
                return _make_mask(img["w"], img["h"], (4, 4, 10, 10)), [
                    {"x": 4, "y": 4, "width": 6, "height": 6, "score": 0.9}
                ]
            return _make_mask(img["w"], img["h"]), []

        ev = _LazyComfyEvaluator(api, planner_response=plan, detect_fn=detect)
        ev.run()
        self.assertNotIn("AILab_LamaRemover", ev.executed_types())
        self.assertTrue(any("sunglasses" in q for q in ev.detect_queries))
        self.assertEqual(ev.saved_images[0]["filename_prefix"], "Ideogram 4.6/Auto Edit")
        self.assertTrue(ev.previews["STATUS"].startswith("EDITED. Lanes:"))

    def test_scenario_2_nothing_asked(self) -> None:
        api = self._fresh_api()
        ev = _LazyComfyEvaluator(api)
        ev.set_by_title("2 · REMOVE  (one item per line, loose words are fine)", "value", "   \n")
        ev.set_by_title("3 · REPLACE  (old > new, or just the old item)", "value", "")
        ev.set_by_title("Anatomy from reference", "value", False)
        ev.run()
        self.assertNotIn("LlamaCppChat", ev.executed_types())
        self.assertEqual(
            ev.saved_images[0]["filename_prefix"],
            "Ideogram 4.6/AutoEdit_NOT_EDITED",
        )
        self.assertIn("NOT_EDITED: nothing was asked.", ev.previews["STATUS"])

    def test_scenario_3_unusable_truncated_planner_json(self) -> None:
        api = self._fresh_api()
        raw = '{"lama_targets": "", "edit_targets":'
        ev = _LazyComfyEvaluator(api, planner_response=raw)
        ev.run()
        self.assertEqual(
            ev.saved_images[0]["filename_prefix"],
            "Ideogram 4.6/AutoEdit_NOT_EDITED",
        )
        self.assertIn(
            "NOT_EDITED: the planner's answer had no usable targets.",
            ev.previews["STATUS"],
        )
        self.assertEqual(ev.previews["Planner: raw answer"], raw)

    def test_scenario_4_valid_target_detector_empty(self) -> None:
        api = self._fresh_api()
        plan = json.dumps(
            {
                "lama_targets": "",
                "edit_targets": "blue vase",
                "anatomy_target": "",
                "edit_caption": "Remove the blue vase.",
                "notes": "",
            }
        )
        ev = _LazyComfyEvaluator(api, planner_response=plan)
        ev.run()
        self.assertEqual(
            ev.saved_images[0]["filename_prefix"],
            "Ideogram 4.6/AutoEdit_NOT_EDITED",
        )
        self.assertIn("NOT_EDITED: no target was found.", ev.previews["STATUS"])
        self.assertIn("Edit found none of these targets:", ev.previews["STATUS"])
        self.assertNotIn("AILab_LamaRemover", ev.executed_types())
        self.assertNotIn("SamplerCustomAdvanced", ev.executed_types())

    def test_scenario_5_anatomy_painted_nonempty_with_empty_planner(self) -> None:
        api = self._fresh_api()
        plan = json.dumps(
            {
                "lama_targets": "",
                "edit_targets": "",
                "anatomy_target": "",
                "edit_caption": "Add the hand from reference.",
                "notes": "",
            }
        )
        painted = _make_mask(32, 32, (8, 8, 16, 16))
        ev = _LazyComfyEvaluator(
            api,
            painted_masks={self.profile["photo"]: painted},
            planner_response=plan,
        )
        ev.set_by_title("2 · REMOVE  (one item per line, loose words are fine)", "value", "")
        ev.set_by_title("3 · REPLACE  (old > new, or just the old item)", "value", "")
        ev.set_by_title("Anatomy from reference", "value", True)
        ev.set_by_title("Use painted area for anatomy", "value", True)
        ev.run()
        self.assertEqual(ev.saved_images[0]["filename_prefix"], "Ideogram 4.6/Auto Edit")
        self.assertIn("anatomy", ev.previews["STATUS"])
        self.assertFalse(
            any("SAM 3.1 · find anatomy" in e for e in ev.executed_nodes)
        )

    def test_scenario_6_anatomy_painted_all_zero(self) -> None:
        api = self._fresh_api()
        plan = json.dumps(
            {
                "lama_targets": "",
                "edit_targets": "",
                "anatomy_target": "hand",
                "edit_caption": "Add hand.",
                "notes": "",
            }
        )
        ev = _LazyComfyEvaluator(
            api,
            painted_masks={self.profile["photo"]: _make_mask(32, 32)},
            planner_response=plan,
        )
        ev.set_by_title("2 · REMOVE  (one item per line, loose words are fine)", "value", "")
        ev.set_by_title("3 · REPLACE  (old > new, or just the old item)", "value", "")
        ev.set_by_title("Anatomy from reference", "value", True)
        ev.set_by_title("Use painted area for anatomy", "value", True)
        ev.run()
        self.assertEqual(
            ev.saved_images[0]["filename_prefix"],
            "Ideogram 4.6/AutoEdit_NOT_EDITED",
        )
        self.assertIn(
            "Anatomy did not run: nothing is painted on the photo.",
            ev.previews["STATUS"],
        )

    def test_scenario_7_fill_guard_subtracts_person_overlap(self) -> None:
        api = self._fresh_api()
        plan = json.dumps(
            {
                "lama_targets": "sunglasses",
                "edit_targets": "",
                "anatomy_target": "",
                "edit_caption": "",
                "notes": "",
            }
        )
        photo_img = _make_solid_image(64, 64, (50, 100, 150))

        def detect(query: str, img: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            if "person" in query:
                return _make_mask(img["w"], img["h"], (10, 10, 30, 30)), [
                    {"x": 10, "y": 10, "width": 20, "height": 20, "score": 0.95}
                ]
            if "sunglasses" in query:
                return _make_mask(img["w"], img["h"], (15, 15, 50, 25)), [
                    {"x": 15, "y": 15, "width": 35, "height": 10, "score": 0.92}
                ]
            return _make_mask(img["w"], img["h"]), []

        ev = _LazyComfyEvaluator(
            api,
            images={self.profile["photo"]: photo_img},
            planner_response=plan,
            detect_fn=detect,
        )
        ev.set_by_title("2 · REMOVE  (one item per line, loose words are fine)", "value", "sunglasses")
        ev.set_by_title("3 · REPLACE  (old > new, or just the old item)", "value", "")
        ev.set_by_title("Use fast fill for background clutter", "value", True)
        ev.run()

        self.assertEqual(ev.saved_images[0]["filename_prefix"], "Ideogram 4.6/Auto Edit")
        self.assertIn(
            "A fast-fill target touches a person or an animal and was left unchanged there.",
            ev.previews["STATUS"],
        )
        self.assertNotIn("SamplerCustomAdvanced", ev.executed_types())
        self.assertNotIn("ImageCropByMaskAndResize", ev.executed_types())

        out_img = ev.saved_images[0]["image"]
        # Guard region (person rect [10..30, 10..30] grown by 16 -> [0..46, 0..46] clipped, wait:
        # specifically [10..30, 10..30] itself must have 0 changed pixels!)
        for y in range(10, 30):
            for x in range(10, 30):
                self.assertEqual(
                    out_img["pixels"][y][x],
                    (50, 100, 150),
                    f"Guard pixel ({x},{y}) was modified!",
                )
        # Outside fill grow (sunglasses [15..50, 15..25] grown by 8 -> [7..58, 7..33]):
        # e.g. y >= 34 or x >= 58 must have 0 changed pixels
        for y in range(34, 64):
            for x in range(64):
                self.assertEqual(
                    out_img["pixels"][y][x],
                    (50, 100, 150),
                    f"Outside fill pixel ({x},{y}) was modified!",
                )
        # Inside unguarded fill region (e.g. x=52, y=20) should be filled!
        self.assertEqual(out_img["pixels"][20][52], (255, 0, 255))


if __name__ == "__main__":
    unittest.main()
