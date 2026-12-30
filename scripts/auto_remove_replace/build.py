"""Deterministic workflow builder and validator for Auto Remove-Replace v2."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import ssl
import sys
import urllib.error
import urllib.request
import uuid
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = REPO_ROOT / "scripts" / "auto_remove_replace" / "profile.public.json"
DEFAULT_OUT = REPO_ROOT / "docs" / "auto-remove-replace.json"
DEFAULT_GRAPH = REPO_ROOT / "scripts" / "auto_remove_replace" / "graph.py"
CATALOGUE_PATH = REPO_ROOT / "scripts" / "auto_remove_replace" / "catalogue.json"
TEST_IMAGES_PATH = (
    REPO_ROOT / "scripts" / "auto_remove_replace" / "prompts" / "test_images.json"
)
LOCAL_PROFILE_PATH = REPO_ROOT / "tmp" / "auto-remove-replace" / "profile.local.json"
DEFAULT_WORKFLOW_ID = "d23c2f3a-7a49-4234-b809-fc42b330a826"
CHECK_FILENAME_PREFIX = "Ideogram 4.6/AutoEdit_check"
VALID_TEST_IMAGES = frozenset({"b", "c", "r"})

V1_BASELINE_TYPES = frozenset(
    {
        "AILab_LamaRemover",
        "BasicGuider",
        "BasicScheduler",
        "CLIPLoader",
        "CLIPTextEncode",
        "CheckpointLoaderSimple",
        "ComfySwitchNode",
        "ConditioningZeroOut",
        "GetImageSize",
        "GrowMask",
        "GrowMaskWithBlur",
        "ImageBlend",
        "ImageCompare",
        "ImageCropByMaskAndResize",
        "ImageScaleToTotalPixels",
        "ImageUncropByMask",
        "JsonExtractString",
        "KSamplerSelect",
        "LlamaCppChat",
        "LoadImage",
        "MarkdownNote",
        "MaskToImage",
        "PreviewAny",
        "PreviewImage",
        "PrimitiveBoolean",
        "PrimitiveStringMultiline",
        "RandomNoise",
        "ReferenceMultiLatent",
        "ResizeImageMaskNode",
        "SAM3_Detect",
        "SamplerCustomAdvanced",
        "SaveImage",
        "SolidMask",
        "SparkCivitaiExport",
        "StringCompare",
        "StringConcatenate",
        "UNETLoader",
        "VAEDecode",
        "VAELoader",
    }
)

UI_ONLY_TYPES = frozenset({"ImageCompare", "MarkdownNote"})
VALID_PROBES = frozenset({"1a", "1b", "2a", "2b", "2c"})
WIDGET_TYPES = frozenset({"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"})
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
HOME_PATH_RE = re.compile(r"/home/[A-Za-z0-9._-]+")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        raise urllib.error.HTTPError(
            newurl, code, "Redirects are not allowed", headers, fp
        )


def _default_for_type(typ: str) -> Any:
    if typ == "INT":
        return 0
    if typ == "FLOAT":
        return 0.0
    if typ == "BOOLEAN":
        return False
    return ""


def _overlap_ratio(
    a_pos: list[int | float],
    a_size: list[int | float],
    b_pos: list[int | float],
    b_size: list[int | float],
) -> float:
    ax1, ay1 = float(a_pos[0]), float(a_pos[1])
    ax2, ay2 = ax1 + float(a_size[0]), ay1 + float(a_size[1])
    bx1, by1 = float(b_pos[0]), float(b_pos[1])
    bx2, by2 = bx1 + float(b_size[0]), by1 + float(b_size[1])
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, float(a_size[0]) * float(a_size[1]))
    area_b = max(1.0, float(b_size[0]) * float(b_size[1]))
    return inter / min(area_a, area_b)


class GraphBuilder:
    """Reusable builder supporting v1 n()/group() declarations and subgraphs."""

    def __init__(
        self, catalogue: dict[str, dict[str, Any]], profile: dict[str, Any]
    ) -> None:
        self.catalogue = catalogue
        self.profile = profile
        self.nodes: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.groups: list[tuple[str, list[str], str]] = []
        self.subgraphs: list[dict[str, Any]] = []
        self.workflow_id: str = DEFAULT_WORKFLOW_ID
        self.extra: dict[str, Any] = {}
        self.expected_counts: tuple[int, int] | None = (4, 3)

    def set_workflow_id(self, workflow_id: str) -> None:
        self.workflow_id = workflow_id

    def n(
        self,
        key: str,
        typ: str,
        title: str | None = None,
        pos: tuple[int, int] | list[int] = (0, 0),
        size: tuple[int, int] | list[int] | None = None,
        vals: dict[str, Any] | None = None,
        links: dict[str, tuple[str, int | str]] | None = None,
        mt: str | None = None,
        color: tuple[str, str] | None = None,
        mode: int = 0,
    ) -> None:
        if key in self.nodes:
            raise ValueError(f"Duplicate node key: {key}")
        self.nodes[key] = {
            "key": key,
            "type": typ,
            "title": title,
            "pos": [int(pos[0]), int(pos[1])],
            "size": [int(size[0]), int(size[1])] if size is not None else [300, 130],
            "vals": dict(vals or {}),
            "links": dict(links or {}),
            "mt": mt,
            "color": color,
            "mode": int(mode),
        }
        self.order.append(key)

    def group(self, title: str, keys: list[str], color: str = "#3f789e") -> None:
        self.groups.append((title, list(keys), color))

    def add_subgraph_definition(self, sub_def: dict[str, Any]) -> None:
        self.subgraphs.append(sub_def)

    def _node_schema(self, spec: dict[str, Any]) -> dict[str, Any]:
        typ = spec["type"]
        sub_map = {sg["id"]: sg for sg in self.subgraphs}
        if typ in sub_map:
            sg = sub_map[typ]
            ins = [
                (inp["name"], inp.get("type", "*"), False, False)
                for inp in sg.get("inputs", [])
            ]
            outs = [
                (out["name"], out.get("type", "*")) for out in sg.get("outputs", [])
            ]
            return {"inputs": ins, "outputs": outs, "widgets": []}

        entry = self.catalogue.get(typ)
        if entry is None:
            raise ValueError(f"Unknown node type not in catalogue: {typ}")

        mt = spec["mt"] or "IMAGE"
        sockets: list[tuple[str, str, bool, bool]] = []
        widgets: list[tuple[str, str, bool, bool]] = []
        widget_names: list[str] = []
        existing_names = {i["name"] for i in entry.get("inputs", [])}
        for inp in entry.get("inputs", []):
            name = inp["name"]
            raw_type = inp["type"]
            optional = not bool(inp.get("required", True))
            if raw_type == "COMFY_AUTOGROW_V3":
                matched = [
                    lk
                    for lk in spec["links"]
                    if lk.startswith(f"{name}.") and lk not in existing_names
                ]
                if matched:
                    for lk in matched:
                        sockets.append((lk, "*", optional, False))
                elif not any(e.startswith(f"{name}.") for e in existing_names):
                    sockets.append((f"{name}.value0", "*", optional, False))
                continue
            ityp = mt if raw_type in {"MT", "COMFY_MATCHTYPE_V3"} else raw_type
            is_w = bool(inp.get("widget"))
            item = (name, ityp, optional, is_w)
            if is_w:
                widgets.append(item)
                widget_names.append(name)
                for lk in spec["links"]:
                    if lk.startswith(f"{name}.") and lk not in existing_names:
                        sockets.append((lk, "*", True, False))
            else:
                sockets.append(item)
        outs = [
            (
                out["name"],
                mt if out["type"] in {"MT", "COMFY_MATCHTYPE_V3"} else out["type"],
            )
            for out in entry.get("outputs", [])
        ]
        return {"inputs": sockets + widgets, "outputs": outs, "widgets": widget_names}

    def _resolve_positions(self) -> dict[str, list[int]]:
        positions = {k: list(self.nodes[k]["pos"]) for k in self.order}
        node_to_group: dict[str, int] = {}
        for gi, (_, keys, _) in enumerate(self.groups):
            for k in keys:
                node_to_group[k] = gi

        placed: list[tuple[list[int], list[int]]] = []
        col_y: dict[int, int] = {}
        for k in self.order:
            size = self.nodes[k]["size"]
            pos = list(positions[k])
            if pos == [0, 0] and k in node_to_group:
                gi = node_to_group[k]
                pos = [gi * 460, col_y.get(gi, 100)]
            while any(
                _overlap_ratio(pos, size, p_pos, p_size) > 0.30
                for p_pos, p_size in placed
            ):
                pos[1] += size[1] + 40
            positions[k] = pos
            placed.append((pos, size))
            if k in node_to_group:
                gi = node_to_group[k]
                col_y[gi] = max(col_y.get(gi, 100), pos[1] + size[1] + 40)
        return positions

    def build(self) -> tuple[dict[str, Any], dict[str, Any]]:
        ids = {k: i + 1 for i, k in enumerate(self.order)}
        schemas = {k: self._node_schema(self.nodes[k]) for k in self.order}
        positions = self._resolve_positions()

        fe: dict[str, dict[str, Any]] = {}
        nodes_list: list[dict[str, Any]] = []
        for idx, k in enumerate(self.order):
            spec = self.nodes[k]
            schema = schemas[k]
            node_obj: dict[str, Any] = {
                "id": ids[k],
                "type": spec["type"],
                "pos": positions[k],
                "size": list(spec["size"]),
                "flags": {},
                "order": idx,
                "mode": spec["mode"],
                "inputs": [],
                "outputs": [],
                "properties": {"Node name for S&R": spec["type"]},
            }
            if spec["title"]:
                node_obj["title"] = spec["title"]
            if spec["color"]:
                node_obj["color"], node_obj["bgcolor"] = spec["color"]
            for name, typ, optional, is_w in schema["inputs"]:
                inp_obj: dict[str, Any] = {"name": name, "type": typ, "link": None}
                if optional:
                    inp_obj["shape"] = 7
                if is_w:
                    inp_obj["widget"] = {"name": name}
                node_obj["inputs"].append(inp_obj)
            for name, typ in schema["outputs"]:
                node_obj["outputs"].append({"name": name, "type": typ, "links": []})

            wv: list[Any] = []
            cat_inputs = {
                inp["name"]: inp["type"]
                for inp in self.catalogue.get(spec["type"], {}).get("inputs", [])
            }
            for w in schema["widgets"]:
                val = spec["vals"].get(
                    w, _default_for_type(cat_inputs.get(w, "STRING"))
                )
                wv.append(val)
                if spec["type"] == "RandomNoise" and w == "noise_seed":
                    wv.append("randomize")
            if spec["type"] == "LoadImage":
                wv = [spec["vals"].get("image", "photo.png"), "image"]
            if spec["type"] == "MarkdownNote":
                wv = [spec["vals"].get("text", "")]
            node_obj["widgets_values"] = wv
            fe[k] = node_obj
            nodes_list.append(node_obj)

        links: list[list[Any]] = []
        lid = 0
        for k in self.order:
            spec = self.nodes[k]
            dst_node = fe[k]
            dst_names = [inp["name"] for inp in dst_node["inputs"]]
            for iname, target in spec["links"].items():
                src_key, out_ref = target
                if src_key not in fe:
                    raise ValueError(f"Unknown source node key in link: {src_key}")
                if iname not in dst_names:
                    raise ValueError(f"Unknown input {iname!r} on node {k}")
                src_node = fe[src_key]
                out_names = [o["name"] for o in src_node["outputs"]]
                si = out_ref if isinstance(out_ref, int) else out_names.index(out_ref)
                ti = dst_names.index(iname)
                lid += 1
                ltype = src_node["outputs"][si]["type"]
                links.append([lid, src_node["id"], si, dst_node["id"], ti, ltype])
                dst_node["inputs"][ti]["link"] = lid
                src_node["outputs"][si]["links"].append(lid)

        groups: list[dict[str, Any]] = []
        for gi, (title, keys, color) in enumerate(self.groups):
            if not keys:
                continue
            xs = [fe[k]["pos"][0] for k in keys]
            ys = [fe[k]["pos"][1] for k in keys]
            xe = [fe[k]["pos"][0] + fe[k]["size"][0] for k in keys]
            ye = [fe[k]["pos"][1] + fe[k]["size"][1] for k in keys]
            groups.append(
                {
                    "id": gi + 1,
                    "title": title,
                    "bounding": [
                        min(xs) - 30,
                        min(ys) - 80,
                        max(xe) - min(xs) + 60,
                        max(ye) - min(ys) + 110,
                    ],
                    "color": color,
                    "flags": {},
                }
            )

        sub_ids = {sg["id"] for sg in self.subgraphs}
        api: dict[str, Any] = {}
        for k in self.order:
            spec = self.nodes[k]
            if spec["type"] in UI_ONLY_TYPES or spec["type"] in sub_ids:
                continue
            schema = schemas[k]
            inp_map: dict[str, Any] = {}
            cat_inputs = {
                inp["name"]: inp["type"]
                for inp in self.catalogue.get(spec["type"], {}).get("inputs", [])
            }
            for w in schema["widgets"]:
                if w not in spec["links"]:
                    inp_map[w] = spec["vals"].get(
                        w, _default_for_type(cat_inputs.get(w, "STRING"))
                    )
                for sub_k, sub_v in spec["vals"].items():
                    if sub_k.startswith(f"{w}.") and sub_k not in spec["links"]:
                        inp_map[sub_k] = sub_v
            for iname, (src_key, out_ref) in spec["links"].items():
                src_node = fe[src_key]
                out_names = [o["name"] for o in src_node["outputs"]]
                si = out_ref if isinstance(out_ref, int) else out_names.index(out_ref)
                inp_map[iname] = [str(src_node["id"]), si]
            api_entry: dict[str, Any] = {"class_type": spec["type"], "inputs": inp_map}
            if spec["title"]:
                api_entry["_meta"] = {"title": spec["title"]}
            api[str(ids[k])] = api_entry

        wf: dict[str, Any] = {
            "id": self.workflow_id,
            "revision": 0,
            "last_node_id": len(nodes_list),
            "last_link_id": len(links),
            "nodes": nodes_list,
            "links": links,
            "groups": groups,
            "config": {},
            "extra": dict(self.extra),
            "version": 0.4,
        }
        if self.subgraphs:
            wf["definitions"] = {"subgraphs": list(self.subgraphs)}
        return wf, api


def _load_json(path: pathlib.Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable {label}: {path} ({exc})") from exc


def _load_catalogue(path: pathlib.Path = CATALOGUE_PATH) -> dict[str, dict[str, Any]]:
    raw = _load_json(path, "catalogue")
    if not isinstance(raw, list):
        raise TypeError("Catalogue must be a JSON list.")
    return {entry["type"]: entry for entry in raw}


def _load_graph_module(graph_path: pathlib.Path) -> Any:
    if not graph_path.is_file():
        raise ValueError(f"Graph file not found: {graph_path}")
    spec = importlib.util.spec_from_file_location(
        "_auto_remove_replace_graph", graph_path
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load graph module: {graph_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _populate_builder(
    builder: GraphBuilder, graph_mod: Any, profile: dict[str, Any]
) -> None:
    if hasattr(graph_mod, "WORKFLOW_ID"):
        builder.set_workflow_id(graph_mod.WORKFLOW_ID)
    if hasattr(graph_mod, "EXTRA"):
        builder.extra = dict(graph_mod.EXTRA)
    if hasattr(graph_mod, "EXPECTED_COUNTS"):
        builder.expected_counts = graph_mod.EXPECTED_COUNTS
    if hasattr(graph_mod, "build_graph"):
        graph_mod.build_graph(builder, profile)
        return
    for sg in getattr(graph_mod, "SUBGRAPH_DEFINITIONS", []):
        builder.add_subgraph_definition(sg)
    nodes = getattr(graph_mod, "NODES", {})
    order = getattr(graph_mod, "ORDER", list(nodes.keys()))
    for k in order:
        spec = nodes[k]
        builder.n(
            spec["key"],
            spec["type"],
            title=spec.get("title"),
            pos=spec.get("pos", (0, 0)),
            size=spec.get("size"),
            vals=spec.get("vals"),
            links=spec.get("links"),
            mt=spec.get("mt"),
            color=spec.get("color"),
            mode=spec.get("mode", 0),
        )
    for title, keys, color in getattr(graph_mod, "GROUPS", []):
        builder.group(title, keys, color)


def _check_graph_links(
    graph_label: str,
    nodes: list[dict[str, Any]],
    links: list[Any],
    errors: list[str],
) -> None:
    by_id = {n["id"]: n for n in nodes}
    link_map: dict[int, tuple[int, int, int, int]] = {}
    for lk in links:
        if isinstance(lk, list) and len(lk) >= 6:
            lid, oid, oslot, tid, tslot = lk[0], lk[1], lk[2], lk[3], lk[4]
        elif isinstance(lk, dict):
            lid = lk.get("id")
            oid = lk.get("origin_id")
            oslot = lk.get("origin_slot")
            tid = lk.get("target_id")
            tslot = lk.get("target_slot")
        else:
            errors.append(f"{graph_label}: malformed link entry {lk!r}")
            continue
        link_map[lid] = (oid, oslot, tid, tslot)
        if oid not in (-10, -20):
            src = by_id.get(oid)
            if src is None:
                errors.append(f"{graph_label}: link {lid} missing origin node {oid}")
            elif not (0 <= oslot < len(src.get("outputs", []))):
                errors.append(
                    f"{graph_label}: link {lid} origin slot {oslot} out of range"
                )
            elif lid not in (src["outputs"][oslot].get("links") or []):
                errors.append(
                    f"{graph_label}: link {lid} missing from origin node {oid} output {oslot}"
                )
        if tid not in (-10, -20):
            dst = by_id.get(tid)
            if dst is None:
                errors.append(f"{graph_label}: link {lid} missing target node {tid}")
            elif not (0 <= tslot < len(dst.get("inputs", []))):
                errors.append(
                    f"{graph_label}: link {lid} target slot {tslot} out of range"
                )
            elif dst["inputs"][tslot].get("link") != lid:
                errors.append(
                    f"{graph_label}: link {lid} mismatch on target node {tid} input {tslot}"
                )

    for n in nodes:
        nid = n["id"]
        for slot, inp in enumerate(n.get("inputs", [])):
            lid = inp.get("link")
            if lid is not None:
                entry = link_map.get(lid)
                if entry is None or entry[2] != nid or entry[3] != slot:
                    errors.append(
                        f"{graph_label}: node {nid} input {slot} references missing/mismatched link {lid}"
                    )
        for slot, out in enumerate(n.get("outputs", [])):
            for lid in out.get("links") or []:
                if not isinstance(lid, int):
                    errors.append(
                        f"{graph_label}: node {nid} output {slot} has non-integer link id {lid!r}"
                    )
                    continue
                entry = link_map.get(lid)
                if entry is None or entry[0] != nid or entry[1] != slot:
                    errors.append(
                        f"{graph_label}: node {nid} output {slot} references missing/mismatched link {lid}"
                    )


def _check_widget_value(val: Any, typ: str) -> bool:
    if typ == "INT":
        return isinstance(val, int) and not isinstance(val, bool)
    if typ == "FLOAT":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if typ == "STRING":
        return isinstance(val, str)
    if typ == "BOOLEAN":
        return isinstance(val, bool)
    if typ == "COMBO":
        return isinstance(val, (str, int, float, bool))
    return True


def _check_leaks(
    repo_root: pathlib.Path, local_profile_path: pathlib.Path, errors: list[str]
) -> None:
    forbidden_literals: list[str] = []
    if local_profile_path.is_file():
        try:
            lp = json.loads(local_profile_path.read_text(encoding="utf-8"))
            for key in ("photo", "anatomy_reference"):
                val = lp.get(key)
                if isinstance(val, str) and val:
                    forbidden_literals.append(val)
            for val in lp.values():
                if isinstance(val, str) and "/" in val:
                    forbidden_literals.append(val)
        except (OSError, json.JSONDecodeError):
            pass

    for folder_name in ("docs", "scripts"):
        folder = repo_root / folder_name
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            rel = path.relative_to(repo_root)
            for match in IPV4_RE.finditer(text):
                ip = match.group(0)
                if ip != "127.0.0.1" and set(ip.split(".")) != {"0"}:
                    errors.append(f"Leak check: IPv4 address found in {rel}")
                    break
            if HOME_PATH_RE.search(text):
                errors.append(f"Leak check: /home/ path found in {rel}")
            for lit in forbidden_literals:
                if lit in text:
                    errors.append(f"Leak check: local profile value found in {rel}")


def _fetch_live_object_info(base_url: str) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/object_info"
    ctx: ssl.SSLContext | None = None
    if url.lower().startswith("https://"):
        if os.environ.get("COMFYUI_INSECURE_TLS") == "1":
            ctx = ssl._create_unverified_context()  # nosec B323
        else:
            ca_file = pathlib.Path.home() / "Apps" / "comfyui-lan-root.crt"
            if ca_file.is_file():
                ctx = ssl.create_default_context(cafile=str(ca_file))
    handlers: list[Any] = [_NoRedirectHandler()]
    if ctx is not None:
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, method="GET")
    with opener.open(req, timeout=10) as resp:
        if resp.status != 200:
            raise OSError(f"HTTP {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


def run_checks(
    wf: dict[str, Any],
    catalogue: dict[str, dict[str, Any]],
    *,
    expected_counts: tuple[int, int] | None = (4, 3),
    repo_root: pathlib.Path = REPO_ROOT,
    local_profile_path: pathlib.Path = LOCAL_PROFILE_PATH,
) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []

    # 1. UUID v4 check
    try:
        parsed = uuid.UUID(str(wf.get("id", "")))
        if parsed.version != 4:
            errors.append(f"Workflow id {wf.get('id')!r} is not UUID v4")
    except ValueError:
        errors.append(f"Workflow id {wf.get('id')!r} is not a valid UUID")

    subgraphs = wf.get("definitions", {}).get("subgraphs", [])
    sub_ids = {sg["id"] for sg in subgraphs if "id" in sg}

    # 2. Root group membership
    grouped_ids = {nid for g in wf.get("groups", []) for nid in g.get("nodes", [])}
    if not grouped_ids and wf.get("groups"):
        # Groups store bounding boxes, check builder groups? Wait: UI groups don't list node ids unless stored.
        pass

    # 3. Links, overlaps, widgets, types across root and subgraphs
    graphs: list[tuple[str, list[dict[str, Any]], list[Any]]] = [
        ("root", wf.get("nodes", []), wf.get("links", []))
    ]
    for sg in subgraphs:
        graphs.append(
            (f"subgraph:{sg.get('id')}", sg.get("nodes", []), sg.get("links", []))
        )

    total_nodes = 0
    third_party_count = 0
    own_count = 0
    in_use_types: set[str] = set()

    for label, nodes, links in graphs:
        total_nodes += len(nodes)
        _check_graph_links(label, nodes, links, errors)

        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if (
                    _overlap_ratio(
                        nodes[i]["pos"],
                        nodes[i]["size"],
                        nodes[j]["pos"],
                        nodes[j]["size"],
                    )
                    > 0.30
                ):
                    errors.append(
                        f"{label}: nodes {nodes[i]['id']} and {nodes[j]['id']} overlap by >30%"
                    )

        for n in nodes:
            typ = n.get("type", "")
            if typ in sub_ids:
                continue
            cat = catalogue.get(typ)
            if cat is None:
                errors.append(
                    f"{label}: node {n['id']} type {typ!r} missing from catalogue.json"
                )
                continue
            in_use_types.add(typ)
            kind = cat.get("kind")
            if typ not in V1_BASELINE_TYPES and kind not in {"builtin", "frontend"}:
                errors.append(
                    f"{label}: added node {typ!r} has kind {kind!r}, expected builtin or frontend"
                )
            if kind == "third-party":
                third_party_count += 1
            elif kind == "own":
                own_count += 1

            widget_inputs = [inp for inp in cat.get("inputs", []) if inp.get("widget")]
            wv = n.get("widgets_values", [])
            if isinstance(wv, list) and typ not in {
                "RandomNoise",
                "LoadImage",
                "MarkdownNote",
            }:
                for idx, winp in enumerate(widget_inputs):
                    if idx < len(wv) and not _check_widget_value(wv[idx], winp["type"]):
                        errors.append(
                            f"{label}: node {n['id']} ({typ}) widget {winp['name']} value {wv[idx]!r} does not match {winp['type']}"
                        )

    if expected_counts is not None:
        exp_tp, exp_own = expected_counts
        if third_party_count != exp_tp:
            errors.append(
                f"Expected {exp_tp} third-party instances, found {third_party_count}"
            )
        if own_count != exp_own:
            errors.append(f"Expected {exp_own} own instances, found {own_count}")

    _check_leaks(repo_root, local_profile_path, errors)

    counts = {
        "nodes": total_nodes,
        "links": len(wf.get("links", []))
        + sum(len(sg.get("links", [])) for sg in subgraphs),
        "third_party": third_party_count,
        "own": own_count,
    }
    return errors, counts


def _build_probe_api(
    probe_name: str,
    profile: dict[str, Any],
    catalogue: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if probe_name == "1a":
        api: dict[str, Any] = {
            "1": {
                "class_type": "SolidMask",
                "inputs": {"value": 0.0, "width": 64, "height": 64},
            },
            "2": {
                "class_type": "ResizeImageMaskNode",
                "inputs": {
                    "input": ["1", 0],
                    "resize_type": "scale dimensions",
                    "resize_type.width": 1,
                    "resize_type.height": 1,
                    "resize_type.crop": "disabled",
                    "scale_method": "area",
                },
            },
            "3": {"class_type": "ComfyNotNode", "inputs": {"value": ["2", 0]}},
            "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}},
        }
    elif probe_name == "1b":
        api = {
            "1": {
                "class_type": "SolidMask",
                "inputs": {"value": 0.0, "width": 512, "height": 512},
            },
            "2": {
                "class_type": "SolidMask",
                "inputs": {"value": 1.0, "width": 8, "height": 8},
            },
            "3": {
                "class_type": "MaskComposite",
                "inputs": {
                    "destination": ["1", 0],
                    "source": ["2", 0],
                    "x": 0,
                    "y": 0,
                    "operation": "add",
                },
            },
            "4": {
                "class_type": "ResizeImageMaskNode",
                "inputs": {
                    "input": ["3", 0],
                    "resize_type": "scale dimensions",
                    "resize_type.width": 1,
                    "resize_type.height": 1,
                    "resize_type.crop": "disabled",
                    "scale_method": "area",
                },
            },
            "5": {"class_type": "ComfyNotNode", "inputs": {"value": ["4", 0]}},
            "6": {"class_type": "PreviewAny", "inputs": {"source": ["5", 0]}},
        }
    elif probe_name in {"2a", "2b"}:
        photo = profile.get("photo")
        ckpt = profile.get("detector_checkpoint")
        if not isinstance(photo, str) or not photo:
            raise ValueError("Profile missing required 'photo' for probe.")
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError(
                "Profile missing required 'detector_checkpoint' for probe."
            )
        query = "sunglasses" if probe_name == "2a" else "zebra"
        api = {
            "1": {"class_type": "LoadImage", "inputs": {"image": photo}},
            "2": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": ckpt},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["2", 1], "text": query},
            },
            "4": {
                "class_type": "SAM3_Detect",
                "inputs": {
                    "model": ["2", 0],
                    "image": ["1", 0],
                    "conditioning": ["3", 0],
                    "threshold": 0.5,
                    "refine_iterations": 2,
                    "individual_masks": False,
                },
            },
            "5": {
                "class_type": "PrimitiveBoundingBox",
                "inputs": {"x": 0, "y": 0, "width": 1, "height": 1},
            },
            "6": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": True, "on_false": ["5", 0], "on_true": ["4", 1]},
            },
            "7": {"class_type": "PreviewAny", "inputs": {"source": ["6", 0]}},
            "8": {
                "class_type": "StringContains",
                "inputs": {
                    "string": ["7", 0],
                    "substring": "score",
                    "case_sensitive": True,
                },
            },
            "9": {"class_type": "PreviewAny", "inputs": {"source": ["8", 0]}},
        }
    elif probe_name == "2c":
        api = {
            "1": {
                "class_type": "PrimitiveBoundingBox",
                "inputs": {"x": 0, "y": 0, "width": 1, "height": 1},
            },
            "2": {
                "class_type": "PrimitiveBoundingBox",
                "inputs": {"x": 1, "y": 1, "width": 2, "height": 2},
            },
            "3": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": False, "on_false": ["1", 0], "on_true": ["2", 0]},
            },
            "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}},
            "5": {
                "class_type": "StringContains",
                "inputs": {
                    "string": ["4", 0],
                    "substring": "score",
                    "case_sensitive": True,
                },
            },
            "6": {"class_type": "PreviewAny", "inputs": {"source": ["5", 0]}},
        }
    else:
        raise ValueError(f"Unknown probe name: {probe_name!r}")

    for nid, node in api.items():
        ct = node["class_type"]
        cat = catalogue.get(ct)
        if cat is None or cat.get("kind") != "builtin":
            raise ValueError(
                f"Probe {probe_name} node {nid} class {ct!r} is not builtin in catalogue."
            )
    return api


def _count_api_links(api: dict[str, Any]) -> int:
    return sum(
        1
        for node in api.values()
        for val in node.get("inputs", {}).values()
        if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str)
    )


def _build_test_image_api(
    image_name: str,
    profile: dict[str, Any],
    catalogue: dict[str, dict[str, Any]],
    test_images_path: pathlib.Path = TEST_IMAGES_PATH,
) -> dict[str, Any]:
    test_images = _load_json(test_images_path, "test_images")
    if not isinstance(test_images, dict) or image_name not in test_images:
        raise ValueError(f"Test image entry {image_name!r} not found.")
    entry = test_images[image_name]
    prompt = entry.get("prompt") if isinstance(entry, dict) else None
    if not isinstance(prompt, str) or not prompt:
        raise ValueError(f"Test image {image_name!r} missing prompt.")

    for key in ("unet", "text_encoder", "vae"):
        val = profile.get(key)
        if not isinstance(val, str) or not val:
            raise ValueError(f"Profile missing required {key!r} for --test-image.")

    api: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": profile["unet"], "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": profile["text_encoder"],
                "type": "ideogram4",
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": profile["vae"]},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "5": {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": 1024, "height": 1024, "batch_size": 1},
        },
        "6": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["1", 0], "conditioning": ["4", 0]},
        },
        "7": {
            "class_type": "Ideogram4Scheduler",
            "inputs": {
                "steps": 12,
                "width": 1024,
                "height": 1024,
                "mu": 1.25,
                "std": 2.25,
                "alpha": 0.25,
            },
        },
        "8": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler"},
        },
        "9": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": 0},
        },
        "10": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["9", 0],
                "guider": ["6", 0],
                "sampler": ["8", 0],
                "sigmas": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "11": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["10", 0], "vae": ["3", 0]},
        },
        "12": {
            "class_type": "SaveImage",
            "inputs": {"images": ["11", 0], "filename_prefix": CHECK_FILENAME_PREFIX},
        },
    }

    for nid, node in api.items():
        ct = node["class_type"]
        cat = catalogue.get(ct)
        if cat is None or cat.get("kind") != "builtin":
            raise ValueError(
                f"Test image {image_name} node {nid} class {ct!r} is not builtin in catalogue."
            )
    return api


def _find_api_id(
    api: dict[str, Any],
    *,
    title: str | None = None,
    class_type: str | None = None,
    required: bool = True,
) -> str | None:
    for nid, node in api.items():
        if title is not None and node.get("_meta", {}).get("title") != title:
            continue
        if class_type is not None and node.get("class_type") != class_type:
            continue
        return nid
    if required:
        raise ValueError(
            f"Required node not found in API graph (title={title!r}, class_type={class_type!r})."
        )
    return None


def _prune_planner_only(api: dict[str, Any]) -> dict[str, Any]:
    root_id = _find_api_id(api, title="Planner: raw answer")
    assert root_id is not None
    visited: set[str] = set()
    stack = [root_id]
    while stack:
        nid = stack.pop()
        if nid in visited or nid not in api:
            continue
        visited.add(nid)
        for val in api[nid].get("inputs", {}).values():
            if (
                isinstance(val, list)
                and len(val) == 2
                and isinstance(val[0], str)
                and val[0] not in visited
            ):
                stack.append(val[0])
    return {nid: api[nid] for nid in api if nid in visited}


def _resolve_painted_area_id(
    api: dict[str, Any], edit_area_id: str, zero_id: str
) -> str:
    edit_src = api[edit_area_id].get("inputs", {}).get("source")
    if isinstance(edit_src, list) and len(edit_src) == 2 and edit_src[0] in api:
        anat_area_node = api[edit_src[0]]
        if anat_area_node.get("class_type") == "ComfySwitchNode":
            on_true = anat_area_node.get("inputs", {}).get("on_true")
            if isinstance(on_true, list) and len(on_true) == 2 and on_true[0] in api:
                candidate_id = on_true[0]
                if api[candidate_id].get("class_type") == "ComfySwitchNode":
                    return candidate_id

    lazy_painted = _find_api_id(
        api, title="Painted anatomy mask (lazy)", required=False
    )
    if lazy_painted is not None:
        return lazy_painted

    rs_painted = _find_api_id(
        api, title="Resize painted area to working size", required=False
    )
    if rs_painted is not None:
        for nid, node in api.items():
            if node.get("class_type") == "ComfySwitchNode":
                on_true = node.get("inputs", {}).get("on_true")
                if (
                    isinstance(on_true, list)
                    and len(on_true) == 2
                    and on_true[0] == rs_painted
                ):
                    return nid
    return zero_id


def _add_check_outputs(api: dict[str, Any], measure_count: int = 0) -> None:
    next_num = max((int(k) for k in api), default=0) + 1

    def alloc() -> str:
        nonlocal next_num
        nid = str(next_num)
        next_num += 1
        return nid

    work_id = _find_api_id(api, title="Working size (megapixels)")
    lane_fill_id = _find_api_id(api, title="Lane active: fast fill")
    lama_id = _find_api_id(api, class_type="AILab_LamaRemover")
    stage1_id = _find_api_id(api, title="Photo after small removals")
    final_id = _find_api_id(
        api, title="Result (skips Ideogram when nothing needs a generative edit)"
    )
    zero_id = _find_api_id(api, title="Empty mask")
    edit_area_id = _find_api_id(api, title="Edit + anatomy area")
    assert (
        work_id is not None
        and lane_fill_id is not None
        and lama_id is not None
        and stage1_id is not None
        and final_id is not None
        and zero_id is not None
        and edit_area_id is not None
    )

    lama_area_id = _find_api_id(
        api, title="Fill area minus guard", required=False
    ) or _find_api_id(api, title="Grow small-removal mask (px)")
    assert lama_area_id is not None
    guard_area_id = (
        _find_api_id(api, title="Grow guard mask (px)", required=False) or zero_id
    )
    painted_area_id = _resolve_painted_area_id(api, edit_area_id, zero_id)

    def add_save(title: str, image_id: str) -> None:
        sid = alloc()
        api[sid] = {
            "class_type": "SaveImage",
            "inputs": {
                "images": [image_id, 0],
                "filename_prefix": CHECK_FILENAME_PREFIX,
            },
            "_meta": {"title": title},
        }

    def add_mask_save(title: str, mask_id: str) -> None:
        mi_id = alloc()
        api[mi_id] = {
            "class_type": "MaskToImage",
            "inputs": {"mask": [mask_id, 0]},
        }
        add_save(title, mi_id)

    # 1. CHECK working image
    add_save("CHECK working image", work_id)

    # 2. CHECK fill raw (lazy-switched so LaMa does not run when lane_fill is False)
    fill_raw_sw = alloc()
    api[fill_raw_sw] = {
        "class_type": "ComfySwitchNode",
        "inputs": {
            "switch": [lane_fill_id, 0],
            "on_false": [work_id, 0],
            "on_true": [lama_id, 0],
        },
    }
    add_save("CHECK fill raw", fill_raw_sw)

    # 3. CHECK fill pasted
    add_save("CHECK fill pasted", stage1_id)

    # 4-7. Mask check outputs
    add_mask_save("CHECK fill area", lama_area_id)
    add_mask_save("CHECK guard area", guard_area_id)
    add_mask_save("CHECK edit area", edit_area_id)
    add_mask_save("CHECK painted area", painted_area_id)

    if measure_count > 0:
        sam_id = _find_api_id(api, class_type="CheckpointLoaderSimple")
        assert sam_id is not None
        for idx in range(1, measure_count + 1):
            phrase_id = alloc()
            api[phrase_id] = {
                "class_type": "PrimitiveString",
                "inputs": {"value": ""},
                "_meta": {"title": f"MEASURE phrase {idx}"},
            }
            cond_id = alloc()
            api[cond_id] = {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": [sam_id, 1], "text": [phrase_id, 0]},
            }
            for suffix, img_id in (("before", work_id), ("after", final_id)):
                det_id = alloc()
                api[det_id] = {
                    "class_type": "SAM3_Detect",
                    "inputs": {
                        "model": [sam_id, 0],
                        "image": [img_id, 0],
                        "conditioning": [cond_id, 0],
                        "threshold": 0.5,
                        "refine_iterations": 2,
                        "individual_masks": False,
                    },
                }
                add_mask_save(f"MEASURE {idx} {suffix}", det_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and check Auto Remove-Replace workflow."
    )
    parser.add_argument("--profile", type=pathlib.Path, default=DEFAULT_PROFILE)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--api-out", type=pathlib.Path, default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--graph", type=pathlib.Path, default=DEFAULT_GRAPH)
    parser.add_argument("--probe", type=str, default=None)
    parser.add_argument("--test-image", type=str, default=None)
    parser.add_argument("--planner-only", action="store_true")
    parser.add_argument("--with-check-outputs", action="store_true")
    parser.add_argument("--measure", type=int, default=None)
    args = parser.parse_args(argv)

    if args.test_image is not None:
        if args.test_image not in VALID_TEST_IMAGES:
            print(
                f"Invalid --test-image {args.test_image!r}; expected one of {sorted(VALID_TEST_IMAGES)}.",
                file=sys.stderr,
            )
            return 2
        if args.api_out is None:
            print("--test-image requires --api-out PATH.", file=sys.stderr)
            return 2
        if (
            args.probe is not None
            or args.planner_only
            or args.with_check_outputs
            or args.measure is not None
        ):
            print(
                "--test-image cannot be combined with --probe, --planner-only, --with-check-outputs, or --measure.",
                file=sys.stderr,
            )
            return 2
        try:
            catalogue = _load_catalogue(CATALOGUE_PATH)
            profile = _load_json(args.profile, "profile")
            if not isinstance(profile, dict):
                raise TypeError("Profile must be a JSON object.")
            ti_api = _build_test_image_api(args.test_image, profile, catalogue)
        except (ValueError, TypeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        ti_payload = json.dumps(ti_api, indent=2, ensure_ascii=False) + "\n"
        ti_sha = hashlib.sha256(ti_payload.encode("utf-8")).hexdigest()
        args.api_out.parent.mkdir(parents=True, exist_ok=True)
        args.api_out.write_text(ti_payload, encoding="utf-8")
        print(
            json.dumps(
                {
                    "out": str(args.api_out),
                    "sha256": ti_sha,
                    "nodes": len(ti_api),
                    "links": _count_api_links(ti_api),
                    "third_party": 0,
                    "own": 0,
                }
            )
        )
        return 0

    if args.planner_only:
        if args.api_out is None:
            print("--planner-only requires --api-out PATH.", file=sys.stderr)
            return 2
        if (
            args.probe is not None
            or args.with_check_outputs
            or args.measure is not None
        ):
            print(
                "--planner-only cannot be combined with --probe, --with-check-outputs, or --measure.",
                file=sys.stderr,
            )
            return 2

    if args.measure is not None:
        if not args.with_check_outputs:
            print("--measure requires --with-check-outputs.", file=sys.stderr)
            return 2
        if args.api_out is None:
            print("--measure requires --api-out PATH.", file=sys.stderr)
            return 2
        if not (1 <= args.measure <= 8):
            print("--measure must be between 1 and 8.", file=sys.stderr)
            return 2

    if args.with_check_outputs:
        if args.api_out is None:
            print("--with-check-outputs requires --api-out PATH.", file=sys.stderr)
            return 2
        if args.probe is not None:
            print(
                "--with-check-outputs cannot be combined with --probe.",
                file=sys.stderr,
            )
            return 2

    if args.probe is not None:
        if args.probe not in VALID_PROBES:
            print(
                f"Invalid --probe {args.probe!r}; expected one of {sorted(VALID_PROBES)}.",
                file=sys.stderr,
            )
            return 2
        if args.api_out is None:
            print("--probe requires --api-out PATH.", file=sys.stderr)
            return 2
        try:
            catalogue = _load_catalogue(CATALOGUE_PATH)
            profile = _load_json(args.profile, "profile")
            if not isinstance(profile, dict):
                raise TypeError("Profile must be a JSON object.")
            probe_api = _build_probe_api(args.probe, profile, catalogue)
        except (ValueError, TypeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        probe_payload = json.dumps(probe_api, indent=2, ensure_ascii=False) + "\n"
        probe_sha = hashlib.sha256(probe_payload.encode("utf-8")).hexdigest()
        args.api_out.parent.mkdir(parents=True, exist_ok=True)
        args.api_out.write_text(probe_payload, encoding="utf-8")
        link_count = sum(
            1
            for node in probe_api.values()
            for val in node["inputs"].values()
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str)
        )
        print(
            json.dumps(
                {
                    "out": str(args.api_out),
                    "sha256": probe_sha,
                    "nodes": len(probe_api),
                    "links": link_count,
                    "third_party": 0,
                    "own": 0,
                }
            )
        )
        return 0

    try:
        catalogue = _load_catalogue(CATALOGUE_PATH)
        profile = _load_json(args.profile, "profile")
        if not isinstance(profile, dict):
            raise TypeError("Profile must be a JSON object.")
        graph_mod = _load_graph_module(args.graph)
        builder = GraphBuilder(catalogue, profile)
        if args.graph.resolve() != DEFAULT_GRAPH.resolve() and not hasattr(
            graph_mod, "EXPECTED_COUNTS"
        ):
            builder.expected_counts = None
        _populate_builder(builder, graph_mod, profile)
        wf, api = builder.build()
    except (ValueError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.planner_only:
        try:
            pruned = _prune_planner_only(api)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        planner_payload = json.dumps(pruned, indent=2, ensure_ascii=False) + "\n"
        planner_sha = hashlib.sha256(planner_payload.encode("utf-8")).hexdigest()
        assert args.api_out is not None
        args.api_out.parent.mkdir(parents=True, exist_ok=True)
        args.api_out.write_text(planner_payload, encoding="utf-8")
        tp_count = sum(
            1
            for node in pruned.values()
            if catalogue.get(node["class_type"], {}).get("kind") == "third-party"
        )
        own_count = sum(
            1
            for node in pruned.values()
            if catalogue.get(node["class_type"], {}).get("kind") == "own"
        )
        print(
            json.dumps(
                {
                    "out": str(args.api_out),
                    "sha256": planner_sha,
                    "nodes": len(pruned),
                    "links": _count_api_links(pruned),
                    "third_party": tp_count,
                    "own": own_count,
                }
            )
        )
        return 0

    if args.with_check_outputs:
        try:
            _add_check_outputs(api, args.measure or 0)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    # Verify every root node is in a group
    grouped_keys = {k for _, keys, _ in builder.groups for k in keys}
    ungrouped = [k for k in builder.order if k not in grouped_keys]

    payload = json.dumps(wf, indent=2, ensure_ascii=False) + "\n"
    sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    if args.check:
        errors, counts = run_checks(
            wf,
            catalogue,
            expected_counts=builder.expected_counts,
            repo_root=REPO_ROOT,
            local_profile_path=LOCAL_PROFILE_PATH,
        )
        for k in ungrouped:
            errors.append(f"root: node {k!r} is not in any group")

        comfy_url = os.environ.get("COMFYUI_URL", "").strip()
        if comfy_url:
            try:
                live_info = _fetch_live_object_info(comfy_url)
            except (OSError, ValueError, urllib.error.URLError) as exc:
                print(f"Cannot reach COMFYUI_URL: {exc}", file=sys.stderr)
                return 2
            for sg in wf.get("definitions", {}).get("subgraphs", []):
                pass
            for node in wf.get("nodes", []):
                typ = node.get("type", "")
                cat = catalogue.get(typ)
                if cat and cat.get("kind") != "frontend" and typ not in live_info:
                    errors.append(f"Live /object_info missing node type {typ!r}")

        if errors:
            for err in errors:
                print(err, file=sys.stderr)
            return 1
    else:
        _, counts = run_checks(
            wf,
            catalogue,
            expected_counts=None,
            repo_root=REPO_ROOT,
            local_profile_path=LOCAL_PROFILE_PATH,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
        if args.api_out is not None:
            args.api_out.parent.mkdir(parents=True, exist_ok=True)
            args.api_out.write_text(
                json.dumps(api, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

    summary = {
        "out": str(args.out),
        "sha256": sha256,
        "nodes": counts["nodes"],
        "links": counts["links"],
        "third_party": counts["third_party"],
        "own": counts["own"],
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
