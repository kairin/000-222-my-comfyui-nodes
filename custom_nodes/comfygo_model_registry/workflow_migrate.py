"""Apply one verified native node migration to a copy of a ComfyUI workflow."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any

from custom_nodes.comfygo_model_registry import native_record, workflow_apply

DEFAULT_RECORD_PATH = pathlib.Path("docs/native-migration-record.json")


def _refusal_report(
    class_name: str,
    input_sha256: str,
    output: str | None,
    dry_run: bool,
    reason: str,
) -> dict[str, Any]:
    return {
        "class_name": class_name,
        "input_sha256": input_sha256,
        "output": output or "",
        "replaced": [],
        "skipped": [],
        "links_reconnected": 0,
        "links_removed": [],
        "check": {"ok": False, "errors": [reason]},
        "checkpoint_id": "",
        "dry_run": dry_run,
    }


def _is_under_protected_root(path: pathlib.Path) -> str | None:
    raw = os.environ.get("COMFYGO_PROTECTED_ROOTS", "")
    if not raw.strip():
        return None
    resolved = path.resolve()
    for entry in raw.split(os.pathsep):
        entry = entry.strip()
        if not entry:
            continue
        root = pathlib.Path(entry).resolve()
        if resolved == root or resolved.is_relative_to(root):
            return str(root)
    return None


def _contains_node_id(value: Any, target_id: int) -> bool:
    target_str = str(target_id)
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value == target_id
    if isinstance(value, str):
        return value == target_str
    if isinstance(value, list):
        return any(_contains_node_id(item, target_id) for item in value)
    if isinstance(value, dict):
        return any(
            k == target_str or _contains_node_id(v, target_id) for k, v in value.items()
        )
    return False


def _collect_proxy_widget_refs(
    workflow: dict[str, Any],
) -> tuple[dict[str, set[int]], set[int]]:
    """Return (by_subgraph_def_id -> node_ids, root_node_ids) from proxyWidgets."""
    by_def: dict[str, set[int]] = {}
    root_refs: set[int] = set()
    sub_ids = {
        sg.get("id")
        for sg in (workflow.get("definitions") or {}).get("subgraphs") or []
        if isinstance(sg, dict) and sg.get("id")
    }

    def _scan_nodes(nodes: list[dict[str, Any]], in_root: bool) -> None:
        for n in nodes:
            if not isinstance(n, dict):
                continue
            props = n.get("properties")
            if not isinstance(props, dict) or "proxyWidgets" not in props:
                continue
            pw = props["proxyWidgets"]
            if not isinstance(pw, list):
                continue
            ntype = n.get("type")
            ids_found: set[int] = set()
            for item in pw:
                if isinstance(item, list) and item:
                    first = item[0]
                    if isinstance(first, int) and not isinstance(first, bool):
                        ids_found.add(first)
                    elif isinstance(first, str) and first.lstrip("-").isdigit():
                        ids_found.add(int(first))
            if ntype in sub_ids:
                by_def.setdefault(ntype, set()).update(ids_found)
            if in_root:
                root_refs.update(ids_found)

    _scan_nodes(workflow.get("nodes") or [], in_root=True)
    for sg in (workflow.get("definitions") or {}).get("subgraphs") or []:
        if isinstance(sg, dict):
            _scan_nodes(sg.get("nodes") or [], in_root=False)
    return by_def, root_refs


def _collect_reroute_links(graph: dict[str, Any]) -> set[int]:
    links: set[int] = set()
    for rr in graph.get("reroutes") or []:
        if isinstance(rr, dict):
            for lid in rr.get("linkIds") or []:
                if isinstance(lid, int) and not isinstance(lid, bool):
                    links.add(lid)
    return links


def _link_tuple(link: Any, is_root: bool) -> tuple[int, int, int, int, int, str]:
    if is_root:
        return (
            int(link[0]),
            int(link[1]),
            int(link[2]),
            int(link[3]),
            int(link[4]),
            str(link[5]),
        )
    return (
        int(link["id"]),
        int(link["origin_id"]),
        int(link["origin_slot"]),
        int(link["target_id"]),
        int(link["target_slot"]),
        str(link.get("type", "*")),
    )


def _make_link(
    lid: int,
    origin_id: int,
    origin_slot: int,
    target_id: int,
    target_slot: int,
    link_type: str,
    is_root: bool,
) -> Any:
    if is_root:
        return [lid, origin_id, origin_slot, target_id, target_slot, link_type]
    return {
        "id": lid,
        "origin_id": origin_id,
        "origin_slot": origin_slot,
        "target_id": target_id,
        "target_slot": target_slot,
        "type": link_type,
    }


def _node_link_ids(node: dict[str, Any]) -> set[int]:
    lids: set[int] = set()
    for inp in node.get("inputs") or []:
        if isinstance(inp, dict):
            lid = inp.get("link")
            if isinstance(lid, int) and not isinstance(lid, bool):
                lids.add(lid)
    for out in node.get("outputs") or []:
        if isinstance(out, dict):
            for lid in out.get("links") or []:
                if isinstance(lid, int) and not isinstance(lid, bool):
                    lids.add(lid)
    return lids


def _remove_link_from_origin(
    graph: dict[str, Any],
    nodes_by_id: dict[int, dict[str, Any]],
    origin_id: int,
    origin_slot: int,
    lid: int,
    is_root: bool,
) -> None:
    if not is_root and origin_id == -10:
        inputs = graph.get("inputs") or []
        if 0 <= origin_slot < len(inputs):
            link_ids = inputs[origin_slot].get("linkIds")
            if isinstance(link_ids, list):
                inputs[origin_slot]["linkIds"] = [x for x in link_ids if x != lid]
        return
    origin_node = nodes_by_id.get(origin_id)
    if origin_node is None:
        return
    outputs = origin_node.get("outputs") or []
    if 0 <= origin_slot < len(outputs):
        links = outputs[origin_slot].get("links")
        if isinstance(links, list):
            outputs[origin_slot]["links"] = [x for x in links if x != lid]


def _add_link_to_origin(
    graph: dict[str, Any],
    nodes_by_id: dict[int, dict[str, Any]],
    origin_id: int,
    origin_slot: int,
    lid: int,
    is_root: bool,
) -> None:
    if not is_root and origin_id == -10:
        inputs = graph.get("inputs") or []
        if 0 <= origin_slot < len(inputs):
            link_ids = inputs[origin_slot].setdefault("linkIds", [])
            if lid not in link_ids:
                link_ids.append(lid)
        return
    origin_node = nodes_by_id.get(origin_id)
    if origin_node is None:
        return
    outputs = origin_node.get("outputs") or []
    if 0 <= origin_slot < len(outputs):
        links = outputs[origin_slot].get("links")
        if links is None:
            outputs[origin_slot]["links"] = [lid]
        elif lid not in links:
            links.append(lid)


def _check_id_ref_skip(
    node: dict[str, Any],
    graph: dict[str, Any],
    graph_label: str,
    is_root: bool,
    workflow: dict[str, Any],
    proxy_by_def: dict[str, set[int]],
    proxy_root: set[int],
    reroute_links: set[int],
) -> str | None:
    nid = node["id"]
    for other in graph.get("nodes") or []:
        if not isinstance(other, dict) or other.get("id") == nid:
            continue
        props = other.get("properties")
        if isinstance(props, dict):
            for pkey, pval in props.items():
                if pkey == "proxyWidgets":
                    continue
                if _contains_node_id(pval, nid):
                    return f"referenced in another node's properties ({pkey})"

    if is_root and nid in proxy_root:
        return "referenced in proxyWidgets"
    if not is_root and nid in proxy_by_def.get(graph_label, set()):
        return "referenced in proxyWidgets"

    if not is_root:
        for w in graph.get("widgets") or []:
            if isinstance(w, dict) and w.get("nodeId") == nid:
                return "referenced in subgraph definition widgets"

    if is_root:
        seed_widgets = workflow.get("seed_widgets")
        if isinstance(seed_widgets, dict) and str(nid) in seed_widgets:
            return "referenced in seed_widgets"
        if isinstance(seed_widgets, list) and _contains_node_id(seed_widgets, nid):
            return "referenced in seed_widgets"

    extra = workflow.get("extra") or {}
    if isinstance(extra, dict):
        ue_links = extra.get("ue_links")
        if ue_links and _contains_node_id(ue_links, nid):
            return "referenced in extra.ue_links"
        links_added_by_ue = extra.get("links_added_by_ue")
        if isinstance(links_added_by_ue, list) and links_added_by_ue:
            ue_link_set = {
                x
                for x in links_added_by_ue
                if isinstance(x, int) and not isinstance(x, bool)
            }
            if _node_link_ids(node) & ue_link_set:
                return "link referenced in extra.links_added_by_ue"

    if _node_link_ids(node) & reroute_links:
        return "connected via reroute link"
    return None


def _input_slot_index(
    created_by_key: dict[str, dict[str, Any]], lkey: str, inp_name: str
) -> int:
    for s_idx, inp_obj in enumerate(created_by_key[lkey].get("inputs") or []):
        if inp_obj.get("name") == inp_name:
            return s_idx
    raise ValueError(f"Missing input {inp_name!r} on {lkey!r}")


def _migrate_single_graph(
    graph: dict[str, Any],
    graph_label: str,
    is_root: bool,
    workflow: dict[str, Any],
    replace_class: str,
    entry: dict[str, Any],
    templates: dict[str, Any],
    proxy_by_def: dict[str, set[int]],
    proxy_root: set[int],
    replaced_report: list[dict[str, Any]],
    skipped_report: list[dict[str, Any]],
    links_removed_report: list[dict[str, Any]],
    inserted_classes: set[str],
) -> int:
    nodes: list[dict[str, Any]] = graph.get("nodes") or []
    raw_links: list[Any] = graph.get("links") or []
    reroute_links = _collect_reroute_links(graph)

    links_by_id: dict[int, tuple[int, int, int, int, int, str]] = {}
    for lk in raw_links:
        lt = _link_tuple(lk, is_root)
        links_by_id[lt[0]] = lt

    nodes_by_id: dict[int, dict[str, Any]] = {
        n["id"]: n for n in nodes if isinstance(n, dict) and "id" in n
    }

    if is_root:
        next_node_id = int(graph.get("last_node_id", 0))
        next_link_id = int(graph.get("last_link_id", 0))
    else:
        state = graph.setdefault("state", {})
        next_node_id = int(state.get("lastNodeId", 0))
        next_link_id = int(state.get("lastLinkId", 0))

    def alloc_node_id() -> int:
        nonlocal next_node_id
        next_node_id += 1
        return next_node_id

    def alloc_link_id() -> int:
        nonlocal next_link_id
        next_link_id += 1
        return next_link_id

    layout = entry["layout"]
    layout_nodes: list[dict[str, Any]] = layout.get("nodes") or []
    layout_node_by_key = {ln["key"]: ln for ln in layout_nodes}
    layout_inputs: dict[str, Any] = layout.get("inputs") or {}
    unused_inputs = set(layout.get("unused_inputs") or [])
    layout_outputs: dict[str, str] = layout.get("outputs") or {}
    layout_widgets: dict[str, str] = layout.get("widgets") or {}
    dropped_widgets: dict[str, Any] = layout.get("dropped_widgets") or {}
    bypass_policy = layout.get("bypass", "skip")

    replaced_tpl = templates.get(replace_class) or {}
    replaced_tpl_node = replaced_tpl.get("node") or {}
    replaced_widget_names: list[str] = list(replaced_tpl.get("widget_names") or [])
    replaced_tpl_outputs = replaced_tpl_node.get("outputs") or []
    tpl_out_name_to_idx = {
        o.get("name"): str(i)
        for i, o in enumerate(replaced_tpl_outputs)
        if isinstance(o, dict) and o.get("name")
    }

    links_reconnected = 0
    new_nodes_list: list[dict[str, Any]] = []
    created_ids: set[int] = set()

    for node in nodes:
        if not isinstance(node, dict) or node.get("type") != replace_class:
            new_nodes_list.append(node)
            continue

        old_id = int(node["id"])
        id_ref_reason = _check_id_ref_skip(
            node,
            graph,
            graph_label,
            is_root,
            workflow,
            proxy_by_def,
            proxy_root,
            reroute_links,
        )
        if id_ref_reason is not None:
            skipped_report.append(
                {"graph": graph_label, "node_id": old_id, "reason": id_ref_reason}
            )
            new_nodes_list.append(node)
            continue

        mode = node.get("mode", 0)
        if mode not in (0, 2, 4):
            skipped_report.append(
                {
                    "graph": graph_label,
                    "node_id": old_id,
                    "reason": f"unsupported mode {mode}",
                }
            )
            new_nodes_list.append(node)
            continue
        if mode == 4:
            if bypass_policy == "skip":
                skipped_report.append(
                    {
                        "graph": graph_label,
                        "node_id": old_id,
                        "reason": "bypassed node (layout bypass=skip)",
                    }
                )
                new_nodes_list.append(node)
                continue
            if bypass_policy != "keep_mode" or len(layout_nodes) != 1:
                skipped_report.append(
                    {
                        "graph": graph_label,
                        "node_id": old_id,
                        "reason": "bypassed node cannot be migrated",
                    }
                )
                new_nodes_list.append(node)
                continue

        # Validate inputs & outputs of the saved node.
        saved_inputs = node.get("inputs") or []
        saved_outputs = node.get("outputs") or []
        skip_reason: str | None = None

        input_links_to_rewire: list[tuple[str, int, Any]] = []
        unused_links_to_remove: list[tuple[str, int]] = []

        for inp_obj in saved_inputs:
            if not isinstance(inp_obj, dict):
                continue
            inp_name = inp_obj.get("name")
            lid = inp_obj.get("link")
            if inp_name in dropped_widgets:
                if lid is not None:
                    skip_reason = f"linked dropped widget {inp_name!r}"
                    break
            elif inp_name in layout_widgets:
                if lid is not None:
                    tgt_ref = layout_widgets[inp_name]
                    tgt_key, tgt_inp = tgt_ref.split(".", 1)
                    tgt_cls = layout_node_by_key[tgt_key]["class_type"]
                    tgt_tpl_inputs = (templates.get(tgt_cls) or {}).get("node", {}).get(
                        "inputs"
                    ) or []
                    if not any(ti.get("name") == tgt_inp for ti in tgt_tpl_inputs):
                        skip_reason = (
                            f"linked mapped widget {inp_name!r} lacks target socket"
                        )
                        break
                    input_links_to_rewire.append((inp_name, int(lid), tgt_ref))
            elif inp_name in unused_inputs:
                if lid is not None:
                    if mode == 4:
                        skip_reason = "bypassed node forwards unused input"
                        break
                    unused_links_to_remove.append((inp_name, int(lid)))
            elif inp_name in layout_inputs:
                if lid is not None:
                    input_links_to_rewire.append(
                        (inp_name, int(lid), layout_inputs[inp_name])
                    )
            else:
                skip_reason = f"unmapped input {inp_name!r}"
                break

        if skip_reason is not None:
            skipped_report.append(
                {"graph": graph_label, "node_id": old_id, "reason": skip_reason}
            )
            new_nodes_list.append(node)
            continue

        output_slot_map: list[tuple[str, list[int]]] = []
        for out_idx, out_obj in enumerate(saved_outputs):
            if not isinstance(out_obj, dict):
                continue
            out_name = out_obj.get("name")
            out_key = (
                tpl_out_name_to_idx[out_name]
                if out_name in tpl_out_name_to_idx
                else str(out_idx)
            )
            if out_key not in layout_outputs:
                skip_reason = f"unmapped output {out_name!r}"
                break
            out_links = [
                int(x)
                for x in (out_obj.get("links") or [])
                if isinstance(x, int) and not isinstance(x, bool)
            ]
            output_slot_map.append((layout_outputs[out_key], out_links))

        if skip_reason is not None:
            skipped_report.append(
                {"graph": graph_label, "node_id": old_id, "reason": skip_reason}
            )
            new_nodes_list.append(node)
            continue

        # Validate & extract widget values (widgets_values_named wins over positional).
        if "widgets_values_named" in node and isinstance(
            node["widgets_values_named"], dict
        ):
            w_named = dict(node["widgets_values_named"])
            for k, v in w_named.items():
                if k not in layout_widgets and k not in dropped_widgets:
                    skip_reason = f"unknown widget {k!r}"
                    break
                if (
                    k in dropped_widgets
                    and dropped_widgets[k] is not None
                    and v != dropped_widgets[k]
                ):
                    skip_reason = f"dropped widget {k!r} value mismatch"
                    break
        else:
            w_vals = node.get("widgets_values")
            if not isinstance(w_vals, list) or len(w_vals) != len(
                replaced_widget_names
            ):
                skip_reason = "widgets_values is not a list or length mismatch"
                w_named = {}
            else:
                w_named = dict(zip(replaced_widget_names, w_vals, strict=True))
                for k, v in w_named.items():
                    if (
                        k in dropped_widgets
                        and dropped_widgets[k] is not None
                        and v != dropped_widgets[k]
                    ):
                        skip_reason = f"dropped widget {k!r} value mismatch"
                        break

        if skip_reason is not None:
            skipped_report.append(
                {"graph": graph_label, "node_id": old_id, "reason": skip_reason}
            )
            new_nodes_list.append(node)
            continue

        # All checks passed: build replacement layout nodes.
        old_pos = node.get("pos") or [0, 0]
        old_order = node.get("order", 0)
        created_by_key: dict[str, dict[str, Any]] = {}

        for idx, ln in enumerate(layout_nodes):
            lkey = ln["key"]
            cls = ln["class_type"]
            inserted_classes.add(cls)
            tpl = templates.get(cls) or {}
            tpl_node = copy.deepcopy(tpl.get("node") or {})
            tpl_widget_names: list[str] = list(tpl.get("widget_names") or [])

            new_nid = alloc_node_id()
            tpl_node["id"] = new_nid
            tpl_node["type"] = cls
            tpl_node["pos"] = [old_pos[0] + idx * 40, old_pos[1] + idx * 20]
            tpl_node.setdefault("size", node.get("size") or [200, 100])
            tpl_node.setdefault("flags", {})
            tpl_node["order"] = old_order
            tpl_node["mode"] = 2 if mode == 2 else (4 if mode == 4 else 0)
            tpl_node.setdefault("properties", {})

            new_named = dict(tpl_node.get("widgets_values_named") or {})
            for vk, vv in (ln.get("values") or {}).items():
                new_named[vk] = vv
            for w_src, w_dst in layout_widgets.items():
                dst_key, dst_inp = w_dst.split(".", 1)
                if dst_key == lkey and w_src in w_named:
                    new_named[dst_inp] = w_named[w_src]
            if tpl_widget_names or new_named:
                tpl_node["widgets_values_named"] = new_named
                tpl_node["widgets_values"] = [
                    new_named.get(wn) for wn in tpl_widget_names
                ]
            else:
                tpl_node["widgets_values"] = []

            created_by_key[lkey] = tpl_node
            nodes_by_id[new_nid] = tpl_node
            created_ids.add(new_nid)
            new_nodes_list.append(tpl_node)

        nodes_by_id.pop(old_id, None)

        # Remove connected unused_inputs links.
        for inp_name, lid in unused_links_to_remove:
            lt = links_by_id.pop(lid, None)
            if lt is not None:
                _remove_link_from_origin(graph, nodes_by_id, lt[1], lt[2], lid, is_root)
            links_removed_report.append(
                {
                    "graph": graph_label,
                    "link_id": lid,
                    "node_id": old_id,
                    "input": inp_name,
                }
            )

        # Rewire incoming links (single target or fan-out list).
        for _inp_name, orig_lid, target_spec in input_links_to_rewire:
            lt = links_by_id.get(orig_lid)
            if lt is None:
                continue
            _, origin_id, origin_slot, _, _, orig_type = lt
            targets = (
                [target_spec] if isinstance(target_spec, str) else list(target_spec)
            )
            for t_idx, tgt_ref in enumerate(targets):
                t_key, t_inp = tgt_ref.split(".", 1)
                t_node = created_by_key[t_key]
                t_slot = _input_slot_index(created_by_key, t_key, t_inp)
                t_type = orig_type
                if t_type == "*":
                    t_type = str(t_node["inputs"][t_slot].get("type") or "*")
                if t_idx == 0:
                    links_by_id[orig_lid] = (
                        orig_lid,
                        origin_id,
                        origin_slot,
                        t_node["id"],
                        t_slot,
                        t_type,
                    )
                    t_node["inputs"][t_slot]["link"] = orig_lid
                    links_reconnected += 1
                else:
                    extra_lid = alloc_link_id()
                    links_by_id[extra_lid] = (
                        extra_lid,
                        origin_id,
                        origin_slot,
                        t_node["id"],
                        t_slot,
                        t_type,
                    )
                    t_node["inputs"][t_slot]["link"] = extra_lid
                    _add_link_to_origin(
                        graph, nodes_by_id, origin_id, origin_slot, extra_lid, is_root
                    )
                    links_reconnected += 1

        # Wire internal layout links.
        for llink in layout.get("links") or []:
            f_key, f_slot_str = llink["from"].split(".", 1)
            t_key, t_inp = llink["to"].split(".", 1)
            f_node = created_by_key[f_key]
            t_node = created_by_key[t_key]
            f_slot = int(f_slot_str)
            t_slot = _input_slot_index(created_by_key, t_key, t_inp)
            l_type = str(f_node["outputs"][f_slot].get("type") or "*")
            if l_type == "*":
                l_type = str(t_node["inputs"][t_slot].get("type") or "*")
            new_lid = alloc_link_id()
            links_by_id[new_lid] = (
                new_lid,
                f_node["id"],
                f_slot,
                t_node["id"],
                t_slot,
                l_type,
            )
            f_outs = f_node["outputs"][f_slot].get("links")
            if f_outs is None:
                f_node["outputs"][f_slot]["links"] = [new_lid]
            else:
                f_outs.append(new_lid)
            t_node["inputs"][t_slot]["link"] = new_lid
            links_reconnected += 1

        # Rewire outgoing links.
        for nat_ref, out_lids in output_slot_map:
            nat_key, nat_slot_str = nat_ref.split(".", 1)
            nat_node = created_by_key[nat_key]
            nat_slot = int(nat_slot_str)
            for lid in out_lids:
                lt = links_by_id.get(lid)
                if lt is None:
                    continue
                _, _, _, tgt_id, tgt_slot, l_type = lt
                links_by_id[lid] = (
                    lid,
                    nat_node["id"],
                    nat_slot,
                    tgt_id,
                    tgt_slot,
                    l_type,
                )
                nat_outs = nat_node["outputs"][nat_slot].get("links")
                if nat_outs is None:
                    nat_node["outputs"][nat_slot]["links"] = [lid]
                elif lid not in nat_outs:
                    nat_outs.append(lid)
                links_reconnected += 1

        replaced_report.append({"graph": graph_label, "node_id": old_id})

    graph["nodes"] = new_nodes_list
    graph["links"] = [
        _make_link(*links_by_id[lid], is_root=is_root) for lid in sorted(links_by_id)
    ]
    if is_root:
        graph["last_node_id"] = next_node_id
        graph["last_link_id"] = next_link_id
    else:
        graph["state"]["lastNodeId"] = next_node_id
        graph["state"]["lastLinkId"] = next_link_id

    return links_reconnected, created_ids


def _check_graph_structure(
    graph: dict[str, Any],
    graph_label: str,
    is_root: bool,
    replace_class: str,
    skipped_ids: set[int],
    created_ids: set[int],
) -> list[str]:
    errors: list[str] = []
    nodes = graph.get("nodes") or []
    links = graph.get("links") or []

    node_ids: dict[int, dict[str, Any]] = {}
    for n in nodes:
        nid = n.get("id")
        if nid in node_ids:
            errors.append(f"{graph_label}: duplicate node id {nid}")
        else:
            node_ids[nid] = n
        if n.get("type") == replace_class and nid not in skipped_ids:
            errors.append(
                f"{graph_label}: unskipped node {nid} of type {replace_class} remains"
            )
        w_vals = n.get("widgets_values")
        w_named = n.get("widgets_values_named")
        if (
            nid in created_ids
            and isinstance(w_vals, list)
            and isinstance(w_named, dict)
            and w_named
            and (len(w_vals) != len(w_named) or list(w_named.values()) != w_vals)
        ):
            errors.append(
                f"{graph_label}: node {nid} widgets_values/widgets_values_named mismatch"
            )

    link_map: dict[int, tuple[int, int, int, int, int, str]] = {}
    for lk in links:
        lt = _link_tuple(lk, is_root)
        lid, oid, oslot, tid, tslot, _ = lt
        if lid in link_map:
            errors.append(f"{graph_label}: duplicate link id {lid}")
        link_map[lid] = lt

        if not is_root and oid == -10:
            if not (0 <= oslot < len(graph.get("inputs") or [])):
                errors.append(f"{graph_label}: link {lid} invalid -10 slot {oslot}")
        elif oid not in node_ids:
            errors.append(f"{graph_label}: link {lid} missing origin node {oid}")
        elif not (0 <= oslot < len(node_ids[oid].get("outputs") or [])):
            errors.append(f"{graph_label}: link {lid} invalid origin slot {oslot}")

        if not is_root and tid == -20:
            if not (0 <= tslot < len(graph.get("outputs") or [])):
                errors.append(f"{graph_label}: link {lid} invalid -20 slot {tslot}")
        elif tid not in node_ids:
            errors.append(f"{graph_label}: link {lid} missing target node {tid}")
        elif not (0 <= tslot < len(node_ids[tid].get("inputs") or [])):
            errors.append(f"{graph_label}: link {lid} invalid target slot {tslot}")

    for nid, n in node_ids.items():
        if nid not in created_ids:
            continue
        for s_idx, inp in enumerate(n.get("inputs") or []):
            lid = inp.get("link")
            if lid is not None:
                lt = link_map.get(lid)
                if lt is None or lt[3] != nid or lt[4] != s_idx:
                    errors.append(
                        f"{graph_label}: node {nid} input[{s_idx}] link {lid} out of sync"
                    )
        for s_idx, out in enumerate(n.get("outputs") or []):
            for lid in out.get("links") or []:
                lt = link_map.get(lid)
                if lt is None or lt[1] != nid or lt[2] != s_idx:
                    errors.append(
                        f"{graph_label}: node {nid} output[{s_idx}] link {lid} out of sync"
                    )

    if not is_root:
        for s_idx, b_in in enumerate(graph.get("inputs") or []):
            for lid in b_in.get("linkIds") or []:
                lt = link_map.get(lid)
                if lt is None or lt[1] != -10 or lt[2] != s_idx:
                    errors.append(
                        f"{graph_label}: boundary input[{s_idx}] linkId {lid} out of sync"
                    )
        for s_idx, b_out in enumerate(graph.get("outputs") or []):
            for lid in b_out.get("linkIds") or []:
                lt = link_map.get(lid)
                if lt is None or lt[3] != -20 or lt[4] != s_idx:
                    errors.append(
                        f"{graph_label}: boundary output[{s_idx}] linkId {lid} out of sync"
                    )

    return errors


def _check_against_object_info(
    inserted_classes: set[str], object_info: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    for cls in sorted(inserted_classes):
        if cls not in object_info or not isinstance(object_info[cls], dict):
            errors.append(f"Class {cls!r} missing from /object_info")
    return errors


def _write_json_atomic(path: pathlib.Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def migrate_workflow_file(
    workflow_path: pathlib.Path | str,
    replace_class: str,
    *,
    output_path: pathlib.Path | str | None = None,
    host: str | None = None,
    dry_run: bool = False,
    record_path: pathlib.Path | str | None = None,
    checkpoint_base: pathlib.Path | str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Apply one verified replacement to a copy of a saved editor workflow."""
    wf_path = pathlib.Path(workflow_path)
    if output_path is not None:
        out_path = pathlib.Path(output_path)
    elif wf_path.name.endswith(".json"):
        out_path = wf_path.with_name(wf_path.name[:-5] + ".migrated.json")
    else:
        out_path = wf_path.with_name(wf_path.name + ".migrated.json")

    wf_bytes = wf_path.read_bytes()
    input_sha256 = hashlib.sha256(wf_bytes).hexdigest()

    if wf_path.resolve() == out_path.resolve():
        return 2, _refusal_report(
            replace_class,
            input_sha256,
            str(out_path),
            dry_run,
            "output path must not equal input path",
        )

    for label, p in (("input", wf_path), ("output", out_path)):
        prot = _is_under_protected_root(p)
        if prot is not None:
            return 2, _refusal_report(
                replace_class,
                input_sha256,
                str(out_path),
                dry_run,
                f"{label} path is under protected root {prot}",
            )

    rec_path = pathlib.Path(record_path) if record_path else DEFAULT_RECORD_PATH
    try:
        record = native_record.load_record(rec_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return 2, _refusal_report(
            replace_class,
            input_sha256,
            str(out_path),
            dry_run,
            f"failed to load record: {exc}",
        )

    entry = native_record.find_entry(record, replace_class)
    if entry is None:
        return 2, _refusal_report(
            replace_class,
            input_sha256,
            str(out_path),
            dry_run,
            f"entry not found for {replace_class!r}",
        )
    if entry.get("status") != "verified":
        return 2, _refusal_report(
            replace_class,
            input_sha256,
            str(out_path),
            dry_run,
            f"entry {replace_class!r} status is {entry.get('status')!r}, not 'verified'",
        )
    if entry.get("blocked_by"):
        return 2, _refusal_report(
            replace_class,
            input_sha256,
            str(out_path),
            dry_run,
            f"entry {replace_class!r} is blocked_by {entry.get('blocked_by')}",
        )
    if entry.get("replacement_type") != "builtin_layout" or not isinstance(
        entry.get("layout"), dict
    ):
        return 2, _refusal_report(
            replace_class,
            input_sha256,
            str(out_path),
            dry_run,
            f"entry {replace_class!r} has no builtin_layout",
        )

    original_workflow = json.loads(wf_bytes.decode("utf-8"))
    working = json.loads(wf_bytes.decode("utf-8"))
    templates = record.get("editor_templates") or {}
    proxy_by_def, proxy_root = _collect_proxy_widget_refs(working)

    replaced_report: list[dict[str, Any]] = []
    skipped_report: list[dict[str, Any]] = []
    links_removed_report: list[dict[str, Any]] = []
    inserted_classes: set[str] = set()

    created_by_graph: dict[str, set[int]] = {}
    total_reconnected, created_root = _migrate_single_graph(
        working,
        "root",
        True,
        working,
        replace_class,
        entry,
        templates,
        proxy_by_def,
        proxy_root,
        replaced_report,
        skipped_report,
        links_removed_report,
        inserted_classes,
    )
    created_by_graph["root"] = created_root

    for sg in (working.get("definitions") or {}).get("subgraphs") or []:
        if isinstance(sg, dict) and sg.get("id"):
            sg_id = str(sg["id"])
            reconn, created_sg = _migrate_single_graph(
                sg,
                sg_id,
                False,
                working,
                replace_class,
                entry,
                templates,
                proxy_by_def,
                proxy_root,
                replaced_report,
                skipped_report,
                links_removed_report,
                inserted_classes,
            )
            total_reconnected += reconn
            created_by_graph[sg_id] = created_sg

    skipped_by_graph: dict[str, set[int]] = {}
    for item in skipped_report:
        skipped_by_graph.setdefault(item["graph"], set()).add(item["node_id"])

    check_errors = _check_graph_structure(
        working,
        "root",
        True,
        replace_class,
        skipped_by_graph.get("root", set()),
        created_by_graph.get("root", set()),
    )
    for sg in (working.get("definitions") or {}).get("subgraphs") or []:
        if isinstance(sg, dict) and sg.get("id"):
            sg_id = str(sg["id"])
            check_errors.extend(
                _check_graph_structure(
                    sg,
                    sg_id,
                    False,
                    replace_class,
                    skipped_by_graph.get(sg_id, set()),
                    created_by_graph.get(sg_id, set()),
                )
            )

    if host:
        try:
            object_info = native_record.fetch_object_info(host)
            check_errors.extend(
                _check_against_object_info(inserted_classes, object_info)
            )
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            check_errors.append(f"GET /object_info check failed: {exc}")

    check_ok = len(check_errors) == 0
    checkpoint_id = ""
    if not dry_run:
        ckpt_base = pathlib.Path(checkpoint_base) if checkpoint_base else None
        checkpoint_id = workflow_apply.save_checkpoint(
            original_workflow,
            source_path=str(wf_path),
            label="pre_migrate",
            base_dir=ckpt_base,
        )
        _write_json_atomic(out_path, working)

    report: dict[str, Any] = {
        "class_name": replace_class,
        "input_sha256": input_sha256,
        "output": "" if dry_run else str(out_path),
        "replaced": replaced_report,
        "skipped": skipped_report,
        "links_reconnected": total_reconnected,
        "links_removed": links_removed_report,
        "check": {"ok": check_ok, "errors": check_errors},
        "checkpoint_id": checkpoint_id,
        "dry_run": dry_run,
    }
    return (0 if check_ok else 1), report
