"""Native ComfyUI node migration record: load, validate, render, and compare."""

from __future__ import annotations

import json
import os
import pathlib
import re
import tempfile
from typing import Any

from custom_nodes.comfygo_model_registry.workflow_diagnose import (
    ComfyHttpClient,
    UrllibComfyClient,
)

DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
DECISION_ID_RE = re.compile(r"^(OD|OPEN)-[0-9]+$")
OPEN_ID_RE = re.compile(r"^OPEN-[0-9]+$")
NODE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
NODE_OUTPUT_RE = re.compile(r"^[a-z][a-z0-9_]*\.[0-9]+$")
NODE_INPUT_RE = re.compile(r"^([a-z][a-z0-9_]*)\.(.+)$")
DIGITS_RE = re.compile(r"^[0-9]+$")
BACKTICK_RE = re.compile(r"`([^`]+)`")

OWN_VERDICTS = {"native_node", "native_subgraph", "simplify", "retain"}
THIRD_PARTY_VERDICTS = {
    "core_only",
    "core_partial",
    "needs_own_node",
    "not_assessed",
}
REPLACEMENT_TYPES = {"builtin_layout", "own_node", "none"}
STATUSES = {
    "candidate",
    "verified",
    "failed",
    "not_run",
    "own_node_needed",
    "retain",
    "out_of_scope",
}
REASON_REQUIRED_STATUSES = {
    "failed",
    "not_run",
    "own_node_needed",
    "retain",
    "out_of_scope",
}
BUILTIN_FLAGS = {"none", "experimental", "deprecated"}
BEHAVIOUR_KEPT = {"yes", "no", "not_applicable"}
BYPASS_MODES = {"keep_mode", "skip"}

THIRD_PARTY_VERDICT_LABELS = {
    "core_only": "CORE-ONLY",
    "core_partial": "CORE-PARTIAL",
    "needs_own_node": "NEEDS-OWN-NODE",
    "not_assessed": "NOT ASSESSED",
}

THIRD_PARTY_STATUS_LABELS = {
    "candidate": "not tested",
    "own_node_needed": "not tested",
    "verified": "verified",
    "failed": "failed",
    "not_run": "not run",
    "retain": "retain",
    "out_of_scope": "out of scope",
}


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _err(entry: str, field: str, message: str) -> dict[str, str]:
    return {"entry": entry, "field": field, "message": message}


def load_record(path: pathlib.Path | str) -> dict[str, Any]:
    """Load and parse a native migration record JSON file."""
    record_path = pathlib.Path(path)
    raw = record_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Migration record root must be a JSON object.")  # noqa: TRY004
    return data


def save_record(record: dict[str, Any], path: pathlib.Path | str) -> None:
    """Atomically write the migration record as formatted UTF-8 JSON."""
    dest = pathlib.Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent)
    )
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def find_entry(record: dict[str, Any], class_name: str) -> dict[str, Any] | None:
    """Return the Replacement entry matching class_name exactly, or None."""
    entries = record.get("entries")
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if isinstance(entry, dict) and entry.get("class_name") == class_name:
            return entry
    return None


def _check_version_obj(obj: Any, field: str, errors: list[dict[str, str]]) -> None:
    if not isinstance(obj, dict):
        errors.append(_err("record", field, f"{field} must be an object."))
        return
    extra = set(obj.keys()) - {"comfyui", "frontend"}
    if extra:
        errors.append(
            _err("record", field, f"Unexpected keys in {field}: {sorted(extra)}")
        )
    for key in ("comfyui", "frontend"):
        if not _is_non_empty_str(obj.get(key)):
            errors.append(
                _err("record", f"{field}.{key}", f"{field}.{key} must be non-empty.")
            )


def _check_editor_templates(
    templates: Any, errors: list[dict[str, str]]
) -> dict[str, dict[str, Any]]:
    valid: dict[str, dict[str, Any]] = {}
    if not isinstance(templates, dict):
        errors.append(
            _err("record", "editor_templates", "editor_templates must be an object.")
        )
        return valid

    allowed_tpl_keys = {"class_type", "node", "widget_names"}
    for key, tpl in templates.items():
        ctx = f"editor_templates.{key}"
        if not _is_non_empty_str(key):
            errors.append(
                _err("record", "editor_templates", "Template key must be non-empty.")
            )
            continue
        if not isinstance(tpl, dict):
            errors.append(_err(ctx, "editor_templates", "Template must be an object."))
            continue
        extra = set(tpl.keys()) - allowed_tpl_keys
        if extra:
            errors.append(
                _err(ctx, "editor_templates", f"Unexpected keys: {sorted(extra)}")
            )
        cls = tpl.get("class_type")
        if not _is_non_empty_str(cls) or cls != key:
            errors.append(
                _err(
                    ctx,
                    "class_type",
                    f"class_type must equal template key {key!r}.",
                )
            )
        node = tpl.get("node")
        if not isinstance(node, dict):
            errors.append(_err(ctx, "node", "node must be an object."))
        else:
            for forbidden in ("id", "pos", "order"):
                if forbidden in node:
                    errors.append(
                        _err(
                            ctx,
                            f"node.{forbidden}",
                            f"node must not contain '{forbidden}'.",
                        )
                    )
            inputs = node.get("inputs")
            if not isinstance(inputs, list):
                errors.append(_err(ctx, "node.inputs", "node.inputs must be a list."))
            else:
                for idx, inp in enumerate(inputs):
                    if not isinstance(inp, dict):
                        errors.append(
                            _err(ctx, f"node.inputs[{idx}]", "input must be an object.")
                        )
                        continue
                    if not _is_non_empty_str(inp.get("name")):
                        errors.append(
                            _err(
                                ctx,
                                f"node.inputs[{idx}].name",
                                "input name must be non-empty.",
                            )
                        )
                    if not isinstance(inp.get("type"), str):
                        errors.append(
                            _err(
                                ctx,
                                f"node.inputs[{idx}].type",
                                "input type must be a string.",
                            )
                        )
                    if "link" in inp and inp["link"] is not None:
                        errors.append(
                            _err(
                                ctx,
                                f"node.inputs[{idx}].link",
                                "template input link must be null.",
                            )
                        )
                    if "widget" in inp and not isinstance(inp["widget"], dict):
                        errors.append(
                            _err(
                                ctx,
                                f"node.inputs[{idx}].widget",
                                "input widget must be an object.",
                            )
                        )

            outputs = node.get("outputs")
            if not isinstance(outputs, list):
                errors.append(_err(ctx, "node.outputs", "node.outputs must be a list."))
            else:
                for idx, out in enumerate(outputs):
                    if not isinstance(out, dict):
                        errors.append(
                            _err(
                                ctx,
                                f"node.outputs[{idx}]",
                                "output must be an object.",
                            )
                        )
                        continue
                    if not _is_non_empty_str(out.get("name")):
                        errors.append(
                            _err(
                                ctx,
                                f"node.outputs[{idx}].name",
                                "output name must be non-empty.",
                            )
                        )
                    if not isinstance(out.get("type"), str):
                        errors.append(
                            _err(
                                ctx,
                                f"node.outputs[{idx}].type",
                                "output type must be a string.",
                            )
                        )
                    if "links" in out and out["links"] is not None:
                        errors.append(
                            _err(
                                ctx,
                                f"node.outputs[{idx}].links",
                                "template output links must be null.",
                            )
                        )

            if "widgets_values" in node and not isinstance(
                node["widgets_values"], list
            ):
                errors.append(
                    _err(ctx, "node.widgets_values", "widgets_values must be a list.")
                )
            if "widgets_values_named" in node and not isinstance(
                node["widgets_values_named"], dict
            ):
                errors.append(
                    _err(
                        ctx,
                        "node.widgets_values_named",
                        "widgets_values_named must be an object.",
                    )
                )

        widget_names = tpl.get("widget_names")
        if not isinstance(widget_names, list) or not all(
            _is_non_empty_str(w) for w in widget_names
        ):
            errors.append(
                _err(
                    ctx,
                    "widget_names",
                    "widget_names must be a list of non-empty strings.",
                )
            )
        elif isinstance(node, dict):
            if (
                "widgets_values" in node
                and isinstance(node["widgets_values"], list)
                and len(widget_names) != len(node["widgets_values"])
            ):
                errors.append(
                    _err(
                        ctx,
                        "widget_names",
                        "widget_names length must match node.widgets_values.",
                    )
                )
            if "widgets_values_named" in node and isinstance(
                node["widgets_values_named"], dict
            ):
                named_keys = set(node["widgets_values_named"].keys())
                if len(named_keys) != len(widget_names) or named_keys != set(
                    widget_names
                ):
                    errors.append(
                        _err(
                            ctx,
                            "widget_names",
                            "widget_names must match keys of node.widgets_values_named.",
                        )
                    )

        valid[key] = tpl
    return valid


def _check_decisions(
    decisions: Any, errors: list[dict[str, str]]
) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    if not isinstance(decisions, list):
        errors.append(_err("record", "decisions", "decisions must be a list."))
        return by_id

    allowed_keys = {"id", "state", "text", "rule_until_decided", "decided_on", "answer"}
    for idx, dec in enumerate(decisions):
        if not isinstance(dec, dict):
            errors.append(_err(f"decisions[{idx}]", "decisions", "must be an object."))
            continue
        dec_id = dec.get("id")
        ctx = dec_id if _is_non_empty_str(dec_id) else f"decisions[{idx}]"
        extra = set(dec.keys()) - allowed_keys
        if extra:
            errors.append(_err(ctx, "decisions", f"Unexpected keys: {sorted(extra)}"))
        if not _is_non_empty_str(dec_id) or not DECISION_ID_RE.match(dec_id):
            errors.append(_err(ctx, "id", "id must match ^(OD|OPEN)-[0-9]+$."))
        elif dec_id in by_id:
            errors.append(_err(ctx, "id", f"Duplicate decision id {dec_id!r}."))
        else:
            by_id[dec_id] = dec

        state = dec.get("state")
        if state not in {"in_force", "open", "decided"}:
            errors.append(_err(ctx, "state", "Invalid decision state."))
        if not _is_non_empty_str(dec.get("text")):
            errors.append(_err(ctx, "text", "Decision text must be non-empty."))
        if state == "open" and not _is_non_empty_str(dec.get("rule_until_decided")):
            errors.append(
                _err(
                    ctx,
                    "rule_until_decided",
                    "rule_until_decided is required when state is open.",
                )
            )
        if state == "decided":
            decided_on = dec.get("decided_on")
            if not _is_non_empty_str(decided_on) or not DATE_RE.match(decided_on):
                errors.append(_err(ctx, "decided_on", "decided_on must be YYYY-MM-DD."))
            if not _is_non_empty_str(dec.get("answer")):
                errors.append(
                    _err(ctx, "answer", "answer is required when state is decided.")
                )
    return by_id


def _check_behaviours(behaviours: Any, ctx: str, errors: list[dict[str, str]]) -> None:
    if not isinstance(behaviours, dict):
        errors.append(_err(ctx, "behaviours", "behaviours must be an object."))
        return
    required = {"bypass", "mute", "missing_input", "browser_script"}
    if set(behaviours.keys()) != required:
        errors.append(
            _err(
                ctx,
                "behaviours",
                f"behaviours must have exact keys {sorted(required)}.",
            )
        )
        return
    for key in sorted(required):
        note_obj = behaviours[key]
        if not isinstance(note_obj, dict):
            errors.append(
                _err(ctx, f"behaviours.{key}", "BehaviourNote must be an object.")
            )
            continue
        extra = set(note_obj.keys()) - {"kept", "note"}
        if extra:
            errors.append(
                _err(
                    ctx,
                    f"behaviours.{key}",
                    f"Unexpected keys: {sorted(extra)}",
                )
            )
        kept = note_obj.get("kept")
        if kept not in BEHAVIOUR_KEPT:
            errors.append(_err(ctx, f"behaviours.{key}.kept", "Invalid kept value."))
        if kept == "no" and not _is_non_empty_str(note_obj.get("note")):
            errors.append(
                _err(
                    ctx,
                    f"behaviours.{key}.note",
                    "note is required when kept is 'no'.",
                )
            )


def _check_layout(
    layout: Any,
    ctx: str,
    class_name: str,
    builtin_names: set[str],
    templates: dict[str, dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    if not isinstance(layout, dict):
        errors.append(_err(ctx, "layout", "layout must be an object."))
        return
    required_keys = {
        "nodes",
        "links",
        "inputs",
        "unused_inputs",
        "outputs",
        "widgets",
        "dropped_widgets",
        "bypass",
    }
    missing = required_keys - set(layout.keys())
    extra = set(layout.keys()) - required_keys
    if missing:
        errors.append(_err(ctx, "layout", f"Missing layout keys: {sorted(missing)}"))
    if extra:
        errors.append(_err(ctx, "layout", f"Unexpected layout keys: {sorted(extra)}"))

    nodes = layout.get("nodes")
    node_map: dict[str, dict[str, Any]] = {}
    if not isinstance(nodes, list) or len(nodes) == 0:
        errors.append(
            _err(ctx, "layout.nodes", "layout.nodes must be a non-empty list.")
        )
    else:
        for idx, lnode in enumerate(nodes):
            nctx = f"layout.nodes[{idx}]"
            if not isinstance(lnode, dict):
                errors.append(_err(ctx, nctx, "LayoutNode must be an object."))
                continue
            if "template" in lnode:
                errors.append(
                    _err(
                        ctx,
                        f"{nctx}.template",
                        "LayoutNode.template is forbidden (R1).",
                    )
                )
            extra_n = set(lnode.keys()) - {"key", "class_type", "values"}
            if extra_n:
                errors.append(
                    _err(
                        ctx,
                        nctx,
                        f"Unexpected LayoutNode keys: {sorted(extra_n)}",
                    )
                )
            nkey = lnode.get("key")
            if not _is_non_empty_str(nkey) or not NODE_KEY_RE.match(nkey):
                errors.append(
                    _err(
                        ctx,
                        f"{nctx}.key",
                        "LayoutNode key must match ^[a-z][a-z0-9_]*$.",
                    )
                )
            elif nkey in node_map:
                errors.append(_err(ctx, f"{nctx}.key", f"Duplicate node key {nkey!r}."))
            else:
                node_map[nkey] = lnode

            ncls = lnode.get("class_type")
            if not _is_non_empty_str(ncls):
                errors.append(
                    _err(ctx, f"{nctx}.class_type", "class_type must be non-empty.")
                )
            elif ncls not in builtin_names:
                errors.append(
                    _err(
                        ctx,
                        f"{nctx}.class_type",
                        f"{ncls!r} must appear in builtin_nodes.",
                    )
                )
            vals = lnode.get("values")
            if not isinstance(vals, dict):
                errors.append(_err(ctx, f"{nctx}.values", "values must be an object."))
            elif ncls in templates:
                tpl_node = templates[ncls].get("node", {})
                valid_in = {
                    i.get("name")
                    for i in tpl_node.get("inputs", [])
                    if isinstance(i, dict)
                }
                for vname in vals:
                    if vname not in valid_in:
                        errors.append(
                            _err(
                                ctx,
                                f"{nctx}.values.{vname}",
                                f"Input {vname!r} not in fresh template for {ncls!r}.",
                            )
                        )

    def _check_node_input_ref(ref: Any, field: str) -> None:
        if not isinstance(ref, str):
            errors.append(_err(ctx, field, "Target reference must be a string."))
            return
        m = NODE_INPUT_RE.match(ref)
        if not m:
            errors.append(
                _err(
                    ctx, field, f"Invalid target reference {ref!r}; expected key.input."
                )
            )
            return
        tkey, tinput = m.group(1), m.group(2)
        if tkey not in node_map:
            errors.append(_err(ctx, field, f"Unknown layout node key {tkey!r}."))
            return
        tcls = node_map[tkey].get("class_type")
        if tcls in templates:
            tpl_node = templates[tcls].get("node", {})
            valid_in = {
                i.get("name") for i in tpl_node.get("inputs", []) if isinstance(i, dict)
            }
            if tinput not in valid_in:
                errors.append(
                    _err(
                        ctx,
                        field,
                        f"Input {tinput!r} not in fresh template for {tcls!r}.",
                    )
                )

    def _check_node_output_ref(ref: Any, field: str) -> None:
        if not isinstance(ref, str) or not NODE_OUTPUT_RE.match(ref):
            errors.append(
                _err(
                    ctx, field, f"Invalid output reference {ref!r}; expected key.index."
                )
            )
            return
        okey, oidx_str = ref.split(".", 1)
        if okey not in node_map:
            errors.append(_err(ctx, field, f"Unknown layout node key {okey!r}."))
            return
        ocls = node_map[okey].get("class_type")
        if ocls in templates:
            tpl_outs = templates[ocls].get("node", {}).get("outputs", [])
            if int(oidx_str) >= len(tpl_outs):
                errors.append(
                    _err(
                        ctx,
                        field,
                        f"Output index {oidx_str} out of range for {ocls!r}.",
                    )
                )

    links = layout.get("links")
    if not isinstance(links, list):
        errors.append(_err(ctx, "layout.links", "layout.links must be a list."))
    else:
        for idx, link in enumerate(links):
            if not isinstance(link, dict) or set(link.keys()) != {"from", "to"}:
                errors.append(
                    _err(
                        ctx,
                        f"layout.links[{idx}]",
                        "LayoutLink must have exact keys 'from' and 'to'.",
                    )
                )
                continue
            _check_node_output_ref(link["from"], f"layout.links[{idx}].from")
            _check_node_input_ref(link["to"], f"layout.links[{idx}].to")

    inputs = layout.get("inputs")
    if not isinstance(inputs, dict):
        errors.append(_err(ctx, "layout.inputs", "layout.inputs must be an object."))
    else:
        for in_name, target in inputs.items():
            if isinstance(target, str):
                _check_node_input_ref(target, f"layout.inputs.{in_name}")
            elif isinstance(target, list):
                if len(target) == 0:
                    errors.append(
                        _err(
                            ctx,
                            f"layout.inputs.{in_name}",
                            "Fan-out list must not be empty.",
                        )
                    )
                elif len({t for t in target if isinstance(t, str)}) != len(target):
                    errors.append(
                        _err(
                            ctx,
                            f"layout.inputs.{in_name}",
                            "Fan-out targets must be unique.",
                        )
                    )
                for item in target:
                    _check_node_input_ref(item, f"layout.inputs.{in_name}")
            else:
                errors.append(
                    _err(
                        ctx,
                        f"layout.inputs.{in_name}",
                        "Input mapping must be string or non-empty list of strings.",
                    )
                )

    unused_inputs = layout.get("unused_inputs")
    if not isinstance(unused_inputs, list) or not all(
        _is_non_empty_str(u) for u in unused_inputs
    ):
        errors.append(
            _err(
                ctx,
                "layout.unused_inputs",
                "unused_inputs must be a list of non-empty strings.",
            )
        )
    elif len(set(unused_inputs)) != len(unused_inputs):
        errors.append(
            _err(
                ctx,
                "layout.unused_inputs",
                "unused_inputs must not contain duplicates.",
            )
        )

    outputs = layout.get("outputs")
    if not isinstance(outputs, dict):
        errors.append(_err(ctx, "layout.outputs", "layout.outputs must be an object."))
    else:
        for out_key, out_ref in outputs.items():
            if not isinstance(out_key, str) or not DIGITS_RE.match(out_key):
                errors.append(
                    _err(
                        ctx,
                        f"layout.outputs.{out_key}",
                        "Output key must be a digit string.",
                    )
                )
            _check_node_output_ref(out_ref, f"layout.outputs.{out_key}")

    widgets = layout.get("widgets")
    if not isinstance(widgets, dict):
        errors.append(_err(ctx, "layout.widgets", "layout.widgets must be an object."))
    else:
        for wname, wref in widgets.items():
            _check_node_input_ref(wref, f"layout.widgets.{wname}")

    dropped_widgets = layout.get("dropped_widgets")
    if not isinstance(dropped_widgets, dict):
        errors.append(
            _err(
                ctx,
                "layout.dropped_widgets",
                "dropped_widgets must be an object.",
            )
        )

    bypass = layout.get("bypass")
    if bypass not in BYPASS_MODES:
        errors.append(
            _err(ctx, "layout.bypass", "bypass must be 'keep_mode' or 'skip'.")
        )
    elif bypass == "keep_mode" and isinstance(nodes, list) and len(nodes) != 1:
        errors.append(
            _err(
                ctx,
                "layout.bypass",
                "keep_mode is valid only when layout has exactly one node.",
            )
        )

    # Coverage rules against replaced class template when present.
    if class_name in templates:
        src_tpl = templates[class_name]
        src_node = src_tpl.get("node", {})
        non_widget_inputs = {
            inp.get("name")
            for inp in src_node.get("inputs", [])
            if isinstance(inp, dict) and inp.get("widget") is None
        }
        if isinstance(inputs, dict) and isinstance(unused_inputs, list):
            in_keys = set(inputs.keys())
            unused_set = set(unused_inputs)
            overlap = in_keys & unused_set
            if overlap:
                errors.append(
                    _err(
                        ctx,
                        "layout.unused_inputs",
                        f"Inputs in both inputs and unused_inputs: {sorted(overlap)}",
                    )
                )
            missing_in = non_widget_inputs - (in_keys | unused_set)
            if missing_in:
                errors.append(
                    _err(
                        ctx,
                        "layout.inputs",
                        f"Uncovered non-widget template inputs: {sorted(missing_in)}",
                    )
                )

        tpl_widget_names = set(src_tpl.get("widget_names", []))
        if isinstance(widgets, dict) and isinstance(dropped_widgets, dict):
            w_keys = set(widgets.keys())
            d_keys = set(dropped_widgets.keys())
            w_overlap = w_keys & d_keys
            if w_overlap:
                errors.append(
                    _err(
                        ctx,
                        "layout.dropped_widgets",
                        f"Widgets in both widgets and dropped_widgets: {sorted(w_overlap)}",
                    )
                )
            missing_w = tpl_widget_names - (w_keys | d_keys)
            if missing_w:
                errors.append(
                    _err(
                        ctx,
                        "layout.widgets",
                        f"Uncovered template widgets: {sorted(missing_w)}",
                    )
                )

        if isinstance(outputs, dict):
            n_src_outs = len(src_node.get("outputs", []))
            for out_key in outputs:
                if DIGITS_RE.match(out_key) and int(out_key) >= n_src_outs:
                    errors.append(
                        _err(
                            ctx,
                            f"layout.outputs.{out_key}",
                            f"Output index {out_key} not in replaced class template.",
                        )
                    )


def check_record(record: Any) -> list[dict[str, str]]:
    """Validate the entire record dict against data-model.md and return errors."""
    errors: list[dict[str, str]] = []
    if not isinstance(record, dict):
        return [_err("record", "record", "Record root must be a JSON object.")]

    required_top = {
        "schema_version",
        "reference_versions",
        "editor_reference",
        "editor_templates",
        "decisions",
        "entries",
    }
    for req in sorted(required_top - set(record.keys())):
        errors.append(_err("record", req, f"Missing required field '{req}'."))
    extra_top = set(record.keys()) - required_top
    if extra_top:
        errors.append(
            _err("record", "record", f"Unexpected top-level keys: {sorted(extra_top)}")
        )

    sv = record.get("schema_version")
    if not _is_int(sv) or sv != 1:
        errors.append(_err("record", "schema_version", "schema_version must be 1."))

    if "reference_versions" in record:
        _check_version_obj(record["reference_versions"], "reference_versions", errors)
    if "editor_reference" in record:
        _check_version_obj(record["editor_reference"], "editor_reference", errors)

    templates = (
        _check_editor_templates(record["editor_templates"], errors)
        if "editor_templates" in record
        else {}
    )
    decisions_by_id = (
        _check_decisions(record["decisions"], errors) if "decisions" in record else {}
    )

    entries = record.get("entries")
    if not isinstance(entries, list):
        errors.append(_err("record", "entries", "entries must be a list."))
        return errors

    seen_classes: set[str] = set()
    allowed_entry_keys = {
        "class_name",
        "kind",
        "pack",
        "map_verdict",
        "workflows",
        "instances",
        "replacement_type",
        "layout",
        "own_node",
        "builtin_nodes",
        "behaviours",
        "tests",
        "status",
        "blocked_by",
        "reason",
        "licence_note",
        "map_option",
        "map_check",
        "map_note",
        "updated",
    }
    required_entry_keys = {
        "class_name",
        "kind",
        "pack",
        "map_verdict",
        "workflows",
        "instances",
        "replacement_type",
        "builtin_nodes",
        "tests",
        "status",
        "blocked_by",
        "updated",
    }

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(_err(f"entries[{idx}]", "entries", "Entry must be object."))
            continue
        cls_name = entry.get("class_name")
        ctx = cls_name if _is_non_empty_str(cls_name) else f"entries[{idx}]"

        for req in sorted(required_entry_keys - set(entry.keys())):
            errors.append(_err(ctx, req, f"Missing required field '{req}'."))
        extra_e = set(entry.keys()) - allowed_entry_keys
        if extra_e:
            errors.append(
                _err(ctx, "entry", f"Unexpected entry keys: {sorted(extra_e)}")
            )

        if not _is_non_empty_str(cls_name):
            errors.append(_err(ctx, "class_name", "class_name must be non-empty."))
        elif cls_name in seen_classes:
            errors.append(
                _err(ctx, "class_name", f"Duplicate class_name {cls_name!r}.")
            )
        else:
            seen_classes.add(cls_name)

        kind = entry.get("kind")
        verdict = entry.get("map_verdict")
        if kind == "own":
            if verdict not in OWN_VERDICTS:
                errors.append(
                    _err(ctx, "map_verdict", f"Invalid own map_verdict {verdict!r}.")
                )
        elif kind == "third_party":
            if verdict not in THIRD_PARTY_VERDICTS:
                errors.append(
                    _err(
                        ctx,
                        "map_verdict",
                        f"Invalid third_party map_verdict {verdict!r}.",
                    )
                )
        else:
            errors.append(_err(ctx, "kind", "kind must be 'own' or 'third_party'."))

        if not _is_non_empty_str(entry.get("pack")):
            errors.append(_err(ctx, "pack", "pack must be non-empty."))

        wf = entry.get("workflows")
        inst = entry.get("instances")
        if wf is not None and (not _is_int(wf) or wf < 0):
            errors.append(_err(ctx, "workflows", "workflows must be null or >= 0."))
        if inst is not None and (not _is_int(inst) or inst < 0):
            errors.append(_err(ctx, "instances", "instances must be null or >= 0."))
        if _is_int(wf) and _is_int(inst) and inst < wf:
            errors.append(
                _err(ctx, "instances", "instances must not be less than workflows.")
            )

        rtype = entry.get("replacement_type")
        if rtype not in REPLACEMENT_TYPES:
            errors.append(_err(ctx, "replacement_type", "Invalid replacement_type."))

        status = entry.get("status")
        if status not in STATUSES:
            errors.append(_err(ctx, "status", "Invalid status."))

        for opt_str in ("map_option", "map_check", "map_note"):
            if opt_str in entry and not isinstance(entry[opt_str], str):
                errors.append(_err(ctx, opt_str, f"{opt_str} must be a string."))

        updated = entry.get("updated")
        if not _is_non_empty_str(updated) or not DATE_RE.match(updated):
            errors.append(_err(ctx, "updated", "updated must be YYYY-MM-DD."))

        if status in REASON_REQUIRED_STATUSES and not _is_non_empty_str(
            entry.get("reason")
        ):
            errors.append(
                _err(ctx, "reason", f"reason is required when status is {status!r}.")
            )
        if rtype == "own_node" and not _is_non_empty_str(entry.get("licence_note")):
            errors.append(
                _err(
                    ctx,
                    "licence_note",
                    "licence_note is required when replacement_type is 'own_node'.",
                )
            )

        if (
            status == "verified"
            and rtype == "own_node"
            and not _is_non_empty_str(entry.get("own_node"))
        ):
            errors.append(
                _err(
                    ctx,
                    "own_node",
                    "own_node is required when verified with own_node.",
                )
            )

        blocked_by = entry.get("blocked_by")
        if not isinstance(blocked_by, list):
            errors.append(_err(ctx, "blocked_by", "blocked_by must be a list."))
        else:
            for bid in blocked_by:
                if not _is_non_empty_str(bid) or not OPEN_ID_RE.match(bid):
                    errors.append(
                        _err(ctx, "blocked_by", f"Invalid blocker id {bid!r}.")
                    )
                elif bid not in decisions_by_id:
                    errors.append(
                        _err(ctx, "blocked_by", f"Unknown decision id {bid!r}.")
                    )
                elif decisions_by_id[bid].get("state") != "open":
                    errors.append(
                        _err(
                            ctx,
                            "blocked_by",
                            f"Blocker {bid!r} must have state 'open'.",
                        )
                    )

        builtin_nodes = entry.get("builtin_nodes")
        builtin_names: set[str] = set()
        if not isinstance(builtin_nodes, list):
            errors.append(_err(ctx, "builtin_nodes", "builtin_nodes must be a list."))
        else:
            for bidx, bnode in enumerate(builtin_nodes):
                if not isinstance(bnode, dict) or set(bnode.keys()) != {
                    "name",
                    "flag",
                    "inputs",
                }:
                    errors.append(
                        _err(
                            ctx,
                            f"builtin_nodes[{bidx}]",
                            "BuiltinNode must have exact keys name, flag, inputs.",
                        )
                    )
                    continue
                bname = bnode.get("name")
                if not _is_non_empty_str(bname):
                    errors.append(
                        _err(
                            ctx,
                            f"builtin_nodes[{bidx}].name",
                            "name must be non-empty.",
                        )
                    )
                elif bname in builtin_names:
                    errors.append(
                        _err(
                            ctx,
                            f"builtin_nodes[{bidx}].name",
                            f"Duplicate builtin_node {bname!r}.",
                        )
                    )
                else:
                    builtin_names.add(bname)
                if bnode.get("flag") not in BUILTIN_FLAGS:
                    errors.append(
                        _err(ctx, f"builtin_nodes[{bidx}].flag", "Invalid flag.")
                    )
                binp = bnode.get("inputs")
                if not isinstance(binp, list) or not all(
                    isinstance(i, str) for i in binp
                ):
                    errors.append(
                        _err(
                            ctx,
                            f"builtin_nodes[{bidx}].inputs",
                            "inputs must be a list of strings.",
                        )
                    )
                elif status == "verified" and len(binp) == 0:
                    errors.append(
                        _err(
                            ctx,
                            f"builtin_nodes[{bidx}].inputs",
                            "BuiltinNode.inputs must not be empty when status is verified.",
                        )
                    )

        if "behaviours" in entry:
            _check_behaviours(entry["behaviours"], ctx, errors)
        elif status == "verified":
            errors.append(
                _err(
                    ctx, "behaviours", "behaviours is required when status is verified."
                )
            )

        tests = entry.get("tests")
        if not isinstance(tests, list):
            errors.append(_err(ctx, "tests", "tests must be a list."))
        else:
            if status in {"verified", "failed"} and len(tests) == 0:
                errors.append(
                    _err(
                        ctx,
                        "tests",
                        f"tests must not be empty when status is {status!r}.",
                    )
                )
            for tidx, tr in enumerate(tests):
                tctx = f"tests[{tidx}]"
                if not isinstance(tr, dict):
                    errors.append(_err(ctx, tctx, "TestResult must be an object."))
                    continue
                req_t = {
                    "name",
                    "target",
                    "cases_total",
                    "cases_passed",
                    "comfyui",
                    "frontend",
                    "date",
                }
                for req_k in sorted(req_t - set(tr.keys())):
                    errors.append(
                        _err(ctx, f"{tctx}.{req_k}", f"Missing field '{req_k}'.")
                    )
                extra_t = set(tr.keys()) - (req_t | {"notes"})
                if extra_t:
                    errors.append(
                        _err(
                            ctx, tctx, f"Unexpected TestResult keys: {sorted(extra_t)}"
                        )
                    )
                if not _is_non_empty_str(tr.get("name")):
                    errors.append(_err(ctx, f"{tctx}.name", "name must be non-empty."))
                if tr.get("target") not in {"test_installation", "owner_run"}:
                    errors.append(_err(ctx, f"{tctx}.target", "Invalid target."))
                ct = tr.get("cases_total")
                cp = tr.get("cases_passed")
                if not _is_int(ct) or ct < 1:
                    errors.append(
                        _err(ctx, f"{tctx}.cases_total", "cases_total must be >= 1.")
                    )
                if not _is_int(cp) or cp < 0 or (_is_int(ct) and cp > ct):
                    errors.append(
                        _err(
                            ctx,
                            f"{tctx}.cases_passed",
                            "cases_passed must be between 0 and cases_total.",
                        )
                    )
                elif status == "verified" and cp != ct:
                    errors.append(
                        _err(
                            ctx,
                            f"{tctx}.cases_passed",
                            "verified status requires cases_passed == cases_total.",
                        )
                    )
                for ver_k in ("comfyui", "frontend"):
                    if not _is_non_empty_str(tr.get(ver_k)):
                        errors.append(
                            _err(ctx, f"{tctx}.{ver_k}", f"{ver_k} must be non-empty.")
                        )
                tdate = tr.get("date")
                if not _is_non_empty_str(tdate) or not DATE_RE.match(tdate):
                    errors.append(_err(ctx, f"{tctx}.date", "date must be YYYY-MM-DD."))
                if "notes" in tr and not isinstance(tr["notes"], str):
                    errors.append(_err(ctx, f"{tctx}.notes", "notes must be a string."))

        if "layout" in entry:
            _check_layout(
                entry["layout"],
                ctx,
                cls_name if isinstance(cls_name, str) else "",
                builtin_names,
                templates,
                errors,
            )
            if (
                status == "verified"
                and rtype == "builtin_layout"
                and isinstance(cls_name, str)
            ):
                if cls_name not in templates:
                    errors.append(
                        _err(
                            ctx,
                            "editor_templates",
                            f"Verified builtin_layout requires editor_templates[{cls_name!r}].",
                        )
                    )
                lnodes = entry["layout"].get("nodes", [])
                if isinstance(lnodes, list):
                    for lnode in lnodes:
                        if isinstance(lnode, dict):
                            lcls = lnode.get("class_type")
                            if isinstance(lcls, str) and lcls not in templates:
                                errors.append(
                                    _err(
                                        ctx,
                                        "editor_templates",
                                        f"Verified builtin_layout requires editor_templates[{lcls!r}].",
                                    )
                                )
        elif status == "verified" and rtype == "builtin_layout":
            errors.append(
                _err(
                    ctx,
                    "layout",
                    "layout is required when status is verified and replacement_type is builtin_layout.",
                )
            )

    return errors


def _escape_pipes(text: str) -> str:
    return text.replace("|", "\\|")


def _replace_marker_block(
    doc_text: str, marker: str, content: str, doc_name: str
) -> str:
    begin = f"<!-- native-record:begin {marker} -->"
    end = f"<!-- native-record:end {marker} -->"
    pattern = re.compile(
        re.escape(begin) + r"\n.*?\n" + re.escape(end),
        re.DOTALL,
    )
    if begin not in doc_text or end not in doc_text or not pattern.search(doc_text):
        raise ValueError(f"Missing marker '{marker}' in {doc_name}.")
    replacement = f"{begin}\n\n{content}\n\n{end}"
    return pattern.sub(lambda _m: replacement, doc_text, count=1)


def _extract_marker_block(doc_text: str, marker: str, doc_name: str) -> str:
    begin = f"<!-- native-record:begin {marker} -->"
    end = f"<!-- native-record:end {marker} -->"
    pattern = re.compile(
        re.escape(begin) + r"\n(.*?)\n" + re.escape(end),
        re.DOTALL,
    )
    match = pattern.search(doc_text)
    if not match:
        raise ValueError(f"Missing marker '{marker}' in {doc_name}.")
    return match.group(1)


def _render_own_table(entries: list[dict[str, Any]], verdict: str, title: str) -> str:
    rows = [e for e in entries if e["kind"] == "own" and e["map_verdict"] == verdict]
    lines = [
        f"### {title} ({len(rows)})",
        "",
        "| Current node | Native option | Behavior to preserve |",
        "|---|---|---|",
    ]
    for entry in rows:
        cls = _escape_pipes(entry["class_name"])
        option = entry.get("map_option") or "-"
        note = entry.get("map_note") or entry.get("reason") or "-"
        lines.append(f"| `{cls}` | {option} | {note} |")
    return "\n".join(lines)


def _render_third_party_summary(tp_entries: list[dict[str, Any]]) -> str:
    packs = len({e["pack"] for e in tp_entries})
    c_only = sum(1 for e in tp_entries if e["map_verdict"] == "core_only")
    c_part = sum(1 for e in tp_entries if e["map_verdict"] == "core_partial")
    c_own = sum(1 for e in tp_entries if e["map_verdict"] == "needs_own_node")
    c_na = sum(1 for e in tp_entries if e["map_verdict"] == "not_assessed")
    return (
        f"Across {len(tp_entries)} third-party node types in {packs} packages: "
        f"{c_only} core-only, {c_part} core-partial, "
        f"{c_own} need a node of your own, {c_na} not assessed."
    )


def _render_third_party_table(tp_entries: list[dict[str, Any]]) -> str:
    lines = [
        "| Node type | Package | Workflows | Instances | Verdict | Type check | Built-in nodes named | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for entry in tp_entries:
        cls = _escape_pipes(entry["class_name"])
        pack = entry["pack"]
        wf = "-" if entry["workflows"] is None else str(entry["workflows"])
        inst = "-" if entry["instances"] is None else str(entry["instances"])
        verdict = THIRD_PARTY_VERDICT_LABELS[entry["map_verdict"]]
        tcheck = entry.get("map_check") or "-"
        if entry.get("map_option"):
            bnodes = entry["map_option"]
        elif entry["builtin_nodes"]:
            bnodes = ", ".join(f"`{b['name']}`" for b in entry["builtin_nodes"])
        else:
            bnodes = "-"
        status = THIRD_PARTY_STATUS_LABELS[entry["status"]]
        lines.append(
            f"| `{cls}` | {pack} | {wf} | {inst} | {verdict} | {tcheck} | {bnodes} | {status} |"
        )
    return "\n".join(lines)


def _render_status_summary(entries: list[dict[str, Any]]) -> str:
    counts: dict[str, int] = {}
    for entry in entries:
        st = entry["status"]
        counts[st] = counts.get(st, 0) + 1
    lines = [
        "| Status | Count |",
        "|---|---|",
    ]
    for st in sorted(counts):
        lines.append(f"| `{st}` | {counts[st]} |")
    return "\n".join(lines)


def render_documents(
    record: dict[str, Any],
    repo_root: pathlib.Path | str,
    check: bool = False,
) -> list[pathlib.Path]:
    """Render record-derived tables into markdown docs between markers."""
    errors = check_record(record)
    if errors:
        raise ValueError(f"Record has {len(errors)} validation error(s): {errors[0]}")

    root = pathlib.Path(repo_root)
    entries: list[dict[str, Any]] = record["entries"]
    own_entries = [e for e in entries if e["kind"] == "own"]
    tp_entries = [e for e in entries if e["kind"] == "third_party"]
    known_classes = {e["class_name"] for e in entries}

    updates: list[tuple[pathlib.Path, str, str]] = []

    metadata_path = root / "docs" / "native-metadata.md"
    if not metadata_path.is_file():
        raise ValueError(f"Missing document: {metadata_path}")
    meta_orig = metadata_path.read_text(encoding="utf-8")
    meta_new = _replace_marker_block(
        meta_orig,
        "own-total",
        f"## Decisions for {len(own_entries)} node types",
        "docs/native-metadata.md",
    )
    for marker, verdict, title in (
        ("own-native-node", "native_node", "Native node"),
        ("own-native-subgraph", "native_subgraph", "Native subgraph"),
        ("own-simplify", "simplify", "Simplify"),
        ("own-retain", "retain", "Retain"),
    ):
        meta_new = _replace_marker_block(
            meta_new,
            marker,
            _render_own_table(entries, verdict, title),
            "docs/native-metadata.md",
        )
    updates.append((metadata_path, meta_orig, meta_new))

    survey_path = root / "docs" / "native-node-survey.md"
    if not survey_path.is_file():
        raise ValueError(f"Missing document: {survey_path}")
    survey_orig = survey_path.read_text(encoding="utf-8")
    gate_block = _extract_marker_block(
        survey_orig, "check-provider-gate", "docs/native-node-survey.md"
    )
    for line in gate_block.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or stripped.startswith("|---"):
            continue
        cols = [c.strip() for c in stripped.split("|")]
        if len(cols) < 3 or cols[1] == "Custom node":
            continue
        for cls_ref in BACKTICK_RE.findall(cols[1]):
            unescaped = cls_ref.replace("\\|", "|")
            if unescaped not in known_classes:
                raise ValueError(f"Unknown class {unescaped!r} in check-provider-gate.")

    survey_new = _replace_marker_block(
        survey_orig,
        "third-party-summary",
        _render_third_party_summary(tp_entries),
        "docs/native-node-survey.md",
    )
    survey_new = _replace_marker_block(
        survey_new,
        "third-party-verdicts",
        _render_third_party_table(tp_entries),
        "docs/native-node-survey.md",
    )
    updates.append((survey_path, survey_orig, survey_new))

    migration_path = root / "docs" / "native-migration.md"
    if migration_path.is_file():
        mig_orig = migration_path.read_text(encoding="utf-8")
        mig_new = _replace_marker_block(
            mig_orig,
            "status-summary",
            _render_status_summary(entries),
            "docs/native-migration.md",
        )
        mig_new = _replace_marker_block(
            mig_new,
            "first-set-own",
            _render_own_table(entries, "native_node", "Native node"),
            "docs/native-migration.md",
        )
        mig_new = _replace_marker_block(
            mig_new,
            "first-set-third-party",
            _render_third_party_table(tp_entries),
            "docs/native-migration.md",
        )
        updates.append((migration_path, mig_orig, mig_new))

    changed: list[pathlib.Path] = []
    for doc_path, orig, new in updates:
        if new != orig:
            changed.append(doc_path)

    if check:
        if changed:
            names = ", ".join(str(p) for p in changed)
            raise ValueError(f"Rendered documents are out of date: {names}")
        return []

    for doc_path, orig, new in updates:
        if new != orig:
            doc_path.write_text(new, encoding="utf-8")
    return changed


def fetch_object_info(
    host: str, client: ComfyHttpClient | None = None
) -> dict[str, Any]:
    """Fetch /object_info via GET only from a required ComfyUI host URL."""
    if not _is_non_empty_str(host) or not host.strip():
        raise ValueError("host URL is required.")
    http_client = client or UrllibComfyClient(host=host.strip())
    status, payload = http_client.get("/object_info")
    if status != 200 or not isinstance(payload, dict):
        raise RuntimeError(f"GET /object_info failed with status {status}.")
    return payload


def _object_info_inputs(info: dict[str, Any]) -> list[str]:
    inp = info.get("input")
    if not isinstance(inp, dict):
        return []
    names: list[str] = []
    for section in ("required", "optional"):
        sec_obj = inp.get(section)
        if isinstance(sec_obj, dict):
            names.extend(sec_obj.keys())
    return names


def _object_info_flag(info: dict[str, Any]) -> str:
    if info.get("deprecated"):
        return "deprecated"
    if info.get("experimental"):
        return "experimental"
    return "none"


def compare_builtins(
    record: dict[str, Any], object_info: dict[str, Any]
) -> dict[str, Any]:
    """Compare builtin_nodes across all record entries against /object_info."""
    missing: list[str] = []
    missing_seen: set[str] = set()
    changed: list[dict[str, Any]] = []
    changed_seen: set[tuple[str, tuple[str, ...]]] = set()
    flag_changed: list[dict[str, Any]] = []
    flag_seen: set[tuple[str, str, str]] = set()

    for entry in record.get("entries", []):
        for bnode in entry.get("builtin_nodes", []):
            name = bnode.get("name")
            if not isinstance(name, str) or not name:
                continue
            info = object_info.get(name)
            if not isinstance(info, dict):
                if name not in missing_seen:
                    missing_seen.add(name)
                    missing.append(name)
                continue

            current_flag = _object_info_flag(info)
            recorded_flag = bnode.get("flag", "none")
            if current_flag != recorded_flag:
                fkey = (name, str(recorded_flag), current_flag)
                if fkey not in flag_seen:
                    flag_seen.add(fkey)
                    flag_changed.append(
                        {
                            "name": name,
                            "recorded_flag": recorded_flag,
                            "current_flag": current_flag,
                        }
                    )

            recorded_inputs = bnode.get("inputs", [])
            if recorded_inputs:
                current_inputs = _object_info_inputs(info)
                if set(current_inputs) != set(recorded_inputs):
                    ckey = (name, tuple(recorded_inputs))
                    if ckey not in changed_seen:
                        changed_seen.add(ckey)
                        changed.append(
                            {
                                "name": name,
                                "recorded_inputs": list(recorded_inputs),
                                "current_inputs": current_inputs,
                            }
                        )

    ok = not missing and not changed and not flag_changed
    return {
        "ok": ok,
        "missing": missing,
        "changed": changed,
        "flag_changed": flag_changed,
    }
