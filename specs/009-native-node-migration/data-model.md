# Data Model: Native Node Migration

The record is one JSON file, `docs/native-migration-record.json`. This file is the canonical source for its field rules. The JSON Schema in [contracts/replacement-record.schema.json](contracts/replacement-record.schema.json) encodes the same rules.

## ReplacementRecord

The whole file.

| Field | Type | Rule |
|---|---|---|
| `schema_version` | integer | Required. Equals `1`. |
| `reference_versions` | object | Required. Keys `comfyui` and `frontend`, each a non-empty string. |
| `editor_reference` | object | Required. Keys `comfyui` and `frontend`, each a non-empty string: the versions the templates were captured on. |
| `editor_templates` | object | Required, may be empty. Key = exact class name. Value = `EditorTemplate` whose `class_type` equals the key. |
| `decisions` | list of OwnerDecision | Required. Each `id` is unique. |
| `entries` | list of Replacement | Required. Each `class_name` is unique. |

## EditorTemplate

Per-class template captured from the real editor of `editor_reference`.

| Field | Type | Rule |
|---|---|---|
| `class_type` | string | Required. Not empty. Must equal its key in `editor_templates`. |
| `node` | object | Required. The editor's `serialize()` output of a fresh node of the class, without `id`, `pos` and `order`; every input `link` and output `links` is `null`. Has `inputs` (list of `{name, type, optional widget}`), `outputs` (list of `{name, type}`), optional `widgets_values` (list) and optional `widgets_values_named` (object). |
| `widget_names` | list of string | Required, may be empty. Names of the serialised widgets only, in `widgets_values` order. Same length as `node.widgets_values` (when present) and equal to the keys of `node.widgets_values_named` (when present). |

## Replacement

One node type and what replaces it.

| Field | Type | Rule |
|---|---|---|
| `class_name` | string | Required. Not empty. Unique in the file. Compared exactly: case, spaces and a bracketed suffix are part of the name. |
| `kind` | enum | Required. `own` or `third_party`. |
| `pack` | string | Required. Not empty. The package folder for `own`, the pack name for `third_party`. |
| `map_verdict` | enum | Required. For `own`: `native_node`, `native_subgraph`, `simplify`, `retain`. For `third_party`: `core_only`, `core_partial`, `needs_own_node`, `not_assessed`. The value must belong to the set of its `kind`. |
| `workflows` | integer or null | Required. `null` when not counted. Otherwise 0 or more. |
| `instances` | integer or null | Required. `null` when not counted. Otherwise not less than `workflows`. |
| `replacement_type` | enum | Required. `builtin_layout`, `own_node` or `none`. |
| `layout` | Layout | Required when `replacement_type` is `builtin_layout` and `status` is `verified`. |
| `own_node` | string | Required and not empty when `replacement_type` is `own_node` and `status` is `verified`. |
| `builtin_nodes` | list of BuiltinNode | Required. May be empty. Each `name` is unique in the list. |
| `behaviours` | Behaviours | Required when `status` is `verified`. |
| `tests` | list of TestResult | Required. May be empty. At least one item when `status` is `verified` or `failed`. |
| `status` | enum | Required. `candidate`, `verified`, `failed`, `not_run`, `own_node_needed`, `retain` or `out_of_scope`. |
| `blocked_by` | list of string | Required. May be empty. Each item is the `id` of an OwnerDecision whose `state` is `open`. |
| `reason` | string | Required and not empty when `status` is `failed`, `not_run`, `own_node_needed`, `retain` or `out_of_scope`. |
| `licence_note` | string | Required and not empty when `replacement_type` is `own_node`. |
| `map_option` | string | Optional. Display-only text for the native option column when rendered. |
| `map_check` | string | Optional. Display-only text for the type-check column when rendered. |
| `map_note` | string | Optional. Display-only text for the behaviour-to-preserve column when rendered. |
| `updated` | string | Required. A date as `YYYY-MM-DD`. |

Rules across fields:

- `status` is `verified` only if every TestResult has `cases_passed` equal to `cases_total`.
- When `status` is `verified` and `replacement_type` is `builtin_layout`, `editor_templates` must contain an entry for `class_name` and for every `class_type` in `layout.nodes`.
- A Replacement with a non-empty `blocked_by` cannot be applied, whatever its `status`.

### Status changes

```text
candidate -> verified      every case passes and behaviours is complete
candidate -> failed        a case fails
candidate -> not_run       the test cannot run (reason says why)
failed    -> candidate     the layout changed; tests is emptied
verified  -> candidate     a built-in node in builtin_nodes is missing or has other inputs
any       -> own_node_needed | retain | out_of_scope   with a reason
```

## BuiltinNode

| Field | Type | Rule |
|---|---|---|
| `name` | string | Required. The exact class name in `/object_info`. |
| `flag` | enum | Required. `none`, `experimental` or `deprecated`. |
| `inputs` | list of string | Required. The input names recorded when the layout was tested. Must not be empty when `status` is `verified`. May be empty otherwise. |

## Behaviours

| Field | Type | Rule |
|---|---|---|
| `bypass` | BehaviourNote | Required. |
| `mute` | BehaviourNote | Required. |
| `missing_input` | BehaviourNote | Required. |
| `browser_script` | BehaviourNote | Required. |

### BehaviourNote

| Field | Type | Rule |
|---|---|---|
| `kept` | enum | Required. `yes`, `no` or `not_applicable`. |
| `note` | string | Required and not empty when `kept` is `no`. |

## Layout

A built-in layout, stored once and used by the test and by the apply step.

| Field | Type | Rule |
|---|---|---|
| `nodes` | list of LayoutNode | Required. At least one item. Each `key` is unique. |
| `links` | list of LayoutLink | Required. May be empty. |
| `inputs` | object | Required. Maps each input name of the replaced node to one `"key.input_name"` string, or a non-empty list of unique `"key.input_name"` strings (fan-out). |
| `unused_inputs` | list of string | Required, may be empty. Every non-widget input of the replaced class template must appear in exactly one of `inputs` or `unused_inputs`. |
| `outputs` | object | Required. Maps each output index of the replaced class template (as a string of digits) to `key.output_index`. |
| `widgets` | object | Required. May be empty. Maps a widget name of the replaced node to `key.input_name`. |
| `dropped_widgets` | object | Required, may be empty. Maps a widget name to its required value or `null` (any value). Every name in the replaced template's `widget_names` must appear in exactly one of `widgets` or `dropped_widgets` (may also list browser-added widget names seen in saved `widgets_values_named`). |
| `bypass` | enum | Required. Applies to mode `4` (bypassed) only: `keep_mode` or `skip`. `keep_mode` is valid only when `nodes` has exactly one item. |

Rules when `editor_templates` exist for the replaced class and layout node classes (a `candidate` entry without templates is not an error):

- Every input name in `links[].to`, in the targets of `inputs` and `widgets`, and in `LayoutNode.values` must exist in that node's fresh template (`editor_templates[node.class_type]`).
- Every output index used in `outputs` and `links[].from` must exist in that class's fresh template `node.outputs`.

### LayoutNode

| Field | Type | Rule |
|---|---|---|
| `key` | string | Required. Matches `[a-z][a-z0-9_]*`. Unique in the layout. |
| `class_type` | string | Required. Must be the `name` of an item in the Replacement's `builtin_nodes`. |
| `values` | object | Required. May be empty. Literal widget values by input name. No `template` field (ruling R1: no variant templates). |

### LayoutLink

| Field | Type | Rule |
|---|---|---|
| `from` | string | Required. `key.output_index` of a layout node. |
| `to` | string | Required. `key.input_name` of a layout node. |

## TestResult

| Field | Type | Rule |
|---|---|---|
| `name` | string | Required. A test name that `scripts/native_equivalence.py --list` prints, or `editor:` followed by a name for an editor check. |
| `target` | enum | Required. `test_installation` or `owner_run`. |
| `cases_total` | integer | Required. 1 or more. |
| `cases_passed` | integer | Required. From 0 to `cases_total`. |
| `comfyui` | string | Required. Not empty. |
| `frontend` | string | Required. Not empty. |
| `date` | string | Required. A date as `YYYY-MM-DD`. |
| `notes` | string | Optional. Must not contain a host name, an address or a file path. |

## OwnerDecision

| Field | Type | Rule |
|---|---|---|
| `id` | string | Required. Matches `OD-[0-9]+` or `OPEN-[0-9]+`. Unique. |
| `state` | enum | Required. `in_force`, `open` or `decided`. |
| `text` | string | Required. Not empty. |
| `rule_until_decided` | string | Required and not empty when `state` is `open`. |
| `decided_on` | string | Required when `state` is `decided`. A date as `YYYY-MM-DD`. |
| `answer` | string | Required and not empty when `state` is `decided`. |

## ApplyReport

The JSON that one apply prints. It is not stored in Git.

| Field | Type | Rule |
|---|---|---|
| `class_name` | string | Required. The `class_name` of the Replacement applied. |
| `input_sha256` | string | Required. 64 hexadecimal characters. The hash of the input file before and after the apply must be equal. |
| `output` | string | Required unless `dry_run` is true. Must not be the input path. |
| `replaced` | list of object | Required. Each item has `graph` (`root` or a subgraph id) and `node_id`. |
| `skipped` | list of object | Required. Each item has `graph`, `node_id` and a non-empty `reason`. |
| `links_reconnected` | integer | Required. 0 or more. |
| `links_removed` | list of object | Required. Each item has `graph` (`root` or a subgraph id), `link_id` (integer), `node_id` (integer) and `input` (string). |
| `check` | object | Required. `ok` (boolean) and `errors` (list of string). |
| `checkpoint_id` | string | Required and not empty unless `dry_run` is true. |
| `dry_run` | boolean | Required. |

## Relationships

- A ReplacementRecord has many Replacement, many EditorTemplate and many OwnerDecision.
- A Replacement has zero or one Layout, many BuiltinNode, zero or one Behaviours and many TestResult.
- A Replacement refers to OwnerDecision by `blocked_by`.
- An ApplyReport refers to one Replacement by `class_name`.
