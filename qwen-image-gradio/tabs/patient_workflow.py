"""Batch photo prep tab: consent-gated triage, review queue, ICA passport crop, and staged portrait outputs."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

import gradio as gr
import ui_style as ui

from tabs.common import path_of

TAB_ID = "patient_workflow"
TAB_LABEL = "Batch photo prep"
TAKES_IMAGE = False

MIN_AGE_FLOOR = 18
MAX_AGE_DEFAULT = 120

TABLE_HEADERS = ["ID", "File", "Status", "Ages", "Anatomy Flags", "Passport ICA", "Outputs"]

_FALLBACK_OUTPUT_SPECS: dict[str, str] = {
    "passport_sg": "Passport (SG ICA 400x514, non-generative crop)",
    "portrait_upper": "Upper-body front portrait",
    "side_left": "Side profile portrait (left)",
    "side_right": "Side profile portrait (right)",
    "full_front": "Full-body view (front)",
    "full_side": "Full-body view (side)",
    "full_back": "Full-body view (back)",
}

_FALLBACK_ATTIRE_PROMPT = (
    "Simple plain dark cotton shirt, clean neutral background, natural lighting, "
    "preserve face identity and skin tone faithfully."
)

_REVIEW_STATUSES = {
    "review_required",
    "needs_review",
    "held_for_review",
    "flagged",
    "segmented",
}
_TERMINAL_SKIP_STATUSES = {
    "rejected",
    "skipped",
    "skipped_no_face",
    "skipped_multi",
    "skipped_age",
    "error",
    "failed",
    "completed",
}

DETAILS = """
Prepare patient photos in stages so only one heavy model group stays loaded at a time:

1. **Consent gate:** processing fails closed unless patient consent is explicitly confirmed.
2. **Pass 1 (Triage → Segment → Passport):** detects people and apparent age (hard floor 18), flags exposed anatomy
   for human review, builds masked review previews, and creates a non-generative Singapore ICA `400×514` passport crop.
3. **Human review gate:** flagged or segmented items wait in the review queue. Select approved IDs (or open the first
   flagged item in **Prep & Mask**) before running Stage 3 attire transfer and portrait/turnaround generation.
4. **Dry-run mode:** executes triage, ICA passport cropping, and review masks without invoking a heavy image generator.
"""


def _load_pipeline():
    """Lazy-import the batch photo pipeline module."""
    from tabs import batch_photo_pipeline as bpp

    return bpp


def _display_constants() -> tuple[dict[str, str], str]:
    """Return output spec labels and default attire prompt, falling back if the pipeline is absent."""
    try:
        bpp = _load_pipeline()
        specs = dict(getattr(bpp, "OUTPUT_SPECS", _FALLBACK_OUTPUT_SPECS))
        prompt = str(getattr(bpp, "DEFAULT_ATTIRE_PROMPT", _FALLBACK_ATTIRE_PROMPT))
        return specs, prompt
    except ImportError:
        return dict(_FALLBACK_OUTPUT_SPECS), _FALLBACK_ATTIRE_PROMPT


def _collect_image_paths(files: Any) -> list[str]:
    """Extract non-empty file path strings from a Gradio batch file input."""
    if not files:
        return []
    raw_items = files if isinstance(files, (list, tuple)) else [files]
    paths: list[str] = []
    for item in raw_items:
        candidate = path_of(item)
        if isinstance(candidate, str) and candidate.strip():
            paths.append(candidate.strip())
    return paths


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first present field from a mapping or object."""
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] is not None:
                return obj[name]
        elif hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _format_ages(item: Any) -> str:
    faces = _get_field(item, "faces", default=None)
    if isinstance(faces, Sequence) and not isinstance(faces, (str, bytes)) and faces:
        cleaned: list[str] = []
        for entry in faces:
            if isinstance(entry, Mapping):
                val = entry.get("age_years")
                if val is None:
                    val = entry.get("age")
                if isinstance(val, (int, float)):
                    marker = "*" if entry.get("qualifies") else ""
                    cleaned.append(f"{val:.0f}{marker}")
            elif isinstance(entry, (int, float)):
                cleaned.append(f"{entry:.0f}")
        if cleaned:
            return ", ".join(cleaned)
    return "—"


def _format_anatomy_flags(item: Any) -> str:
    detections = _get_field(item, "anatomy_detections", "anatomy_flags", default=())
    if isinstance(detections, Sequence) and not isinstance(detections, (str, bytes)):
        if not detections:
            return "none"
        labels: list[str] = []
        for det in detections:
            if isinstance(det, Mapping):
                lbl = det.get("class") or det.get("label") or det.get("name") or "flag"
                score = det.get("score")
                if isinstance(score, (int, float)):
                    labels.append(f"{lbl} ({score:.2f})")
                else:
                    labels.append(str(lbl))
            else:
                labels.append(str(det))
        return ", ".join(labels)
    return "none"


def _extract_outputs_map(item: Any) -> dict[str, str]:
    raw = _get_field(item, "outputs", default={})
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, str] = {}
    for key, val in raw.items():
        path = path_of(val)
        if isinstance(path, str) and path.strip():
            out[str(key)] = path.strip()
    return out


def _extract_review_entries(item: Any, item_id: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(val: Any, label: str) -> None:
        candidate = path_of(val)
        if isinstance(candidate, str) and candidate.strip() and candidate.strip() not in seen:
            seen.add(candidate.strip())
            entries.append((candidate.strip(), f"{item_id} · {label}"))

    for field_name, label in (
        ("review_blurred_path", "blurred review"),
        ("review_boxed_path", "boxed review"),
        ("attire_mask_path", "attire mask"),
        ("subject_mask_path", "subject mask"),
    ):
        _add(_get_field(item, field_name), label)
    return entries


def _is_approval_candidate(item: Any) -> bool:
    status = str(_get_field(item, "status", default="")).strip().lower()
    if status in _REVIEW_STATUSES:
        return True
    if status in _TERMINAL_SKIP_STATUSES:
        return False
    return bool(status)


def _format_passport_status(item: Any, outputs_map: dict[str, str]) -> tuple[str, bool]:
    passport_path = outputs_map.get("passport_sg")
    check = _get_field(item, "passport_check", default={})
    if isinstance(check, Mapping) and check:
        ica_ready = check.get("ica_ready")
        size = check.get("size")
        size_text = f"{size[0]}x{size[1]}" if isinstance(size, Sequence) and len(size) == 2 else ""
        if ica_ready is True:
            return (f"ICA ok ({size_text})" if size_text else "ICA ok"), True
        if ica_ready is False:
            return (f"check ({size_text})" if size_text else "check"), bool(passport_path)
    if passport_path:
        return "ready", True
    return "—", False


def _format_stage_log(stage_events: Sequence[Any] | None) -> str:
    if not stage_events:
        return "No stage events recorded."
    lines: list[str] = []
    for event in stage_events:
        if isinstance(event, str):
            lines.append(event)
            continue
        stage = str(_get_field(event, "stage", default="stage"))
        items_processed = _get_field(event, "items_processed", default=None)
        models_released = _get_field(event, "models_released", default=())
        seconds = _get_field(event, "seconds", default=None)
        note = str(_get_field(event, "note", default="") or "")
        parts = [stage]
        if isinstance(items_processed, int):
            parts.append(f"{items_processed} item(s)")
        if isinstance(seconds, (int, float)):
            parts.append(f"{seconds:.2f}s")
        if isinstance(models_released, Sequence) and not isinstance(models_released, (str, bytes)) and models_released:
            parts.append("released: " + ", ".join(str(m) for m in models_released))
        if note:
            parts.append(note)
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def _format_result(
    run_result: Any,
    generator_backend: str,
    phase_label: str,
) -> tuple[list[list[str]], list[tuple[str, str]], dict[str, Any], list[tuple[str, str]], str, str]:
    items = list(_get_field(run_result, "items", default=()) or ())
    stage_events = list(_get_field(run_result, "stage_events", default=()) or ())

    table_rows: list[list[str]] = []
    review_gallery: list[tuple[str, str]] = []
    approve_choices: list[tuple[str, str]] = []
    output_gallery: list[tuple[str, str]] = []

    review_count = 0
    passport_count = 0

    for idx, item in enumerate(items, 1):
        item_id = str(_get_field(item, "item_id", default=f"item-{idx}"))
        source_name = str(_get_field(item, "source_name", default=""))
        source_path = str(_get_field(item, "source_path", default=""))
        filename = source_name or (os.path.basename(source_path) if source_path else "—")
        status_val = str(_get_field(item, "status", default="unknown"))
        ages_str = _format_ages(item)
        flags_str = _format_anatomy_flags(item)

        outputs_map = _extract_outputs_map(item)
        passport_ica, has_passport = _format_passport_status(item, outputs_map)
        if has_passport:
            passport_count += 1

        outputs_summary = ", ".join(sorted(outputs_map)) if outputs_map else "—"

        for out_key, out_path in outputs_map.items():
            output_gallery.append((out_path, f"{item_id} · {out_key}"))

        review_gallery.extend(_extract_review_entries(item, item_id))
        if status_val.strip().lower() in _REVIEW_STATUSES:
            review_count += 1
        if _is_approval_candidate(item):
            approve_choices.append((f"{item_id} · {filename} ({status_val})", item_id))

        table_rows.append(
            [
                item_id,
                filename,
                status_val,
                ages_str,
                flags_str,
                passport_ica,
                outputs_summary,
            ]
        )

    stage_log = _format_stage_log(stage_events)
    approve_update = gr.update(choices=approve_choices, value=[])
    status_text = (
        f"{phase_label} | {len(items)} item(s) | {review_count} review required | "
        f"{passport_count} passport ready | {len(output_gallery)} output(s) | backend: {generator_backend}"
    )
    return table_rows, review_gallery, approve_update, output_gallery, stage_log, status_text


def _config_to_dict(config: Any) -> dict[str, Any]:
    """Serialize WorkflowConfig fields to a JSON-safe dict."""
    return {
        "consent_confirmed": bool(config.consent_confirmed),
        "min_age": int(config.min_age),
        "max_age": int(config.max_age),
        "multi_person_policy": str(config.multi_person_policy),
        "flag_exposed_anatomy": bool(config.flag_exposed_anatomy),
        "exposed_threshold": float(config.exposed_threshold),
        "outputs_requested": list(config.outputs_requested),
        "attire_prompt": str(config.attire_prompt),
        "generator_backend": str(config.generator_backend),
        "auto_generate_clean": bool(config.auto_generate_clean),
        "consent_id": str(getattr(config, "consent_id", "") or ""),
        "consent_timestamp": str(getattr(config, "consent_timestamp", "") or ""),
        "consent_source": str(getattr(config, "consent_source", "") or ""),
        "consent_operator": str(getattr(config, "consent_operator", "") or ""),
        "consent_note": str(getattr(config, "consent_note", "") or ""),
    }


def _eligible_item_ids(items: Sequence[Any]) -> list[str]:
    eligible: list[str] = []
    for idx, item in enumerate(items, 1):
        if _is_approval_candidate(item):
            eligible.append(str(_get_field(item, "item_id", "id", default=f"item-{idx}")))
    return eligible


def _load_consent_output():
    from tabs import consent_output

    return consent_output


def patient_batch_pass(
    files: list[Any] | None,
    consent_confirmed: bool,
    min_age: float,
    multi_policy: str,
    flag_anatomy: bool,
    anatomy_thresh: float,
    outputs_requested: list[str] | None,
    attire_prompt: str,
    generator_backend: str,
    auto_gen_clean: bool,
) -> tuple[list[list[str]], list[tuple[str, str]], dict[str, Any], list[tuple[str, str]], str, str, dict[str, Any]]:
    """Run Pass 1 (triage, segmentation, ICA passport) or a 1-pass run for clean items.

    Args:
        files: Batch of uploaded patient photo file paths.
        consent_confirmed: Must be True to confirm patient consent before processing.
        min_age: Minimum apparent age for qualifying subjects (hard floor 18).
        multi_policy: Rule for handling multi-person photos.
        flag_anatomy: Whether to flag and segment exposed anatomy for review.
        anatomy_thresh: Detection confidence threshold for exposed anatomy flags.
        outputs_requested: List of output spec keys to prepare.
        attire_prompt: Generic attire/cleanup prompt for non-passport Stage 3 outputs.
        generator_backend: Stage 3 backend name (``dry_run``, ``qwen``, or ``ideogram``).
        auto_gen_clean: If True, auto-run Stage 3 on clean non-flagged items in one pass.

    Returns:
        Tuple of ``(table_rows, review_gallery, approve_choices_update, output_gallery,
        stage_log_text, status_text, run_state_dict)``.
    """
    if not consent_confirmed:
        raise gr.Error("Confirm patient consent before running the batch photo workflow.")
    image_paths = _collect_image_paths(files)
    if not image_paths:
        raise gr.Error("Upload at least one patient photo before running the batch pass.")

    bpp = _load_pipeline()
    consent_output = _load_consent_output()
    consent_info = consent_output.current_consent(
        override_confirmed=True,
        override_source=None if consent_output.is_colab_consent_confirmed() else "gradio_batch_ui",
    )
    min_age_val = max(MIN_AGE_FLOOR, round(float(min_age)))
    backend_val = str(generator_backend or "dry_run")
    prompt_val = str(attire_prompt or "").strip() or str(getattr(bpp, "DEFAULT_ATTIRE_PROMPT", _FALLBACK_ATTIRE_PROMPT))
    requested = tuple(str(k) for k in (outputs_requested or ()))

    config = bpp.WorkflowConfig(
        consent_confirmed=True,
        min_age=min_age_val,
        max_age=MAX_AGE_DEFAULT,
        multi_person_policy=str(multi_policy or "isolate_elderly"),
        flag_exposed_anatomy=bool(flag_anatomy),
        exposed_threshold=float(anatomy_thresh),
        outputs_requested=requested,
        attire_prompt=prompt_val,
        generator_backend=backend_val,
        auto_generate_clean=bool(auto_gen_clean),
        consent_id=str(consent_info.get("consent_id") or ""),
        consent_timestamp=str(consent_info.get("timestamp_utc") or ""),
        consent_source=str(consent_info.get("source") or ""),
        consent_operator=str(consent_info.get("operator") or ""),
        consent_note=str(consent_info.get("note") or ""),
    )

    env_out = os.environ.get("QWEN_OUTPUT_DIR", "").strip()
    if env_out:
        batch_dir, _batch_uuid, _batch_ts = consent_output.make_image_output_dir(
            os.path.join(env_out, "batch_photo_prep"),
            "batch",
        )
        output_dir = str(batch_dir)
    else:
        output_dir = tempfile.mkdtemp(prefix="vl_patient_batch_")
    backends = bpp.default_vision_lab_backends(generator_backend=backend_val)
    orchestrator = bpp.BatchPhotoOrchestrator(backends=backends)
    if config.auto_generate_clean:
        run_result = orchestrator.run_one_pass(image_paths, config, output_dir)
        phase_label = "Pass 1 + clean Stage 3"
    else:
        run_result = orchestrator.run_pass_1_triage_and_segment(image_paths, config, output_dir)
        phase_label = "Pass 1 complete"

    state = run_result.to_dict()
    if isinstance(state, dict) and "config" not in state:
        state["config"] = _config_to_dict(config)

    table_rows, review_gallery, approve_update, output_gallery, stage_log, status_text = _format_result(
        run_result,
        backend_val,
        phase_label,
    )
    return table_rows, review_gallery, approve_update, output_gallery, stage_log, status_text, state


def patient_generate_approved(
    approved_ids: list[str] | None,
    attire_prompt: str,
    generator_backend: str,
    run_state_dict: dict[str, Any] | None,
) -> tuple[list[list[str]], list[tuple[str, str]], dict[str, Any], list[tuple[str, str]], str, str, dict[str, Any]]:
    """Run Pass 2 (Stage 3 generation) for human-approved items from an active batch run.

    Args:
        approved_ids: Item IDs selected for Stage 3 attire transfer and generation.
        attire_prompt: Generic attire/cleanup prompt override for non-passport outputs.
        generator_backend: Stage 3 backend name (``dry_run``, ``qwen``, or ``ideogram``).
        run_state_dict: Serialized ``BatchRunResult`` dict from Pass 1.

    Returns:
        Tuple of ``(table_rows, review_gallery, approve_choices_update, output_gallery,
        stage_log_text, status_text, updated_run_state_dict)``.
    """
    if not isinstance(run_state_dict, dict) or not run_state_dict:
        raise gr.Error("Run a batch pass first before generating approved outputs.")

    cfg_raw = run_state_dict.get("config")
    if not isinstance(cfg_raw, dict) or not cfg_raw.get("consent_confirmed"):
        raise gr.Error("Consent confirmation is missing from the active batch state. Re-run Pass 1 with consent checked.")

    bpp = _load_pipeline()
    consent_output = _load_consent_output()
    consent_info = consent_output.current_consent(
        override_confirmed=True,
        override_source=str(cfg_raw.get("consent_source") or "") or None,
        override_operator=str(cfg_raw.get("consent_operator") or "") or None,
        override_note=str(cfg_raw.get("consent_note") or "") or None,
        override_id=str(cfg_raw.get("consent_id") or "") or None,
        override_timestamp=str(cfg_raw.get("consent_timestamp") or "") or None,
    )
    run_result = bpp.BatchRunResult.from_dict(run_state_dict)
    items = list(_get_field(run_result, "items", default=()) or ())
    if not items:
        raise gr.Error("The active batch contains no items to generate outputs for.")

    eligible_ids = _eligible_item_ids(items)
    if not eligible_ids:
        raise gr.Error("No eligible items remain awaiting approval in the active batch.")

    selected = [str(item_id).strip() for item_id in (approved_ids or []) if str(item_id).strip()]
    if not selected:
        raise gr.Error("Select at least one item to approve for Stage 3 generation.")

    backend_val = str(generator_backend or cfg_raw.get("generator_backend") or "dry_run")
    prompt_val = (
        str(attire_prompt or "").strip()
        or str(cfg_raw.get("attire_prompt") or "").strip()
        or str(getattr(bpp, "DEFAULT_ATTIRE_PROMPT", _FALLBACK_ATTIRE_PROMPT))
    )
    min_age_val = max(MIN_AGE_FLOOR, round(float(cfg_raw.get("min_age", 55))))

    config = bpp.WorkflowConfig(
        consent_confirmed=True,
        min_age=min_age_val,
        max_age=int(cfg_raw.get("max_age", MAX_AGE_DEFAULT)),
        multi_person_policy=str(cfg_raw.get("multi_person_policy", "isolate_elderly")),
        flag_exposed_anatomy=bool(cfg_raw.get("flag_exposed_anatomy", True)),
        exposed_threshold=float(cfg_raw.get("exposed_threshold", 0.30)),
        outputs_requested=tuple(cfg_raw.get("outputs_requested") or tuple(_FALLBACK_OUTPUT_SPECS)),
        attire_prompt=prompt_val,
        generator_backend=backend_val,
        auto_generate_clean=bool(cfg_raw.get("auto_generate_clean", False)),
        consent_id=str(consent_info.get("consent_id") or ""),
        consent_timestamp=str(consent_info.get("timestamp_utc") or ""),
        consent_source=str(consent_info.get("source") or ""),
        consent_operator=str(consent_info.get("operator") or ""),
        consent_note=str(consent_info.get("note") or ""),
    )

    backends = bpp.default_vision_lab_backends(generator_backend=backend_val)
    orchestrator = bpp.BatchPhotoOrchestrator(backends=backends)
    updated_result = orchestrator.run_pass_2_generate_outputs(run_result, config, approved_ids=selected)

    updated_state = updated_result.to_dict()
    if isinstance(updated_state, dict) and "config" not in updated_state:
        updated_state["config"] = _config_to_dict(config)

    table_rows, review_gallery, approve_update, output_gallery, stage_log, status_text = _format_result(
        updated_result,
        backend_val,
        "Stage 3 complete",
    )
    return table_rows, review_gallery, approve_update, output_gallery, stage_log, status_text, updated_state


def build() -> dict[str, Any]:
    """Build the Batch photo prep tab UI and wire its Pass 1 and Stage 3 handlers.

    Returns:
        Dict with ``run_state`` and ``open_wb_btn`` for app-level Prep & Mask routing.
    """
    output_specs, default_prompt = _display_constants()

    ui.tool_header(
        "Batch photo prep",
        "Single-pass triage, age/anatomy review gate, ICA 400×514 passport crop, and staged portrait/turnaround generation.",
        chips=["Consent required", "Stage-batched VRAM", "Non-generative passport"],
        details=DETAILS,
    )

    with gr.Row():
        with gr.Column(scale=1):
            consent_output = _load_consent_output()
            consent_info = consent_output.current_consent()
            consent_cb = gr.Checkbox(
                value=bool(consent_info.get("confirmed")),
                label="Patient consent confirmed for photo cropping and administrative editing",
            )
            if consent_info.get("confirmed"):
                cid = str(consent_info.get("consent_id") or "").strip()
                cts = str(consent_info.get("timestamp_utc") or "").strip()
                note_parts = ["Consent confirmed in Colab Step 2"]
                if cid:
                    note_parts.append(f"ID `{cid}`")
                if cts:
                    note_parts.append(cts)
                ui.note(" · ".join(note_parts) + ". Sidecar `.md` + `.json` files will record it.")
            else:
                ui.note(
                    "No consent submitted in Colab Step 2. Tick the box above before running; "
                    "each output gets its own dated/UUID folder with `.md` + `.json` sidecars."
                )
            files_in = gr.File(
                label="Upload patient photos (batch)",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
            )
            min_age = gr.Slider(
                18,
                90,
                value=55,
                step=1,
                label="Minimum target age (ignore younger bystanders; hard floor 18)",
            )
            multi_policy = gr.Dropdown(
                choices=[
                    ("Isolate single qualifying elderly subject", "isolate_elderly"),
                    ("Hold all multi-person photos for review", "review_all_multi"),
                    ("Skip multi-person photos", "skip_multi"),
                ],
                value="isolate_elderly",
                label="Multi-person photo rule",
            )
            flag_anatomy_cb = gr.Checkbox(
                value=True,
                label="Flag & segment unclothed/exposed anatomy for human review before editing",
            )
            anatomy_thresh = gr.Slider(
                0.10,
                0.80,
                value=0.30,
                step=0.05,
                label="Anatomy detection threshold",
            )
            outputs_cb = gr.CheckboxGroup(
                choices=[(v, k) for k, v in output_specs.items()],
                value=list(output_specs.keys()),
                label="Outputs to prepare",
            )
            attire_prompt = gr.Textbox(
                label="Generic attire & cleanup prompt (for non-passport outputs 2–4)",
                value=default_prompt,
                lines=3,
            )
            backend_radio = gr.Radio(
                choices=[
                    ("Dry-run (triage + ICA passport + review masks only)", "dry_run"),
                    ("Qwen-Image 2.1", "qwen"),
                    ("Ideogram 4.6", "ideogram"),
                ],
                value="dry_run",
                label="Stage 3 generator backend",
            )
            auto_gen_clean = gr.Checkbox(
                value=False,
                label="Auto-run Stage 3 on clean non-flagged photos in 1 pass (flagged photos still wait for approval)",
            )
            run_btn = ui.run_button("Run batch pass (Triage → Segment → Passport)")

        with gr.Column(scale=1):
            triage_table = gr.Dataframe(
                headers=TABLE_HEADERS,
                interactive=False,
                label="Batch triage & output status",
            )
            review_gallery = gr.Gallery(
                label="Review queue (blurred/boxed & attire masks)",
                columns=4,
                height=220,
                object_fit="contain",
                interactive=False,
            )
            approve_ids = gr.CheckboxGroup(
                choices=[],
                value=[],
                label="Approve flagged/segmented items for Stage 3 attire transfer & generation",
            )
            with gr.Row():
                run_stage3_btn = gr.Button(
                    "Generate outputs for approved items (Stage 3)",
                    variant="secondary",
                    size="sm",
                )
                open_wb_btn = gr.Button(
                    "Open first flagged item in Prep & Mask →",
                    variant="secondary",
                    size="sm",
                )
            outputs_gallery = gr.Gallery(
                label="Prepared outputs (Passport, Upper Portrait, Side & Full-Body)",
                columns=4,
                height=260,
                object_fit="contain",
                interactive=False,
            )
            stage_log = gr.Textbox(
                label="Stage-batched memory & release log",
                lines=5,
                interactive=False,
            )
            status = ui.status("Confirm patient consent and upload photos to begin.")
            run_state = gr.State(None)

    run_btn.click(
        patient_batch_pass,
        inputs=[
            files_in,
            consent_cb,
            min_age,
            multi_policy,
            flag_anatomy_cb,
            anatomy_thresh,
            outputs_cb,
            attire_prompt,
            backend_radio,
            auto_gen_clean,
        ],
        outputs=[
            triage_table,
            review_gallery,
            approve_ids,
            outputs_gallery,
            stage_log,
            status,
            run_state,
        ],
    )
    run_stage3_btn.click(
        patient_generate_approved,
        inputs=[approve_ids, attire_prompt, backend_radio, run_state],
        outputs=[
            triage_table,
            review_gallery,
            approve_ids,
            outputs_gallery,
            stage_log,
            status,
            run_state,
        ],
    )

    return {"run_state": run_state, "open_wb_btn": open_wb_btn}
