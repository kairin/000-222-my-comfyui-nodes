"""Colab-load consent state, per-image dated/UUID output folders, and Markdown/JSON sidecars.

Helper module only (no ``TAB_ID``), so ``app.py`` does not register it as a tab.
Pure Python standard library with zero heavy dependencies.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import html
import json
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ENV_CONFIRMED = "LAB_CONSENT_CONFIRMED"
ENV_ID = "LAB_CONSENT_ID"
ENV_TIMESTAMP = "LAB_CONSENT_TIMESTAMP"
ENV_OPERATOR = "LAB_CONSENT_OPERATOR"
ENV_NOTE = "LAB_CONSENT_NOTE"
ENV_SOURCE = "LAB_CONSENT_SOURCE"
ENV_RECORD_PATH = "LAB_CONSENT_RECORD_PATH"

CONSENT_ENV_KEYS: tuple[str, ...] = (
    ENV_CONFIRMED,
    ENV_ID,
    ENV_TIMESTAMP,
    ENV_OPERATOR,
    ENV_NOTE,
    ENV_SOURCE,
    ENV_RECORD_PATH,
)

_SAFE_TOOL_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _safe_segment(raw: str, fallback: str = "output") -> str:
    """Sanitize a folder-name segment to safe ASCII characters."""
    text = str(raw or "").strip().lower().replace(" ", "_")
    cleaned = _SAFE_TOOL_RE.sub("_", text).strip("._-")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned[:48]


def _utc_now(now: _dt.datetime | None = None) -> _dt.datetime:
    if now is None:
        return _dt.datetime.now(_dt.UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=_dt.UTC)
    return now.astimezone(_dt.UTC)


def format_utc_timestamp(now: _dt.datetime | None = None) -> str:
    """Format UTC timestamp with weekday, e.g. ``2027-01-01T18:05:12Z (Fri)``."""
    ts = _utc_now(now)
    return f"{ts.strftime('%Y-%m-%dT%H:%M:%SZ')} ({ts.strftime('%a')})"


def is_colab_consent_confirmed() -> bool:
    """Return True if consent was submitted via Colab Step 2 (``LAB_CONSENT_CONFIRMED``)."""
    return os.environ.get(ENV_CONFIRMED, "").strip().lower() in _TRUTHY


def current_consent(
    *,
    override_confirmed: bool | None = None,
    override_source: str | None = None,
    override_operator: str | None = None,
    override_note: str | None = None,
    override_id: str | None = None,
    override_timestamp: str | None = None,
) -> dict[str, Any]:
    """Read current consent metadata from environment variables with optional overrides."""
    env_confirmed = is_colab_consent_confirmed()
    confirmed = (
        env_confirmed if override_confirmed is None else bool(override_confirmed)
    )

    source = str(
        override_source
        if override_source is not None and str(override_source).strip()
        else os.environ.get(ENV_SOURCE, "").strip()
    )
    if not source:
        source = "colab_step2_drive_mount" if env_confirmed else "not_submitted"

    consent_id = str(
        override_id
        if override_id is not None and str(override_id).strip()
        else os.environ.get(ENV_ID, "").strip()
    )
    timestamp = str(
        override_timestamp
        if override_timestamp is not None and str(override_timestamp).strip()
        else os.environ.get(ENV_TIMESTAMP, "").strip()
    )
    operator = str(
        override_operator
        if override_operator is not None and str(override_operator).strip()
        else os.environ.get(ENV_OPERATOR, "").strip()
    )
    note = str(
        override_note
        if override_note is not None and str(override_note).strip()
        else os.environ.get(ENV_NOTE, "").strip()
    )
    record_path = os.environ.get(ENV_RECORD_PATH, "").strip()

    if confirmed and not timestamp:
        timestamp = format_utc_timestamp()

    return {
        "confirmed": confirmed,
        "consent_id": consent_id,
        "timestamp_utc": timestamp,
        "operator": operator,
        "note": note,
        "source": source,
        "record_path": record_path,
    }


def consent_banner_html(consent: Mapping[str, Any] | None = None) -> str:
    """Return an HTML-escaped status line summarizing Colab Step 2 consent state."""
    info = dict(consent) if consent is not None else current_consent()
    if info.get("confirmed"):
        bits = ["Consent confirmed at Colab Drive load"]
        cid = str(info.get("consent_id") or "").strip()
        ts = str(info.get("timestamp_utc") or "").strip()
        op = str(info.get("operator") or "").strip()
        if cid:
            bits.append(f"ID: {cid}")
        if ts:
            bits.append(ts)
        if op:
            bits.append(f"Operator: {op}")
        text = html.escape(" · ".join(bits), quote=True)
        return f'<div class="sl-consent-status sl-consent-ok"><strong>Consent:</strong> {text}</div>'
    text = html.escape(
        "Consent not submitted at Colab load — confirm in Colab Step 2 (after Google Drive mount) "
        "or tick consent in Batch photo prep before processing resident photos.",
        quote=True,
    )
    return f'<div class="sl-consent-status sl-consent-pending"><strong>Consent:</strong> {text}</div>'


def make_image_output_dir(
    base_dir: str | Path,
    tool: str,
    *,
    now: _dt.datetime | None = None,
    output_uuid: str | None = None,
) -> tuple[Path, str, str]:
    """Create and return an isolated per-image folder ``YYYY-MM-DD_HHMMSS_Day_<tool>_<uuid8>``.

    Returns ``(folder_path, full_uuid4_str, created_at_utc_with_weekday)``.
    """
    base = Path(base_dir).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    ts = _utc_now(now)
    date_part = ts.strftime("%Y-%m-%d_%H%M%S_%a")
    safe_tool = _safe_segment(tool, fallback="image")
    created_at = format_utc_timestamp(ts)

    candidate_uuid = str(output_uuid).strip() if output_uuid else uuid.uuid4().hex
    for attempt in range(8):
        if attempt > 0:
            candidate_uuid = uuid.uuid4().hex
        short_id = _safe_segment(
            candidate_uuid.replace("-", ""), fallback=uuid.uuid4().hex
        )[:8]
        folder_name = f"{date_part}_{safe_tool}_{short_id}"
        folder = (base / folder_name).resolve()
        if not folder.is_relative_to(base):
            raise ValueError(f"Output folder escapes base directory: {folder}")
        try:
            folder.mkdir(parents=False, exist_ok=False)
            return folder, candidate_uuid, created_at
        except FileExistsError:
            if output_uuid is not None:
                continue
    raise RuntimeError(f"Could not create unique output folder under {base}")


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 of a file using streaming reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md_cell(value: Any) -> str:
    text = str(value if value is not None else "—").strip()
    if not text:
        return "—"
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


def _format_param_value(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def render_sidecar_markdown(
    *,
    image_name: str,
    output_uuid: str,
    folder_name: str,
    created_at: str,
    tool: str,
    consent: Mapping[str, Any],
    metadata: Mapping[str, Any],
    image_sha256: str = "",
    extra_files: Sequence[str] = (),
) -> str:
    """Render a human-readable Markdown sidecar record for one generated image."""
    lines: list[str] = [
        f"# Output Record: `{image_name}`",
        "",
        "## Output Identity",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Output UUID | `{_md_cell(output_uuid)}` |",
        f"| Folder | `{_md_cell(folder_name)}` |",
        f"| Created (UTC) | {_md_cell(created_at)} |",
        f"| Tool / Stage | {_md_cell(tool)} |",
        f"| Image File | `{_md_cell(image_name)}` |",
        f"| Image SHA-256 | `{_md_cell(image_sha256)}` |"
        if image_sha256
        else "| Image SHA-256 | — |",
    ]
    if extra_files:
        formatted_extras = ", ".join(
            f"`{_md_cell(name)}`" for name in extra_files if str(name).strip()
        )
        if formatted_extras:
            lines.append(f"| Additional Files | {formatted_extras} |")

    confirmed = bool(consent.get("confirmed"))
    lines.extend(
        [
            "",
            "## Consent Record",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Consent Confirmed | **{'Yes' if confirmed else 'No'}** |",
            f"| Source | {_md_cell(consent.get('source') or 'not_submitted')} |",
            f"| Consent ID | `{_md_cell(consent.get('consent_id') or '')}` |"
            if consent.get("consent_id")
            else "| Consent ID | — |",
            f"| Recorded (UTC) | {_md_cell(consent.get('timestamp_utc') or '')} |",
            f"| Operator | {_md_cell(consent.get('operator') or '')} |",
            f"| Note | {_md_cell(consent.get('note') or '')} |",
        ]
    )
    if consent.get("record_path"):
        lines.append(f"| Drive Consent File | `{_md_cell(consent['record_path'])}` |")

    skip_keys = {"prompt", "negative", "negative_prompt", "caption", "consent"}
    param_rows = [
        (str(k), _format_param_value(v))
        for k, v in metadata.items()
        if k not in skip_keys and v is not None and v != ""
    ]
    if param_rows:
        lines.extend(
            ["", "## Parameters", "", "| Parameter | Value |", "| --- | --- |"]
        )
        for key, val in param_rows:
            lines.append(f"| `{_md_cell(key)}` | {_md_cell(val)} |")

    for heading, key in (
        ("Prompt", "prompt"),
        ("Negative Prompt", "negative_prompt"),
        ("Negative Prompt", "negative"),
        ("Caption", "caption"),
    ):
        raw_val = metadata.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            lines.extend(["", f"## {heading}", "", "```text", raw_val.strip(), "```"])

    gen_face_edit = metadata.get("generative_face_edit")
    if gen_face_edit is False:
        compliance_line = (
            "**Non-generative crop (`generative_face_edit: False`):** Prepared as a framing crop only. "
            "Staff must still verify current official Singapore ICA specifications before submission."
        )
    else:
        compliance_line = (
            "**Generative / edited output:** Do **not** submit AI-generated, upscaled, patched, "
            "mirrored, or mesh-reconstructed faces for official Singapore ICA `400×514` passport submissions."
        )

    lines.extend(
        [
            "",
            "## Compliance & AS-IS Notice",
            "",
            f"- {compliance_line}",
            '- Provided **"AS IS"** and **"AS AVAILABLE"** — **not legally binding**, without warranty of any kind.',
            "- Each user/organisation bears sole responsibility for valid consent, PDPA compliance, and inspecting every output before use.",
            "",
        ]
    )
    return "\n".join(lines)


def write_image_sidecars(
    image_path: str | Path,
    *,
    output_uuid: str,
    created_at: str,
    tool: str,
    metadata: Mapping[str, Any],
    consent: Mapping[str, Any] | None = None,
    extra_files: Sequence[str] = (),
    write_json: bool = True,
) -> tuple[Path, Path | None]:
    """Write ``<stem>.md`` and optional ``<stem>.json`` sidecar files beside ``image_path``."""
    img_path = Path(image_path).resolve()
    consent_info = dict(consent) if consent is not None else current_consent()
    img_sha = sha256_file(img_path) if img_path.is_file() else ""
    md_path = img_path.with_suffix(".md")
    json_path = img_path.with_suffix(".json") if write_json else None

    md_text = render_sidecar_markdown(
        image_name=img_path.name,
        output_uuid=output_uuid,
        folder_name=img_path.parent.name,
        created_at=created_at,
        tool=tool,
        consent=consent_info,
        metadata=metadata,
        image_sha256=img_sha,
        extra_files=extra_files,
    )
    md_path.write_text(md_text, encoding="utf-8")

    if json_path is not None:
        enriched = dict(metadata)
        enriched.update(
            output_uuid=output_uuid,
            output_folder=img_path.parent.name,
            created_at_utc=created_at,
            image_file=img_path.name,
            image_sha256=img_sha,
            sidecar_md=md_path.name,
            consent=consent_info,
        )
        if extra_files:
            enriched["extra_files"] = [str(f) for f in extra_files if str(f).strip()]
        json_path.write_text(
            json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return md_path, json_path
