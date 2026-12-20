"""Safelight: the Vision Lab's own design system for Gradio (theme, CSS and layout helpers).

Named after a darkroom's safelight: one warm vermilion accent on warm paper (light) or warm ink (dark), Manrope for
text and JetBrains Mono for labels, chips and result lines. Every tool tab uses the same parts, in this order:

    tool_header(title, summary, chips, details)   # one line + chips, then a closed "Details" section
    ... inputs (left column) | outputs (right column) ...
    note()                                         # a muted line under a choice (outside any gr.Group)
    status()                                       # the result strip under the output

Rules: one primary (accent) button per tool, the action that runs the model; everything else is secondary. No
other colors in tool code: use the classes below (sl-chip, sl-accent, sl-warn) so light and dark mode stay right.
See DESIGN.md.
"""
import html

import gradio as gr

BRAND = "Vision Lab"
TAGLINE = "generate · detect · segment · sort"

# Accent: "safelight" vermilion. c600 carries white text at 4.9:1; c500 carries ink text in dark mode at 5.9:1.
SAFELIGHT = gr.themes.Color(
    c50="#fff3ee", c100="#ffe3d6", c200="#ffc4aa", c300="#ff9e78", c400="#f97a4b", c500="#ec5b2a",
    c600="#cf441b", c700="#ae3716", c800="#8a2e16", c900="#702815", c950="#3d1208", name="safelight")
# Neutral: warm paper to warm ink.
PAPER = gr.themes.Color(
    c50="#faf8f4", c100="#f3f0e9", c200="#e6e1d6", c300="#d3ccbe", c400="#a8a091", c500="#7d7567",
    c600="#5e574c", c700="#47413a", c800="#2e2a25", c900="#1f1c19", c950="#141210", name="paper")

THEME = gr.themes.Base(
    primary_hue=SAFELIGHT,
    secondary_hue=gr.themes.colors.teal,
    neutral_hue=PAPER,
    radius_size=gr.themes.sizes.radius_sm,
    spacing_size=gr.themes.sizes.spacing_md,
    text_size=gr.themes.sizes.text_md,
    font=(gr.themes.GoogleFont("Manrope", weights=(400, 600, 700)), "ui-sans-serif", "system-ui", "sans-serif"),
    font_mono=(gr.themes.GoogleFont("JetBrains Mono", weights=(400, 600)), "ui-monospace", "monospace"),
).set(
    body_background_fill="*neutral_50",
    body_background_fill_dark="*neutral_950",
    body_text_color="*neutral_800",
    body_text_color_dark="*neutral_100",
    body_text_color_subdued="*neutral_500",
    body_text_color_subdued_dark="*neutral_400",
    background_fill_secondary="*neutral_100",
    background_fill_secondary_dark="*neutral_900",
    block_background_fill="white",
    block_background_fill_dark="*neutral_900",
    block_border_width="1px",
    block_border_color="*neutral_200",
    block_border_color_dark="*neutral_800",
    block_shadow="none",
    block_shadow_dark="none",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color="*neutral_500",
    block_label_text_color_dark="*neutral_400",
    block_label_text_size="*text_xs",
    block_label_border_width="0px",
    block_title_text_weight="600",
    panel_background_fill="*neutral_100",
    panel_background_fill_dark="*neutral_900",
    panel_border_color="*neutral_200",
    panel_border_color_dark="*neutral_800",
    input_background_fill="*neutral_50",
    input_background_fill_dark="*neutral_950",
    input_border_color="*neutral_200",
    input_border_color_dark="*neutral_800",
    input_border_color_focus="*primary_500",
    input_border_color_focus_dark="*primary_500",
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_700",
    button_primary_background_fill_dark="*primary_500",
    button_primary_background_fill_hover_dark="*primary_400",
    button_primary_text_color="white",
    button_primary_text_color_dark="*neutral_950",
    button_primary_border_color="*primary_600",
    button_primary_border_color_dark="*primary_500",
    button_secondary_background_fill="white",
    button_secondary_background_fill_hover="*neutral_100",
    button_secondary_background_fill_dark="*neutral_900",
    button_secondary_background_fill_hover_dark="*neutral_800",
    button_secondary_border_color="*neutral_300",
    button_secondary_border_color_dark="*neutral_700",
    button_secondary_text_color="*neutral_800",
    button_secondary_text_color_dark="*neutral_100",
    color_accent="*primary_600",
    color_accent_soft="*primary_50",
    color_accent_soft_dark="*primary_950",
    border_color_accent="*primary_500",
    slider_color="*primary_600",
    slider_color_dark="*primary_500",
    checkbox_background_color_selected="*primary_600",
    checkbox_background_color_selected_dark="*primary_500",
    checkbox_border_color_selected="*primary_600",
    checkbox_border_color_selected_dark="*primary_500",
    link_text_color="*primary_700",
    link_text_color_dark="*primary_300",
    link_text_color_hover="*primary_600",
    link_text_color_hover_dark="*primary_200",
    loader_color="*primary_500",
    section_header_text_weight="600",
)

CSS = """
/* full width up to 1320px on every tab (without width, the container shrinks to the widest label of the open tab) */
.gradio-container { width: 100% !important; max-width: 1320px !important; margin: 0 auto !important; }

/* brand bar */
.sl-brand { display: flex; align-items: center; gap: 14px; padding: 14px 2px 12px;
            border-bottom: 1px solid var(--border-color-primary); }
.sl-mark { width: 28px; height: 28px; border-radius: 50%; flex: none;
           background: radial-gradient(circle at 36% 34%, #ffc4aa 0, #ec5b2a 42%, #702815 100%);
           box-shadow: 0 0 0 3px var(--color-accent-soft), 0 0 24px rgba(236, 91, 42, .45); }
.sl-brand-name { font-size: 20px; font-weight: 700; letter-spacing: -0.015em; line-height: 1.1; }
.sl-brand-sub, .sl-chip, .sl-label { font-family: var(--font-mono); text-transform: uppercase; letter-spacing: .1em; }
.sl-brand-sub { font-size: 11px; color: var(--body-text-color-subdued); }

/* tool header: one line, then chips */
.sl-tool { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; padding: 6px 2px 0; }
.sl-tool-title { font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }
.sl-tool-summary { color: var(--body-text-color-subdued); flex: 1 1 320px; }
.sl-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.sl-chip { font-size: 10.5px; padding: 2px 8px; border-radius: 999px; white-space: nowrap;
           border: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued); }
.sl-chip.sl-accent { border-color: var(--color-accent); color: var(--color-accent); }
.sl-chip.sl-warn { border-color: #b7791f; color: #b7791f; }

/* small section label */
.sl-label { font-size: 11px; color: var(--body-text-color-subdued); margin: 8px 2px 0; }

/* result strip (Gradio puts the class on the block and on its inner .prose: style the block, reset the inner one) */
.block.sl-status { font-family: var(--font-mono); font-size: 12.5px; line-height: 1.5; min-height: 2.2em;
                   padding: 6px 12px !important; border: 0 !important; border-left: 3px solid var(--color-accent) !important;
                   background: var(--background-fill-secondary) !important; border-radius: 0 6px 6px 0 !important; }
.prose.sl-status { border: 0 !important; background: transparent !important; padding: 0 !important; }
.sl-status p { margin: 0 !important; font-family: var(--font-mono); }

/* a note under a choice: small, muted, never on a panel */
.block.sl-note { padding: 0 4px !important; border: 0 !important; background: transparent !important; }
.sl-note p { margin: 0 !important; font-size: 13px; color: var(--body-text-color-subdued); }
.sl-note code { font-family: var(--font-mono); font-size: 12px; }

/* a multi-line status box (the Qwen-Image tab): mono like the result strip */
.sl-statusbox textarea { font-family: var(--font-mono) !important; font-size: 12.5px !important; }

/* tool groups (tabs/layout.py): the outer tabs are the lab's sections, the inner tabs its tools */
.sl-groups > .tab-wrapper button[role="tab"] { font-size: 15px; font-weight: 700; letter-spacing: -0.01em; }
.sl-tools > .tab-wrapper button[role="tab"] { font-family: var(--font-mono); font-size: 12px; letter-spacing: .04em; }
.sl-tools > .tab-wrapper { border-bottom-style: dashed; }

/* the main action of a tool */
.sl-run { min-height: 46px; font-size: 15px !important; font-weight: 700 !important; }
footer { opacity: .7; }
"""


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def brand_bar(subtitle: str = TAGLINE) -> gr.HTML:
    """The page header: the safelight mark, the lab's name and a one-line subtitle."""
    return gr.HTML(
        f'<div class="sl-brand"><div class="sl-mark"></div><div>'
        f'<div class="sl-brand-name">{_esc(BRAND)}</div><div class="sl-brand-sub">{_esc(subtitle)}</div>'
        f"</div></div>",
        container=False, padding=False)


def chips_html(chips) -> str:
    """Chips: plain strings, or (text, kind) pairs with kind "accent" or "warn"."""
    out = []
    for chip in chips or ():
        text, kind = chip if isinstance(chip, (tuple, list)) else (chip, "")
        cls = f"sl-chip sl-{kind}" if kind else "sl-chip"
        out.append(f'<span class="{cls}">{_esc(text)}</span>')
    return f'<span class="sl-chips">{"".join(out)}</span>' if out else ""


def tool_header(title: str, summary: str, chips=(), details: str | None = None):
    """The top of every tool tab: title, one-line summary and chips on one line; details in a closed section."""
    gr.HTML(f'<div class="sl-tool"><span class="sl-tool-title">{_esc(title)}</span>'
            f'<span class="sl-tool-summary">{_esc(summary)}</span>{chips_html(chips)}</div>',
            container=False, padding=False)
    if details:
        with gr.Accordion("Details", open=False):
            gr.Markdown(details)


def label(text: str) -> gr.HTML:
    """A small mono section label (use instead of Markdown headings inside a tool)."""
    return gr.HTML(f'<div class="sl-label">{_esc(text)}</div>', container=False, padding=False)


def status(value: str = "Ready.") -> gr.Markdown:
    """The result strip: one line that says what the tool did (model | what it found | time)."""
    return gr.Markdown(value, elem_classes=["sl-status"])


def note(value: str = "") -> gr.Markdown:
    """A small muted note under a choice (what the chosen model does). Put it outside gr.Group."""
    return gr.Markdown(value, elem_classes=["sl-note"])


def send_row(targets) -> dict:
    """Under a generated image: "Send this image to" and one small button per tab that takes an image.

    targets: [(tab_id, label)]. Returns {tab_id: button}; the app wires each button to that tab's image input."""
    if not targets:
        return {}
    label("Send this image to")
    with gr.Row():
        return {tab_id: gr.Button(text, size="sm", variant="secondary") for tab_id, text in targets}


def run_button(text: str) -> gr.Button:
    """The one primary button of a tool: the action that runs the model."""
    return gr.Button(text, variant="primary", elem_classes=["sl-run"])
