# Safelight: the Vision Lab design

Safelight is the lab's own look, the same in every tab and in every app that uses these tabs (this Space, the
Qwen-Image Colab app). It is named after a darkroom's safelight: one warm vermilion light in a dim, quiet room. The
tools sort, judge and mark up images, so the interface stays calm and the images carry the color.

The code is `ui_style.py` (theme, CSS, helpers). Tool code uses the helpers and never sets its own colors or CSS.

## Tokens

| Token | Light | Dark | Use |
|---|---|---|---|
| Accent (safelight) | `#cf441b` (c600) | `#ec5b2a` (c500) | primary button, selected tab, slider, checks, links, the result strip's edge |
| Page | `#faf8f4` (paper 50) | `#141210` (paper 950) | body background |
| Block | white | `#1f1c19` (paper 900) | inputs and outputs |
| Border | `#e6e1d6` (paper 200) | `#2e2a25` (paper 800) | 1 px on every block, no shadows |
| Text / muted | paper 800 / paper 500 | paper 100 / paper 400 | body / labels, notes, summaries |
| Warning chip | `#b7791f` | `#b7791f` | license limits (non-commercial, AGPL) |

Contrast: white on c600 is 4.9:1; ink on c500 (dark mode) is 5.9:1.

Type: **Manrope** (400/600/700) for text; **JetBrains Mono** for chips, labels, the brand subtitle and the result
strip. Corners are small (`radius_sm`); spacing `spacing_md`.

## Parts (in this order in every tab)

1. `tool_header(title, summary, chips, details)`: the title, a one-line summary and chips on one line, then a closed
   **Details** section with everything else (models, licenses, limits). One line first, details on demand.
2. Inputs in the left column, outputs in the right column (`gr.Row(equal_height=False)` with two `gr.Column`).
3. Choices that belong together in one `gr.Group` (radios, checkboxes); a `note()` under the group says what the
   current choice does.
4. One `run_button("...")`: the only primary (accent) button of the tab, the action that runs the model. Every other
   button is secondary.
5. `status()` under the output: one mono line, `model | what it found | seconds`.
6. Rarely changed settings in a closed `gr.Accordion("Settings")`.

Page level: `brand_bar()` once at the top (the safelight mark, "Vision Lab", a mono subtitle), then the tabs.

## Rules

- No other colors in tool code. Chips take a kind: plain, `accent`, or `warn`.
- No Markdown headings inside a tool; use `label("...")` for a small mono section label.
- No Markdown inside a `gr.Group`, and no button next to a dropdown inside a `gr.Group` (use
  `gr.Row(equal_height=True)`).
- Images are shown with `object_fit="contain"`; overlays (masks, boxes) are drawn into the image, not around it.
- Every run-button function is a public API endpoint: a clear name, type hints and a docstring (it is also an MCP
  tool). UI-only events are `api_visibility="private"`.
