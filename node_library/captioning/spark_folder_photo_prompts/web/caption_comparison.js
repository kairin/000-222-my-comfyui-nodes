export const comparisonMarkup = [
  '<style>',
  '.spark-caption-comparison:not([hidden]) { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; flex:none; margin-block:6px }',
  '.spark-caption-comparison article { min-width:0 }',
  '.spark-caption-comparison pre { max-height:175px; overflow:auto; margin-block:4px 0; white-space:pre-wrap; overflow-wrap:anywhere }',
  '</style>',
  '<div class="spark-caption-comparison" data-comparison hidden>',
  '<article><strong>First caption</strong><pre data-draft aria-label="First caption"></pre></article>',
  '<article><strong data-final-label>Refined caption</strong><pre data-revision aria-label="Saved caption"></pre></article>',
  '</div>',
  '<p data-refinement-error hidden></p>',
].join("");

export function renderCaptionComparison(container, caption, entry) {
  const comparison = container.querySelector("[data-comparison]");
  const error = container.querySelector("[data-refinement-error]");
  const compared = entry?.draft_caption != null;
  caption.hidden = compared;
  comparison.hidden = !compared;
  error.hidden = !entry?.refinement_error;
  if (compared) {
    comparison.querySelector("[data-draft]").textContent = entry.draft_caption;
    comparison.querySelector("[data-revision]").textContent = entry.caption;
    comparison.querySelector("[data-final-label]").textContent = entry.refinement_error
      ? "Saved first caption"
      : "Refined caption";
  }
  error.textContent = entry?.refinement_error ? "Refinement failed: " + entry.refinement_error : "";
}
