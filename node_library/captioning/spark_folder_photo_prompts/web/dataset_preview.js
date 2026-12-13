import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { comparisonMarkup, renderCaptionComparison } from "./caption_comparison.js";

const previewLimit = 24;

function addDatasetPreview(node) {
  const panel = document.createElement("section");
  panel.className = "spark-dataset-preview";
  panel.innerHTML = [
    '<style>',
    '.spark-dataset-preview { display:flex; flex-direction:column; height:100%; gap:8px; overflow:auto; box-sizing:border-box; padding:6px; font-size:13px; color:var(--input-text,#eee) }',
    '.spark-dataset-preview img { display:block; max-width:100%; max-height:190px; width:auto; height:auto; border-radius:4px }',
    '.spark-dataset-preview [data-input] { align-self:flex-start; flex:0 0 auto; object-fit:contain }',
    '.spark-dataset-preview img[hidden] { display:none }',
    '.spark-dataset-preview p { margin:2px 0; overflow-wrap:anywhere }',
    '.spark-dataset-preview .pair { display:flex; align-items:flex-start; gap:9px }',
    '.spark-dataset-preview .frame { position:relative; width:fit-content; max-width:48%; flex-shrink:0 }',
    '.spark-dataset-preview .box { position:absolute; box-sizing:border-box; border:2px solid #7bf3ac; border-radius:2px; pointer-events:none; box-shadow:0 0 0 1px #0007 }',
    '.spark-dataset-preview .box.text { border-color:#7bdaff }',
    '.spark-dataset-preview pre { flex:1; min-width:0; margin:0; white-space:pre-wrap; overflow:auto; max-height:195px; overflow-wrap:anywhere; font:inherit; line-height:1.4 }',
    '.spark-dataset-preview nav { display:flex; gap:.4rem }',
    '.spark-dataset-preview button { border:1px solid var(--border-color,#555); border-radius:4px; padding:4px 8px; color:inherit; background:var(--comfy-input-bg,#252525) }',
    '.spark-dataset-preview button:disabled { opacity:.45 }',
    '</style>',
    '<strong>Input photo</strong><p data-input-label>Queue the workflow to preview the photos.</p>',
    '<img data-input alt="Current input photo" hidden>',
    '<strong>Image and saved caption</strong><p data-pair-label>Waiting for a caption.</p>',
    '<div class="pair"><div class="frame" data-pair-frame><img data-pair alt="Captioned photo" hidden></div><pre data-caption></pre></div>',
    comparisonMarkup,
    '<section data-observations hidden><strong>Detected placeholders</strong><pre data-observed></pre></section>',
    '<nav><button type="button" data-previous>Previous</button><button type="button" data-next>Next</button><button type="button" data-latest>Follow latest</button></nav>',
    '<strong>Run report</strong><pre data-report></pre>',
  ].join("");
  node.addDOMWidget("dataset_preview", "custom", panel, {
    serialize: false,
    hideInPanel: true,
    getMinHeight: () => 595,
  });

  const inputImage = panel.querySelector("[data-input]");
  const inputLabel = panel.querySelector("[data-input-label]");
  const pairFrame = panel.querySelector("[data-pair-frame]");
  const pairImage = panel.querySelector("[data-pair]");
  const pairLabel = panel.querySelector("[data-pair-label]");
  const caption = panel.querySelector("[data-caption]");
  const observations = panel.querySelector("[data-observations]");
  const observed = panel.querySelector("[data-observed]");
  const report = panel.querySelector("[data-report]");
  const previous = panel.querySelector("[data-previous]");
  const next = panel.querySelector("[data-next]");
  const latest = panel.querySelector("[data-latest]");
  let entries = [];
  let index = -1;
  let followLatest = true;

  function showImage(image, thumbnail) {
    image.hidden = !thumbnail;
    if (thumbnail) image.src = "data:image/jpeg;base64," + thumbnail;
    else image.removeAttribute("src");
  }

  function drawBoxes(entry) {
    pairFrame.querySelectorAll(".box").forEach((box) => box.remove());
    if (!entry?.file.endsWith(".json")) return;
    try {
      const data = JSON.parse(entry.caption);
      const regions = (data.compositional_deconstruction ?? data).elements;
      if (!Array.isArray(regions)) return;
      for (const {bbox, type} of regions) {
        if (!Array.isArray(bbox) || bbox.length !== 4) continue;
        const [left, top, right, bottom] = bbox;
        const box = document.createElement("span");
        box.className = type === "text" ? "box text" : "box";
        Object.assign(box.style, {
          left: left / 10 + "%", top: top / 10 + "%",
          width: (right - left) / 10 + "%", height: (bottom - top) / 10 + "%",
        });
        pairFrame.append(box);
      }
    } catch {
      // The saved caption remains visible even if it has no usable regions.
    }
  }

  function renderPair() {
    const entry = entries[index];
    pairLabel.textContent = entry ? entry.photo + " → " + entry.file : "Waiting for a caption.";
    showImage(pairImage, entry?.thumbnail);
    caption.textContent = entry?.caption ?? "";
    renderCaptionComparison(panel, caption, entry);
    const fields = Object.entries(entry?.observed ?? {});
    observations.hidden = !fields.length;
    observed.textContent = fields.map(([name, value]) => name + ": " + value).join("\n");
    drawBoxes(entry);
    previous.disabled = index <= 0;
    next.disabled = index >= entries.length - 1;
    latest.disabled = followLatest;
  }

  previous.addEventListener("click", () => {
    followLatest = false;
    index -= 1;
    renderPair();
  });
  next.addEventListener("click", () => {
    index += 1;
    renderPair();
  });
  latest.addEventListener("click", () => {
    followLatest = true;
    index = entries.length - 1;
    renderPair();
  });

  const relevant = (detail) => app.graph.getNodeById(node.id) === node
    && String(node.getInputNode(0)?.id) === String(detail.node);

  function receiveSource({detail}) {
    if (!relevant(detail)) return;
    inputLabel.textContent = "Photo " + detail.position + " · " + detail.photo;
    showImage(inputImage, detail.thumbnail);
  }

  function receiveCaption({detail}) {
    if (!relevant(detail)) return;
    if (detail.reset) {
      entries = [];
      index = -1;
      followLatest = true;
      inputLabel.textContent = "Waiting for an input photo.";
      showImage(inputImage);
      report.textContent = "";
    } else {
      entries.push(detail);
      if (entries.length > previewLimit) {
        entries.shift();
        index = Math.max(0, index - 1);
      }
      if (followLatest) index = entries.length - 1;
    }
    renderPair();
  }

  const onExecuted = node.onExecuted;
  node.onExecuted = function (output, ...args) {
    report.textContent = output.text?.join("\n") ?? "";
    return onExecuted?.call(this, output, ...args);
  };
  const onRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    api.removeEventListener("spark.caption_source", receiveSource);
    api.removeEventListener("spark.caption_preview", receiveCaption);
    return onRemoved?.apply(this, args);
  };
  api.addEventListener("spark.caption_source", receiveSource);
  api.addEventListener("spark.caption_preview", receiveCaption);
  renderPair();
}

app.registerExtension({
  name: "Spark.CaptionDatasetPreview",
  nodeCreated(node) {
    if (node.comfyClass === "SparkCaptionCanvasPreview" || node.type === "SparkCaptionCanvasPreview") {
      addDatasetPreview(node);
    }
  },
});
