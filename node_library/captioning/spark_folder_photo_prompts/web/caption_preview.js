import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { comparisonMarkup, renderCaptionComparison } from "./caption_comparison.js";

const previewLimit = 24;

function createPreview(node) {
  let entries = [];
  let index = -1;
  let followLatest = true;
  let dialog;
  let render;

  const receive = ({ detail }) => {
    if (app.graph.getNodeById(node.id) !== node || String(detail.node) !== String(node.id)) return;
    if (detail.reset) {
      entries = [];
      index = -1;
      followLatest = true;
    } else {
      entries.push(detail);
      if (entries.length > previewLimit) {
        entries.shift();
        index = Math.max(0, index - 1);
      }
      if (followLatest) index = entries.length - 1;
    }
    render?.();
  };
  api.addEventListener("spark.caption_preview", receive);

  const onRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    api.removeEventListener("spark.caption_preview", receive);
    dialog?.close();
    return onRemoved?.apply(this, args);
  };

  node.addWidget("button", "Preview captions…", null, () => {
    if (dialog?.open) return;
    dialog = document.createElement("dialog");
    dialog.className = "spark-caption-preview";
    dialog.setAttribute("aria-label", "Image and caption preview");
    dialog.innerHTML = `
      <style>
        .spark-caption-preview {
          width: min(800px, 90vw);
          padding: 1.25rem;
          border: 1px solid var(--border-color, #555);
          border-radius: 8px;
          color: var(--input-text, #eee);
          background: var(--comfy-menu-bg, #252525);
        }
        .spark-caption-preview button {
          padding: .4rem .65rem;
          border: 1px solid var(--border-color, #666);
          border-radius: 5px;
          background: var(--comfy-input-bg, #383838);
          color: inherit;
        }
        .spark-caption-preview button:disabled { opacity: .5; }
        .spark-caption-preview section {
          display: flex;
          align-items: flex-start;
          flex-wrap: wrap;
          gap: 1rem;
        }
        .spark-caption-preview img { max-width: min(340px, 100%); max-height: 45vh; }
        .spark-caption-preview pre {
          flex: 1 1 240px;
          max-height: 45vh;
          overflow: auto;
          white-space: pre-wrap;
          overflow-wrap: anywhere;
          margin: 0;
        }
        .spark-caption-preview footer { display: flex; gap: .5rem; margin-top: 1rem; flex-wrap: wrap; }
      </style>
      <h2 style="font-size:1.15rem;margin:0">Image and caption preview</h2>
      <p data-status aria-live="polite" style="overflow-wrap:anywhere"></p>
      <section>
        <img data-image hidden alt="Source photo">
        <pre data-caption></pre>
      </section>
      ${comparisonMarkup}
      <footer>
        <button type="button" data-previous>Previous</button>
        <button type="button" data-next>Next</button>
        <button type="button" data-latest>Follow latest</button>
        <button type="button" data-close style="margin-inline-start:auto">Close</button>
      </footer>
    `;
    const status = dialog.querySelector("[data-status]");
    const photo = dialog.querySelector("[data-image]");
    const caption = dialog.querySelector("[data-caption]");
    const previous = dialog.querySelector("[data-previous]");
    const next = dialog.querySelector("[data-next]");
    const latest = dialog.querySelector("[data-latest]");

    render = () => {
      const entry = entries[index];
      status.textContent = entry
        ? `Photo ${entry.position} · ${entry.photo} → ${entry.file}`
        : "Queue the workflow to see each caption as it is saved.";
      photo.hidden = !entry;
      if (entry) photo.src = `data:image/jpeg;base64,${entry.thumbnail}`;
      else photo.removeAttribute("src");
      caption.textContent = entry?.caption ?? "";
      renderCaptionComparison(dialog, caption, entry);
      previous.disabled = index <= 0;
      next.disabled = index >= entries.length - 1;
      latest.disabled = followLatest;
    };

    previous.addEventListener("click", () => {
      followLatest = false;
      index -= 1;
      render();
    });
    next.addEventListener("click", () => {
      index += 1;
      render();
    });
    latest.addEventListener("click", () => {
      followLatest = true;
      index = entries.length - 1;
      render();
    });
    dialog.querySelector("[data-close]").addEventListener("click", () => dialog.close());
    dialog.addEventListener("close", () => {
      dialog.remove();
      dialog = undefined;
      render = undefined;
    }, { once: true });

    document.body.append(dialog);
    render();
    dialog.showModal();
  }, { serialize: false });
}

app.registerExtension({
  name: "Spark.FolderPhotoPrompts.Preview",
  nodeCreated(node) {
    if (node.comfyClass === "SparkFolderPhotoPrompts" || node.type === "SparkFolderPhotoPrompts") {
      createPreview(node);
    }
  },
});
