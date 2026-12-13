import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

function element(tag, text) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  return el;
}

function viewUrl(params) {
  return api.apiURL("/view?" + new URLSearchParams(params).toString());
}

app.registerExtension({
  name: "Spark.KandinskyBatchResults",
  nodeCreated(node) {
    if (node.comfyClass !== "SparkKandinskyBatchResults" && node.type !== "SparkKandinskyBatchResults") return;
    const panel = element("section");
    panel.className = "spark-kandinsky-gallery";
    const css = element("style", [
      ".spark-kandinsky-gallery{box-sizing:border-box;height:100%;overflow:auto;padding:12px;color:var(--input-text,#eee)}",
      ".spark-kandinsky-gallery pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}",
      ".spark-kandinsky-gallery .spark-tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(145px,1fr));gap:12px;padding-top:8px}",
      ".spark-kandinsky-gallery figure{margin:0;min-width:0;overflow-wrap:anywhere}",
      ".spark-kandinsky-gallery img{width:100%;height:145px;object-fit:contain;background:#161616;border-radius:4px;display:block}",
      ".spark-kandinsky-gallery figcaption{font-size:12px;line-height:1.35;padding:4px 0}",
    ].join(""));
    const status = element("p", "Queue a batch to see the results here.");
    status.setAttribute("role", "status");
    const details = element("details");
    const report = element("pre");
    details.append(element("summary", "Batch report"), report);
    details.hidden = true;
    const photos = element("div");
    photos.className = "spark-tiles";
    panel.append(css, status, details, photos);
    panel.addEventListener("wheel", (event) => event.stopPropagation(), { passive: true });
    node.addDOMWidget("kandinsky_batch_results", "custom", panel, {
      serialize: false, hideInPanel: true, getMinHeight: () => 390,
    });

    async function load(run) {
      if (!/^[a-f0-9]{32}$/.test(run ?? "")) return;
      const ref = { type: "temp", subfolder: "spark-kandinsky-results/" + run };
      status.textContent = "Loading batch results…";
      try {
        const url = viewUrl({ ...ref, filename: "results.json" });
        const res = await fetch(url, { cache: "no-store" });
        if (!res.ok) throw new Error(String(res.status));
        const data = await res.json();
        if (node.properties?.sparkKandinskyRun !== run) return;
        const cards = document.createDocumentFragment();
        for (const entry of data.entries) {
          const card = element("figure");
          const image = element("img");
          image.loading = "lazy";
          image.alt = entry.name;
          image.src = viewUrl({ ...ref, filename: entry.thumbnail });
          if (entry.view) {
            const link = element("a");
            link.href = viewUrl(entry.view);
            link.target = "_blank";
            link.rel = "noopener";
            link.append(image);
            card.append(link);
          } else {
            card.append(image);
          }
          card.append(element("figcaption", entry.name + " · " + entry.width + " × " + entry.height));
          cards.append(card);
        }
        const updated = data.entries.filter((entry) => entry.saved).length;
        status.textContent = data.entries.length + " images · " + updated + " saved in this run";
        details.hidden = false;
        report.textContent = data.report;
        photos.replaceChildren(cards);
      } catch {
        if (node.properties?.sparkKandinskyRun !== run) return;
        details.hidden = true;
        photos.replaceChildren();
        status.textContent = "The batch gallery is unavailable. Saved images are in the selected destination.";
      }
    }

    const onExecuted = node.onExecuted;
    node.onExecuted = function (output, ...args) {
      const run = output?.kandinsky_batch?.[0];
      if (run) {
        node.properties ??= {};
        node.properties.sparkKandinskyRun = run;
        void load(run);
      }
      return onExecuted?.call(this, output, ...args);
    };
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const result = onConfigure?.apply(this, args);
      void load(node.properties?.sparkKandinskyRun);
      return result;
    };
  },
});
