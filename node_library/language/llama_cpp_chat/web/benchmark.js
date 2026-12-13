import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

function addCopyButton(node) {
  let latest = "";
  const original = node.onExecuted;
  node.onExecuted = function (message, ...args) {
    const result = original?.call(this, message, ...args);
    const value = message?.text;
    latest = Array.isArray(value) ? value.join("\n") : (value || "");
    return result;
  };
  const button = node.addWidget("button", "Copy result", null, async () => {
    if (!latest) { button.name = "Run the workflow first"; return; }
    try {
      await navigator.clipboard.writeText(latest);
      button.name = "Copied";
    } catch {
      button.name = "Copy unavailable in this browser";
    }
    setTimeout(() => { button.name = "Copy result"; app.graph.setDirtyCanvas(true, true); }, 2200);
    app.graph.setDirtyCanvas(true, true);
  }, { serialize: false });
}

function syncModelRow(control, widget, model = widget.value) {
  if (!control.properties?.syncBenchmarkRows) return;
  const slot = control.outputs.findIndex(output => output.name === widget.name);
  if (slot === -1) return;

  for (const row of control.getOutputNodes(slot) || []) {
    if (row.comfyClass !== "LlamaCppChat") continue;
    const inputSlot = row.inputs.findIndex(input => input.name === "benchmark_model");
    const link = inputSlot === -1 ? null : row.getInputLink(inputSlot);
    if (link?.origin_id !== control.id || link.origin_slot !== slot) continue;

    const modelWidget = row.widgets.find(widget => widget.name === "model");
    if (!modelWidget) continue;
    if (model !== "Skip" && modelWidget.options.values.includes(model)) {
      modelWidget.value = model;
    }
    modelWidget.disabled = true;
    row.title = `Row ${widget.name.slice(-1)} · ${model}`;
  }
  control.graph?.setDirtyCanvas(true, true);
}

function addModelControls(node) {
  const selectors = (node.widgets || []).filter(widget => /^row_[1-4]$/.test(widget.name));
  for (const widget of selectors) {
    const original = widget.callback;
    widget.callback = function (value, ...args) {
      const result = original?.call(this, value, ...args);
      syncModelRow(node, widget, value);
      return result;
    };
  }
  const status = document.createElement("div");
  status.style.cssText = "padding:10px;color:var(--input-text,#ddd);font:12px sans-serif;line-height:1.4;white-space:normal";
  status.textContent = "Checking llama.cpp models…";
  const panel = node.addDOMWidget("router_status", "div", status, { serialize: false });
  panel.computeSize = () => [300, 55];
  async function refresh() {
    status.textContent = "Checking llama.cpp models…";
    try {
      const response = await api.fetchApi("/llama-benchmark/models");
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Router unavailable");
      const models = data.models;
      const ids = ["Skip", ...models.map(model => model.id)];
      for (const widget of selectors) {
        widget.options.values = ids;
        syncModelRow(node, widget);
      }
      const loaded = models.filter(model => model.status === "loaded").map(model => model.id);
      const loading = models.filter(model => model.status === "loading").map(model => model.id);
      status.textContent = `Available: ${models.length} · Loaded: ${loaded.join(", ") || "none"}${loading.length ? ` · Loading: ${loading.join(", ")}` : ""}`;
      app.graph.setDirtyCanvas(true, true);
    } catch (error) {
      status.textContent = `Router status unavailable: ${error.message}`;
    }
  }
  node.addWidget("button", "Refresh models and status", null, refresh, { serialize: false });
  refresh();
}

app.registerExtension({
  name: "llama_cpp_chat.benchmark_panels",
  afterConfigureGraph(_missing, _app, context) {
    const graph = context?.graph ?? app.graph;
    for (const node of graph.findNodesByType("LlamaCppBenchmarkControl")) {
      for (const widget of node.widgets || []) {
        if (/^row_[1-4]$/.test(widget.name)) syncModelRow(node, widget);
      }
    }
  },
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name === "ShowText|pysssss") {
      const configure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function (...args) {
        const result = configure?.apply(this, args);
        if (this.properties?.llamaBenchmark && !this._llamaCopyButton) {
          this._llamaCopyButton = true;
          addCopyButton(this);
        }
        return result;
      };
      return;
    }
    if (!["LlamaCppBenchmarkControl", "LlamaCppModelTiming"].includes(nodeData.name)) return;
    const original = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = original?.apply(this, args);
      if (nodeData.name === "LlamaCppBenchmarkControl") addModelControls(this);
      else addCopyButton(this);
      return result;
    };
  },
});
