import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const inherit = "Use dashboard default";
const controls = new Map([
  ["KreaLocalPrompt", /^model$/],
  ["KreaDescribeFiveImages", /^model$/],
  ["LlamaCppChat", /^model$/],
  ["SparkLlamaModel", /^model$/],
  ["SparkPromptModels", /^(default|description|enhancement|final)_model$/],
  ["SeedreamStudiesModels", /^(default_model|reference_\d+|final_prompt)$/],
  ["LlamaCppBenchmarkControl", /^row_[1-4]$/],
]);
const renderers = new WeakMap();
let pending;

async function readInventory() {
  const response = await api.fetchApi("/llama-benchmark/models", { cache: "no-store" });
  if (!response.ok) throw new Error("Router unavailable");
  const { models, vision_models } = await response.json();
  if (!Array.isArray(models) || models.some(m => !m || typeof m.id !== "string" || !m.id)
      || !Array.isArray(vision_models)) throw new Error("Invalid router inventory");
  const ids = [...new Set(models.map(m => m.id))].sort();
  const vision = ids.filter(id => vision_models.includes(id));
  const byStatus = state => models.filter(m => m.status === state).map(m => m.id).join(", ");
  const loading = byStatus("loading");
  const summary = `Available: ${ids.length} · Loaded: ${byStatus("loaded") || "none"}`
    + (loading ? ` · Loading: ${loading}` : "");
  return { ids, vision, summary };
}

function selected(node, name) {
  const value = node.widgets?.find(w => w.name === name)?.value;
  return value === inherit ? node.widgets.find(w => w.name === "default_model")?.value : value;
}

function linkedSelection(node) {
  const slot = node.inputs?.findIndex(i => i.link != null && ["model_override", "benchmark_model"].includes(i.name));
  if (slot == null || slot < 0) return null;
  const source = node.getInputNode?.(slot);
  const index = node.getInputLink?.(slot)?.origin_slot;
  const key = source?.comfyClass === "SparkPromptModels"
    ? ["description_model", "enhancement_model", "final_model"][index]
    : source?.outputs?.[index]?.name;
  return { value: source && key ? selected(source, key) : undefined };
}

function renderGraph(node, update) {
  const nodes = new Set([node, ...(node.graph?._nodes || [])]);
  for (const target of nodes) renderers.get(target)?.(update);
  node.graph?.setDirtyCanvas(true, true);
}

function addRefresh(node, type) {
  const fields = node.widgets?.filter(w => controls.get(type).test(w.name));
  if (!fields?.length || renderers.has(node)) return;
  const status = document.createElement("div");
  status.setAttribute("role", "status");
  status.style.cssText = "padding:6px;overflow:auto;overflow-wrap:anywhere;color:var(--input-text,#ddd);font:12px/1.4 sans-serif";
  status.textContent = "Checking Spark models…";
  const panel = node.addDOMWidget("router_status", "div", status, { serialize: false });
  panel.computeSize = () => [300, type === "SparkPromptModels" ? 84 : 55];
  let inventory;
  let stale = false;

  renderers.set(node, update => {
    if (update !== undefined) {
      stale = update === null;
      if (!stale) inventory = update;
    }
    const messages = stale ? ["Stale inventory. Check the router and refresh models."] : [];
    if (inventory) {
      const { ids, vision, summary } = inventory;
      const image = type === "KreaDescribeFiveImages" || node.inputs?.some(i => i.name === "image" && i.link != null);
      for (const field of fields) {
        const key = field.name;
        const needsVision = image || key.startsWith("reference_") || key === "description_model";
        const choices = [...(needsVision ? vision : ids)];
        const benchmark = key.startsWith("row_");
        if (benchmark) choices.unshift("Skip");
        else if (key !== "default_model" && key !== "model") choices.unshift(inherit);
        if (type === "SparkLlamaModel" && ids.includes("inkling-2-mini-uncensored-q4")) choices.push("inkling-2-mini");
        // Missing IDs remain in saved widget values, never in the list of valid choices.
        field.options.values = choices;
        const linked = key === "model" && linkedSelection(node);
        const id = linked ? linked.value : selected(node, key);
        if (linked && !id) {
          messages.push("Model supplied by connected input");
          continue;
        }
        if ((benchmark || linked) && id === "Skip") continue;
        if (!ids.includes(id) && !choices.includes(id)) messages.push(`${key} · Missing model: ${id}`);
        else if (needsVision && !vision.includes(id)) messages.push(`${key} · Vision unverified: ${id}`);
        else if (linked || type === "SparkPromptModels" && key !== "default_model") messages.push(`${key} · ${id}`);
      }
      if (type === "LlamaCppBenchmarkControl") messages.push(summary);
      if (!messages.length) messages.push(`${ids.length} models · ${vision.length} verified for images`);
    }
    if (messages.length) status.textContent = messages.join(" · ");
  });

  for (const field of fields) {
    const callback = field.callback;
    field.callback = function (...args) {
      const result = callback?.apply(this, args);
      renderGraph(node);
      return result;
    };
  }
  async function refresh(wholeGraph) {
    // Nodes created together share the same read, including when the router is offline.
    if (!pending) pending = readInventory().catch(() => null).finally(() => { pending = undefined; });
    const update = await pending;
    if (wholeGraph) renderGraph(node, update);
    else renderers.get(node)(update);
  }
  node.addWidget("button", "Refresh models", null, () => refresh(true), { serialize: false });
  refresh(false);
}

app.registerExtension({
  name: "llama_cpp_chat.model_dropdown_refresh",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!controls.has(nodeData.name)) return;
    const original = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = original?.apply(this, args);
      addRefresh(this, nodeData.name);
      return result;
    };
    for (const event of ["onConnectionsChange", "onConfigure"]) {
      const prior = nodeType.prototype[event];
      nodeType.prototype[event] = function (...args) {
        const result = prior?.apply(this, args);
        queueMicrotask(() => renderers.get(this)?.());
        return result;
      };
    }
  },
});
