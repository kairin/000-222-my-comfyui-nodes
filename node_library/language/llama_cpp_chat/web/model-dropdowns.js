import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
  name: "llama_cpp_chat.model_dropdown_refresh",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!["LlamaCppChat", "SparkLlamaModel"].includes(nodeData.name)) return;
    const original = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = original?.apply(this, args);
      const widget = this.widgets?.find((item) => item.name === "model");
      if (!widget) return result;
      const refresh = async () => {
        try {
          const response = await api.fetchApi("/llama-benchmark/models");
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          const data = await response.json();
          const ids = data.models.map((model) => model.id).sort();
          if (!ids.length) throw new Error("No models available");
          if (widget.value && !ids.includes(widget.value)) ids.unshift(widget.value);
          widget.options.values = ids;
          this.graph?.setDirtyCanvas(true, true);
        } catch (error) {
          console.warn("Could not refresh llama.cpp models:", error);
        }
      };
      this.addWidget("button", "Refresh models", null, refresh, { serialize: false });
      refresh();
      return result;
    };
  },
});
