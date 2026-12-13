import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
  name: "llama.prompt.presets",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "LlamaPromptPresets") return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = onCreated?.apply(this, args);
      const node = this;
      const selector = node.widgets.find((widget) => widget.name === "preset");
      const preview = document.createElement("textarea");
      preview.readOnly = true;
      preview.placeholder = "Loading preset preview…";
      preview.style.cssText = "width:100%;height:100%;min-height:260px;resize:none;box-sizing:border-box;padding:10px;line-height:1.45;white-space:pre-wrap;background:var(--comfy-input-bg,#222);color:var(--input-text,#ddd);border:1px solid var(--border-color,#555);border-radius:4px";
      const panel = node.addDOMWidget("preset_preview", "textarea", preview, { serialize: false });
      panel.computeSize = (width) => [width, 300];
      node.setSize([Math.max(node.size[0], 420), Math.max(node.size[1], 410)]);
      let presets = null;
      const showPreset = () => {
        const selected = presets?.[selector.value];
        if (selected) preview.value = `PROMPT\n${selected.prompt}\n\nINSTRUCTIONS\n${selected.instructions}\n\nConnected text appears here after running. Connect images directly to llama.cpp Chat.`;
        node.setDirtyCanvas(true, true);
      };
      const callback = selector.callback;
      selector.callback = function (...values) {
        const value = callback?.apply(this, values);
        showPreset();
        return value;
      };
      api.fetchApi("/llama-prompt-presets")
        .then((response) => {
          if (!response.ok) throw new Error("Preset preview unavailable");
          return response.json();
        })
        .then((data) => { presets = data; showPreset(); })
        .catch(() => { preview.value = "Preset preview unavailable. Restart ComfyUI and refresh the page."; });
      const onExecuted = node.onExecuted;
      node.onExecuted = function (message, ...rest) {
        const value = onExecuted?.call(this, message, ...rest);
        if (message?.text?.length >= 2) {
          preview.value = `PROMPT\n${message.text[0]}\n\nINSTRUCTIONS\n${message.text[1]}`;
        }
        return value;
      };
      return result;
    };
  },
});
