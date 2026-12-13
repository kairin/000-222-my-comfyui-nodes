import {app} from "../../scripts/app.js";
import {syncProviderModes} from "./provider.js";

const originalMode = "seedreamFlowResumeMode";
const bypass = 4;
const installed = new WeakSet();
const wrapped = new WeakSet();

function syncFlowModes(control) {
  const graph = control.graph;
  if (!graph || graph._is_configuring) return;
  let changed = false;
  for (const [outputId, memberIds] of Object.entries(control.properties.seedreamFlowMembers)) {
    const output = graph.getNodeById(outputId);
    if (!output) continue;
    for (const id of memberIds) {
      const node = graph.getNodeById(id);
      if (!node) continue;
      const properties = node.properties ??= {};
      if (output.mode === 0) {
        if (!Object.hasOwn(properties, originalMode)) continue;
        node.mode = properties[originalMode];
        delete properties[originalMode];
      } else {
        if (node.mode === bypass) continue;
        properties[originalMode] = node.mode;
        node.mode = bypass;
      }
      changed = true;
    }
  }
  for (const node of graph._nodes) {
    const id = node.properties?.seedreamFlowSwitch;
    if (id == null) continue;
    const output = graph.getNodeById(id);
    const toggle = node.widgets?.find(widget => widget.name === "value");
    if (output && toggle) toggle.value = output.mode === 0;
  }
  syncProviderModes(graph);
  if (changed) graph.setDirtyCanvas(true, true);
}

function attach(control) {
  if (!control.properties?.seedreamFlowMembers || installed.has(control)) return;
  installed.add(control);
  const stabilize = control.handleLinkedNodesStabilization;
  if (typeof stabilize !== "function") return;
  control.handleLinkedNodesStabilization = function (...args) {
    const value = stabilize.apply(this, args);
    for (const widget of this.widgets ?? []) {
      const change = widget.doModeChange;
      if (typeof change !== "function" || wrapped.has(change)) continue;
      widget.doModeChange = (...params) => {
        const result = change.apply(widget, params);
        syncFlowModes(this);
        return result;
      };
      wrapped.add(widget.doModeChange);
    }
    return value;
  };
  syncFlowModes(control);
}

function attachSwitch(node) {
  const id = node.properties?.seedreamFlowSwitch;
  const toggle = node.widgets?.find(widget => widget.name === "value");
  if (id == null || !toggle || installed.has(node)) return;
  installed.add(node);
  const callback = toggle.callback;
  toggle.callback = function (value, ...args) {
    const result = callback?.call(this, value, ...args);
    const graph = node.graph;
    const output = graph?.getNodeById(id);
    const controller = graph?._nodes.find(item => item.properties?.seedreamFlowMembers?.[id]);
    if (output && controller) {
      output.mode = value ? 0 : 2;
      syncFlowModes(controller);
    }
    return result;
  };
}

app.registerExtension({
  name: "seedream.edit.flow-bypass",
  loadedGraphNode(node) {
    attach(node);
    attachSwitch(node);
  },
  afterConfigureGraph() {
    for (const node of app.graph._nodes) {
      attach(node);
      attachSwitch(node);
    }
  },
});
