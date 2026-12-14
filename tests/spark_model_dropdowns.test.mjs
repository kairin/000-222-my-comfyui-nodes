import test from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { setImmediate as settled } from "node:timers/promises";

// Load the real extensions with just the browser and LiteGraph surfaces they use.
const extensions = [];
const graph = { _nodes: [], setDirtyCanvas() {} };
const app = { graph, registerExtension: extension => extensions.push(extension) };
let inventory;
const requests = [];
const api = { async fetchApi(path, options) {
  requests.push([path, options?.method ?? "GET"]);
  return { ok: !!inventory, json: async () => inventory };
} };
globalThis.comfy = { app, api };
globalThis.document = { createElement: () => ({ style: {}, setAttribute() {} }) };
const hooks = registerHooks({
  resolve(specifier, context, next) {
    if (/^\.\.\/\.\.\/scripts\/(api|app)\.js$/.test(specifier)) {
      return { shortCircuit: true, url: "data:text/javascript,export const {app,api}=globalThis.comfy" };
    }
    return next(specifier, context);
  },
});
await import("../node_library/language/llama_cpp_chat/web/benchmark.js");
await import("../node_library/language/llama_cpp_chat/web/model-dropdowns.js");
hooks.deregister();

function create(type, values, inputs = []) {
  class Node {
    graph = graph;
    comfyClass = type;
    widgets = Object.entries(values).map(([name, value]) => ({ name, value, options: { values: [value] } }));
    inputs = inputs;
    addWidget(kind, name, value, callback, options) {
      assert.equal(options.serialize, false);
      this.widgets.push({ name, callback });
      return this.widgets.at(-1);
    }
    addDOMWidget(name, kind, element, options) {
      assert.equal(options.serialize, false);
      this.status = element;
      return {};
    }
    field(name) { return this.widgets.find(w => w.name === name); }
    refresh() { return this.widgets.find(w => w.name.startsWith("Refresh models")).callback(); }
  }
  for (const ext of extensions) ext.beforeRegisterNodeDef?.(Node, { name: type });
  const node = new Node();
  graph._nodes.push(node);
  node.onNodeCreated();
  return node;
}

const inherit = "Use dashboard default";
test.beforeEach(() => {
  graph._nodes.length = requests.length = 0;
  inventory = { models: [{ id: "vision", status: "loaded" }, { id: "text" }], vision_models: ["vision"] };
});

test("one read refreshes the graph, preserving defaults, overrides and benchmark skips", async () => {
  const stages = create("SparkPromptModels", { default_model: "vision", description_model: inherit,
    enhancement_model: "text", final_model: inherit });
  const studies = create("SeedreamStudiesModels", { default_model: "vision", reference_1: inherit, final_prompt: "text" });
  const control = create("LlamaCppBenchmarkControl", { row_1: "Skip", row_2: "vision" });
  await settled();
  assert.deepEqual(stages.field("description_model").options.values, [inherit, "vision"]);
  assert.deepEqual(studies.field("reference_1").options.values, [inherit, "vision"]);
  assert.match(control.status.textContent, /Loaded.*vision/);
  assert.equal(control.field("row_1").options.values[0], "Skip");
  requests.length = 0;
  inventory.models.push({ id: "added" });
  await stages.refresh();
  assert.deepEqual(requests, [["/llama-benchmark/models", "GET"]]);
  assert.ok(studies.field("final_prompt").options.values.includes("added"));
  assert.ok(control.field("row_2").options.values.includes("added"));
  assert.equal(stages.field("enhancement_model").value, "text");
  assert.equal(stages.field("final_model").value, inherit);
  assert.equal(control.field("row_1").value, "Skip");
});

test("router outage retains saved selection, removal warns, recovery clears warning", async () => {
  const node = create("KreaLocalPrompt", { model: "vision" });
  await settled();
  const model = node.field("model");
  inventory = null;
  await node.refresh();
  assert.match(node.status.textContent, /stale/i);
  assert.ok(model.options.values.includes("vision"));
  inventory = { models: [{ id: "text" }], vision_models: [] };
  await node.refresh();
  assert.equal(model.value, "vision");
  assert.deepEqual(model.options.values, ["text"]);
  assert.match(node.status.textContent, /missing.*vision/i);
  inventory.models.push({id: "vision"});
  await node.refresh();
  assert.doesNotMatch(node.status.textContent, /missing|stale/i);
});

test("image links restrict choices without rewriting a saved text selection", async () => {
  const node = create("LlamaCppChat", { model: "text" }, [{ name: "image", link: null }]);
  const five = create("KreaDescribeFiveImages", { model: "vision" });
  await settled();
  assert.deepEqual(five.field("model").options.values, ["vision"]);
  assert.ok(node.field("model").options.values.includes("text"));
  node.inputs[0].link = 0;
  node.onConnectionsChange();
  await settled();
  assert.deepEqual(node.field("model").options.values, ["vision"]);
  assert.equal(node.field("model").value, "text");
  assert.match(node.status.textContent, /vision.*text/i);
  node.inputs[0].link = null;
  node.onConnectionsChange();
  await settled();
  assert.ok(node.field("model").options.values.includes("text"));
});

test("restoring a saved dashboard and overriding a linked prompt leaves its local choice intact", async () => {
  const saved = JSON.stringify({ default_model: "vision", description_model: inherit,
    enhancement_model: "text", final_model: "vision" });
  const stages = create("SparkPromptModels", { default_model: "vision", description_model: inherit,
    enhancement_model: inherit, final_model: inherit });
  const prompt = create("KreaLocalPrompt", { model: "vision" }, [{ name: "model_override", link: 27 }]);
  prompt.getInputNode = () => stages;
  prompt.getInputLink = () => ({ origin_slot: 1 });
  await settled();
  for (const [key, value] of Object.entries(JSON.parse(saved))) stages.field(key).value = value;
  stages.onConfigure();
  prompt.onConfigure();
  await settled();
  assert.match(prompt.status.textContent, /model · text/);
  assert.equal(prompt.field("model").value, "vision");
  const middle = stages.field("enhancement_model");
  middle.value = "vision";
  middle.callback("vision");
  assert.match(prompt.status.textContent, /model · vision/);
  assert.equal(stages.field("description_model").value, inherit);
  assert.equal(stages.field("final_model").value, "vision");
  assert.equal(stages.field("default_model").value, "vision");
});

test("unknown vision support and malformed inventory do not enable image uploads", async () => {
  inventory.vision_models = [];
  const node = create("KreaDescribeFiveImages", { model: "vision" });
  await settled();
  assert.match(node.status.textContent, /Vision unverified/);
  assert.deepEqual(node.field("model").options.values, []);
  inventory.models = [{}];
  await node.refresh();
  assert.match(node.status.textContent, /stale/i);
  assert.equal(node.field("model").value, "vision");
  assert.deepEqual(node.field("model").options.values, []);
  assert.ok(requests.every(([url, method]) => url === "/llama-benchmark/models" && method === "GET"));
});
