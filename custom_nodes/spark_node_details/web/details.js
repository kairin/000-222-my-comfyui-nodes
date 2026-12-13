import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { catalog } from "./catalog.js";

const observed = new WeakMap();
let current, panel, timer;
const calls = {
  LlamaCppChat: "llama.cpp chat · text and optional images",
  SparkTextEncode: "SSH → Spark · native ComfyUI encoder → conditioning",
  SparkArkImageGenerate: "Ark image generation · external API",
  SparkLlamaRewrite: "llama.cpp · prompt rewrite",
  SeedreamProviderChoice: "Selects a provider for downstream generation",
  CivitaiWorkflowSave: "Writes image and generation metadata",
  SparkFolderPhotoPrompts: "Folder captioning and review",
};
function close() {
  clearInterval(timer);
  panel?.remove();
  current = panel = null;
}
function draw() {
  if (!current || !panel) return;
  const node = current;
  const [family, pkg] = catalog[node.type];
  const content = panel.querySelector("section");
  content.replaceChildren();
  function line(title, text) {
    const term = document.createElement("div");
    term.style.cssText = "font-weight:600;color:#8ddad4;font-size:12px;margin-top:12px";
    term.textContent = title;
    const value = document.createElement("div");
    value.style.whiteSpace = "pre-line";
    value.textContent = text;
    content.append(term, value);
  }
  line(family.toUpperCase() + "  /  " + pkg, node.type + "  #" + node.id);
  if (calls[node.type]) line("Operation", calls[node.type]);
  const last = observed.get(node);
  line("Observed in this tab", last ? last.state + (last.start != null ?
    "  ·  " + (((last.end ?? performance.now()) - last.start) / 1000).toFixed(1) + " s" : "") : "No execution observed");
  const inputs = [];
  for (const [i, input] of (node.inputs ?? []).entries()) {
    if (input.link == null) continue;
    const source = node.getInputNode(i);
    inputs.push(input.name + "  ·  " + input.type + (source ? "  ←  " + source.type + " #" + source.id : ""));
  }
  const settings = [];
  for (const w of node.widgets ?? []) {
    if (node.inputs?.some(i => i.name === w.name && i.link != null)) continue;
    if (!/^(model|model_name|profile|encoder|provider|device|sampler_name|scheduler|precision|resolution|width|height|temperature|top_k|top_p|steps|batch_size|magic_prompt|max_tokens|seed|strength|mode|clip_name|lora_name|weight_dtype|unet_name)$/.test(w.name)) continue;
    if (!["string","boolean","number"].includes(typeof w.value)) continue;
    const v = String(w.value).split(/[\\/]/).pop();
    if (/^[\w .()+:@-]{1,100}$/.test(v)) settings.push(w.name + "  ·  " + v);
  }
  if (settings.length) line("Settings", settings.join("\n"));
  line("Connected inputs", inputs.join("\n") || "None");
  const outputs = (node.outputs ?? []).map(o => o.name + "  ·  " + o.type + "  →  " + (o.links?.length ?? 0) + " links");
  line("Declared outputs", outputs.join("\n") || "No output sockets");
  if (last?.images) line("Reported images", String(last.images));
  if (node.type === "SparkTextEncode") line("Transfer", "See the live encoder panel for the last server response size and tensor shape.");
  else line("Transfer", "No byte count reported by this node.");
}
function open(node) {
  close();
  current = node;
  panel = document.createElement("aside");
  panel.className = "spark-node-inspector";
  panel.setAttribute("aria-label","Node details");
  panel.style.cssText = "position:fixed;z-index:1050;right:22px;top:84px;width:min(365px,90vw);max-height:76vh;overflow:auto;box-sizing:border-box;border:1px solid #486174;background:#131e27;color:#e7eff5;padding:16px;border-radius:12px;box-shadow:0 8px 30px #0005;font:14px/1.5 system-ui;overflow-wrap:anywhere";
  const button = document.createElement("button");
  button.textContent = "Close";
  button.style.cssText = "float:right;color:#def;background:#263c4e;border:1px solid #496376;border-radius:5px;padding:4px 10px;cursor:pointer";
  button.onclick = close;
  const title = document.createElement("strong");
  title.textContent = "Node details";
  panel.append(button,title,document.createElement("section"));
  document.body.append(panel);
  draw();
  timer = setInterval(() => {
    if (!current?.graph || (current.graph !== app.graph && !current.graph.rootGraph)) close();
    else draw();
  }, 1000);
}
function mark(id, state, output) {
  const node = app.graph?.getNodeById(id);
  if (!node || !Object.hasOwn(catalog,node.type)) return;
  const previous = observed.get(node);
  const now = performance.now();
  observed.set(node,{state, start:state === "Executing" ? now : previous?.state === "Executing" ? previous.start : undefined,
    end:state === "Executing" ? undefined : now, images:Array.isArray(output?.images) ? output.images.length : 0});
  if (node === current) draw();
}
app.registerExtension({
  name:"spark.nodeDetails",
  getNodeMenuItems(node) {
    return Object.hasOwn(catalog,node.type) ? [{content:"Node details",callback:()=>open(node)}] : [];
  },
  setup() {
    api.addEventListener("executing", e => mark(e.detail,"Executing"));
    api.addEventListener("executed", e => mark(e.detail.node,"Output received",e.detail.output));
    api.addEventListener("execution_error", e => mark(e.detail.node_id,"Error"));
    api.addEventListener("execution_cached", e => e.detail.nodes?.forEach(id=>mark(id,"Cached")));
    api.addEventListener("execution_success", () => {
      for (const node of app.graph?.nodes ?? []) {
        if (observed.get(node)?.state === "Executing") mark(node.id,"Run completed");
      }
    });
  },
});
