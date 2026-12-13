import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { catalog } from "./catalog.js";

const observed = new WeakMap();
// Keep sizing local to the library. Never add a serialized widget or change a value.
const fittedNodes = new WeakSet();
const schedules = new WeakMap();
// Vue and canvas nodes share widgets but have different draw lifecycles.
function refreshVisibleNodes() {
  if (document.hidden) return;
  for (const node of app.canvas?.visible_nodes ?? app.graph?._nodes ?? []) {
    if (node.type === "LinkedChecklist") fitNode(node);
    schedules.get(node)?.();
  }
}
const measure = document.createElement("canvas").getContext("2d");
const font = "13px system-ui, sans-serif";
// Structured editors own their inner scrolling and media. Measure their outer text
// in place, without copying image, canvas, video or form elements.
function panelHeight(el) {
  const before = el.style.cssText;
  try {
    el.style.setProperty("height", "auto", "important");
    el.style.setProperty("max-height", "none", "important");
    el.style.setProperty("min-height", "0", "important");
    return el.scrollHeight + 12;
  } finally {
    el.style.cssText = before;
  }
}
const rowHeight = 18;

function wrapValue(value, width) {
  measure.font = font;
  const lines = [];
  for (const paragraph of value.split("\n")) {
    let line = "";
    for (const word of paragraph.split(/(?<=[\s/\\_-])/u)) {
      if (line && measure.measureText(line + word).width > width) {
        lines.push(line);
        line = "";
      }
      if (measure.measureText(word).width <= width) {
        line += word;
        continue;
      }
      for (const char of word) {
        if (line && measure.measureText(line + char).width > width) {
          lines.push(line);
          line = "";
        }
        line += char;
      }
    }
    lines.push(line);
  }
  return lines;
}

function fitValue(widget) {

  const size = widget.computeSize;
  const normal = LiteGraph.NODE_WIDGET_HEIGHT || 20;
  let previous, lines = [], height = normal;
  widget.computeSize = function (width) {
    return lines.length ? [0, height] : size?.call(this, width) ?? [0, normal];
  };
  function drawWrapped(ctx, node, width, y, h, lowQuality) {
    ctx.save();
    ctx.fillStyle = this.background_color || "#222";
    ctx.beginPath();
    ctx.roundRect(10, y, width - 20, height, 7);
    ctx.fill();
    if (!lowQuality) {
      ctx.font = font;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillStyle = this.secondary_text_color || "#aaa";
      ctx.fillText(this.displayName || this.name, 38, y + 12, width - 76);
      if (this.type === "combo" && !this.computedDisabled) this.drawArrowButtons?.(ctx, width);
      ctx.fillStyle = this.text_color || "#eee";
      lines.forEach((line, i) => ctx.fillText(line, 29, y + 32 + i * rowHeight));
    }
    ctx.restore();
  }
  return width => {
    const text = String(widget._displayValue ?? widget.value ?? "");
    const label = widget.displayName || widget.name;
    const key = [width, label, text].join("\0");
    if (key === previous) return false;
    previous = key;
    measure.font = font;
    const space = Math.max(32, width - 66);
    lines = text && (text.includes("\n") || measure.measureText(label + "   " + text).width > space)
      ? wrapValue(text, space) : [];
    height = lines.length ? 27 + lines.length * rowHeight : normal;
    if (lines.length) widget.draw = drawWrapped;
    else delete widget.draw;
    return true;
  };
}

function fitElement(widget, schedule, observers) {
  const el = widget.element;
  const textarea = el.tagName === "TEXTAREA";
  el.style.overflowWrap = "anywhere";

  if (textarea) {
    el.style.whiteSpace = "pre-wrap";
    el.style.wordBreak = "normal";
    el.addEventListener("input", schedule);
    observers.push({disconnect: () => el.removeEventListener("input", schedule)});
  }
  const original = widget.computeLayoutSize.bind(widget);
  const minimum = widget.computeSize?.(300)?.[1] || 0;
  let desired = 0, previous;
  widget.computeLayoutSize = () => {
    const base = original();
    if (!desired || widget.type === "hidden") return base;
    const minHeight = Math.max(base.minHeight, minimum, desired);
    return {...base, minHeight, maxHeight: base.maxHeight == null ? undefined : Math.max(base.maxHeight, minHeight)};
  };
  if (minimum) {
    const size = widget.computeSize.bind(widget);
    widget.computeSize = width => [size(width)[0], Math.max(minimum, desired)];
  }
  const observer = new MutationObserver(schedule);
  observer.observe(el, {childList:true, characterData:true, subtree:true});
  observers.push(observer);
  return width => {
    if (!textarea && (!el.isConnected || !el.clientWidth)) return false;
    const value = textarea ? el.value : el.textContent;
    const key = width + "\0" + value;
    if (key === previous) return false;
    previous = key;
    if (!textarea) {
      const next = panelHeight(el);
      if (next === desired) return false;
      desired = next;
      return true;
    }
    // Vue can render a different textarea from the LiteGraph element.
    // Use an offscreen copy in canvas units to avoid zoom feedback.
    const copy = el.cloneNode(true);
    copy.removeAttribute("id");
    copy.inert = true;
    copy.style.cssText += ";position:fixed;visibility:hidden;pointer-events:none;left:-10000px;top:0;" +
      "transform:none;display:block;height:auto;min-height:0;max-height:none;box-sizing:border-box;" +
      "width:" + Math.max(40, width - 36) + "px;overflow:hidden;";
    copy.rows = 1;
    copy.style.font = "12px/17px monospace";
    copy.style.padding = "4px 12px";
    copy.value = value;
    document.body.append(copy);
    const next = copy.scrollHeight + 32;
    copy.remove();
    if (next === desired) return false;
    desired = next;
    return true;
  };
}

function fitNode(node) {
  const type = node.type || node.comfyClass;
  if ((!Object.hasOwn(catalog, type) && type !== "LinkedChecklist") || fittedNodes.has(node)) return;
  fittedNodes.add(node);
  const observers = [];
  const widgets = new WeakMap();
  let frame, base, applied, removed = false;
  function schedule() {
    if (!removed && !frame) frame = requestAnimationFrame(update);
  }
  function update() {
    frame = null;
    if (removed || !node.graph || node.flags?.collapsed) return;
    const [width, height] = node.size;
    if (!width || !height) return;
    let changed = false;
    for (const w of node.widgets ?? []) {
      if (!widgets.has(w)) {
        let fit;
        if (w.element instanceof HTMLElement && w.computeLayoutSize) {
          fit = fitElement(w, schedule, observers);
        } else if (["combo", "text", "string"].includes(w.type) && w.drawWidget && !w.draw &&
                   !w.options?.password && !/password|token|secret|api.?key/i.test(w.name)) {
          fit = fitValue(w);
        }
        widgets.set(w, fit);
      }
      if (widgets.get(w)?.(w.width || width)) changed = true;
    }
    if (!changed) return;
    if (base == null || Math.abs(height - applied) > 2) base = height;
    const needed = Math.ceil(node.computeSize()[1]);
    const target = Math.max(base, needed);
    if (height !== target) node.setSize([width, target]);
    applied = node.size[1];
    node.arrange?.();
    node.setDirtyCanvas(true, true);
  }
  schedules.set(node, schedule);
  const remove = node.onRemoved;
  node.onRemoved = function (...args) {
    removed = true;
    cancelAnimationFrame(frame);
    for (const observer of observers) observer.disconnect();
    return remove?.apply(this, args);
  };
  schedule();
}
let current, panel, timer;
const calls = {
  SparkCivitaiExport: "Read the saved PNG and create a local Civitai copy. No upload.",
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
    value.style.whiteSpace = "pre-wrap";
    value.style.overflowWrap = "anywhere";
    value.textContent = text;
    content.append(term, value);
  }
  line(family.toUpperCase() + "  /  " + pkg, node.type + "  #" + node.id);
  if (calls[node.type]) line("Operation", calls[node.type]);
  const last = observed.get(node);
  line("Observed in this tab", last ? last.state + (last.start != null ?
    "  ·  " + (((last.end ?? performance.now()) - last.start) / 1000).toFixed(1) + " s" : "") : "No execution observed");
  if (node.type === "SparkCivitaiExport") {
    line("Export report", last?.report || "Run the workflow to see the files, sampling passes and warnings.");
    for (const [i, text] of (last?.parameters ?? []).entries()) {
      const disclosure = document.createElement("details");
      const summary = document.createElement("summary");
      summary.style.cssText = "cursor:pointer;color:#8ddad4;padding:12px 0";
      summary.textContent = "PNG parameters · image " + (i + 1);
      const value = document.createElement("div");
      value.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere;user-select:text";
      value.textContent = text;
      disclosure.append(summary, value);
      content.append(disclosure);
    }
    return;
  }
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
    if (v && !/[\x00-\x1f]/u.test(v)) settings.push(w.name + "  ·  " + v);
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
    else if (node.type !== "SparkCivitaiExport" || observed.get(node)?.state === "Executing") draw();
  }, 1000);
}
function mark(id, state, output) {
  if (id == null) return;
  let graph = app.rootGraph ?? app.graph;
  let node;
  for (const part of String(id).split(":")) {
    node = graph?.getNodeById(part) ?? graph?.getNodeById(Number(part));
    graph = node?.subgraph;
  }
  if (!node || !Object.hasOwn(catalog,node.type)) return;
  const previous = observed.get(node);
  const now = performance.now();
  const cached = state === "Cached";
  observed.set(node,{state,
    report: output?.export_report?.[0] ?? (cached ? previous?.report : undefined),
    parameters: output?.png_parameters ?? (cached ? previous?.parameters : undefined),
    start:state === "Executing" ? now : previous?.state === "Executing" ? previous.start : undefined,
    end:state === "Executing" ? undefined : now, images:Array.isArray(output?.images) ? output.images.length : 0});
  if (node === current) draw();
}
app.registerExtension({
  name:"spark.nodeDetails",
  nodeCreated(node) { fitNode(node); },
  afterConfigureGraph() {
    // Browser-only widgets can bypass the ComfyNode creation hook.
    const root = app.rootGraph ?? app.graph;
    for (const graph of [root, ...(root?.subgraphs?.values?.() ?? [])]) {
      for (const node of graph?._nodes ?? []) fitNode(node);
    }
  },
  getNodeMenuItems(node) {
    return Object.hasOwn(catalog,node.type) ? [{content:"Node details",callback:()=>open(node)}] : [];
  },
  setup() {
    setInterval(refreshVisibleNodes, 200);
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
