import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const nodeType = "SparkCaptionRunResults";
const runType = "SPARK_CAPTION_RUN";
const pageSize = 20;

export function addCaptionRunResults(graph) {
  if (!Array.isArray(graph?.nodes) || !Array.isArray(graph.links)) return;
  const source = graph.nodes.find((node) => node.type === "SparkFolderPhotoPrompts");
  if (!source || graph.nodes.some((node) => node.type === nodeType)) return;
  const id = Math.max(graph.last_node_id ?? 0, ...graph.nodes.map((node) => node.id)) + 1;
  const link = Math.max(graph.last_link_id ?? 0, ...graph.links.map((edge) => edge[0])) + 1;
  source.outputs ??= [];
  const outputIndex = source.outputs.findIndex((port) => port.name === "caption_run");
  const slot = outputIndex < 0 ? source.outputs.length : outputIndex;
  if (outputIndex < 0) {
    source.outputs.push({name: "caption_run", localized_name: "caption_run", type: runType, slot_index: slot, links: []});
  }
  (source.outputs[slot].links ??= []).push(link);
  const x = Math.min(...graph.nodes.map((node) => node.pos[0]));
  const y = Math.max(...graph.nodes.map((node) => node.pos[1] + node.size[1])) + 80;
  graph.nodes.push({
    id, type: nodeType, title: "Caption Run Results", pos: [x, y], size: [1550, 645],
    flags: {}, mode: 0, order: graph.nodes.length, properties: {"Node name for S&R": nodeType},
    inputs: [{name: "caption_run", localized_name: "caption_run", type: runType, link}],
    outputs: [],
  });
  graph.links.push([link, source.id, slot, id, 0, runType]);
  graph.last_node_id = id;
  graph.last_link_id = link;
}

function resultURL(run, filename) {
  const query = new URLSearchParams({type: "temp", subfolder: "spark-caption-results/" + run, filename});
  return "/view?" + query.toString();
}

function element(tag, text) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  return node;
}

function pass(label, text) {
  const section = element("section");
  section.append(element("strong", label), element("pre", text));
  return section;
}

function renderResult(run, entry) {
  const row = element("article");
  const image = element("img");
  image.loading = "lazy";
  image.src = api.apiURL(resultURL(run, entry.thumbnail));
  image.alt = entry.photo;
  const figure = element("figure");
  figure.append(image, element("figcaption", entry.photo));
  const output = element("div");
  output.className = "spark-result-passes";
  if (entry.observations) {
    const notes = [];
    for (const [category, fields] of Object.entries(entry.observations)) {
      const label = category === "filled" ? "Template fields" : "Discovered fields";
      if (Object.keys(fields).length) {
        notes.push(label, ...Object.entries(fields).map(([name, value]) => name + ": " + value));
      }
    }
    output.append(pass("Auto placeholders", notes.join("\n") || "No visible fields found."));
  }
  output.append(pass("First caption", entry.first));
  if (entry.refined != null || entry.refinement_error) {
    const refinement = pass("Refinement", entry.refined ?? "");
    if (entry.refinement_error) refinement.append(element("p", "Refinement failed: " + entry.refinement_error));
    output.append(refinement);
  }
  output.append(pass("Final saved output", entry.final));
  const filename = element("small", entry.file);
  output.lastElementChild.append(filename);
  row.append(figure, output);
  return row;
}

function addResultsPanel(node) {
  const panel = element("section");
  panel.className = "spark-caption-results";
  panel.innerHTML = [
    '<style>',
    '.spark-caption-results{box-sizing:border-box;height:100%;overflow:auto;overscroll-behavior:contain;padding:10px;color:var(--input-text,#eee);font-size:13px}',
    '.spark-caption-results>header{position:sticky;top:-10px;z-index:1;background:var(--comfy-menu-bg,#222);padding:8px 0}',
    '.spark-caption-results article{display:grid;grid-template-columns:minmax(105px,17%) minmax(0,1fr);gap:12px;padding:12px 0;border-bottom:1px solid var(--border-color,#555)}',
    '.spark-caption-results figure{margin:0;overflow-wrap:anywhere}',
    '.spark-caption-results img{display:block;max-width:100%;max-height:210px;width:auto;height:auto;border-radius:4px;margin-bottom:4px}',
    '.spark-caption-results .spark-result-passes{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(185px,100%),1fr));align-content:start;gap:12px;min-width:0}',
    '.spark-caption-results pre{font:inherit;line-height:1.4;white-space:pre-wrap;overflow-wrap:anywhere;max-height:210px;overflow:auto;margin:4px 0 0}',
    '.spark-caption-results small,.spark-caption-results p{overflow-wrap:anywhere}',
    '.spark-caption-results button{margin:10px 0;padding:5px 10px;border:1px solid var(--border-color,#555);border-radius:4px;color:inherit;background:var(--comfy-input-bg,#252525)}',
    '</style>',
    '<header><span data-status role="status">Queue the workflow to see the completed batch here.</span>',
    '<details data-report-box hidden><summary>Run report</summary><pre data-report></pre></details></header>',
    '<div data-photos></div><button type="button" data-more hidden>Show more photos</button>',
  ].join("");
  node.addDOMWidget("caption_run_results", "custom", panel, {
    serialize: false, hideInPanel: true, getMinHeight: () => 560,
  });
  panel.addEventListener("wheel", (event) => event.stopPropagation(), {passive: true});

  const status = panel.querySelector("[data-status]");
  const reportBox = panel.querySelector("[data-report-box]");
  const report = panel.querySelector("[data-report]");
  const photos = panel.querySelector("[data-photos]");
  const more = panel.querySelector("[data-more]");
  let run;
  let fullReport;
  let entries = [];
  let filterState;
  let displayed = 0;
  let request;

  function showMore() {
    const stop = Math.min(displayed + pageSize, entries.length);
    const fragment = document.createDocumentFragment();
    for (let index = displayed; index < stop; index++) {
      fragment.append(renderResult(run, entries[index]));
    }
    photos.append(fragment);
    displayed = stop;
    more.hidden = displayed >= entries.length;
    if (!more.hidden) more.textContent = "Show more photos (" + (entries.length - displayed) + " remaining)";
  }
  more.addEventListener("click", showMore);

  function reset(message) {
    request?.abort();
    run = undefined;
    fullReport = undefined;
    entries = [];
    displayed = 0;
    photos.replaceChildren();
    more.hidden = true;
    reportBox.hidden = true;
    status.textContent = message;
    panel.scrollTop = 0;
  }

  function showReport(data) {
    fullReport = data;
    const filter = filterState?.run === run ? filterState : undefined;
    entries = filter?.indices ? filter.indices.map((index) => data.entries[index]).filter(Boolean) : data.entries;
    displayed = 0;
    photos.replaceChildren();
    report.textContent = data.report ?? "";
    reportBox.hidden = !data.report;
    status.textContent = filter?.term
      ? entries.length + " of " + data.entries.length + ' photos match "' + filter.term + '"'
      : entries.length + (entries.length === 1 ? " photo captioned" : " photos captioned")
        + (data.skipped ? " · " + data.skipped + " existing captions skipped" : "");
    showMore();
  }

  async function load(runId) {
    if (typeof runId !== "string" || !/^[a-f0-9]{32}$/.test(runId)) return;
    reset("Loading caption results…");
    const controller = new AbortController();
    request = controller;
    try {
      const response = await api.fetchApi(resultURL(runId, "results.json"), {signal: controller.signal, cache: "no-store"});
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      if (controller.signal.aborted) return;
      if (!Array.isArray(data.entries)) throw new Error("Invalid caption results");
      run = runId;
      showReport(data);
    } catch (error) {
      if (!controller.signal.aborted) status.textContent = "Caption results are unavailable (" + error.message + ").";
    }
  }

  function onRunStart({detail}) {
    if (detail.reset && app.graph.getNodeById(node.id) === node
        && String(node.getInputNode(0)?.id) === String(detail.node)) {
      reset("Captioning photos. Results appear here when the batch finishes.");
    }
  }
  api.addEventListener("spark.caption_preview", onRunStart);
  function onEdited({detail}) {
    if (run === detail.run) showReport(detail.data);
  }
  function onFiltered({detail}) {
    if (run !== detail.run && node.properties?.sparkCaptionRun !== detail.run) return;
    filterState = detail;
    if (run === detail.run && fullReport) showReport(fullReport);
  }
  document.addEventListener("spark:caption-run-edited", onEdited);
  document.addEventListener("spark:caption-run-filtered", onFiltered);
  const onExecuted = node.onExecuted;
  node.onExecuted = function (output, ...args) {
    const runId = output?.caption_run?.[0];
    if (typeof runId === "string" && /^[a-f0-9]{32}$/.test(runId)) {
      (node.properties ??= {}).sparkCaptionRun = runId;
      void load(runId);
    }
    return onExecuted?.call(this, output, ...args);
  };
  const onConfigure = node.onConfigure;
  node.onConfigure = function (...args) {
    const result = onConfigure?.apply(this, args);
    void load(node.properties?.sparkCaptionRun);
    return result;
  };
  const onRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    request?.abort();
    api.removeEventListener("spark.caption_preview", onRunStart);
    document.removeEventListener("spark:caption-run-edited", onEdited);
    document.removeEventListener("spark:caption-run-filtered", onFiltered);
    return onRemoved?.apply(this, args);
  };
}

app.registerExtension({
  name: "Spark.CaptionRunResults",
  nodeCreated(node) {
    if (node.comfyClass === nodeType || node.type === nodeType) addResultsPanel(node);
  },
});
