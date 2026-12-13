import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

const commonWords = new Set("a an and are as at be by for from in is it of on or that the their this to was were with".split(" "));
const pageSize = 30;
const cloudPageSize = 80;
const nodeType = "SparkCaptionWordReview";

export function addCaptionWordReviewNode(graph) {
  if (!Array.isArray(graph?.nodes) || !Array.isArray(graph.links)) return;
  const source = graph.nodes.find((node) => node.type === "SparkFolderPhotoPrompts");
  const results = graph.nodes.find((node) => node.type === "SparkCaptionRunResults");
  const slot = source?.outputs?.findIndex((port) => port.name === "caption_run") ?? -1;
  if (slot < 0 || graph.nodes.some((node) => node.type === nodeType)) return;
  const id = Math.max(graph.last_node_id ?? 0, ...graph.nodes.map((node) => node.id)) + 1;
  const link = Math.max(graph.last_link_id ?? 0, ...graph.links.map((edge) => edge[0])) + 1;
  const type = source.outputs[slot].type;
  (source.outputs[slot].links ??= []).push(link);
  const right = Math.max(...graph.nodes.map((node) => node.pos[0] + node.size[0]));
  graph.nodes.push({
    id, type: nodeType, title: "Caption Word Review", pos: [right + 75, results?.pos[1] ?? source.pos[1]],
    size: [925, 650], mode: 0, order: graph.nodes.length, flags: {}, properties: {"Node name for S&R": nodeType},
    inputs: [{name: "caption_run", localized_name: "caption_run", type, link}], outputs: [],
  });
  graph.links.push([link, source.id, slot, id, 0, type]);
  graph.last_node_id = id;
  graph.last_link_id = link;
}

function words(text) {
  return text.toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{N}_'-]*/gu) ?? [];
}

export function captionWordCounts(entries) {
  const counts = new Map();
  for (const entry of entries) {
    if (!entry.file.endsWith(".txt")) continue;
    const seen = new Set();
    for (const word of words(entry.final)) {
      const count = counts.get(word) ?? {word, uses: 0, photos: 0};
      count.uses++;
      if (!seen.has(word)) count.photos++;
      seen.add(word);
      counts.set(word, count);
    }
  }
  return [...counts.values()].sort((a, b) => b.photos - a.photos || b.uses - a.uses || a.word.localeCompare(b.word));
}

export function captionWordMatches(entries, word, mode) {
  return entries.flatMap((entry, index) => {
    const segments = entry.segments?.[mode] ?? [];
    return segments.flatMap((text, part) => words(text).includes(word)
      ? [{index, part, text, photo: entry.photo, key: index + ":" + part}]
      : []);
  });
}

function reviewFilter(entries, term, exact) {
  if (!term) return null;
  return entries.flatMap((entry, index) => entry.file.endsWith(".txt")
    && words(entry.final).some((word) => exact ? word === term : word.includes(term)) ? [index] : []);
}

export function captionRewritePrompt(graph, folderNode, runId, payload) {
  const model = graph[folderNode]?.inputs?.refine_clip;
  if (!Array.isArray(model) || !graph[model[0]]) throw new Error("Connect a Refinement model to rephrase through the LLM.");
  const prompt = {};
  function include(id) {
    if (Object.hasOwn(prompt, id)) return;
    const node = graph[id];
    prompt[id] = node;
    for (const value of Object.values(node.inputs)) {
      if (Array.isArray(value) && value.length === 2 && Number.isInteger(value[1]) && graph[value[0]]) include(value[0]);
    }
  }
  include(model[0]);
  let id = 1000000;
  while (Object.hasOwn(graph, id)) id++;
  prompt[id] = {class_type: "SparkCaptionPartRewrite",
    inputs: {clip: model, run_id: runId, request_json: JSON.stringify(payload)}};
  return {prompt, id: String(id)};
}

async function queueRephrasing(node, runId, payload, signal) {
  const source = node.getInputNode(0);
  const graph = (await app.graphToPrompt()).output;
  const {prompt, id} = captionRewritePrompt(graph, source?.id, runId, payload);
  const response = await api.fetchApi("/prompt", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({prompt}), signal,
  });
  const queued = await response.json();
  if (!response.ok || !queued.prompt_id) {
    throw new Error(queued.error?.message || "Could not queue the rephrasing.");
  }
  while (!signal.aborted) {
    const reply = await api.fetchApi("/history/" + encodeURIComponent(queued.prompt_id), {signal});
    if (!reply.ok) throw new Error("Could not read the rephrasing job.");
    const job = (await reply.json())[queued.prompt_id];
    if (job) {
      if (job.status?.status_str !== "success") {
        const error = job.status?.messages?.find(([type]) => type === "execution_error");
        throw new Error(error?.[1]?.exception_message || "The rephrasing job stopped before completion.");
      }
      return job.outputs[id]?.rewrites ?? [];
    }
    await new Promise((resolve) => setTimeout(resolve, 1200));
  }
  signal.throwIfAborted();
}

export const captionWordReviewMarkup = [
  '<section data-word-review hidden>',
  '<label>Find a word <input data-word-filter type="search" placeholder="e.g. cigar"></label>',
  '<button type="button" data-word-clear>Clear filter</button>',
  '<div data-word-cloud class="spark-word-cloud"></div>',
  '<button type="button" data-word-expand hidden>Show more words</button>',
  '<div data-word-selection hidden>',
  '<p data-word-summary></p><label>Select by <select data-word-mode><option value="part">Clause or tag</option><option value="sentence">Sentence</option></select></label>',
  '<button type="button" data-word-all>Select all matches</button>',
  '<button type="button" data-word-none>Clear selection</button>',
  '<div data-word-matches class="spark-word-matches"></div>',
  '<button type="button" data-word-more hidden>Show more matches</button>',
  '<button type="button" data-word-remove disabled>Remove selected</button>',
  '<div class="spark-rephrase-controls"><label>Rephrasing instruction <input data-rephrase-instruction type="text" maxlength="2000" placeholder="e.g. Describe the visible expression without mentioning a cigar"></label>',
  '<button type="button" data-rephrase-preview disabled>Preview rephrasing</button></div>',
  '<section data-rephrase-suggestions hidden><div data-rephrase-list class="spark-word-matches"></div>',
  '<button type="button" data-rephrase-apply disabled>Apply checked replacements</button></section>',
  '</div><p data-word-status role="status"></p></section>',
].join("");

export function addCaptionWordReview(panel, updateCaptions, filterCaptions, rephraseCaptions) {
  const section = panel.querySelector("[data-word-review]");
  const cloud = section.querySelector("[data-word-cloud]");
  const filter = section.querySelector("[data-word-filter]");
  const expand = section.querySelector("[data-word-expand]");
  const selection = section.querySelector("[data-word-selection]");
  const summary = section.querySelector("[data-word-summary]");
  const mode = section.querySelector("[data-word-mode]");
  const all = section.querySelector("[data-word-all]");
  const none = section.querySelector("[data-word-none]");
  const list = section.querySelector("[data-word-matches]");
  const more = section.querySelector("[data-word-more]");
  const remove = section.querySelector("[data-word-remove]");
  const status = section.querySelector("[data-word-status]");
  const instruction = section.querySelector("[data-rephrase-instruction]");
  const preview = section.querySelector("[data-rephrase-preview]");
  const suggestions = section.querySelector("[data-rephrase-suggestions]");
  const suggestionList = section.querySelector("[data-rephrase-list]");
  const apply = section.querySelector("[data-rephrase-apply]");
  let runId;
  let report;
  let counts = [];
  let active = "";
  let matches = [];
  let checked = new Set();
  let shown = pageSize;
  let editing = false;
  let cloudLimit = cloudPageSize;
  let rewriteRequest;
  let proposals = [];

  function publishFilter() {
    const term = active || filter.value.trim().toLowerCase();
    if (runId) filterCaptions(runId, reviewFilter(report.entries, term, Boolean(active)), term);
  }

  function renderCloud() {
    const query = filter.value.trim().toLowerCase();
    const visible = counts.filter(({word}) => query ? word.includes(query) : !commonWords.has(word));
    const groups = query ? [["", visible]] : [
      ["Words in multiple photos", visible.filter(({photos}) => photos > 1)],
      ["Words in one photo", visible.filter(({photos}) => photos === 1)],
    ];
    const peak = visible[0]?.photos ?? 1;
    cloud.replaceChildren();
    if (!visible.length) cloud.textContent = "No matching words.";
    expand.hidden = !groups.some(([, group]) => group.length > cloudLimit);
    expand.disabled = editing;
    for (const [title, group] of groups) {
      if (!group.length) continue;
      if (title) {
        const heading = document.createElement("strong");
        heading.textContent = title;
        cloud.append(heading);
      }
      for (const count of group.slice(0, cloudLimit)) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = count.word + " · " + count.photos;
        button.title = count.uses + " mentions in " + count.photos + (count.photos === 1 ? " photo" : " photos");
        button.style.fontSize = (12 + 12 * Math.sqrt(count.photos / peak)) + "px";
        button.setAttribute("aria-pressed", String(count.word === active));
        button.disabled = editing;
        button.addEventListener("click", () => selectWord(count.word === active ? "" : count.word));
        cloud.append(button);
      }
    }
  }

  function updateButtons() {
    all.disabled = editing || !matches.length || !report?.editable;
    none.disabled = editing || !checked.size;
    remove.disabled = editing || !checked.size;
    preview.disabled = editing || !checked.size || !instruction.value.trim();
    apply.disabled = editing || !proposals.some((proposal) => proposal.checked.checked && proposal.input.value.trim());
    filter.disabled = mode.disabled = editing;
    remove.textContent = "Remove " + (checked.size || "selected") + (checked.size === 1 ? " part" : " parts");
  }

  function renderMatches() {
    selection.hidden = !active;
    if (!active) {
      updateButtons();
      return;
    }
    const count = counts.find(({word}) => word === active);
    summary.textContent = '"' + active + '" appears in ' + (count?.photos ?? 0) + " photos and "
      + matches.length + (matches.length === 1 ? " matching part." : " matching parts.");
    list.replaceChildren();
    for (const match of matches.slice(0, shown)) {
      const label = document.createElement("label");
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = checked.has(match.key);
      checkbox.disabled = editing || !report?.editable;
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) checked.add(match.key);
        else checked.delete(match.key);
        updateButtons();
      });
      const detail = document.createElement("span");
      const name = document.createElement("strong");
      name.textContent = match.photo;
      const preview = document.createElement("span");
      preview.textContent = match.text;
      detail.append(name, preview);
      label.append(checkbox, detail);
      list.append(label);
    }
    more.hidden = matches.length <= shown;
    updateButtons();
  }

  function selectWord(word) {
    active = word;
    checked = new Set();
    shown = pageSize;
    matches = captionWordMatches(report?.entries ?? [], word, mode.value);
    proposals = [];
    suggestions.hidden = true;
    renderCloud();
    renderMatches();
    publishFilter();
  }

  filter.addEventListener("input", () => {
    cloudLimit = cloudPageSize;
    selectWord("");
  });
  section.querySelector("[data-word-clear]").addEventListener("click", () => {
    if (editing) return;
    filter.value = "";
    cloudLimit = cloudPageSize;
    selectWord("");
  });
  expand.addEventListener("click", () => {
    cloudLimit += cloudPageSize;
    renderCloud();
  });
  mode.addEventListener("change", () => selectWord(active));
  all.addEventListener("click", () => {
    checked = new Set(matches.map(({key}) => key));
    renderMatches();
  });
  none.addEventListener("click", () => {
    checked.clear();
    renderMatches();
  });
  more.addEventListener("click", () => {
    shown += pageSize;
    renderMatches();
  });
  function selectedEdits() {
    const byEntry = new Map();
    for (const {index, part, key} of matches) {
      if (!checked.has(key)) continue;
      if (!byEntry.has(index)) byEntry.set(index, []);
      byEntry.get(index).push(part);
    }
    return [...byEntry].map(([entry, parts]) => ({entry, parts}));
  }

  async function saveEdits(action, edits, count, message) {
    if (editing || !edits.length || !runId) return;
    const editingRun = runId;
    editing = true;
    renderCloud();
    renderMatches();
    status.textContent = "Updating the selected captions…";
    try {
      const response = await api.fetchApi("/spark/caption-runs/" + editingRun + "/" + action, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({mode: mode.value, revision: report.revision, edits}),
      });
      const data = await response.json();
      if (editingRun !== runId) return;
      if (!response.ok) throw new Error(data.error || "The edit could not be saved.");
      updateCaptions(data);
      report = data;
      counts = captionWordCounts(report.entries);
      selectWord(active);
      status.textContent = message + " " + count + (count === 1 ? " part in " : " parts in ")
        + edits.length + (edits.length === 1 ? " caption." : " captions.");
    } catch (error) {
      if (editingRun === runId) status.textContent = error.message;
    } finally {
      editing = false;
      renderCloud();
      renderMatches();
    }
  }
  remove.addEventListener("click", () => saveEdits("remove-parts", selectedEdits(), checked.size, "Removed"));
  instruction.addEventListener("input", updateButtons);

  preview.addEventListener("click", async () => {
    if (editing || !runId || !checked.size || !instruction.value.trim()) return;
    const requestedRun = runId;
    const edit = {mode: mode.value, revision: report.revision, edits: selectedEdits(), instruction: instruction.value.trim()};
    const controller = new AbortController();
    rewriteRequest?.abort();
    rewriteRequest = controller;
    proposals = [];
    suggestions.hidden = true;
    editing = true;
    renderCloud();
    renderMatches();
    status.textContent = "The refinement model is preparing replacement text…";
    try {
      const results = await rephraseCaptions(runId, edit, controller.signal);
      if (controller.signal.aborted || runId !== requestedRun) return;
      suggestionList.replaceChildren();
      for (const result of results) {
        const item = document.createElement("article");
        const name = document.createElement("strong");
        name.textContent = result.photo;
        const original = document.createElement("p");
        original.textContent = result.original;
        item.append(name, original);
        if (result.replacement) {
          const label = document.createElement("label");
          const checkbox = document.createElement("input");
          checkbox.type = "checkbox";
          checkbox.checked = true;
          checkbox.setAttribute("aria-label", "Include this replacement");
          const input = document.createElement("textarea");
          input.rows = 2;
          input.maxLength = 4000;
          input.value = result.replacement;
          input.setAttribute("aria-label", "Proposed replacement");
          checkbox.addEventListener("change", updateButtons);
          input.addEventListener("input", updateButtons);
          label.append(checkbox, input);
          item.append(label);
          proposals.push({entry: result.entry, part: result.part, checked: checkbox, input});
        } else {
          const error = document.createElement("p");
          error.textContent = result.error || "No replacement was returned.";
          item.append(error);
        }
        suggestionList.append(item);
      }
      suggestions.hidden = !results.length;
      status.textContent = proposals.length ? "Review the proposed replacements before applying them."
        : "The model returned no usable replacements.";
    } catch (error) {
      if (!controller.signal.aborted && runId === requestedRun) status.textContent = error.message;
    } finally {
      if (rewriteRequest === controller) {
        rewriteRequest = undefined;
        editing = false;
        renderCloud();
        renderMatches();
      }
    }
  });
  apply.addEventListener("click", () => {
    const byEntry = new Map();
    let count = 0;
    for (const {entry, part, checked, input} of proposals) {
      if (!checked.checked || !input.value.trim()) continue;
      if (!byEntry.has(entry)) byEntry.set(entry, {entry, parts: [], replacements: {}});
      const row = byEntry.get(entry);
      row.parts.push(part);
      row.replacements[part] = input.value;
      count++;
    }
    return saveEdits("apply-rephrasing", [...byEntry.values()], count, "Rephrased");
  });

  return (id, data) => {
    if (runId) filterCaptions(runId, null, "");
    rewriteRequest?.abort();
    rewriteRequest = undefined;
    editing = false;
    runId = id;
    report = data;
    filter.value = "";
    cloudLimit = cloudPageSize;
    counts = captionWordCounts(data?.entries ?? []);
    section.hidden = !counts.length;
    status.textContent = data?.editable ? "Counts show how many photos contain each word."
      : "Bulk editing is available for text captions with a saved review.";
    selectWord("");
  };
}

function addWordPanel(node) {
  const panel = document.createElement("section");
  panel.className = "spark-caption-word-review";
  panel.innerHTML = [
    '<style>',
    '.spark-caption-word-review{height:100%;box-sizing:border-box;padding:10px;overflow:auto;color:var(--input-text,#eee);font-size:13px}',
    '.spark-caption-word-review button,.spark-caption-word-review select,.spark-caption-word-review input[type="search"]{padding:4px 7px;border:1px solid var(--border-color,#555);border-radius:4px;color:inherit;background:var(--comfy-input-bg,#252525)}',
    '.spark-caption-word-review button[aria-pressed="true"]{outline:2px solid var(--input-text,#eee);outline-offset:-2px}',
    '.spark-caption-word-review .spark-word-cloud{display:flex;flex-wrap:wrap;align-items:center;gap:5px;margin-top:10px}',
    '.spark-caption-word-review .spark-word-cloud strong{flex-basis:100%;margin-top:6px}',
    '.spark-caption-word-review .spark-rephrase-controls label{display:flex;align-items:center;gap:8px}',
    '.spark-caption-word-review [data-rephrase-instruction],.spark-caption-word-review textarea{flex:1;min-width:0;color:inherit;background:var(--comfy-input-bg,#252525);padding:5px}',
    '.spark-caption-word-review .spark-word-matches{max-height:48vh;overflow:auto;margin:8px 0}',
    '.spark-caption-word-review .spark-word-matches label{display:flex;align-items:flex-start;gap:8px;padding:5px 0;border-bottom:1px solid var(--border-color,#555)}',
    '.spark-caption-word-review .spark-word-matches label span span{display:block;white-space:pre-wrap;overflow-wrap:anywhere}',
    '.spark-caption-word-review [data-word-selection] button{margin:4px}',
    '</style>',
    '<p data-run-status role="status">Queue the workflow to review words in saved text captions.</p>',
    captionWordReviewMarkup,
  ].join("");
  node.addDOMWidget("caption_word_review", "custom", panel, {
    serialize: false, hideInPanel: true, getMinHeight: () => 450,
  });
  panel.addEventListener("wheel", (event) => event.stopPropagation(), {passive: true});

  const status = panel.querySelector("[data-run-status]");
  let request;
  let run;
  const setReview = addCaptionWordReview(panel, (data) => {
    document.dispatchEvent(new CustomEvent("spark:caption-run-edited", {detail: {run, data}}));
  }, (run, indices, term) => {
    document.dispatchEvent(new CustomEvent("spark:caption-run-filtered", {detail: {run, indices, term}}));
  }, (id, payload, signal) => queueRephrasing(node, id, payload, signal));

  async function load(runId) {
    if (typeof runId !== "string" || !/^[a-f0-9]{32}$/.test(runId)) return;
    request?.abort();
    setReview();
    status.textContent = "Loading saved captions…";
    const controller = new AbortController();
    request = controller;
    try {
      const params = new URLSearchParams({
        type: "temp", subfolder: "spark-caption-results/" + runId, filename: "results.json",
      });
      const response = await api.fetchApi("/view?" + params, {signal: controller.signal, cache: "no-store"});
      if (!response.ok) throw new Error("HTTP " + response.status);
      const report = await response.json();
      if (controller.signal.aborted) return;
      run = runId;
      status.textContent = report.entries.some((entry) => entry.file.endsWith(".txt"))
        ? "Select a word to review its matching text."
        : "This run has no saved text captions to review.";
      setReview(run, report);
    } catch (error) {
      if (!controller.signal.aborted) status.textContent = "Caption review unavailable (" + error.message + ").";
    }
  }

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
    setReview();
    return onRemoved?.apply(this, args);
  };
}

app.registerExtension({
  name: "Spark.CaptionWordReview",
  nodeCreated(node) {
    if (node.comfyClass === nodeType || node.type === nodeType) addWordPanel(node);
  },
});
