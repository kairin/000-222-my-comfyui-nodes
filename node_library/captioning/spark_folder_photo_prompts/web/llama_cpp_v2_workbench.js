import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { mountGallery, loadHistory, latestRecords, imageURL } from "./llama_cpp_v2_gallery.js";
import manifest from "./llama_cpp_v2_manifest.js";

const attached = new WeakMap();
const editState = new WeakMap();
const UUID = "b6341665-033d-4acd-88ce-001bab802478";
const path = "workflows/llama.cpp v2.json";
let openRequested = location.hash === "#" + UUID;
const captureEndpoint = "/llama-v2-trace/latest";
let capturedTrace;

const rendererRecords = [
    { row: 1, ids: ["38", "44"] },
    { row: 2, ids: ["54", "60"] },
    { row: 3, ids: ["66", "72"] },
    { row: 4, ids: ["78", "84"] },
];

const style = `
.llama-v2-workbench {box-sizing:border-box; display:grid;grid-template-columns:1.12fr 1fr 1.08fr;gap:18px;height:100%;min-height:0;padding:16px;background:#20282f;color:#e9edf2;font:22px/1.45 system-ui,sans-serif}
.llama-v2-workbench *, .llama-v2-workbench *::before, .llama-v2-workbench *::after {box-sizing:border-box}
.llama-v2-workbench section {border:1px solid #526572;border-radius:12px;padding:14px 18px;min-width:0;min-height:0;overflow:auto;overflow-x:hidden;background:#27323b;overscroll-behavior:contain}
.llama-v2-workbench .row-heading{font-size:31px;font-weight:700;margin:0 0 8px;color:#fff}
.llama-v2-workbench h2 {font-size:27px;margin:0 0 10px;color:#f2f7fa;font-weight:650}
.llama-v2-workbench h3 {font-size:23px;margin:10px 0 6px}
.llama-v2-workbench label, .llama-v2-workbench summary {display:block;margin:7px 0;color:#e2ecf4}
.llama-v2-workbench summary {cursor:pointer; display:list-item}
.llama-v2-workbench details {border-block-start:1px solid #405260;padding:6px 0}
.llama-v2-workbench textarea, .llama-v2-workbench select, .llama-v2-workbench button, .llama-v2-workbench input {font:inherit;color:inherit;background:#19232c;border:1px solid #536f83;border-radius:7px;padding:6px 9px;max-width:100%}
.llama-v2-workbench textarea {display:block;width:100%;resize:vertical;min-height:78px}
.llama-v2-workbench button {cursor:pointer;text-align:left}
.llama-v2-workbench .labeled-control {display:grid;gap:2px;margin-bottom:8px;overflow-wrap:anywhere}
.llama-v2-workbench .status {font-size:20px;color:#afc8d8}
.llama-v2-workbench .error {color:#ffd2ba}
.llama-v2-workbench .nav-node {width:100%;margin:4px 0}
.llama-v2-workbench .trace {margin-top:8px}
.llama-v2-workbench pre {white-space:pre-wrap;overflow-wrap:anywhere;padding:9px;margin:4px 0 11px;background:#1a232b;border-radius:6px;font:19px/1.45 ui-monospace,monospace}
.llama-v2-workbench img {max-width:100%}
`;

function element(type, text, className) {
    const item = document.createElement(type);
    if (text !== undefined) item.textContent = text;
    if (className) item.className = className;
    return item;
}

function button(label, press, className) {
    const item = element("button", label, className);
    item.type = "button";
    item.addEventListener("click", press);
    return item;
}

function findNode(graph, id) {
    const [first, ...rest] = String(id).split(":");
    const node = graph?.getNodeById(first);
    if (rest.length && !node && manifest.moved?.[rest[0]] === Number(first)) return findNode(graph, rest.join(":"));
    return rest.length ? findNode(node?.subgraph, rest.join(":")) : node;
}

function openNode(graph, id) {
    let scope = graph;
    const path = String(id).split(":");
    for (const [index, childId] of path.entries()) {
        const node = scope?.getNodeById(childId);
        if (!node) return;
        if (node.subgraph) {
            app.canvas.openSubgraph(node.subgraph, node);
            scope = node.subgraph;
        } else if (index === path.length - 1) {
            if (app.canvas.graph !== scope && app.canvas.setGraph) app.canvas.setGraph(scope);
            app.canvas.centerOnNode?.(node);
            app.canvas.selectNode?.(node);
        }
    }
}

function widgetFor(graph, field) {
    const node = findNode(graph, field.id);
    return { node, widget: node?.widgets?.find(w => w.name === field.name) };
}

function choices(widget, node) {
    const values = widget.options?.values;
    const items = typeof values === "function" ? values.call(widget, widget, node) : values;
    return Array.isArray(items) ? items : [];
}

function editing(graph) {
    return editState.get(graph)?.unlocked === true;
}

function setNativeLock(graph, unlocked) {
    const state = editState.get(graph);
    for (const row of manifest.rows) {
        for (const section of row.sections) {
            for (const field of section.fields) {
                const {node, widget} = widgetFor(graph, field);
                if (!widget) continue;
                const targets = field.kind === "lora_stack" ? node.widgets.filter(w => w === widget || w.name === "text") : [widget];
                for (const target of targets) {
                    if (!state.nativeDefaults.has(target)) state.nativeDefaults.set(target, {
                        disabled: target.disabled,
                        inert: target.element?.inert,
                    });
                    const defaults = state.nativeDefaults.get(target);
                    target.disabled = !unlocked || defaults.disabled;
                    if (target.element) target.element.inert = !unlocked || defaults.inert || false;
                }
                node.setDirtyCanvas?.(true, true);
            }
        }
    }
}

function setEditing(graph, unlocked) {
    const state = editState.get(graph);
    state.unlocked = unlocked;
    setNativeLock(graph, unlocked);
    for (const render of state.refresh) render();
}

function writeWidget(graph, field, value) {
    if (!editing(graph)) throw Error("Unlock V2 inputs before editing.");
    const { node, widget } = widgetFor(graph, field);
    if (!widget) throw Error("This native control is unavailable.");
    const slot = node.inputs?.find(input => input.widget?.name === field.name);
    if (slot?.link != null) throw Error("This value is supplied by another node.");
    widget.value = value;
    widget.callback?.call(widget, value, app.canvas, node, undefined, undefined);
    node.setDirtyCanvas?.(true, true);
    graph.change?.();
}

let loraCatalog;
function listLoras() {
    if (!loraCatalog) loraCatalog = api.fetchApi("/lm/loras/cycler-list", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: "{}",
    }).then(async response => {
        if (!response.ok) throw Error("The native LoRA catalog is unavailable.");
        return (await response.json()).loras.map(lora => lora.file_name).filter(Boolean);
    }).catch(error => {
        loraCatalog = undefined;
        throw error;
    });
    return loraCatalog;
}

function showLoraTriggers(loraName, target) {
    const query = new URLSearchParams({name: loraName});
    void api.fetchApi("/lm/loras/get-trigger-words?" + query).then(async response => {
        if (!response.ok) throw Error("Trigger words unavailable.");
        const words = (await response.json()).trigger_words ?? [];
        target.textContent = words.join(", ") || "No registered trigger words";
    }).catch(error => { target.textContent = error.message; });
}

function renderStack(widget, node, graph, field, status) {
    const host = element("div");
    const update = (values) => {
        try {
            writeWidget(graph, field, values);
            status.textContent = "";
        } catch (error) { status.textContent = error.message; }
    };
    let catalog;
    const load = () => {
        const state = widget.value;
        host.replaceChildren();
        if (!Array.isArray(state)) {
            host.append(button("Open native LoRA manager", () => openNode(graph, field.id)));
            return;
        }
        const select = (name, change) => {
            const choice = element("select");
            const first = element("option", name || "Select a LoRA");
            first.value = name || "";
            choice.append(first);
            choice.addEventListener("focus", async () => {
                if (choice.options.length > 1) return;
                try {
                    catalog ||= await listLoras();
                    for (const available of catalog) {
                        if (available === name) continue;
                        const option = element("option", available);
                        option.value = available;
                        choice.append(option);
                    }
                } catch (error) { status.textContent = error.message; }
            }, {once: true});
            choice.disabled = !editing(graph);
            choice.addEventListener("change", () => change(choice.value));
            return choice;
        };
        for (const [index, lora] of state.entries()) {
            const row = element("div", undefined, "labeled-control");
            const edit = (key, value) => {
                const next = structuredClone(widget.value);
                next[index][key] = value;
                update(next);
                if (key === "name") load();
            };
            row.append(select(lora.name, value => edit("name", value)));
            for (const key of ["strength", "clipStrength", "active"].filter(k => k in lora)) {
                const value = lora[key];
                const label = element("label", ({strength: "Model strength", clipStrength: "CLIP strength", active: "Active"})[key] + " ");
                const input = element("input");
                input.type = typeof value === "boolean" ? "checkbox" : "number";
                if (input.type === "checkbox") input.checked = value;
                else { input.value = value; input.step = "0.01"; input.min = -10; input.max = 10; }
                input.disabled = !editing(graph);
                input.onchange = () => {
                    if (input.type === "checkbox") edit(key, input.checked);
                    else if (input.reportValidity() && input.value !== "" && Number.isFinite(Number(input.value))) {
                        edit(key, typeof value === "string" ? input.value : Number(input.value));
                    }
                };
                label.append(input);
                row.append(label);
            }
            const trigger = element("p", undefined, "status");
            row.append(button("Show registered trigger words", () => showLoraTriggers(lora.name, trigger)), trigger);
            host.append(row);
        }
        host.append(select("", name => {
            if (!name || widget.value.some(lora => lora.name === name)) return;
            update([...widget.value, {name, strength: "1.00", clipStrength: "1.00", active: true, expanded: false, locked: false}]);
            load();
        }));
        host.append(button("Open native LoRA manager", () => openNode(graph, field.id)));
    };
    load();
    return host;
}

function control(field, graph) {
    const { node, widget } = widgetFor(graph, field);
    if (!widget) return null;
    const label = element("label", field.label, "labeled-control");
    const status = element("span", undefined, "status error");
    if (widget.type === "button") {
        label.textContent = node.title + " · " + (field.name === "upload" ? "Upload image" : field.name);
        const action = button(field.name === "upload" ? "Choose an image file" : field.name, () => {
            if (editing(graph)) widget.callback?.call(widget);
        });
        action.disabled = !editing(graph);
        label.append(action);
        return label;
    }
    if (field.kind === "lora_stack") {
        label.append(renderStack(widget, node, graph, field, status), status);
        return label;
    }
    const current = widget.value;
    const list = choices(widget, node);
    const computed = node.inputs?.find(item => item.widget?.name === field.name)?.link != null;
    let input;
    let decode;
    if (list.length && typeof current === "string" && list.every(value => typeof value === "string")) {
        input = element("select");
        for (const opt of new Set([current, ...list])) {
            const option = element("option", opt);
            option.value = opt;
            input.append(option);
        }
        decode = () => input.value;
    } else if (typeof current === "boolean") {
        input = element("input");
        input.type = "checkbox";
        input.checked = current;
        decode = () => input.checked;
    } else if (typeof current === "number") {
        input = element("input");
        input.type = "number";
        for (const key of ["min", "max", "step"]) {
            if (Number.isFinite(widget.options?.[key])) input[key] = widget.options[key];
        }
        if (!input.step) input.step = field.kind === "int" ? "1" : "any";
        decode = () => {
            if (!input.value.length || !Number.isFinite(Number(input.value))) throw Error("Enter a number.");
            return Number(input.value);
        };
    } else if (typeof current === "string") {
        input = element("textarea");
        input.rows = 2;
        input.spellcheck = false;
        decode = () => input.value;
    } else {
        label.append(button("Open native control", () => openNode(graph, field.id)));
        return label;
    }
    if (input.type !== "checkbox") input.value = current;
    input.disabled = computed || !editing(graph);
    input.addEventListener("change", () => {
        try {
            if (input.reportValidity()) writeWidget(graph, field, decode());
            status.textContent = "";
        } catch (error) { status.textContent = error.message; }
    });
    label.append(input, status);
    return label;
}

function groupFields(panel, sections, graph, previous) {
    for (const [index, section] of sections.entries()) {
        const bucket = element("details");
        bucket.append(element("summary", section.name));
        const content = element("div");
        bucket.append(content);
        const populate = () => {
            content.replaceChildren();
            const groups = Map.groupBy(section.fields, field => field.group);
            for (const [group, fields] of groups) {
                const items = fields.map(field => control(field, graph)).filter(Boolean);
                if (!items.length) continue;
                if (groups.size === 1 || (index === 0 && fields.every(field => !field.id.includes(":")))) {
                    content.append(...items);
                } else {
                    const box = element("details");
                    box.append(element("summary", group));
                    box.addEventListener("toggle", () => {
                        if (box.open && !box.dataset.ready) {
                            box.append(...items);
                            box.dataset.ready = "yes";
                        }
                    });
                    content.append(box);
                }
            }
        };
        bucket.addEventListener("toggle", () => { if (bucket.open) populate(); });
        if (previous ? previous.has(section.name) : index === 0) { bucket.open = true; populate(); }
        panel.append(bucket);
    }
}

function expandValue(value, prompt, path = new Set()) {
    if (!Array.isArray(value)) return { value, exact: true, fragments: [] };
    const [id] = value;
    if (path.has(id)) return { exact: false, value: "Cyclic source", fragments: [] };
    const n = prompt[id];
    if (!n) return { exact: false, value: "Unavailable source", fragments: [] };
    const next = new Set(path).add(id);
    const label = n._meta?.title || n.class_type;
    if (n.class_type === "PrimitiveString" || n.class_type === "PrimitiveStringMultiline") {
        const child = expandValue(n.inputs.value, prompt, next);
        return { ...child, fragments: [{ label, id, name: "value", editable: child.exact }] };
    }
    if (n.class_type === "StringConcatenate") {
        const parts = ["string_a", "string_b"].map(name => {
            const source = n.inputs[name];
            const child = expandValue(source, prompt, next);
            if (!Array.isArray(source)) child.fragments = [{ label, id, name, editable: true }];
            return child;
        });
        const delimiter = String(n.inputs.delimiter ?? "");
        return { exact: parts.every(part => part.exact), value: parts.map(part => part.value ?? "").join(delimiter),
            fragments: parts.flatMap(part => part.fragments) };
    }
    if (n.class_type === "LlamaCppBenchmarkControl") {
        const name = `row_${value[1] + 1}`;
        return { value: n.inputs[name], exact: true, fragments: [{ label, id, name, editable: true }] };
    }
    return { exact: false, value: `[${label} · resolved during execution]`, fragments: [{ label, id }] };
}

async function lastTrace(force = false) {
    if (!force && capturedTrace && Date.now() - capturedTrace.at < 2500) return capturedTrace.promise;
    const promise = api.fetchApi(captureEndpoint, {cache: "no-store"}).then(async response => {
        if (response.status === 404) return null;
        if (!response.ok) throw Error("Run records are unavailable.");
        const trace = await response.json();
        if (trace.workflow_id !== UUID) throw Error("Run record belongs to a different workflow.");
        return trace;
    });
    capturedTrace = {at: Date.now(), promise};
    return promise;
}

function traceFor(trace, id) {
    return trace?.events?.find(item => item.kind === "llama_cpp" &&
        (String(item.node_id) === String(id) || manifest.addresses?.[String(item.node_id)] === String(id)));
}

async function lastNativeOutputs() {
    return latestRecords(await loadHistory(api, UUID), UUID);
}

function replyFromSource(source, nodeId, prompt, observed, visited = new Set()) {
    if (!Array.isArray(source) || visited.has(source[0])) return false;
    if (source[0] === nodeId && source[1] === 0) return true;
    const switchNode = prompt[source[0]];
    if (switchNode?.class_type !== "ComfySwitchNode") return false;
    const next = new Set(visited).add(source[0]);
    for (const [from, other] of [["on_true", "on_false"], ["on_false", "on_true"]]) {
        const excluded = expandValue(switchNode.inputs[other], prompt);
        if (excluded.exact && String(excluded.value) !== observed && replyFromSource(switchNode.inputs[from], nodeId, prompt, observed, next)) return true;
    }
    return false;
}

function nativeReply(records, nodeId) {
    for (const record of records) {
        const prompt = record.prompt[2];
        for (const [id, output] of Object.entries(record.outputs ?? {})) {
            if (!Array.isArray(output.text) || !output.text.every(value => typeof value === "string")) continue;
            const inputs = prompt[id]?.inputs;
            const source = inputs?.text ?? inputs?.source;
            const observed = output.text.join("\n");
            if (replyFromSource(source, nodeId, prompt, observed)) return observed;
        }
    }
    return null;
}

function rowForNode(id, record) {
    const root = String(id).split(":")[0];
    for (const row of manifest.rows) {
        if (row.llama.some(step => step.id === id || step.id === manifest.addresses?.[id])) return row.index;
        if (row.steps.some(step => String(step.id) === root)) return row.index;
    }
    if (root.startsWith("v2-dataset-")) return 6;
    const node = record.prompt[3].extra_pnginfo.workflow.nodes?.find(item => String(item.id) === root);
    const y = node?.pos?.[1];
    for (const row of manifest.outputs.rows) if (row.y <= y && y < row.y + row.height) return row.number;
    return null;
}

function addReference(panel, graph, row) {
    const controlNode = row.index === 5 ? 219 : 3;
    const node = graph.getNodeById(controlNode);
    if (!node?.widgets?.some(widget => widget.name === "image")) return;
    const source = element("details");
    source.append(element("summary", "Selected input image"));
    const preview = element("div");
    source.append(preview);
    source.addEventListener("toggle", () => {
        if (!source.open) return;
        const name = node.widgets.find(widget => widget.name === "image")?.value;
        if (typeof name !== "string" || !name.trim()) {
            preview.replaceChildren(element("p", "No input image selected.", "status"));
            return;
        }
        const address = imageURL(api, {
            filename: name.replace(/ \[([a-z]+)\]$/, "").split("/").at(-1),
            subfolder: name.replace(/ \[([a-z]+)\]$/, "").split("/").slice(0, -1).join("/"),
            type: name.match(/ \[([a-z]+)\]$/)?.[1] ?? (controlNode === 219 ? "output" : "input"),
        });
        const link = element("a");
        link.href = address.href;
        link.target = "_blank";
        link.rel = "noopener";
        const image = element("img");
        image.alt = "Current selected input";
        image.src = address.href;
        link.append(image);
        preview.replaceChildren(link);
    });
    panel.append(source);
}

function showRecordedText(panel, row) {
    const section = element("details");
    section.append(element("summary", "Recorded text outputs"));
    const body = element("div");
    section.append(body);
    section.addEventListener("toggle", async () => {
        if (!section.open) return;
        body.replaceChildren(element("p", "Reading V2 history…", "status"));
        try {
            const records = await lastNativeOutputs();
            const shown = new Set();
            body.replaceChildren();
            for (const record of records) {
                const prompt = record.prompt[2];
                for (const [id, output] of Object.entries(record.outputs ?? {})) {
                    if (shown.has(id) || rowForNode(id, record) !== row.index || !Array.isArray(output.text)) continue;
                    const text = output.text.filter(value => typeof value === "string");
                    if (!text.length) continue;
                    const item = element("details");
                    item.append(element("summary", prompt[id]?._meta?.title || id), element("pre", text.join("\n")));
                    body.append(item);
                    shown.add(id);
                }
            }
            if (!shown.size) body.append(element("p", "No text output recorded for this row.", "status"));
        } catch (error) { body.replaceChildren(element("p", error.message, "error")); }
    });
    panel.append(section);
}

function appendObserved(body, record) {
    body.append(element("h3", "Last run sent to llama.cpp"));
    body.append(element("h3", "System message"), element("pre", record.system ?? "No system message"));
    body.append(element("h3", "User message"), element("pre", record.user ?? ""));
    if (record.image_attached) body.append(element("p", "The connected image was included with the user message.", "status"));
    body.append(element("h3", "Model reply"), element("pre", record.response ?? ""));
    if (record.model) body.append(element("p", "Model " + record.model, "status"));
}

function showIntermediate(panel, row) {
    const section = element("details");
    section.append(element("summary", "Intermediate images and masks"));
    const status = element("p", undefined, "status");
    const items = element("div");
    const render = async (force = false) => {
        status.textContent = "Reading retained outputs…";
        items.replaceChildren();
        try {
            const trace = await lastTrace(force);
            const entries = (trace?.assets ?? []).filter(asset => Number(asset.row) === row.index && ["IMAGE", "MASK"].includes(asset.output_type));
            status.textContent = entries.length ? `${entries.length} captured outputs` : "No intermediate outputs recorded for this row.";
            for (const [title, records] of Map.groupBy(entries, item => item.title || item.node_type)) {
                const group = element("details");
                group.append(element("summary", `${title} · ${records.length}`));
                group.addEventListener("toggle", () => {
                    if (!group.open || group.dataset.ready) return;
                    group.dataset.ready = "yes";
                    for (const record of records) {
                        if (!record.url?.startsWith("/llama-v2-trace/assets/") && !record.url?.startsWith("/view?")) continue;
                        const link = element("a");
                        link.href = api.apiURL(record.url);
                        link.target = "_blank";
                        link.rel = "noopener";
                        const image = element("img");
                        image.loading = "lazy";
                        image.alt = `${title} · ${record.output_type}`;
                        image.src = link.href;
                        link.append(image);
                        group.append(element("p", `${record.output_type} · output ${record.slot + 1} · image ${record.batch + 1}`, "status"), link);
                        if (record.metadata_url?.startsWith("/view?")) {
                            const metadata = element("a", "Image metadata");
                            metadata.href = api.apiURL(record.metadata_url);
                            metadata.target = "_blank";
                            metadata.rel = "noopener";
                            group.append(metadata);
                        }
                    }
                });
                items.append(group);
            }
        } catch (error) { status.textContent = error.message; }
    };
    section.append(button("Refresh intermediate outputs", () => void render(true)), status, items);
    section.addEventListener("toggle", () => { if (section.open) void render(); });
    panel.append(section);
}

function showSavedArtifacts(panel, row) {
    const section = element("details");
    section.append(element("summary", "Saved analysis and data files"));
    const body = element("div");
    section.append(body);
    section.addEventListener("toggle", async () => {
        if (!section.open) return;
        body.replaceChildren(element("p", "Reading saved files…", "status"));
        try {
            const trace = await lastTrace();
            const entries = (trace?.assets ?? []).filter(asset =>
                Number(asset.row) === row.index && asset.kind !== "comfy_image" && asset.kind !== "image_metadata" &&
                !["IMAGE", "MASK"].includes(asset.output_type) &&
                (asset.url?.startsWith("/view?") || asset.url?.startsWith("/llama-v2-trace/assets/")));
            body.replaceChildren();
            if (!entries.length) body.append(element("p", "No saved data files recorded for this row.", "status"));
            for (const [title, records] of Map.groupBy(entries, item => item.title || item.node_type || item.node_id)) {
                const group = element("details");
                group.append(element("summary", `${title} · ${records.length}`));
                const list = element("ul");
                for (const record of records) {
                    const row = element("li");
                    const link = element("a", record.output_type || record.filename);
                    link.href = api.apiURL(record.url);
                    link.target = "_blank";
                    link.rel = "noopener";
                    row.append(link);
                    list.append(row);
                }
                group.append(list);
                body.append(group);
            }
        } catch (error) { body.replaceChildren(element("p", error.message, "error")); }
    });
    panel.append(section);
}

function showStageRenderer(panel, row) {
    if (row.index === 5) return;
    const section = element("details");
    section.append(element("summary", "Executed renderer prompts"));
    const body = element("div");
    section.append(body);
    section.addEventListener("toggle", async () => {
        if (!section.open) return;
        try {
            const trace = await lastTrace();
            const records = (trace?.events ?? []).filter(item => item.kind === "renderer_prompt" && Number(item.row) === row.index && /encode|renderer|krea/i.test(item.node_type || ""));
            body.replaceChildren();
            if (!records.length) body.append(element("p", "No renderer prompts recorded for this row.", "status"));
            for (const record of records) {
                const line = element("details");
                line.append(element("summary", record.title || record.node_type));
                for (const field of record.fields) line.append(element("h3", field.field.replaceAll("_", " ")), element("pre", field.text));
                body.append(line);
            }
        } catch (error) { body.replaceChildren(element("p", error.message, "error")); }
    });
    panel.append(section);
}

function showTrace(panel, graph, row) {
    if (!row.llama.length) return;
    const traces = element("details");
    traces.className = "trace";
    const summary = element("summary", "llama.cpp messages and replies");
    const select = element("select");
    select.setAttribute("aria-label", "llama.cpp step");
    for (const step of row.llama) {
        const option = element("option", step.label);
        option.value = step.id;
        select.append(option);
    }
    const body = element("div");
    const refresh = async () => {
        body.replaceChildren(element("p", "Reading the current graph…", "status"));
        try {
            const { output } = await app.graphToPrompt(graph);
            const step = output[select.value];
            if (!step?.inputs) {
                body.replaceChildren(element("p", "This step is disabled or omitted from this graph.", "status"));
                return;
            }
            const { instructions, prompt: user, model, benchmark_model, temperature, max_tokens } = step.inputs;
            const effectiveSystem = expandValue(instructions, output);
            const effectiveUser = expandValue(user, output);
            const effectiveModel = expandValue(benchmark_model ?? model, output);
            body.replaceChildren();
            body.append(element("h3", "System message"), element("pre", effectiveSystem.exact && !String(effectiveSystem.value ?? "").trim() ? "No system message" : effectiveSystem.value));
            body.append(element("h3", "User message"), element("pre", effectiveUser.value));
            if (step.inputs.image) body.append(element("p", "The node sends the connected image as a second user content item.", "status"));
            if (!effectiveUser.exact) body.append(element("p", "Values in brackets are supplied at runtime.", "status"));
            body.append(element("p", `Model ${effectiveModel.value ?? "—"} · temperature ${expandValue(temperature, output).value ?? "—"} · max tokens ${max_tokens ?? "—"}`, "status"));
            if (effectiveUser.fragments.length) {
                body.append(element("h3", "Input order"));
                const list = element("ol");
                for (const part of effectiveUser.fragments) {
                    const li = element("li");
                    if (part.editable) {
                        const field = control({ id: part.id, name: part.name, label: part.label }, graph);
                        if (field) li.append(field);
                    } else li.textContent = part.label;
                    list.append(li);
                }
                body.append(list);
            }
            const recorded = traceFor(await lastTrace(), select.value);
            if (recorded) appendObserved(body, recorded);
            else {
                const reply = nativeReply(await lastNativeOutputs().catch(() => []), select.value);
                if (reply !== null) body.append(element("h3", "Last recorded model reply"), element("pre", reply));
                else body.append(element("p", "No reply recorded for this step.", "status"));
            }
        } catch (error) {
            body.replaceChildren(element("p", error.message, "error"));
        }
    };
    select.addEventListener("change", refresh);
    traces.addEventListener("toggle", () => { if (traces.open) void refresh(); });
    traces.append(summary, select, button("Read current messages", refresh), body);
    panel.append(traces);
    editState.get(graph).refresh.add(() => { if (traces.open) void refresh(); });
}

async function savedParameters(image) {
    const response = await fetch(imageURL(api, image), {headers: {Range: "bytes=0-262143"}});
    if (!response.ok) throw Error("Saved image metadata is unavailable.");
    const reader = response.body?.getReader();
    if (!reader) throw Error("Saved image response has no data.");
    const buffer = new Uint8Array(262144);
    let length = 0;
    try {
        while (length < buffer.length) {
            const {done, value} = await reader.read();
            if (done) break;
            const slice = value.subarray(0, buffer.length - length);
            buffer.set(slice, length);
            length += slice.length;
        }
    } finally { await reader.cancel().catch(() => {}); }
    const view = new DataView(buffer.buffer, 0, length);
    if (length < 8 || view.getUint32(0) !== 0x89504e47 || view.getUint32(4) !== 0x0d0a1a0a) throw Error("The saved image is not a PNG.");
    const text = new TextDecoder();
    for (let start = 8; start + 12 <= length;) {
        const size = view.getUint32(start);
        const end = start + size + 12;
        if (end > length) break;
        const type = text.decode(buffer.subarray(start + 4, start + 8));
        if (type === "IDAT" || type === "IEND") break;
        if (type === "iTXt" || type === "tEXt") {
            const data = buffer.subarray(start + 8, end - 4);
            const zero = data.indexOf(0);
            if (zero >= 0 && text.decode(data.subarray(0, zero)) === "parameters") {
                if (type === "tEXt") return new TextDecoder("iso-8859-1").decode(data.subarray(zero + 1));
                if (data[zero + 1] !== 0) throw Error("The saved parameters use an unsupported compression format.");
                const language = data.indexOf(0, zero + 3);
                const translated = language >= 0 ? data.indexOf(0, language + 1) : -1;
                if (translated >= 0) return text.decode(data.subarray(translated + 1));
            }
        }
        start = end;
    }
    throw Error("This saved image does not contain renderer parameters.");
}

function appendSavedParameters(body, image) {
    const parameters = element("details");
    parameters.append(element("summary", "Renderer prompt recorded in the saved PNG"));
    const content = element("pre", "Reading saved parameters…");
    parameters.append(content);
    parameters.addEventListener("toggle", async () => {
        if (!parameters.open || parameters.dataset.ready) return;
        try {
            content.textContent = await savedParameters(image);
            parameters.dataset.ready = "yes";
        } catch (error) { content.textContent = error.message; }
    });
    body.append(parameters);
}

function showRenderer(panel, graph, row) {
    if (row.index !== 5) return;
    const section = element("details");
    section.append(element("summary", "Krea pass prompt routing"));
    const body = element("div");
    section.append(body);
    section.addEventListener("toggle", async () => {
        if (!section.open) return;
        const { output } = await app.graphToPrompt(graph);
        const [recorded, history] = await Promise.all([lastTrace().catch(() => null), lastNativeOutputs().catch(() => [])]);
        body.replaceChildren();
        for (const item of rendererRecords) {
            for (const [index, id] of item.ids.entries()) {
                const n = output[id];
                if (!n) continue;
                const prompt = expandValue(n.inputs.positive_prompt, output);
                const capture = recorded?.events?.find(event => event.kind === "renderer_prompt" && String(event.node_id) === id);
                const effective = capture?.fields?.find(field => field.field === "positive_prompt");
                body.append(element("h3", `Krea row ${item.row} · Pass ${index + 1}`));
                if (effective) body.append(element("p", "Last executed renderer prompt", "status"), element("pre", effective.text));
                else {
                    const image = history.map(record => record.outputs?.[id]?.images?.[0]).find(Boolean) ?? recorded?.assets?.find(asset => String(asset.node_id) === id && asset.kind === "comfy_image");
                    if (image) appendSavedParameters(body, image);
                    else body.append(element("p", "No executed prompt recorded for this pass.", "status"));
                }
                body.append(element("p", "Current prompt source", "status"), element("pre", prompt.value));
            }
        }
    });
    panel.append(section);
}

function mount(node, row, graph) {
    if (attached.has(node)) return;
    const oldText = node.widgets?.find(w => w.name === "text" || w.type === "customtext");
    const status = document.createElement("style");
    status.textContent = style;
    const body = element("div", undefined, "llama-v2-workbench");
    body.dataset.row = row.index;
    body.append(status);
    const left = element("section");
    const middle = element("section");
    const right = element("section");
    const editor = element("div");
    const lock = button("", () => setEditing(graph, !editing(graph)));
    const lockState = element("p", undefined, "status");
    const drawControls = () => {
        const previous = editor.childElementCount
            ? new Set([...editor.querySelectorAll(":scope > details[open] > summary")].map(summary => summary.textContent)) : undefined;
        lock.textContent = editing(graph) ? "Lock inputs" : "Unlock inputs";
        lock.setAttribute("aria-pressed", String(editing(graph)));
        lockState.textContent = editing(graph) ? "V2 inputs are editable in this tab." : "Inputs locked against accidental edits.";
        editor.replaceChildren();
        groupFields(editor, row.sections, graph, previous);
    };
    left.append(element("h1", row.name, "row-heading"), lock, lockState, editor);
    editState.get(graph).refresh.add(drawControls);
    drawControls();
    middle.append(element("h2", "Processing subgraphs"));
    for (const step of row.steps) if (findNode(graph, step.id)?.subgraph) middle.append(button(step.label, () => openNode(graph, step.id), "nav-node"));
    if (row.index === 6) {
        const external = element("details");
        external.append(element("summary", "Dataset evidence tools in the dashboard"));
        const open = stage => graph.getNodeById(882)?.llamaV2OpenDashboard?.(stage);
        external.append(button("Open model datasets", () => open("evidence")),
            button("Open image and label review", () => open("annotation")),
            button("Open export and file links", () => open("export")));
        middle.append(external);
    }
    right.append(element("h2", "Inspect results"));
    showTrace(right, graph, row);
    showRenderer(right, graph, row);
    showStageRenderer(right, row);
    showIntermediate(right, row);
    showSavedArtifacts(right, row);
    showRecordedText(right, row);
    addReference(right, graph, row);
    const gallery = element("div");
    right.append(gallery);
    body.append(left, middle, right);
    if (oldText?.element) oldText.element.style.display = "none";
    if (oldText) oldText.hidden = true;
    node.addDOMWidget("llama_cpp_v2_workbench", "llama-cpp-v2", body, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 740,
        getMaxHeight: () => 753,
        getHeight: () => 748,
    });
    attached.set(node, true);
    const nativeGallery = mountGallery(gallery, manifest.outputs.rows[row.index - 1], {
        api, graphId: UUID, manifest: manifest.outputs, rowForNode,
        retained: async force => (await lastTrace(force))?.assets?.filter(asset =>
            Number(asset.row) === row.index && asset.kind === "comfy_image") ?? [],
    });
    const onRemoved = node.onRemoved;
    node.onRemoved = function (...args) {
        nativeGallery.destroy();
        editState.get(graph)?.refresh.delete(drawControls);
        return onRemoved?.apply(this, args);
    };
}

async function openLinkedWorkflow() {
    const store = app.extensionManager.workflow;
    await store.loadWorkflows();
    if (store.activeWorkflow?.path === path && app.rootGraph?.id === UUID) return;
    const workflow = store.getWorkflowByPath(path);
    if (!workflow) throw Error("The saved llama.cpp v2 workflow is unavailable.");
    const {s: workflowService} = await import("/assets/useAuthActions-oP6Vzdbp.js");
    await workflowService().openWorkflow(workflow, {initiator: "user"});
    if (store.activeWorkflow?.path !== path || app.rootGraph?.id !== UUID) throw Error("The saved llama.cpp v2 workflow ID changed.");
}

app.registerExtension({
    name: "llama.cpp.v2.workbench",
    afterConfigureGraph() {
        const graph = app.rootGraph;
        if (openRequested) {
            openRequested = false;
            if (graph?.id !== UUID) setTimeout(() => void openLinkedWorkflow().catch(error => {
                console.error("Could not open the llama.cpp v2 link.", error);
            }), 0);
        }
        if (graph?.id !== UUID) return;
        editState.set(graph, {unlocked: false, nativeDefaults: new WeakMap(), refresh: new Set()});
        for (const row of manifest.rows) {
            const node = graph.getNodeById(row.anchor);
            if (node?.properties?.llamaCppV2WorkbenchRow === row.index) mount(node, row, graph);
        }
        setNativeLock(graph, false);
        graph.setDirtyCanvas(true, true);
    },
});
