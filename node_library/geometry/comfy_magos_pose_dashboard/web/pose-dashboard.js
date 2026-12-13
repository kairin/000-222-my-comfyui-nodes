import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const BRANCHES = [
    { label: "Photo 1", editor: 540, sequence: 542, guide: 476 },
    { label: "Photo 2", editor: 544, sequence: 546, guide: 499 },
];
const GEOMETRY_NODES = new Set([
    "LoadImage", "ComfySwitchNode", "DWPreprocessor", "SinglePosePerson",
    "MagosPhotoTimeline", "DWPoseTEEditor", "DWPoseTERenderer",
    "MagosOpenPoseSequence", "GetImageSize", "ResizeAndPadImage", "PreviewImage",
]);
const BODY = [
    "Nose", "Neck", "Right shoulder", "Right elbow", "Right wrist", "Left shoulder",
    "Left elbow", "Left wrist", "Right hip", "Right knee", "Right ankle", "Left hip",
    "Left knee", "Left ankle", "Right eye", "Left eye", "Right ear", "Left ear",
];
const BONES = [
    [0,1],[0,14],[0,15],[14,16],[15,17],[1,2],[2,3],[3,4],[1,5],[5,6],
    [6,7],[1,8],[8,9],[9,10],[1,11],[11,12],[12,13],
];
const GROUPS = {body: "Body", lhand: "Left hand", rhand: "Right hand", face: "Face"};
const ILLUSTRIOUS_WORKFLOW = "/userdata/workflows%2FGenerate%2FText%20to%20Image%2FIllustrious.json";
// ComfyUI treats hashes as temporary workspace IDs and replaces them at startup.
// Keep the published landing URL detectable after that rewrite without changing
// normal workflow URLs.
const ILLUSTRIOUS_LANDING_ID = "1776ad16-c722-433e-8ac2-0a125041184e";
const MODES = {
    linear: "Linear", catmull_rom: "Smooth",
    ease_in: "Ease in", ease_out: "Ease out", ease: "Ease in and out",
};
const sessions = new WeakMap();
let visibleDialog;
let launcher;
let landingHandled = false;
let landingChecks = 0;

function requestedLandingId() {
    const urls = [location.href, ...performance.getEntriesByType("navigation").map(entry => entry.name)];
    for (const url of urls) {
        try {
            if (new URL(url, location.href).hash.slice(1) === ILLUSTRIOUS_LANDING_ID) return ILLUSTRIOUS_LANDING_ID;
        } catch { /* Ignore malformed browser performance entries. */ }
    }
    return null;
}

function isComfyStarterGraph(graph) {
    // The landing hash is an explicit request, but never silently replace a
    // real canvas. This is ComfyUI's stock 10-node starter graph as served here.
    const starterTypes = new Set([
        "SaveImage", "CLIPLoader", "VAELoader", "VAEDecode", "UNETLoader",
        "CLIPTextEncode", "EmptySD3LatentImage", "ModelSamplingAuraFlow", "KSampler",
    ]);
    const nodes = graph?._nodes || [];
    return nodes.length === 10 && nodes.every(node => starterTypes.has(node.type));
}

async function openRequestedIllustriousCanvas() {
    const response = await api.fetchApi(ILLUSTRIOUS_WORKFLOW);
    const workflow = await jsonResponse(response);
    if (!Array.isArray(workflow?.nodes) || !Array.isArray(workflow?.links)) {
        throw new Error("ComfyUI did not return the saved Illustrious workflow.");
    }
    await app.loadGraphData(workflow);
    // Keep the requested canvas visible on arrival. The prominent launcher is
    // the explicit entry point for the modal dashboard.
}

function showProtectedLanding(graph) {
    if (!launcher || launcher.dataset.landingProtected) return;
    launcher.dataset.landingProtected = "true";
    launcher.textContent = "Open requested Illustrious canvas";
    launcher.title = "Your current canvas was kept. Click to open the requested Illustrious workflow.";
    launcher.onclick = () => {
        if (window.confirm("Open the requested Illustrious workflow? This replaces the current canvas. Save any unsaved work first.")) {
            void openRequestedIllustriousCanvas().catch(error => { launcher.title = error.message; });
        }
    };
}

function handleLiteralLanding(graph) {
    if (landingHandled || !requestedLandingId() || graph !== app.graph) return;
    // Extensions are registered before ComfyUI has populated its starter graph.
    // Wait for that population so an empty transient graph is never mistaken for
    // a user's canvas.
    if (!(graph?._nodes || []).length && landingChecks++ < 20) {
        setTimeout(() => handleLiteralLanding(app.graph), 100);
        return;
    }
    landingHandled = true;
    if (!isComfyStarterGraph(graph)) {
        showProtectedLanding(graph);
        return;
    }
    void openRequestedIllustriousCanvas().catch(error => {
        if (launcher) launcher.title = `Could not open requested Illustrious workflow: ${error.message}`;
    });
}

function supportedGraph(graph) {
    return Boolean(graph) && BRANCHES.every(({editor, sequence, guide}) =>
        graph.getNodeById(editor)?.type === "DWPoseTEEditor" &&
        graph.getNodeById(sequence)?.type === "MagosOpenPoseSequence" &&
        graph.getNodeById(guide)?.type === "PreviewImage");
}

async function openIllustriousWorkflow() {
    const message = "Open the Illustrious workflow? This replaces the current canvas only after you confirm. Save the current workflow first if you need to keep unsaved changes.";
    if (!window.confirm(message)) return;
    const response = await api.fetchApi(ILLUSTRIOUS_WORKFLOW);
    const workflow = await jsonResponse(response);
    if (!Array.isArray(workflow?.nodes) || !Array.isArray(workflow?.links)) {
        throw new Error("ComfyUI did not return a workflow document.");
    }
    await app.loadGraphData(workflow);
}

function auditRows(branch) {
    const downstream = branch.label === "Photo 1" ? "Photo 1 masked inpaint" : "the next image-generation stage";
    return [
        ["Source photo + detected pose", "Load the source and read its skeleton", "Pose landmarks enter the editor"],
        ["Pose landmarks + frame keyframes", "Edit joints and interpolation", "OpenPose sequence goes to the renderer"],
        ["OpenPose sequence", "Render the three-frame pose guides", `Guides hand off to ${downstream}`],
    ];
}

function element(tag, text, className) {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (className) el.className = className;
    return el;
}

function button(text, action, className) {
    const el = element("button", text, className);
    el.type = "button";
    el.addEventListener("click", action);
    return el;
}

function widget(node, name) {
    return node?.widgets?.find(item => item.name === name);
}

function readState(value) {
    try {
        const state = JSON.parse(value || "{}");
        return {...state, overrides: state.overrides || {}};
    } catch {
        return {overrides: {}};
    }
}

const labelFor = (group, index) => group === "body" ? BODY[index] || `Body point ${index + 1}`
    : group === "face" ? `Face point ${index + 1}`
    : index === 0 ? "Wrist" : `${["Thumb", "Index", "Middle", "Ring", "Little"][Math.floor((index - 1) / 4)]} ${(index - 1) % 4 + 1}`;

function frameIndices(state) {
    return [...new Set([0, ...Object.keys(state.overrides).map(Number)])].sort((a,b) => a - b);
}

function guidePrompt(prompt, id) {
    const subset = {};
    function visit(key) {
        if (subset[key]) return;
        const node = prompt[key];
        if (!node || !GEOMETRY_NODES.has(node.class_type)) {
            throw new Error("The pose preview is connected to an unexpected node.");
        }
        subset[key] = node;
        for (const input of Object.values(node.inputs)) {
            if (Array.isArray(input) && input.length === 2 && typeof input[0] === "string") visit(input[0]);
        }
    }
    visit(String(id));
    return subset;
}

async function jsonResponse(response) {
    if (!response.ok) {
        const message = await response.text();
        try {
            const error = JSON.parse(message);
            throw new Error(error.error?.message || (typeof error.error === "string" ? error.error : message));
        } catch (error) {
            if (error instanceof SyntaxError) throw new Error(message);
            throw error;
        }
    }
    return response.json();
}

async function queueGuide(branch) {
    const {output: prompt} = await app.graphToPrompt();
    const subset = guidePrompt(prompt, branch.guide);
    if (branch.data && branch.changed && !branch.stale) {
        subset[branch.editor].inputs.editor_state_json = JSON.stringify(branch.draft);
        subset[branch.sequence].inputs.keyframes_only = branch.keyOnly;
    }
    const job = await jsonResponse(await api.fetchApi("/prompt", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            client_id: api.clientId, prompt: subset, partial_execution_targets: [String(branch.guide)],
        }),
    }));
    if (!job.prompt_id || Object.keys(job.node_errors || {}).length) {
        throw new Error("ComfyUI could not queue the pose guide. Check the photo and pose selection.");
    }
    for (let checks = 0; checks < 120; checks++) {
        await new Promise(resolve => setTimeout(resolve, 750));
        const history = await jsonResponse(await api.fetchApi(`/history/${job.prompt_id}`));
        const run = history[job.prompt_id];
        if (!run) continue;
        if (run.status?.status_str !== "success") {
            const error = run.status?.messages?.find(([event]) => event === "execution_error")?.[1];
            throw new Error(error?.exception_message || "The pose guide was interrupted.");
        }
        return run.outputs?.[branch.guide]?.images || [];
    }
    throw new Error("The pose guide is still queued. Check ComfyUI and open the dashboard again.");
}

function drawSkeleton(canvas, source, edited, size, group, selected) {
    const context = canvas.getContext("2d");
    const {width, height} = size;
    canvas.width = width;
    canvas.height = height;
    context.fillStyle = "#10181b";
    context.fillRect(0, 0, width, height);
    const scale = Math.max(width, height) / 620;
    context.strokeStyle = "#1d2a2d";
    context.lineWidth = scale;
    for (let x = width / 8; x < width; x += width / 8) {
        context.beginPath(); context.moveTo(x, 0); context.lineTo(x, height); context.stroke();
    }
    for (let y = height / 8; y < height; y += height / 8) {
        context.beginPath(); context.moveTo(0, y); context.lineTo(width, y); context.stroke();
    }
    function drawLayer(frame, color, line, opacity) {
        if (!frame) return;
        context.globalAlpha = opacity;
        context.strokeStyle = color;
        context.fillStyle = color;
        context.lineCap = "round";
        context.lineWidth = line * scale;
        for (const name of new Set(["body", group])) {
            const points = frame[name] || [];
            const edges = name === "body" ? BONES : name === "face" ? []
                : Array.from({length: 20}, (_,i) => [i % 4 === 0 ? 0 : i, i + 1]);
            for (const [a,b] of edges) {
                if (!(points[a]?.[2] > 0 && points[b]?.[2] > 0)) continue;
                context.beginPath();
                context.moveTo(points[a][0], points[a][1]);
                context.lineTo(points[b][0], points[b][1]);
                context.stroke();
            }
            for (const [i,p] of points.entries()) {
                if (p[2] <= 0) continue;
                context.beginPath();
                context.arc(p[0], p[1], (name === group && selected === i ? 6 : 3.4) * scale, 0, Math.PI * 2);
                context.fill();
            }
        }
        context.globalAlpha = 1;
    }
    drawLayer(source, "#71858a", 2, .67);
    drawLayer(edited, "#65d9c4", 2.5, .94);
}

class PoseDashboard {
    constructor(graph, start) {
        this.graph = graph;
        this.items = BRANCHES.map(branch => {
            const editor = graph.getNodeById(branch.editor);
            const sequence = graph.getNodeById(branch.sequence);
            const raw = widget(editor, "editor_state_json")?.value;
            return {...branch, editorNode: editor, sequenceNode: sequence, draft: readState(raw),
                saved: raw, frame: 0, group: "body", joint: 4, keyOnly: Boolean(widget(sequence, "keyframes_only")?.value)};
        });
        this.active = start;
        this.panel = element("dialog", null, "ipd");
        document.body.append(this.panel);
        this.panel.addEventListener("close", () => { visibleDialog = null; });
    }

    get item() { return this.items[this.active]; }

    open(index) {
        this.active = index;
        this.render();
        if (!this.panel.open) this.panel.showModal();
    }

    status(item, message, error = false) {
        item.message = message;
        item.error = error;
        if (item === this.item) this.render();
    }

    async load() {
        const item = this.item;
        item.busy = true;
        this.status(item, "Loading the source skeleton and rendering its pose guides…");
        try {
            item.guideImages = await queueGuide(item);
            const data = await jsonResponse(await fetch(`/temporal-editor/data/${item.editor}`));
            if (!data.frame_count || !data.frames?.["0"]) throw new Error("No usable pose was found.");
            item.data = data;
            item.fingerprint = `${data.frame_count}:${data.width}:${data.height}:${data._content_hash || ""}`;
            item.stale = Boolean(item.draft._fingerprint && item.draft._fingerprint !== item.fingerprint);
            if (item.stale) {
                this.status(item, "The saved keyframes belong to an earlier source. Reset this draft to edit the current photo.", true);
            } else {
                item.draft._fingerprint = item.fingerprint;
                item.draft.interpolation ||= data.interpolation || "linear";
                this.status(item, `Source loaded. ${item.guideImages.length} pose guide(s) rendered.`);
            }
        } catch (error) {
            this.status(item, error.message, true);
        } finally {
            item.busy = false;
            if (item.data && !item.stale) void this.refresh(item);
            else if (item === this.item) this.render();
        }
    }

    async refresh(item) {
        const token = item.viewToken = (item.viewToken || 0) + 1;
        try {
            const frames = await jsonResponse(await fetch(`/pose-dashboard/preview/${item.editor}`, {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify(item.draft),
            }));
            if (token !== item.viewToken) return;
            item.preview = frames;
            if (item === this.item && this.panel.open) this.render();
        } catch (error) {
            if (token === item.viewToken) this.status(item, error.message, true);
        }
    }

    setJoint(item, x, y) {
        const {frame, group, joint, data, draft} = item;
        const base = data.frames["0"][group]?.[joint];
        if (!base || !Number.isFinite(x) || !Number.isFinite(y)) return;
        const key = `${group}_${joint}`;
        if (frame > 0) {
            draft.overrides[0] ||= {};
            draft.overrides[0][key] ||= [...base];
        }
        const from = item.preview?.[frame]?.[group]?.[joint] || base;
        draft.overrides[frame] ||= {};
        draft.overrides[frame][key] = [
            Math.round(Math.max(0, Math.min(data.width - 1, x)) * 10) / 10,
            Math.round(Math.max(0, Math.min(data.height - 1, y)) * 10) / 10,
            from[2] > 0 ? from[2] : 1, ...from.slice(3),
        ];
        this.changed(item);
    }

    changed(item) {
        item.changed = true;
        this.status(item, "Draft changes. Apply them before generating photos.");
        void this.refresh(item);
    }

    async apply() {
        const item = this.item;
        if (this.graph !== app.graph || this.graph.getNodeById(item.editor) !== item.editorNode) {
            this.status(item, "Open the dashboard from the active workflow.", true);
            return;
        }
        const editor = widget(item.editorNode, "editor_state_json");
        const sequence = widget(item.sequenceNode, "keyframes_only");
        if (!editor || !sequence) return;
        if (editor.value !== item.saved) {
            this.status(item, "The editor was changed elsewhere. Close and reopen the dashboard to load that configuration.", true);
            return;
        }
        editor.value = JSON.stringify(item.draft);
        sequence.value = item.keyOnly;
        item.saved = editor.value;
        item.changed = false;
        this.graph.change?.();
        app.canvas?.setDirty(true, true);
        this.status(item, "Applied to the workflow. Save the workflow to keep these settings after reload.");
        try {
            await jsonResponse(await fetch(`/temporal-editor/state/${item.editor}`, {
                method: "POST", headers: {"Content-Type": "application/json"}, body: editor.value,
            }));
        } catch {
            this.status(item, "Applied to the workflow. Queue the guide again to sync the Magos editor.");
        }
    }

    render() {
        const item = this.item;
        this.panel.replaceChildren();
        const header = element("header", null, "ipd-header");
        header.append(element("h2", "Pose dashboard"),
            button("Close", () => this.panel.close(), "ipd-close"));
        const tabs = element("nav", null, "ipd-tabs");
        tabs.setAttribute("aria-label", "Pose branches");
        this.items.forEach((branch, i) => {
            const tab = button(branch.label + (branch.changed ? " •" : ""), () => this.open(i));
            tab.setAttribute("aria-pressed", String(i === this.active));
            tabs.append(tab);
        });
        const bar = element("div", null, "ipd-actions");
        const load = button(item.data ? "Render pose guides" : "Load pose guides", () => void this.load());
        load.disabled = Boolean(item.busy);
        const apply = button("Apply changes", () => void this.apply(), "ipd-primary");
        apply.disabled = !item.changed || Boolean(item.busy || item.stale);
        bar.append(load, apply);
        if (item.stale) {
            bar.append(button("Reset draft for this source", () => {
                item.draft = {_fingerprint:item.fingerprint, overrides:{}, interpolation:"linear"};
                item.frame = 0;
                item.stale = false;
                this.changed(item);
            }));
        }
        const receipt = element("p", item.message || "Load a photo’s pose guide to edit its individual frames.", "ipd-status");
        receipt.setAttribute("role", "status");
        if (item.error) receipt.classList.add("ipd-error");
        const audit = element("section", null, "ipd-audit");
        audit.setAttribute("aria-label", "Stage audit and handoffs");
        audit.append(element("h3", "Stage audit and handoffs"));
        const stages = element("div", null, "ipd-audit-stages");
        this.items.forEach(branch => {
            const stage = element("section", null, "ipd-audit-stage");
            stage.append(element("h4", branch.label));
            const rows = element("div", null, "ipd-audit-rows");
            auditRows(branch).forEach(([used, step, handoff], index) => {
                const row = element("article", null, "ipd-audit-row");
                row.setAttribute("data-audit-row", String(index + 1));
                const field = (label, value) => {
                    const cell = element("p", null, "ipd-audit-cell");
                    cell.append(element("strong", label), document.createTextNode(value));
                    return cell;
                };
                row.append(field("Used: ", used), field("Step: ", step), field("Hands off: ", handoff));
                rows.append(row);
            });
            stage.append(rows);
            stages.append(stage);
        });
        audit.append(stages);
        this.panel.append(header, tabs, audit, bar, receipt);
        if (!supportedGraph(this.graph)) {
            receipt.textContent = "This dashboard is ready, but this graph is not the Illustrious pose workflow. Open that workflow to load or edit pose guides.";
            receipt.classList.add("ipd-error");
            load.disabled = true;
            apply.disabled = true;
            const openWorkflow = button("Open Illustrious workflow", async () => {
                openWorkflow.disabled = true;
                try {
                    await openIllustriousWorkflow();
                    this.panel.close();
                    openDashboard(app.graph, 0);
                } catch (error) {
                    receipt.textContent = `Could not open the Illustrious workflow: ${error.message}`;
                    receipt.classList.add("ipd-error");
                    openWorkflow.disabled = false;
                }
            }, "ipd-primary ipd-open-workflow");
            openWorkflow.title = "Fetches the saved Illustrious workflow after confirmation; it never saves or silently replaces unsaved work.";
            bar.append(openWorkflow);
            return;
        }
        if (!item.data || item.stale) return;

        const {data, draft, frame, group, joint} = item;
        const indices = frameIndices(draft);
        const count = item.keyOnly ? indices.length : indices.at(-1) + 1;
        const workspace = element("div", null, "ipd-workspace");
        const frames = element("section", null, "ipd-pane ipd-frames");
        frames.append(element("h3", "Frames"),
            element("p", `${count} ${count === 1 ? "image" : "images"} when queued`, "ipd-muted"));
        const frameList = element("div", null, "ipd-frame-list");
        for (let i = 0; i < data.frame_count; i++) {
            const marked = indices.includes(i);
            const text = i === 0 ? "Source" : marked ? "Keyframe" : i < count && !item.keyOnly ? "In-between" : "";
            const row = button("", () => { item.frame = i; this.render(); }, "ipd-frame");
            row.setAttribute("aria-pressed", String(frame === i));
            row.append(element("span", `Frame ${i + 1}`), element("small", text));
            frameList.append(row);
        }
        const keyOnly = element("input");
        keyOnly.type = "checkbox";
        keyOnly.checked = item.keyOnly;
        keyOnly.addEventListener("change", () => {
            item.keyOnly = keyOnly.checked;
            this.changed(item);
        });
        const keyLabel = element("label", null, "ipd-checkbox");
        keyLabel.append(keyOnly, document.createTextNode("Keyframes only"));
        frames.append(frameList, keyLabel);

        const center = element("section", null, "ipd-pane ipd-stage");
        const legend = element("div", null, "ipd-legend");
        legend.append(element("span", "Source", "ipd-legend-source"),
            element("span", `Frame ${frame + 1}`, "ipd-legend-edit"));
        const canvas = element("canvas");
        canvas.setAttribute("aria-label", `Source skeleton and frame ${frame + 1} overlay`);
        const activeFrame = item.preview?.[frame] || data.frames[frame];
        drawSkeleton(canvas, data.frames["0"], activeFrame, data, group, joint);
        canvas.addEventListener("click", event => {
            const rect = canvas.getBoundingClientRect();
            const x = (event.clientX - rect.left) * data.width / rect.width;
            const y = (event.clientY - rect.top) * data.height / rect.height;
            const closest = (activeFrame[group] || []).map((point, index) =>
                [index, point[2] > 0 ? Math.hypot(point[0] - x, point[1] - y) : Infinity])
                .sort((a,b) => a[1] - b[1])[0];
            if (closest?.[1] < 11 * Math.max(data.width,data.height) / 620) {
                item.joint = closest[0];
                this.render();
            } else {
                this.setJoint(item, x, y);
            }
        });
        center.append(legend, element("p", "Select a joint, then click its new position or enter coordinates.", "ipd-muted"), canvas);
        if (item.guideImages?.length) {
            const caption = element("details", null, "ipd-generated");
            caption.append(element("summary", `Last rendered guides (${item.guideImages.length})`));
            const strip = element("div", null, "ipd-strip");
            item.guideImages.forEach((image, index) => {
                const thumb = new Image();
                thumb.loading = "lazy";
                thumb.alt = `Last rendered pose guide ${index + 1}`;
                thumb.src = api.apiURL(`/view?${new URLSearchParams(image)}`);
                strip.append(thumb);
            });
            caption.append(strip);
            center.append(caption);
        }

        const controls = element("section", null, "ipd-pane ipd-controls");
        controls.append(element("h3", `Configure frame ${frame + 1}`));
        const selectField = (title, options, selected, onChange) => {
            const label = element("label", title, "ipd-field");
            const select = element("select");
            select.setAttribute("aria-label", title);
            for (const [value, caption] of options) {
                const option = element("option", caption);
                option.value = value;
                option.selected = String(value) === String(selected);
                select.append(option);
            }
            select.addEventListener("change", () => onChange(select.value));
            label.append(select);
            return label;
        };
        controls.append(selectField("Landmarks", Object.entries(GROUPS).filter(([key]) => data.frames["0"][key]),
            group, value => { item.group = value; item.joint = 0; this.render(); }));
        const points = data.frames["0"][group] || [];
        controls.append(selectField("Joint", points.map((_, index) => [index, labelFor(group, index)]),
            joint, value => { item.joint = Number(value); this.render(); }));
        const current = activeFrame[group]?.[joint] || [0,0,0];
        const coordinateForm = element("form");
        const coordinates = element("div", null, "ipd-coordinates");
        const fields = ["X", "Y"].map((axis, i) => {
            const label = element("label", `${axis} position (px)`, "ipd-field");
            const input = element("input");
            input.type = "number";
            input.min = "0";
            input.max = String((i === 0 ? data.width : data.height) - 1);
            input.step = "0.1";
            input.value = String(Math.round(current[i] * 10) / 10);
            input.setAttribute("aria-label", `${axis} position (px)`);
            label.append(input);
            coordinates.append(label);
            return input;
        });
        const setPosition = element("button", "Set joint position", "ipd-set-joint");
        setPosition.type = "submit";
        coordinateForm.append(coordinates, setPosition);
        coordinateForm.addEventListener("submit", event => {
            event.preventDefault();
            if (fields.every(field => field.value !== "" && field.checkValidity())) {
                this.setJoint(item, Number(fields[0].value), Number(fields[1].value));
            }
        });
        const availableModes = {...MODES};
        if (draft.interpolation && !(draft.interpolation in availableModes)) {
            availableModes[draft.interpolation] = "Keep existing interpolation";
        }
        controls.append(coordinateForm, selectField("Between keyframes", Object.entries(availableModes), draft.interpolation,
            value => { draft.interpolation = value; this.changed(item); }));

        const existing = draft.overrides[frame] || {};
        const edits = Object.entries(existing).filter(([key]) => /^(?:body|lhand|rhand|face)_\d+$/.test(key));
        controls.append(element("h4", "Changes in this frame"));
        if (!edits.length) controls.append(element("p", "No joints keyed on this frame.", "ipd-muted"));
        for (const [key, values] of edits) {
            const [part, index] = key.split("_");
            if (!Array.isArray(values)) continue;
            const row = element("div", null, "ipd-edit");
            row.append(button(`${labelFor(part, Number(index))} · ${values.slice(0,2).map(v => v ?? "—").join(", ")}`, () => {
                item.group = part;
                item.joint = Number(index);
                this.render();
            }), button("Remove", () => {
                delete draft.overrides[frame][key];
                if (!Object.keys(draft.overrides[frame]).length) delete draft.overrides[frame];
                if (draft.tweens?.[frame]) delete draft.tweens[frame][key];
                this.changed(item);
            }));
            controls.append(row);
        }
        workspace.append(frames,center,controls);
        this.panel.append(workspace);
    }
}

function openDashboard(graph, index) {
    let dashboard = sessions.get(graph);
    if (!dashboard || (!dashboard.panel.open && dashboard.items.some(item =>
        graph.getNodeById(item.editor) !== item.editorNode ||
        widget(item.editorNode,"editor_state_json")?.value !== item.saved))) {
        dashboard?.panel.remove();
        dashboard = new PoseDashboard(graph, index);
        sessions.set(graph, dashboard);
    }
    if (visibleDialog && visibleDialog !== dashboard.panel) visibleDialog.close();
    visibleDialog = dashboard.panel;
    dashboard.open(index);
}

function addButtons(graph) {
    const supported = supportedGraph(graph);
    if (launcher && graph === app.graph) {
        launcher.hidden = false;
        launcher.title = supported ? "Open the Illustrious pose dashboard" : "Open the pose dashboard; load the Illustrious workflow to edit guides";
    }
    handleLiteralLanding(graph);
    if (!supported) return;
    BRANCHES.forEach(({editor}, index) => {
        const node = graph.getNodeById(editor);
        if (node.widgets?.some(w => w.name === "Open Pose Dashboard")) return;
        const control = node.addWidget("button", "Open Pose Dashboard", null, () => openDashboard(graph,index));
        control.serialize = false;
    });
}

app.registerExtension({
    name: "Illustrious.PoseDashboard",
    setup() {
        const stylesheet = element("link");
        stylesheet.rel = "stylesheet";
        stylesheet.href = new URL("./pose-dashboard.css", import.meta.url).href;
        document.head.append(stylesheet);
        launcher = button("Pose Dashboard", () => openDashboard(app.graph, 0), "ipd-launcher");
        launcher.setAttribute("aria-label", "Pose Dashboard");
        launcher.title = "Open the pose dashboard; load the Illustrious workflow to edit guides";
        document.body.append(launcher);
        addButtons(app.graph);
    },
    afterConfigureGraph() { addButtons(app.graph); },
    afterLoadGraph() { addButtons(app.graph); },
});
