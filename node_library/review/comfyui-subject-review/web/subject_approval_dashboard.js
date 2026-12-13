import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { prepareTurnaroundGuides, verifyCurrentTurnaroundSource } from "./turnaround_calibration.js";

import { attachCoveredCandidateSource, buildDatasetPrompt, datasetImageRecord, modelFamilies, readEvidenceOutputs } from "./dataset_production.js";

const nodeType = "SubjectApprovalDashboard";
const v2Id = "b6341665-033d-4acd-88ce-001bab802478";
const workflowCanvas = () => app.rootGraph?.id === v2Id ? app.rootGraph : app.graph;
const nativeAddress = id => {
    const graph = workflowCanvas();
    return graph?.id === v2Id ? graph.extra?.llamaCppV2NativeAddresses?.[id] ?? String(id) : String(id);
};
function planNativeEvidence(spec, output, files, root, family) {
    if (!files.length) throw new Error("Choose at least one image to analyze.");
    if (!/^Subject-Datasets\/[^/]+\/model-proposals\/[^/]+$/u.test(root)) throw new Error("Invalid evidence destination.");
    const template = id => output[`${spec.node}:${id}`];
    const sharedIds = new Set(spec.shared.map(String));
    const localIds = new Set(spec.order.map(String));
    const prefix = `${spec.node}:`;
    const shared = new Map();
    const prompt = {};
    const artifacts = {};
    let sequence = 1;
    for (const [index, file] of files.entries()) {
        const local = new Map();
        for (const innerId of spec.order) {
            const id = String(innerId);
            const common = sharedIds.has(id);
            if (common && shared.has(id)) {
                local.set(id, shared.get(id));
                continue;
            }
            const address = `v2-dataset-${family}:${sequence++}`;
            local.set(id, address);
            if (common) shared.set(id, address);
        }
        for (const innerId of spec.order) {
            const id = String(innerId);
            const address = local.get(id);
            if (Object.hasOwn(prompt, address)) continue;
            const definition = template(id);
            if (!definition?.class_type) throw new Error(`Could not compile ${family} node ${id}.`);
            const declared = new Set(spec.inputs[id]);
            const inputs = {};
            for (const [name, value] of Object.entries(definition.inputs)) {
                const link = Array.isArray(value) && value.length === 2 && typeof value[0] === "string" && Number.isInteger(value[1]);
                if (!declared.has(name) && !link) continue;
                if (!link) { inputs[name] = value; continue; }
                if (!value[0].startsWith(prefix)) throw new Error(`Evidence node ${id} has an external input.`);
                const parent = value[0].slice(prefix.length);
                const literal = spec.literals[parent];
                if (literal) inputs[name] = literal === "file_names_json" ? JSON.stringify([file.path]) : template(parent)?.inputs.value;
                else if (localIds.has(parent)) inputs[name] = [local.get(parent), value[1]];
                else throw new Error(`Evidence node ${id} has an unknown source.`);
            }
            if (innerId === spec.source) inputs.image = file.name;
            const artifact = spec.artifacts[id];
            if (artifact) {
                const prefix = root + "/artifacts/" + artifact.name + "/" + String(index + 1).padStart(3, "0");
                if (Object.hasOwn(inputs, "filename_prefix")) inputs.filename_prefix = prefix;
                artifacts[address] = {index, ...artifact, prefix};
            }
            prompt[address] = {class_type:definition.class_type, inputs, _meta:definition._meta};
        }
    }
    return {prompt, artifacts, files, root};
}
async function compileV2Evidence(files, root, family) {
    const graph = workflowCanvas();
    const spec = graph?.id === v2Id ? graph.extra?.llamaCppV2EvidenceGraphs?.[family] : null;
    if (!spec) return buildDatasetPrompt(files, root, [family]);
    const native = graph.getNodeById(spec.node);
    if (!native?.subgraph || native.properties?.llamaCppV2DatasetFamily !== family) {
        throw new Error(`The native ${family} evidence processor is unavailable.`);
    }
    const originalMode = native.mode;
    try {
        native.mode = 0;
        const {output} = await app.graphToPrompt(graph);
        return planNativeEvidence(spec, output, files, root, family);
    } finally {
        native.mode = originalMode;
    }
}
const preflight = [382, 383, 662, 663, 664, 665, 666, 667, 668, 669, 670, 671, 672, 673, 674];
const comparison = [228, 908, 150, 173, 178, 183, 188, 385, 386, 460, 462, 464, 466, 468, 470];
const angles = [225, 226, 227, 280, 287, 294, 301, 308, 315, 322, 329, 337, 341, 342, 346, 347, 351, 352, 356, 357, 361, 362, 366, 367, 371, 372, 376, 377, 381];
const finalPhotos = new Set([150, 173, 178, 183, 188, 228, 280, 287, 294, 301, 308, 315, 322, 329]);
const datasetGrade = "224:11019";
const datasetVision = "224:11015";
const calibrationGate = "11038";
const datasetApproval = "11036";
const terminalGrade = "11037";
const combinedApproval = "11040";
const guideNodes = {"0": "224:1109", "45": "224:1110", "90": "224:1111", "135": "224:1112", "180": "224:1113", "225": "224:1114", "270": "224:1115", "315": "224:1116"};
const referencePhotos = {"0": "224:950", "45": "224:959", "90": "224:968", "135": "224:977", "180": "224:986", "225": "224:995", "270": "224:1004", "315": "224:1013"};
const referenceDecoders = {"0": "224:946", "45": "224:955", "90": "224:964", "135": "224:973", "180": "224:982", "225": "224:991", "270": "224:1000", "315": "224:1009"};
const referencePreviews = [1023, 1024, 1025, 1026, 1027, 1028, 1029, 1030];
const referenceDataset = [...Object.values(referencePhotos), ...Object.values(referencePhotos).map(id => "224:" + (Number(id.split(":")[1]) + 1))];
const geometryImages = [...referencePreviews, ...referenceDataset];
const downstream = new Set(["comparison", "angles", "final"]);
function machinePass(output) {
    return /^\s*PASS\|(?:9[0-9]|100)\s*$/u.test(String(output?.text?.[0] || ""));
}
function attachSkeletonExport(graph) {
    const build = "turnaround_pose_export";
    const preview = "turnaround_pose_preview";
    const fit = nativeAddress("224:235");
    if (graph[build] || graph[preview] || graph[fit]?.class_type !== "SAM3DBody_Predict") throw new Error("Current source pose fit is unavailable.");
    graph[build] = { class_type: "BuildPoseFile", inputs: {
        pose_data: [fit, 0], format: "glb", fps: 24, camera_translation: "off", track_index: 0,
        "format.mesh_style": "openpose", "format.mesh_style.marker_radius_m": 0.01, "format.mesh_style.stick_radius_m": 0.008,
        "format.mesh_style.include_hands": false, "format.mesh_style.hand_marker_radius_m": 0.005, "format.mesh_style.hand_stick_radius_m": 0.003,
        "format.mesh_style.face_style": "disabled", "format.mesh_style.face_marker_radius_m": 0, "format.bone_smooth_window": 0,
    }};
    graph[preview] = { class_type: "Preview3D", inputs: {model_file: [build, 0]} };
    return preview;
}
const stages = {
    preflight: { name: "Subject preflight", action: "Check the original", targets: preflight },
    geometry: { name: "Standing references", action: "Fit current subject and build eight standing views", targets: [...geometryImages, datasetGrade] },
    comparison: { name: "Removal comparison", action: "Approve assessed references and render", targets: [...comparison, terminalGrade] },
    angles: { name: "Reference angles", action: "Approve clean photo and create angles", targets: angles },
    final: { name: "Final passes", action: "Approve photo and run final passes", targets: [2, 5, 8, 11, 14, 38, 44, 54, 60, 66, 72, 78, 84] },
    candidates: { name: "Dataset production · Candidate views", action: "Generate 50 candidate views", targets: [856] },
    evidence: { name: "Dataset production · Model datasets", action: "Collect captions, masks, pose and depth", targets: [] },
    annotation: { name: "Dataset production · Human review", action: "Prepare per-image annotations for review", targets: [862, 863, 864] },
    export: { name: "Dataset production · Approved export", action: "Export reviewed LoRA and YOLO files", targets: [869] },
};
const approvalIds = [633, 634, 835, 836, 837];
const feedbackHeader = "\n\nDashboard feedback:\n";
const field = (id, name) => workflowCanvas()?.getNodeById(id)?.widgets?.find(item => item.name === name);
const value = (id, name = "value") => field(id, name)?.value;
function setValue(id, name, updated) {
    const widget = field(id, name);
    if (!widget) throw new Error(`Could not find workflow control ${id}.`);
    widget.value = updated;
    widget.callback?.(updated);
}
function make(tag, text, className) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
}
function button(label, press, className) {
    const element = make("button", label, className);
    element.type = "button";
    element.addEventListener("click", press);
    return element;
}
function filename(image) {
    return [image.subfolder, image.filename].filter(Boolean).join("/");
}
function originalImage() {
    const reference = String(value(3, "image") || "");
    const type = reference.match(/ \[([a-z]+)\]$/)?.[1] || "input";
    const path = reference.replace(/ \[[a-z]+\]$/, "");
    const split = path.lastIndexOf("/");
    return { filename: path.slice(split + 1), subfolder: path.slice(0, Math.max(split, 0)), type };
}
function photoLink(image, title) {
    const link = make("a", null, "review-photo");
    link.href = api.apiURL("/view?" + new URLSearchParams(image));
    link.target = "_blank";
    link.rel = "noopener";
    const picture = make("img");
    picture.src = link.href;
    picture.alt = title;
    link.append(make("span", title), picture);
    return link;
}
function sourceRevision() {
    return JSON.stringify([value(3, "image"), value(148), value(631), value(632)]);
}
function selectionRevision() {
        return JSON.stringify([value(839), value(840), value(838), value(833)]);
}
function datasetPaths() {
    return [...new Set(String(value(839) || "").split(/\r?\n/u).map(line => line.trim()).filter(line => line && !line.startsWith("#")))];
}
function datasetFile(path) {
    if (path === "@source") return originalImage();
    const separator = path.lastIndexOf("/");
    return { filename: path.slice(separator + 1), subfolder: path.slice(0, Math.max(separator, 0)), type: "output" };
}
const productionStages = ["candidates", "evidence", "annotation", "export"];
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const styles = `
.subject-review-launcher{position:fixed;right:24px;bottom:24px;z-index:10000;padding:12px 18px;border:1px solid #ffda8e;border-radius:8px;background:#e6ba65;color:#191914;font:650 15px/1.3 system-ui,sans-serif;cursor:pointer;box-shadow:0 4px 20px #0008}
.subject-review-launcher:focus-visible{outline:3px solid #8cddd0;outline-offset:3px}
.subject-review-controls.subject-approval-dashboard{width:min(760px,96vw);height:auto;max-height:92dvh;margin:auto}
.subject-review-controls::backdrop{background:#090d12d9}
.subject-review-controls .review-controls-header{display:flex;justify-content:flex-end}
.subject-review-controls .start-photo{display:block;width:100%;max-height:34dvh;object-fit:contain;background:#10161a;border-radius:6px;margin:8px 0}
.subject-review-controls .start-actions{display:flex;justify-content:flex-end;gap:8px;margin-top:14px}
.subject-review-controls .start-actions button{min-width:100px;text-align:center}

.subject-approval-dashboard{box-sizing:border-box;width:100%;height:100%;min-height:300px;overflow:auto;overscroll-behavior:contain;padding:16px;color:#e4e8ed;background:#1d252d;border:1px solid #40515d;border-radius:8px;font:14px/1.45 system-ui,sans-serif}
.subject-approval-dashboard *{box-sizing:border-box}
.subject-approval-dashboard h2{font-size:20px;line-height:1.2;margin:0 0 8px}
.subject-approval-dashboard p{margin:6px 0}
.subject-approval-dashboard button,.subject-approval-dashboard input,.subject-approval-dashboard textarea{font:inherit;color:inherit;background:#26343d;border:1px solid #536570;border-radius:5px;padding:8px}
.subject-approval-dashboard button{cursor:pointer;text-align:left}
.subject-approval-dashboard button:disabled{opacity:.55;cursor:default}
.subject-approval-dashboard button:focus-visible,.subject-approval-dashboard textarea:focus-visible,.subject-approval-dashboard input:focus-visible{outline:2px solid #8cddd0;outline-offset:2px}
.subject-approval-dashboard .next{background:#e6ba65;border-color:#ffda8e;color:#191914;font-weight:650}
.subject-approval-dashboard .selected{border-color:#7ac8cf;background:#344a54}
.subject-approval-dashboard .actions,.subject-approval-dashboard .stage-nav{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}
.subject-approval-dashboard .actions button:first-child{flex:1}
.subject-approval-dashboard label{display:block;margin-top:10px}
.subject-approval-dashboard textarea{width:100%;display:block;margin:4px 0 6px;resize:vertical}
.subject-approval-dashboard input[type=number]{width:70px;margin-left:8px}
.subject-approval-dashboard .edit-fields{margin:12px 0}
.subject-review-dialog.subject-approval-dashboard{width:min(98vw,1700px);max-width:none;height:96dvh;max-height:none;padding:clamp(10px,2vw,24px)}
.subject-review-dialog::backdrop{background:#090d12e8}
.subject-review-dialog .review-page{display:grid;height:100%;grid-template-rows:auto auto minmax(180px,1fr) auto;gap:12px}
.subject-review-dialog .review-toolbar,.subject-review-dialog .review-actions{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.subject-review-dialog .review-progress{margin-right:auto}
.subject-review-dialog .review-scope{margin:0;overflow-wrap:anywhere}
.subject-review-dialog .review-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;min-height:0}
.subject-review-dialog .review-photo{display:grid;grid-template-rows:auto minmax(0,1fr);min-height:0;min-width:0;gap:6px;color:inherit;text-decoration:none}
.subject-review-dialog .review-photo span{overflow-wrap:anywhere;font-weight:650}
.subject-review-dialog .review-photo img{width:100%;height:100%;min-height:0;object-fit:contain;background:#10161a;border:1px solid #40515d;border-radius:5px}
.subject-review-dialog .review-form label{margin-top:0}
.subject-review-dialog .review-form textarea{resize:none}
.subject-review-dialog .review-decision{font-weight:650}
.subject-review-dialog .choice-symbol{min-width:44px;text-align:center;font-size:20px;font-weight:700}
.subject-review-dialog .choice-reject{color:#ffad9f}
.subject-review-dialog .choice-possible{color:#9ae7b6}
.subject-approval-dashboard .saved-feedback{margin:6px 0;padding:8px 10px;border-left:3px solid #7ac8cf;color:#d9e9eb;overflow-wrap:anywhere}
.subject-approval-dashboard .saved-feedback p{margin:4px 0 0}
.subject-review-dialog .review-decision.flagged{color:#ffad9f}
.subject-approval-dashboard .stage-text{white-space:pre-wrap;padding:7px;border-left:2px solid #506670;overflow-wrap:anywhere}
.subject-approval-dashboard .message{min-height:23px;color:#c5e3db}
.subject-approval-dashboard .error{color:#ffad9f}
.subject-approval-dashboard details summary{cursor:pointer;font-weight:630}
`;

function apiForDashboard(node) {
    return new Proxy(api, {
        get(target, key) {
            if (key === "fetchApi") return (route, options) => {
                const graph = node.graph;
                if (route !== "/prompt" || options?.method !== "POST" ||
                    graph?.id !== v2Id || typeof options.body !== "string") {
                    return target.fetchApi(route, options);
                }
                const payload = JSON.parse(options.body);
                const extras = payload.extra_data ??= {};
                const metadata = extras.extra_pnginfo ??= {};
                if (!metadata.workflow) {
                    metadata.workflow = graph.serialize();
                    return target.fetchApi(route, {...options, body: JSON.stringify(payload)});
                }
                return target.fetchApi(route, options);
            };
            const value = Reflect.get(target, key, target);
            return typeof value === "function" ? value.bind(target) : value;
        },
    });
}

function installDashboard(node) {
    const api = apiForDashboard(node);
    const body = make("div", null, "subject-approval-dashboard");
    const stylesheet = make("style", styles);
    document.head.append(stylesheet);
    const content = make("div");
    body.append(content);
    const evaluation = make("dialog", null, "subject-approval-dashboard subject-review-dialog");
    const reviewContent = make("div", null, "review-page");
    evaluation.append(reviewContent);
    document.body.append(evaluation);
    const controls = make("dialog", null, "subject-approval-dashboard subject-review-controls");
    const controlsHeader = make("div", null, "review-controls-header");
    controlsHeader.append(button("Close controls", () => controls.close()));
    controls.append(controlsHeader);
    const launcher = button("Review workflow", openControls, "subject-review-launcher");
    // The graph and widget values are assigned after nodeCreated.
    const ready = () => node.mode !== 2 && node.graph && node.graph === workflowCanvas() &&
        node.graph.getNodeById(node.id) === node &&
        [[3, "image"], [148, "value"], [631, "value"], [632, "value"]].every(
            ([id, name]) => node.graph.getNodeById(id)?.widgets?.some(widget => widget.name === name)
        );
    launcher.reviewReady = ready;
    document.body.append(controls);
    controls.addEventListener("close", () => {
        if (!controls.open && content.parentNode === controls) body.append(content);
    });
    function openControls() {
        if (routing || !ready()) return;
        evaluation.close();
        controls.append(content);
        if (!controls.open) controls.showModal();
        render();
        void syncChatFeedback();
        void syncReferenceRun();
    }
    let openedV2Production = false;
    node.llamaV2OpenDashboard = stage => {
        if (node.graph?.id !== v2Id || !productionStages.includes(stage) || routing) return false;
        openedV2Production = true;
        showStage(stage);
        openControls();
        return true;
    };
    const key = "comfy-subject-approval-dashboard-v3";
    const initial = { completed: {}, imageReviews: {}, feedbackReceipts: {}, reviewDrafts: {}, appliedIssues: {}, possible: {}, importedFeedback: {}, selected: "", stage: "preflight" };
    let stored = initial;
    try {
        const data = sessionStorage.getItem(key);
        if (data) stored = { ...initial, ...JSON.parse(data) };
    } catch { /* The dashboard remains usable without session storage. */ }
    let state = stored;
    const receiptKey = (stage, id) => JSON.stringify([stage, id]);
    for (const [key, review] of Object.entries(state.imageReviews)) {
        if (!review.issue) continue;
        const [stage, id] = JSON.parse(key);
        if (review.route === "later") continue;
        state.feedbackReceipts[receiptKey(stage, id)] ??= { ...review, route: "current" };
        if (!review.route) state.appliedIssues[key] ??= { ...review, route: "current" };
    }
    if (state.handRepairRevision !== "five-digit") {
        state.completed = state.completed.preflight ? { preflight: state.completed.preflight } : {};
        state.selected = "";
        state.stage = state.completed.preflight ? "comparison" : "preflight";
        state.pending = null;
        state.handRepairRevision = "five-digit";
        try { sessionStorage.setItem(key, JSON.stringify(state)); } catch { /* Keep in memory. */ }
    }
    let active = null;
    let resumeScheduled = false;
    let routing = false;
    let routingFallback = null;
    let reviewNotice = "";
    evaluation.addEventListener("cancel", event => { if (routing) event.preventDefault(); });
    evaluation.addEventListener("close", () => {
        if (!evaluation.open) {
            state.reviewOpen = false;
            persist();
        }
    });
    let notice = "";
    let error = false;
    let page = 0;
    let disposed = false;
    let uploading = false;
    let editingMask = false;

    let editDrafts = {};
    const laterKey = "comfy-subject-review-later-edits";
    let later = {};
    try { later = JSON.parse(localStorage.getItem(laterKey) || "{}"); } catch { /* Keep in memory. */ }
    let laterOpen = false;
    let shortlistOpen = false;
    const archiveKey = "comfy-subject-review-feedback-outbox";
    let archiveQueue = [];
    let archiving = false;
    let syncingFeedback = false;
    let syncingReferenceRun = false;
    let archiveError = false;
    try { archiveQueue = JSON.parse(localStorage.getItem(archiveKey) || "[]"); } catch { /* Keep in memory. */ }
    function storeArchiveQueue() {
        try { localStorage.setItem(archiveKey, JSON.stringify(archiveQueue)); } catch { /* Keep in memory. */ }
    }
    async function archiveImage(image, folder, label) {
        const photo = await api.fetchApi("/view?" + new URLSearchParams(image));
        if (photo.status === 404) return null;
        if (!photo.ok) throw new Error("A review image is unavailable for archiving.");
        const extension = image.filename.match(/\.[a-z0-9]+$/i)?.[0] || ".png";
        const data = new FormData();
        data.append("image", await photo.blob(), label + extension);
        data.append("type", "input");
        data.append("subfolder", folder);
        data.append("overwrite", "true");
        const upload = await api.fetchApi("/upload/image", { method: "POST", body: data });
        if (!upload.ok) throw new Error("Could not archive the review image.");
        return await upload.json();
    }
    function addNegativeExample(entry) {
        archiveQueue.push({
            version: 1, id: crypto.randomUUID(), recordedAt: new Date().toISOString(),
            label: "rejected", ...entry,
        });
        storeArchiveQueue();
        void writeFeedbackArchive();
    }
    async function writeFeedbackArchive() {
        if (archiving) return;
        archiving = true;
        try {
            while (archiveQueue.length) {
                const entry = archiveQueue[0];
                const folder = `subject-review/feedback/${entry.id}`;
                if (!entry.images) {
                    const [original, candidate] = await Promise.all([
                        archiveImage(entry.original, folder, "original"),
                        archiveImage(entry.candidate, folder, "candidate"),
                    ]);
                    entry.images = { original, candidate };
                    entry.missingImages = Object.keys(entry.images).filter(role => !entry.images[role]);
                    storeArchiveQueue();
                }
                const file = encodeURIComponent(`subject-review/feedback/${entry.id}.json`);
                const response = await api.fetchApi(`/userdata/${file}?overwrite=true`, {
                    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(entry),
                });
                if (!response.ok) throw new Error("Could not save the feedback record.");
                archiveQueue.shift();
                storeArchiveQueue();
            }
            archiveError = false;
        } catch {
            archiveError = true;
        } finally {
            archiving = false;
            if (!disposed && !evaluation.open) render();
        }
    }
    async function syncReferenceRun() {
        if (syncingReferenceRun || disposed || active || routing || complete("geometry")) return;
        syncingReferenceRun = true;
        try {
            const path = encodeURIComponent("subject-review/reference-run.json");
            const response = await api.fetchApi(`/userdata/${path}`, { cache: "no-store" });
            if (!response.ok || disposed || active || complete("geometry")) return;
            const remote = await response.json();
            const source = JSON.stringify(remote.sourceInputs);
            if (source !== sourceRevision() || state.externalReferenceJob === remote.id) return;
            state.externalReferenceJob = remote.id;
            state.source = source;
            state.started = true;
            state.stage = "geometry";
            state.completed.preflight ??= { outputs: {} };
            page = 0;
            active = "geometry";
            notice = "Building the reference dataset. The hand redraw is waiting.";
            const job = { id: remote.id, stage: "geometry", source, previousIds: remote.previousIds, annotations: selectionRevision() };
            state.pending = job;
            persist();
            openControls();
            await finish(job);
        } catch { /* The local controls remain available if the shared run cannot be read. */ }
        finally { syncingReferenceRun = false; }
    }
    async function syncChatFeedback() {
        if (syncingFeedback || disposed || !state.source || routing || active ||
            (!controls.open && !evaluation.open && !Object.keys(state.completed).length)) return;
        syncingFeedback = true;
        try {
            const path = encodeURIComponent("subject-review/review-inbox.json");
            const response = await api.fetchApi(`/userdata/${path}`, { cache: "no-store" });
            if (!response.ok || disposed) return;
            const records = await response.json();
            let updated = false;
            const currentOriginal = originalImage();
            for (const entry of records) {
                if (state.importedFeedback[entry.id] || entry.request !== value(148) ||
                    entry.original.type !== currentOriginal.type ||
                    filename(entry.original) !== filename(currentOriginal)) continue;
                const reviewed = stageImageList(state.completed[entry.stage], entry.stage).find(({ id, image }) =>
                    id === entry.node && image.type === entry.candidate.type && filename(image) === filename(entry.candidate));
                if (!reviewed) continue;
                const key = reviewKey(entry.stage, reviewed.id, reviewed.image);
                if (entry.route === "possible") {
                    state.possible[key] = { image: reviewed.image, title: entry.title, stage: entry.stage };
                    state.imageReviews[key] ??= { id: reviewed.id, stage: entry.stage, title: entry.title, route: "possible", issue: "" };
                } else if (entry.route === "current") {
                    const review = { id: reviewed.id, stage: entry.stage, title: entry.title, filename: filename(reviewed.image),
                        issue: entry.feedback, route: entry.stage === "comparison" ? "later" : "current", assessment: entry.assessment };
                    const slot = receiptKey(entry.stage, reviewed.id);
                    if (entry.stage === "comparison") {
                        state.feedbackReceipts[slot + ":later"] = review;
                        later[entry.id] = { issue: entry.feedback, image: reviewed.image, title: entry.title };
                        try { localStorage.setItem(laterKey, JSON.stringify(later)); } catch { /* Keep in memory. */ }
                    } else {
                        state.imageReviews[key] = review;
                        state.feedbackReceipts[slot] = review;
                    }
                } else {
                    continue;
                }
                state.importedFeedback[entry.id] = true;
                updated = true;
            }
            if (updated) {
                persist();
                if (document.activeElement?.tagName !== "TEXTAREA") render();
            }
        } catch { /* A saved inbox can be picked up on the next check. */ }
        finally { syncingFeedback = false; }
    }
    function persist() {
        try { sessionStorage.setItem(key, JSON.stringify(state)); } catch { /* Keep in memory. */ }
    }
    function persistInputs() {
        state.caseInputs = sourceRevision();
        persist();
    }
    function restoreInputs() {
        const loaded = sourceRevision();
        if (state.caseInputs && state.baseInputs === loaded && state.caseInputs !== loaded) {
            const [reference, request, subject, corrections] = JSON.parse(state.caseInputs);
            setValue(3, "image", reference);
            setValue(148, "value", request);
            setValue(631, "value", subject);
            setValue(632, "value", corrections);
        }
        if (!state.baseInputs || (loaded !== state.baseInputs && loaded !== state.caseInputs)) {
            state.baseInputs = loaded;
        }
        persistInputs();
    }
    function resetRuns() {
        state.completed = {};
        state.imageReviews = {};
        state.feedbackReceipts = {};
        state.reviewDrafts = {};
        state.appliedIssues = {};
        state.possible = {};
        state.importedFeedback = {};
        state.reviewCursor = null;
        state.reviewOpen = false;
        state.feedbackJob = null;
        state.correction = null;
        evaluation.close();
        state.selected = "";
        state.stage = "preflight";
        state.pending = null;
        state.modelRun = null;
        state.coveredReference = null;
        state.datasetFields = null;
        page = 0;
        persist();
    }
    function selectionReport() {
        return String(state.completed.preflight?.outputs?.[672]?.text?.join(" ") || "");
    }
    function needsPaint() {
        return /edit mask is empty|\b0% of paint retained/i.test(selectionReport());
    }
    function complete(name) {
        const result = state.completed[name];
        if (name === "annotation" || name === "export") return result?.annotations === selectionRevision();
        if (name === "evidence") return !!result?.manifest && !result.inProgress && result.artifactCount > 0;
        if (name === "geometry") {
            return !!result?.calibration && geometryImages.every(id => result.outputs?.[id]?.images?.length) && !!result.outputs?.[datasetGrade]?.text?.[0];
        }
        return !!result;
    }
    function decisionFor(stage, { id, image }) {
        return state.imageReviews[reviewKey(stage, id, image)];
    }
    function relevantIssue(decision) {
        return !!decision?.issue && decision.stage !== "comparison" && decision.route !== "later";
    }
    function reviewReady(stage) {
        return complete(stage) && stageImageList(state.completed[stage], stage).every(item => {
            const decision = decisionFor(stage, item);
            return decision && !relevantIssue(decision);
        });
    }
    function usable(name) {
        if (state.correction && !productionStages.includes(name) && name !== state.correction.stage &&
            Object.keys(stages).indexOf(name) > Object.keys(stages).indexOf(state.correction.stage)) return false;
        if (name === "preflight") return true;
        if (name === "geometry") return reviewReady("preflight") && !needsPaint();
        if (name === "comparison") return reviewReady("geometry") && machinePass(state.completed.geometry?.outputs?.[datasetGrade]);
        if (name === "angles") return reviewReady("comparison") && !!state.selected && state.completed.comparison?.outputs?.[terminalGrade]?.text?.[0]?.startsWith("PASS:");
        if (name === "final") return reviewReady("angles") && !!state.selected && state.completed.comparison?.outputs?.[terminalGrade]?.text?.[0]?.startsWith("PASS:");
        if (name === "candidates") return complete("geometry") && state.coveredReference === state.completed.geometry.jobId;
        if (name === "evidence") return complete("candidates") || complete("geometry") && state.coveredReference === state.completed.geometry.jobId;
        if (name === "annotation") return complete("preflight") && !!datasetPaths().length;
        if (!complete("candidates") || !complete("evidence")) return false;
        const labels = stageImageList(state.completed.annotation, "annotation");
        return complete("annotation") && labels.length === datasetPaths().length && labels.length > 0 &&
            labels.every(item => {
                const decision = decisionFor("annotation", item);
                return decision?.route === "approved" && !decision.issue;
            }) && everyCaptionReviewed();
    }
    function everyCaptionReviewed() {
        try {
            const overrides = JSON.parse(String(value(840) || "{}").trim() || "{}");
            const fallback = String(value(838) || "").trim();
            return datasetPaths().every(path => {
                const caption = overrides[path]?.caption ?? fallback;
                return typeof caption === "string" && !!caption.trim();
            });
        } catch { return false; }
    }
    function nextProductionStep() {
        if (!complete("candidates")) return "candidates";
        if (!complete("evidence")) return "evidence";
        if (!complete("annotation")) return "annotation";
        if (!complete("export")) return "export";
        return "";
    }
    function nextStep() {
        if (productionStages.includes(state.stage)) return nextProductionStep();
        if (!complete("preflight")) return "preflight";
        if (state.correction?.stage === "preflight") return "preflight";
        if (!complete("geometry")) return "geometry";
        if (!machinePass(state.completed.geometry?.outputs?.[datasetGrade])) return nextProductionStep() || "geometry";
        if (state.correction) return state.correction.stage;
        if (!complete("comparison")) return "comparison";
        if (!complete("angles") && state.selected) return "angles";
        if (!complete("final") && state.selected) return "final";
        return nextProductionStep();
    }
    function editField(parent, label, id, rows = 3) {
        const wrap = make("label", label);
        const control = make("textarea");
        control.rows = rows;
        control.value = editDrafts[id] ?? value(id) ?? "";
        control.disabled = !!active;
        control.addEventListener("input", () => {
            editDrafts[id] = control.value;
            setValue(id, "value", control.value);
            if (id === 148) persistInputs();
            if ([838, 839, 840].includes(id)) {
                state.datasetFields = Object.fromEntries([838, 839, 840].map(field => [field, value(field)]));
                persist();
            }
        });
        wrap.append(control);
        parent.append(wrap);
        return control;
    }
    function stageImageList(data, stage) {
        if (!data) return [];
        const targets = stage === "geometry" ? referencePreviews : stages[stage].targets;
        return targets.filter(id => id !== 382).flatMap(id => (data.outputs?.[id]?.images || []).map(image => ({ id, image })));
    }
    function choosePhoto(image) {
        state.selected = filename(image);
        delete state.completed.angles;
        delete state.completed.final;
        setValue(219, "image", `${state.selected} [output]`);
        notice = "Photo selected. Confirm the cup is gone, the wrist connects naturally, and the hand has one thumb and four fingers.";
        persist();
        render();
    }
    function toggleDatasetImage(image) {
        const paths = new Set(String(value(839) || "").split(/\r?\n/).map(line => line.trim()).filter(Boolean));
        const path = filename(image);
        if (paths.has(path)) paths.delete(path);
        else {
            paths.delete("@source");
            paths.add(path);
        }
        const list = [...paths].join("\n");
        editDrafts[839] = list;
        setValue(839, "value", list);
        state.datasetFields = { 838: value(838), 839: list, 840: value(840) };
        delete state.completed.annotation;
        delete state.completed.export;
        persist();
        render();
    }
    function showStage(stage) {
        state.stage = stage;
        state.reviewCursor = null;
        page = 0;
        persist();
        render();
    }
    function reviewKey(stage, id, image) {
        return JSON.stringify([stage, id, image.type, filename(image)]);
    }
    function promptCorrections(stage) {
        const baseline = String(value(632) || "").split(feedbackHeader)[0].trim();
        const relevant = Object.values(state.appliedIssues).filter(review => review.stage === "preflight" || review.stage === "geometry" && stage === "comparison" || review.stage === stage && stage !== "comparison");
        if (!relevant.length) return baseline;
        const notes = relevant.map(review => `${stages[review.stage].name} · ${review.title} (${review.filename}): ${review.issue}`);
        return baseline + feedbackHeader + notes.join("\n");
    }
    function feedbackReceipt(receipt, includeTitle = false) {
        const panel = make("aside", null, "saved-feedback");
        const status = receipt.route === "later" ? "Saved for a later edit" : "Feedback saved";
        panel.append(make("strong", includeTitle ? `${receipt.title} · ${status}` : status),
            make("p", receipt.issue));
        return panel;
    }
    async function evaluateFeedback(stage, reference, image, title, problem, review, approve, select) {
        const prefix = "943:";
        if (state.feedbackJob?.review !== review || state.feedbackJob?.problem !== problem) {
            const graph = await app.graphToPrompt();
            const prompt = Object.fromEntries(Object.entries(graph.output).filter(([id]) => id.startsWith(prefix)));
            const path = item => `${filename(item)} [${item.type}]`;
            prompt[prefix + "933"].inputs.image = path(reference);
            prompt[prefix + "934"].inputs.image = path(image);
            prompt[prefix + "938"].inputs.prompt = [
                "CURRENT REQUEST: " + value(148),
                "REVIEW STAGE: " + stages[stage].name + " · " + title,
                stage === "preflight"
                    ? "During subject preflight, corrections to the selected person's identity or gender are CURRENT because they ground the requested edit. Treat the user's explicit identity correction as authoritative. The right image is a diagnostic and cannot prove that the requested edit is finished."
                    : "Judge the visible result only against the active request.",
                "USER FEEDBACK: " + problem,
            ].join("\n");
            prompt[prefix + "941"].inputs.switch = true;
            const response = await api.fetchApi("/prompt", {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({client_id: api.clientId, prompt, partial_execution_targets: [prefix + "942"]}),
            });
            const job = await response.json();
            if (!response.ok || !job.prompt_id) throw new Error(job.error?.message || "Could not queue the feedback check.");
            state.feedbackJob = { id: job.prompt_id, review, problem, approve, select };
            persist();
        }
        const done = await poll(state.feedbackJob.id);
        const raw = done.outputs?.[prefix + "942"]?.text?.[0] || "";
        const json = raw.match(/\{[^]*\}/)?.[0];
        const answer = json ? JSON.parse(json) : null;
        if (!answer || !["PASS", "FAIL", "UNCERTAIN"].includes(answer.verdict) ||
            !["CURRENT", "LATER", "UNSURE"].includes(answer.route) || typeof answer.reason !== "string") {
            throw new Error("The review model did not return a usable result.");
        }
        return answer;
    }
    function openEvaluation() {
        if (controls.open) controls.close();
        if (!evaluation.open) evaluation.showModal();
        state.reviewOpen = true;
        renderEvaluation();
        void syncChatFeedback();
    }
    function rerunReviewBatch(stage, corrections) {
        for (const correction of corrections) {
            const key = JSON.stringify([stage, correction.id, correction.filename]);
            state.appliedIssues[key] = correction;
        }
        state.correction = { stage, id: corrections[0].id, count: corrections.length, rerendered: false };
        const order = Object.keys(stages);
        for (const name of order.slice(order.indexOf(stage) + 1)) delete state.completed[name];
        if (stage === "preflight" || stage === "comparison") state.selected = "";
        notice = `Review complete. Rerunning with ${corrections.length} relevant ${corrections.length === 1 ? "issue" : "issues"}.`;
        persist();
        openControls();
        if (stage === "comparison" && !complete("geometry")) {
            notice = "Your feedback is saved. Build and review the reference dataset before redrawing the hand.";
            if (usable("geometry")) void run("geometry");
            else render();
        } else {
            void run(stage);
        }
    }
    function renderEvaluation() {
        const stage = state.stage;
        const images = stageImageList(state.completed[stage], stage);
        if (!images.length) {
            evaluation.close();
            return;
        }
        page = Math.min(page, images.length - 1);
        const { id, image } = images[page];
        const name = workflowCanvas()?.getNodeById(id)?.title || image.filename;
        const key = reviewKey(stage, id, image);
        state.reviewCursor = key;
        persist();
        const decision = state.imageReviews[key];
        const receiptSlot = receiptKey(stage, id);
        const laterId = JSON.stringify([state.source || sourceRevision(), key]);
        const isReviewed = item => !!decisionFor(stage, item);
        const reviewed = images.filter(isReviewed).length;
        const lastOutstanding = images.every((item, index) => index === page || isReviewed(item));
        const canSelect = stage === "comparison" && finalPhotos.has(id) && image.type === "output";
        const canShortlist = image.type === "output" && (canSelect || stage === "angles" && finalPhotos.has(id) ||
            stage === "final" || stage === "candidates");
        const toolbar = make("div", null, "review-toolbar");
        const progress = make("strong", `Image ${page + 1} of ${images.length} · ${reviewed} reviewed`, "review-progress");
        const previous = button("Previous", () => { page--; renderEvaluation(); });
        const next = button("Next", () => { page++; renderEvaluation(); });
        previous.disabled = routing || page === 0;
        next.disabled = routing || page === images.length - 1;
        const close = button("Close review", () => evaluation.close());
        close.disabled = routing;
        const workflow = button("Workflow controls", openControls);
        workflow.disabled = routing;
        toolbar.append(progress, previous, next, workflow, close);

        const pair = make("div", null, "review-pair");
        const annotationPath = stage === "annotation" && state.completed.annotation?.paths?.[page];
        const reference = annotationPath ? datasetFile(annotationPath) : state.completed.preflight?.outputs?.[382]?.images?.[0] || originalImage();
        pair.append(photoLink(reference, annotationPath || "Original"), photoLink(image, name));
        const form = make("div", null, "review-form");
        const label = make("label", "One issue in this image");
        const issue = make("textarea");
        issue.rows = 2;
        issue.maxLength = 300;
        issue.placeholder = stage === "comparison" ? "Optional note for a later edit"
            : "Describe one issue in the edited area, or save it for a later edit.";
        issue.value = state.reviewDrafts[key] ?? "";
        issue.addEventListener("input", () => {
            state.reviewDrafts[key] = issue.value;
            persist();
            if (stage === "comparison") flag.disabled = !!active || routing || !issue.value.trim();
            else flag.textContent = issue.value.trim() ? "Check and route issue" : "Not okay";
            defer.disabled = routing || !issue.value.trim();
        });
        label.append(issue);
        if (stage !== "comparison") form.append(label);
        const actions = make("div", null, "review-actions");
        let flag;
        function remember(problem, route) {
            const slot = route === "later" ? receiptSlot + ":later" : receiptSlot;
            state.feedbackReceipts[slot] = { stage, title: name, filename: filename(image), issue: problem, route };
        }
        function saveLater(problem) {
            later[laterId] = { issue: problem, image, title: name };
            remember(problem, "later");
            if (stage !== "comparison" && decision?.issue === problem) delete state.imageReviews[key];
            persist();
            try { localStorage.setItem(laterKey, JSON.stringify(later)); } catch { /* Keep in memory. */ }
            delete state.reviewDrafts[key];
        }
        const defer = button("Save for a later edit", () => {
            const problem = issue.value.trim().replace(/\s+/g, " ");
            if (problem) record(problem, "later");
        });
        defer.disabled = !!active || routing || !issue.value.trim();
        function record(problem, route = "approved", select = false, assessment = null) {
            if (active || routing) return;
            delete state.reviewDrafts[key];
            const entry = { id, stage, title: name, filename: filename(image), issue: problem, route, assessment };
            state.imageReviews[key] = entry;
            if (problem) {
                if (route === "later") saveLater(problem);
                else remember(problem, "current");
                state.imageReviews[key] = entry;
                addNegativeExample({
                    stage, node: id, title: name, request: value(148), original: reference, candidate: image,
                    feedback: problem, route, assessment, renderJob: state.completed[stage]?.jobId || null,
                });
                if (route === "current" && state.selected === filename(image)) state.selected = "";
            }
            if (select && route !== "current" && assessment?.verdict !== "FAIL") choosePhoto(image);
            if (images.every(isReviewed)) {
                const corrections = images.map(item => decisionFor(stage, item)).filter(relevantIssue);
                if (corrections.length) {
                    rerunReviewBatch(stage, corrections);
                    return;
                }
                state.correction = null;
                persist();
                const nextStage = nextStep();
                if (["geometry", "comparison", "angles", "final"].includes(nextStage) && usable(nextStage)) {
                    openControls();
                    void run(nextStage);
                } else if (nextStage === "export" && usable("export")) {
                    showStage("export");
                    openControls();
                } else {
                    notice = stage === "comparison" && !state.selected
                        ? "Choose a cup-free photo to continue."
                        : `${stages[stage].name} review complete.`;
                    openControls();
                }
                return;
            }
            const outstanding = images.findIndex((item, index) => index > page && !isReviewed(item));
            page = outstanding !== -1 ? outstanding : Math.max(0, images.findIndex(item => !isReviewed(item)));
            persist();
            render();
        }
        async function submitReview(approve, select = false) {
            const problem = issue.value.trim().replace(/\s+/g, " ");
            if (routing || active) return;
            if (!problem) {
                if (approve) record("", "approved", select);
                return;
            }
            routing = true;
            reviewNotice = "Sending your feedback to llama.cpp…";
            renderEvaluation();
            let assessment;
            try {
                assessment = await evaluateFeedback(stage, reference, image, name, problem, key, approve, select);
            } catch (failure) {
                notice = failure.message;
                routingFallback = key;
            } finally {
                routing = false;
                if (!disposed) {
                    state.feedbackJob = null;
                    persist();
                }
            }
            if (disposed) return;
            if (assessment) {
                const verdicts = {PASS: "Current edit passes", FAIL: "Current edit needs work", UNCERTAIN: "Current edit could not be verified"};
                notice = verdicts[assessment.verdict] + ". " + assessment.reason;
                routingFallback = null;
                reviewNotice = assessment.route === "CURRENT"
                    ? "Issue noted for this edit."
                    : assessment.route === "UNSURE"
                        ? "Issue noted for later review. llama.cpp could not determine its scope."
                        : "Issue noted for a later edit.";
                record(problem, assessment.route === "CURRENT" ? "current" : "later", select, assessment);
                return;
            }
            reviewNotice = notice;
            render();
        }
        if (stage === "comparison") {
            function noteForNextRound(disposition) {
                const problem = issue.value.trim().replace(/\s+/g, " ");
                if (problem) saveLater(problem);
                if (problem || disposition === "rejected") {
                    addNegativeExample({
                        stage, node: id, title: name, request: value(148), original: reference, candidate: image,
                        feedback: problem || "Rejected by reviewer.", route: "later",
                        label: disposition === "rejected" ? "rejected" : "issue",
                        candidateDecision: disposition || null, renderJob: state.completed[stage]?.jobId || null,
                    });
                }
                return !!problem;
            }
            const reject = button("✕", () => {
                noteForNextRound("rejected");
                delete state.possible[key];
                if (state.selected === filename(image)) state.selected = "";
                record("", "rejected");
            }, "choice-symbol choice-reject");
            reject.setAttribute("aria-label", "Reject image");
            reject.title = "Reject image";
            reject.disabled = !!active || routing;
            const possible = button("✓", () => {
                noteForNextRound(canSelect ? "possible" : "reviewed");
                if (canSelect) state.possible[key] = { image, title: name, stage };
                record("", canSelect ? "possible" : "reviewed");
            }, "choice-symbol choice-possible");
            possible.setAttribute("aria-label", canSelect ? "Mark as possible" : "Accept preview");
            possible.title = canSelect ? "Mark as possible" : "Accept preview";
            possible.disabled = !!active || routing;
            flag = button("Save note for next round", () => {
                if (!noteForNextRound()) return;
                reviewNotice = "Your note is saved for the next edit round.";
                persist();
                render();
            });
            flag.disabled = !!active || routing || !issue.value.trim();
            const optionalNote = make("details");
            optionalNote.append(make("summary", "Add note for next edit"), label, flag);
            actions.append(reject, possible);
            form.append(actions, optionalNote);
        } else {
            const approve = button(lastOutstanding ? "Approve and continue" : "Approve image", () => void submitReview(true), "next");
            approve.disabled = !!active || routing;
            flag = button(routing ? "Checking feedback…" : issue.value.trim() ? "Check and route issue" : "Not okay", () => {
                if (!issue.value.trim()) {
                    issue.focus();
                    return;
                }
                void submitReview(false);
            });
            flag.disabled = !!active || routing;
            actions.append(approve, flag, defer);

            if (routingFallback === key) {
                const retry = button("Record as a current issue", () => {
                    const problem = issue.value.trim().replace(/\s+/g, " ");
                    if (problem) record(problem, "current");
                });
                actions.append(retry);
            }
            if (canShortlist) {
                const possible = !!state.possible[key];
                const option = button(possible ? "Remove possible flag" : "Mark as possible", () => {
                    if (possible) {
                        delete state.possible[key];
                        persist();
                        render();
                    } else {
                        state.possible[key] = { image, title: name, stage };
                        record("", "possible");
                    }
                });
                option.disabled = !!active || routing || !possible && !!issue.value.trim();
                issue.addEventListener("input", () => { option.disabled = !!active || routing || !possible && !!issue.value.trim(); });
                actions.append(option);
            }
        }
        if (stage === "candidates" && image.type === "output") {
            const included = String(value(839) || "").split(/\r?\n/).includes(filename(image));
            const use = button(included ? "Selected for label review" : "Add to label review", () => toggleDatasetImage(image));
            use.disabled = !!active;
            actions.append(use);
        }
        if (state.possible[key]) actions.append(make("span", "Possible candidate", "review-decision"));
        if (decision && decision.route !== "possible") {
            const marked = decision.route === "rejected" ? "Rejected" : decision.issue ? "Issue recorded" : "Approved";
            actions.append(make("span", marked, `review-decision${decision.issue || decision.route === "rejected" ? " flagged" : ""}`));
        }
        if (stage !== "comparison") form.append(actions);
        for (const slot of [receiptSlot, receiptSlot + ":later"]) {
            const receipt = state.feedbackReceipts[slot];
            if (receipt) form.append(feedbackReceipt(receipt));
        }
        if (reviewNotice) form.append(make("p", reviewNotice));
        const scope = make("p", null, "review-scope");
        const request = String(value(148) || "").trim();
        const focus = stage === "comparison" || stage === "final"
            ? "Check the requested change and how the replacement joins the surrounding pixels."
            : "Check the evidence for the current request.";
        scope.append(make("strong", request || "Current edit"), document.createTextNode(` ${focus}`));
        reviewContent.replaceChildren(toolbar, scope, pair, form);
        const pending = state.feedbackJob;
        if (pending?.review === key && !routing && !active && !resumeScheduled && evaluation.open) {
            resumeScheduled = true;
            queueMicrotask(() => {
                resumeScheduled = false;
                if (disposed || state.feedbackJob !== pending) return;
                issue.value = pending.problem;
                void submitReview(pending.approve, pending.select);
            });
        }
    }
    async function poll(id) {
        for (let attempt = 0; attempt < 14400 && !disposed; attempt++) {
            const response = await api.fetchApi(`/history/${encodeURIComponent(id)}`);
            if (!response.ok) throw new Error("Could not read progress from ComfyUI.");
            const entry = (await response.json())[id];
            if (entry) return entry;
            await wait(attempt < 12 ? 1000 : 2500);
        }
        throw new Error("ComfyUI did not return the completed run.");
    }
    function compact(outputs, targets) {
        return Object.fromEntries(targets.flatMap(id => {
            const out = outputs?.[nativeAddress(id)] ?? outputs?.[id];
            if (!out) return [];
            const photos = out.images?.map(({ filename, subfolder, type }) => ({ filename, subfolder, type }));
            const texts = out.text?.map(text => String(text).slice(0, 35000));
            return [[id, { images: photos, text: texts }]];
        }));
    }
    async function finish(record) {
        try {
            const result = await poll(record.id);
            if (disposed) return;
            if (result.status?.status_str !== "success") {
                const issue = result.status?.messages?.find(([type]) => type === "execution_error")?.[1];
                throw new Error(issue?.exception_message || "This stage did not complete.");
            }
            if (record.source !== sourceRevision()) throw new Error("The input changed during this run. Check the original again.");
            const earlier = await Promise.all((record.previousIds || []).map(id => poll(id)));
            const merged = Object.assign({}, ...earlier.map(run => run.outputs), result.outputs);
            const outputs = compact(merged, stages[record.stage].targets);
            const imageStages = new Set(["geometry", "comparison", "angles", "final", "candidates", "annotation"]);
            const hasImage = Object.values(outputs).some(out => out.images?.length);
            if (imageStages.has(record.stage) && !hasImage) throw new Error("The run returned no images. Check the selected subject and the approval status.");
            if (record.stage === "geometry") {
                const missing = geometryImages.filter(id => !outputs[id]?.images?.length);
                if (missing.length || !outputs[datasetGrade]?.text?.[0]) throw new Error(`Reference build incomplete. ${missing.length} images or the dataset assessment are missing.`);
            }
            if (record.stage === "preflight" && !outputs[672]) throw new Error("The run returned no subject selection report.");
            if (record.stage === "export" && !outputs[869]) throw new Error("The run returned no export receipt.");
            if (record.stage === "geometry") {
                for (const name of ["comparison", "angles", "final", ...productionStages]) delete state.completed[name];
                state.coveredReference = null;
                state.modelRun = null;
                state.selected = "";
                if (state.correction?.stage === "comparison") state.correction = null;
            }
            state.completed[record.stage] = { outputs, annotations: record.annotations, jobId: record.id, calibration: record.calibration,
                paths: record.paths, outputAddresses: Object.fromEntries(Object.keys(outputs).map(id => [id,
                    Object.hasOwn(merged, nativeAddress(id)) ? nativeAddress(id) : id])) };
            if (record.stage === "candidates") {
                const pictures = outputs[856]?.images || [];
                if (pictures.length !== 50) {
                    delete state.completed.candidates;
                    throw new Error(`Expected 50 candidate views; ComfyUI returned ${pictures.length}.`);
                }
                const list = pictures.map(filename).join("\n");
                editDrafts[839] = list;
                setValue(839, "value", list);
                state.datasetFields = { 838: value(838), 839: list, 840: value(840) };
                for (const name of productionStages.slice(1)) delete state.completed[name];
                state.modelRun = null;
                state.stage = "evidence";
            }
            if (state.correction?.stage === record.stage) {
                state.correction.rerendered = true;
                for (const { id, image } of stageImageList(state.completed[record.stage], record.stage)) {
                    delete state.imageReviews[reviewKey(record.stage, id, image)];
                }
                const corrected = stageImageList(state.completed[record.stage], record.stage).findIndex(item => item.id === state.correction.id);
                page = Math.max(0, corrected);
                reviewNotice = "Review the corrected image before continuing.";
            }
            if (hasImage && state.stage === record.stage) openEvaluation();
            notice = record.stage === "geometry"
                ? `Standing references saved. Dataset assessment ${outputs[datasetGrade]?.text?.[0]}. Review all eight before redrawing.`
                : record.stage === "comparison" ? outputs[terminalGrade]?.text?.[0] || "Review each image against the original and choose the cleaned photo." : `${stages[record.stage].name} completed.`;
        } catch (failure) {
            if (disposed) return;
            error = true;
            notice = failure.message;
        } finally {
            if (!disposed) {
                active = null;
                state.pending = null;
                persist();
                render();
            }
        }
    }
    async function uploadReference(file) {
        if (!file || uploading) return;
        uploading = true;
        notice = "";
        error = false;
        render();
        try {
            const data = new FormData();
            data.append("image", file, file.name);
            data.append("type", "input");
            const response = await api.fetchApi("/upload/image", { method: "POST", body: data });
            if (!response.ok) throw new Error("Could not load the reference image.");
            const image = await response.json();
            if (!image.name) throw new Error("ComfyUI did not return the reference name.");
            const name = [image.subfolder, image.name].filter(Boolean).join("/");
            setValue(3, "image", name);
            setValue(631, "value", 0);
            setValue(632, "value", "");
            state.source = undefined;
            delete editDrafts[632];
            persistInputs();
        } catch (failure) {
            error = true;
            notice = failure.message;
        } finally {
            uploading = false;
            if (!disposed) render();
        }
    }
    async function openMask() {
        if (editingMask) return;
        editingMask = true;
        const source = workflowCanvas().getNodeById(3);
        const before = value(3, "image");
        try {
            const photo = new Image();
            photo.src = api.apiURL("/view?" + new URLSearchParams(originalImage()));
            await photo.decode();
            source.imgs = [photo];
            source.imageIndex = 0;
            const menu = [];
            source.getExtraMenuOptions(app.canvas, menu);
            const entry = menu.find(item => typeof item?.content === "string" && /Open in MaskEditor/.test(item.content));
            if (!entry?.callback) throw new Error("The reference image editor is unavailable.");
            controls.close();
            entry.callback();
            notice = "Save the mask, then return using Review workflow.";
            while (!disposed && before === value(3, "image") && !controls.open) await wait(400);
            if (!disposed && before !== value(3, "image")) {
                openControls();
                void run("preflight");
            }
        } catch (failure) {
            notice = failure.message;
            error = true;
            if (!disposed) openControls();
        } finally {
            editingMask = false;
            if (!disposed) render();
        }
    }
    async function collectEvidence() {
        if (active || routing || !usable("evidence")) return;
        const source = sourceRevision();
        const geometry = state.completed.geometry;
        const accepted = state.coveredReference === geometry?.jobId;
        const candidates = state.completed.candidates;
        const candidatePhotos = candidates?.outputs?.[856]?.images || [];
        const references = accepted ? Object.entries(referencePhotos).flatMap(([angle, id]) =>
            (geometry.outputs[id]?.images || []).map(photo => datasetImageRecord(photo, {
                origin: "synthetic_standing_reference", intended_azimuth: Number(angle), generation_job: geometry.jobId,
                generation_node: geometry.outputAddresses?.[id] ?? id, review_state: "held",
            }))) : [];
        const photos = [...references, ...candidatePhotos.map((photo, index) => datasetImageRecord(photo, {
            origin: "synthetic_candidate", sequence: index + 1, generation_job: candidates.jobId, generation_node: "856", review_state: "held",
        }))];
        const unique = [...new Map(photos.filter(photo => photo.type === "output").map(photo => [photo.path, photo])).values()];
        if (!unique.length || !geometry?.calibration?.sourceHash) {
            notice = "Confirm the current covered reference before collecting model datasets.";
            error = true;
            render();
            return;
        }
        active = "evidence";
        state.stage = "evidence";
        const token = String(value(833) || "subject").replace(/[^A-Za-z0-9_-]/gu, "-").slice(0, 60) || "subject";
        const stateKey = JSON.stringify([source, geometry.jobId, candidates?.jobId, unique.map(photo => photo.path)]);
        let scan = state.modelRun;
        if (scan?.key !== stateKey || !scan.running) {
            const runId = new Date().toISOString().replace(/[^0-9]/gu, "").slice(0, 17) + "-" + crypto.randomUUID().slice(0, 8);
            scan = { key: stateKey, source, root: `Subject-Datasets/${token}/model-proposals/${runId}`, runId, running: true, batch: 0, results: [] };
        }
        state.modelRun = scan;
        persist();
        const families = Object.keys(modelFamilies);
        const chunks = Array.from({ length: Math.ceil(unique.length / 8) }, (_, index) => unique.slice(index * 8, index * 8 + 8));
        const tasks = families.flatMap(family => chunks.map((files, chunk) => ({ family, files, chunk })));
        const manifest = `subject-review/dataset-manifests/${token}-${scan.runId}.json`;
        async function saveManifest() {
            const body = { schema: "comfyui-subject-model-datasets/v1", source_group: geometry.calibration.sourceHash, images: unique,
                pose_guides: geometry.calibration.paths, standing_assessment: geometry.outputs[datasetGrade]?.text?.[0] || null, models: modelFamilies,
                review_state: "model_proposals_only", training_eligible: false, jobs: scan.results };
            const response = await api.fetchApi("/userdata/" + encodeURIComponent(manifest) + "?overwrite=true", {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
            });
            if (!response.ok) throw new Error("Could not store the local dataset manifest.");
            state.completed.evidence = { manifest, images: unique.length, inProgress: scan.batch < tasks.length,
                failed: scan.results.filter(batch => batch.status !== "success").length,
                artifactCount: scan.results.reduce((total, batch) => total + (batch.artifacts?.length ?? 0), 0) };
        }
        try {
            for (; scan.batch < tasks.length;) {
                if (disposed || sourceRevision() !== source) return;
                const { family, files, chunk } = tasks[scan.batch];
                notice = `Model datasets ${scan.batch + 1} of ${tasks.length}. ${modelFamilies[family]}.`;
                render();
                const plan = await compileV2Evidence(files, scan.root, family);
                for (const [id, artifact] of Object.entries(plan.artifacts)) {
                    artifact.prefix += "-batch-" + (chunk + 1);
                    if (plan.prompt[id].inputs.filename_prefix) plan.prompt[id].inputs.filename_prefix = artifact.prefix;
                }
                let record;
                try {
                    if (!scan.job) {
                        const response = await api.fetchApi("/prompt", { method: "POST", headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ client_id: api.clientId, prompt: plan.prompt }) });
                        const queue = await response.json();
                        if (!response.ok || !queue.prompt_id) throw new Error(queue.error?.message || "Could not queue this model.");
                        scan.job = queue.prompt_id;
                        persist();
                    }
                    const history = await poll(scan.job);
                    if (disposed || sourceRevision() !== source) return;
                    const measured = readEvidenceOutputs(plan, history);
                    const problem = history.status?.messages?.find(([type]) => type === "execution_error")?.[1];
                    record = { family, chunk, job: scan.job, status: history.status?.status_str,
                        files: files.map(photo => photo.path), artifacts: measured.found, missing: measured.missing, error: problem?.exception_type || null };
                } catch (failure) {
                    if (disposed) return;
                    record = { family, chunk, job: scan.job || null, status: "error", files: files.map(photo => photo.path), error: failure.message };
                }
                scan.results.push(record);
                scan.batch++;
                scan.job = null;
                await saveManifest();
                persist();
            }
            scan.running = false;
            notice = `Model datasets saved. ${state.completed.evidence.artifactCount} model artifacts. Review the images and labels before approved export.`;
            state.stage = "annotation";
        } catch (failure) {
            notice = failure.message;
            error = true;
        } finally {
            if (!disposed) {
                active = null;
                persist();
                render();
            }
        }
    }
    async function run(stage) {
        if (active || routing) return;
        if (stage === "evidence") { await collectEvidence(); return; }
        reviewNotice = "";
        const revision = sourceRevision();
        if (state.source !== revision) resetRuns();
        if (!usable(stage)) { render(); return; }
        state.source = revision;
        state.started = true;
        state.stage = stage;
        page = 0;
        persistInputs();
        active = stage;
        error = false;
        notice = state.correction?.stage === stage && !state.correction.rerendered && state.correction.count
            ? `Queuing one rerun with ${state.correction.count} relevant ${state.correction.count === 1 ? "issue" : "issues"}…`
            : `Queuing ${stages[stage].name.toLowerCase()}…`;
        render();
        const previous = approvalIds.map(id => value(id));
        const corrections = value(632);
        try {
            const armed = new Set(stage === "preflight" ? [] : [633]);
            if (stage === "angles" || stage === "final") {
                armed.add(634);
                setValue(219, "image", `${state.selected} [output]`);
            }
            if (stage === "candidates") {
                armed.add(835);
                setValue(834, "value", 50);
            }
            if (stage === "annotation" || stage === "export") armed.add(836);
            if (stage === "export") armed.add(837);
            approvalIds.forEach(id => setValue(id, "value", armed.has(id)));
            setValue(632, "value", promptCorrections(stage));
            let graph;
            try {
                graph = await app.graphToPrompt();
            } finally {
                setValue(632, "value", corrections);
            }
            approvalIds.forEach((id, index) => setValue(id, "value", previous[index]));
            if (stage === "candidates") {
                const receipt = state.completed.geometry;
                const photo = receipt.outputs[referencePhotos["0"]]?.images?.[0];
                if (!photo || photo.type !== "output") throw new Error("The front covered reference is missing.");
                await verifyCurrentTurnaroundSource({ api, workflow: graph.output, sourceNode: "3", sourceHash: receipt.calibration.sourceHash,
                    assertCurrent: () => { if (sourceRevision() !== revision) throw new Error("The source changed before rendering."); } });
                attachCoveredCandidateSource(graph.output, datasetImageRecord(photo),
                    "Match the visible identity and likeness of the supplied covered character reference.");
            }
            let calibration;
            const assertCurrent = () => {
                if (disposed || sourceRevision() !== revision || state.source !== revision) {
                    throw new Error("The selected source or scope changed during calibration. Check the original again.");
                }
            };
            if (stage === "geometry" || downstream.has(stage)) {
                const prompt = graph.output;
                if (prompt[calibrationGate]?.class_type !== "PrimitiveBoolean" ||
                    prompt[datasetApproval]?.class_type !== "PrimitiveBoolean" ||
                    prompt[combinedApproval]?.class_type !== "PrimitiveBoolean" ||
                    !prompt[nativeAddress(datasetVision)]) throw new Error("Open the updated standing reference workflow before rendering.");
                if (stage === "geometry") {
                    notice = "Fitting the current source skeleton and preparing eight fresh pose guides…";
                    render();
                    const fitGraph = structuredClone(prompt);
                    const fitTarget = attachSkeletonExport(fitGraph);
                    calibration = await prepareTurnaroundGuides({api, workflow: fitGraph, sourceNode:"3", fitTargets:[fitTarget],
                        mapNodes:Object.fromEntries(Object.entries(guideNodes).map(([angle, id]) => [angle, nativeAddress(id)])), assertCurrent});
                } else {
                    const receipt = state.completed.geometry;
                    calibration = receipt?.calibration;
                    if (!calibration || !machinePass(receipt.outputs?.[datasetGrade]) || !reviewReady("geometry")) {
                        throw new Error("Build and approve the current eight-view reference dataset first.");
                    }
                    await verifyCurrentTurnaroundSource({api, workflow:prompt, sourceNode:"3", sourceHash:calibration.sourceHash, assertCurrent});
                    for (const [angle, save] of Object.entries(referencePhotos)) {
                        const photo = receipt.outputs[save]?.images?.[0];
                        if (!photo || photo.type !== "output") throw new Error(`The reviewed ${angle} degree reference is missing.`);
                        prompt[nativeAddress(referenceDecoders[angle])] = {
                            class_type:"LoadImage", inputs:{image:`${filename(photo)} [output]`},
                            _meta:{title:`Reviewed ${angle} degree reference from ${receipt.jobId}`},
                        };
                    }
                }
                assertCurrent();
                for (const [angle, original] of Object.entries(guideNodes)) {
                    const id = nativeAddress(original);
                    if (prompt[id]?.class_type !== "LoadImage" || !calibration.paths[angle]) throw new Error(`Missing calibrated guide for ${angle} degrees.`);
                    prompt[id].inputs.image = calibration.paths[angle];
                }
                const lengths = calibration.profile.lengths;
                const total = lengths.head_neck.value + lengths.torso.value + lengths.thigh.value + lengths.shin.value + .070;
                const ratios = Object.fromEntries(Object.entries(lengths).map(([name, item]) => [name, Math.round(1000 * item.value / total) / 1000]));
                prompt[nativeAddress(datasetVision)].inputs.custom_prompt += ` The current fitted rig's dimensionless ratios to total standing height are ${JSON.stringify(ratios)}. Head crown and toe extension are assumptions; the other lengths are estimates from the current 3-D fit. Treat shape estimates as uncertain and compare projected landmarks at their visible angles.`;
                prompt[calibrationGate].inputs.value = true;
                prompt[datasetApproval].inputs.value = downstream.has(stage);
                prompt[combinedApproval].inputs.value = (stage === "angles" || stage === "final") &&
                    Boolean(state.completed.comparison?.outputs?.[terminalGrade]?.text?.[0]?.startsWith("PASS:"));
            }
            const request = {
                client_id: api.clientId,
                prompt: graph.output,
                extra_data: { extra_pnginfo: { workflow: graph.workflow }, turnaround_calibration: calibration },
                partial_execution_targets: [...stages[stage].targets.map(nativeAddress),
                    ...(graph.workflow.extra?.llamaCppV2ReceiptTargets?.[stage] ?? [])].map(String),
            };
            const response = await api.fetchApi("/prompt", {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request),
            });
            const result = await response.json();
            if (!response.ok || !result.prompt_id) throw new Error(result.error?.message || "ComfyUI could not queue this stage.");
            const record = { id: result.prompt_id, stage, source: revision, annotations: selectionRevision(), calibration, paths: datasetPaths() };
            state.pending = record;
            persist();
            notice = `${stages[stage].name} is queued or running.`;
            render();
            await finish(record);
        } catch (failure) {
            approvalIds.forEach((id, index) => setValue(id, "value", previous[index]));
            error = true;
            notice = failure.message;
            active = null;
            state.pending = null;
            persist();
            render();
        }
    }
    function render() {
        if (!active && state.source && state.source !== sourceRevision()) {
            resetRuns();
            notice = "The input changed. Check the original again before approving a render.";
        }
        const stage = state.stage;
        const step = stages[stage];
        const focused = nextStep();
        const fragment = document.createDocumentFragment();
        const started = state.started || Object.keys(state.completed).length || active ||
            (openedV2Production && productionStages.includes(stage));
        fragment.append(make("h2", started ? step.name : "Start an edit"));
        if (notice || started) {
            const status = make("p", notice || "Review the current result to continue.", `message${error ? " error" : ""}`);
            status.setAttribute("role", "status");
            fragment.append(status);
        }
        if (!started) {
            const reference = originalImage();
            const label = make("label", "Reference image");
            const file = make("input");
            file.type = "file";
            file.accept = "image/*";
            file.disabled = uploading;
            file.addEventListener("change", () => void uploadReference(file.files[0]));
            label.append(file);
            fragment.append(label);
            if (reference.filename) {
                const photo = make("img", null, "start-photo");
                photo.src = api.apiURL("/view?" + new URLSearchParams(reference));
                photo.alt = "Current reference image";
                fragment.append(photo);
            }
            const request = editField(fragment, "Edit request", 148, 3);
            const start = button(uploading ? "Loading image…" : "Start", () => void run("preflight"), "next");
            const enable = () => { start.disabled = uploading || !reference.filename || !request.value.trim(); };
            request.addEventListener("input", enable);
            enable();
            const actions = make("div", null, "start-actions");
            actions.append(start);
            fragment.append(actions);
            content.replaceChildren(fragment);
            return;
        }
        if (stage === "preflight" && needsPaint()) {
            fragment.append(make("p", "Mark the area you want to change to continue."));
            const paint = button("Mark edit area", () => void openMask(), "next");
            paint.disabled = !!active || editingMask;
            fragment.append(paint);
        }
        if (stage === "preflight" && /multiple plausible subjects|subject number does not exist/i.test(selectionReport())) {
            const subject = make("label", "Subject number from the preview");
            const number = make("input");
            number.type = "number";
            number.min = 0;
            number.max = 12;
            number.value = value(631) ?? 0;
            number.disabled = !!active;
            number.addEventListener("change", () => {
                setValue(631, "value", Math.max(0, Math.min(12, Number(number.value) || 0)));
                state.source = sourceRevision();
                void run("preflight");
            });
            subject.append(number);
            fragment.append(subject);
        }
        if (stage === "angles" || stage === "final") fragment.append(make("p", state.selected ? `Selected photo: ${state.selected}` : "Choose a cup-free photo under Removal comparison."));
        if (stage === "candidates") {
            fragment.append(make("p", "Required dataset production uses ten camera views and five poses. All generated views enter human review."));
            const geometry = state.completed.geometry;
            const front = geometry?.outputs?.[referencePhotos["0"]]?.images?.[0];
            if (front) {
                const anchor = make("a", "Open the covered front reference");
                anchor.href = api.apiURL("/view?" + new URLSearchParams(front));
                anchor.target = "_blank";
                anchor.rel = "noopener";
                const confirm = make("input");
                confirm.type = "checkbox";
                confirm.checked = !!geometry.jobId && state.coveredReference === geometry.jobId;
                confirm.disabled = !!active;
                confirm.addEventListener("change", () => {
                    state.coveredReference = confirm.checked ? geometry.jobId : null;
                    persist();
                    render();
                });
                const label = make("label");
                label.append(confirm, " I checked this reference. The character wears opaque, full-coverage briefs and boots.");
                fragment.append(anchor, label);
            }
        }
        if (productionStages.includes(stage)) {
            const packageLink = make("a", "Open the covered dataset manifest");
            packageLink.href = api.apiURL("/view?" + new URLSearchParams({ filename: "manifest.json",
                subfolder: "Subject-Datasets/covered-standing/20261206", type: "output" }));
            packageLink.target = "_blank";
            packageLink.rel = "noopener";
            fragment.append(packageLink);
        }
        if (stage === "evidence" || stage === "export") {
            const receipt = state.completed.evidence;
            if (receipt) {
                const status = make("p", `${receipt.artifactCount} model artifacts recorded across ${receipt.images} frames. ${receipt.failed} failed batches. Human review is pending for model proposals.`);
                const download = make("a", "Open the model dataset manifest");
                download.href = api.apiURL("/userdata/" + encodeURIComponent(receipt.manifest));
                download.target = "_blank";
                download.rel = "noopener";
                fragment.append(status, download);
            }
        }
        if (stage === "annotation" || stage === "export") {
            const refresh = () => {
                delete state.completed.annotation;
                delete state.completed.export;
                render();
            };
            editField(fragment, "Photos to review, one path per line (@source for the original)", 839).addEventListener("change", refresh);
            editField(fragment, "Annotation corrections and per-image captions (JSON)", 840, 5).addEventListener("change", refresh);
            editField(fragment, "Reviewed default caption for selected images", 838, 2).addEventListener("change", refresh);
            if (stage === "export" && !usable("export")) {
                fragment.append(make("p", "Complete candidate generation and model datasets. Then approve each current image and its labels in Human review and supply a reviewed caption for every image."));
            }
        }
        const actions = make("div", null, "actions");
        if (complete("preflight") && !active) {
            const production = button("6 · Dataset production", () => showStage(nextProductionStep() || "export"));
            fragment.append(production);
            if (productionStages.includes(stage)) {
                const nav = make("div", null, "stage-nav");
                for (const [key, label] of Object.entries({ candidates: "Candidate views", evidence: "Model datasets",
                    annotation: "Human review", export: "Approved export" })) {
                    const tab = button(label, () => showStage(key), stage === key ? "selected" : undefined);
                    nav.append(tab);
                }
                fragment.append(nav);
            }
        }
        if (!active && !productionStages.includes(stage) && focused === "candidates" && complete("geometry")) {
            const continueButton = button("Continue to required dataset production", () => showStage("candidates"), "next");
            fragment.append(continueButton);
        }
        const next = focused && !state.correction && usable(focused) ? focused : null;
        const target = active || productionStages.includes(stage) ? stage : next || stage;
        const finished = complete(stage);
        if (active || next || !finished || error || state.correction && !state.correction.rerendered) {
            const action = button(active ? "Running…" : stages[target].action, () => void run(target), "next");
            action.disabled = !!active || routing || !usable(target);
            actions.append(action);
        }
        if (!active && !routing && !state.correction && stage === "comparison" && finished && !state.selected) {
            actions.append(button("Render new removal candidates", () => void run(stage)));
        }
        if (!active && !routing && finished) {
            const previous = Object.keys(stages).slice(0, Object.keys(stages).indexOf(stage)).reverse().find(complete);
            if (previous) actions.append(button("Previous review", () => showStage(previous)));
        }
        if (!active && !routing) actions.append(button("New edit", () => {
            resetRuns();
            state.started = false;
            state.source = undefined;
            notice = "";
            error = false;
            persist();
            render();
        }));
        if (actions.childElementCount) fragment.append(actions);
        const data = state.completed[stage];
        const images = stageImageList(data, stage);
        if (images.length) {
            const reviewed = images.filter(item => decisionFor(stage, item)).length;
            fragment.append(button(`Review images (${reviewed} of ${images.length} reviewed)`, openEvaluation));
            if (stage === "comparison" && state.selected) fragment.append(make("p", `Cup-free photo selected: ${state.selected}`));
        }
        if (archiveError) {
            const archive = make("div", null, "saved-feedback");
            archive.append(make("p", "Feedback is recorded in this browser. The image archive is pending."),
                button("Retry archive", () => void writeFeedbackArchive()));
            fragment.append(archive);
        }
        for (const receipt of Object.values(state.feedbackReceipts)) {
            if (receipt.stage === stage) fragment.append(feedbackReceipt(receipt, true));
        }
        if (Object.keys(state.possible).length) {
            const shortlist = make("details");
            shortlist.open = shortlistOpen || stage === "comparison" && reviewReady("comparison") && !state.selected;
            shortlist.addEventListener("toggle", () => { shortlistOpen = shortlist.open; });
            shortlist.append(make("summary", `Possible candidates (${Object.keys(state.possible).length})`));
            const items = make("ul");
            for (const { image, title, stage: savedStage } of Object.values(state.possible)) {
                const item = make("li");
                const link = make("a", `${title} · ${filename(image)}`);
                link.href = api.apiURL("/view?" + new URLSearchParams(image));
                link.target = "_blank";
                link.rel = "noopener";
                item.append(link);
                if (stage === "comparison" && savedStage === "comparison" && reviewReady("comparison")) {
                    const use = button(state.selected === filename(image) ? "Selected cup-free photo" : "Use this candidate",
                        () => choosePhoto(image));
                    use.disabled = !!active || routing || state.selected === filename(image);
                    item.append(" ", use);
                }
                items.append(item);
            }
            shortlist.append(items);
            fragment.append(shortlist);
        }
        if (Object.keys(later).length) {
            const future = make("details");
            future.open = laterOpen;
            future.addEventListener("toggle", () => { laterOpen = future.open; });
            future.append(make("summary", "Later edits"));
            const items = make("ul");
            for (const item of Object.values(later)) {
                const entry = make("li", item.issue + " ");
                const anchor = make("a", item.title);
                anchor.href = api.apiURL("/view?" + new URLSearchParams(item.image));
                anchor.target = "_blank";
                anchor.rel = "noopener";
                entry.append(anchor);
                if (complete("final") && state.selected && !active && !routing) {
                    entry.append(" ", button("Use for next edit", () => {
                        const reference = state.selected;
                        resetRuns();
                        state.started = false;
                        state.source = undefined;
                        setValue(3, "image", `${reference} [output]`);
                        setValue(148, "value", item.issue);
                        setValue(631, "value", 0);
                        delete editDrafts[148];
                        notice = "";
                        error = false;
                        persistInputs();
                        render();
                    }));
                }
                items.append(entry);
            }
            future.append(items);
            fragment.append(future);
        }
        for (const id of step.targets) {
            for (const text of data?.outputs?.[id]?.text || []) {
                const detail = make("details");
                detail.open = [672, 674, 863, 869].includes(id);
                detail.append(make("summary", workflowCanvas()?.getNodeById(id)?.title || "Review output"), make("div", text, "stage-text"));
                fragment.append(detail);
            }
        }
        content.replaceChildren(fragment);
        if (evaluation.open) renderEvaluation();
    }
    node.addDOMWidget("approval_dashboard", "subject-dashboard", body, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 500,
    });
    const feedbackPoll = window.setInterval(() => {
        if (controls.open || evaluation.open) {
            void syncChatFeedback();
            void syncReferenceRun();
        }
    }, 12000);
    const remove = node.onRemoved;
    node.onRemoved = function (...args) {
        disposed = true;
        window.clearInterval(feedbackPoll);
        evaluation.remove();
        controls.remove();
        launcher.remove();
        stylesheet.remove();
        return remove?.apply(this, args);
    };
    requestAnimationFrame(() => {
        if (disposed) return;
        if (!ready()) {
            content.textContent = node.mode === 2
                ? "Review controls are muted."
                : "Open the subject review workflow to use its image and edit controls.";
            return;
        }
        document.body.append(launcher);
        restoreInputs();
        if (state.source === sourceRevision() && state.datasetFields) {
            for (const [id, saved] of Object.entries(state.datasetFields)) setValue(Number(id), "value", saved);
        }
        if (archiveQueue.length) void writeFeedbackArchive();
        if (state.pending && state.pending.source === sourceRevision()) {
            active = state.pending.stage;
            notice = `${stages[active].name} is queued or running.`;
            void finish(state.pending);
        } else if (state.modelRun?.running && state.modelRun.source === sourceRevision()) {
            void collectEvidence();
        }
        const images = stageImageList(state.completed[state.stage], state.stage);
        const index = images.findIndex(({id, image}) => reviewKey(state.stage, id, image) === state.reviewCursor);
        if (state.source === sourceRevision() && state.reviewOpen && index >= 0) {
            page = index;
            openEvaluation();
        } else {
            openControls();
        }
    });
}

app.registerExtension({
    name: "subject-review.approval-dashboard",
    afterConfigureGraph() {
        for (const launcher of document.querySelectorAll(".subject-review-launcher")) {
            if (!launcher.reviewReady?.()) launcher.remove();
        }
    },
    nodeCreated(node) {
        if (node.comfyClass === nodeType || node.type === nodeType) installDashboard(node);
    },
});
