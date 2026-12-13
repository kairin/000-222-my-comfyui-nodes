import { app } from "../../scripts/app.js";

const attached = new WeakSet();
const modeAlways = 0;
const modeNever = 2;
const choiceName = "use_comfy_balance";

function origin(graph, node, name) {
    const input = node.inputs?.find(slot => slot.name === name);
    const link = input?.link == null ? null : graph.getLink(input.link);
    return link ? [link.origin_id, link.origin_slot] : null;
}

function connectNativeInputs(graph, gate) {
    const [, comfyId, arkId] = gate.properties.seedreamProviderBranches;
    const native = graph.getNodeById(comfyId);
    const ark = graph.getNodeById(arkId);
    if (!native || !ark) return;
    const refs = ark.inputs
        .filter(input => input.type === "IMAGE" && input.link != null)
        .map(input => origin(graph, ark, input.name))
        .filter(Boolean);
    const shared = new Map(refs.map((source, index) => [`model.images.image_${index + 1}`, source]));
    const prompt = origin(graph, ark, "prompt");
    if (prompt) shared.set("prompt", prompt);
    const size = origin(graph, ark, "size");
    const formatter = size && graph.getNodeById(size[0]);
    if (formatter?.type === "StringFormat") {
        const width = origin(graph, formatter, "values.a");
        const height = origin(graph, formatter, "values.b");
        if (width && height) {
            shared.set("model.width", width);
            shared.set("model.height", height);
        }
    }
    // Dynamic image sockets can shrink during graph deserialization. Reconnect
    // them by name to the same inputs used by BytePlus once the graph is loaded.
    for (const [name, source] of shared) {
        const current = origin(graph, native, name);
        if (current && current[0] === source[0] && current[1] === source[1]) continue;
        const index = native.inputs.findIndex(input => input.name === name);
        if (index < 0) continue;
        graph.getNodeById(source[0])?.connect(source[1], native, index);
    }
}

function restoreNativeInputs(graph) {
    if (!graph || graph._is_configuring) return;
    for (const node of graph._nodes) {
        if (node.properties?.seedreamProviderBranches) connectNativeInputs(graph, node);
    }
}

export function syncProviderModes(graph) {
    if (!graph || graph._is_configuring) return;
    let changed = false;
    for (const gate of graph._nodes) {
        const nested = gate.properties?.submissionProviders;
        const branches = nested ?? gate.properties?.seedreamProviderBranches;
        if (!branches) continue;
        const [choiceId, comfyId, arkId] = branches;
        const choice = graph.getNodeById(choiceId);
        const toggle = choice?.widgets?.find(widget => widget.name === choiceName);
        const enabled = gate.mode === modeAlways && choice?.mode === modeAlways;
        const comfy = toggle?.value === true;
        for (const [id, selected] of [[comfyId, comfy], [arkId, !comfy]]) {
            const generator = (nested ? gate.subgraph : graph)?.getNodeById(id);
            const target = enabled && toggle && selected ? modeAlways : modeNever;
            if (generator && generator.mode !== target) {
                generator.mode = target;
                changed = true;
            }
        }
    }
    if (changed) graph.setDirtyCanvas(true, true);
}

function attachChoice(node) {
    if (node.type !== "SeedreamProviderChoice" || attached.has(node)) return;
    const toggle = node.widgets?.find(widget => widget.name === choiceName);
    if (!toggle) return;
    attached.add(node);
    const original = toggle.callback;
    toggle.callback = function (value, ...args) {
        this.value = value;
        const result = original?.call(this, value, ...args);
        syncProviderModes(node.graph);
        return result;
    };
}

app.registerExtension({
    name: "seedream.edit.provider",
    setup() {
        // Keep unselected partner nodes out of the browser prompt, so choosing
        // BytePlus does not invoke Comfy's account or credit checks for Seedream.
        const serialize = app.graphToPrompt;
        app.graphToPrompt = function (...args) {
            restoreNativeInputs(this.graph);
            syncProviderModes(this.graph);
            return serialize.apply(this, args);
        };
    },
    loadedGraphNode(node) {
        attachChoice(node);
    },
    afterConfigureGraph() {
        for (const node of app.graph._nodes) attachChoice(node);
        restoreNativeInputs(app.graph);
        syncProviderModes(app.graph);
    },
});
