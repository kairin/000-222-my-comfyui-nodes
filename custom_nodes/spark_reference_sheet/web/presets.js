import { app } from "../../scripts/app.js";

const watched = new WeakSet();

function sync(node) {
    const get = name => node.widgets?.find(w => w.name === "model." + name);
    const preset = get("size_preset");
    if (!preset) return;
    if (!watched.has(preset)) {
        const previous = preset.callback;
        preset.callback = function (...args) {
            const result = previous?.apply(this, args);
            sync(node);
            return result;
        };
        watched.add(preset);
    }
    const match = String(preset.value).match(/(\d+)\s*[x×]\s*(\d+)/i);
    if (!match) return; // Custom is editable. Auto delegates dimensions to Seedream.
    for (const [name, value] of [["width", Number(match[1])], ["height", Number(match[2])]]) {
        const field = get(name);
        if (!field || field.value === value) continue;
        if (node.inputs?.some(input => input.name === field.name && input.link != null)) continue;
        field.value = value;
        node.setDirtyCanvas(true, true);
    }
}

function scan(graph, seen = new Set()) {
    if (!graph || seen.has(graph) || graph._is_configuring) return;
    seen.add(graph);
    for (const node of graph._nodes ?? []) {
        if (node.type === "ByteDanceSeedreamNodeV3") sync(node);
        if (node.subgraph) scan(node.subgraph, seen);
    }
}

app.registerExtension({
    name: "spark.seedream.presetDimensions",
    afterConfigureGraph() { scan(app.graph); },
    // Changing the model can replace all dynamic widgets without reloading the graph.
    setup() { setInterval(() => scan(app.graph), 500); },
});
