import { app } from "../../../scripts/app.js";

function useBoxShape() {
    const liteGraph = window.LiteGraph ?? window.comfyAPI?.litegraph?.LiteGraph;
    if (liteGraph) liteGraph.NODE_DEFAULT_SHAPE = liteGraph.BOX_SHAPE;
    return liteGraph?.BOX_SHAPE;
}

app.registerExtension({
    name: "Spark.DefaultBoxNodeShape",
    setup() {
        useBoxShape();
    },
    nodeCreated(node) {
        const shape = useBoxShape();
        if (shape !== undefined) node.shape = shape;
    },
    afterConfigureGraph(_missing, _app, context) {
        const shape = useBoxShape();
        if (shape === undefined) return;

        const graph = context?.graph ?? app.graph;
        for (const scope of [graph, ...(graph.subgraphs?.values() ?? [])]) {
            for (const node of scope.nodes) node.shape = shape;
        }
        graph.setDirtyCanvas(true, true);
    }
});
