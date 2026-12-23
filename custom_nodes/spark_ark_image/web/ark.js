import { app } from "../../scripts/app.js";

const wrapped = new WeakSet();
function bind(node) {
    for (const w of node.widgets ?? []) {
        if (!["size_preset","width","height","send_seed","billing_route"].includes(w.name) || wrapped.has(w.callback)) continue;
        const previous = w.callback;
        w.callback = function(...args) {
            const result = previous?.apply(this,args);
            sync(node);
            return result;
        };
        wrapped.add(w.callback);
    }
}

function sync(node, saved) {
    const field = key => node.widgets?.find(w => w.name === key);
    const preset = field("size_preset"), size = field("size");
    if (!preset || !size) return;
    const width = field("width"), height = field("height");
    const linked = node.inputs.some(i => i.name === "size" && i.link != null);
    if (saved && !saved.widgets_values_named?.size_preset && saved.widgets_values?.length <= 7) {
        const old = String(saved.widgets_values_named?.size ?? saved.widgets_values[2] ?? "2K")
            .trim().replace(/\s*[Xx×]\s*/, "x");
        const dims = old.match(/^(\d+)x(\d+)$/);
        const match = preset.options.values.find(v => v.split(" ")[1] === old || v === "("+old+") Auto");
        preset.value = linked ? "Linked size" : match ?? (dims ? "Custom" : "Linked size");
        if (dims) { width.value = Number(dims[1]); height.value = Number(dims[2]); }
        const variation = saved.widgets_values_named?.variation ?? saved.widgets_values[5];
        if (Number.isSafeInteger(variation)) field("seed").value = variation % 2147483648;
    }
    const label = String(preset.value);
    const dims = label.match(/(\d+)x(\d+)/);
    if (dims) {
        width.value = Number(dims[1]);
        height.value = Number(dims[2]);
    }
    if (label !== "Linked size") {
        size.value = label.endsWith("Auto") ? label.split(" ")[0].slice(1,-1) : width.value+"x"+height.value;
    }
    size.disabled = label !== "Linked size";
    size.label = label === "Linked size" ? "size" : "resolved size";
    width.disabled = height.disabled = label !== "Custom";
    field("seed").label = field("send_seed").value ? "seed · experimental" : "seed · local rerun";
    const route = field("billing_route"), planModel = field("plan_model"), endpoint = field("endpoint_id");
    if (route) {
        const isAgentPlan = String(route.value) === "Agent Plan";
        if (endpoint) endpoint.disabled = isAgentPlan;
        if (planModel) planModel.disabled = !isAgentPlan;
    }
    node.setDirtyCanvas(true,true);
}

app.registerExtension({
    name:"spark.ark.presets",
    async beforeRegisterNodeDef(type, data) {
        if (data.name !== "SparkArkImageGenerate") return;
        const original = type.prototype.onConfigure;
        type.prototype.onConfigure = function(saved) {
            const result = original?.apply(this,arguments);
            sync(this,saved);
            bind(this);
            setTimeout(() => bind(this), 0);
            return result;
        };
    },
    nodeCreated(node) {
        if (node.type !== "SparkArkImageGenerate") return;
        bind(node);
        sync(node);
        setTimeout(() => bind(node), 0);
    }
});
