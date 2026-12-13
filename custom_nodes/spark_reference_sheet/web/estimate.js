import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const panels = new WeakMap();
const widget = (node, name) => node?.widgets?.find(w => w.name === name)?.value;
const active = n => n?.mode === 0;
const source = (n, name) => {
    const index = n.inputs.findIndex(i => i.name === name);
    const id = n.inputs[index]?.link;
    return id == null ? null : n.graph.getNodeById(n.graph.getLink(id)?.origin_id);
};
function countInputs(sheet) {
    if (!active(sheet) || sheet.type !== "SparkReferenceSheet") return 0;
    const folders = ["a","b","c"].map(k => source(sheet, "folder_" + k)).filter(active);
    let total = 0;
    for (const folder of folders) {
        const files = JSON.parse(widget(folder, "selection") || "{}").files;
        if (!Array.isArray(files) || !files.length) return 0;
        total += files.length;
    }
    if (total > 10) return 0;
    let count = 0;
    for (let i = 1; i <= 10; i++) {
        if (widget(sheet, "role_" + i) === "Skip") continue;
        if (folders.length ? i <= total : active(source(sheet, "image_" + i))) count++;
    }
    return count;
}
function settings(node) {
    if (!active(node)) return null;
    const [choice, comfy, ark] = node.properties.submissionProviders;
    const useComfy = widget(node.graph.getNodeById(choice), "use_comfy_balance");
    if (typeof useComfy !== "boolean") return null;
    const provider = node.subgraph.getNodeById(useComfy ? comfy : ark);
    const model = useComfy ? widget(provider, "model") : "seedream 5.5";
    const preset = String(widget(provider, "model.size_preset") || "");
    const dims = preset.match(/(\d+)\s*[x×]\s*(\d+)/i);
    const size = !useComfy ? String(widget(provider,"size")).trim().replace(/\s*[X×x]\s*/, "x")
        : dims ? dims[1]+"x"+dims[2] : preset.includes("Auto") ? preset.match(/[\d.]+K/)?.[0]
        : widget(provider,"model.width")+"x"+widget(provider,"model.height");
    return {model, size, count:countInputs(source(node,"reference_sheet")), useComfy,
        seed:widget(provider,useComfy ? "model.seed" : "seed"), sendSeed:widget(provider,"send_seed")};
}
const usd = value => "$"+Number(value.toFixed(6));
const amount = q => q.low === q.high ? usd(q.low) : usd(q.low)+"–"+usd(q.high);
function attach(node) {
    if (!node.properties?.submissionProviders || panels.has(node)) return;
    const root = document.createElement("div");
    root.style.cssText = "background:#14232c;color:#edf6ff;padding:10px 14px;border-radius:9px;font:14px/1.45 monospace;box-sizing:border-box;width:100%;height:100%";
    const info = document.createElement("div");
    info.style.whiteSpace = "pre-wrap";
    const prices = document.createElement("div");
    prices.style.cssText = "white-space:pre-wrap;color:#8ae3c0;margin:6px 0";
    const estimate = document.createElement("button"), generate = document.createElement("button");
    estimate.textContent = "Estimate"; generate.textContent = "Generate…";
    for (const button of [estimate, generate]) {
        button.style.cssText = "padding:5px 15px;margin-right:10px;border:1px solid #7793a5;border-radius:5px;background:#2d495d;color:white;cursor:pointer";
        button.onpointerdown = e => e.stopPropagation();
    }
    root.append(info,prices,estimate,generate);
    const panel = node.addDOMWidget("seedream_estimate","spark_price",root,{serialize:false,hideOnZoom:false});
    panel.computeSize = width => [width,205];
    node.setSize([Math.max(480,node.size[0]), Math.max(404,node.size[1])]);
    let last, version=0, timer, expires=0, busy=false;
    function update(force=false) {
        let s;
        try { s=settings(node); } catch { s=null; }
        const signature=JSON.stringify(s);
        if (!force && signature===last && Date.now()<expires) return;
        last=signature; expires=Date.now()+300000;
        const token=++version;
        clearTimeout(timer);
        generate.disabled=true;
        info.textContent = !s ? "Seedream · Flow inactive or incomplete" :
            (s.useComfy ? "Comfy Partner Node" : "BytePlus direct")+" · "+s.model+" · "+s.size+
            "\nReferences "+s.count+" → 1 sheet   "+("Seed "+s.seed+(s.useComfy ? "" : s.sendSeed ? " (experimental)" : " (local)"));
        if (!s?.count || s.model!=="seedream 5.5") {
            prices.textContent=s ? "Select Seedream 5.5 and 1–10 references." : "Enable the flow to estimate.";
            return;
        }
        prices.textContent="Checking Comfy Router list price…";
        timer=setTimeout(async()=>{
            try {
                const r=await api.fetchApi("/spark/seedream/estimate",{method:"POST",headers:{"Content-Type":"application/json"},
                    body:JSON.stringify({size:s.size,count:s.count,refresh:force})});
                if (!r.ok) throw Error();
                const {sheet,separate}=await r.json();
                if (token!==version) return;
                const saving=separate.high>0 && separate.low===separate.high && sheet.low===sheet.high ?
                    "   Save "+((1-sheet.high/separate.high)*100).toFixed(1)+"%" : "";
                prices.textContent="Comfy Router estimate · comparison only\nSheet "+amount(sheet)+"   Separate "+amount(separate)+saving+"\nActual provider charges may differ.";
                generate.disabled=busy;
            } catch {
                if(token===version) prices.textContent="Estimate unavailable. Check size or retry.";
            }
        }, force ? 0 : 550);
    }
    estimate.onclick=()=>update(true);
    generate.onclick=async()=>{
        update();
        if (busy || generate.disabled || node.graph!==app.graph) return;
        if (node.graph._nodes.filter(n=>n.properties?.submissionProviders && active(n)).length!==1) {
            window.alert("Enable only one Seedream flow before using Generate."); return;
        }
        if (!window.confirm(info.textContent+"\n"+prices.textContent+"\nRun the whole workflow once? All active outputs can incur charges.")) return;
        busy=true; generate.disabled=true;
        try { await app.queuePrompt(0,1); } finally { busy=false; update(true); }
    };
    panels.set(node,update);
    update();
}
app.registerExtension({
    name:"spark.seedream.estimate",
    setup(){
        setInterval(()=>{
            for(const n of app.graph?._nodes || []) {
                if(n.properties?.submissionProviders) { attach(n); panels.get(n)?.(); }
            }
        },700);
    }
});
