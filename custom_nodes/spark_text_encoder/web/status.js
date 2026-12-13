import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

function addPanel(node) {
  const panel = document.createElement("div");
  panel.className = "spark-encoder-details";
  panel.style.cssText = "box-sizing:border-box;padding:10px 14px;background:#131e27;border:1px solid #344654;border-radius:9px;color:#e7eff5;font:14px/1.4 system-ui;overflow:auto;min-height:0";
  const header = document.createElement("div");
  header.style.cssText = "display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #344654;padding-bottom:7px;margin-bottom:7px";
  const badge = document.createElement("strong");
  const button = document.createElement("button");
  button.textContent = "Refresh";
  button.style.cssText = "background:#253845;color:#d6ecf8;border:1px solid #476173;border-radius:6px;padding:3px 10px;cursor:pointer";
  header.append(badge, button);
  const body = document.createElement("div");
  panel.append(header, body);
  function row(label, value) {
    const line = document.createElement("div");
    line.style.cssText = "display:grid;grid-template-columns:108px minmax(0,1fr);gap:6px;margin:4px 0";
    const key = document.createElement("span");
    key.style.color = "#95b3c8";
    key.textContent = label;
    const text = document.createElement("span");
    text.style.overflowWrap = "anywhere";
    text.textContent = value;
    line.append(key, text);
    body.append(line);
  }
  function value(name) {
    const input = node.inputs?.find(i => i.name === name);
    const source = input?.link != null ? node.getInputNode(node.inputs.indexOf(input)) : null;
    if (source) return source.type === "PrimitiveBoolean" ? source.widgets?.[0]?.value : null;
    return node.widgets?.find(w => w.name === name)?.value;
  }
  let status, timer, disposed = false;
  function draw() {
    body.replaceChildren();
    const profile = value("profile");
    const spec = status?.profiles?.[profile];
    if (!status || status.offline || !spec) {
      badge.style.color = "#ffc17a";
      badge.textContent = !status ? "Checking Spark…" : status.offline ? "Spark offline" : "Unknown profile";
      row("Connection", status?.offline ? "Check the SSH tunnel and encoder service." : profile);
      return;
    }
    const running = status.running?.profile === profile;
    badge.style.color = running ? "#8dd6ff" : "#6ee7bc";
    badge.textContent = "●  Spark  ·  " + (running ? "Encoding" : status.active === profile ? "Ready" : "Connected");
    const magic = value("magic_prompt");
    row("Device", status.device + "  ·  SSH tunnel");
    row("Encoder", spec.files.join(", "));
    row("Magic Prompt", magic == null ? "Linked" : magic ? "On" : "Off");
    if (spec.lora) row("Adapter", magic === false ? "Bypassed" : spec.lora);
    const last = status.last;
    if (last?.profile === profile) {
      row("Last on Spark", last.seconds + " s  ·  " + new Date(last.timestamp * 1000).toLocaleTimeString() + (last.magic ? "  ·  Magic on" : "  ·  Magic off"));
      row("Conditioning", last.shape.join(" × ") + "  ·  " + (last.bytes / 1048576).toFixed(1) + " MiB");
    } else row("Last on Spark", "No completed request for this profile yet");
  }
  async function refresh() {
    if (disposed || button.disabled) return;
    clearTimeout(timer);
    button.disabled = true;
    try {
      const response = await api.fetchApi("/spark-text-encoder/status", {cache:"no-store"});
      status = response.ok ? await response.json() : {offline:true};
    } catch { status = {offline:true}; }
    button.disabled = false;
    if (!disposed) {
      draw();
      timer = setTimeout(refresh, status.running ? 3000 : 15000);
    }
  }
  button.onclick = refresh;
  const widget = node.addDOMWidget("spark_details", "div", panel, {serialize:false});
  widget.computeSize = () => [420, 278];
  const removed = node.onRemoved;
  node.onRemoved = function (...args) {
    disposed = true;
    clearTimeout(timer);
    return removed?.apply(this, args);
  };
  const changed = node.onConnectionsChange;
  node.onConnectionsChange = function (...args) {
    const result = changed?.apply(this,args);
    queueMicrotask(draw);
    return result;
  };
  const before = node.onDrawForeground;
  let previous;
  node.onDrawForeground = function (...args) {
    const result = before?.apply(this,args);
    const next = [value("magic_prompt"),value("profile")].join("/");
    if (previous !== next) { previous = next; draw(); }
    return result;
  };
  draw();
  node.setSize([Math.max(node.size[0], 470), Math.max(node.size[1], 560)]);
  refresh();
}

app.registerExtension({
  name: "spark.textEncoder.details",
  beforeRegisterNodeDef(type, data) {
    if (data.name !== "SparkTextEncode") return;
    const created = type.prototype.onNodeCreated;
    type.prototype.onNodeCreated = function (...args) {
      const result = created?.apply(this,args);
      addPanel(this);
      return result;
    };
  },
});
