import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const identifier = value => typeof value === "string" && /^[A-Za-z0-9_.-]{1,64}$/.test(value);
const validPort = value => ["number", "string"].includes(typeof value)
  && /^[1-9][0-9]{0,4}$/.test(value) && Number(value) <= 65535;
const digest = value => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const reasons = new Set([
  "invalid route configuration", "unconfigured profile", "identity mismatch under lock (HTTP 409)",
  "invalid content type", "oversized reply", "invalid digest", "invalid tensors",
  "held response error", "timeout after submit", "disconnect after submit",
]);
function safeReason(value) {
  if (typeof value !== "string") return "";
  if (reasons.has(value) || /^HTTP [0-9]{3}$/.test(value)) return value;
  const skips = value.split(", ");
  return skips.length <= 2 && skips.every(s => ["busy", "unavailable", "incompatible or busy"].includes(s))
    ? value : "Details withheld";
}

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
  function showWeights(label, identity) {
    if (!Array.isArray(identity?.sha256) || !identity.sha256.length || !identity.sha256.every(digest)) return;
    const parts = [];
    if (identifier(identity.release)) parts.push("v" + identity.release);
    parts.push(identity.sha256.map(hash => hash.slice(0, 12)).join(", "));
    if (digest(identity.lora_sha256)) parts.push("LoRA " + identity.lora_sha256.slice(0, 12));
    row(label, parts.join("  ·  "));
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
    const outcome = status?.client;
    const verifiedMode = outcome?.mode === "verified";
    if (verifiedMode) {
      // The client records a single outcome across all profiles. The worker
      // probe below describes the selected profile at refresh time.
      const route = outcome.profile && outcome.profile !== profile
        ? {state: "idle", routes: outcome.routes} : outcome;
      const labels = new Map([
        ["completed", "Verified"], ["held", "Outcome held — do not retry"],
        ["refused", "Refused"], ["unavailable", "Unavailable"],
        ["misconfigured", "Misconfigured"], ["idle", "Verified (idle)"],
      ]);
      const parts = [labels.get(route.state) || "Unknown outcome"];
      if (route.state === "idle") {
        const endpoints = route.routes?.[profile];
        if (Array.isArray(endpoints)) {
          const names = endpoints.filter(ep => identifier(ep?.worker) && validPort(ep.port))
            .map(ep => ep.worker + ":" + ep.port);
          if (names.length) parts.push(names.join(", "));
        }
      } else {
        if (identifier(route.worker)) parts.push(route.worker);
        if (validPort(route.port)) parts.push("port " + route.port);
      }
      const reason = safeReason(route.reason);
      const showReason = route.state === "held" || route.state === "refused";
      if (reason && !showReason) parts.push(reason);
      row("Last client route", parts.join("  ·  "));
      if (showReason) {
        if (typeof route.request_id === "string" && /^[0-9a-f]{32}$/.test(route.request_id)) {
          row("Request ID", route.request_id);
        }
        if (reason) row("Reason", reason);
      }
      if (route.state === "completed") showWeights("Last weights", route);
      if (typeof status.busy === "boolean") {
        row("Worker state", status.busy ? "Busy" : "Idle");
      }
      showWeights("Weight identity", status.identities?.[profile]);
      if (route.state === "misconfigured") {
        badge.style.color = "#ffc17a";
        badge.textContent = "●  Spark  ·  Misconfigured";
        return;
      }
    }
    if (!status || status.offline || !spec) {
      badge.style.color = "#ffc17a";
      badge.textContent = !status ? "Checking Spark…" : status.offline ? "Spark offline" : "Unknown profile";
      row("Connection", status?.offline ? "Check the SSH tunnel and encoder service." : identifier(profile) ? profile : "Unknown profile");
      return;
    }
    const running = status.running?.profile === profile;
    badge.style.color = running ? "#8dd6ff" : "#6ee7bc";
    badge.textContent = "●  Spark  ·  " + (running ? "Encoding" : status.active === profile ? "Ready" : "Connected");
    const magic = value("magic_prompt");
    row("Device", status.device + "  ·  SSH tunnel");
    const filename = name => typeof name === "string" && !/[\\/]/.test(name);
    const files = Array.isArray(spec.files) ? spec.files.filter(filename) : [];
    row("Encoder", files.join(", ") || "Unavailable");
    row("Magic Prompt", magic == null ? "Linked" : magic ? "On" : "Off");
    if (spec.lora && filename(spec.lora)) row("Adapter", magic === false ? "Bypassed" : spec.lora);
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
      const profile = value("profile");
      const query = typeof profile === "string" && /^[A-Za-z0-9_.-]{1,64}$/.test(profile)
        ? "?profile=" + encodeURIComponent(profile)
        : "";
      const response = await api.fetchApi("/spark-text-encoder/status" + query, {cache:"no-store"});
      status = response.ok || response.status === 503 ? await response.json() : {offline:true};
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
