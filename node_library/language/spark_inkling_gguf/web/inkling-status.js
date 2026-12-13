import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const chatUrl = "http://127.0.0.1:18199/";
const panels = new Map();

function link(label, href) {
  const anchor = document.createElement("a");
  anchor.textContent = label;
  anchor.href = href;
  anchor.title = href;
  anchor.target = "_blank";
  anchor.rel = "noopener noreferrer";
  anchor.style.color = "var(--input-text, #bce0ff)";
  return anchor;
}

function inputNode(node, name) {
  const slot = node?.inputs?.findIndex((input) => input.name === name) ?? -1;
  return slot < 0 ? null : node.getInputNode(slot);
}

function addStatusPanel(node, standalone) {
  const panel = document.createElement("div");
  Object.assign(panel.style, {
    boxSizing: "border-box",
    padding: "5px 8px",
    fontSize: "12px",
    lineHeight: "1.45",
    color: "var(--input-text, #ddd)",
  });

  const server = document.createElement("div");
  server.textContent = "Spark localhost:8199";
  const state = document.createElement("div");
  state.setAttribute("role", "status");
  state.textContent = "Starts on first run";
  const links = document.createElement("div");
  links.append(link("Llama Chat", chatUrl), " · ", link("Available models", new URL("v1/models", chatUrl)));
  panel.append(server, state, links);

  node.addDOMWidget("llama_status", "custom", panel, {
    serialize: false,
    getMinHeight: () => 76,
  });

  let timer;
  panels.set(node, {
    standalone,
    update(detail) {
      clearInterval(timer);
      const started = performance.now() - detail.seconds * 1000;

      function render() {
        const seconds = detail.running ? (performance.now() - started) / 1000 : detail.seconds;
        const fields = [detail.phase];
        if (Number.isInteger(detail.references)) {
          fields.push(`${detail.references} ref${detail.references === 1 ? "" : "s"}`);
        }
        fields.push(`${seconds.toFixed(1)} s`);
        if (Number.isInteger(detail.generated_tokens)) {
          fields.push(`${detail.generated_tokens} generated tokens`);
        }
        server.textContent = detail.model ? `${detail.model} · Spark localhost:8199` : "Spark localhost:8199";
        state.textContent = fields.join(" · ");
      }

      render();
      if (detail.running) timer = setInterval(render, 500);
    },
  });

  const onExecuted = node.onExecuted;
  if (standalone) {
    node.onExecuted = function (message) {
      onExecuted?.call(this, message);
      const details = message?.text?.[0];
      if (details) {
        clearInterval(timer);
        state.textContent = details;
      }
    };
  }

  const onRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    clearInterval(timer);
    panels.delete(node);
    return onRemoved?.apply(this, args);
  };
}

api.addEventListener("spark-llama-status", ({ detail }) => {
  for (const [node, view] of panels) {
    const rewrite = view.standalone ? inputNode(node, "run_details") : node;
    const launcher = view.standalone ? inputNode(rewrite, "server") : null;
    if ([rewrite, launcher].some((source) => source && String(source.id) === String(detail.node))) {
      view.update(detail);
    }
  }
});

app.registerExtension({
  name: "Spark.LlamaStatus",
  nodeCreated(node) {
    const type = node.comfyClass || node.type;
    if (type === "SparkLlamaStatus" || type === "SparkInklingPrompt") {
      addStatusPanel(node, type === "SparkLlamaStatus");
    }
  },
});
