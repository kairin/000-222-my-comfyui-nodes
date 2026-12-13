import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const stylesheet = document.createElement("link");
stylesheet.rel = "stylesheet";
stylesheet.href = new URL("./folder_review_editor.css", import.meta.url).href;
document.head.append(stylesheet);

const classes = {
  exposed_male_genital_region: "Male genital region",
  exposed_female_genital_region: "Female genital region",
  exposed_abdomen: "Abdomen",
};
const states = {
  not_reviewed: "Unreviewed",
  reviewed_present: "Present",
  reviewed_absent: "Absent",
  uncertain: "Uncertain",
  not_applicable: "Not applicable",
};

const testImages = new Set(["browser-generated.png", "editor-check/rectangle.png"]);

function select(items) {
  const el = document.createElement("select");
  for (const [value, label] of Object.entries(items)) el.add(new Option(label, value));
  return el;
}

function button(text, click) {
  const el = document.createElement("button");
  el.type = "button";
  el.textContent = text;
  el.onclick = click;
  return el;
}

function mountImageLists(node) {
  const source = node.widgets.find(w => w.name === "source_ref");
  if (!source) return;
  const views = ["To review", "Exported"];
  const view = node.addWidget("combo", "Image list", views[0], () => refresh(), { values: views, serialize: false });
  let request = 0;
  async function refresh() {
    const current = ++request;
    try {
      const response = await api.fetchApi("/anatomy_tagger/image_lists");
      if (!response.ok) throw Error("Could not load image lists.");
      const lists = await response.json();
      if (current !== request) return;
      const options = view.value === "Exported" ? lists.exported : lists.pending;
      const previous = source.value;
      source.options.values = options;
      if (!options.includes(previous)) {
        source.value = options.find(ref => ref > previous) ?? options[0] ?? "";
        source.callback?.(source.value);
      }
      view.label = options.length ? `Image list (${options.length})` : "Image list (empty)";
      node.graph?.setDirtyCanvas(true, true);
    } catch (error) {
      if (current === request) view.label = "Image list unavailable";
      console.warn("Anatomy Folder Review image list", error);
    }
  }
  node.refreshImageLists = refresh;
  void refresh();
}

function mount(node) {
  const widget = (name) => node.widgets.find((item) => item.name === name);
  const stateWidget = widget("review_state");
  const action = widget("action");
  if (!stateWidget || !action) return;
  // Keep the connection and serialized inputs intact while the editor owns their UI.
  for (const name of ["bboxes", "x", "y", "width", "height", "review_state", "action"]) {
    const legacy = widget(name);
    if (!legacy) continue;
    legacy.hidden = true;
    legacy.computeSize = () => [0, -4];
    if (legacy.element) legacy.element.style.display = "none";
  }
  const loader = () => node.graph && node.getInputNode(node.inputs.findIndex((slot) => slot.name === "source_ref"));
  const source = () => loader()?.widgets?.find((entry) => entry.name === "source_ref");
  const ui = document.createElement("div");
  ui.className = "anatomy-folder-review";
  const status = document.createElement("output");
  status.textContent = "Select an image, confirm intake, then run the graph.";
  status.setAttribute("aria-live", "polite");
  const header = document.createElement("header");
  const filename = document.createElement("strong");
  const canvas = document.createElement("canvas");
  canvas.width = 560;
  canvas.height = 300;
  canvas.setAttribute("aria-label", "Region editor. Drag to add a box or move a selected box. Drag its corner to resize.");
  const drawClass = select(classes);
  const drawing = document.createElement("section");
  drawing.className = "drawing";
  const controls = document.createElement("label");
  controls.className = "draw-tool";
  const stateRows = document.createElement("div");
  stateRows.className = "class-states";
  const boxRows = document.createElement("div");
  boxRows.className = "box-rows";
  function group(title, rows) {
    const section = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = title;
    section.append(legend, rows);
    return section;
  }
  const boxes = group("Boxes on image", boxRows);
  const decisions = group("Class decisions", stateRows);
  const allAbsent = button("Mark all absent", () => {
    if (!draft || runPending || source()?.value !== draft.source_ref) return;
    for (const id of Object.keys(classes)) draft.class_states[id] = "reviewed_absent";
    draft.annotations = [];
    selected = -1;
    drag = undefined;
    changed();
    render();
  });
  decisions.append(allAbsent);
  boxes.hidden = decisions.hidden = true;
  const actions = document.createElement("footer");
  const hint = document.createElement("div");
  hint.className = "action-hint";
  hint.setAttribute("aria-live", "polite");
  const pending = button("Save pending", () => run("save", "pending"));
  const reject = button("Reject and save", () => run("save", "rejected"));
  const approve = button("Approve and save", () => run("save", "approved"));
  const exportButton = button("Export approved", () => run("export"));
  const ctx = canvas.getContext("2d");
  let draft, photo, selected = -1, drag, dirty = false, runPending = false;
  let exportBlock, lastSource;

  function updateActions() {
    lastSource = source()?.value;
    const boxCount = draft?.annotations.length ?? 0;
    allAbsent.textContent = boxCount
      ? `Mark all absent and clear ${boxCount} ${boxCount === 1 ? "box" : "boxes"}`
      : "Mark all absent";
    allAbsent.disabled = !draft || runPending || lastSource !== draft.source_ref ||
      (boxCount === 0 && Object.keys(classes).every(id => draft.class_states[id] === "reviewed_absent"));
    let saveReason = "";
    if (runPending) saveReason = "Queueing the action…";
    else if (!draft || lastSource !== draft.source_ref) saveReason = "Run a preview for the selected image first.";
    else {
      for (const [id, label] of Object.entries(classes)) {
        const state = draft.class_states[id];
        const hasBox = draft.annotations.some(item => item.class_id === id);
        if (state === "reviewed_present" && !hasBox) saveReason = `Draw a box for ${label} or change its decision.`;
        if (["reviewed_absent", "not_applicable"].includes(state) && hasBox) saveReason = `Remove the box for ${label} or change its decision.`;
        if (saveReason) break;
      }
    }
    const unresolved = draft && Object.values(draft.class_states).some(value => ["not_reviewed", "uncertain"].includes(value));
    const approveReason = saveReason || (unresolved ? "Resolve each class before approving." : "");
    const testReason = testImages.has(lastSource) && lastSource === draft?.source_ref
      ? "Approval is disabled for this test image." : "";
    const exportReason = approveReason || (dirty || draft?.image_decision !== "approved"
      ? "Approve and save this review before exporting." : exportBlock);
    for (const [control, reason] of [[pending, saveReason], [reject, saveReason], [approve, testReason || approveReason], [exportButton, exportReason]]) {
      control.disabled = Boolean(reason);
      control.title = reason || "";
    }
    hint.textContent = draft && !runPending ? testReason || exportReason || "" : "";
    hint.hidden = !hint.textContent;
  }

  function sync() {
    if (draft) stateWidget.value = JSON.stringify(draft);
    node.graph?.setDirtyCanvas(true, true);
  }

  function fit() {
    const ratio = Math.min(canvas.width / draft.width, canvas.height / draft.height);
    return { ratio, left: (canvas.width - draft.width * ratio) / 2, top: (canvas.height - draft.height * ratio) / 2 };
  }

  function paint() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!draft) return;
    const { ratio, left, top } = fit();
    if (photo?.naturalWidth) ctx.drawImage(photo, left, top, draft.width * ratio, draft.height * ratio);
    for (const [index, item] of draft.annotations.entries()) {
      const box = item.geometry;
      const x = left + box.x * ratio, y = top + box.y * ratio;
      const w = box.width * ratio, h = box.height * ratio;
      ctx.strokeStyle = ctx.fillStyle = index === selected ? "#7eefff" : "#ffbd4a";
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);
      ctx.fillRect(x + w - 3, y + h - 3, 7, 7);
      ctx.fillText(String(index + 1), x + 3, Math.max(10, y - 3));
    }
  }

  function changed() {
    dirty = true;
    draft.image_decision = "pending";
    sync();
    status.textContent = "Unsaved changes.";
    updateActions();
  }

  function render() {
    stateRows.replaceChildren();
    boxRows.replaceChildren();
    if (!draft) return;
    decisions.hidden = false;
    boxes.hidden = !draft.annotations.length;
    filename.textContent = draft.source_ref;
    for (const [id, name] of Object.entries(classes)) {
      const label = document.createElement("label");
      const choice = select(states);
      choice.value = draft.class_states[id];
      choice.onchange = () => { draft.class_states[id] = choice.value; changed(); };
      label.append(name, choice);
      stateRows.append(label);
    }
    for (const [index, item] of draft.annotations.entries()) {
      const row = document.createElement("div");
      const choice = select(classes);
      choice.value = item.class_id;
      choice.onchange = () => { item.class_id = choice.value; changed(); paint(); };
      row.append(button(String(index + 1), () => { selected = index; paint(); }), choice);
      if (Number.isFinite(item.score)) row.append(" " + item.score.toFixed(2) + " ");
      row.append(button("Remove", () => {
        draft.annotations.splice(index, 1);
        selected = -1;
        changed(); render();
      }));
      boxRows.append(row);
    }
    paint();
  }

  function point(event) {
    const bounds = canvas.getBoundingClientRect();
    const { ratio, left, top } = fit();
    const x = ((event.clientX - bounds.left) * canvas.width / bounds.width - left) / ratio;
    const y = ((event.clientY - bounds.top) * canvas.height / bounds.height - top) / ratio;
    return { x: Math.round(Math.max(0, Math.min(x, draft.width))), y: Math.round(Math.max(0, Math.min(y, draft.height))) };
  }

  canvas.onpointerdown = (event) => {
    if (!draft || runPending) return;
    const p = point(event);
    const handle = 8 / fit().ratio;
    selected = -1;
    for (let i = draft.annotations.length - 1; i >= 0; i--) {
      const b = draft.annotations[i].geometry;
      const resize = Math.abs(p.x - b.x - b.width) <= handle && Math.abs(p.y - b.y - b.height) <= handle;
      const inside = p.x >= b.x && p.x <= b.x + b.width && p.y >= b.y && p.y <= b.y + b.height;
      if (!resize && !inside) continue;
      selected = i;
      drag = { mode: resize ? "resize" : "move", start: p, box: { ...b } };
      break;
    }
    if (selected === -1) {
      selected = draft.annotations.length;
      draft.annotations.push({ class_id: drawClass.value, geometry: { kind: "box", ...p, width: 0, height: 0 } });
      drag = { mode: "create", start: p };
    }
    canvas.setPointerCapture(event.pointerId);
    paint();
  };
  canvas.onpointermove = (event) => {
    if (!drag) return;
    const p = point(event), b = draft.annotations[selected].geometry;
    const dx = p.x - drag.start.x, dy = p.y - drag.start.y;
    if (drag.mode === "move") {
      b.x = Math.max(0, Math.min(draft.width - b.width, drag.box.x + dx));
      b.y = Math.max(0, Math.min(draft.height - b.height, drag.box.y + dy));
    } else if (drag.mode === "resize") {
      b.width = Math.max(1, Math.min(draft.width - b.x, drag.box.width + dx));
      b.height = Math.max(1, Math.min(draft.height - b.y, drag.box.height + dy));
    } else {
      Object.assign(b, { x: Math.min(drag.start.x, p.x), y: Math.min(drag.start.y, p.y), width: Math.abs(dx), height: Math.abs(dy) });
    }
    drag.moved = true;
    paint();
  };
  canvas.onpointerup = canvas.onpointercancel = () => {
    if (!drag) return;
    const b = draft.annotations[selected].geometry;
    if (!b.width || !b.height) draft.annotations.splice(selected, 1);
    else if (drag.moved) changed();
    drag = undefined;
    render();
  };

  async function run(mode, decision) {
    if (runPending) return;
    if (mode !== "preview" && (!draft || source()?.value !== draft.source_ref)) {
      status.textContent = "Run a preview for the selected image first."; return;
    }
    if (mode === "preview") stateWidget.value = "{}";
    else stateWidget.value = JSON.stringify(decision ? { ...draft, image_decision: decision } : draft);
    action.value = mode;
    runPending = true;
    updateActions();
    status.textContent = "Queueing " + mode + "…";
    try { await app.queuePrompt(0, 1); }
    catch (error) { status.textContent = String(error); }
    finally { action.value = "preview"; runPending = false; updateActions(); }
  }

  function navigate(step) {
    const control = source();
    if (!control) return;
    if (dirty && !window.confirm("Discard unsaved changes and switch images?")) return;
    const options = control.options.values;
    const index = options.indexOf(control.value) + step;
    if (index < 0 || index >= options.length) return;
    control.value = options[index]; control.callback?.(control.value);
    run("preview");
  }

  header.append(button("Previous", () => navigate(-1)), filename, button("Next", () => navigate(1)));
  controls.append("Draw a box", drawClass);
  drawing.append(controls, canvas);
  actions.append(pending, reject, approve, exportButton, status, hint);
  ui.append(header, drawing, boxes, decisions, actions);
  const old = node.onExecuted;
  node.onExecuted = function (message) {
    old?.apply(this, arguments);
    const data = message.review?.[0];
    if (!data) return;
    const { preview, status: messageText, export_block, refresh_image_lists, ...state } = data;
    exportBlock = export_block ?? "Run a fresh preview to check export availability.";
    draft = state; selected = -1; dirty = false;
    photo = new Image(); photo.onload = paint; photo.src = preview;
    status.textContent = messageText;
    sync(); render(); updateActions();
    if (refresh_image_lists) {
      loader()?.refreshImageLists?.().then(() => {
        if (draft !== state || source()?.value === state.source_ref) return;
        draft = photo = undefined;
        selected = -1;
        stateWidget.value = "{}";
        filename.textContent = "";
        boxes.hidden = decisions.hidden = true;
        status.textContent = messageText + (source()?.value
          ? " Run to preview the next selected image." : " This list is empty.");
        paint(); updateActions();
      });
    }
  };
  const drawForeground = node.onDrawForeground;
  node.onDrawForeground = function (...args) {
    drawForeground?.apply(this, args);
    if (source()?.value !== lastSource) updateActions();
  };
  updateActions();
  const dom = node.addDOMWidget("box_editor", "div", ui, { serialize: false, hideOnZoom: false });
  dom.computeSize = () => [540, 540];
  node.setSize([Math.max(node.size[0], 570), Math.max(node.size[1], 650)]);
}

app.registerExtension({
  name: "anatomy_tagger.folder_review_editor",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!["AnatomyFolderReview", "AnatomyFolderImage"].includes(nodeData.name)) return;
    const original = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      original?.apply(this, arguments);
      if (nodeData.name === "AnatomyFolderImage") mountImageLists(this);
      else mount(this);
    };
  },
});
