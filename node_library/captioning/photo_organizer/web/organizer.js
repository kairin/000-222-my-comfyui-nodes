import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const photoExtension = /\.(jpe?g|png|webp|bmp|tiff?|avif|heic|heif|gif)$/i;
const outputFolder = "By Theme";
const movePlanName = "move-plan.json";
const moveCompleteName = ".move-complete";
const localRunName = /^\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d\.\d{3}Z [a-f0-9-]{36}$/;
const organizerType = "PhotoFolderOrganizer";
const dinoLoaderType = "PhotoOrganizerDinoLoader";
const defaultDinoEngine = "dinov3_vit7b16.plan";
const dinoBackend = "DINOv3 TensorRT";
const autoBackend = "Auto (prefer TensorRT)";
const uploadRoot = "photo-organizer-uploads";
const modeAlways = 0;
const modeNever = 2;
const modeBypass = 4;
const uploadingOrganizers = new Set();
const previewPanels = new WeakMap();
const progressNodes = new WeakMap();
const legacyBackendSelection = new WeakSet();
const legacyBackendRequests = new WeakMap();
const runningPreviews = new Map();
const photoCount = new Intl.NumberFormat();
const chooseFolderHint = "Start with Choose local folder… and select a folder with images.";
const waitForUploadHint = "Wait until all photos are uploaded before pressing Run.";

function syncVisionLoaders(node) {
  const backend = node.widgets?.find(widget => widget.name === "vision_backend");
  if (!backend) return;
  // The Boolean is a saved-workflow migration input.  A current selector is
  // authoritative, so its default false value cannot turn saved Auto into
  // CLIP before the server gets the chance to try the TensorRT loader.
  const useDino = backend.value === dinoBackend;
  const useAuto = backend.value === autoBackend;
  for (const [input, type, enabled] of [
    ["clip_vision", "CLIPVisionLoader", !useDino],
    ["dinov3_vision", dinoLoaderType, useDino || useAuto],
  ]) {
    const slot = node.findInputSlot(input);
    if (slot < 0) continue;
    const loader = node.getInputNode(slot);
    if ((loader?.comfyClass ?? loader?.type) !== type) continue;
    // A loader may also feed another branch or another organizer.
    if (loader.outputs.flatMap(output => output.links ?? []).length !== 1) continue;
    const model = useAuto && type === "CLIPVisionLoader"
      ? loader.widgets?.find(widget => widget.name === "clip_name") : undefined;
    const models = model?.options?.values;
    // ComfyUI validates every linked loader before resolving lazy inputs.
    const unavailable = Array.isArray(models) && !models.includes(model.value);
    const mode = enabled && !unavailable ? modeAlways : modeBypass;
    if (loader.mode !== mode) {
      loader.mode = mode;
      loader.setDirtyCanvas(true, true);
    }
  }
}

function selectedDinoEngine(node) {
  const slot = node.findInputSlot("dinov3_vision");
  const loader = slot >= 0 ? node.getInputNode(slot) : undefined;
  if ((loader?.comfyClass ?? loader?.type) !== dinoLoaderType) return undefined;
  return loader.widgets?.find(widget => widget.name === "engine")?.value;
}

async function selectBackendOnLoad(node) {
  const backend = node.widgets?.find(widget => widget.name === "vision_backend");
  if (!backend) return;
  if (legacyBackendSelection.has(node)) {
    const slot = node.findInputSlot("dinov3_vision");
    const loader = slot >= 0 ? node.getInputNode(slot) : undefined;
    if ((loader?.comfyClass ?? loader?.type) !== dinoLoaderType) {
      syncVisionLoaders(node);
      return;
    }
    if (legacyBackendRequests.has(node)) return;
    const request = {};
    legacyBackendRequests.set(node, request);
    const engine = selectedDinoEngine(node);
    let available;
    try {
      const query = engine === null ? "" : `?engine=${encodeURIComponent(engine ?? "")}`;
      const response = await api.fetchApi(`/photo-organizer/engine-availability${query}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      available = (await response.json()).available;
    } catch {
      available = false;
    }
    if (legacyBackendRequests.get(node) !== request) return;
    legacyBackendRequests.delete(node);
    if (!legacyBackendSelection.delete(node) || selectedDinoEngine(node) !== engine) return;
    backend.value = available ? dinoBackend : "CLIP ViT-H/14";
  }
  // Availability is only a metadata hint.  Do not replace a saved Auto
  // request: compatibility is determined while the selected loader opens.
  syncVisionLoaders(node);
  node.setDirtyCanvas(true, true);
}

function notify(severity, summary, detail) {
  app.extensionManager.toast.add({ severity, summary, detail, life: 9000 });
}

async function startUpload() {
  const response = await api.fetchApi("/photo-organizer/uploads", {
    method: "POST", headers: { "X-Photo-Organizer-Client": "browser" },
  });
  if (!response.ok) throw new Error(`Could not start the upload (HTTP ${response.status}).`);
  const upload = await response.json();
  if (!/^[a-f0-9]{32}$/.test(upload.id) || !/^[a-f0-9]{64}$/.test(upload.cleanup_token)
      || upload.folder !== `${uploadRoot}/${upload.id}/photos`) {
    throw new Error("The server returned an invalid upload folder.");
  }
  return upload;
}

async function uploadPhoto(file, name, destination) {
  const form = new FormData();
  form.set("image", file, name);
  form.set("type", "input");
  form.set("subfolder", destination);
  const response = await api.fetchApi("/upload/image", { method: "POST", body: form });
  if (!response.ok) throw new Error(`Upload failed for "${name}" (HTTP ${response.status}).`);
  const saved = await response.json();
  if (saved.name !== name || saved.subfolder !== destination || saved.type !== "input") {
    throw new Error(`The server saved "${name}" with an unexpected path.`);
  }
}

const serverStepLabels = {
  engine_selection: "Engine selection", scanning: "Folder scan", engine_loading: "Encoder loading",
  preparing: "Photo preparation", encoding: "Encoding (organizer elapsed)", grouping: "Grouping",
  contact_sheet: "Contact sheet", move_plan: "Move plan", server_move: "Server moves",
};
const browserStepLabels = {
  scan: "Local folder scan", upload: "Upload", apply: "Apply", resume: "Resume", cleanup: "Server copy cleanup",
};

function makeBrowserTimings(update, clock = () => performance.now()) {
  let active, start, elapsed = {};
  function finish() {
    if (active) elapsed[active] = (elapsed[active] ?? 0) + (clock() - start) / 1000;
    active = undefined;
    update(browserStepLabels, elapsed, undefined, true);
  }
  return {
    reset() { elapsed = {}; finish(); },
    begin(step) {
      if (active) finish();
      active = step;
      start = clock();
      update(browserStepLabels, elapsed, active);
    },
    finish,
  };
}

function addProgressPanel(node, name, label, hidden = false) {
  const panel = document.createElement("section");
  panel.className = "photo-organizer-transfer-progress";
  panel.setAttribute("aria-label", label);
  panel.hidden = hidden;
  Object.assign(panel.style, {
    boxSizing: "border-box",
    padding: "6px 9px",
    borderRadius: "0.5rem",
    border: "1px solid var(--border-color, #555)",
    background: "var(--comfy-menu-bg, #252525)",
    color: "var(--input-text, #eee)",
    fontSize: "12px",
    lineHeight: "1.35",
    overflow: "auto",
  });
  const heading = document.createElement("strong");
  const bar = document.createElement("progress");
  bar.style.width = "100%";
  const hint = document.createElement("div");
  hint.setAttribute("role", "status");
  const timing = document.createElement("div");
  timing.style.whiteSpace = "pre-line";
  panel.append(heading, bar, hint, timing);
  node.addDOMWidget(name, "custom", panel, {
    serialize: false, hideInPanel: true, getMinHeight: () => 76,
  });
  const render = function (title, detail, count = 0, total = null) {
    panel.hidden = false;
    heading.textContent = title;
    hint.textContent = detail;
    bar.hidden = total === null;
    if (total !== null) {
      bar.max = total;
      bar.value = count;
      bar.setAttribute("aria-label", title);
    }
  };
  let timer;
  render.timing = (labels, elapsed, active, done = false) => {
    clearInterval(timer);
    const received = performance.now();
    const update = () => {
      if (!panel.isConnected) clearInterval(timer);
      const live = active ? (performance.now() - received) / 1000 : 0;
      const lines = [];
      for (const [step, label] of Object.entries(labels)) {
        if (step === active) lines.push(`${label}: ${((elapsed[step] ?? 0) + live).toFixed(1)} s · running`);
        else if (step in elapsed) lines.push(`${label}: ${elapsed[step].toFixed(1)} s`);
        else if (done && Object.keys(elapsed).length) lines.push(`${label}: Skipped`);
      }
      if (!active && Object.keys(elapsed).length) {
        lines.push(`Measured total: ${Object.values(elapsed).reduce((sum, value) => sum + value, 0).toFixed(1)} s`);
      }
      timing.textContent = lines.join("\n");
    };
    if (active) timer = setInterval(update, 200);
    update();
  };
  render.panel = panel;
  return render;
}

function showPreviewProgress({ detail }) {
  const { prompt_id, node: nodeId, folder, stage, found, done, total, prepared, skipped } = detail;
  let panels = runningPreviews.get(prompt_id);
  let panel = panels?.get(nodeId);
  if (!panel) {
    const node = app.graph?.getNodeById?.(nodeId);
    panel = node && previewPanels.get(node);
    if (!panel || panel.folder.value !== folder) return;
    if (!panels) runningPreviews.set(prompt_id, panels = new Map());
    panels.set(nodeId, panel);
  }
  const count = number => photoCount.format(number);
  if (stage === "timing") {
    panel.render(serverStepLabels[detail.active_step], "");
    panel.timing(serverStepLabels, detail.timings, detail.active_step);
    return;
  }
  switch (stage) {
    case "scanning":
      panel.render("Scanning for photos", `${count(found)} found so far`);
      break;
    case "preparing":
      panel.render(`Preparing photos · ${count(done)} of ${count(total)} checked`,
        `${count(prepared)} prepared · ${count(skipped)} skipped`, done, total || null);
      break;
    case "grouping":
      panel.render(`Grouping photos · ${count(done)} of ${count(total)}`,
        `${count(total)} prepared for grouping`, done, total);
      break;
    case "contact_sheet":
      panel.render("Building the contact sheet", `${count(prepared)} photos prepared`);
      break;
    case "ready":
      panel.timing(serverStepLabels, detail.timings ?? {}, undefined, true);
      panel.render("Preview ready", `${count(prepared)} prepared · ${count(skipped)} skipped`);
      panels.delete(nodeId);
      if (!panels.size) runningPreviews.delete(prompt_id);
      break;
  }
}

async function removeServerCopies(id, token) {
  const url = `/photo-organizer/uploads/${encodeURIComponent(id)}`;
  for (let attempt = 0; ; attempt++) {
    const response = await api.fetchApi(url, {
      method: "DELETE", keepalive: true, headers: { "X-Photo-Organizer-Cleanup": token },
    });
    if (response.ok) return;
    if (response.status !== 409 || attempt === 5) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `Server cleanup failed (HTTP ${response.status}).`);
    }
    await new Promise(resolve => setTimeout(resolve, 750));
  }
}

async function* photos(directory, parts = []) {
  for await (const handle of directory.values()) {
    const name = handle.name;
    if (name.startsWith(".") || /[\\\x00-\x1f]/.test(name)) continue;
    if (handle.kind === "directory") {
      if (parts.length || name !== outputFolder) yield* photos(handle, [...parts, name]);
    } else if (photoExtension.test(name)) {
      yield { parent: directory, handle, path: [...parts, name].join("/") };
    }
  }
}

async function sameContents(first, second) {
  if (first.size !== second.size) return false;
  const chunkSize = 1024 * 1024;
  for (let offset = 0; offset < first.size; offset += chunkSize) {
    const [a, b] = await Promise.all(
      [first, second].map(file => file.slice(offset, offset + chunkSize).arrayBuffer())
    );
    const right = new Uint8Array(b);
    if (!new Uint8Array(a).every((byte, index) => byte === right[index])) return false;
  }
  return true;
}

async function writeFile(handle, data) {
  const stream = await handle.createWritable();
  try {
    await stream.write(data);
    await stream.close();
  } catch (error) {
    await stream.abort().catch(() => {});
    throw error;
  }
}

async function existingEntry(directory, name, kind = "file") {
  try {
    return await (kind === "file" ? directory.getFileHandle(name) : directory.getDirectoryHandle(name));
  } catch (error) {
    if (error.name === "NotFoundError") return null;
    throw error;
  }
}

function verifyPlan(plan, files) {
  const sources = new Set();
  const targets = new Set();
  const safePart = part => part && !part.startsWith(".") && !/[\\\x00-\x1f]/.test(part);
  for (const move of plan) {
    if (typeof move?.to !== "string" || typeof move.from !== "string") {
      throw new Error("The move plan has an invalid file path.");
    }
    const source = move.from.split("/");
    const [group, name, ...extra] = move.to.split("/");
    if ((files && !files.has(move.from)) || sources.has(move.from) || targets.has(move.to.toLowerCase())
        || source[0] === outputFolder || !source.every(safePart) || !photoExtension.test(source.at(-1))
        || !/^(Theme [0-9]{2,}|Unmatched)$/.test(group) || !safePart(name) || !photoExtension.test(name) || extra.length) {
      throw new Error("The move plan contains an invalid or duplicate file.");
    }
    if ((move.size !== undefined || move.lastModified !== undefined)
        && !(Number.isSafeInteger(move.size) && move.size >= 0 && Number.isSafeInteger(move.lastModified))) {
      throw new Error("The move plan has invalid photo details.");
    }
    sources.add(move.from);
    targets.add(move.to.toLowerCase());
  }
}

async function movePhoto(source, directory, name, resume = false) {
  const file = await source.handle.getFile();
  if (file.lastModified !== source.original.lastModified || file.size !== source.original.size
      || !await sameContents(file, source.original)) {
    throw new Error("The photo changed after upload.");
  }
  let target = await existingEntry(directory, name);
  if (!target) {
    target = await directory.getFileHandle(name, { create: true });
    await writeFile(target, file);
  } else if (resume && file.size > 0 && (await target.getFile()).size === 0) {
    // An interruption after creating the destination can leave an empty file.
    await writeFile(target, file);
  }
  const currentHandle = await source.parent.getFileHandle(source.handle.name);
  const current = await currentHandle.getFile();
  if (!await currentHandle.isSameEntry(source.handle)
      || current.lastModified !== file.lastModified
      || !await sameContents(current, await target.getFile())) {
    throw new Error("The original photo or destination changed. The original was kept.");
  }
  await source.parent.removeEntry(source.handle.name);
}

async function existingPhoto(root, path) {
  const parts = path.split("/");
  const name = parts.pop();
  let parent = root;
  for (const part of parts) {
    parent = await existingEntry(parent, part, "directory");
    if (!parent) return null;
  }
  const handle = await existingEntry(parent, name);
  return handle && { parent, handle, original: await handle.getFile() };
}

async function savedMoveRuns(root) {
  const byTheme = await existingEntry(root, outputFolder, "directory");
  const runs = [];
  if (!byTheme) return runs;
  for await (const run of byTheme.values()) {
    if (run.kind !== "directory" || !localRunName.test(run.name)) continue;
    if (!(await existingEntry(run, moveCompleteName)) && await existingEntry(run, movePlanName)) runs.push(run);
  }
  return runs.sort((a, b) => b.name.localeCompare(a.name));
}

async function readMovePlan(run) {
  const file = await (await run.getFileHandle(movePlanName)).getFile();
  const saved = JSON.parse(await file.text());
  const prefix = `${outputFolder}/${run.name}/`;
  if (!Array.isArray(saved) || !saved.length || saved.some(move => !move?.to?.startsWith?.(prefix))) {
    throw new Error("The saved plan does not match this local move folder.");
  }
  const moves = saved.map(move => ({ ...move, to: move.to.slice(prefix.length) }));
  verifyPlan(moves);
  return moves;
}

function withMoveLock(run, work) {
  if (!navigator.locks) return work();
  return navigator.locks.request(`photo-organizer-move:${run.name}`, { ifAvailable: true }, lock => {
    if (!lock) throw new Error("This move is already open in another tab.");
    return work();
  });
}

async function moveLocalPhotos(directory, run, moves, showProgress, files) {
  let moved = 0, alreadyMoved = 0;
  const errors = [];
  const title = files ? "Moving photos on this computer" : "Resuming local move";
  showProgress(title, `0 of ${moves.length} checked`, 0, moves.length);
  for (const [index, move] of moves.entries()) {
    try {
      const [label, name] = move.to.split("/");
      const source = files ? files.get(move.from) : await existingPhoto(directory, move.from);
      if (source) {
        if (move.size !== undefined
            && (source.original.size !== move.size || source.original.lastModified !== move.lastModified)) {
          throw new Error("The original changed since the move was planned. It was kept.");
        }
        const group = await run.getDirectoryHandle(label, { create: true });
        await movePhoto(source, group, name, !files);
        moved++;
      } else {
        const group = await existingEntry(run, label, "directory");
        const target = group && await existingEntry(group, name);
        const size = target && (await target.getFile()).size;
        if (!target || (move.size === undefined ? size === 0 : size !== move.size)) {
          throw new Error("The original is missing and the saved destination could not be verified.");
        }
        alreadyMoved++;
      }
    } catch (error) {
      errors.push(`${move.from} — ${error.message}`);
    }
    const done = moved + alreadyMoved;
    const failures = errors.length ? ` · ${errors.length} need attention` : "";
    showProgress(title, `${done} of ${moves.length} moved${failures}`, index + 1, moves.length);
  }
  if (!errors.length) await writeFile(await run.getFileHandle(moveCompleteName, { create: true }), "complete\n");
  return { moved, alreadyMoved, errors };
}

app.registerExtension({
  name: "PhotoOrganizer.Local",
  beforeConfigureGraph(graphData) {
    for (const node of graphData?.nodes ?? []) {
      if ((node.comfyClass ?? node.type) !== organizerType) continue;
      const values = node.widgets_values ?? [];
      const saved = node.widgets_values_named?.use_tensorrt ?? values.find(value => typeof value === "boolean");
      if (typeof saved !== "boolean") continue;
      const backend = saved ? dinoBackend : "CLIP ViT-H/14";
      const named = node.widgets_values_named ??= {};
      named.vision_backend = backend;
      if (values.length >= 4) values[3] = backend;
      delete named.use_tensorrt;
      if (typeof values[4] === "boolean") values[4] = null;
    }
  },
  setup() {
    api.addEventListener("photo_organizer.preview_progress", showPreviewProgress);
    for (const event of ["execution_error", "execution_interrupted", "execution_success"]) {
      api.addEventListener(event, ({ detail }) => {
        const panels = runningPreviews.get(detail.prompt_id);
        if (event !== "execution_success") {
          for (const panel of panels?.values() ?? []) {
            panel.render("Preview stopped", "Run Preview again to process the folder.");
          }
        }
        runningPreviews.delete(detail.prompt_id);
      });
    }
    const queuePrompt = app.queuePrompt;
    app.queuePrompt = async function (...args) {
      for (const node of uploadingOrganizers) {
        if ((node.graph === app.graph || node.graph?.rootGraph === app.graph)
            && node.mode !== modeNever && node.mode !== modeBypass) {
          notify("info", "Photo upload still in progress", "Wait for Ready to preview, then queue the workflow.");
          return false;
        }
      }
      for (const node of app.graph?.findNodesByType?.(organizerType) ?? []) syncVisionLoaders(node);
      return queuePrompt.apply(this, args);
    };
  },
  loadedGraphNode(node) {
    if ((node.comfyClass ?? node.type) === organizerType) queueMicrotask(() => selectBackendOnLoad(node));
  },
  nodeCreated(node) {
    const type = node.comfyClass ?? node.type;
    if (type === "PhotoOrganizerProgress") {
      const transfer = addProgressPanel(node, "transfer", "Local photo transfer");
      const preview = addProgressPanel(node, "preview", "Photo preview progress", true);
      transfer("Waiting for folder", "Choose a folder in the connected organizer.");
      progressNodes.set(node, { transfer, preview });
      const size = node.computeSize();
      node.setSize([Math.max(node.size[0], 350), Math.max(size[1], 220)]);
      return;
    }
    if (type === dinoLoaderType) {
      const engine = node.widgets?.find(widget => widget.name === "engine");
      if (!engine) return;
      const onChange = engine.callback;
      engine.callback = function (...args) {
        const result = onChange?.apply(this, args);
        for (const organizer of node.getOutputNodes?.(0) ?? []) {
          legacyBackendRequests.delete(organizer);
          legacyBackendSelection.delete(organizer);
          previewPanels.get(organizer)?.refreshLocalPreviewHint();
        }
        return result;
      };
      const onConfigure = node.onConfigure;
      node.onConfigure = function (info, ...args) {
        const result = onConfigure?.call(this, info, ...args);
        // Older workflows stored a switch before the engine name.
        const legacyMode = info?.widgets_values_named?.use_default_engine ?? info?.widgets_values?.[0];
        if (typeof legacyMode === "boolean") {
          const savedEngine = info.widgets_values_named?.engine ?? info.widgets_values?.[1];
          engine.value = legacyMode ? defaultDinoEngine : savedEngine ?? "";
        }
        return result;
      };
      return;
    }
    if (type !== organizerType) return;
    const folder = node.widgets.find(widget => widget.name === "folder");
    const action = node.widgets.find(widget => widget.name === "action");
    const similarity = node.widgets.find(widget => widget.name === "similarity");
    const backend = node.widgets.find(widget => widget.name === "vision_backend");
    const toggle = node.widgets.find(widget => widget.name === "use_tensorrt");
    if (backend && toggle) {
      toggle.type = "hidden";
      toggle.computeSize = () => [0, -4];
      // Do not send the migration-only default false value to the current
      // node API.  Explicit backend selection is the wire contract now.
      toggle.serialize = false;
      toggle.serializeValue = () => undefined;
      toggle.value = undefined;
    }
    for (const widget of [similarity, backend, toggle].filter(Boolean)) {
      const onChange = widget.callback;
      widget.callback = function (...args) {
        if (widget === backend) legacyBackendSelection.delete(node);
        const result = onChange?.apply(this, args);
        if (widget === toggle && backend) backend.value = toggle.value ? dinoBackend : "CLIP ViT-H/14";
        if (widget === backend || widget === toggle) syncVisionLoaders(node);
        refreshLocalPreviewHint();
        return result;
      };
    }
    const onConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
      const result = onConnectionsChange?.apply(this, args);
      queueMicrotask(() => {
        syncVisionLoaders(this);
        refreshLocalPreviewHint();
      });
      return result;
    };
    let selection, preview, transferInProgress = false;

    function hasCurrentPreview() {
      const currentBackend = backend?.value ?? "CLIP ViT-H/14";
      const currentEngine = [dinoBackend, autoBackend].includes(currentBackend) ? selectedDinoEngine(node) : undefined;
      const needsEngine = [dinoBackend, autoBackend].includes(currentBackend);
      const selectorMatches = preview?.vision_engine == null
        ? currentEngine === undefined : currentEngine !== undefined && currentEngine === preview.vision_engine;
      return preview && preview.similarity === Number(similarity.value)
        && preview.vision_backend === currentBackend
        && (!needsEngine || selectorMatches);
    }

    function refreshLocalPreviewHint() {
      if (transferInProgress || !preview || selection?.applied || folder.value !== selection?.destination) return false;
      if (!hasCurrentPreview()) {
        showProgress("Preview settings changed", "Press Run again to review the new groups.");
      } else if (preview.moves.length) {
        showProgress("Run complete", "Review the groups, then select Apply groups on this computer.");
      } else {
        showProgress("Run complete", "No photos to move. Check the preview report.");
      }
      return true;
    }

    function refreshFolderHint() {
      if (transferInProgress || refreshLocalPreviewHint()) return;
      const location = folder.value?.trim();
      if (!location) showProgress("Choose a folder", chooseFolderHint);
      else if (!selection && location.startsWith(`${uploadRoot}/`)) {
        showProgress("Restore local folder access", "Choose the local folder again, or select Resume interrupted move…");
      } else {
        showProgress("Ready to preview", "Press Run to review the groups.");
      }
    }

    const onFolderChange = folder.callback;
    folder.callback = function (...args) {
      const result = onFolderChange?.apply(this, args);
      refreshFolderHint();
      return result;
    };
    const onConfigure = node.onConfigure;
    node.onConfigure = function (info, ...args) {
      const result = onConfigure?.call(this, info, ...args);
      // Old organizer graphs stored the Boolean in the final widget value.
      // Translate it once to the current explicit selector.
      const namedToggle = info?.widgets_values_named?.use_tensorrt;
      const saved = namedToggle
        ?? info?.widgets_values?.find(value => typeof value === "boolean");
      const hasExplicitBackend = Object.hasOwn(info?.widgets_values_named ?? {}, "vision_backend")
        || info?.widgets_values?.some(value => ["CLIP ViT-H/14", dinoBackend, autoBackend].includes(value));
      // A Boolean in a saved graph is an old compatibility choice and
      // historically takes precedence even if that graph also carried a
      // backend value. New graphs omit it through `serialize = false`.
      if (typeof saved === "boolean" && backend) {
        backend.value = saved ? dinoBackend : "CLIP ViT-H/14";
      } else if (!hasExplicitBackend) {
        legacyBackendSelection.add(this);
      }
      if (toggle) toggle.value = undefined;
      queueMicrotask(() => {
        if (legacyBackendSelection.has(this)) selectBackendOnLoad(this);
        refreshFolderHint();
        const size = this.computeSize();
        if (this.size[1] < size[1]) this.setSize([this.size[0], size[1]]);
      });
      return result;
    };

    async function cleanAppliedUpload() {
      try {
        browserTimings.begin("cleanup");
        await removeServerCopies(selection.id, selection.cleanupToken);
        selection.cleanupPending = false;
        if (folder.value === selection.destination) {
          folder.value = "";
          folder.callback?.("");
          node.setDirtyCanvas(true, true);
          app.graph.change();
        }
        return true;
      } catch (error) {
        showProgress("Server cleanup pending", "Click Apply groups on this computer again to retry.");
        notify("warn", "Local photos moved. Server cleanup pending.",
          `${error.message} Click Apply groups on this computer again to retry cleanup.`);
        return false;
      } finally {
        browserTimings.finish();
      }
    }

    async function finishLocalMove(directory, run, total, { moved, alreadyMoved, errors }) {
      const done = moved + alreadyMoved;
      if (errors.length) {
        showProgress(`${done} of ${total} photos moved`, "Resolve the reported issue, then select Resume interrupted move…");
        notify("warn", `${errors.length} photos need attention`, errors[0]);
        return;
      }
      const destination = `${directory.name}/${outputFolder}/${run.name}`;
      if (selection?.runName === run.name && await directory.isSameEntry(selection.directory)) {
        selection.cleanupPending = true;
        showProgress(`${done} of ${total} photos moved`, "Removing the temporary server copies…", total, total);
        if (!(await cleanAppliedUpload())) return;
        showProgress("Move complete · server copies removed", `${done} photos in ${outputFolder}.`);
        notify("success", "Local move complete", `${destination} · server copies removed.`);
      } else {
        showProgress("Move complete", `${done} photos in ${outputFolder}.`);
        notify("success", "Local move complete", destination);
      }
    }

    node.addWidget("button", "Choose local folder…", null, async () => {
      if (transferInProgress) return;
      if (!window.isSecureContext || typeof window.showDirectoryPicker !== "function") {
        notify("info", "Local folder access needs Chrome or Edge",
          "Open ComfyUI on localhost or over trusted HTTPS.");
        return;
      }
      transferInProgress = true;
      uploadingOrganizers.add(node);
      try {
        const directory = await window.showDirectoryPicker({ mode: "readwrite" });
        selection = undefined;
        preview = undefined;
        browserTimings.reset();
        browserTimings.begin("scan");
        showProgress("Checking folder for images…", waitForUploadHint);
        const files = new Map();
        for await (const entry of photos(directory)) {
          files.set(entry.path, { ...entry, original: await entry.handle.getFile() });
        }
        if (!files.size) {
          showProgress("No new photos in this folder", chooseFolderHint);
          notify("info", "No new photos in this folder",
            "Choose a folder with photos outside By Theme. To regroup photos, choose a previous run folder inside By Theme.");
          return;
        }
        browserTimings.begin("upload");
        const { id, folder: destination, cleanup_token: cleanupToken } = await startUpload();
        showProgress(`Uploading to the server · 0 of ${files.size}`, waitForUploadHint, 0, files.size);
        let uploaded = 0;
        for (const { path, handle, original } of files.values()) {
          const subfolder = path.slice(0, path.lastIndexOf("/") + 1);
          await uploadPhoto(original, handle.name, subfolder ? destination + "/" + subfolder.slice(0, -1) : destination);
          uploaded++;
          showProgress(`Uploading to the server · ${uploaded} of ${files.size}`, waitForUploadHint, uploaded, files.size);
        }
        selection = { directory, files, id, destination, cleanupToken };
        folder.value = destination;
        folder.callback?.(destination);
        action.value = "Preview";
        action.callback?.("Preview");
        node.setDirtyCanvas(true, true);
        app.graph.change();
        showProgress(`${files.size} photos ready to preview`, "Upload complete. Press Run to review the groups.");
        notify("success", `Ready to preview ${files.size} photos`, "Queue the workflow, then review the groups.");
      } catch (error) {
        if (error.name !== "AbortError") {
          showProgress("Upload failed", "Choose a local folder to try again.");
          notify("error", "Could not prepare the local folder", error.message);
        }
      } finally {
        browserTimings.finish();
        uploadingOrganizers.delete(node);
        transferInProgress = false;
      }
    }, { serialize: false });

    const onExecuted = node.onExecuted;
    node.onExecuted = function (output, ...args) {
      const plan = output?.photo_organizer_plan?.[0];
      if (selection && !selection.applied && selection.id === plan?.upload && Array.isArray(plan.moves)) {
        preview = plan;
        refreshLocalPreviewHint();
      }
      return onExecuted?.call(this, output, ...args);
    };

    node.addWidget("button", "Apply groups on this computer", null, async () => {
      if (transferInProgress) {
        notify("info", "Local folder operation in progress", "Wait for the upload or move to finish.");
        return;
      }
      if (selection?.cleanupPending) {
        transferInProgress = true;
        try {
          showProgress("Removing temporary server copies…", "");
          if (await cleanAppliedUpload()) {
            showProgress("Server copies removed", chooseFolderHint);
            notify("success", "Server copies removed", "The temporary upload was deleted.");
          }
        } finally {
          transferInProgress = false;
        }
        return;
      }
      if (!selection || folder.value !== selection.destination) {
        notify("info", "Choose a local folder in this tab",
          "Use Choose local folder… to grant access to the originals, then queue Preview.");
        return;
      }
      if (selection.applied) {
        notify("info", "This local selection was already applied",
          "Choose the folder again to preview any photos still outside By Theme.");
        return;
      }
      if (!hasCurrentPreview()) {
        notify("info", "Preview the current selection first", "Queue Preview and wait for the contact sheet before applying groups.");
        return;
      }
      if (!preview.moves.length) {
        notify("info", "No photos to move", "Review the preview report for skipped files.");
        return;
      }
      transferInProgress = true;
      const plan = preview;
      try {
        verifyPlan(plan.moves, selection.files);
        const directory = selection.directory;
        if (await directory.requestPermission({ mode: "readwrite" }) !== "granted") {
          throw new Error("Write access to the folder is required.");
        }
        if (!window.confirm(`Move ${plan.moves.length} photos into By Theme inside "${directory.name}"?`)) return;
        browserTimings.begin("apply");
        const byTheme = await directory.getDirectoryHandle(outputFolder, { create: true });
        const runName = new Date().toISOString().replaceAll(":", "-") + " " + crypto.randomUUID();
        const run = await byTheme.getDirectoryHandle(runName, { create: true });
        await withMoveLock(run, async () => {
          const manifest = await run.getFileHandle(movePlanName, { create: true });
          await writeFile(manifest, JSON.stringify(plan.moves.map(({ from, to }) => {
            const { size, lastModified } = selection.files.get(from).original;
            return { from, to: `${outputFolder}/${runName}/${to}`, size, lastModified };
          }), null, 2) + "\n");
          selection.applied = true;
          selection.runName = run.name;
          preview = undefined;
          const result = await moveLocalPhotos(directory, run, plan.moves, showProgress, selection.files);
          await finishLocalMove(directory, run, plan.moves.length, result);
        });
      } catch (error) {
        showProgress("Could not apply groups", error.message);
        notify("error", "Could not apply the local move plan", error.message);
      } finally {
        browserTimings.finish();
        transferInProgress = false;
      }
    }, { serialize: false });

    node.addWidget("button", "Resume interrupted move…", null, async () => {
      if (transferInProgress) {
        notify("info", "Local folder operation in progress", "Wait for the upload or move to finish.");
        return;
      }
      if (!window.isSecureContext || typeof window.showDirectoryPicker !== "function") {
        notify("info", "Local folder access needs Chrome or Edge", "Open ComfyUI on localhost or over trusted HTTPS.");
        return;
      }
      transferInProgress = true;
      try {
        const directory = await window.showDirectoryPicker({ mode: "readwrite" });
        const runs = await savedMoveRuns(directory);
        if (!runs.length) {
          notify("info", "No saved moves to resume", "Choose the original photo folder that contains By Theme.");
          return;
        }
        let run = runs[0];
        if (runs.length > 1) {
          const choices = runs.map((entry, index) => `${index + 1}. ${entry.name}`).join("\n");
          const choice = window.prompt(`Choose a saved move by number:\n${choices}`, "1");
          if (choice === null) return;
          run = runs[Number(choice) - 1];
          if (!run) throw new Error("Choose a number from the list of saved moves.");
        }
        await withMoveLock(run, async () => {
          if (await existingEntry(run, moveCompleteName)) {
            notify("info", "Move already complete", `${outputFolder}/${run.name}`);
            return;
          }
          const moves = await readMovePlan(run);
          const olderPlan = moves.some(move => move.size === undefined)
            ? "\nThis older plan uses the photos currently at its saved source paths." : "";
          if (!window.confirm(`Resume the saved move for ${moves.length} photos in "${directory.name}"?\n${outputFolder}/${run.name}${olderPlan}`)) return;
          browserTimings.begin("resume");
          const result = await moveLocalPhotos(directory, run, moves, showProgress);
          await finishLocalMove(directory, run, moves.length, result);
        });
      } catch (error) {
        if (error.name === "AbortError") return;
        showProgress("Could not resume move", error.message);
        notify("error", "Could not resume the local move", error.message);
      } finally {
        browserTimings.finish();
        transferInProgress = false;
      }
    }, { serialize: false });
    const transferPanel = addProgressPanel(node, "local_photo_transfer", "Local photo transfer");
    const previewPanel = addProgressPanel(node, "photo_organizer_preview", "Photo preview progress", true);
    function mirrorProgress(panel, kind, ...args) {
      const displays = (node.getOutputNodes?.(0) ?? []).map(target => progressNodes.get(target)).filter(Boolean);
      panel(...args);
      panel.panel.hidden = displays.length > 0;
      for (const display of displays) display[kind](...args);
    }
    const showProgress = (...args) => mirrorProgress(transferPanel, "transfer", ...args);
    const showPreview = (...args) => mirrorProgress(previewPanel, "preview", ...args);
    function mirrorTiming(panel, kind, ...args) {
      panel.timing(...args);
      for (const target of node.getOutputNodes?.(0) ?? []) {
        progressNodes.get(target)?.[kind].timing(...args);
      }
    }
    const browserTimings = makeBrowserTimings((...args) => mirrorTiming(transferPanel, "transfer", ...args));
    let latestServerTimings = {};
    previewPanels.set(node, {
      folder, render: showPreview, refreshLocalPreviewHint,
      timing(labels, durations, active, done) {
        latestServerTimings = durations;
        mirrorTiming(previewPanel, "preview", labels, durations, active, done);
      },
      stopTiming() { mirrorTiming(previewPanel, "preview", serverStepLabels, latestServerTimings); },
    });
    refreshFolderHint();
    const size = node.computeSize();
    if (node.size[1] < size[1]) node.setSize([node.size[0], size[1]]);
  },
});
