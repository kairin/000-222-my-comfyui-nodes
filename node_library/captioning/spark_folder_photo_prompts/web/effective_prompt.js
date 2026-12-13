import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const promptFields = [
  "caption_preset", "instruction", "lora_type", "trigger_word", "ideogram_json", "preset_templates",
  "placeholder_values", "auto_placeholders", "trigger_subject", "description_sentence", "visibility_rules",
];

const previewEvent = "spark:resolved-caption-prompt";
const templateFields = ["instruction", "preset_templates"];
const controlSources = {
  instruction: "template_source", preset_templates: "template_source",
  visibility_rules: "visibility_rules", placeholder_values: "placeholder_values",
};

function addVisibleRuleEditor(panel, widget, onChange) {
  const list = panel.querySelector("[data-rule-list]");
  const add = panel.querySelector("[data-add-rule]");
  let renderedValue;
  list.addEventListener("wheel", (event) => event.stopPropagation(), {passive: true});

  function saveRules() {
    renderedValue = Array.from(list.querySelectorAll("input"), (input) => input.value).join("\n");
    widget.value = renderedValue;
    onChange();
  }

  function appendRule(value) {
    const row = document.createElement("div");
    row.className = "spark-caption-rule";
    const input = document.createElement("input");
    input.type = "text";
    input.setAttribute("aria-label", "Visible-only wording rule");
    input.placeholder = "If the feature is clearly visible, use this wording";
    input.value = value;
    input.addEventListener("input", saveRules);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Remove wording rule");
    remove.addEventListener("click", () => {
      row.remove();
      saveRules();
    });
    row.append(input, remove);
    list.append(row);
    return input;
  }

  add.addEventListener("click", () => {
    const input = appendRule("");
    saveRules();
    input.focus({preventScroll: true});
    list.scrollTop = list.scrollHeight;
  });

  return () => {
    const value = String(widget.value ?? "");
    if (renderedValue === value) return;
    renderedValue = value;
    list.replaceChildren();
    if (value) value.split(/\r?\n/).forEach(appendRule);
  };
}

function addPlaceholderEditor(panel, widget, insertToken, onChange) {
  const list = panel.querySelector("[data-substitutions]");
  const rows = new Set();
  const readValues = () => JSON.parse(widget.value || "{}");

  function save(values) {
    widget.value = JSON.stringify(values);
    onChange();
  }

  function appendPlaceholder(key = "") {
    const element = document.createElement("div");
    element.className = "spark-placeholder-entry";
    const name = document.createElement("input");
    name.type = "text";
    name.placeholder = "Name, e.g. Subject A";
    name.setAttribute("aria-label", "Placeholder name");
    const value = document.createElement("input");
    value.type = "text";
    value.setAttribute("aria-label", "Placeholder value");
    const insert = document.createElement("button");
    insert.type = "button";
    insert.textContent = "Insert";
    insert.disabled = !key;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Remove placeholder");
    const origin = document.createElement("small");
    origin.className = "placeholder-origin";
    const row = {element, name, value, insert, remove, origin, key};
    rows.add(row);
    element.append(name, value, insert, remove, origin);
    list.append(element);

    function commit() {
      const next = name.value.trim().toUpperCase().replace(/[\s-]+/g, "_");
      let error = "";
      if (!/^[A-Z][A-Z0-9_]{0,63}$/.test(next) || ["PROJECT_TRIGGER", "AUTO_DETAILS"].includes(next)) {
        error = "Enter a name starting with a letter, using letters, numbers, spaces, or underscores.";
      } else if ([...rows].some((other) => other !== row && other.key === next)) {
        error = "That placeholder already has a row.";
      }
      name.setCustomValidity(error);
      if (error) {
        name.reportValidity();
        return false;
      }
      const values = readValues();
      if (row.key && row.key !== next) delete values[row.key];
      row.key = next;
      values[next] = value.value;
      if (JSON.stringify(values) !== widget.value) save(values);
      return true;
    }

    name.addEventListener("input", () => {
      name.setCustomValidity("");
      insert.disabled = !name.value.trim();
    });
    name.addEventListener("change", () => {
      if (name.value.trim() || row.key) commit();
    });
    value.addEventListener("input", () => {
      if (name.value.trim()) commit();
    });
    insert.addEventListener("click", () => {
      if (commit()) insertToken("{{" + row.key + "}}");
    });
    remove.addEventListener("click", () => {
      const values = readValues();
      if (!name.readOnly) {
        rows.delete(row);
        element.remove();
      }
      if (row.key) delete values[row.key];
      save(values);
    });
    return row;
  }

  panel.querySelector("[data-add-placeholder]").addEventListener("click", () => {
    appendPlaceholder().name.focus({preventScroll: true});
    list.closest(".placeholder-inventory").scrollTop = list.scrollHeight;
  });

  return (names, auto, filled) => {
    const values = readValues();
    const keys = new Set([...names, ...Object.keys(values)]);
    const referenced = new Set(names);
    for (const row of rows) {
      if (row.key && !keys.has(row.key)) {
        rows.delete(row);
        row.element.remove();
      }
    }
    for (const key of keys) {
      const row = [...rows].find((entry) => entry.key === key) ?? appendPlaceholder(key);
      row.name.readOnly = referenced.has(key);
      if (document.activeElement !== row.name) {
        row.name.value = key.toLowerCase().replaceAll("_", " ").replace(/\b\w/g, (initial) => initial.toUpperCase());
      }
      const manual = values[key] ?? "";
      if (row.value.value !== manual) row.value.value = manual;
      row.value.placeholder = auto && row.name.readOnly ? "Blank fills from the photo" : "Enter a value";
      row.insert.disabled = false;
      row.insert.title = "Insert {{" + key + "}} into the last selected text field or the description sentence";
      row.remove.disabled = row.name.readOnly && !manual;
      row.remove.textContent = row.name.readOnly ? "Clear" : "×";
      row.remove.setAttribute("aria-label", row.name.readOnly ? "Clear placeholder value" : "Remove placeholder");
      row.origin.textContent = manual ? "Manual value" : filled?.[key] ? "Model filled: " + filled[key] : "";
    }
  };
}

function captionUsesStudio(studio, detail) {
  if (!studio || app.graph.getNodeById(studio.id) !== studio) return false;
  const captions = app.graph.getNodeById(Number(detail.node));
  if (captions === studio) return true;
  const slot = captions?.inputs?.findIndex((input) => input.name === "caption_settings") ?? -1;
  return slot >= 0 && captions.getInputNode(slot) === studio;
}

function addEditorHost(node, inputName, fields, label) {
  const host = document.createElement("section");
  host.className = "spark-caption-studio spark-caption-template-host";
  host.setAttribute("aria-label", label);
  node.sparkCaptionEditor = {host, inputName};
  for (const widget of node.widgets ?? []) {
    if (!fields.includes(widget.name)) continue;
    widget.hidden = true;
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    if (widget.inputEl) widget.inputEl.style.display = "none";
  }
  node.addDOMWidget("caption_section_editor", "custom", host, {
    serialize: false, hideInPanel: true, getMinHeight: () => 125, selectOn: ["click", "focus"],
  });
}

function addStudio(node, standalone) {
  const settings = Object.fromEntries(
    promptFields.map((name) => [name, node.widgets?.find((widget) => widget.name === name)]),
  );
  if (Object.values(settings).some((widget) => !widget)) return;

  const panel = document.createElement("section");
  panel.className = "spark-effective-caption-prompt spark-caption-studio";
  panel.innerHTML = [
    '<style>',
    '.spark-caption-studio { box-sizing:border-box; display:flex; flex-direction:column; gap:5px; height:100%; color:var(--input-text,#eee); padding-block:5px; font-size:13px; overflow:auto }',
    '.spark-caption-studio header { display:flex; align-items:center; justify-content:space-between; gap:.5rem }',
    '.spark-caption-studio button { border:1px solid var(--border-color,#555); border-radius:4px; padding:4px 7px; background:var(--comfy-input-bg,#252525);color:inherit }',
    '.spark-caption-studio button:disabled { opacity:.5 }',
    '.spark-caption-studio textarea { background:var(--comfy-input-bg,#252525); border:1px solid var(--border-color,#555); border-radius:5px; box-sizing:border-box; width:100%; min-height:80px; padding:8px; color:inherit; font:inherit; line-height:1.4; resize:none }',
    '.spark-caption-studio [data-template-pane] { display:flex; flex:2; flex-direction:column; gap:5px; min-height:130px }',
    '.spark-caption-studio [data-template] { flex:1 }',
    '.spark-caption-template-host:empty::before { content:"Connect to Caption Settings to edit this section."; }',
    '.spark-caption-studio [data-effective] { flex:1 }',
    '.spark-caption-studio .placeholder-inventory { display:grid; gap:4px; max-height:165px; flex:none; overflow:auto }',
    '.spark-caption-studio [data-placeholder-pane] { display:flex; flex-direction:column; flex:none; gap:5px }',
    '.spark-caption-template-host [data-placeholder-pane],.spark-caption-template-host [data-visibility-editor] { flex:1; min-height:0; align-content:start }',
    '.spark-caption-template-host .placeholder-inventory,.spark-caption-template-host [data-rule-list] { max-height:none; min-height:0; overflow:auto }',
    '.spark-caption-studio .substitutions { display:grid; gap:5px }',
    '.spark-caption-studio .placeholder-origin { display:block; font-size:11px; opacity:.8 }',
    '.spark-caption-studio [data-visibility-editor] { display:grid; gap:5px; flex:none }',
    '.spark-caption-studio [data-rule-list] { display:grid; gap:4px; max-height:190px; overflow:auto; overscroll-behavior:contain }',
    '.spark-caption-studio .spark-caption-rule { display:flex; gap:5px; align-items:center }',
    '.spark-caption-studio .spark-placeholder-entry { display:grid; grid-template-columns:minmax(90px,1fr) minmax(110px,1.4fr) auto auto; gap:4px; align-items:center }',
    '.spark-caption-studio .spark-placeholder-entry .placeholder-origin { grid-column:2/-1; overflow-wrap:anywhere }',
    '.spark-caption-studio .spark-placeholder-entry .placeholder-origin:empty { display:none }',
    '.spark-caption-studio .placeholder-row { display:flex; gap:.5rem; align-items:baseline; overflow-wrap:anywhere }',
    '.spark-caption-studio .placeholder-row code { flex:none }',
    '.spark-caption-studio input { min-width:0; flex:1; border:1px solid var(--border-color,#555); border-radius:4px; background:var(--comfy-input-bg,#252525); color:inherit; padding:3px 6px }',
    '.spark-caption-studio p { margin:1px 0; font-size:11px; opacity:.83 }',
    '</style>',
    '<section data-template-pane><header><strong data-title>Caption template</strong><button type="button" data-reset>Reset template</button></header>',
    '<textarea aria-label="Caption template" data-template spellcheck="false" disabled></textarea>',
    '<p>Wrap mode-specific text in [[CHARACTER]], [[STYLE]], or [[TRIGGER]] with a matching closing marker.</p></section>',
    '<section data-visibility-editor><header><strong>Visible-only wording rules</strong>',
    '<button type="button" data-add-rule>+ Add rule</button></header><div data-rule-list></div></section>',
    '<section data-placeholder-pane><header><strong>Placeholders</strong><button type="button" data-add-placeholder>+ Add placeholder</button></header>',
    '<div class="placeholder-inventory">',
    '<div data-builtins></div><div class="substitutions" data-substitutions></div>',
    '<section data-photo-fields hidden><strong data-auto-title>Created automatically</strong><div data-auto-fields></div></section>',
    '</div>',
    '<p>Join fields in the description sentence, such as {{SUBJECT_A}} is holding {{OBJECT_B}}. Auto placeholders can fill blanks from the photo.</p></section>',
    '<strong data-effective-title>Effective caption prompt</strong>',
    '<textarea aria-label="Effective caption prompt" data-effective readonly spellcheck="false"></textarea>',
  ].join("");
  const title = panel.querySelector("[data-title]");
  const templatePane = panel.querySelector("[data-template-pane]");
  const visibilityEditor = panel.querySelector("[data-visibility-editor]");
  const placeholderPane = panel.querySelector("[data-placeholder-pane]");
  const editor = panel.querySelector("[data-template]");
  const prompt = panel.querySelector("[data-effective]");
  const reset = panel.querySelector("[data-reset]");
  const builtins = panel.querySelector("[data-builtins]");
  const photoFields = panel.querySelector("[data-photo-fields]");
  const autoTitle = panel.querySelector("[data-auto-title]");
  const autoFields = panel.querySelector("[data-auto-fields]");
  reset.disabled = true;
  if (standalone) {
    panel.querySelector("[data-effective-title]").remove();
    prompt.remove();
  }

  const studioWidget = node.addDOMWidget("effective_caption_prompt", "custom", panel, {
    serialize: false,
    hideInPanel: true,
    getMinHeight: () => standalone ? 345 : 435,
    selectOn: ["click", "focus"],
  });

  for (const field of [settings.instruction, settings.preset_templates, settings.placeholder_values, settings.visibility_rules]) {
    field.hidden = true;
    field.type = "hidden";
    field.computeSize = () => [0, -4];
    if (field.inputEl) field.inputEl.style.display = "none";
  }

  function linkedEditor(inputName) {
    const slot = node.inputs?.findIndex((input) => input.name === inputName) ?? -1;
    if (slot < 0) return undefined;
    const source = node.getInputNode(slot);
    if (source?.sparkCaptionEditor?.inputName === inputName) return source;
  }
  function setting(name) {
    return (controlSources[name] && linkedEditor(controlSources[name])?.widgets?.find((item) => item.name === name))
      || settings[name];
  }
  const linkedValue = (name) => ({
    get value() { return setting(name).value; },
    set value(value) { setting(name).value = value; },
  });
  const readSettings = () => Object.fromEntries(promptFields.map((name) => [name, setting(name).value]));
  const panes = [
    ["template_source", templatePane], ["visibility_rules", visibilityEditor], ["placeholder_values", placeholderPane],
  ].map(([name, pane]) => {
    const anchor = document.createComment(name);
    panel.insertBefore(anchor, pane);
    return {name, pane, anchor};
  });
  function setEditorLocation() {
    for (const {name, pane, anchor} of panes) {
      const host = linkedEditor(name)?.sparkCaptionEditor.host;
      if (host && (!host.firstElementChild || host.firstElementChild === pane)) {
        if (pane.parentNode !== host) host.append(pane);
      } else if (pane.parentNode !== panel) {
        anchor.after(pane);
      }
    }
  }
  const updateRuleRows = addVisibleRuleEditor(panel, linkedValue("visibility_rules"), () => {
    app.graph.change();
    refresh();
  });
  const selectedKey = () => settings.caption_preset.value === "Ideogram 4" && settings.ideogram_json.value
    ? "Ideogram 4 JSON"
    : settings.caption_preset.value;
  let pending;
  let request;
  let lastState;
  let activeKey;
  let defaultTemplate;
  let seenOnPhoto;
  let legacyRun;
  let insertionField;
  editor.addEventListener("focus", () => { insertionField = editor; });
  visibilityEditor.addEventListener("focusin", ({target}) => {
    if (target.matches("[data-rule-list] input")) insertionField = target;
  });
  settings.description_sentence.inputEl?.addEventListener("focus", ({target}) => {
    insertionField = target;
  });
  const updatePlaceholderRows = addPlaceholderEditor(panel, linkedValue("placeholder_values"), (token) => {
    const target = insertionField;
    if (target?.isConnected && !target.disabled && typeof target.setRangeText === "function") {
      target.setRangeText(token, target.selectionStart, target.selectionEnd, "end");
      if (target === settings.description_sentence.inputEl) {
        settings.description_sentence.value = target.value;
        app.graph.change();
      }
      target.dispatchEvent(new Event("input", {bubbles: true}));
      target.focus();
    } else {
      const description = settings.description_sentence;
      description.value = [String(description.value ?? "").trimEnd(), token].filter(Boolean).join(" ");
      app.graph.change();
      refresh();
    }
  }, () => {
    showPlaceholderInputs();
    app.graph.change();
    refresh();
  });

  function namesInTemplate(text) {
    return Array.from(new Set(
      Array.from(text.matchAll(/\{\{([a-z][a-z0-9_]{0,63})\}\}/gi), (match) => match[1].toUpperCase()),
    ));
  }

  function displaySetting(container, name, value) {
    const row = document.createElement("div");
    row.className = "placeholder-row";
    const token = document.createElement("code");
    token.textContent = name;
    const description = document.createElement("span");
    description.textContent = value;
    row.append(token, description);
    container.append(row);
  }

  function publishPreview(instruction, error, photoSpecific = false) {
    prompt.value = instruction ?? "";
    prompt.placeholder = error ?? "";
    prompt.scrollTop = 0;
    if (standalone) {
      node.sparkCaptionPreview = { instruction, error, photoSpecific };
      document.dispatchEvent(new CustomEvent(previewEvent, { detail: node }));
    }
  }

  function showPlaceholderInputs() {
    const allText = [editor.value, settings.description_sentence.value, setting("visibility_rules").value].join("\n");
    const tokens = namesInTemplate(allText);
    const names = tokens.filter((name) => !["PROJECT_TRIGGER", "AUTO_DETAILS"].includes(name));
    const auto = settings.auto_placeholders.value;
    const observed = auto && seenOnPhoto?.template_key === selectedKey() ? seenOnPhoto : undefined;

    builtins.replaceChildren();
    const trigger = /\{trigger\}/i.test(allText) || tokens.includes("PROJECT_TRIGGER");
    if (trigger) {
      const label = tokens.includes("PROJECT_TRIGGER") ? "{{PROJECT_TRIGGER}}" : "{trigger}";
      const text = String(settings.trigger_word.value ?? "").trim();
      const subject = settings.lora_type.value === "Character" ? settings.trigger_subject.value.trim() : "";
      const description = text ? "Template · Trigger word: " + text : "Template · uses Trigger word";
      displaySetting(builtins, label, subject && text ? description + " → " + subject : description);
    }
    if (tokens.includes("AUTO_DETAILS")) {
      displaySetting(builtins, "{{AUTO_DETAILS}}", "Template · inserts the fields created automatically");
    }
    updatePlaceholderRows(names, auto, observed?.filled);

    photoFields.hidden = !auto;
    if (auto) {
      autoTitle.textContent = observed ? "Created automatically · " + observed.photo : "Created automatically";
      autoFields.replaceChildren();
      const fields = Object.entries(observed?.created ?? {});
      if (fields.length) {
        for (const [name, value] of fields) displaySetting(autoFields, name, value);
      } else {
        autoFields.textContent = observed ? "The model found no additional fields for this photo." : "Run a photo to see extra fields.";
      }
    }
  }

  function receiveObservation({detail}) {
    if (!detail.placeholder_sources || !captionUsesStudio(node, detail)) return;
    seenOnPhoto = { ...detail.placeholder_sources, photo: detail.photo };
    showPlaceholderInputs();
  }

  function receiveCaption({detail}) {
    if (!captionUsesStudio(node, detail)) return;
    if (detail.reset) {
      seenOnPhoto = undefined;
      legacyRun = undefined;
      if (settings.auto_placeholders.value) {
        const mode = settings.lora_type.value.toUpperCase();
        const hasTrigger = String(settings.trigger_word.value ?? "").trim() !== "";
        const active = [editor.value, settings.description_sentence.value, setting("visibility_rules").value].join("\n").replace(
          /\[\[(CHARACTER|STYLE|TRIGGER)\]\]([\s\S]*?)\[\[\/\1\]\]/g,
          (_, section, body) => section === mode || section === "TRIGGER" && hasTrigger ? body : "",
        );
        legacyRun = { key: selectedKey(), names: new Set(namesInTemplate(active)) };
      }
    } else {
      if (!legacyRun || seenOnPhoto?.photo === detail.photo || !detail.observed) return;
      const filled = {};
      const created = {};
      for (const [name, value] of Object.entries(detail.observed)) {
        const group = legacyRun.names.has(name) ? filled : created;
        group[name] = value;
      }
      seenOnPhoto = { template_key: legacyRun.key, filled, created, photo: detail.photo };
    }
    showPlaceholderInputs();
  }
  api.addEventListener("spark.caption_prompt", receiveObservation);
  api.addEventListener("spark.caption_preview", receiveCaption);

  function storeTemplate(value, restore = false) {
    if (activeKey !== selectedKey()) return;
    if (activeKey === "Custom") {
      setting("instruction").value = value;
    } else {
      const widget = setting("preset_templates");
      const saved = JSON.parse(widget.value || "{}");
      if (restore) delete saved[activeKey];
      else saved[activeKey] = value;
      widget.value = JSON.stringify(saved);
    }
    reset.disabled = value === defaultTemplate;
    showPlaceholderInputs();
    app.graph.change();
    refresh();
  }

  editor.addEventListener("input", () => storeTemplate(editor.value));
  reset.addEventListener("click", () => {
    editor.value = defaultTemplate;
    storeTemplate(defaultTemplate, true);
  });

  function refresh() {
    setEditorLocation();
    updateRuleRows();
    document.dispatchEvent(new CustomEvent("spark:caption-settings-changed", {detail: node}));
    clearTimeout(pending);
    if (selectedKey() !== activeKey) {
      editor.disabled = true;
      reset.disabled = true;
      title.textContent = selectedKey() + " caption template";
    }

    pending = setTimeout(async () => {
      const linked = node.inputs?.some((input) => input.link != null
        && (promptFields.includes(input.name) || input.name === "template_source") && !linkedEditor(input.name));
      const values = readSettings();
      const state = JSON.stringify({ values, linked });
      if (state === lastState) return;
      lastState = state;
      request?.abort();
      if (linked) {
        editor.disabled = true;
        reset.disabled = true;
        publishPreview("", "A linked input supplies part of this prompt when the workflow runs.");
        return;
      }
      const controller = new AbortController();
      request = controller;
      publishPreview("", "Resolving caption prompt…");
      try {
        const response = await api.fetchApi("/spark/caption-instruction", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(values),
          signal: controller.signal,
        });
        const data = await response.json();
        if (controller.signal.aborted || JSON.stringify(values) !== JSON.stringify(readSettings())) return;
        if (!response.ok) throw new Error(data.error);
        activeKey = data.key;
        defaultTemplate = data.default_template;
        title.textContent = activeKey + " caption template";
        if (editor.value !== data.template) editor.value = data.template;
        showPlaceholderInputs();
        editor.disabled = false;
        reset.disabled = data.template === defaultTemplate;
        publishPreview(data.instruction, data.error, data.photo_specific);
      } catch (error) {
        if (!controller.signal.aborted) {
          lastState = undefined;
          publishPreview("", error.message || "Could not load the effective prompt.");
        }
      }
    }, 120);
  }

  for (const widget of Object.values(settings)) {
    const callback = widget.callback;
    widget.callback = function (...args) {
      const result = callback?.apply(this, args);
      refresh();
      return result;
    };
    widget.inputEl?.addEventListener("input", refresh);
  }
  settings.trigger_subject.label = "Trigger subject";
  settings.description_sentence.label = "Description sentence";

  const onConfigure = node.onConfigure;
  node.onConfigure = function (...args) {
    const result = onConfigure?.apply(this, args);
    refresh();
    return result;
  };
  const onConnectionsChange = node.onConnectionsChange;
  node.onConnectionsChange = function (...args) {
    const result = onConnectionsChange?.apply(this, args);
    refresh();
    return result;
  };
  const onRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    clearTimeout(pending);
    request?.abort();
    for (const {pane} of panes) pane.remove();
    api.removeEventListener("spark.caption_prompt", receiveObservation);
    api.removeEventListener("spark.caption_preview", receiveCaption);
    return onRemoved?.apply(this, args);
  };
  refresh();
  return studioWidget;
}

function connectCaptionStudio(node) {
  let inlineStudio;
  const fields = node.widgets.filter((widget) => promptFields.includes(widget.name));
  const defaults = new Map(fields.map((field) => [field, {
    type: field.type,
    hidden: field.hidden,
    computeSize: field.computeSize,
  }]));

  function update() {
    const linked = node.inputs?.some((input) => input.name === "caption_settings" && input.link != null);
    const stored = ["instruction", "preset_templates", "placeholder_values", "visibility_rules"];
    for (const field of fields) {
      const hide = linked || stored.includes(field.name);
      if (hide) {
        field.hidden = true;
        field.type = "hidden";
        field.computeSize = () => [0, -4];
      } else {
        Object.assign(field, defaults.get(field));
      }
      if (field.inputEl) field.inputEl.style.display = hide ? "none" : "";
    }
    if (!linked && !inlineStudio) inlineStudio = addStudio(node, false);
    if (inlineStudio) inlineStudio.hidden = linked;
    node.setDirtyCanvas(true, true);
  }

  const onConnectionsChange = node.onConnectionsChange;
  node.onConnectionsChange = function (...args) {
    const result = onConnectionsChange?.apply(this, args);
    queueMicrotask(update);
    return result;
  };
  queueMicrotask(update);
}

function addEffectivePrompt(node) {
  const text = document.createElement("textarea");
  text.setAttribute("aria-label", "Effective caption prompt");
  text.className = "spark-standalone-effective-prompt";
  text.readOnly = true;
  text.spellcheck = false;
  Object.assign(text.style, {
    width: "100%",
    height: "100%",
    padding: "9px",
    boxSizing: "border-box",
    background: "var(--comfy-input-bg, #252525)",
    color: "var(--input-text, #eee)",
    border: "1px solid var(--border-color, #555)",
    borderRadius: "5px",
    font: "13px/1.45 sans-serif",
    resize: "none",
  });
  const panel = document.createElement("section");
  Object.assign(panel.style, {display: "flex", flexDirection: "column", gap: "4px", height: "100%"});
  const status = document.createElement("span");
  status.style.fontSize = "12px";
  status.style.overflowWrap = "anywhere";
  text.style.flex = "1";
  text.style.minHeight = "0";
  panel.append(status, text);
  node.addDOMWidget("effective_caption_prompt", "custom", panel, {
    serialize: false,
    hideInPanel: true,
    getMinHeight: () => 145,
    selectOn: ["click", "focus"],
  });

  let showingPhoto = false;
  function update() {
    showingPhoto = false;
    const source = node.getInputNode(0);
    const result = source?.sparkCaptionPreview;
    status.textContent = result?.photoSpecific ? "Template preview · automatic fields resolve per photo" : "";
    text.value = result?.instruction ?? "";
    text.placeholder = result?.error
      ?? (source ? "Waiting for the caption prompt." : "Connect the Caption Template prompt output.");
  }
  const onSource = ({ detail }) => {
    if (node.getInputNode(0) === detail) update();
  };
  document.addEventListener(previewEvent, onSource);

  function matchesCaption(detail) {
    return app.graph.getNodeById(node.id) === node && captionUsesStudio(node.getInputNode(0), detail);
  }
  function onPhotoPrompt({detail}) {
    if (!matchesCaption(detail)) return;
    showingPhoto = true;
    status.textContent = (detail.stage || "Caption") + " prompt for " + detail.photo;
    text.value = detail.instruction;
    text.placeholder = "";
    text.scrollTop = 0;
  }
  function onCaptionReset({detail}) {
    if (detail.reset && matchesCaption(detail)) update();
  }
  api.addEventListener("spark.caption_prompt", onPhotoPrompt);
  api.addEventListener("spark.caption_preview", onCaptionReset);

  const onConnectionsChange = node.onConnectionsChange;
  node.onConnectionsChange = function (...args) {
    const result = onConnectionsChange?.apply(this, args);
    queueMicrotask(update);
    return result;
  };
  const onExecuted = node.onExecuted;
  node.onExecuted = function (output, ...args) {
    if (!showingPhoto) text.value = output.text?.[0] ?? "";
    return onExecuted?.call(this, output, ...args);
  };
  const onRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    document.removeEventListener(previewEvent, onSource);
    api.removeEventListener("spark.caption_prompt", onPhotoPrompt);
    api.removeEventListener("spark.caption_preview", onCaptionReset);
    return onRemoved?.apply(this, args);
  };
  queueMicrotask(update);
}

app.registerExtension({
  name: "Spark.FolderPhotoPrompts.EffectivePrompt",
  nodeCreated(node) {
    switch (node.comfyClass || node.type) {
      case "SparkCaptionTemplateEditor":
        addEditorHost(node, "template_source", templateFields, "Caption template editor");
        break;
      case "SparkCaptionWordingRules":
        addEditorHost(node, "visibility_rules", ["visibility_rules"], "Visible-only wording rules");
        break;
      case "SparkCaptionPlaceholderValues":
        addEditorHost(node, "placeholder_values", ["placeholder_values"], "Placeholders");
        break;
      case "SparkCaptionTemplateStudio":
        addStudio(node, true);
        break;
      case "SparkCaptionEffectivePrompt":
        addEffectivePrompt(node);
        break;
      case "SparkFolderPhotoPrompts":
        connectCaptionStudio(node);
        break;
    }
  },
});
