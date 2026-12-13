import { app } from "../../scripts/app.js";
import { addCaptionPassModels, upgradeCaptionSelectors } from "./pass_layout.js";
import { addCaptionRunResults } from "./run_results.js";
import { addCaptionWordReviewNode } from "./caption_word_review.js";

const workflowId = "20110792-bf61-4b47-9fc7-5aa23c1a6843";

export function addCaptionTemplateEditor(graph) {
  if (!Array.isArray(graph?.nodes) || !Array.isArray(graph.links)) return;
  const settings = graph.nodes.find((node) => node.type === "SparkCaptionTemplateStudio");
  const type = "SparkCaptionTemplateEditor";
  if (!settings || graph.nodes.some((node) => node.type === type)) return;
  const fieldNames = ["instruction", "preset_templates"];
  if (settings.inputs.some((input) => fieldNames.includes(input.name) && input.link != null)) return;
  const values = Object.fromEntries(settings.inputs.filter((input) => input.widget)
    .map(({widget}, index) => [widget.name, settings.widgets_values?.[index]]));
  Object.assign(values, settings.widgets_values_named);
  const editorValues = {instruction: values.instruction ?? "", preset_templates: values.preset_templates ?? "{}"};
  const tokenType = "SPARK_CAPTION_TEMPLATES";
  const id = Math.max(graph.last_node_id ?? 0, ...graph.nodes.map((node) => node.id)) + 1;
  const link = Math.max(graph.last_link_id ?? 0, ...graph.links.map((row) => row[0])) + 1;
  const slot = settings.inputs.length;
  const width = 555;
  const x = Math.min(...graph.nodes.map((node) => node.pos[0])) - width - 65;
  if (!settings.title || settings.title === "Caption Template") settings.title = "Caption Settings";
  settings.inputs.push({name: "template_source", localized_name: "template_source", type: tokenType, shape: 7, link});
  graph.nodes.push({
    id, type, title: "Caption Template", pos: [x, settings.pos[1]], size: [width, 450],
    flags: {}, mode: 0, order: graph.nodes.length, properties: {"Node name for S&R": type},
    inputs: fieldNames.map((name) => ({name, localized_name: name, type: "STRING", widget: {name}, link: null})),
    outputs: [{name: "templates", localized_name: "templates", type: tokenType, slot_index: 0, links: [link]}],
    widgets_values: Object.values(editorValues),
    widgets_values_named: editorValues,
  });
  graph.links.push([link, id, 0, settings.id, slot, tokenType]);
  graph.last_node_id = id;
  graph.last_link_id = link;
}

export function addCaptionControlEditors(graph) {
  if (!Array.isArray(graph?.nodes) || !Array.isArray(graph.links)) return;
  const settings = graph.nodes.find((node) => node.type === "SparkCaptionTemplateStudio");
  if (!settings) return;
  const template = graph.nodes.find((node) => node.type === "SparkCaptionTemplateEditor");
  const width = template?.size[0] ?? 555;
  const x = template?.pos[0] ?? Math.min(...graph.nodes.map((node) => node.pos[0])) - width - 65;
  const definitions = [
    ["visibility_rules", "SparkCaptionWordingRules", "Visible-only wording rules", "rules", ""],
    ["placeholder_values", "SparkCaptionPlaceholderValues", "Placeholders", "values", "{}"],
  ];
  for (const [field, type, title, output, fallback] of definitions) {
    const slot = settings.inputs.findIndex((input) => input.name === field);
    if (slot < 0 || settings.inputs[slot].link != null) continue;
    const id = Math.max(graph.last_node_id ?? 0, ...graph.nodes.map((node) => node.id)) + 1;
    const link = Math.max(graph.last_link_id ?? 0, ...graph.links.map((edge) => edge[0])) + 1;
    const occupied = graph.nodes.filter((node) => node.pos[0] < x + width && node.pos[0] + node.size[0] > x);
    const y = Math.max(settings.pos[1] - 70, ...occupied.map((node) => node.pos[1] + node.size[1])) + 70;
    const widgetIndex = settings.inputs.filter((input) => input.widget).findIndex((input) => input.widget.name === field);
    const value = settings.widgets_values_named?.[field] ?? settings.widgets_values?.[widgetIndex] ?? fallback;
    settings.inputs[slot].link = link;
    graph.nodes.push({
      id, type, title, pos: [x, y], size: [width, 365], flags: {}, mode: 0, order: graph.nodes.length,
      properties: {"Node name for S&R": type},
      inputs: [{name: field, localized_name: field, type: "STRING", widget: {name: field}, link: null}],
      outputs: [{name: output, localized_name: output, type: "STRING", slot_index: 0, links: [link]}],
      widgets_values_named: {[field]: value}, widgets_values: [value],
    });
    graph.links.push([link, id, 0, settings.id, slot, "STRING"]);
    graph.last_node_id = id;
    graph.last_link_id = link;
  }
}

function migrateCaptionLayout(graph) {
  if (!Array.isArray(graph?.nodes) || !Array.isArray(graph.links)) return;
  const caption = graph.nodes.find((node) => node.type === "SparkFolderPhotoPrompts");
  const preview = graph.nodes.find((node) => node.type === "SparkCaptionCanvasPreview");
  const isCachedCopy = !graph.id && graph.nodes.length === 3 && caption?.title === "Folder Photos to Prompts"
    && preview?.title === "Dataset preview" && graph.nodes.some((node) => node.title === "Local vision model");
  if (graph.id !== workflowId && !isCachedCopy) return;
  if (!caption || !preview || graph.nodes.some((node) => node.type === "SparkCaptionTemplateStudio")) return;

  let nodeId = Math.max(graph.last_node_id ?? 0, ...graph.nodes.map((node) => node.id));
  let linkId = Math.max(graph.last_link_id ?? 0, ...graph.links.map((link) => link[0]));
  const settingSocket = caption.inputs.find((input) => input.name === "caption_settings");
  if (settingSocket?.link != null) return;
  const widgetNames = [
    "folder", "instruction", "include_subfolders", "overwrite_existing", "max_tokens",
    "caption_preset", "lora_type", "trigger_word", "start_from", "batch_size", "ideogram_json",
    "preset_templates", "placeholder_values", "auto_placeholders",
  ];
  const legacy = Object.fromEntries((caption.widgets_values ?? []).map((value, index) => [widgetNames[index], value]));
  Object.assign(legacy, caption.widgets_values_named);

  const fields = [
    ["instruction", "STRING", ""], ["caption_preset", "COMBO", "Custom"],
    ["lora_type", "COMBO", "None"], ["trigger_word", "STRING", ""],
    ["ideogram_json", "BOOLEAN", false], ["preset_templates", "STRING", "{}"],
    ["placeholder_values", "STRING", "{}"], ["auto_placeholders", "BOOLEAN", false],
  ];
  const socket = (name, type, link = null) => ({name, localized_name: name, type, link});
  const output = (name, type, index, link) => ({name, localized_name: name, type, slot_index: index, links: [link]});
  function newNode(type, title, position, size) {
    return {
      id: ++nodeId, type, title, pos: position, size, flags: {}, mode: 0,
      order: graph.nodes.length, properties: {"Node name for S&R": type},
    };
  }
  const settingsLink = ++linkId;
  const promptLink = ++linkId;
  const studio = newNode("SparkCaptionTemplateStudio", "Caption Template", [20, 222], [535, 594]);
  studio.inputs = fields.map(([name, type]) => ({...socket(name, type), widget: {name}}));
  studio.widgets_values_named = Object.fromEntries(fields.map(([name, , fallback]) => [name, legacy[name] ?? fallback]));
  studio.widgets_values = Object.values(studio.widgets_values_named);
  studio.outputs = [
    output("prompt", "STRING", 0, promptLink),
    output("caption_settings", "SPARK_CAPTION_SETTINGS", 1, settingsLink),
  ];
  graph.nodes.push(studio);

  const effective = newNode("SparkCaptionEffectivePrompt", "Effective Caption Prompt", [630, 510], [435, 325]);
  effective.inputs = [socket("prompt", "STRING", promptLink)];
  effective.outputs = [];
  graph.nodes.push(effective);

  if (settingSocket) settingSocket.link = settingsLink;
  else caption.inputs.push(socket("caption_settings", "SPARK_CAPTION_SETTINGS", settingsLink));
  const settingsSlot = caption.inputs.findIndex((input) => input.name === "caption_settings");
  graph.links.push([settingsLink, studio.id, 1, caption.id, settingsSlot, "SPARK_CAPTION_SETTINGS"]);
  graph.links.push([promptLink, studio.id, 0, effective.id, 0, "STRING"]);
  caption.pos = [630, 56];
  caption.size = [435, 370];
  preview.pos = [1132, 56];
  graph.last_node_id = nodeId;
  graph.last_link_id = linkId;
}

app.registerExtension({
  name: "Spark.UpgradeCaptionLayout",
  beforeConfigureGraph(graph) {
    migrateCaptionLayout(graph);
    const cachedSplit = !graph?.id && graph?.nodes?.some((node) => node.type === "SparkCaptionTemplateStudio")
      && graph.nodes.some((node) => node.type === "SparkCaptionEffectivePrompt")
      && graph.nodes.some((node) => ["Local vision model", "First caption model"].includes(node.title));
    if (graph?.id === workflowId || cachedSplit) {
      addCaptionPassModels(graph);
      upgradeCaptionSelectors(graph);
      addCaptionRunResults(graph);
      addCaptionTemplateEditor(graph);
      addCaptionControlEditors(graph);
      addCaptionWordReviewNode(graph);
    }
  },
});
