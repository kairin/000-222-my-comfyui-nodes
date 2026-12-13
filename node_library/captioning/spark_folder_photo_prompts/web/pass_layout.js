const captionWidgets = [
  "folder", "instruction", "include_subfolders", "overwrite_existing", "max_tokens",
  "caption_preset", "lora_type", "trigger_word", "start_from", "batch_size", "ideogram_json",
  "preset_templates", "placeholder_values", "auto_placeholders",
];

const refinementWidgets = [
  ["refine_caption", "BOOLEAN", true],
  ["refine_detail", "COMBO", "Detailed"],
  ["refine_wording", "COMBO", "Direct"],
  ["refine_max_tokens", "INT", 512],
];

const passModels = [
  ["refine_clip", "Refinement model"],
  ["observation_clip", "Auto placeholders model"],
];

export function addCaptionPassModels(graph) {
  if (!Array.isArray(graph?.nodes) || !Array.isArray(graph.links)) return false;
  const caption = graph.nodes.find((node) => node.type === "SparkFolderPhotoPrompts");
  const preview = graph.nodes.find((node) => node.type === "SparkCaptionCanvasPreview");
  const firstLinkId = caption?.inputs.find((input) => input.name === "clip")?.link;
  const firstLink = graph.links.find((link) => link[0] === firstLinkId);
  const firstModel = graph.nodes.find((node) => node.id === firstLink?.[1] && node.type === "CLIPLoader");
  if (!firstModel || !preview || passModels.some(([field]) => caption.inputs.some((input) => input.name === field && input.link != null))) {
    return false;
  }

  let nodeId = Math.max(graph.last_node_id ?? 0, ...graph.nodes.map((node) => node.id));
  let linkId = Math.max(graph.last_link_id ?? 0, ...graph.links.map((link) => link[0]));
  const x = firstModel.pos[0];
  const y = Math.min(...graph.nodes.map((node) => node.pos[1])) - 190;
  firstModel.pos = [x, y];
  firstModel.title = "First caption model";

  const values = Object.fromEntries(captionWidgets.map((name, index) => [name, caption.widgets_values?.[index]]));
  Object.assign(values, caption.widgets_values_named);
  const socket = (name, type, link = null) => ({name, localized_name: name, type, link});
  for (const [field, type, fallback] of refinementWidgets) {
    values[field] ??= fallback;
    if (!caption.inputs.some((input) => input.name === field)) {
      caption.inputs.push({...socket(field, type), widget: {name: field}});
    }
  }
  caption.widgets_values_named = values;
  caption.widgets_values = [...captionWidgets, ...refinementWidgets.map(([name]) => name)].map((name) => values[name]);
  caption.size[1] = Math.max(caption.size[1], 570);
  preview.size[0] = Math.max(preview.size[0], 645);

  for (const [index, [field, title]] of passModels.entries()) {
    const loader = structuredClone(firstModel);
    loader.id = ++nodeId;
    loader.title = title;
    loader.pos = [x + (index + 1) * (firstModel.size[0] + 45), y];
    loader.order = graph.nodes.length;
    const link = ++linkId;
    loader.outputs = [{name: "CLIP", localized_name: "CLIP", type: "CLIP", slot_index: 0, links: [link]}];
    graph.nodes.push(loader);
    let slot = caption.inputs.findIndex((input) => input.name === field);
    if (slot < 0) {
      slot = caption.inputs.length;
      caption.inputs.push(socket(field, "CLIP", link));
    } else {
      caption.inputs[slot].link = link;
    }
    graph.links.push([link, loader.id, 0, caption.id, slot, "CLIP"]);
  }

  graph.last_node_id = nodeId;
  graph.last_link_id = linkId;
  return true;
}

export function upgradeCaptionSelectors(graph) {
  if (!Array.isArray(graph?.nodes) || !Array.isArray(graph.links)) return false;
  const caption = graph.nodes.find((node) => node.type === "SparkFolderPhotoPrompts");
  if (!caption) return false;
  let updated = false;
  for (const input of caption.inputs) {
    if (!["clip", "refine_clip", "observation_clip"].includes(input.name)) continue;
    const link = graph.links.find((item) => item[0] === input.link);
    const loader = graph.nodes.find((node) => node.id === link?.[1]);
    if (loader?.type !== "CLIPLoader") continue;
    const outgoing = graph.links.filter((item) => item[1] === loader.id && item[2] === link[2]);
    if (outgoing.some((item) => item[3] !== caption.id)) continue;
    loader.type = "SparkCaptionVisionLoader";
    loader.properties = {...loader.properties, "Node name for S&R": loader.type};
    const output = loader.outputs[link[2]];
    output.name = "vision_model";
    output.localized_name = "vision_model";
    output.type = "SPARK_CAPTION_MODEL";
    for (const connection of outgoing) connection[5] = output.type;
    input.type = "CLIP,SPARK_CAPTION_MODEL";
    updated = true;
  }
  return updated;
}
