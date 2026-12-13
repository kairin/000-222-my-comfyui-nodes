import { app } from "../../scripts/app.js";

function readPointGroup(node) {
  const config = node.properties?.sparkSAMPointGroup;
  if (!config) return;
  const editor = node.graph?.getNodeById(config.editor);
  const get = (name) => editor?.widgets?.find((widget) => widget.name === name)?.value;
  const width = Number(get("width"));
  const height = Number(get("height"));
  if (!width || !height) return "[]";
  const raw = get(config.sign === "negative" ? "neg_coordinates" : "coordinates");
  let points;
  try {
    points = JSON.parse(raw ?? "[]");
  } catch {
    return "[]";
  }
  if (!Array.isArray(points)) return "[]";
  return JSON.stringify(points
    .filter((point) => Number.isFinite(point?.x) && Number.isFinite(point?.y))
    .map(({ x, y }) => ({ x: x / width, y: y / height })));
}

function connectPointWidget(node) {
  if (!node.properties?.sparkSAMPointGroup) return;
  const widget = node.widgets?.find((item) => item.name === "value");
  if (!widget || widget.sparkSAMPointGroupConnected) return;
  widget.sparkSAMPointGroupConnected = true;
  const serializeValue = widget.serializeValue;
  const beforeQueued = widget.beforeQueued;
  widget.serializeValue = function (...args) {
    return readPointGroup(node) ?? (serializeValue ? serializeValue.apply(widget, args) : widget.value);
  };
  widget.beforeQueued = function (...args) {
    const result = beforeQueued?.apply(widget, args);
    const points = readPointGroup(node);
    if (points !== undefined) widget.value = points;
    return result;
  };
}

app.registerExtension({
  name: "Spark.AnyPaintPointGroups",
  nodeCreated(node) {
    if (node.comfyClass !== "PrimitiveStringMultiline" && node.type !== "PrimitiveStringMultiline") return;
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const result = onConfigure?.apply(this, args);
      connectPointWidget(this);
      return result;
    };
    connectPointWidget(node);
  },
});
