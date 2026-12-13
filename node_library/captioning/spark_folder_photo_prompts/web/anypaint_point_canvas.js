import { app } from "../../scripts/app.js";

function fitEditor(node) {
  const editor = node.editor;
  if (!node.properties?.sparkBoundSAMCanvas || !editor?.handleImageLoad || editor.sparkBoundSAMCanvas) return;

  const handleImageLoad = editor.handleImageLoad;
  editor.handleImageLoad = function (original, preview) {
    const fit = original.width > 4096 || original.height > 4096 ||
      original.width < 8 || original.height < 8;
    if (!fit) return handleImageLoad(original, preview);

    const ratio = Math.min(1, 1024 / Math.max(original.width, original.height));
    const logical = {
      width: Math.max(8, Math.round(original.width * ratio)),
      height: Math.max(8, Math.round(original.height * ratio)),
    };
    return handleImageLoad(logical, preview ?? original);
  };
  editor.sparkBoundSAMCanvas = true;
}

app.registerExtension({
  name: "Spark.AnyPaintPointCanvas",
  nodeCreated(node) {
    if (node.comfyClass !== "PointsEditor" && node.type !== "PointsEditor") return;
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const result = onConfigure?.apply(this, args);
      fitEditor(this);
      return result;
    };
    fitEditor(node);
  },
});
