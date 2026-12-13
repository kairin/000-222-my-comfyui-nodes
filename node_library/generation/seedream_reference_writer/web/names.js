import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "seedream.reference-source-names",
  async beforeRegisterNodeDef(type, data) {
    if (data.name !== "SeedreamReferenceMap") return;
    const original = type.prototype.onConnectionsChange;
    type.prototype.onConnectionsChange = function(side, slot, connected, link, ...rest) {
      const result = original?.call(this, side, slot, connected, link, ...rest);
      const name = this.inputs?.[slot]?.name;
      if (side === 1 && connected && link && /^reference_image/.test(name)) {
        const source = this.graph?.getNodeById(link.origin_id);
        if (source && (!source.title || source.title === source.type || source.title === source.constructor.title)) {
          source.title = "Seedream source " + source.id + " · " + (source.title || source.type);
          this.graph.setDirtyCanvas(true, false);
        }
      }
      return result;
    };
  },
});
