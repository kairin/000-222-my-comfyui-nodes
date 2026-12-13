import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const nasRoot = localStorage.getItem("comfy.nasRoot") || "NAS";
const inputRoot = localStorage.getItem("comfy.inputRoot") || "input";

function openFolderPicker(initialPath, onSelect) {
  const dialog = document.createElement("dialog");
  dialog.className = "spark-photo-folder-picker";
  dialog.setAttribute("aria-label", "Choose a photo folder");
  Object.assign(dialog.style, {
    width: "min(640px, 90vw)",
    padding: "1.25rem",
    border: "1px solid var(--border-color, #555)",
    borderRadius: "8px",
    color: "var(--input-text, #eee)",
    background: "var(--comfy-menu-bg, #252525)",
  });
  dialog.innerHTML = `
    <style>
      .spark-photo-folder-picker button {
        padding: .4rem .65rem;
        border: 1px solid var(--border-color, #666);
        border-radius: 5px;
        background: var(--comfy-input-bg, #383838);
        color: inherit;
        cursor: pointer;
      }
      .spark-photo-folder-picker button:disabled { opacity: .5; cursor: default; }
      .spark-photo-folder-picker button:enabled:hover,
      .spark-photo-folder-picker button:focus-visible {
        outline: 1px solid var(--input-text, #eee);
        outline-offset: -2px;
      }
    </style>
    <h2 style="font-size:1.15rem;margin:0 0 1rem">Choose a photo folder</h2>
    <div style="display:flex;gap:.5rem;flex-wrap:wrap">
      <button type="button" data-action="up">Up</button>
      <button type="button" data-action="nas">NAS</button>
      <button type="button" data-action="input">ComfyUI input</button>
      <button type="button" data-action="uploads">Past uploads</button>
    </div>
    <p data-current aria-live="polite" style="overflow-wrap:anywhere"></p>
    <div data-folders style="display:grid;gap:.25rem;max-height:42vh;overflow:auto"></div>
    <div style="display:flex;justify-content:flex-end;gap:.5rem;margin-top:1rem">
      <button type="button" data-action="cancel">Cancel</button>
      <button type="button" data-action="select">Select this folder</button>
    </div>
  `;

  const up = dialog.querySelector('[data-action="up"]');
  const select = dialog.querySelector('[data-action="select"]');
  const currentLabel = dialog.querySelector("[data-current]");
  const folders = dialog.querySelector("[data-folders]");
  let currentPath;
  let parentPath;
  let request;

  async function browse(path) {
    request?.abort();
    request = new AbortController();
    const { signal } = request;
    currentPath = undefined;
    select.disabled = true;
    up.disabled = true;
    currentLabel.textContent = "Loading folders…";
    folders.replaceChildren();

    try {
      const response = await fetch("/api/lm/browse-directory", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
        signal,
      });
      if (response.status === 404) {
        throw new Error("LoRA Manager’s folder browser is unavailable.");
      }
      const result = await response.json();
      if (signal.aborted) return;
      if (!response.ok || !result.success) {
        throw new Error(result.error || "Unable to open this folder.");
      }
      currentPath = result.current_path;
      parentPath = result.parent_path;
      currentLabel.textContent = currentPath;
      up.disabled = !parentPath || currentPath === parentPath;
      select.disabled = !currentPath;

      const subfolders = result.directories.filter((entry) => !entry.is_parent);
      for (const entry of subfolders) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = entry.name;
        button.style.textAlign = "left";
        button.addEventListener("click", () => browse(entry.path));
        folders.append(button);
      }
      if (!subfolders.length) folders.textContent = "No subfolders";
    } catch (error) {
      if (signal.aborted) return;
      currentLabel.textContent = error.message;
    }
  }

  async function pastUploads() {
    request?.abort();
    request = new AbortController();
    const {signal} = request;
    currentPath = undefined;
    select.disabled = up.disabled = true;
    currentLabel.textContent = "Loading past uploads…";
    folders.replaceChildren();
    try {
      const response = await api.fetchApi("/spark/caption-uploads", {signal, cache: "no-store"});
      const result = await response.json();
      if (signal.aborted) return;
      if (!response.ok) throw new Error(result.error || "Could not load uploaded folders.");
      currentLabel.textContent = result.folders.length ? "Past uploads on the Spark" : "No past uploads.";
      for (const folder of result.folders) {
        const row = document.createElement("div");
        row.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:.35rem";
        const open = document.createElement("button");
        open.type = "button";
        open.style.cssText = "text-align:left;overflow-wrap:anywhere";
        const identifier = folder.sample || folder.id.slice(0, 12);
        open.textContent = identifier + " · " + folder.photos + (folder.photos === 1 ? " photo" : " photos")
          + " · " + new Date(folder.modified * 1000).toLocaleDateString();
        open.title = folder.path;
        open.addEventListener("click", () => browse(folder.path));
        const use = document.createElement("button");
        use.type = "button";
        use.textContent = "Use folder";
        use.addEventListener("click", () => {
          onSelect(folder.path);
          dialog.close();
        });
        const remove = document.createElement("button");
        remove.type = "button";
        remove.textContent = "Delete";
        remove.addEventListener("click", async () => {
          if (!window.confirm("Permanently delete uploaded folder " + folder.id
              + " and all its files, including " + folder.photos + " photos and any saved captions?")) return;
          remove.disabled = use.disabled = open.disabled = true;
          try {
            const result = await api.fetchApi("/spark/caption-uploads/" + encodeURIComponent(folder.id), {method: "DELETE"});
            const data = await result.json();
            if (!result.ok) throw new Error(data.error || "Could not delete the uploaded folder.");
            if (dialog.open) await pastUploads();
          } catch (error) {
            currentLabel.textContent = error.message;
            remove.disabled = use.disabled = open.disabled = false;
          }
        });
        row.append(open, use, remove);
        folders.append(row);
      }
    } catch (error) {
      if (!signal.aborted) currentLabel.textContent = error.message;
    }
  }

  up.addEventListener("click", () => browse(parentPath));
  dialog.querySelector('[data-action="nas"]').addEventListener("click", () => browse(nasRoot));
  dialog.querySelector('[data-action="input"]').addEventListener("click", () => browse(inputRoot));
  dialog.querySelector('[data-action="uploads"]').addEventListener("click", pastUploads);
  dialog.querySelector('[data-action="cancel"]').addEventListener("click", () => dialog.close());
  select.addEventListener("click", () => {
    if (!currentPath) return;
    onSelect(currentPath);
    dialog.close();
  });
  dialog.addEventListener("close", () => {
    request?.abort();
    dialog.remove();
  }, { once: true });

  document.body.append(dialog);
  dialog.showModal();

  const entered = initialPath?.trim();
  const start = entered;
  browse(start ? (start.startsWith("/") ? start : `${inputRoot}/${start}`) : nasRoot);
}

app.registerExtension({
  name: "Spark.FolderPhotoPrompts.Browse",
  nodeCreated(node) {
    const types = ["SparkFolderPhotoPrompts", "SparkFolderKandinskyUpscale", "SparkFolderThemeOrganizer"];
    if (!types.includes(node.comfyClass) && !types.includes(node.type)) return;
    const folder = node.widgets?.find((widget) => widget.name === "folder");
    if (!folder) return;

    node.addWidget("button", "Browse folders…", null, () => {
      openFolderPicker(folder.value, (path) => {
        folder.value = path;
        folder.callback?.(path);
        node.setDirtyCanvas(true, true);
        app.graph.change();
      });

    }, { serialize: false });

    const output = node.widgets?.find((widget) => widget.name === "output_folder");
    if (output) node.addWidget("button", "Browse output folder…", null, () => {
      const path = output.value.trim();
      const root = localStorage.getItem("comfy.outputRoot") || "output";
      openFolderPicker(path.startsWith("/") ? path : path ? root + "/" + path : root, (selected) => {
        output.value = selected;
        output.callback?.(selected);
        node.setDirtyCanvas(true, true);
        app.graph.change();
      });
    }, { serialize: false });
  },
});
