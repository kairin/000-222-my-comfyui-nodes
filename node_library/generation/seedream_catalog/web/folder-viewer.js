import {api} from "../../scripts/api.js";
import {paintCrop} from "./reference-crop.js";

export function openFolderViewer(folder, files, index, crops, editReference) {
  const dialog = document.createElement("dialog");
  dialog.className = "seedream-folder-viewer";
  dialog.setAttribute("aria-label", "Folder image viewer");
  dialog.innerHTML = `<style>
    .seedream-folder-viewer{width:min(1100px,94vw);height:min(850px,90vh);padding:14px;background:#202326;color:#eee;border:1px solid #777;border-radius:8px}
    .seedream-folder-viewer section{display:grid;height:100%;grid-template-rows:auto minmax(0,1fr) auto;gap:10px}
    .seedream-folder-viewer header,.seedream-folder-viewer footer{display:flex;align-items:center;justify-content:space-between;gap:12px}
    .seedream-folder-viewer strong{overflow-wrap:anywhere}
    .seedream-folder-viewer main{display:flex;align-items:center;justify-content:center;gap:12px;min-height:0;background:#161819}
    .seedream-folder-viewer canvas{flex:1;min-width:0;width:0;height:100%;object-fit:contain}
    .seedream-folder-viewer figure{width:min(16vw,140px);margin:0 8px 0 0}
    .seedream-folder-viewer figure img{width:100%;max-height:16vh;object-fit:contain}
    .seedream-folder-viewer figcaption{text-align:center;color:#ccc}
    .seedream-folder-viewer button{background:#383c40;color:white;padding:6px 12px;border:1px solid #777;border-radius:4px}
  </style><section><header><strong></strong><div><button type="button" data-edit>Crop reference</button> <button type="button">Close</button></div></header>
  <main><canvas></canvas><figure hidden><img alt="Uncropped original"><figcaption>Original</figcaption></figure></main>
  <footer><button type="button">Previous</button><span role="status"></span><button type="button">Next</button></footer></section>`;
  const [edit, close, previous, next] = dialog.querySelectorAll("button");
  const canvas = dialog.querySelector("canvas"), original = dialog.querySelector("figure");
  const status = dialog.querySelector('[role="status"]');
  let version = 0;
  async function show() {
    const current = ++version;
    const name = files[index], crop = crops.get(name);
    const position = (index + 1) + " of " + files.length;
    dialog.querySelector("strong").textContent = name;
    edit.textContent = crop ? "Edit crop" : "Crop reference";
    edit.disabled = true;
    status.textContent = position + " · Loading…";
    original.hidden = true;
    canvas.width = canvas.height = 0;
    const image = new Image();
    image.src = api.apiURL("/seedream-catalog/crop-preview?" + new URLSearchParams({folder,name}));
    try {
      await image.decode();
      if (current !== version || !dialog.open) return;
      edit.disabled = false;
      paintCrop(canvas, image, crop, 1200);
      canvas.setAttribute("aria-label", (crop ? "Applied crop of " : "Preview of ") + name);
      if (crop) {
        original.querySelector("img").src = image.src;
        original.hidden = false;
      }
      status.textContent = position + (crop ? " · Cropped" : "");
    } catch {
      if (current === version && dialog.open) status.textContent = position + " · Could not load image";
    }
  }
  function move(offset) {
    index = (index + files.length + offset) % files.length;
    show();
  }
  edit.hidden = !editReference;
  edit.onclick = () => editReference(files[index], show);
  previous.disabled = next.disabled = files.length < 2;
  previous.onclick = () => move(-1);
  next.onclick = () => move(1);
  close.onclick = () => dialog.close();
  dialog.onkeydown = event => {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();event.stopPropagation();
      if(files.length > 1) move(event.key === "ArrowLeft" ? -1 : 1);
    }
  };
  dialog.onclose = () => dialog.remove();
  document.body.append(dialog);
  dialog.showModal();
  show();
}
