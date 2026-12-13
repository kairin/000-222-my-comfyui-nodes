import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const uploadRoot = "spark-caption-local";
const photoExtension = /\.(jpe?g|png|webp|bmp|tiff?|avif|heic|heif)$/i;
const localFolderPath = /^spark-caption-local\/[a-f0-9]{32}$/;

function report(severity, summary, detail) {
  app.extensionManager.toast.add({ severity, summary, detail, life: 7000 });
}

function makeUploadFolder() {
  const random = crypto.getRandomValues(new Uint8Array(16));
  const id = Array.from(random, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return `${uploadRoot}/${id}`;
}

function relativePhotoPath(file) {
  const [root, ...parts] = file.webkitRelativePath.split("/");
  if (!root || !parts.length || parts.some((part) => !part || part === "." || part === ".." || /[\\\x00-\x1f]/.test(part))) {
    throw new Error(`Unsupported path for "${file.name}".`);
  }
  return parts;
}

export async function uploadPhoto(file, name, destination, signal) {
  const form = new FormData();
  form.set("image", file, name);
  form.set("type", "input");
  form.set("subfolder", destination);
  const response = await api.fetchApi("/upload/image", { method: "POST", body: form, signal });
  if (!response.ok) throw new Error(`Upload failed for "${name}" (HTTP ${response.status}).`);
  const saved = await response.json();
  if (saved.name !== name || saved.subfolder !== destination || saved.type !== "input") {
    throw new Error(`The Spark saved "${name}" with an unexpected path.`);
  }
}

async function uploadPhotos(files, node, folder, isCaption) {
  const photos = Array.from(files).filter((file) => photoExtension.test(file.name));
  if (!photos.length) {
    report("warn", "No photos found", "Choose a folder containing supported image files.");
    return;
  }
  const subfolder = makeUploadFolder();
  const uploads = photos.map((file) => {
    const parts = relativePhotoPath(file);
    const name = parts.pop();
    return { file, name, destination: [subfolder, ...parts].join("/") };
  });

  const dialog = document.createElement("dialog");
  dialog.className = "spark-local-upload";
  dialog.setAttribute("aria-label", "Upload local photo folder");
  Object.assign(dialog.style, {
    width: "min(490px, 90vw)",
    padding: "1.25rem",
    border: "1px solid var(--border-color, #555)",
    borderRadius: "8px",
    color: "var(--input-text, #eee)",
    background: "var(--comfy-menu-bg, #252525)",
  });
  dialog.innerHTML = `
    <h2 style="font-size:1.15rem;margin:0">Upload local photo folder</h2>
    <p aria-live="polite"></p>
    <progress style="width:100%"></progress>
    <button type="button" style="display:block;margin:1rem 0 0 auto;padding:.4rem .65rem;border:1px solid var(--border-color, #666);border-radius:5px">Cancel</button>
  `;
  const status = dialog.querySelector("p");
  const progress = dialog.querySelector("progress");
  const cancel = dialog.querySelector("button");
  const controller = new AbortController();
  let uploaded = 0;
  progress.max = photos.length;
  progress.value = 0;
  status.textContent = `Uploading 0 of ${photos.length} photos to the Spark…`;

  cancel.addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => {
    controller.abort();
    dialog.remove();
  }, { once: true });

  document.body.append(dialog);
  dialog.showModal();
  try {
    for (let start = 0; start < uploads.length; start += 3) {
      await Promise.all(uploads.slice(start, start + 3).map(async ({ file, name, destination }) => {
        await uploadPhoto(file, name, destination, controller.signal);
        uploaded += 1;
        progress.value = uploaded;
        status.textContent = `Uploading ${uploaded} of ${photos.length} photos to the Spark…`;
      }));
    }

    folder.value = subfolder;
    folder.callback?.(subfolder);
    node.setDirtyCanvas(true, true);
    app.graph.change();
    const nested = uploads.some(({ destination }) => destination !== subfolder);
    const includeNested = node.widgets.find((widget) => widget.name === "include_subfolders");
    const detail = nested && !includeNested?.value
      ? "Turn on Include subfolders to process the nested photos. Then queue the workflow."
      : isCaption ? "Queue the workflow, then use Download captions ZIP." : "Queue the workflow to upscale the photos.";
    report("success", `${uploaded} photos uploaded`, detail);
  } catch (error) {
    if (!controller.signal.aborted) {
      report("error", "Could not upload the local folder", error.message);
    }
  } finally {
    if (dialog.open) dialog.close();
  }
}

function chooseFolder(node, folder, isCaption) {
  const input = document.createElement("input");
  input.type = "file";
  input.webkitdirectory = true;
  input.multiple = true;
  input.hidden = true;
  input.dataset.sparkLocalFolder = "";
  input.addEventListener("cancel", () => input.remove(), { once: true });
  input.addEventListener("change", () => {
    const files = Array.from(input.files);
    input.remove();
    if (files.length) {
      uploadPhotos(files, node, folder, isCaption).catch((error) => {
        report("error", "Could not upload the local folder", error.message);
      });
    }
  }, { once: true });
  document.body.append(input);
  input.click();
}

async function downloadCaptions(folder) {
  const subfolder = folder.value.trim();
  if (!localFolderPath.test(subfolder)) {
    report("info", "Choose a local folder first", "Spark and NAS captions are already saved beside the photos.");
    return;
  }
  const query = new URLSearchParams({ filename: "captions.zip", type: "input", subfolder });
  const route = `/view?${query}`;
  try {
    const response = await api.fetchApi(route, { method: "HEAD", cache: "no-store" });
    if (response.status === 404) {
      report("info", "Caption ZIP is not ready", "Queue a captioning run for this folder first.");
      return;
    }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const link = document.createElement("a");
    link.href = api.apiURL(route);
    link.download = "captions.zip";
    document.body.append(link);
    link.click();
    link.remove();
  } catch (error) {
    report("error", "Could not download captions", error.message);
  }
}

app.registerExtension({
  name: "Spark.FolderPhotoPrompts.LocalFolder",
  nodeCreated(node) {
    const isCaption = node.comfyClass === "SparkFolderPhotoPrompts" || node.type === "SparkFolderPhotoPrompts";
    const isUpscale = node.comfyClass === "SparkFolderKandinskyUpscale" || node.type === "SparkFolderKandinskyUpscale";
    if (!isCaption && !isUpscale) return;
    const folder = node.widgets?.find((widget) => widget.name === "folder");
    if (!folder) return;
    node.addWidget("button", "Choose local folder…", null, () => chooseFolder(node, folder, isCaption), { serialize: false });
    if (isCaption) node.addWidget("button", "Download captions ZIP", null, () => downloadCaptions(folder), { serialize: false });
  },
});
