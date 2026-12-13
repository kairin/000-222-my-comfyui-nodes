import {catalogScenes} from "./catalog-scenes.js";
import {refreshRoles} from "./thumbnail-roles.js";
import {openFolderViewer} from "./folder-viewer.js";
import {editCrop, paintCrop} from "./reference-crop.js";
import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";

const url = (action, folder, name = "") => "/seedream-catalog/" + action + "?" + new URLSearchParams({folder, name});
async function read(action, folder) {
  const response = await api.fetchApi(url(action, folder));
  const data = await response.json();
  if (!response.ok) throw Error(data.error || response.statusText);
  return data;
}

function openCatalog(node, chooseOnOpen = false) {
  const staged = node.type==="SeedreamConfirmedCatalog" || node.comfyClass==="SeedreamConfirmedCatalog";
  const cropped = staged || node.comfyClass === "SeedreamCroppedCatalog" || node.type === "SeedreamCroppedCatalog";
  const trackCapacity = staged && node.properties?.seedreamTrackCapacity;
  const limit = Number.isInteger(trackCapacity) && trackCapacity >= 1 && trackCapacity <= 10 ? trackCapacity : 10;
  const widget = name => node.widgets.find(w => w.name === name);
  const dialog = document.createElement("dialog");
  dialog.style.cssText = "width:min(1020px,94vw);height:min(840px,90vh);padding:18px;background:#232629;color:#eee;border:1px solid #777;border-radius:8px";
  dialog.innerHTML = `<style>
    .sdcat{height:100%;display:grid;grid-template-rows:auto auto auto auto auto 1fr auto;gap:10px}
    .sdcat header,.sdcat footer,.sdcat nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
    .sdcat button,.sdcat select,.sdcat input[type=text]{background:#373b40;color:#fff;padding:6px 10px;border:1px solid #666;border-radius:4px}
    .sdcat input[type=text]{flex:1;min-width:220px}.sdcat main{overflow:auto;display:grid;align-content:start;grid-template-columns:repeat(auto-fill,minmax(145px,1fr));gap:10px}
    .sdcat label{display:grid;grid-template-columns:auto 1fr;gap:4px;align-content:start;overflow-wrap:anywhere;padding:5px;background:#303438;cursor:pointer}
    .sdcat article{display:grid;align-content:start;gap:4px}.sdcat article input[type=text]{min-width:0;width:100%}.sdcat img{width:100%;height:105px;object-fit:contain;grid-column:1/-1}.sdcat footer{justify-content:flex-end}
  </style><section class="sdcat"><header><strong>Seedream image catalog</strong></header>
  <nav><select aria-label="Location"></select><select aria-label="Subfolders"></select><button data-up>Up</button><button data-local>Choose folder on this computer or NAS…</button></nav>
  <nav><input type="text" aria-label="MSI folder path" placeholder="Folder path on Local"><button data-scan>Scan folder</button></nav>
  <nav><span>Use each queued photo for</span><input type="text" data-source aria-label="Role of each queued photo" list="sd-roles" placeholder="Base photograph and composition"><datalist id="sd-roles"></datalist></nav>
  <nav><button data-all>Select all</button><button data-none>Clear</button><span role="status"></span></nav><main></main>
  <footer><button data-close>Cancel</button><button data-apply>Use selection</button></footer></section>`;
  const el = s => dialog.querySelector(s);
  const path = el("input[aria-label='MSI folder path']"), [roots, children] = dialog.querySelectorAll("select");
  const status = el("[role=status]"), grid = el("main"), apply = el("[data-apply]");
  const scenePanel=staged && node.getOutputNodes(0)?.some(n=>n.type==="SeedreamStudiesPhotos") ? catalogScenes(grid) : null;
  let files = [], selected = new Set(), scanned = "", serial = 0;
  const source = el("[data-source]");
  let mode, crops = new Map();
  if(cropped){
    mode=document.createElement("select");mode.setAttribute("aria-label","Generation mode");
    mode.add(new Option("One photo using all selected references","combined"));
    mode.add(new Option("One photo per unassigned source, using shared roles","per_photo"));
    source.parentElement.firstElementChild.textContent="Generate";
    source.replaceWith(mode);el("[data-all]").textContent="Select first "+limit;
    mode.onchange=()=>count();
  }
  if(staged){mode.parentElement.hidden=true;mode.parentElement.style.display="none";apply.textContent="Use selected images";}
  const presets = ["Pose and body position", "Face and head features", "Hair", "Clothing and accessories", "Lighting and color", "Background and setting", "Composition and framing", "Visual style"];
  presets.forEach(role => el("datalist").append(new Option(role,role)));
  let roles = new Map();
  let saved = {};
  try { saved = JSON.parse(widget("selection").value || "{}"); } catch {}
  function count() {
    if(cropped){
      scenePanel?.render(selected);
      const noSource=!staged && mode.value==="per_photo" && ![...selected].some(n=>!roles.has(n));
      status.textContent=selected.size+"/"+limit+" reference photos · "+files.length+" in folder"+(trackCapacity ? " · Photos are assigned in selection order." : "")+(noSource && selected.size ? " · Leave a source photo without a shared role." : "");
      apply.disabled=!selected.size || selected.size>limit || noSource || path.value!==scanned;
      for(const [i,b] of [...grid.querySelectorAll("input[type=checkbox]")].entries()){
        b.checked=selected.has(files[i]);b.disabled=!b.checked && selected.size>=limit;
      }
      return;
    }
    status.textContent = selected.size + " of " + files.length + " selected";
    status.textContent += " for generation · " + roles.size + "/9 shared references";
    if(roles.size > 9) status.textContent += " · Remove a reference to continue.";
    apply.disabled = !selected.size || path.value !== scanned || roles.size > 9;
  }
  function invalidate() {
    scenePanel?.reset({});++serial; scanned = ""; files = []; selected.clear(); grid.replaceChildren(); apply.disabled = true;
    children.replaceChildren(new Option("Subfolders…", "")); status.textContent = "Scan this folder to view its images.";
  }
  async function browse(value, scan) {
    invalidate(); path.value = value;
    const seq = serial;
    try {
      status.textContent = scan ? "Finding images in all subfolders…" : "Loading folders…";
      const [dirs, names] = await Promise.all([read("folders",value), scan ? read("images",value) : []]);
      if (seq !== serial) return;
      for (const dir of dirs) children.add(new Option(dir, dir));
      if (!scan) {status.textContent = "Choose a subfolder or scan this folder.";return;}
      scanned = value; files = names;
      const present = new Set(names);
      roles = new Map(Object.entries(saved.folder === value ? saved.roles || {} : {}).filter(([name])=>present.has(name)));
      source.value = saved.folder === value ? saved.sourceRole || "" : "";
      selected = new Set(trackCapacity ? (saved.folder === value ? (saved.files || []).filter(x=>present.has(x)) : []) : (saved.folder === value ? files.filter(x=>newSetSaved.has(x)) : files));
      if(cropped){
        mode.value=saved.folder===value ? saved.mode || "combined" : "combined";
        selected=new Set([...selected].slice(0,limit));
        crops=new Map(Object.entries(saved.folder===value ? saved.crops || {} : {}));
      }
      scenePanel?.reset(saved.folder===value?saved:{});
      const fragment = document.createDocumentFragment();
      const cropEditors = new Map();
      for (const [index,name] of files.entries()) {
        const card = document.createElement("label"), img = new Image(), box = document.createElement("input");
        img.loading = "lazy"; img.alt = ""; img.src = api.apiURL(url("thumbnail", value, name));
        box.type = "checkbox"; box.checked = selected.has(name);
        box.onchange = () => {if (box.checked) selected.add(name); else selected.delete(name);count();};
        box.setAttribute("aria-label","Generate from " + name);
        const view=document.createElement("button");
        view.type="button";view.setAttribute("aria-label","View "+name);
        view.style.cssText="width:100%;padding:0;border:0;line-height:0;cursor:zoom-in";
        view.onclick=()=>openFolderViewer(value,files,index,crops,cropped ? (file,refresh)=>cropEditors.get(file)(refresh) : null);
        view.append(img);
        card.append(box,document.createTextNode(name));
        const tile = document.createElement("article"), role = document.createElement("input");
        role.type = "text"; role.setAttribute("list","sd-roles");role.value = roles.get(name) || "";
        role.placeholder = "Shared reference role…";
        role.setAttribute("aria-label","Shared reference role for " + name);
        role.title = "Optional. Choose or type features to take from this image for every queued photo.";
        role.oninput = () => {const text=role.value.trim();if(text) roles.set(name,text);else roles.delete(name);count();};
        tile.append(view,card);if(!staged)tile.append(role);
        if(cropped){
          box.setAttribute("aria-label","Use reference "+name);role.placeholder="Reference role…";
          role.title="Features to use from this selected reference";
          const crop=document.createElement("button");
          const preview=document.createElement("canvas");
          preview.setAttribute("aria-label","Applied crop of "+name);
          preview.style.cssText="width:100%;height:105px;object-fit:contain;grid-column:1/-1";
          const updatePreview=()=>{
            const rect=crops.get(name);
            if(rect && img.complete && img.naturalWidth){
              paintCrop(preview,img,rect,300);
              img.style.display="none";view.prepend(preview);
            }else{
              preview.remove();img.style.display="";
            }
          };
          img.addEventListener("load",updatePreview);
          const label=()=>{
            crop.textContent=crops.has(name)?"Edit crop":"Crop reference";
            const src=api.apiURL(url(crops.has(name)?"crop-preview":"thumbnail",value,name));
            if(img.getAttribute("src")!==src)img.src=src;
            updatePreview();
          };
          label();const openEditor=(afterApply)=>editCrop(value,name,crops.get(name),(rect,replaced)=>{
            if(replaced) selected.delete(replaced);
            selected.add(name);
            if(rect) crops.set(name,rect); else crops.delete(name);
            label();count();afterApply?.();
          }, !selected.has(name) && selected.size>=limit ? [...selected] : []);
          cropEditors.set(name,openEditor);crop.onclick=()=>openEditor();tile.append(crop);
        }
        fragment.append(tile);
      }
      grid.append(fragment); count();
    } catch(e) {if(seq === serial) status.textContent = e.message;}
  }
  const newSetSaved = new Set(saved.files || []);
  roots.onchange = () => browse(roots.value,false);
  children.onchange = () => {if(children.value) browse(path.value.replace(/\/$/,"") + "/" + children.value,false);};
  el("[data-up]").onclick = () => {const parent = path.value.split("/").slice(0,-1).join("/"); if([...roots.options].some(o=>parent === o.value || parent.startsWith(o.value+"/"))) browse(parent,false);};
  path.oninput = invalidate;
  el("[data-scan]").onclick = () => browse(path.value.trim(),true);
  for(const [selector,on] of [["[data-all]",true],["[data-none]",false]]) el(selector).onclick = () => {
    selected = new Set(on ? (cropped ? files.slice(0,limit) : files) : []);grid.querySelectorAll("input[type=checkbox]").forEach(b=>b.checked=on);count();
  };
  let choosing = false;
  function chooseSystemFolder() {
    if (choosing) return;
    choosing = true;
    const picker = document.createElement("input"); picker.type="file";picker.webkitdirectory=true;picker.multiple=true;
    picker.hidden = true;
    dialog.append(picker);
    picker.oncancel = () => {choosing=false;picker.remove();};
    picker.onchange = async () => {
      const items = [...picker.files].filter(f=>/\.(png|jpe?g|webp|avif|gif|bmp|tiff?|ico|ppm|pgm|pbm|jfif)$/i.test(f.name));
      choosing=false;picker.remove();
      if (!items.length) {status.textContent="No supported image files in this folder.";return;}
      invalidate();
      const seq=serial, controller=new AbortController();
      const cancelUpload=()=>controller.abort();
      dialog.addEventListener("close",cancelUpload,{once:true});
      const button=el("[data-local]");
      button.disabled=true;
      try {
        const body=new FormData();
        for(const file of items){
          const relative=file.webkitRelativePath.split("/").slice(1).join("/");
          body.append(encodeURIComponent(relative),file,file.name);
        }
        status.textContent="Replacing earlier uploads with "+items.length+" images…";
        const response=await api.fetchApi("/seedream-catalog/import",{method:"POST",body,headers:{"X-Catalog-File-Count":String(items.length)},signal:controller.signal});
        if(!response.ok){
          const error=await response.json().catch(()=>({}));
          throw Error(error.error || "Upload failed (HTTP "+response.status+").");
        }
        const batch=await response.json();
        const names=batch.files.sort((a,b)=>a.localeCompare(b,undefined,{numeric:true}));
        saved={folder:batch.folder,files:cropped ? names.slice(0,limit) : names,roles:{},crops:{},mode:"combined"};
        newSetSaved.clear();saved.files.forEach(name=>newSetSaved.add(name));
        widget("folder").value=batch.folder;
        widget("selection").value=staged ? "" : JSON.stringify(saved);
        if(staged)refreshRoles(node);
        app.graph.change();node.setDirtyCanvas(true,true);
        if(dialog.open && serial===seq) await browse(batch.folder,true);
      }catch(e){if(dialog.open)status.textContent=e.message;}
      finally{button.disabled=false;dialog.removeEventListener("close",cancelUpload);}
    };
    try { picker.click(); } catch (error) { picker.oncancel();status.textContent=error.message; }
  }
  el("[data-local]").onclick = chooseSystemFolder;
  el("[data-close]").onclick = () => dialog.close();
  apply.onclick = () => {
    widget("folder").value=scanned; widget("selection").value=JSON.stringify({folder:scanned,...(saved.folder===scanned && saved.photoNotes ? {photoNotes:saved.photoNotes} : {}),files:trackCapacity ? [...selected] : files.filter(x=>selected.has(x)),...scenePanel?.selection(),sourceRole:source.value.trim(),roles:Object.fromEntries(roles),...(cropped ? {mode:mode.value,crops:Object.fromEntries(crops)} : {})});
    if(staged)refreshRoles(node);
    node.setDirtyCanvas(true,true);app.graph.change();dialog.close();
  };
  dialog.addEventListener("close",()=>{serial++;dialog.remove();},{once:true});
  document.body.append(dialog);dialog.showModal();apply.disabled=true;
  if (chooseOnOpen) chooseSystemFolder();
  const initialVersion = serial;
  read("roots","").then(locations=>{
    if(!dialog.open)return;
    locations.forEach(r=>roots.add(new Option(r,r)));
    if(serial!==initialVersion)return;
    const initial=widget("folder").value;
    browse(initial || locations[0],Boolean(initial));
  }).catch(e=>status.textContent=e.message);
}

app.registerExtension({name:"seedream.folder.catalog",async beforeRegisterNodeDef(cls,def){
  if(!["SeedreamFolderCatalog","SeedreamCroppedCatalog","SeedreamConfirmedCatalog"].includes(def.name))return;
  const original=cls.prototype.onNodeCreated;
  cls.prototype.onNodeCreated=function(...args){
    const result=original?.apply(this,args);
    const state=this.widgets.find(w=>w.name==="selection");
    state.type="hidden";state.computeSize=()=>[0,-4];state.hidden=true;
    this.addWidget("button","Open image catalog",null,()=>openCatalog(this),{serialize:false});
    this.addWidget("button","Choose folder on this computer or NAS…",null,()=>openCatalog(this,true),{serialize:false});
    return result;
  };
}});
