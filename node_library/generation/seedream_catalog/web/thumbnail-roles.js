import {captionColumns} from "./caption-dashboard.js";
import {actionRole,characterChoices,editBoxes} from "./character-boxes.js";
import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";
import {paintCrop} from "./reference-crop.js";

const globalRoles = new Set(["Lighting and color","Background and setting","Composition and framing","Visual style"]);
const charRoles=new Set(["Face and head features","Hair","Clothing and accessories","Pose and body position","Character action and placement"]);
const sceneRoles=new Set(["Background and setting","Composition and framing"]);
const presets = ["Pose and body position","Character action and placement","Face and head features","Hair","Clothing and accessories","Lighting and color","Background and setting","Composition and framing","Visual style"];
function data(widget) {
  try { return JSON.parse(widget?.value || "{}"); } catch { return {}; }
}

export function refreshRoles(source) {
  for (const node of source.graph?._nodes || []) {
    if (node.refreshThumbnailRoles && node.getInputNode(0) === source) node.refreshThumbnailRoles();
  }
}

function rolePicker(name, saved, onChange) {
  // Text inputs are single-line. One role per line preserves custom punctuation
  // and keeps existing single-role workflows readable by the generation nodes.
  const chosen = new Set(saved.split("\n").map(role => role.trim()).filter(Boolean));
  const picker = document.createElement("details");
  const summary = document.createElement("summary");
  summary.style.cssText = "cursor:pointer;overflow-wrap:anywhere;padding:4px";
  picker.append(summary);
  const list = document.createElement("div");
  list.setAttribute("role","group");
  list.setAttribute("aria-label","Roles for " + name);
  list.style.cssText = "display:grid;gap:3px;padding:4px";
  picker.append(list);
  function updateSummary() {
    summary.textContent = chosen.size ? [...chosen].join(", ") : "Choose roles…";
    summary.setAttribute("aria-label","Roles for " + name + ": " + summary.textContent);
  }
  function save() {
    updateSummary();
    onChange([...chosen].join("\n"));
  }
  const boxes = new Map();
  function addOption(role) {
    const row = document.createElement("label");
    row.style.cssText = "display:flex;align-items:center;gap:6px;cursor:pointer;overflow-wrap:anywhere";
    const box = document.createElement("input");
    box.dataset.role=role;box.type = "checkbox"; box.checked = chosen.has(role);
    box.onchange = () => {
      if (box.checked) chosen.add(role); else chosen.delete(role);
      save();
    };
    row.append(box,document.createTextNode(role));list.append(row);
    boxes.set(role,box);
  }
  for (const role of new Set([...presets,...chosen])) addOption(role);
  const custom = document.createElement("input");
  custom.type = "text";custom.placeholder = "Custom role";custom.setAttribute("aria-label","Custom role for " + name);
  custom.style.cssText = "width:100%;min-width:0;box-sizing:border-box";
  const add = document.createElement("button");
  add.type = "button";add.textContent = "Add";add.disabled = true;
  const addCustom = () => {
    const typed=custom.value.trim();
    const role=presets.find(r=>r.toLowerCase()===typed.toLowerCase()) || typed;
    if (!role || boxes.get(role)?.disabled) return;
    chosen.add(role);
    if (!boxes.has(role)) addOption(role);
    boxes.get(role).checked = true;
    custom.value = "";add.disabled = true;save();
  };
  custom.oninput = () => { add.disabled = !custom.value.trim(); };
  custom.onkeydown = event => {
    if (event.key === "Enter" && !event.isComposing) {event.preventDefault();addCustom();}
  };
  add.onclick = addCustom;
  const entry = document.createElement("div");
  entry.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) auto;gap:4px";
  entry.append(custom,add);picker.append(entry);updateSummary();
  return picker;
}

function attach(node) {
  const state=node.widgets.find(w=>w.name==="assignments");
  state.type="hidden";state.hidden=true;state.computeSize=()=>[0,-4];
  const panel=document.createElement("div");
  panel.className="seedream-thumbnail-roles";
  panel.style.cssText="display:flex;flex-direction:column;container:seedream-roles / inline-size;height:100%;width:100%;overflow:auto;box-sizing:border-box;background:#24272a;color:#eee;padding:8px;font:14px sans-serif;pointer-events:auto";
  for(const event of ["pointerdown","wheel","keydown"])panel.addEventListener(event,e=>e.stopPropagation());
  node.addDOMWidget("selected_photo_roles","custom",panel,{serialize:false,hideOnZoom:false,getMinHeight:()=>240});
  node.refreshThumbnailRoles=()=>{
    if (!node.graph) return;
    const source=node.getInputNode(0);
    const selection=data(source?.widgets?.find(w=>w.name==="selection"));
    node.scheduleCaptionDirections?.();
    panel.replaceChildren();
    if(!selection.files?.length){
      panel.textContent="Choose photos in the catalog, then click Use selected images.";
      return;
    }
    const prior=data(state);
    const same=prior.folder===selection.folder;
    const roles=Object.fromEntries(selection.files.map(name=>[name,same ? prior.roles?.[name] || "" : ""]));
    const characters=structuredClone(same ? prior.characters || {} : {});
    const placements=structuredClone(same ? prior.placements || {} : {});
    const controls=new Map();
    const owners={...(same ? prior.owners || {} : {})};
    const parts=name=>(roles[name] || "").split("\n").filter(Boolean);
    const isChar=name=>parts(name).some(role=>charRoles.has(role));
    const isScene=name=>parts(name).some(role=>sceneRoles.has(role));
    const order=name=>isScene(name)?2:isChar(name)?0:1;
    for(const name of selection.files){
      if(Object.hasOwn(owners,name))continue;
      const legacy=new Set(parts(name).filter(r=>charRoles.has(r)).map(r=>characters[name]?.[r]).filter(Boolean));
      owners[name]=legacy.size===1 && characterChoices.includes([...legacy][0])?[...legacy][0]:"";
    }
    function updateOwner(name,next){
      const previous=owners[name];owners[name]=next;
      for(const file of selection.files){
        for(const box of placements[file]?.boxes || []){
          if(file===name && isChar(name))box.character=next;
          else if(isScene(file) && previous && box.character===previous)box.character=next;
        }
      }
    }
    function drawControls(){
      const ordered=[...selection.files].sort((a,b)=>order(a)-order(b));
      const assigned=ordered.filter(n=>isChar(n) && owners[n]);
      for(const name of ordered){
        const container=controls.get(name),tile=container.parentElement;
        // Reorder only when necessary so an open picker keeps keyboard focus.
        const position=ordered.indexOf(name);
        tile.querySelector(".seedream-photo-number").textContent="Photo "+(position+1);
        if(grid.children[position]!==tile)grid.insertBefore(tile,grid.children[position] || null);
        container.replaceChildren();
        const char=isChar(name),scene=isScene(name);
        for(const box of tile.querySelectorAll("input[data-role]")){
          box.disabled=!box.checked && ((char && sceneRoles.has(box.dataset.role)) || (scene && charRoles.has(box.dataset.role)));
        }
        if(char && scene){container.textContent="Remove the character or scene roles to continue.";continue;}
        const available=ordered.slice(0,position).filter(n=>isChar(n) && owners[n]).map(n=>owners[n]);
        if(char){
          const label=document.createElement("label"),select=document.createElement("select");
          label.textContent="Character ";select.setAttribute("aria-label","Character assigned to "+name);
          select.add(new Option("Choose character…",""));
          for(const id of characterChoices){
            const used=assigned.some(n=>n!==name && owners[n]===id);
            if(!used || owners[name]===id)select.add(new Option(id+(used?" (already assigned)":""),id));
          }
          select.value=owners[name] || "";
          select.onchange=()=>{updateOwner(name,select.value);save();drawControls();};
          label.append(select);container.append(label);
        }
        // Retain custom character-role selectors on references outside the two preset groups.
        if(!char && !scene)for(const role of parts(name)){
          if(globalRoles.has(role) || selection.files.filter(n=>parts(n).includes(role)).length<2)continue;
          const label=document.createElement("label"),select=document.createElement("select");
          label.textContent=role+" applies to ";select.add(new Option("Choose character…",""));
          characterChoices.forEach(id=>select.add(new Option(id,id)));select.value=characters[name]?.[role] || "";
          select.onchange=()=>{(characters[name] ||= {})[role]=select.value;save();};label.append(select);container.append(label);
        }
        if(scene || parts(name).some(actionRole)){
          const button=document.createElement("button"),crop=selection.crops?.[name] || null;
          const old=JSON.stringify(crop)===JSON.stringify(placements[name]?.crop)?placements[name]:null;
          const ids=scene ? [...new Set(available)] : char ? [owners[name]].filter(Boolean) : characterChoices;
          button.disabled=!ids.length;
          button.textContent=old?.boxes?.length ? "Edit character boxes ("+old.boxes.length+")" : "Draw character boxes";
          button.onclick=()=>editBoxes(selection.folder,name,crop,old,ids,result=>{placements[name]=result;save();drawControls();},scene || char,node.properties?.seedream_detector);
          container.append(button);
          if(!ids.length)container.append(document.createTextNode("Assign a character before positioning it."));
          else if(old?.boxes?.some(b=>!ids.includes(b.character)))container.append(document.createTextNode("Choose an assigned character for each box."));
        }
      }
    }
    const mode=document.createElement("select");
    mode.setAttribute("aria-label","Generation mode");
    mode.add(new Option("One photo using all selected references","combined"));
    mode.add(new Option("One photo per unassigned source, using shared roles","per_photo"));
    mode.style.cssText="width:100%;margin-bottom:8px";
    mode.value=same ? prior.mode || "combined" : "combined";
    const description=document.createElement("p");
    description.id="seedream-mode-"+crypto.randomUUID();
    description.style.cssText="margin:0 0 10px;line-height:1.4";
    mode.setAttribute("aria-describedby",description.id);
    const describeMode=()=>{
      description.textContent=mode.value==="per_photo"
        ? "Generate one output for each selected photo with a blank role. Every output uses the same assigned references. For example, three photos with blank roles plus one lighting reference produce three photos with that lighting."
        : "Generate one photo from all selected references together. For example, two character references and a scene reference can place both characters in the same scene.";
    };
    describeMode();
    const status=document.createElement("div");
    const save=()=>{
      state.value=JSON.stringify({folder:selection.folder,roles,owners,characters,placements,mode:mode.value});
      status.textContent=mode.value==="per_photo" && Object.values(roles).every(v=>v.trim()) ? "Leave at least one source photo unassigned for this mode." : "";
      node.scheduleCaptionDirections?.();
      node.graph?.change();node.setDirtyCanvas(true,true);
    };
    mode.onchange=()=>{describeMode();save();};
    const grid=document.createElement("div");
    grid.style.cssText="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,150px),1fr));gap:8px";
    if(node.properties?.seedream_aligned_columns){grid.style.gridTemplateColumns=captionColumns;panel.style.scrollbarGutter="stable";}
    const count=selection.files.length;
    grid.dataset.photoCount=String(count);
    const layout=document.createElement("style");
    // Match the grid's 150px minimum column and 8px gaps at the current photo count.
    const singleRowWidth=count===1 ? 0 : count*150+(count-1)*8;
    layout.textContent=`
      .seedream-thumbnail-roles > * { flex-shrink:0 }
      .seedream-thumbnail-roles > [data-photo-count] { align-items:start }
      .seedream-photo-frame { position:relative; min-height:80px }
      @container seedream-roles (min-width:${singleRowWidth}px) {
        .seedream-thumbnail-roles > [data-photo-count="${count}"] { flex-grow:1; align-items:stretch }
        [data-photo-count="${count}"] > article { grid-template-rows:auto minmax(80px,1fr) auto auto auto }
      }`;
    panel.append(layout,mode,description,status,grid);
    for(const name of selection.files){
      const tile=document.createElement("article");tile.style.cssText="display:grid;grid-template-columns:minmax(0,1fr);min-width:0;gap:3px;background:#34373a;padding:5px";
      const number=document.createElement("strong");number.className="seedream-photo-number";
      number.style.cssText="font-size:16px;font-weight:700;color:#fff";
      const img=new Image(),rect=selection.crops?.[name];
      const frame=document.createElement("div");frame.className="seedream-photo-frame";
      img.alt=name;img.style.cssText="position:absolute;inset:0;width:100%;height:100%;object-fit:contain";
      frame.append(img);
      img.onload=()=>{
        if(!rect)return;
        const canvas=document.createElement("canvas");canvas.style.cssText=img.style.cssText;canvas.setAttribute("aria-label","Applied crop of "+name);
        paintCrop(canvas,img,rect,1200);img.replaceWith(canvas);
      };
      img.src=api.apiURL("/seedream-catalog/crop-preview?"+new URLSearchParams({folder:selection.folder,name}));
      const caption=document.createElement("span");caption.textContent=name;caption.title=name;caption.style.cssText="overflow:hidden;text-overflow:ellipsis;white-space:nowrap";
      const role=rolePicker(name,roles[name],value=>{
        const wasChar=isChar(name);
        roles[name]=value;
        if(wasChar && !isChar(name))updateOwner(name,"");
        save();drawControls();
      });
      const extra=document.createElement("div");extra.style.cssText="display:grid;gap:5px";controls.set(name,extra);tile.append(number,frame,caption,role,extra);grid.append(tile);
    }
    drawControls();
    if(mode.value==="per_photo" && Object.values(roles).every(v=>v.trim()))status.textContent="Leave at least one source photo unassigned for this mode.";
  };
  requestAnimationFrame(()=>node.refreshThumbnailRoles());
}

app.registerExtension({name:"seedream.thumbnail.roles",beforeRegisterNodeDef(cls,def){
  if(def.name!=="SeedreamThumbnailRoles")return;
  const created=cls.prototype.onNodeCreated,connected=cls.prototype.onConnectionsChange;
  cls.prototype.onNodeCreated=function(...args){const result=created?.apply(this,args);attach(this);return result;};
  cls.prototype.onConnectionsChange=function(...args){const result=connected?.apply(this,args);requestAnimationFrame(()=>this.refreshThumbnailRoles?.());return result;};
},afterConfigureGraph(){for(const n of app.graph._nodes)n.refreshThumbnailRoles?.();}});
