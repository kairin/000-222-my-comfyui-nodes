import {presets, rule, sceneText} from "./studies-rules.js";
import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";
import {paintCrop} from "./reference-crop.js";

app.registerExtension({
  name:"seedream.studies.photo-review",
  async beforeRegisterNodeDef(cls, def) {
    if(def.name!=="SeedreamStudiesCaption") return;
    const created=cls.prototype.onNodeCreated;
    cls.prototype.onNodeCreated=function(...args){
      const result=created?.apply(this,args), node=this;
      const widget=name=>node.widgets.find(w=>w.name===name);
      // These inputs retain the defaults of the corresponding Studies captioner.
      for(const name of ["reference","prompt","instructions"]){
        const w=widget(name);w.hidden=true;w.computeSize=()=>[0,-4];w.type="hidden";
        if(w.element)w.element.style.display="none";
      }
      const panel=document.createElement("div");
      panel.style.cssText="height:100%;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:auto minmax(110px,1fr) auto auto;gap:8px;padding:8px;box-sizing:border-box;overflow:auto;color:var(--input-text,#ddd);background:var(--comfy-menu-bg,#272727)";
      const file=document.createElement("strong"), photo=document.createElement("canvas"), description=document.createElement("div");
      file.style.cssText="grid-column:span 2;overflow-wrap:anywhere";
      photo.style.cssText="width:100%;height:100%;object-fit:contain;min-height:0";
      description.style.cssText="overflow:auto;white-space:pre-wrap;user-select:text";
      description.setAttribute("aria-label","Reference description");
      panel.append(file,photo,description);
      function field(title){
        const label=document.createElement("label"),input=document.createElement("textarea");
        label.textContent=title;label.style.cssText="grid-column:span 2";
        input.rows=2;input.style.cssText="display:block;width:100%;box-sizing:border-box;resize:vertical";
        label.append(input);panel.append(label);return input;
      }
      const prompt=field("Additional prompt"),instructions=field("Additional instructions");
      function dropdown(title, entries){
        const label=document.createElement("label"), select=document.createElement("select");
        label.style.gridColumn="span 2";label.textContent=title+" ";label.append(select);panel.append(label);
        for(const [value,title] of entries) select.add(new Option(title,value));
        return select;
      }
      const preset=dropdown("Start with a phrase",[["","Choose a phrase…"],...Object.keys(presets).map(k=>[k,k])]);
      const wording=field("Exact Seedream instruction · {image} inserts the attachment number");
      const contribution=dropdown("llama.cpp may add",[
        ["none","Nothing · my wording only"],["caption","Reviewed caption · unchanged"],["refine","Final model’s rewrite of this caption"]
      ]);
      node.addDOMWidget("reference_review","studies-review",panel,{serialize:false,hideOnZoom:false});
      const catalogSelection=()=>node.getInputNode(node.inputs.findIndex(i=>i.name==="selection"))?.widgets?.find(w=>w.name==="selection");
      let last,slot,photoKey,review;
      function refresh(force=false){
        const source=catalogSelection(),raw=source?.value||"";
        const number=widget("reference").value;
        if(!force && raw===last && number===slot)return;
        last=raw;slot=number;
        let data={};try{data=JSON.parse(raw||"{}");}catch{}
        const name=data.files?.[number-1],crop=data.crops?.[name]??null,notes=data.photoNotes?.[name]||{};
        const key=JSON.stringify([data.folder,name,crop]);
        if(key!==photoKey){
          photoKey=key;photo.width=photo.height=0;
          if(name){
            const img=new Image();img.onload=()=>{if(photoKey===key)paintCrop(photo,img,crop,700);};
            img.src=api.apiURL("/seedream-catalog/crop-preview?"+new URLSearchParams({folder:data.folder,name}));
          }
        }
        file.textContent=name ? ["Image "+number,sceneText(data,name),name].filter(Boolean).join(" · ") :"No photo selected";
        prompt.disabled=instructions.disabled=preset.disabled=wording.disabled=contribution.disabled=!name;
        const savedRule=rule(notes);
        if(wording.value!==savedRule.wording)wording.value=savedRule.wording;
        contribution.value=savedRule.contribution;
        if(prompt.value!==(notes.prompt||""))prompt.value=notes.prompt||"";
        if(instructions.value!==(notes.instructions||""))instructions.value=notes.instructions||"";
        const current=review && review.folder===data.folder && review.name===name && JSON.stringify(review.crop)===JSON.stringify(crop) && review.prompt===prompt.value && review.instructions===instructions.value;
        description.textContent=current?review.text:name?"Run to see the description.":"";
      }
      function edit(){
        const w=catalogSelection();if(!w)return;
        const data=JSON.parse(w.value),name=data.files[widget("reference").value-1];
        if(!name)return;
        data.photoNotes={...data.photoNotes,[name]:{...data.photoNotes?.[name],prompt:prompt.value,instructions:instructions.value,rule:{wording:wording.value,contribution:contribution.value}}};
        w.value=JSON.stringify(data);refresh(true);node.graph.change();node.setDirtyCanvas(true,true);
      }
      prompt.oninput=instructions.oninput=wording.oninput=contribution.onchange=edit;
      preset.onchange=()=>{if(preset.value){wording.value=presets[preset.value];preset.value="";edit();}};
      const draw=node.onDrawBackground;
      node.onDrawBackground=function(...a){refresh();return draw?.apply(this,a);};
      const executed=node.onExecuted;
      node.onExecuted=function(message){const r=executed?.call(this,message);review=message.review?.[0];refresh(true);return r;};
      return result;
    };
  }
});
