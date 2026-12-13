import {presets,rule} from "./studies-rules.js";

export function catalogScenes(grid){
  const split=document.createElement("div"),side=document.createElement("aside");
  split.style.cssText="display:grid;grid-template-columns:minmax(0,1fr) minmax(260px,38%);gap:12px;min-height:0";
  side.style.cssText="overflow:auto;padding:0 6px;display:flex;flex-direction:column;gap:10px";
  grid.replaceWith(split);split.append(grid,side);
  let order=[],notes={},titles={};
  function reset(data){
    order=[...(data.files||[])];
    notes=structuredClone(data.photoNotes||{});
    titles={...data.sceneTitles};
    side.replaceChildren();
  }
  function render(selected){
    const previous=order;
    order=order.filter(name=>selected.has(name));
    for(const name of previous)if(!selected.has(name)&&notes[name])delete notes[name].scene;
    for(const name of selected)if(!order.includes(name))order.push(name);
    const scroll=side.scrollTop;
    side.replaceChildren();
    const heading=document.createElement("strong");heading.textContent="Selected references and scenes";side.append(heading);
    for(const [i,name] of order.entries()){
      const note=notes[name]??={};
      const item=document.createElement("fieldset"),legend=document.createElement("legend");
      item.style.cssText="min-width:0;display:grid;gap:5px;flex:none";legend.textContent="Reference node "+(i+1)+" · Image "+(i+1);item.append(legend);
      const file=document.createElement("span");file.textContent=name;file.style.overflowWrap="anywhere";item.append(file);
      function field(title,control){
        const label=document.createElement("label");label.style.cssText="display:block;cursor:auto";label.textContent=title;
        control.style.cssText="display:block;width:100%;min-width:0;box-sizing:border-box";label.append(control);item.append(label);return control;
      }
      const scene=field("Scene",document.createElement("select"));scene.add(new Option("Choose a scene…",""));
      for(let k=1;k<=10;k++){
        if(order.some(other=>other!==name&&Number(notes[other]?.scene)===k))continue;
        scene.add(new Option("Scene "+k+(titles[k]?" · "+titles[k]:""),String(k)));
      }
      scene.value=note.scene||"";scene.onchange=()=>{note.scene=scene.value;render(selected);};
      if(note.scene){
        const title=field("Scene direction",document.createElement("input"));title.type="text";title.value=titles[note.scene]||"";title.placeholder="Describe what happens in this scene";
        title.oninput=()=>{titles[note.scene]=title.value;scene.selectedOptions[0].textContent="Scene "+note.scene+(title.value?" · "+title.value:"");};
      }
      const preset=field("Instruction preset",document.createElement("select"));preset.add(new Option("Choose a phrase…",""));
      Object.keys(presets).forEach(k=>preset.add(new Option(k,k)));
      const wording=field("Exact Seedream instruction",document.createElement("textarea"));wording.rows=2;wording.value=rule(note).wording;
      wording.oninput=()=>{note.rule={...rule(note),wording:wording.value};};
      preset.onchange=()=>{if(preset.value){wording.value=presets[preset.value];wording.oninput();preset.value="";}};
      const moves=document.createElement("div");item.append(moves);
      for(const [offset,title] of [[-1,"Move up"],[1,"Move down"]]){
        const b=document.createElement("button");b.type="button";b.textContent=title;b.disabled=!order[i+offset];
        b.onclick=()=>{[order[i],order[i+offset]]=[order[i+offset],order[i]];render(selected);};moves.append(b);
      }
      side.append(item);
    }
    side.scrollTop=scroll;
  }
  return {reset,render,selection:()=>({files:[...order],photoNotes:notes,sceneTitles:titles})};
}
