import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";

import {linkedRefiner,settings,refine} from "./refine-review.js";

function element(tag, text) {
  const item=document.createElement(tag);
  if(text!==undefined)item.textContent=text;
  return item;
}
function thumb(row,number) {
  const frame=element("figure");frame.style.cssText="display:inline-block;margin:3px;vertical-align:top;max-width:110px";
  const img=new Image();img.src=row.image;img.alt=row.name;img.style.cssText="width:100px;height:72px;object-fit:contain";
  frame.append(img,element("figcaption",number+" · "+row.name));return frame;
}
const choicePrefix=c=>c.kind==="layout"?"Scene layout: ":c.character+" pose/action: ";
function retainPhotoAssignments(text,source){
  const assignments=[];
  for(const m of source.matchAll(/^Image (\d+) \((Character \d+)\):/gm)){
    assignments.push("Image "+m[1]+" = "+m[2]);
  }
  const layout=source.match(/^Scene layout: .*\(Image (\d+)\)\.?$/m);
  if(layout)assignments.push("Image "+layout[1]+" = scene layout");
  return assignments.length?text.trim()+"\nReferences: "+assignments.join("; ")+".":text;
}
function promptFor(output,choices) {
  const lines=[output.base];
  output.conflicts.forEach((conflict,i)=>{
    if(choices[i])lines.push(choicePrefix(conflict)+choices[i]+".");
  });
  return lines.join("\n");
}
function show(node,data) {
  const final=node.graph?._nodes.find(n=>n.type==="SeedreamFinalRequest" && n.getInputNode(1)===node);
  if(!final?.panel)return;
  const input=node.panel, result=final.panel;
  const refiner=linkedRefiner(final);
  const states=data.outputs.map(o=>({choices:o.conflicts.map(()=>""),prompt:promptFor(o,[])}));
  let selected=0, submitted=false;
  function render(){
    input.replaceChildren();result.replaceChildren();
    const output=data.outputs[selected], state=states[selected];
    function picker(panel){
      if(states.length===1)return;
      const select=element("select");
      data.outputs.forEach((o,i)=>select.add(new Option("Output "+(i+1)+" · "+data.rows[o.order[0]].name,String(i))));
      select.value=String(selected);select.onchange=()=>{selected=Number(select.value);render();};panel.append(select);
    }
    picker(input);picker(result);
    const refinement=refiner?.refinePanel;
    if(refinement){refinement.replaceChildren();picker(refinement);}
    const run=element("button","Refine this prompt"), refined=element("textarea");
    const revision=s=>JSON.stringify([s.prompt,settings(refiner)]);
    refined.setAttribute("aria-label","Reviewed refined prompt");
    refined.style.cssText="width:100%;min-height:180px;box-sizing:border-box";
    input.append(element("p",data.instruction));
    let count=data.instruction.length;
    output.order.forEach((idx,i)=>{
      const r=data.rows[idx], details=element("details"), summary=element("summary");
      summary.append(thumb(r,i+1),element("span",[r.spec.owner,...r.spec.roles].filter(Boolean).join(" · ")||"Base photograph"));
      details.append(summary,element("p",r.role),element("p",r.caption));input.append(details);
      count+=r.role.length+r.caption.length;
    });
    const draft=element("pre");draft.style.cssText="white-space:pre-wrap";
    const counter=element("p"), edit=element("textarea"), send=element("button","Send reviewed requests to Seedream"), status=element("p");
    function refresh(){
      if(refiner){
        const valid=state.revision===revision(state);
        run.disabled=submitted || state.busy || !state.prompt.trim() || state.choices.some(c=>!c);
        refined.disabled=!valid || submitted || state.busy;
        refined.value=state.refined || "";
      }
      draft.textContent=promptFor(output,state.choices);
      counter.textContent=count+" input characters · "+draft.textContent.length+" draft characters";
      edit.disabled=output.conflicts.some((_,i)=>!state.choices[i]);
      send.disabled=submitted || states.some((s,i)=>!s.prompt.trim() || data.outputs[i].conflicts.some((_,j)=>!s.choices[j]));
      if(refiner)send.disabled ||= states.some(s=>s.busy || s.revision!==revision(s) || !s.refined?.trim());
      status.textContent=refiner && !submitted && send.disabled && !edit.disabled?
        (state.busy?"Refining with llama.cpp…":state.error || "Refine each output with the current settings before sending."):submitted?"Request submitted.":edit.disabled?"Resolve this output’s reference conflict to edit its final prompt.":send.disabled?"Review the unresolved or empty outputs before sending.":"Ready for your review.";
    }
    output.conflicts.forEach((conflict,i)=>{
      const field=element("fieldset");field.append(element("legend",conflict.kind==="layout"?"Which reference sets the scene layout?":"Which pose should "+conflict.character+" use?"));
      const select=element("select");select.add(new Option(conflict.kind==="layout"?"Choose a layout…":"Choose a pose…",""));
      conflict.options.forEach(o=>{
        field.append(thumb(data.rows[output.order[o.image-1]],o.image));
        const label=o.text+" (Image "+o.image+")";select.add(new Option(label,label));
      });
      select.add(new Option("Enter my own direction","custom"));
      const custom=element("input");custom.placeholder=conflict.kind==="layout"?"Describe the final layout":"Describe the character’s pose";
      select.value=state.choices[i] && ![...select.options].some(o=>o.value===state.choices[i])?"custom":state.choices[i];
      custom.hidden=select.value!=="custom";if(!custom.hidden)custom.value=state.choices[i];
      const change=()=>{
        const old=promptFor(output,state.choices);
        const previous=state.choices[i];state.choices[i]=select.value==="custom"?custom.value.trim():select.value;
        const next=promptFor(output,state.choices);
        if(state.prompt===old)state.prompt=next;
        else {
          const line=choicePrefix(conflict)+previous+".";
          const replacement=state.choices[i]?choicePrefix(conflict)+state.choices[i]+".":"";
          state.prompt=state.prompt.includes(line)?state.prompt.replace(line,replacement):[state.prompt,replacement].filter(Boolean).join("\n");
        }
        edit.value=state.prompt;refresh();
      };
      select.onchange=()=>{custom.hidden=select.value!=="custom";change();};custom.oninput=change;
      field.append(select,custom);input.append(field);
    });
    input.append(counter,draft);
    edit.value=state.prompt;edit.setAttribute("aria-label","Exact Seedream prompt");edit.style.cssText="width:100%;min-height:210px;box-sizing:border-box";
    edit.oninput=()=>{state.prompt=edit.value;refresh();};
    result.append(edit);
    const strip=element("div");output.order.forEach((idx,i)=>strip.append(thumb(data.rows[idx],i+1)));result.append(strip);
    if(refinement){
      refinement.append(run,refined,send,status);
      refiner.refreshRefinement=refresh;
      run.onclick=async()=>{
        const source=state.prompt, config=settings(refiner);
        state.busy=true;state.error="";refresh();
        try{
          const text=await refine(source,config);
          state.revision=JSON.stringify([source,config]);state.refined=retainPhotoAssignments(text,source);
        }catch(e){state.error=e.message;}finally{state.busy=false;refiner.refreshRefinement?.();}
      };
      refined.oninput=()=>{state.refined=refined.value;refresh();};
    }else{result.append(send,status);}
    send.onclick=async()=>{
      send.disabled=true;
      try{
        const {workflow,output:graph}=await app.graphToPrompt();
        const ark=Object.values(graph).find(n=>n.class_type==="SparkArkImageGenerate" && String(n.inputs.prompt?.[0])===String(refiner?.id ?? final.id));
        if(!ark)throw Error("Enable the Seedream generator before sending.");
        const ports=["reference_images",...Array.from({length:9},(_,i)=>"reference_image_"+(i+2))];
        if(ports.some((port,i)=>String(ark.inputs[port]?.[0])!==String(final.id) || ark.inputs[port]?.[1]!==i+1))
          throw Error("Reconnect the ten reviewed image outputs to their matching Seedream inputs.");
        if(refiner && states.some(s=>s.revision!==revision(s) || !s.refined?.trim()))throw Error("Refine each changed draft before sending.");
        const edits=states.map(s=>({choices:s.choices,prompt:refiner?s.refined:s.prompt}));
        const r=await api.fetchApi("/prompt",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({
          client_id:api.clientId,prompt:graph,extra_data:{extra_pnginfo:{workflow}},
          seedream_final_approval:{node:String(node.id),ticket:data.ticket,edits,refiner:refiner?{id:String(refiner.id),settings:settings(refiner)}:null}})});
        if(!r.ok)throw Error((await r.json()).error?.message||"Could not submit the request.");
        submitted=true;refresh();status.textContent="Queued. Changed references require a fresh review.";
      }catch(e){refresh();status.textContent=e.message;}
    };
    refresh();
  }
  render();
}
app.registerExtension({name:"seedream.final.requests",beforeRegisterNodeDef(cls,def){
  if(!["SeedreamConsolidate","SeedreamFinalRequest"].includes(def.name))return;
  const created=cls.prototype.onNodeCreated, executed=cls.prototype.onExecuted;
  cls.prototype.onNodeCreated=function(...args){
    const ret=created?.apply(this,args);
    this.panel=element("div","Click Preview Llama captions to prepare this review.");
    this.panel.style.cssText="height:100%;overflow:auto;box-sizing:border-box;background:#24272a;color:white;padding:9px;font:14px sans-serif;overflow-wrap:anywhere;white-space:pre-wrap";
    for(const t of ["pointerdown","wheel","keydown"])this.panel.addEventListener(t,e=>e.stopPropagation());
    this.addDOMWidget("request_review","custom",this.panel,{serialize:false,hideOnZoom:false,getMinHeight:()=>280});
    this.invalidateReview=()=>{this.panel.textContent="Preparing review…";const final=this.graph?._nodes.find(n=>n.type==="SeedreamFinalRequest");if(final?.panel){final.panel.textContent="Preparing review…";const ref=linkedRefiner(final);if(ref?.refinePanel){ref.refreshRefinement=null;ref.refinePanel.textContent="Preparing review…";}}};
    return ret;
  };
  cls.prototype.onExecuted=function(m){executed?.call(this,m);if(m.draft?.[0])show(this,m.draft[0]);};
}});
