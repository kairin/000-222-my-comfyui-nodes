import {api} from "../../scripts/api.js";
import {app} from "../../scripts/app.js";

export function linkedRefiner(final){
  return final.getOutputNodes(0)?.find(n=>n.type==="SeedreamLlamaChat" && n.properties?.seedream_prompt_refiner && n.mode===0);
}

export function settings(node){
  return Object.fromEntries(["model","instructions","temperature","max_tokens"].map(name=>[name,node.widgets.find(w=>w.name===name).value]));
}

export async function refine(prompt,config){
  const graph={"1":{class_type:"SeedreamLlamaChat",inputs:{...config,prompt}},
               "2":{class_type:"PreviewAny",inputs:{source:["1",0]}}};
  const response=await api.fetchApi("/prompt",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({client_id:api.clientId,prompt:graph})});
  if(!response.ok)throw Error((await response.json()).error?.message || "Could not queue prompt refinement.");
  const {prompt_id:id}=await response.json();
  for(;;){
    await new Promise(r=>setTimeout(r,1000));
    const history=await api.fetchApi("/history/"+id);
    if(!history.ok)throw Error("Could not read refinement progress.");
    const job=(await history.json())[id];if(!job)continue;
    const error=job.status.messages.find(([type])=>type==="execution_error");
    if(error)throw Error(error[1].exception_message);
    const text=job.outputs["2"]?.text?.[0];
    if(typeof text!=="string" || !text.trim())throw Error("The refinement ended without a prompt. Try again.");
    return text;
  }
}

app.registerExtension({name:"seedream.review.refinement",beforeRegisterNodeDef(cls,def){
  if(def.name!=="SeedreamLlamaChat")return;
  const configure=cls.prototype.onConfigure;
  cls.prototype.onConfigure=function(info){
    const r=configure?.call(this,info);
    if(this.properties?.seedream_prompt_refiner && !this.refinePanel){
      this.refinePanel=document.createElement("div");
      this.refinePanel.style.cssText="height:100%;overflow:auto;padding:8px;box-sizing:border-box;background:#24272a;color:white;font:14px sans-serif";
      this.refinePanel.textContent="Preview the captions to prepare a draft for refinement.";
      for(const event of ["pointerdown","wheel","keydown"])this.refinePanel.addEventListener(event,e=>e.stopPropagation());
      this.addDOMWidget("refinement_review","custom",this.refinePanel,{serialize:false,hideOnZoom:false,getMinHeight:()=>260});
      for(const widget of this.widgets.filter(w=>["model","instructions","temperature","max_tokens"].includes(w.name))){
        const callback=widget.callback, node=this;
        widget.callback=function(...args){const result=callback?.apply(this,args);node.refreshRefinement?.();return result;};
      }
    }
    return r;
  };
}});
