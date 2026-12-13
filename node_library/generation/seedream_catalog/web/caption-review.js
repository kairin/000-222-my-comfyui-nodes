import {captionColumns} from "./caption-dashboard.js";
import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";

app.registerExtension({name:"seedream.caption.review",beforeRegisterNodeDef(cls,def){
  if(def.name!=="SeedreamCaptionReview")return;
  const created=cls.prototype.onNodeCreated,executed=cls.prototype.onExecuted;
  cls.prototype.onNodeCreated=function(...args){
    const result=created?.apply(this,args);
    const panel=document.createElement("div");panel.className="seedream-caption-review";
    panel.style.cssText="height:100%;width:100%;overflow:auto;box-sizing:border-box;background:#24272a;color:white;padding:8px;font:14px sans-serif;pointer-events:auto";
    for(const type of ["pointerdown","wheel","keydown"])panel.addEventListener(type,e=>e.stopPropagation());
    const preview=document.createElement("button"),send=document.createElement("button"),status=document.createElement("p"),rows=document.createElement("div");
    preview.textContent="Preview Llama captions";send.textContent="Send reviewed photos to Seedream";send.disabled=true;
    panel.append(preview,send,status,rows);
    const sync=()=>{send.hidden=Boolean(this.properties?.seedream_consolidate);};
    queueMicrotask(sync);
    this.addDOMWidget("caption_review","custom",panel,{serialize:false,hideOnZoom:false,getMinHeight:()=>270});
    let ticket=null;
    const queue=async approved=>{
      if(approved && !ticket)return;
      preview.disabled=send.disabled=true;
      try{
        const {workflow,output}=await app.graphToPrompt();
        if(approved && !Object.values(output).some(n=>n.class_type==="SparkArkImageGenerate")){
          throw Error("Seedream is bypassed or disconnected. Enable the Seedream node before sending.");
        }
        const body={client_id:api.clientId,prompt:output,extra_data:{extra_pnginfo:{workflow}}};
        if(approved)body.seedream_approved_review={node:String(this.id),ticket};
        const r=await api.fetchApi("/prompt",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
        if(!r.ok){const data=await r.json();throw Error(data.error?.message || "Could not queue workflow.");}
        ticket=null;status.textContent=approved?"Submitted. Changed reference settings require a fresh review.":"Generating captions for review…";
      }catch(error){status.textContent=error.message;}
      finally{preview.disabled=false;send.disabled=!ticket;}
    };
    preview.onclick=()=>{this.graph?._nodes.find(n=>n.type==="SeedreamConsolidate")?.invalidateReview?.();return queue(false);};send.onclick=()=>queue(true);
    this.renderCaptionReview=review=>{
      send.hidden=Boolean(review.consolidated);ticket=review.token;rows.replaceChildren();status.textContent=review.rows.length+" references ready to review.";send.disabled=false;
      const aligned=this.properties?.seedream_aligned_columns;
      if(aligned){
        panel.style.scrollbarGutter="stable";
        rows.style.cssText="display:grid;gap:8px;align-items:start";
        rows.style.gridTemplateColumns=captionColumns;
      }
      for(const [i,item] of review.rows.entries()){
        const row=document.createElement("article");row.style.cssText="display:grid;grid-template-columns:92px minmax(0,1fr);gap:8px;margin:8px 0";
        const img=new Image();img.src=item.image;img.alt=item.name;img.style.cssText="width:92px;max-height:140px;object-fit:contain";
        const text=document.createElement("div"),name=document.createElement("strong"),caption=document.createElement("p");
        text.style.cssText="overflow-wrap:anywhere;white-space:pre-wrap";name.textContent=item.name;caption.textContent=item.caption;
        text.append(name,caption);
        if(aligned){
          const number=document.createElement("strong");number.textContent="Photo "+(i+1);
          row.style.cssText="display:grid;min-width:0;gap:5px;padding:5px;background:#34373a";
          img.style.cssText="width:100%;height:190px;object-fit:contain";
          row.append(number,img);
          if(item.role.includes("The right panel shows the same")){const label=document.createElement("small");label.textContent="Crop (left) · Pose (right)";row.append(label);}
          row.append(text);rows.append(row);continue;
        }
        if(item.role.includes("The right panel shows the same")){
          const label=document.createElement("small");
          label.textContent="Reference crop (left) · Estimated pose (right)";
          row.style.gridTemplateColumns="1fr";
          img.style.cssText="width:100%;max-height:300px;object-fit:contain";
          row.append(label,img,text);
        }else{row.append(img,text);}
        rows.append(row);
      }
      for(const [i,prompt] of review.prompts.entries()){
        const details=document.createElement("details"),summary=document.createElement("summary"),text=document.createElement("p");
        summary.textContent="Seedream prompt "+(i+1);text.style.whiteSpace="pre-wrap";text.textContent=prompt;
        details.append(summary,text);if(aligned)details.style.gridColumn="1 / -1";rows.append(details);
      }
    };
    return result;
  };
  cls.prototype.onExecuted=function(message){executed?.call(this,message);const review=message?.review?.[0];if(review)this.renderCaptionReview?.(review);};
}});
