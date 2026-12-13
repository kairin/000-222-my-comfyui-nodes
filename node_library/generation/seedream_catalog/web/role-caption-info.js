import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";

function widget(node,name){return node?.widgets?.find(w=>w.name===name);}
function schedule(roles){
  clearTimeout(roles.directionsTimer);
  const version=roles.directionsVersion=(roles.directionsVersion??0)+1;
  roles.directionsTimer=setTimeout(async()=>{
    const split=roles.graph?._nodes.find(n=>n.type==="SeedreamCaptionSlots" && n.getInputNode(2)===roles);
    if(!split)return;
    const chats=Array.from({length:10},(_,i)=>split.getOutputNodes(i)?.find(n=>n.type==="SeedreamRoleChat"));
    try{
      const selection=JSON.parse(widget(roles.getInputNode(0),"selection")?.value || "{}");
      const settings=JSON.parse(widget(roles,"assignments")?.value || "{}");
      let rows=[];
      if(selection.files?.length){
        const extras=chats.map(n=>["extra_prompt","extra_instructions"].map(k=>widget(n,k)?.value??""));
        const response=await api.fetchApi("/seedream-catalog/caption-directions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({selection,settings,extras})});
        const body=await response.json();
        if(!response.ok)throw Error(body.error || "Could not read caption directions.");
        rows=body.rows;
      }
      if(roles.directionsVersion===version)chats.forEach((n,i)=>n?.showDirections?.(rows[i]));
    }catch(e){
      if(roles.directionsVersion===version)chats.forEach(n=>n?.showDirections?.(null,e.message));
    }
  },80);
}

app.registerExtension({name:"seedream.role.caption.info",beforeRegisterNodeDef(cls,def){
  if(def.name==="SeedreamThumbnailRoles"){
    cls.prototype.scheduleCaptionDirections=function(){schedule(this);};
    return;
  }
  if(def.name!=="SeedreamRoleChat")return;
  const create=cls.prototype.onNodeCreated,executed=cls.prototype.onExecuted;
  cls.prototype.onNodeCreated=function(...args){
    const r=create?.apply(this,args);
    const panel=document.createElement("div"),label=document.createElement("strong"),content=document.createElement("div");
    const last=document.createElement("details"),summary=document.createElement("summary"),previous=document.createElement("div");
    summary.textContent="Last executed prompt and caption";last.append(summary,previous);last.hidden=true;
    panel.append(label,content,last);
    panel.style.cssText="color:white;overflow:auto;height:100%;white-space:pre-wrap;overflow-wrap:anywhere";
    for(const event of ["pointerdown","wheel"])panel.addEventListener(event,e=>e.stopPropagation());
    this.addDOMWidget("caption_details","custom",panel,{serialize:false,hideOnZoom:false,getMinHeight:()=>65});
    this.showDirections=(row,error)=>{
      label.textContent=error?"Check reference assignments":row?(row.roles.join(" · ") || "Base photograph"):"Unused slot";
      content.textContent=error || (row?row.name+"\n\nApplied prompt\n"+row.prompt+"\n\nApplied instructions\n"+row.instructions:"");
    };
    this.showRoleCaption=text=>{previous.textContent=text;last.hidden=text==="Unused slot";};
    for(const w of this.widgets.filter(w=>["extra_prompt","extra_instructions"].includes(w.name))){
      const callback=w.callback,node=this;
      w.callback=function(...args){
        const result=callback?.apply(this,args);
        node.getInputNode(0)?.getInputNode(2)?.scheduleCaptionDirections?.();
        return result;
      };
    }
    return r;
  };
  cls.prototype.onExecuted=function(m){executed?.call(this,m);if(m.caption_info)this.showRoleCaption?.(m.caption_info[0]);};
},afterConfigureGraph(){for(const n of app.graph._nodes)n.scheduleCaptionDirections?.();}});
