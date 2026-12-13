import {app} from "../../scripts/app.js";

export const captionColumns="repeat(auto-fill,minmax(min(100%,max(150px,calc((100% - 72px) / 10))),1fr))";

function chats(node){
  return Array.from({length:10},(_,i)=>node.getOutputNodes(i)?.find(n=>n.type==="SeedreamRoleChat"));
}

function scheduleAlignment(node){
  if(!node?.properties?.seedream_dashboard || node.pendingAlignment)return;
  node.pendingAlignment=requestAnimationFrame(()=>{
    node.pendingAlignment=0;
    if(node.graph)align(node,Boolean(node.fullAlignment));
  });
}

function bottom(node){
  const bounds=node.getBounding();
  return Math.max(node.pos[1]+node.size[1],bounds[1]+bounds[3]);
}

// Position the visible top-left, including the title bar and expanded widgets.
function place(node,left,top){
  const b=node.getBounding();
  node.pos=[left+node.pos[0]-b[0],top+node.pos[1]-b[1]];
}

function arrangeSections(dashboard,roles,review,collector){
  const next=(node,type)=>node?.outputs?.flatMap((_,i)=>node.getOutputNodes(i)??[]).find(n=>n.type===type);
  const pose=dashboard.getInputNode(0);
  const inputs=[roles.getInputNode(0),pose?.getInputNode(3),pose,dashboard].filter(Boolean);
  const consolidate=next(review,"SeedreamConsolidate"),final=next(consolidate,"SeedreamFinalRequest");
  const refiner=next(final,"SeedreamLlamaChat"),generator=next(final,"SparkArkImageGenerate");
  const save=next(generator,"SeedreamCatalogSave"),end=next(save,"easy forLoopEnd");
  const outputs=[consolidate,final?.getInputNode(2),final,refiner,generator,save,end,next(end,"PreviewAny")].filter(Boolean);

  const anchor=roles.getBounding(),gap=60;
  let y=anchor[1];
  for(const n of inputs){
    place(n,anchor[0]-gap-n.getBounding()[2],y);
    y=bottom(n)+gap;
  }
  const reviewBounds=review.getBounding();
  place(collector,reviewBounds[0]+reviewBounds[2]+gap,reviewBounds[1]);
  const left=reviewBounds[0],right=left+reviewBounds[2];
  let x=left;
  y=bottom(review)+gap;
  let rowBottom=y;
  for(const n of outputs){
    if(x>left && x+n.getBounding()[2]>right){
      x=left;y=rowBottom+gap;
    }
    place(n,x,y);
    const b=n.getBounding();
    x=b[0]+b[2]+gap;
    rowBottom=Math.max(rowBottom,bottom(n));
  }
}

// Keep the preferred columns, moving a node down past every occupied neighbor.
function avoidOverlaps(roles,captions,review,collector,dashboard){
  const graph=roles.graph;
  const ordered=new Set([roles,...captions,review,collector,dashboard,...graph._nodes]);
  // Snapshot all rectangles before moving anything. LiteGraph can update its
  // measured minimum width on a later canvas draw after setSize().
  const boxes=Array.from(ordered,n=>{
    const b=n.getBounding();
    return {n,left:Math.min(b[0],n.pos[0]),right:Math.max(b[0]+b[2],n.pos[0]+n.size[0]),
            top:b[1],bottom:Math.max(b[1]+b[3],n.pos[1]+n.size[1])};
  });
  const placed=[];
  let captionBottom=-Infinity;
  let moved=false;
  for(const box of boxes){
    const {n,left,right,top}=box,height=box.bottom-top;
    let y=n===review?Math.max(top,captionBottom+32):top;
    const neighbors=placed.filter(b=>left<b.right+5 && right>b.left-5).sort((a,b)=>a.top-b.top);
    for(const b of neighbors){
      if(y+height+31<=b.top)break;
      if(y<b.bottom+31)y=b.bottom+32;
    }
    if(y>top+0.5){n.pos=[n.pos[0],n.pos[1]+y-top];moved=true;}
    placed.push({left,right,top:y,bottom:y+height});
    if(captions.includes(n))captionBottom=Math.max(captionBottom,y+height);
  }
  if(moved)dashboard.setDirtyCanvas(true,true);
}

function watchLayout(node){
  node.fullAlignment=true;
  if(node.boundsTimer)return;
  // Canvas bounds also change when an off-screen node first becomes visible,
  // even if its DOM widgets have not emitted a resize event.
  node.boundsTimer=setInterval(()=>{
    if(!node.graph || document.hidden)return;
    const group=chats(node),roles=node.getInputNode(2);
    const collector=group[0]?.getOutputNodes(0)?.find(n=>n.type==="SeedreamCollectCaptions");
    const review=collector?.getOutputNodes(0)?.find(n=>n.type==="SeedreamCaptionReview");
    if(roles && review && group.every(Boolean))avoidOverlaps(roles,group,review,collector,node);
  },300);
}

function align(node,wholeWorkflow=false){
  const roles=node.getInputNode(2), group=chats(node);
  if(!roles || group.some(n=>!n))return "Connect the roles node and all ten caption nodes to align.";
  const collector=group[0].getOutputNodes(0)?.find(n=>n.type==="SeedreamCollectCaptions");
  const review=collector?.getOutputNodes(0)?.find(n=>n.type==="SeedreamCaptionReview");
  if(!review)return "Connect the caption collector to the review node to align.";
  const grid=roles.widgets.find(w=>w.name==="selected_photo_roles")?.element?.querySelector("[data-photo-count]");
  const measured=grid && getComputedStyle(grid).gridTemplateColumns.split(" ").map(parseFloat);
  if(measured?.length && measured.every(n=>Number.isFinite(n) && n>=1)){
    node.captionGrid={tracks:measured,inset:grid.offsetLeft+(roles.size[0]-grid.parentElement.offsetWidth)/2};
  }
  if(!node.captionGrid){
    const inset=24, width=Math.max(1,roles.size[0]-2*inset);
    const columns=Math.min(10,Math.max(1,Math.floor((width+8)/158)));
    node.captionGrid={inset,tracks:Array(columns).fill((width-(columns-1)*8)/columns)};
  }
  const {tracks,inset}=node.captionGrid;
  const x=roles.pos[0],top=bottom(roles)+70;
  const nextTop=tracks.map(()=>top);
  group.forEach((chat,i)=>{
    const col=i%tracks.length;
    chat.pos=[x+inset+tracks.slice(0,col).reduce((a,b)=>a+b+8,0),nextTop[col]];
    if(Math.abs(chat.size[0]-tracks[col])>0.01)chat.setSize([tracks[col],chat.size[1]]);
    nextTop[col]=bottom(chat)+65;
  });
  const reviewY=Math.max(...nextTop);
  const dx=x-review.pos[0],dy=reviewY-review.pos[1];
  // Carry the output section with the review when the caption row wraps or grows.
  const downstream=new Set(),pending=[review];
  while(pending.length){
    const current=pending.pop();
    for(let slot=0;slot<(current.outputs?.length??0);slot++){
      for(const next of current.getOutputNodes(slot)??[]){
        if(next===review || downstream.has(next))continue;
        downstream.add(next);pending.push(next);
      }
    }
  }
  if(dx || dy)for(const next of downstream)next.pos=[next.pos[0]+dx,next.pos[1]+dy];
  review.pos=[x,reviewY];
  review.setSize([roles.size[0],review.size[1]]);
  collector.pos=[x+roles.size[0]+60,review.pos[1]];
  if(wholeWorkflow){
    arrangeSections(node,roles,review,collector);
    avoidOverlaps(roles,group,review,collector,node);
  }
  node.setDirtyCanvas(true,true);
  if(wholeWorkflow)return "Workflow aligned. Caption nodes are under their photos and generation steps are below the review.";
  return "Aligned 10 caption nodes. The review is below the lowest visible caption.";
}

function dashboard(node,panel){
  const group=chats(node);
  if(group.some(n=>!n)){panel.textContent="Connect all ten caption nodes to use the dashboard.";return;}
  panel.replaceChildren();
  const status=document.createElement("div");status.setAttribute("role","status");
  for(const [name,title] of [["model","Model"],["temperature","Temperature"],["max_tokens","Maximum tokens"],["extra_prompt","Extra prompt"],["extra_instructions","Extra instructions"]]){
    const widgets=group.map(n=>n.widgets.find(w=>w.name===name));
    const first=widgets[0],mixed=widgets.some(w=>w.value!==first.value);
    const label=document.createElement("label");label.style.cssText="display:grid;gap:3px";
    label.append(document.createTextNode(title));
    const field=document.createElement(name==="model"?"select":name.startsWith("extra_")?"textarea":"input");
    if(name==="model"){
      let options=first.options.values;
      if(typeof options==="function")options=options(first,group[0]);
      for(const value of options)field.add(new Option(value,value));
      if(mixed)field.prepend(new Option("Choose a model…",""));
    }else if(field.tagName==="INPUT"){
      field.type="number";field.min=first.options.min;field.max=first.options.max;field.step=name==="temperature"?"0.05":"1";
    }
    field.value=mixed?"":first.value;field.placeholder=mixed?"Settings differ":"";
    label.append(field);
    const apply=document.createElement("button");apply.textContent="Apply to all 10";apply.setAttribute("aria-label","Apply "+title+" to all 10");
    apply.onclick=()=>{
      if(!field.checkValidity() || (!field.value && !name.startsWith("extra_"))){status.textContent="Enter a valid "+title.toLowerCase()+".";return;}
      const value=field.type==="number"?Number(field.value):field.value;
      node.graph.beforeChange?.();
      for(const [i,chat] of group.entries()){
        const w=widgets[i];w.value=value;w.callback?.(value,app.canvas,chat);chat.setDirtyCanvas(true,true);
      }
      node.graph.afterChange?.();node.graph.change();
      status.textContent=title+" updated on all ten caption nodes.";
    };
    const row=document.createElement("div");row.style.cssText="display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:end;gap:5px;margin-bottom:6px";
    field.style.cssText="width:100%;box-sizing:border-box";row.append(label,apply);panel.append(row);
  }
  const alignBtn=document.createElement("button");alignBtn.textContent="Align entire workflow";alignBtn.onclick=()=>{
    node.graph.beforeChange?.();
    try{
      node.properties.seedream_avoid_overlaps=true;
      watchLayout(node);
      status.textContent=align(node,true);
      scheduleAlignment(node);
    }finally{node.graph.afterChange?.();node.graph.change();}
  };
  panel.append(alignBtn,status);
}

app.registerExtension({name:"seedream.caption.dashboard",beforeRegisterNodeDef(cls,def){
  if(def.name==="SeedreamRoleChat"){
    const resize=cls.prototype.onResize;
    cls.prototype.onResize=function(...args){
      const result=resize?.apply(this,args);
      if(this.graph && this.inputs?.[0]?.link!=null)scheduleAlignment(this.getInputNode(0));
      return result;
    };
    return;
  }
  if(def.name!=="SeedreamCaptionSlots")return;
  const configure=cls.prototype.onConfigure,remove=cls.prototype.onRemoved;
  cls.prototype.onConfigure=function(info){
    const r=configure?.call(this,info);
    if(!this.properties?.seedream_dashboard || this.dashboardPanel)return r;
    const panel=document.createElement("div");panel.style.cssText="overflow:auto;height:100%;padding:8px;box-sizing:border-box;color:white;background:#24272a;font:14px sans-serif";
    for(const t of ["pointerdown","keydown","wheel"])panel.addEventListener(t,e=>e.stopPropagation());
    this.addDOMWidget("caption_dashboard","custom",panel,{serialize:false,hideOnZoom:false,getMinHeight:()=>250});
    this.dashboardPanel=panel;
    requestAnimationFrame(()=>{
      if(!this.graph)return;
      dashboard(this,panel);
      if(this.properties.seedream_avoid_overlaps)watchLayout(this);
      const roles=this.getInputNode(2);
      const element=roles?.widgets.find(w=>w.name==="selected_photo_roles")?.element;
      if(element){
        this.dashboardObserver=new ResizeObserver(()=>scheduleAlignment(this));
        this.dashboardObserver.observe(element);
        for(const chat of chats(this)){
          const details=chat?.widgets.find(w=>w.name==="caption_details")?.element;
          if(details)this.dashboardObserver.observe(details);
        }
      }
    });
    return r;
  };
  cls.prototype.onRemoved=function(...args){this.dashboardObserver?.disconnect();clearInterval(this.boundsTimer);cancelAnimationFrame(this.pendingAlignment);return remove?.apply(this,args);};
}});
