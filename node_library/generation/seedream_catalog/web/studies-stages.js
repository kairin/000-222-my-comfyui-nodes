import {rule,phrase,sceneText} from "./studies-rules.js";
import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";

function ancestors(graph,ids){
  const found={};
  function visit(id){
    if(found[id])return;
    const n=graph[id];if(!n)throw Error("A workflow connection is missing.");
    found[id]=n;
    for(const value of Object.values(n.inputs)){
      if(Array.isArray(value)&&value.length===2&&graph[value[0]])visit(value[0]);
    }
  }
  ids.forEach(visit);return found;
}
async function run(prompt, workflow){
  const res=await api.fetchApi("/prompt",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({client_id:api.clientId,prompt,extra_data:{extra_pnginfo:{workflow}}})});
  const body=await res.json();
  if(!res.ok)throw Error(body.error?.message||"Could not queue this stage.");
  for(;;){
    await new Promise(resolve=>setTimeout(resolve,750));
    const response=await api.fetchApi("/history/"+body.prompt_id);
    if(!response.ok)throw Error("Could not read stage progress.");
    const job=(await response.json())[body.prompt_id];if(!job)continue;
    if(job.status.status_str!=="success"){
      const failure=job.status.messages.find(([name])=>name==="execution_error");
      throw Error(failure?.[1]?.exception_message||"Stage interrupted.");
    }
    return job.outputs;
  }
}
app.registerExtension({name:"seedream.studies.stage-controls",beforeRegisterNodeDef(cls,def){
  if(!["SeedreamStudiesStageControls","SeedreamStudiesRunControls"].includes(def.name))return;
  const create=cls.prototype.onNodeCreated;
  cls.prototype.onNodeCreated=function(...args){
    const r=create?.apply(this,args),node=this;
    const panel=document.createElement("div");
    panel.style.cssText="height:100%;display:flex;flex-direction:column;gap:8px;padding:10px;box-sizing:border-box;overflow:auto;color:var(--input-text);background:var(--comfy-menu-bg)";
    const button=label=>{const b=document.createElement("button");b.textContent=label;panel.append(b);return b;};
    const crop=button("1 · Load and crop photos"),caption=button("2 · Describe selected photos"),draft=button("3 · Build final prompt");
    const briefLabel=document.createElement("label"),brief=document.createElement("textarea");
    briefLabel.textContent="Scene instruction · included exactly as written";briefLabel.append(brief);panel.insertBefore(briefLabel,draft);
    brief.rows=2;brief.style.cssText="display:block;width:100%;box-sizing:border-box";brief.placeholder="Optional scene direction";
    let briefLoaded=false;
    const assembler=()=>node.graph?.findNodesByType("SeedreamStudiesAssemble")?.[0];
    const usesPlan=()=>assembler()?.inputs?.some(input=>input.name==="reference_plan"&&input.link!=null);
    const briefWidget=()=>assembler()?.widgets?.find(w=>w.name==="scene_instruction");
    brief.oninput=()=>{const w=briefWidget();if(w)w.value=brief.value;node.properties.studies_scene_brief=brief.value;node.graph.change();refresh();};
    const label=document.createElement("label");label.textContent="Final prompt to send";panel.append(label);
    const text=document.createElement("textarea");text.setAttribute("aria-label",label.textContent);
    text.style.cssText="width:100%;min-height:100px;flex:1;box-sizing:border-box;resize:none";panel.append(text);
    const send=button("4 · Send reviewed prompt and photos to Seedream");
    const sendTen=button("Send 10 batches · same prompt and photos");
    const status=document.createElement("div");status.setAttribute("role","status");panel.append(status);
    node.addDOMWidget("stage_controls","studies-stages",panel,{serialize:false,hideOnZoom:false});
    let busy=false,captions=null,ready=false,signature=null,modelKey=null,lastMessage="";
    const catalog=()=>node.graph?.findNodesByType("SeedreamConfirmedCatalog")?.[0];
    const settings=n=>Object.fromEntries((n?.widgets||[]).filter(w=>["folder","selection","reference","prompt","instructions","max_tokens","delimiter","clean_whitespace"].includes(w.name)).map(w=>[w.name,w.value]));
    let initialized=false;
    function refresh(){
      const cat=catalog(),raw=cat?.widgets.find(w=>w.name==="selection")?.value;
      const slots=node.graph?.findNodesByType("SeedreamStudiesCaption")||[];
      const dashboard=node.graph?.findNodesByType("SeedreamStudiesModels")?.[0];
      const choices=Object.fromEntries((dashboard?.widgets||[]).map(w=>[w.name,w.value]));
      const effective=key=>choices[key]==="Use dashboard default"?choices.default_model:choices[key];
      let selected=0;try{selected=JSON.parse(raw).files.length;}catch{}
      briefLabel.hidden=usesPlan();
      const bw=briefWidget();if(bw){brief.value=bw.value||"";briefLoaded=true;}else if(!briefLoaded&&node.graph){brief.value=node.properties.studies_scene_brief||"";briefLoaded=true;}
      let data={};try{data=JSON.parse(raw||"{}");}catch{}
      const rules=(data.files||[]).map(name=>rule(data.photoNotes?.[name]));
      const captionNotes=Object.fromEntries((data.files||[]).map(name=>{const n=data.photoNotes?.[name]||{};return [name,[n.prompt||"",n.instructions||""]]}));
      const key=JSON.stringify([cat?.widgets.find(w=>w.name==="folder")?.value,data.folder,data.files,data.crops,captionNotes,...slots.map(settings),...Array.from({length:selected},(_,i)=>effective("reference_"+(i+1)))]);
      const plannerSettings=usesPlan()?(node.graph?._nodes||[]).filter(n=>n.properties?.seedreamReferencePlanner).map(
        n=>n.widgets?.map(w=>[w.name,w.value])):[];
      const mk=JSON.stringify([plannerSettings,(data.files||[]).map(name=>sceneText(data,name)),rules,brief.value,effective("final_prompt"),...(node.graph?._nodes||[]).filter(n=>["KreaLocalPrompt","SeedreamStudiesRefiner","SeedreamStudiesAssemble","Text Concatenate"].includes(n.type)).map(settings)]);
      const changed=signature!==key||modelKey!==mk;
      if(signature!==key){signature=key;captions=null;ready=false;text.value="";lastMessage="";}
      if(modelKey!==mk){modelKey=mk;ready=false;text.value="";if(captions)lastMessage="Final prompt settings changed. Build the final prompt again.";}
      if(cat && dashboard && slots.length===10 && node.graph && !node.graph._is_configuring){
        if(!initialized){
          initialized=true;
          const saved=node.properties.studies_reviewed_prompt;
          if(saved?.trim() && selected){text.value=saved;ready=true;lastMessage="Restored saved final prompt.";}
        }else if(changed){delete node.properties.studies_reviewed_prompt;}
      }
      let count=0;try{count=JSON.parse(raw).files.length;}catch{}
      crop.disabled=busy;caption.disabled=busy||!count;draft.disabled=busy||!count||(!captions&&(usesPlan()||rules.some(r=>r.contribution!=="none")));sendTen.disabled=send.disabled=busy||!ready||!text.value.trim();text.disabled=busy||!ready;
      status.textContent=lastMessage||(count?count+" selected · ready to describe.":"Load photos and click Use selected images.");
    }
    const draw=node.onDrawBackground;
    node.onDrawBackground=function(...a){refresh();return draw?.apply(this,a);};
    text.oninput=()=>{node.properties.studies_reviewed_prompt=text.value;node.graph.change();refresh();};
    crop.onclick=()=>catalog()?.widgets.find(w=>w.name==="Open image catalog")?.callback();
    function action(b,progress,work){
      b.onclick=async()=>{
        refresh();if(b.disabled)return;
        busy=true;lastMessage=progress;refresh();
        try{
          const start=signature,startModel=modelKey;
          const snapshot=await app.graphToPrompt(),graph=snapshot.output;
          const success=await work(graph,snapshot.workflow,()=>{refresh();if(start!==signature||startModel!==modelKey)throw Error("Settings changed. Review the updated stage before continuing.");});
          if(b===draft && ready){node.properties.studies_reviewed_prompt=text.value;node.graph.change();}
          lastMessage=success;
        }catch(e){lastMessage=e.message;}finally{busy=false;refresh();}
      };
    }
    action(caption,"Describing selected photos…",async(g,w,check)=>{
      delete node.properties.studies_reviewed_prompt;captions=null;ready=false;text.value="";
      const rows=Object.entries(g).filter(([,n])=>n.class_type==="SeedreamStudiesCaption");
      const count=JSON.parse(g[catalog().id].inputs.selection).files.length;
      const active=rows.filter(([,n])=>n.inputs.reference<=count);
      if(active.length!==count)throw Error("A selected photo is missing its caption node.");
      const results=await run(ancestors(g,active.map(([id])=>id)),w);check();
      const notes={};
      for(const [id,n] of rows){
        const msg=results[id],value=msg?.review?.[0]?.text;
        if(n.inputs.reference<=count&&!value)throw Error("Missing description for reference "+n.inputs.reference+".");
        notes[id]=value||"";
        node.graph.getNodeById(Number(id))?.onExecuted?.(msg||{review:[]});
      }
      captions=notes;return "Review the photo descriptions, then build the final prompt.";
    });
    action(draft,"Building the final prompt from reviewed captions…",async(g,w,check)=>{
      ready=false;text.value="";
      const selection=JSON.parse(g[catalog().id].inputs.selection);
      const generator=Object.values(g).find(n=>n.class_type==="SparkArkImageGenerate"&&String(n.inputs.prompt?.[0])===String(node.id));
      if(!generator)throw Error("Connect the stage controls to Seedream.");
      const preview=g[node.id].inputs.draft[0],refiner=g[g[preview].inputs.source[0]];
      if(refiner.class_type==="SeedreamStudiesAssemble"){
        const reviewedCaptions={};
        for(let i=1;i<=10;i++){
          const link=refiner.inputs["caption_"+i];
          const value=captions?.[link[0]]||"";
          refiner.inputs["caption_"+i]=value;
          reviewedCaptions[link[0]]=value;
          if(refiner.inputs.reference_plan&&i<=selection.files.length&&!value.trim())
            throw Error("Describe Image "+i+" before matching its role.");
        }
        if(refiner.inputs.reference_plan){
          const target=Object.entries(g).find(([id])=>node.graph.getNodeById(Number(id))?.properties?.seedreamReferencePlanner==="target");
          if(!target?.[1].inputs.value?.trim())throw Error("Paste your intended final prompt before building.");
          // Feed the planner the same reviewed caption text as the assembler.
          for(const entry of Object.values(ancestors(g,[preview]))){
            for(const [name,value] of Object.entries(entry.inputs)){
              if(Array.isArray(value)&&value.length===2&&Object.hasOwn(reviewedCaptions,value[0]))
                entry.inputs[name]=reviewedCaptions[value[0]];
            }
          }
        }
        const results=await run(ancestors(g,[preview]),w);check();
        const value=results[preview]?.text?.[0];
        if(!value?.trim())throw Error("No final prompt was produced.");
        text.value=value;ready=true;return "Review the assembled instructions before sending.";
      }
      const baseInstructions=refiner.inputs.instructions;
      const lines=brief.value.trim()?[brief.value]:[];
      for(const [index,name] of selection.files.entries()){
        const number=index+1,selected=rule(selection.photoNotes?.[name]);
        const wire=generator.inputs[index?"reference_image_"+number:"reference_images"];
        const row=Object.entries(g).find(([,n])=>n.class_type==="SeedreamStudiesCaption"&&n.inputs.reference===number);
        if(!row||!wire||wire[1]!==index||JSON.stringify(row[1].inputs.image)!==JSON.stringify(wire))
          throw Error("Reference "+number+" does not match its Seedream input.");
        const scene=sceneText(selection,name);
        if(scene)lines.push("Image "+number+" · "+scene);
        lines.push(phrase(selected.wording,number));
        if(selected.contribution==="none")continue;
        let detail=captions?.[row[0]];
        if(!detail?.trim())throw Error("Describe Image "+number+" before building the prompt.");
        if(selected.contribution==="refine"){
          refiner.inputs.prompt="Reference instruction: "+lines.at(-1)+"\nCaption of this image: "+detail;
          refiner.inputs.instructions=baseInstructions+"\nReturn only a short description of details relevant to this reference instruction. Do not assign reference images or introduce details from other photos.";
          const results=await run(ancestors(g,[preview]),w);check();
          detail=results[preview]?.text?.[0];
          if(!detail?.trim())throw Error("The final model returned no detail for Image "+number+".");
        }
        lines.push("Image "+number+" details: "+detail);
      }
      text.value=lines.join("\n");ready=true;return "Review the assembled instructions before sending.";
    });
    async function sendBatches(g,w,total){
      const gen=Object.entries(g).find(([,n])=>n.class_type==="SparkArkImageGenerate"&&String(n.inputs.prompt?.[0])===String(node.id));
      if(!gen)throw Error("Connect the manual send output to Seedream.");
      const saves=Object.entries(g).filter(([,n])=>n.class_type==="SaveImageAdvanced"&&String(n.inputs.images?.[0])===gen[0]);
      if(!saves.length)throw Error("Connect Seedream to the image saver.");
      gen[1].inputs.prompt=text.value;
      const prompt=ancestors(g,saves.map(([id])=>id));
      const random=crypto.getRandomValues(new Uint32Array(2));
      const variation=(random[0]%0x100000)*2**32+random[1];
      for(let i=0;i<total;i++){
        if(total>1){
          gen[1].inputs.variation=variation+i;
          lastMessage="Sending batch "+(i+1)+" of "+total+" · "+i+" completed.";refresh();
        }
        try{await run(prompt,w);}
        catch(error){throw Error("Batch "+(i+1)+" of "+total+": "+error.message+" ("+i+" completed)");}
      }
      return total===1?"Seedream finished. The generated photo reached the image saver.":"All 10 batches completed and reached the image saver.";
    }
    action(send,"Sending the reviewed prompt and selected photos…",(g,w)=>sendBatches(g,w,1));
    action(sendTen,"Starting 10 batches…",(g,w)=>sendBatches(g,w,10));
    return r;
  };
}});
