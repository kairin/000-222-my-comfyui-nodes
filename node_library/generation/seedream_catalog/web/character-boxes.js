import {suggestPeople} from "./person-suggestions.js";
import {api} from "../../scripts/api.js";
import {paintCrop} from "./reference-crop.js";

export const actionRole = role => /\b(action|actions|pose|gesture|activity|interaction|movement|placement|doing)\b/i.test(role);
export const characterChoices = Array.from({length:10},(_,i)=>"Character "+(i+1));

export async function editBoxes(folder,name,crop,existing,characters,onSave,restricted=false,detector=null){
  const d=document.createElement("dialog");
  d.style.cssText="max-width:94vw;max-height:94vh;overflow:auto;padding:16px;background:#232629;color:white";
  d.innerHTML=`<strong>Character positions · <span></span></strong>
  <p>Drag a box around a character on the reference crop. Select a row to redraw its box.</p>
  <canvas style="display:block;max-width:82vw;max-height:48vh;touch-action:none;cursor:crosshair"></canvas>
  <p>Front to back · On overlap, the higher row is in front.</p>
  <div data-rows></div><footer style="display:flex;gap:8px;margin-top:10px"><button>New box</button><button>Cancel</button><button>Use boxes</button></footer>`;
  d.querySelector("span").textContent=name;
  const canvas=d.querySelector("canvas"),ctx=canvas.getContext("2d"),base=document.createElement("canvas"),rows=d.querySelector("[data-rows]");
  const [add,cancel,apply]=d.querySelectorAll("footer button");
  const choices=document.createElement("datalist");choices.id="characters-"+crypto.randomUUID();characters.forEach(v=>choices.append(new Option(v,v)));d.append(choices);
  const boxes=structuredClone(existing?.boxes || []);
  let active=null,anchor=null,draft=null,manual=existing?.manual || false;
  let proposed=[];
  const detectorAbort=new AbortController();
  const colors=["#ffcd45","#6fdfff","#ff96cf","#b1ef7a"];
  function draw(){
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if(!base.width)return;
    ctx.drawImage(base,0,0);
    ctx.save();
    ctx.setLineDash([7,5]);ctx.lineWidth=Math.max(2,canvas.width/300);ctx.strokeStyle=ctx.fillStyle="#58ffcd";
    ctx.font="bold "+Math.max(13,Math.round(canvas.width/45))+"px sans-serif";
    for(const [i,item] of proposed.entries()){
      const [l,t,r,b]=item.rect.map((v,j)=>v*(j%2?canvas.height:canvas.width));
      ctx.strokeRect(l,t,r-l,b-t);ctx.fillText("P"+(i+1),l+3,Math.min(canvas.height-3,b-4));
    }
    ctx.restore();
    const list=draft ? [...boxes.filter(b=>b!==active),{rect:draft,character:active?.character || "New"}] : boxes;
    for(let i=list.length-1;i>=0;i--){
      const b=list[i],[l,t,r,bt]=b.rect.map((v,j)=>v*(j%2?canvas.height:canvas.width));
      ctx.strokeStyle=ctx.fillStyle=colors[i%colors.length];ctx.lineWidth=Math.max(2,canvas.width/250);ctx.strokeRect(l,t,r-l,bt-t);
      ctx.font="bold "+Math.max(12,Math.round(canvas.width/45))+"px sans-serif";
      const label=(i+1)+" "+b.character,h=parseInt(ctx.font.match(/\d+/)[0])+5;
      ctx.fillRect(l,t,ctx.measureText(label).width+6,h);ctx.fillStyle="#111";ctx.fillText(label,l+3,t+h-4);
    }
  }
  function render(){
    rows.replaceChildren();
    for(const [i,b] of boxes.entries()){
      const row=document.createElement("div");row.style.cssText="display:flex;gap:4px;align-items:center;flex-wrap:wrap;margin:4px 0";
      const select=document.createElement("button");select.textContent=(i+1)+(active===b?" · Redrawing":" · Redraw");select.onclick=()=>{active=b;render();};
      const who=document.createElement(restricted?"select":"input");
      if(restricted){who.add(new Option("Choose assigned character…",""));characters.forEach(id=>who.add(new Option(id,id)));}
      else who.setAttribute("list",choices.id);
      who.value=b.character;who.setAttribute("aria-label","Character for box "+(i+1));
      who.onchange=who.oninput=()=>{b.character=who.value;draw();};
      const act=document.createElement("input");act.value=b.action;act.placeholder="Action or position";act.setAttribute("aria-label","Action for box "+(i+1));act.oninput=()=>b.action=act.value;
      const reorder=(delta,label)=>{const btn=document.createElement("button");btn.textContent=label;btn.disabled=!boxes[i+delta];btn.onclick=()=>{[boxes[i],boxes[i+delta]]=[boxes[i+delta],boxes[i]];manual=true;render();};return btn;};
      const remove=document.createElement("button");remove.textContent="Remove";remove.onclick=()=>{boxes.splice(i,1);if(active===b)active=null;render();};
      row.append(select,who,act,reorder(-1,"Forward"),reorder(1,"Back"),remove);rows.append(row);
    }
    draw();
  }
  function point(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height].map(v=>Math.max(0,Math.min(1,v)));}
  function update(e){if(!anchor)return;const [x,y]=point(e);draft=[Math.min(x,anchor[0]),Math.min(y,anchor[1]),Math.max(x,anchor[0]),Math.max(y,anchor[1])];draw();}
  canvas.onpointerdown=e=>{if(e.button!==0 || !base.width)return;e.preventDefault();canvas.setPointerCapture(e.pointerId);anchor=point(e);update(e);};
  canvas.onpointermove=update;canvas.onpointercancel=()=>{anchor=draft=null;draw();};
  canvas.onpointerup=e=>{if(!anchor)return;update(e);
    if(draft[2]-draft[0]>.005 && draft[3]-draft[1]>.005){
      if(active)active.rect=draft;else boxes.push({rect:draft,character:characters.find(v=>!boxes.some(b=>b.character===v)) || (restricted?characters[0]:"Character "+(boxes.length+1)),action:""});
      if(!manual)boxes.sort((a,b)=>a.rect[1]-b.rect[1]);
    }
    active=anchor=draft=null;render();
  };
  add.onclick=()=>{active=null;render();};cancel.onclick=()=>d.close();
  apply.onclick=()=>{if(boxes.some(b=>!b.character.trim() || (restricted && !characters.includes(b.character)))){d.querySelector("p").textContent="Name the character in each box.";return;}onSave({crop:crop || null,boxes,manual});d.close();};
  if(detector){
    const section=document.createElement("section"),run=document.createElement("button"),info=document.createElement("span"),list=document.createElement("div");
    run.textContent="Suggest person boxes · "+(detector==="SAM3"?"SAM 3.1":detector);
    info.setAttribute("role","status");section.append(run,info,list);rows.before(section);
    function overlapsExisting(rect){
      return boxes.some(({rect:b})=>{
        const overlap=Math.max(0,Math.min(rect[2],b[2])-Math.max(rect[0],b[0]))*Math.max(0,Math.min(rect[3],b[3])-Math.max(rect[1],b[1]));
        const area=q=>(q[2]-q[0])*(q[3]-q[1]);
        return overlap/(area(rect)+area(b)-overlap)>.75;
      });
    }
    function showProposals(){
      list.replaceChildren();
      for(const [i,item] of proposed.entries()){
        const row=document.createElement("div"),select=document.createElement("select"),use=document.createElement("button");
        row.append(document.createTextNode("P"+(i+1)+" · "+Math.round(item.confidence*100)+"%  "));
        select.setAttribute("aria-label","Character for suggestion "+(i+1));
        if(characters.length>1)select.add(new Option("Choose character…",""));
        characters.forEach(c=>select.add(new Option(c,c)));use.textContent="Use box";use.disabled=!select.value;
        select.onchange=()=>use.disabled=!select.value;
        use.onclick=()=>{boxes.push({rect:[...item.rect],character:select.value,action:""});if(!manual)boxes.sort((a,b)=>a.rect[1]-b.rect[1]);proposed.splice(i,1);showProposals();render();};
        row.append(select,use);list.append(row);
      }
      draw();
    }
    run.onclick=async()=>{
      run.disabled=true;info.textContent=" Detecting people in this crop…";
      try{
        const found=await suggestPeople(detector,folder,name,crop,detectorAbort.signal);
        proposed=found.filter(item=>!overlapsExisting(item.rect));
        info.textContent=found.length?" "+found.length+" detected. Choose the boxes to keep.":" No people detected. Draw a box manually.";
        showProposals();
      }catch(error){if(!detectorAbort.signal.aborted)info.textContent=" "+error.message;}
      finally{run.disabled=false;}
    };
  }
  base.width=0;apply.disabled=true;d.onclose=()=>{detectorAbort.abort();d.remove();};document.body.append(d);d.showModal();
  const img=new Image();img.src=api.apiURL("/seedream-catalog/crop-preview?"+new URLSearchParams({folder,name}));
  try{await img.decode();paintCrop(base,img,crop,1000);canvas.width=base.width;canvas.height=base.height;render();apply.disabled=false;}
  catch{d.querySelector("p").textContent="Could not load this reference.";}
}
