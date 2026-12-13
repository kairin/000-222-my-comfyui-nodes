import {api} from "../../scripts/api.js";

export function paintCrop(canvas, image, box, maxSide) {
  const [left, top, right, bottom] = box || [0, 0, 1, 1];
  const x = Math.floor(left * image.naturalWidth);
  const y = Math.floor(top * image.naturalHeight);
  const width = Math.ceil(right * image.naturalWidth) - x;
  const height = Math.ceil(bottom * image.naturalHeight) - y;
  if (right <= left || bottom <= top || width <= 0 || height <= 0) {
    canvas.width = canvas.height = 0;
    return;
  }
  const scale = Math.min(1, maxSide / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  canvas.getContext("2d").drawImage(image, x, y, width, height, 0, 0, canvas.width, canvas.height);
}

export async function editCrop(folder, name, initial, onApply, replaceChoices = []) {
  const dlg = document.createElement("dialog");
  dlg.className = "seedream-crop-editor";
  dlg.style.cssText = "max-width:95vw;max-height:94vh;overflow:auto;background:#232629;color:white;padding:16px";
  dlg.innerHTML = `<style>
    .seedream-crop-editor .panes{display:flex;gap:16px;align-items:flex-start}
    .seedream-crop-editor figure{margin:0;min-width:0}
    .seedream-crop-editor figcaption{margin:0 0 6px}
    .seedream-crop-editor .source{position:relative;display:table;line-height:0;overflow:hidden}
    .seedream-crop-editor img{display:block;max-width:52vw;max-height:60vh;touch-action:none;cursor:crosshair}
    .seedream-crop-editor .source span{position:absolute;pointer-events:none;border:2px solid gold;box-sizing:border-box;box-shadow:0 0 0 200vmax #0008}
    .seedream-crop-editor .source i{position:absolute;width:9px;height:9px;transform:translate(-50%,-50%);background:#ffcf40;border:1px solid #202020;box-sizing:border-box;pointer-events:none}
    .seedream-crop-editor .result{width:min(28vw,400px)}
    .seedream-crop-editor canvas{display:block;width:100%;height:40vh;object-fit:contain;background:#181a1c}
    @media(max-width:650px){.seedream-crop-editor .panes{flex-direction:column}.seedream-crop-editor img{max-width:82vw;max-height:36vh}.seedream-crop-editor .result{width:82vw}.seedream-crop-editor canvas{height:22vh}}
    </style><h3>Crop reference</h3><p></p>
    <div class="panes"><figure><figcaption>Original</figcaption><div class="source"><img alt="Reference to crop" draggable="false"><span></span></div></figure>
    <figure class="result"><figcaption>Crop preview</figcaption><canvas aria-label="Selected crop preview"></canvas></figure></div>
    <footer style="display:flex;gap:12px;margin-top:12px"><button>Full image</button><button>Cancel</button><button>Apply crop</button></footer>`;
  const img=dlg.querySelector("img"), mark=dlg.querySelector("span"), [reset,cancel,apply]=dlg.querySelectorAll("button");
  dlg.querySelector("p").textContent=name+" · Drag to draw a crop. Drag an edge or corner to resize it, or drag inside to move it.";
  for(const x of [0,50,100]) for(const y of [0,50,100]){
    if(x===50 && y===50)continue;
    const grip=document.createElement("i");
    grip.style.left=x+"%";grip.style.top=y+"%";mark.append(grip);
  }
  let replacement;
  if(replaceChoices.length){
    const label=document.createElement("label");
    label.textContent="10 photos selected. Replace ";
    replacement=document.createElement("select");
    replacement.add(new Option("Choose a selected photo…",""));
    for(const photo of replaceChoices) replacement.add(new Option(photo,photo));
    replacement.onchange=draw;
    label.append(replacement);dlg.querySelector("footer").before(label);
  }
  document.body.append(dlg);dlg.showModal();
  dlg.onclose=()=>dlg.remove();cancel.onclick=()=>dlg.close();apply.disabled=true;
  let box=initial, drag=null;
  function draw(){
    const [x,y,r,b]=box || [0,0,1,1];
    Object.assign(mark.style,{left:x*100+"%",top:y*100+"%",width:(r-x)*100+"%",height:(b-y)*100+"%"});
    paintCrop(dlg.querySelector("canvas"),img,box,800);
    apply.disabled=(!img.naturalWidth || r<=x || b<=y || (replacement && !replacement.value));
  }
  function point(e){const rect=img.getBoundingClientRect();return [(e.clientX-rect.left)/rect.width,(e.clientY-rect.top)/rect.height].map(v=>Math.max(0,Math.min(1,v)));}
  const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
  function hit(e,x,y){
    const [l,t,r,b]=box || [0,0,1,1], rect=img.getBoundingClientRect();
    const radius=e.pointerType==="touch"?16:9;
    const tx=Math.min(radius/rect.width,(r-l)/3), ty=Math.min(radius/rect.height,(b-t)/3);
    if(x<l-tx || x>r+tx || y<t-ty || y>b+ty)return "new";
    const horizontal=Math.abs(x-l)<=tx?"w":Math.abs(x-r)<=tx?"e":"";
    const vertical=Math.abs(y-t)<=ty?"n":Math.abs(y-b)<=ty?"s":"";
    return vertical+horizontal || (box?"move":"new");
  }
  const cursors={new:"crosshair",move:"move",n:"ns-resize",s:"ns-resize",w:"ew-resize",e:"ew-resize",nw:"nwse-resize",se:"nwse-resize",ne:"nesw-resize",sw:"nesw-resize"};
  function move(e){
    const [x,y]=point(e);
    if(!drag){img.style.cursor=cursors[hit(e,x,y)];return;}
    if(e.pointerId!==drag.id)return;
    const {kind,start,frame}=drag, dx=x-start[0],dy=y-start[1];
    let [l,t,r,b]=frame;
    if(kind==="new"){
      box=[Math.min(x,start[0]),Math.min(y,start[1]),Math.max(x,start[0]),Math.max(y,start[1])];
    }else if(kind==="move"){
      const mx=clamp(dx,-l,1-r),my=clamp(dy,-t,1-b);
      box=[l+mx,t+my,r+mx,b+my];
    }else{
      const minW=Math.min(r-l,1/img.naturalWidth),minH=Math.min(b-t,1/img.naturalHeight);
      if(kind.includes("w"))l=clamp(l+dx,0,r-minW);
      if(kind.includes("e"))r=clamp(r+dx,l+minW,1);
      if(kind.includes("n"))t=clamp(t+dy,0,b-minH);
      if(kind.includes("s"))b=clamp(b+dy,t+minH,1);
      box=[l,t,r,b];
    }
    draw();
  }
  img.onpointerdown=e=>{
    if(e.button!==0 || drag || !img.naturalWidth)return;
    e.preventDefault();img.setPointerCapture(e.pointerId);
    const start=point(e),kind=hit(e,...start);
    drag={id:e.pointerId,start,kind,frame:box || [0,0,1,1],original:box};
    img.style.cursor=cursors[kind];move(e);
  };
  img.onpointermove=move;
  img.onpointerup=e=>{if(drag?.id===e.pointerId){move(e);drag=null;}};
  img.onpointercancel=e=>{if(drag?.id===e.pointerId){box=drag.original;drag=null;draw();}};
  reset.onclick=()=>{box=null;draw();};apply.onclick=()=>{onApply(box,replacement?.value);dlg.close();};
  img.src=api.apiURL("/seedream-catalog/crop-preview?"+new URLSearchParams({folder,name}));
  try{await img.decode();draw();}catch{dlg.querySelector("p").textContent="Could not open "+name;reset.disabled=true;}
}
