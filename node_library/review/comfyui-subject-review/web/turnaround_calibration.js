// Source-bound turnaround calibration. The caller supplies an API-format graph
// containing LoadImage, SAM3DBody_Predict, BuildPoseFile (openpose GLB only),
// and Preview3D, plus the Preview3D target ID. No body mesh may be exported.
const ANGLES = [0, 45, 90, 135, 180, 225, 270, 315];
const hex = bytes => Array.from(bytes, x => x.toString(16).padStart(2, '0')).join('');
async function digest(data) { return hex(new Uint8Array(await crypto.subtle.digest('SHA-256', data))); }
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

export function pruneToTargets(graph, targets) {
    const keep = new Set();
    function visit(id) {
        id = String(id); if (keep.has(id)) return;
        const node = graph[id]; if (!node) throw new Error(`Missing workflow node ${id}`);
        keep.add(id);
        for (const value of Object.values(node.inputs || {}))
            if (Array.isArray(value) && value.length === 2 && typeof value[1] === 'number' && graph[String(value[0])]) visit(value[0]);
    }
    targets.forEach(visit);
    return Object.fromEntries([...keep].map(id => [id, structuredClone(graph[id])]));
}

export function profileFromOpenPoseGLB(buffer) {
    const view = new DataView(buffer);
    if (view.byteLength < 20 || view.getUint32(0,true) !== 0x46546c67 || view.getUint32(4,true) !== 2) throw new Error('Invalid GLB header');
    const length = view.getUint32(12,true);
    if (view.getUint32(16,true) !== 0x4e4f534a || 20 + length > view.byteLength) throw new Error('Invalid GLB JSON chunk');
    const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,20,length)).trim());
    const nodes = new Map((gltf.nodes || []).filter(n => n.name?.startsWith('openpose_') && Array.isArray(n.translation)).map(n => [n.name.slice(9),n.translation]));
    function joint(name) { const p=nodes.get(name); if (!p || p.length!==3 || !p.every(Number.isFinite)) throw new Error(`Missing fitted joint ${name}`); return p; }
    const distance=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
    const d=(a,b)=>distance(joint(a),joint(b));
    const pair=(a,b)=>(d('L'+a,'L'+b)+d('R'+a,'R'+b))/2;
    const pelvis=joint('LHip').map((v,i)=>(v+joint('RHip')[i])/2);
    const values={shoulder_width:d('LShoulder','RShoulder'),hip_width:d('LHip','RHip'),torso:distance(joint('Neck'),pelvis),upper_arm:pair('Shoulder','Elbow'),lower_arm:pair('Elbow','Wrist'),thigh:pair('Hip','Knee'),shin:pair('Knee','Ankle'),head_neck:.25,foot:.20};
    if (Object.values(values).some(v=>!Number.isFinite(v)||v<=0)) throw new Error('Invalid fitted proportions');
    return {method:'SAM3D OpenPose 3-D fit; bilateral means; orthographic projection',lengths:Object.fromEntries(Object.entries(values).map(([key,value])=>[key,{value,status:'uncertain',basis:['head_neck','foot'].includes(key)?'assumed; crown and toes unavailable in OpenPose-18':'fitted joint distance; crop visibility unverified'}]))};
}

export function drawGuide(canvas, profile, angle) {
    canvas.width=768; canvas.height=1024;
    const ctx=canvas.getContext('2d'); ctx.fillStyle='#000';ctx.fillRect(0,0,768,1024);
    const v=Object.fromEntries(Object.entries(profile.lengths).map(([k,x])=>[k,x.value]));
    const hip=v.shin+v.thigh+.070, neck=hip+v.torso, height=neck+v.head_neck, unit=870/height, s=v.shoulder_width/2, h=v.hip_width/2, ankle=.070, knee=ankle+v.shin;
    const p={neck:[0,neck,0],nose:[0,neck+.16,.085],eyeL:[-.032,neck+.185,.072],eyeR:[.032,neck+.185,.072],earL:[-.075,neck+.17,.015],earR:[.075,neck+.17,.015],shL:[-s,neck-.026,0],shR:[s,neck-.026,0],elL:[-s-.035,neck-.026-v.upper_arm,0],elR:[s+.035,neck-.026-v.upper_arm,0],wrL:[-s-.047,neck-.026-v.upper_arm-v.lower_arm,0],wrR:[s+.047,neck-.026-v.upper_arm-v.lower_arm,0],hipL:[-h,hip,0],hipR:[h,hip,0],kneL:[-h,knee,0],kneR:[h,knee,0],ankL:[-h,ankle,0],ankR:[h,ankle,0],toeL:[-h,.015,v.foot],toeR:[h,.015,v.foot]};
    const limbs=[['neck','shR','#ff0000'],['neck','shL','#ff5500'],['shR','elR','#ffaa00'],['elR','wrR','#ffff00'],['shL','elL','#aaff00'],['elL','wrL','#55ff00'],['neck','hipR','#00ff00'],['hipR','kneR','#00ff55'],['kneR','ankR','#00ffaa'],['neck','hipL','#00ffff'],['hipL','kneL','#00aaff'],['kneL','ankL','#0055ff'],['neck','nose','#0000ff'],['nose','eyeR','#5500ff'],['eyeR','earR','#aa00ff'],['nose','eyeL','#ff00ff'],['eyeL','earL','#ff00aa'],['ankR','toeR','#00ffaa'],['ankL','toeL','#0055ff']];
    const c=Math.cos(angle*Math.PI/180),u=Math.sin(angle*Math.PI/180),face=new Set(['nose','eyeL','eyeR','earL','earR']);
    const project=k=>[Math.round(384+(p[k][0]*c+p[k][2]*u)*unit),Math.round(958-p[k][1]*unit)];
    for (const [a,b,color] of limbs) {
        if(c<-.15&&(face.has(a)||face.has(b)))continue;
        if(Math.abs(c)<.16&&((['eyeR','earR'].includes(b)&&u>0)||(['eyeL','earL'].includes(b)&&u<0)))continue;
        const [x1,y1]=project(a),[x2,y2]=project(b);ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=9;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();
        for(const [x,y] of [[x1,y1],[x2,y2]]){ctx.beginPath();ctx.arc(x,y,5,0,2*Math.PI);ctx.fill();}
    }
}

function inputName(value) { return String(value||'').replace(/\s*\[input\]$/,''); }
function assertSkeletonOnly(graph, targets) {
    if(targets.length!==1 || graph[targets[0]]?.class_type!=='Preview3D')throw new Error('One skeleton Preview3D target is required');
    const buildId=graph[targets[0]].inputs?.model_file?.[0], build=graph[buildId];
    const i=build?.inputs||{};
    if(build?.class_type!=='BuildPoseFile'||i.format!=='glb'||i['format.mesh_style']!=='openpose'||i['format.mesh_style.include_hands']!==false||i['format.mesh_style.face_style']!=='disabled')throw new Error('Export must be OpenPose-only GLB without face or hands');
}
async function sourceDigest(api, source) {
    const name=inputName(source), parts=name.split('/'), filename=parts.pop();
    if(!filename)throw new Error('Source image is missing');
    const response=await api.fetchApi('/view?'+new URLSearchParams({filename,subfolder:parts.join('/'),type:'input',_ : String(Date.now())}),{cache:'no-store'});
    if(!response.ok)throw new Error('Cannot read source image');
    const bitmap=await createImageBitmap(await response.blob());
    try { const canvas=document.createElement('canvas');canvas.width=bitmap.width;canvas.height=bitmap.height;const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(bitmap,0,0);const rgba=ctx.getImageData(0,0,canvas.width,canvas.height).data;const bytes=new Uint8Array(8+rgba.length);const view=new DataView(bytes.buffer);view.setUint32(0,canvas.width);view.setUint32(4,canvas.height);bytes.set(rgba,8);return await digest(bytes); } finally {bitmap.close();}
}
// Invoke immediately before using previously returned guide paths.
export async function verifyCurrentTurnaroundSource({api,workflow,sourceNode,sourceHash,assertCurrent}) {
    if(typeof assertCurrent!=='function'||!sourceHash)throw new Error('A source hash and context guard are required');
    const graph=workflow.output||workflow, sourceId=String(sourceNode), node=graph[sourceId];
    if(node?.class_type!=='LoadImage')throw new Error('Source must be a LoadImage node');
    const sourceName=inputName(node.inputs?.image), hash=await sourceDigest(api,sourceName);
    if(hash!==sourceHash)throw new Error('Source pixels changed since turnaround calibration');
    const context={sourceNode:sourceId,sourceName,sourceHash:hash}; await assertCurrent(context);
    return context;
}
async function blobFromCanvas(canvas) { return new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(new Error('Could not encode guide')),'image/png')); }

// workflow: API-format prompt or {output: prompt}; fitTargets: [Preview3D ID].
// sourceNode: LoadImage ID. mapNodes is optional angle->node ID metadata only;
// caller updates its graph after this function returns successfully.
// assertCurrent(context) must throw if source/graph/approval context has changed.
export async function prepareTurnaroundGuides({api,workflow,sourceNode,fitTargets,mapNodes={},assertCurrent}) {
    if(typeof assertCurrent!=='function')throw new Error('A source-context guard is required');
    const graph=workflow.output||workflow, targets=fitTargets.map(String), sourceId=String(sourceNode);
    const prompt=pruneToTargets(graph,targets); assertSkeletonOnly(prompt,targets);
    const source=prompt[sourceId]; if(source?.class_type!=='LoadImage')throw new Error('Source must be a LoadImage node in the fit graph');
    if(Object.entries(prompt).filter(([,n])=>n.class_type==='LoadImage').some(([id])=>id!==sourceId)) throw new Error('Skeleton graph must have exactly one source image');
    const build=prompt[prompt[targets[0]].inputs.model_file[0]]; const pose=prompt[build.inputs?.pose_data?.[0]];
    if(pose?.class_type!=='SAM3DBody_Predict')throw new Error('Skeleton must use the source SAM3D fit');
    const poseGraph=pruneToTargets(prompt,[build.inputs.pose_data[0]]);
    if(!poseGraph[sourceId])throw new Error('SAM3D fit is not connected to the selected source');
    const initialName=inputName(source.inputs.image); const hash=await sourceDigest(api,initialName);
    const context={sourceNode:sourceId,sourceName:initialName,sourceHash:hash}; await assertCurrent(context);
    const queued=await api.fetchApi('/prompt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({client_id:api.clientId,prompt,partial_execution_targets:targets})});
    const job=await queued.json();if(!queued.ok||!job.prompt_id)throw new Error(job.error?.message||'Could not queue skeleton export');
    let entry;
    for(let n=0;n<7200;n++){await assertCurrent(context);const res=await api.fetchApi('/history/'+encodeURIComponent(job.prompt_id));if(!res.ok)throw new Error('Could not read skeleton job');entry=(await res.json())[job.prompt_id];if(entry)break;await delay(2500);}
    if(!entry)throw new Error('Skeleton export timed out');if(entry.status?.status_str!=='success')throw new Error('Skeleton export failed');
    const filename=entry.outputs?.[targets[0]]?.result?.[0];if(typeof filename!=='string'||!filename.endsWith('.glb')||filename.includes('/')||filename.includes('..'))throw new Error('Skeleton export returned no safe GLB filename');
    const result=await api.fetchApi('/view?'+new URLSearchParams({filename,type:'output'}));if(!result.ok)throw new Error('Cannot fetch skeleton GLB');
    const glb=await result.arrayBuffer(),profile=profileFromOpenPoseGLB(glb),fitHash=await digest(glb);
    if(inputName(graph[sourceId]?.inputs?.image)!==initialName||await sourceDigest(api,initialName)!==hash)throw new Error('Source image changed during calibration');
    await assertCurrent(context);
    const prefix=`turnaround-${hash.slice(0,12)}-${fitHash.slice(0,12)}-${crypto.randomUUID().slice(0,8)}`;
    const paths={};
    for(const angle of ANGLES){
        await assertCurrent(context);const canvas=document.createElement('canvas');drawGuide(canvas,profile,angle);const blob=await blobFromCanvas(canvas);const name=`${prefix}-${String(angle).padStart(3,'0')}.png`;
        const form=new FormData();form.append('image',blob,name);form.append('type','input');form.append('subfolder','comfy-neutral');form.append('overwrite','false');
        const response=await api.fetchApi('/upload/image',{method:'POST',body:form});if(!response.ok)throw new Error(`Could not upload ${angle}° guide`);
        const saved=await response.json();if(!saved.name)throw new Error('Guide upload returned no name');paths[angle]=[saved.subfolder,saved.name].filter(Boolean).join('/');
    }
    if(inputName(graph[sourceId]?.inputs?.image)!==initialName||await sourceDigest(api,initialName)!==hash)throw new Error('Source image changed during guide upload');
    await assertCurrent(context);
    return {paths,profile,job:job.prompt_id,sourceHash:hash,fitHash,mapNodes};
}
