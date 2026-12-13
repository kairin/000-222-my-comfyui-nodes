import {api} from "../../scripts/api.js";

export async function suggestPeople(detector,folder,filename,crop,signal){
  const graph={
    "1":{class_type:"SeedreamDetectorCrop",inputs:{folder,filename,crop:JSON.stringify(crop || null)}},
    "5":{class_type:"SeedreamPersonBoxSuggestions",inputs:{image:["1",0],detector}},
  };
  if(detector==="SAM3"){
    graph["2"]={class_type:"CheckpointLoaderSimple",inputs:{ckpt_name:"SAM 3.1/sam3.1_multiplex_fp16.safetensors"}};
    graph["3"]={class_type:"CLIPTextEncode",inputs:{clip:["2",1],text:"person:32"}};
    graph["4"]={class_type:"SAM3_Detect",inputs:{model:["2",0],conditioning:["3",0],image:["1",0],threshold:0.35,refine_iterations:0,individual_masks:false}};
    graph["5"].inputs.sam_boxes=["4",1];
  }
  const response=await api.fetchApi("/prompt",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt:graph,client_id:api.clientId}),signal});
  const queued=await response.json();
  if(!response.ok)throw Error(queued.error?.message || "Could not queue detection.");
  for(;;){
    signal.throwIfAborted();
    const response=await api.fetchApi("/history/"+queued.prompt_id,{signal,cache:"no-store"});
    if(!response.ok)throw Error("Could not read detection results.");
    const record=(await response.json())[queued.prompt_id];
    if(record){
      const result=record.outputs?.["5"]?.suggestions;
      if(Array.isArray(result))return result;
      const failure=record.status?.messages?.find(([kind])=>kind==="execution_error");
      throw Error(failure?.[1]?.exception_message || "Detection was interrupted.");
    }
    await new Promise(resolve=>setTimeout(resolve,800));
  }
}
