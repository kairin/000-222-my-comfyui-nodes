export const presets = {
  "Visual reference":"Use {image} as a visual reference.",
  "Face and head":"Use {image} for the character’s face and head features.",
  "Hair":"Use {image} for the character’s hairstyle and hair color.",
  "Clothing":"Use {image} for the character’s clothing and accessories.",
  "Pose":"Use {image} for the character’s pose and body position.",
  "Scene layout":"Use {image} for the scene layout and framing.",
  "Lighting":"Use {image} for lighting and color."
};
export function rule(notes){
  return {wording:notes?.rule?.wording ?? presets["Visual reference"], contribution:notes?.rule?.contribution ?? "caption"};
}
export function phrase(wording,number){
  if(!wording.trim())throw Error("Enter a reference instruction for Image "+number+".");
  const tag="Image "+number;
  return wording.includes("{image}")?wording.replaceAll("{image}",tag):tag+" — "+wording;
}

export function sceneText(data,name){
  const id=data.photoNotes?.[name]?.scene;
  if(!id)return "";
  const title=data.sceneTitles?.[id]?.trim();
  return "Scene "+id+(title?" — "+title:"");
}
