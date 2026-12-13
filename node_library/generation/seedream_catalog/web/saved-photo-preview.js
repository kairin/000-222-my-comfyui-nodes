import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";

app.registerExtension({
  name:"seedream.saved.photo.preview",
  beforeRegisterNodeDef(cls,def){
    if(def.name!=="PreviewAny")return;
    const configure=cls.prototype.onConfigure;
    const executed=cls.prototype.onExecuted;
    function display(node,paths){
      if(!node.properties?.seedream_saved_photo_preview)return;
      if(!node.savedPhotoPanel){
        const panel=document.createElement("div");
        panel.style.cssText="height:100%;width:100%;overflow:auto;text-align:center";
        node.savedPhotoPanel=panel;
        node.addDOMWidget("saved_photographs","custom",panel,{serialize:false,hideOnZoom:false,getMinHeight:()=>240});
      }
      const panel=node.savedPhotoPanel;
      panel.replaceChildren();
      if(!Array.isArray(paths))return;
      const files=paths.filter(p=>typeof p==="string" && p.endsWith(".png") && !p.split("/").includes(".."));
      for(const path of files){
        const parts=path.split("/");
        const params=new URLSearchParams({filename:parts.pop(),subfolder:parts.join("/"),type:"output"});
        const link=document.createElement("a");
        link.href=api.apiURL("/view?"+params);link.target="_blank";link.rel="noopener";
        link.title="Open full-resolution photograph";
        const img=new Image();img.src=link.href;img.alt=path;img.style.cssText="display:block;width:100%;height:auto;object-fit:contain";
        link.append(img);panel.append(link);
      }
      node.properties.seedream_saved_paths=files;
    }
    cls.prototype.onConfigure=function(info){
      const result=configure?.call(this,info);
      display(this,this.properties?.seedream_saved_paths);
      return result;
    };
    cls.prototype.onExecuted=function(message){
      const result=executed?.call(this,message);
      if(message.text)display(this,message.text);
      return result;
    };
  }
});
