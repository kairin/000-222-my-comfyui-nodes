# Integrated workflow diagrams

Numbers identify nodes. Blue shapes show ports, amber diamonds show decisions, purple cylinders show loaders and green shapes show outputs. Each arrow represents one or more connections.

## 01  /  SDXL test

```mermaid
flowchart LR
  N88["88 · Spark Downscale Longest Side1536"]:::step
  N96[("96 · Checkpoint Loader Simple")]:::load
  N97["97 · CLIPText Encode"]:::step
  N98["98 · CLIPText Encode"]:::step
  N99["99 · Empty Latent Image"]:::step
  N100["100 · KSampler"]:::step
  N101["101 · VAEDecode"]:::step
  N102[["102 · Preview Image"]]:::out
  O0(["Out 0 · image"]):::port
  O1(["Out 1 · CLIP"]):::port
  I0(["In 0 · text"]):::port
  I1(["In 1 · text_1"]):::port
  I2(["In 2 · seed"]):::port
  N101 --> N88
  N96 --> N97
  N96 --> N98
  N96 --> N100
  N97 --> N100
  N98 --> N100
  N99 --> N100
  N100 --> N101
  N96 --> N101
  N88 --> N102
  N88 --> O0
  N96 --> O1
  I0 --> N97
  I1 --> N98
  I2 --> N100
  classDef step fill:#eef4ff,stroke:#4070a0,color:#122843,stroke-width:2px
  classDef load fill:#eee6ff,stroke:#8056bd,color:#122843,stroke-width:2px
  classDef decision fill:#fff0c4,stroke:#bd7600,color:#122843,stroke-width:2px
  classDef out fill:#d5f5e6,stroke:#148365,color:#122843,stroke-width:2px
  classDef port fill:#d7f2ff,stroke:#1880aa,color:#122843,stroke-width:2px
```

## 02  /  Ideogram 4.6

```mermaid
flowchart LR
  N103[("103 · UNETLoader")]:::load
  N104[("104 · VAELoader")]:::load
  N105["105 · Basic Guider"]:::step
  N106["106 · Random Noise"]:::step
  N107["107 · KSampler Select"]:::step
  N108["108 · Ideogram4 Scheduler"]:::step
  N109["109 · Empty Flux2 Latent Image"]:::step
  N110["110 · Sampler Custom Advanced"]:::step
  N111["111 · VAEDecode"]:::step
  N1["1 · Spark Text Encode"]:::step
  O0(["Out 0 · IMAGE"]):::port
  I0(["In 0 · seed"]):::port
  N103 --> N105
  N1 --> N105
  N106 --> N110
  N105 --> N110
  N107 --> N110
  N108 --> N110
  N109 --> N110
  N110 --> N111
  N104 --> N111
  N111 --> O0
  I0 --> N1
  classDef step fill:#eef4ff,stroke:#4070a0,color:#122843,stroke-width:2px
  classDef load fill:#eee6ff,stroke:#8056bd,color:#122843,stroke-width:2px
  classDef decision fill:#fff0c4,stroke:#bd7600,color:#122843,stroke-width:2px
  classDef out fill:#d5f5e6,stroke:#148365,color:#122843,stroke-width:2px
  classDef port fill:#d7f2ff,stroke:#1880aa,color:#122843,stroke-width:2px
```

## 03  /  Review and export

```mermaid
flowchart LR
  N67["67 · Anatomy Folder Image"]:::step
  N68["68 · Anatomy Folder Review"]:::step
  N69["69 · Subject Approval Dashboard"]:::step
  N70["70 · Subject Candidate Plan"]:::step
  N71[["71 · Subject Dataset Export"]]:::out
  N72[("72 · Subject Dataset Load")]:::load
  N73["73 · Subject Dataset Review"]:::step
  N74["74 · Subject Review Nude Net"]:::step
  N75["75 · Subject Review Scale Box"]:::step
  N76{"76 · Subject Review Select"}:::decision
  N77["77 · Subject Review Compare"]:::step
  N122[["122 · Preview Any"]]:::out
  N123[["123 · Preview Any"]]:::out
  N124[["124 · Preview Any"]]:::out
  N157["157 · Primitive String Multiline"]:::step
  N158["158 · Primitive String Multiline"]:::step
  N159["159 · Primitive String Multiline"]:::step
  N160["160 · Primitive String Multiline"]:::step
  N114["114 · Solid Mask"]:::step
  O0(["Out 0 · preview"]):::port
  O1(["Out 1 · prompt"]):::port
  O2(["Out 2 · scene_boxes"]):::port
  O3(["Out 3 · MASK"]):::port
  I0(["In 0 · seed"]):::port
  N67 --> N68
  N160 --> N70
  N72 --> N71
  N76 --> N71
  N75 --> N71
  N157 --> N71
  N158 --> N71
  N159 --> N71
  N72 --> N73
  N114 --> N73
  N157 --> N73
  N73 --> N74
  N76 --> N75
  N72 --> N75
  N73 --> N75
  N74 --> N76
  N114 --> N76
  N77 --> N122
  N68 --> N123
  N73 --> N124
  N68 --> O0
  N70 --> O1
  N76 --> O2
  N114 --> O3
  I0 --> N70
  classDef step fill:#eef4ff,stroke:#4070a0,color:#122843,stroke-width:2px
  classDef load fill:#eee6ff,stroke:#8056bd,color:#122843,stroke-width:2px
  classDef decision fill:#fff0c4,stroke:#bd7600,color:#122843,stroke-width:2px
  classDef out fill:#d5f5e6,stroke:#148365,color:#122843,stroke-width:2px
  classDef port fill:#d7f2ff,stroke:#1880aa,color:#122843,stroke-width:2px
```

## 04  /  Language and LoRA

```mermaid
flowchart LR
  N2[("2 · CLIPLoader GGUFDynamic VRAM")]:::load
  N3["3 · Llama Cpp Benchmark Control"]:::step
  N4["4 · Llama Cpp Benchmark Report"]:::step
  N5["5 · Llama Cpp Chat"]:::step
  N6["6 · Llama Cpp Image Names"]:::step
  N7["7 · Llama Cpp Krea Row Prompt"]:::step
  N8["8 · Llama Cpp Model Timing"]:::step
  N10["10 · Llama Cpp Image Prompt Action"]:::step
  N11["11 · Llama Prompt Presets"]:::step
  N12["12 · Spark Llama Model"]:::step
  N13["13 · Spark Llama Rewrite"]:::step
  N14["14 · Spark Llama Server"]:::step
  N15["15 · Spark Llama Status"]:::step
  N16["16 · Krea Describe Five Images"]:::step
  N17["17 · Krea Local Prompt"]:::step
  N18["18 · Spark Vision Benchmark"]:::step
  N19["19 · Spark Vision Benchmark Scores"]:::step
  N92["92 · Spark Select Lora Triggers"]:::step
  N93["93 · Spark Lora Metadata Tags"]:::step
  N94["94 · Linked Checklist"]:::step
  N116[["116 · Preview Any"]]:::out
  N117[["117 · Preview Any"]]:::out
  N126[["126 · Preview Any"]]:::out
  N127["127 · Primitive String Multiline"]:::step
  N150["150 · Llama Cpp Chat"]:::step
  N151["151 · Llama Cpp Chat"]:::step
  N152["152 · Llama Cpp Chat"]:::step
  N115["115 · CLIPText Encode"]:::step
  O0(["Out 0 · response"]):::port
  O1(["Out 1 · prompt"]):::port
  I0(["In 0 · image"]):::port
  I1(["In 1 · prompt"]):::port
  I2(["In 2 · clip"]):::port
  I3(["In 3 · text"]):::port
  N5 --> N4
  N150 --> N4
  N151 --> N4
  N152 --> N4
  N11 --> N5
  N3 --> N5
  N3 --> N6
  N5 --> N7
  N5 --> N8
  N14 --> N13
  N12 --> N13
  N11 --> N13
  N13 --> N15
  N18 --> N19
  N5 --> N92
  N127 --> N92
  N127 --> N93
  N4 --> N116
  N92 --> N117
  N93 --> N126
  N11 --> N150
  N3 --> N150
  N11 --> N151
  N3 --> N151
  N11 --> N152
  N3 --> N152
  N2 --> N115
  N5 --> O0
  N11 --> O1
  I0 --> N10
  I0 --> N16
  I0 --> N17
  I1 --> N13
  I2 --> N92
  I3 --> N115
  classDef step fill:#eef4ff,stroke:#4070a0,color:#122843,stroke-width:2px
  classDef load fill:#eee6ff,stroke:#8056bd,color:#122843,stroke-width:2px
  classDef decision fill:#fff0c4,stroke:#bd7600,color:#122843,stroke-width:2px
  classDef out fill:#d5f5e6,stroke:#148365,color:#122843,stroke-width:2px
  classDef port fill:#d7f2ff,stroke:#1880aa,color:#122843,stroke-width:2px
```

## 05  /  References

```mermaid
flowchart LR
  N20["20 · Seedream Apply Captioned References"]:::step
  N21["21 · Seedream Body Pose References"]:::step
  N22["22 · Seedream Caption Review"]:::step
  N23["23 · Seedream Caption Slots"]:::step
  N25["25 · Seedream Collect Captions"]:::step
  N27["27 · Seedream Confirmed Catalog"]:::step
  N28["28 · Seedream Consolidate"]:::step
  N30["30 · Seedream Final Request"]:::step
  N31["31 · Seedream Llama Chat"]:::step
  N35["35 · Seedream Role Chat"]:::step
  N41["41 · Seedream Thumbnail Roles"]:::step
  N42["42 · Seedream Reference Map"]:::step
  N131["131 · Primitive Int"]:::step
  N132["132 · Seedream Role Chat"]:::step
  N134["134 · Seedream Role Chat"]:::step
  N136["136 · Seedream Role Chat"]:::step
  N138["138 · Seedream Role Chat"]:::step
  N140["140 · Seedream Role Chat"]:::step
  N142["142 · Seedream Role Chat"]:::step
  N144["144 · Seedream Role Chat"]:::step
  N146["146 · Seedream Role Chat"]:::step
  N148["148 · Seedream Role Chat"]:::step
  N129[("129 · SAM3 DBody Loader")]:::load
  O0(["Out 0 · selected_images"]):::port
  O1(["Out 1 · prompt"]):::port
  O2(["Out 2 · image_1"]):::port
  O3(["Out 3 · image_2"]):::port
  O4(["Out 4 · reference_images"]):::port
  I0(["In 0 · request"]):::port
  I1(["In 1 · reference_images"]):::port
  N41 --> N20
  N22 --> N20
  N131 --> N20
  N41 --> N21
  N129 --> N21
  N21 --> N22
  N25 --> N22
  N21 --> N23
  N41 --> N23
  N35 --> N25
  N132 --> N25
  N134 --> N25
  N136 --> N25
  N138 --> N25
  N140 --> N25
  N142 --> N25
  N144 --> N25
  N146 --> N25
  N148 --> N25
  N41 --> N28
  N22 --> N28
  N21 --> N28
  N41 --> N30
  N28 --> N30
  N131 --> N30
  N21 --> N31
  N23 --> N35
  N27 --> N41
  N23 --> N132
  N23 --> N134
  N23 --> N136
  N23 --> N138
  N23 --> N140
  N23 --> N142
  N23 --> N144
  N23 --> N146
  N23 --> N148
  N27 --> O0
  N30 --> O1
  N30 --> O2
  N30 --> O3
  N42 --> O4
  I0 --> N42
  I1 --> N42
  classDef step fill:#eef4ff,stroke:#4070a0,color:#122843,stroke-width:2px
  classDef load fill:#eee6ff,stroke:#8056bd,color:#122843,stroke-width:2px
  classDef decision fill:#fff0c4,stroke:#bd7600,color:#122843,stroke-width:2px
  classDef out fill:#d5f5e6,stroke:#148365,color:#122843,stroke-width:2px
  classDef port fill:#d7f2ff,stroke:#1880aa,color:#122843,stroke-width:2px
```

## 06  /  Provider routing

Open the [Seedream 5.5 example](seedream-provider.json). Inside the subgraph,
select the billing account on Branch. Enable the group and preview only when
you accept the charge. Both are muted by default.

```mermaid
flowchart LR
 I[/Prompt and optional images/] --> B{Billing account}
 B -->|Comfy credits| C[[Comfy Partner Node]]
 B -->|Own account| D[[Direct BytePlus API]]
 C --> E([Seedream 5.5])
 D --> E
 E --> F[/RGB and RGBA/]
 classDef bill fill:#fff2cc,stroke:#ad7913
 classDef route fill:#daf0ff,stroke:#326596
 class B bill
 class C,D route
```

Branch requests only the selected provider. Connect previews and savers to
the group outputs. A preview directly on a provider can incur a separate charge.
There is no automatic fallback. The Comfy route uses the native Partner Node.
The direct route requires Spark Ark Image Generate and a server-side BytePlus key.
Both receive the same prompt and optional references. Set size and watermark
on each provider separately. Ark uses the seed for local reruns by default. See the [reference sheet guide](seedream.md) for experimental seed forwarding.

### Seedream 5.5 API reference for Comfy Router

For a direct Router integration, use the [Seedream 5.5 request and response schema](https://docs.comfy.org/development/comfy-router/models/byteplus/seedream-5-5-261028/code).
The example workflow above still uses the native Partner Node.

- Send the request to `POST https://api.comfy.org/v2/models/byteplus/seedream-5-5-261028`.
  The path selects the model. Omit `model` from the Router body.
- Set `image` to one accessible HTTPS URL or Base64 data URI for the composite.
  A private LAN address cannot serve the remote provider. Keep signed URLs
  out of workflow files, logs and PNG metadata. Allow time for queued retrieval.
- Put the edit instructions and region coordinates in `prompt`. Leave
  `layer_decomposition` off for a single edited image. The response field
  `bounding_box` describes output layers.
- Use a fresh idempotency key for each new generation. For a retry of the
  same request, preserve the original key and body, including the URL.
- Check `usage.input_images` when available to verify that the provider counted
  one reference. URL reuse can reduce transfer time. It does not establish a
  billing discount.

The [100 MiB request limit](https://docs.comfy.org/development/comfy-router/limitations#request-bodies-are-capped)
includes inline Base64. For URL input, only the URL and other JSON fields count
toward that limit. The provider still applies its own image limits.

## 07  /  Caption editor

```mermaid
flowchart LR
  N46[["46 · Spark Caption Canvas Preview"]]:::out
  N47["47 · Spark Caption Effective Prompt"]:::step
  N48["48 · Spark Caption Evidence"]:::step
  N49["49 · Spark Caption Placeholder Values"]:::step
  N50[["50 · Spark Caption Run Results"]]:::out
  N51["51 · Spark Caption Template Editor"]:::step
  N52["52 · Spark Caption Template Studio"]:::step
  N53[("53 · Spark Caption Vision Loader")]:::load
  N54["54 · Spark Caption Word Review"]:::step
  N55["55 · Spark Caption Wording Rules"]:::step
  N57[("57 · Spark First Caption Vision Loader")]:::load
  N59["59 · Spark Folder Photo Prompts"]:::step
  N61[("61 · Spark Prompt Enhancer Loader")]:::load
  N63["63 · Spark Write Edit Prompt"]:::step
  N119[["119 · Preview Any"]]:::out
  N59 --> N46
  N52 --> N47
  N59 --> N50
  N49 --> N52
  N55 --> N52
  N51 --> N52
  N59 --> N54
  N57 --> N59
  N52 --> N59
  N53 --> N59
  N48 --> N59
  N61 --> N63
  N52 --> N63
  N59 --> N119
  classDef step fill:#eef4ff,stroke:#4070a0,color:#122843,stroke-width:2px
  classDef load fill:#eee6ff,stroke:#8056bd,color:#122843,stroke-width:2px
  classDef decision fill:#fff0c4,stroke:#bd7600,color:#122843,stroke-width:2px
  classDef out fill:#d5f5e6,stroke:#148365,color:#122843,stroke-width:2px
  classDef port fill:#d7f2ff,stroke:#1880aa,color:#122843,stroke-width:2px
```

## 08  /  Studies and folders

```mermaid
flowchart LR
  N26["26 · Seedream Composite Edit Tracks"]:::step
  N29["29 · Seedream Edit Tracks"]:::step
  N36["36 · Seedream Studies Assemble"]:::step
  N37["37 · Seedream Studies Caption"]:::step
  N38["38 · Seedream Studies Models"]:::step
  N39["39 · Seedream Studies Photos"]:::step
  N40["40 · Seedream Studies Run Controls"]:::step
  N64["64 · Photo Folder Organizer"]:::step
  N65[("65 · Photo Organizer Dino Loader")]:::load
  N66["66 · Photo Organizer Progress"]:::step
  N120[["120 · Preview Any"]]:::out
  N133["133 · Seedream Studies Caption"]:::step
  N135["135 · Seedream Studies Caption"]:::step
  N137["137 · Seedream Studies Caption"]:::step
  N139["139 · Seedream Studies Caption"]:::step
  N141["141 · Seedream Studies Caption"]:::step
  N143["143 · Seedream Studies Caption"]:::step
  N145["145 · Seedream Studies Caption"]:::step
  N147["147 · Seedream Studies Caption"]:::step
  N149["149 · Seedream Studies Caption"]:::step
  O0(["Out 0 · contact_sheet"]):::port
  I0(["In 0 · base_1"]):::port
  I1(["In 1 · base_folder"]):::port
  N40 --> N29
  N38 --> N36
  N37 --> N36
  N133 --> N36
  N135 --> N36
  N137 --> N36
  N139 --> N36
  N141 --> N36
  N143 --> N36
  N145 --> N36
  N147 --> N36
  N149 --> N36
  N39 --> N37
  N38 --> N37
  N36 --> N40
  N65 --> N64
  N64 --> N66
  N36 --> N120
  N39 --> N133
  N38 --> N133
  N39 --> N135
  N38 --> N135
  N39 --> N137
  N38 --> N137
  N39 --> N139
  N38 --> N139
  N39 --> N141
  N38 --> N141
  N39 --> N143
  N38 --> N143
  N39 --> N145
  N38 --> N145
  N39 --> N147
  N38 --> N147
  N39 --> N149
  N38 --> N149
  N64 --> O0
  I0 --> N26
  I0 --> N29
  I1 --> N26
  I1 --> N29
  I1 --> N36
  I1 --> N37
  I1 --> N39
  I1 --> N133
  I1 --> N135
  I1 --> N137
  I1 --> N139
  I1 --> N141
  I1 --> N143
  I1 --> N145
  I1 --> N147
  I1 --> N149
  classDef step fill:#eef4ff,stroke:#4070a0,color:#122843,stroke-width:2px
  classDef load fill:#eee6ff,stroke:#8056bd,color:#122843,stroke-width:2px
  classDef decision fill:#fff0c4,stroke:#bd7600,color:#122843,stroke-width:2px
  classDef out fill:#d5f5e6,stroke:#148365,color:#122843,stroke-width:2px
  classDef port fill:#d7f2ff,stroke:#1880aa,color:#122843,stroke-width:2px
```

## 09  /  Geometry and pose

```mermaid
flowchart LR
  N44["44 · Spark Any Paint Grow Mask"]:::step
  N45["45 · Spark Any Paint Working Image"]:::step
  N56["56 · Spark Checked Any Paint Prepare"]:::step
  N58["58 · Spark Folder Kandinsky Upscale"]:::step
  N60[["60 · Spark Kandinsky Batch Results"]]:::out
  N62["62 · Spark SAMCoordinates"]:::step
  N78["78 · Locate All Placement Candidates"]:::step
  N79["79 · Placement Masks"]:::step
  N80["80 · Locate Anything Pair Boxes"]:::step
  N81{"81 · Locate Select Pair Mask"}:::decision
  N82["82 · Depth Anything V2 Analysis"]:::step
  N83["83 · Depth Anything V3"]:::step
  N84["84 · Download And Load Depth Anything V3 Model"]:::step
  N85["85 · Magos Open Pose Sequence"]:::step
  N86["86 · Magos Photo Timeline"]:::step
  N87["87 · Llama Pose Motion"]:::step
  N112[("112 · Kandinsky Image SR2 Loader")]:::load
  N113[("113 · VAELoader")]:::load
  N121[["121 · Preview Any"]]:::out
  N130["130 · Openpose Preprocessor"]:::step
  N155["155 · Primitive String Multiline"]:::step
  N156["156 · Primitive String Multiline"]:::step
  O0(["Out 0 · semantic_reference"]):::port
  O1(["Out 1 · depth"]):::port
  O2(["Out 2 · ordered_guides"]):::port
  I0(["In 0 · mask"]):::port
  I1(["In 1 · image"]):::port
  I2(["In 2 · plan"]):::port
  N45 --> N56
  N44 --> N56
  N112 --> N58
  N113 --> N58
  N58 --> N60
  N45 --> N62
  N155 --> N62
  N156 --> N62
  N85 --> N79
  N79 --> N81
  N84 --> N83
  N130 --> N85
  N86 --> N85
  N130 --> N86
  N86 --> N87
  N87 --> N121
  N56 --> O0
  N82 --> O1
  N85 --> O2
  I0 --> N44
  I0 --> N79
  I1 --> N45
  I1 --> N78
  I1 --> N79
  I1 --> N80
  I1 --> N82
  I1 --> N83
  I1 --> N86
  I1 --> N130
  I2 --> N87
  classDef step fill:#eef4ff,stroke:#4070a0,color:#122843,stroke-width:2px
  classDef load fill:#eee6ff,stroke:#8056bd,color:#122843,stroke-width:2px
  classDef decision fill:#fff0c4,stroke:#bd7600,color:#122843,stroke-width:2px
  classDef out fill:#d5f5e6,stroke:#148365,color:#122843,stroke-width:2px
  classDef port fill:#d7f2ff,stroke:#1880aa,color:#122843,stroke-width:2px
```

## 10  /  Image Output

Follow green for the default SDXL route. Blue shows other inputs. Orange marks missing metadata.

Enable Branch 95 and Save Image 90. Install ComfyUI-SeeSee-Civitai-Metadata. Auto checks nonempty values. A manual profile skips the Auto decision.

```mermaid
flowchart TD
  A["0 · Seedream RGB     /     1 · Seedream RGBA<br/>2 · Contact Sheet     /     3 · Mask Preparation<br/>4 · Pose     /     5 · Ideogram"]:::port
  B(["6 · SDXL Test<br/>Selected by default"]):::live
  C["7 · Depth<br/>8 · Anatomy     /     9 · Subject"]:::port
  A --> S
  B ==> S
  C --> S
  S[["01   ·   Branch 95 sends one image route<br/>to Save Image 90"]]:::live
  S ==> P{"02   ·   Auto<br/>Values supplied?"}:::ask
  P ==>|Image only · current| D["Civitai<br/>Use traced prompts and settings<br/>Prefix · Library_Test"]:::live
  P -->|Some optional values| E["First match wins, in this order<br/>1   Refiner text or caption report → Two-pass<br/>2   Prompt enhancer → Krea<br/>3   Model or generated text or generation prompt → llama.cpp<br/>4   Catalog prefix → Seedream catalog<br/>5   Otherwise → Civitai"]:::step
  P -->|All values supplied| F["Two-pass wins · SDXL Test falls back<br/>Supplied prompts take priority<br/>Catalog prefix overrides the file prefix"]:::step
  D ==> T
  E --> T
  F --> T
  T[["03   ·   Trace the selected path in the execution graph<br/>Read available model, prompts, seed, steps, CFG and sampler"]]:::live
  T ==> U["Standard trace · one clear image path<br/>Default SDXL Test has one sampler"]:::live
  T --> V["Two-pass needs two traceable samplers<br/>Each needs model, seed, steps and CFG<br/>If incomplete, warn and try standard tracing"]:::step
  T --> W["Krea and llama.cpp use their helpers<br/>Catalog uses standard tracing"]:::step
  U ==> X
  V --> X
  W --> X
  X{"Usable record after<br/>standard fallback?"}:::ask
  X ==>|Yes| Y["04   ·   Check each pass for enabled LoRAs<br/>Append detected names and available model and CLIP<br/>strengths to the positive prompt when traceable"]:::live
  X -->|No| Z["Sampler unavailable · warn in details<br/>Keep image size,<br/>mark Steps 0 and omit the LoRA list"]:::warn
  Y ==> O
  Z --> O
  O[("05   ·   Save one PNG per image<br/>embed_workflow adds the graph · --disable-metadata writes image only<br/>Check details for profile, paths, size and warnings")]:::live
  classDef port fill:#edf4fb,stroke:#7594b2,color:#203f60
  classDef live fill:#d6f6ec,stroke:#007c67,color:#06483c,stroke-width:2px
  classDef step fill:#e8efff,stroke:#5077b1,color:#163a68
  classDef ask fill:#fff1c9,stroke:#c28814,color:#553600,stroke-width:2px
  classDef warn fill:#ffebe4,stroke:#c16140,color:#772f1a
```

Additional links can run upstream nodes. The positive prompt uses positive_prompt, then generation_prompt, then generated_text. The saver can include prompt_enhancer, caption_report and llama.cpp metadata even when Two-pass wins. A catalog prefix overrides the file prefix in every profile.
