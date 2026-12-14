from build import *

MODEL = 'qwen3-vl-8b-abliterated-q4'
PHOTO = 'photo.png'
ANAT = 'reference.png'

# ---------------- Models ----------------
n('unet', 'UNETLoader', 'Ideogram 4.6 diffusion model', (0, 100), (360, 90), {'unet_name': 'ideogram_4.6_bf16.safetensors', 'weight_dtype': 'default'})
n('clip', 'CLIPLoader', 'Qwen3-VL encoder (NAS)', (0, 250), (360, 110), {'clip_name': 'qwen3vl_8b_int8_convrot.safetensors', 'type': 'ideogram4', 'device': 'default'})
n('vae', 'VAELoader', 'FLUX.2 VAE', (0, 420), (360, 80), {'vae_name': 'flux2-vae.safetensors'})
n('sam', 'CheckpointLoaderSimple', 'SAM 3.1 detector', (0, 560), (360, 100), {'ckpt_name': 'sam3.1_multiplex_fp16.safetensors'})
group('Models', ['unet', 'clip', 'vae', 'sam'])

# ---------------- User inputs ----------------
X = 500
n('photo', 'LoadImage', '1 · Photo to edit', (X, 100), (380, 420), {'image': PHOTO})
n('remove_txt', 'PrimitiveStringMultiline', '2 · REMOVE  (one item per line, loose words are fine)', (X, 560), (380, 170), {'value': 'sunglasses\nanything floating in the water'})
n('replace_txt', 'PrimitiveStringMultiline', '3 · REPLACE  (old > new, or just the old item)', (X, 770), (380, 170), {'value': 'swimming pool > a koi pond'})
n('use_anat', 'PrimitiveBoolean', '4 · Use an anatomy reference?', (X, 980), (380, 60), {'value': False})
n('anat_img', 'LoadImage', '4a · Anatomy reference (only used when 4 is on)', (X, 1080), (380, 420), {'image': ANAT})
n('anat_label', 'PrimitiveStringMultiline', '4b · What it is and where it goes (optional, e.g. "open hand, replaces the right fist")', (X, 1540), (380, 110), {'value': ''})
group('Your inputs  -  only these need typing', ['photo', 'remove_txt', 'replace_txt', 'use_anat', 'anat_img', 'anat_label'], '#3f9e5e')

# ---------------- Working images ----------------
X = 1000
n('work', 'ImageScaleToTotalPixels', 'Working copy (megapixels = quality vs speed)', (X, 100), (330, 130),
  {'upscale_method': 'lanczos', 'megapixels': 2.0, 'resolution_steps': 1}, {'image': ('photo', 0)})
n('plan_img', 'ImageScaleToTotalPixels', 'Small copy for the language model', (X, 270), (330, 130),
  {'upscale_method': 'lanczos', 'megapixels': 1.0, 'resolution_steps': 1}, {'image': ('photo', 0)})
n('anat_small', 'ImageScaleToTotalPixels', 'Anatomy reference, working size', (X, 1080), (330, 130),
  {'upscale_method': 'lanczos', 'megapixels': 1.0, 'resolution_steps': 1}, {'image': ('anat_img', 0)})

# ---------------- Planner (llama.cpp) ----------------
X = 1400
n('anat_desc', 'LlamaCppChat', 'llama.cpp · describe the anatomy reference', (X, 1080), (380, 420),
  {'model': MODEL, 'prompt': '', 'instructions': SYS_DESC, 'max_tokens': 600, 'temperature': 0.1, 'max_continuations': 0},
  {'image': ('anat_small', 0), 'prompt': ('anat_label', 0)})
n('none_txt', 'PrimitiveStringMultiline', 'Placeholder when no reference', (X, 1540), (380, 90), {'value': 'none'})
n('anat_sw', 'ComfySwitchNode', 'Reference description, or none', (X, 1670), (380, 80), {'switch': False}, {'switch': ('use_anat', 0), 'on_true': ('anat_desc', 0), 'on_false': ('none_txt', 0)}, mt='STRING')

n('p1', 'StringConcatenate', 'Build planner request 1', (X, 100), (330, 130), {'string_a': 'REMOVE:\n', 'string_b': '', 'delimiter': ''}, {'string_b': ('remove_txt', 0)})
n('p2', 'StringConcatenate', 'Build planner request 2', (X, 260), (330, 130), {'string_a': '', 'string_b': '\n\nREPLACE (old > new):\n', 'delimiter': ''}, {'string_a': ('p1', 0)})
n('p3', 'StringConcatenate', 'Build planner request 3', (X, 420), (330, 130), {'string_a': '', 'string_b': '', 'delimiter': ''}, {'string_a': ('p2', 0), 'string_b': ('replace_txt', 0)})
n('p4', 'StringConcatenate', 'Build planner request 4', (X, 580), (330, 130), {'string_a': '', 'string_b': '\n\nANATOMY NOTE FROM USER (what it is / where it goes; may be empty; ignore if ANATOMY REFERENCE is none):\n', 'delimiter': ''}, {'string_a': ('p3', 0)})
n('p4b', 'StringConcatenate', 'Build planner request 5', (X, 740), (330, 130), {'string_a': '', 'string_b': '', 'delimiter': ''}, {'string_a': ('p4', 0), 'string_b': ('anat_label', 0)})
n('p4c', 'StringConcatenate', 'Build planner request 6', (X, 900), (330, 130), {'string_a': '', 'string_b': '\n\nANATOMY REFERENCE:\n', 'delimiter': ''}, {'string_a': ('p4b', 0)})
n('p5', 'StringConcatenate', 'Build planner request 7', (X, 1060), (330, 130), {'string_a': '', 'string_b': '', 'delimiter': ''}, {'string_a': ('p4c', 0), 'string_b': ('anat_sw', 0)})

X = 1800
n('plan', 'LlamaCppChat', 'llama.cpp · PLAN the edit (reads photo + your lists)', (X, 100), (420, 520),
  {'model': MODEL, 'prompt': '', 'instructions': SYS_PLAN, 'max_tokens': 1500, 'temperature': 0.1, 'max_continuations': 0},
  {'image': ('plan_img', 0), 'prompt': ('p5', 0)})
n('j_lama', 'JsonExtractString', 'small removals (fast fill)', (X, 680), (330, 80), {'key': 'lama_targets'}, {'json_string': ('plan', 0)})
n('j_edit', 'JsonExtractString', 'generative edits', (X, 800), (330, 80), {'key': 'edit_targets'}, {'json_string': ('plan', 0)})
n('j_cap', 'JsonExtractString', 'edit instruction', (X, 920), (330, 80), {'key': 'edit_caption'}, {'json_string': ('plan', 0)})
n('j_notes', 'JsonExtractString', 'planner notes', (X, 1040), (330, 80), {'key': 'notes'}, {'json_string': ('plan', 0)})
n('pv_notes', 'PreviewAny', 'Planner notes  (read this first)', (2260, 100), (380, 130), {}, {'source': ('j_notes', 0)})
n('pv_lama', 'PreviewAny', 'Detect · small removals', (2260, 270), (380, 130), {}, {'source': ('j_lama', 0)})
n('pv_edit', 'PreviewAny', 'Detect · generative edits', (2260, 440), (380, 130), {}, {'source': ('j_edit', 0)})
n('pv_cap', 'PreviewAny', 'Edit instruction sent to Ideogram', (2260, 610), (380, 260), {}, {'source': ('j_cap', 0)})
group('Planner (llama.cpp)', ['anat_desc', 'none_txt', 'anat_sw', 'p1', 'p2', 'p3', 'p4', 'p4b', 'p4c', 'p5', 'plan', 'j_lama', 'j_edit', 'j_cap', 'j_notes', 'pv_notes', 'pv_lama', 'pv_edit', 'pv_cap', 'work', 'plan_img', 'anat_small'], '#a1309b')

# ---------------- Detect masks ----------------
X = 2800
n('size', 'GetImageSize', 'Working size', (X, 100), (300, 90), {}, {'image': ('work', 0)})
n('zero', 'SolidMask', 'Empty mask', (X, 230), (300, 110), {'value': 0.0}, {'width': ('size', 0), 'height': ('size', 1)})
n('lama_empty', 'StringCompare', 'No small removals?', (X, 380), (300, 130), {'string_b': '', 'mode': 'Equal', 'case_sensitive': True}, {'string_a': ('j_lama', 0)})
n('edit_empty', 'StringCompare', 'No generative edits?', (X, 550), (300, 130), {'string_b': '', 'mode': 'Equal', 'case_sensitive': True}, {'string_a': ('j_edit', 0)})
n('lama_cond', 'CLIPTextEncode', 'SAM text: small removals', (X, 720), (300, 130), {'text': ''}, {'clip': ('sam', 1), 'text': ('j_lama', 0)})
n('edit_cond', 'CLIPTextEncode', 'SAM text: generative edits', (X, 890), (300, 130), {'text': ''}, {'clip': ('sam', 1), 'text': ('j_edit', 0)})
X = 3200
n('lama_raw', 'SAM3_Detect', 'SAM 3.1 · find small removals', (X, 100), (330, 220), {'threshold': 0.5, 'refine_iterations': 2, 'individual_masks': False},
  {'model': ('sam', 0), 'image': ('work', 0), 'conditioning': ('lama_cond', 0)})
n('edit_raw', 'SAM3_Detect', 'SAM 3.1 · find generative edits', (X, 380), (330, 220), {'threshold': 0.5, 'refine_iterations': 2, 'individual_masks': False},
  {'model': ('sam', 0), 'image': ('work', 0), 'conditioning': ('edit_cond', 0)})
n('lama_m', 'ComfySwitchNode', 'Mask, or empty if none', (X, 660), (330, 80), {'switch': False}, {'switch': ('lama_empty', 0), 'on_true': ('zero', 0), 'on_false': ('lama_raw', 0)}, mt='MASK')
n('edit_m', 'ComfySwitchNode', 'Mask, or empty if none', (X, 780), (330, 80), {'switch': False}, {'switch': ('edit_empty', 0), 'on_true': ('zero', 0), 'on_false': ('edit_raw', 0)}, mt='MASK')
n('lama_g', 'GrowMask', 'Grow small-removal mask (px)', (X, 900), (330, 100), {'expand': 8, 'tapered_corners': True}, {'mask': ('lama_m', 0)})
n('edit_g', 'GrowMask', 'Grow edit mask (px) · more room for bigger replacements', (X, 1040), (330, 100), {'expand': 24, 'tapered_corners': True}, {'mask': ('edit_m', 0)})
X = 3600
n('lama_mi', 'MaskToImage', None, (X, 100), (200, 50), {}, {'mask': ('lama_g', 0)})
n('lama_ov', 'ImageBlend', None, (X, 190), (300, 120), {'blend_factor': 0.6, 'blend_mode': 'normal'}, {'image1': ('work', 0), 'image2': ('lama_mi', 0)})
n('lama_pv', 'PreviewImage', 'Check · small removals (white = fill)', (X, 340), (420, 330), {}, {'images': ('lama_ov', 0)})
n('edit_mi', 'MaskToImage', None, (X, 720), (200, 50), {}, {'mask': ('edit_g', 0)})
n('edit_ov', 'ImageBlend', None, (X, 810), (300, 120), {'blend_factor': 0.6, 'blend_mode': 'normal'}, {'image1': ('work', 0), 'image2': ('edit_mi', 0)})
n('edit_pv', 'PreviewImage', 'Check · generative edits (white = change)', (X, 960), (420, 330), {}, {'images': ('edit_ov', 0)})
group('Find the items (SAM 3.1)', ['size', 'zero', 'lama_empty', 'edit_empty', 'lama_cond', 'edit_cond', 'lama_raw', 'edit_raw', 'lama_m', 'edit_m', 'lama_g', 'edit_g', 'lama_mi', 'lama_ov', 'lama_pv', 'edit_mi', 'edit_ov', 'edit_pv'], '#3f789e')

# ---------------- Stage 1: fast fill ----------------
X = 4300
n('lama', 'AILab_LamaRemover', 'Fast fill (LaMa) for small removals', (X, 100), (330, 150), {'removal_strength': 230, 'edge_smoothness': 8, 'unload_model': False}, {'images': ('work', 0), 'masks': ('lama_g', 0)})
n('stage1', 'ComfySwitchNode', 'Photo after small removals', (X, 290), (330, 80), {'switch': False}, {'switch': ('lama_empty', 0), 'on_true': ('work', 0), 'on_false': ('lama', 0)}, mt='IMAGE')
group('Stage 1 · small removals', ['lama', 'stage1'], '#8e6b1f')

# ---------------- Stage 2: Ideogram edit ----------------
X = 4300
n('crop', 'ImageCropByMaskAndResize', 'Zoom in on the edit area (padding in px)', (X, 400), (330, 170), {'base_resolution': 1280, 'padding': 96, 'min_crop_resolution': 512, 'max_crop_resolution': 2048}, {'image': ('stage1', 0), 'mask': ('edit_g', 0)})
n('rs1', 'ResizeImageMaskNode', 'Round to multiples of 32', (X, 600), (330, 110), {'resize_type': 'stretch to multiple', 'resize_type.multiple': 32, 'scale_method': 'lanczos'}, {'input': ('crop', 0)}, mt='IMAGE')
n('rs2', 'ResizeImageMaskNode', 'Reference: round to multiples of 32', (X, 750), (330, 110), {'resize_type': 'stretch to multiple', 'resize_type.multiple': 32, 'scale_method': 'lanczos'}, {'input': ('anat_small', 0)}, mt='IMAGE')
n('sz2', 'GetImageSize', None, (X, 900), (300, 90), {}, {'image': ('rs1', 0)})
n('txt', 'CLIPTextEncode', 'Encode the planner instruction (no LoRA)', (X, 1030), (330, 130), {'text': ''}, {'clip': ('clip', 0), 'text': ('j_cap', 0)})
n('ref1', 'ReferenceMultiLatent', 'Reference: photo only', (X, 1200), (330, 160), {'resolution': 'keep resolution'}, {'positive': ('txt', 0), 'vae': ('vae', 0), 'images.image0': ('rs1', 0)})
n('ref2', 'ReferenceMultiLatent', 'Reference: photo + anatomy reference', (X, 1400), (330, 180), {'resolution': 'keep resolution'}, {'positive': ('txt', 0), 'vae': ('vae', 0), 'images.image0': ('rs1', 0), 'images.image1': ('rs2', 0)})
n('pos_sw', 'ComfySwitchNode', 'Conditioning (reference or not)', (X, 1620), (330, 80), {'switch': False}, {'switch': ('use_anat', 0), 'on_true': ('ref2', 0), 'on_false': ('ref1', 0)}, mt='CONDITIONING')
n('lat_sw', 'ComfySwitchNode', 'Latent (reference or not)', (X, 1730), (330, 80), {'switch': False}, {'switch': ('use_anat', 0), 'on_true': ('ref2', 2), 'on_false': ('ref1', 2)}, mt='LATENT')
X = 4750
n('guider', 'BasicGuider', None, (X, 100), (250, 70), {}, {'model': ('unet', 0), 'conditioning': ('pos_sw', 0)})
n('sched', 'Ideogram4Scheduler', 'Ideogram 4.6 schedule', (X, 210), (300, 190), {'steps': 12, 'mu': 1.25, 'std': 2.25, 'alpha': 0.25}, {'width': ('sz2', 0), 'height': ('sz2', 1)})
n('ksel', 'KSamplerSelect', None, (X, 440), (250, 80), {'sampler_name': 'euler'})
n('noise', 'RandomNoise', None, (X, 560), (250, 110), {'noise_seed': 539463522881171})
n('samp', 'SamplerCustomAdvanced', None, (X, 710), (300, 200), {}, {'noise': ('noise', 0), 'guider': ('guider', 0), 'sampler': ('ksel', 0), 'sigmas': ('sched', 0), 'latent_image': ('lat_sw', 0)})
n('dec', 'VAEDecode', None, (X, 950), (250, 70), {}, {'samples': ('samp', 0), 'vae': ('vae', 0)})
n('snap', 'Ideogram46Snapback', 'Keep unchanged pixels as in the original', (X, 1060), (300, 190), {'change_threshold': 15, 'blur': 8, 'feather': 60, 'shade_match': True}, {'image': ('dec', 0), 'reference': ('crop', 0), 'mask': ('crop', 1)})
n('cmask', 'GrowMaskWithBlur', 'Soften the paste-back edge', (X, 1300), (300, 220), {'expand': 0, 'incremental_expandrate': 0.0, 'tapered_corners': True, 'flip_input': False, 'blur_radius': 12.0, 'lerp_alpha': 1.0, 'decay_factor': 1.0, 'fill_holes': False}, {'mask': ('crop', 1)})
n('uncrop', 'ImageUncropByMask', 'Paste the edit back into the full photo', (X, 1560), (300, 130), {}, {'destination': ('stage1', 0), 'source': ('snap', 0), 'mask': ('cmask', 0), 'bbox': ('crop', 2)})
group('Stage 2 · Ideogram 4.6 edit', ['crop', 'rs1', 'rs2', 'sz2', 'txt', 'ref1', 'ref2', 'pos_sw', 'lat_sw', 'guider', 'sched', 'ksel', 'noise', 'samp', 'dec', 'snap', 'cmask', 'uncrop', 'crop'], '#3f789e')

# ---------------- Output ----------------
X = 5200
n('final', 'ComfySwitchNode', 'Result (skips Ideogram when nothing needs a generative edit)', (X, 100), (330, 90), {'switch': False}, {'switch': ('edit_empty', 0), 'on_true': ('stage1', 0), 'on_false': ('uncrop', 0)}, mt='IMAGE')
n('save', 'SaveImage', 'Result', (X, 240), (860, 760), {'filename_prefix': 'Ideogram 4.6/Auto Edit'}, {'images': ('final', 0)})
n('cmp', 'ImageCompare', 'Before / after', (X, 1040), (860, 700), {}, {'image_a': ('work', 0), 'image_b': ('save', 0)})
n('civ', 'SUBGRAPH', 'Civitai · Format saved PNG', (X + 900, 240), (360, 140), {}, {'saved_images': ('save', 0)}, color=('#206954', '#206954'))
group('Output', ['final', 'save', 'cmp', 'civ'], '#3f9e5e')

NOTE = """# Ideogram 4.6 · Auto Remove / Replace / Anatomy

**What you type:** boxes 2 and 3 (and 4 for an anatomy reference). Nothing else.

- **REMOVE** — one item per line. Loose words are fine ("the thing on the table").
- **REPLACE** — `old > new`. Without `>` the model picks a fitting replacement.
- **Anatomy** — turn on step 4, load a reference and an optional label. llama.cpp describes the reference and finds the body area in your photo that should receive it. The mask is that area, grown for room.

**What happens:** llama.cpp reads the photo and your lists, rewrites vague words into concrete nouns, decides which items are small enough for a fast fill and which need a generative edit, and writes the edit instruction. SAM 3.1 finds each item. Small removals use LaMa. Everything else is done in one Ideogram 4.6 pass, then Snapback restores every pixel outside the mask.

**Before you trust a run:** read *Planner notes*, then look at the two *Check* previews. If an item was missed, reword it in the box or raise the mask grow.

**Empty lists are skipped.** Nothing runs for a lane you leave blank.
"""
n('note', 'MarkdownNote', 'How this works', (500, -520), (600, 520), {'text': NOTE}, color=('#222', '#000'))
