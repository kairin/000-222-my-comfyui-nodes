export const modelFamilies = {
    'sam31': 'SAM 3.1 person and garment segmentation',
    'nudenet': 'NudeNet region proposals for human review',
    'rtdetr': 'RT-DETRv4 COCO detection and SAM 3.1 box-guided masks',
    'birefnet': 'BiRefNet-General foreground matte',
    'pose': 'DWPose and SDPose whole-body landmarks',
    'sam3d': 'SAM 3D Body fitted skeleton and projected body depth',
    'dapro': 'Depth Pro 2 L and H estimated metric depth',
    'da3mono': 'Depth Anything 3 Mono Large relative depth',
    'da3nested': 'Depth Anything 3 Nested Giant-Large 1.1 depth and camera estimates',
    'florence': 'Florence-2 caption and open-vocabulary regions',
    'llamacpp': 'llama.cpp Qwen4 and JoyCaption image captions',
};

export function buildDatasetPrompt(files, root, families = Object.keys(modelFamilies)) {
    if (!files.length) throw new Error('Choose at least one image to analyze.');
    if (!/^Subject-Datasets\/[^/]+\/model-proposals\/[^/]+$/u.test(root)) throw new Error('Invalid evidence destination.');
    const prompt = {};
    const artifacts = {};
    let nextId = 1;
    const add = (class_type, inputs) => {
        const id = String(nextId++);
        prompt[id] = { class_type, inputs };
        return [id, 0];
    };
    const port = (link, index) => [link[0], index];
    const loader = {};
    const shared = (id, classType, inputs) => loader[id] ??= add(classType, inputs);
    for (const [index, file] of files.entries()) {
        const stem = String(index + 1).padStart(3, '0');
        const image = add('LoadImage', { image: file.name });
        const save = (name, classType, inputs, extension = null) => {
            const prefix = root + '/artifacts/' + name + '/' + stem;
            const node = add(classType, inputs(prefix));
            artifacts[node[0]] = { index, name, prefix, extension };
        };
        const picture = (name, images) => save(name, 'SaveImage', filename_prefix => ({ images, filename_prefix }), 'png');
        const relativeDepth = (name, images) => save(name, 'SaveImageAdvanced', filename_prefix => ({
            images, filename_prefix, format: 'png', 'format.bit_depth': '16-bit',
            'format.input_color_space': 'sRGB', 'format.channels': 'grayscale (1 channel)',
        }), 'png');
        const text = (name, source, stringify = false) => save(name, 'PreviewAny', () => ({
            source: stringify ? add('SomethingToString', { input: source }) : source,
        }));
        const mask = (name, masks) => picture(name, add('MaskToImage', { mask: masks }));
        const keypoints = (name, pose_kps) => save(name, 'SavePoseKpsAsJsonFile', filename_prefix => ({ pose_kps, filename_prefix }), 'json');
        const samModel = () => shared('sam', 'CheckpointLoaderSimple', { ckpt_name: 'NAS/huggingface/Comfy-Org/sam3.1/sam3.1_multiplex_fp16.safetensors' });
        const sam = (category, threshold, bboxes = undefined) => {
            const model = samModel();
            const conditioning = category ? shared('sam-' + category, 'CLIPTextEncode', { clip: port(model, 1), text: category }) : undefined;
            return add('SAM3_Detect', { model, conditioning, image, bboxes, threshold, refine_iterations: 2, individual_masks: false });
        };
        if (families.includes('sam31')) {
            const person = sam('person', 0.43);
            mask('sam31-person-mask', person);
            text('sam31-person-boxes', port(person, 1), true);
            for (const category of ['briefs', 'hiking boots', 'socks', 'glasses']) {
                const result = sam(category, 0.4);
                const label = category.replaceAll(' ', '-');
                mask('sam31-' + label + '-mask', result);
                text('sam31-' + label + '-boxes', port(result, 1), true);
            }
        }
        if (families.includes('nudenet')) {
            const person = sam('person', 0.43);
            const review = add('SubjectDatasetReview', { images: image, masks: person, boxes: port(person, 1),
                file_names_json: JSON.stringify([file.path]), corrections: '{}' });
            picture('nudenet-proposal-overlay', review);
            text('nudenet-unverified-regions', port(review, 2));
        }
        if (families.includes('rtdetr')) {
            const model = shared('rtdetr', 'UNETLoader', { unet_name: 'rt_detr_v4-x-hgnet_fp16.safetensors', weight_dtype: 'default' });
            const rtdetr = add('RTDETR_detect', { model, image, threshold: 0.35, class_name: 'all', max_detections: 12 });
            const person = add('RTDETR_detect', { model, image, threshold: 0.35, class_name: 'person', max_detections: 12 });
            text('rtdetr-coco-boxes', rtdetr, true);
            text('rtdetr-person-boxes', person, true);
            mask('rtdetr-sam31-person-mask', sam(undefined, 0.43, person));
        }
        if (families.includes('birefnet')) {
            const matte = add('BiRefNetRMBG', { image, model: 'BiRefNet-general', mask_blur: 0, mask_offset: 0, invert_output: false,
                refine_foreground: false, background: 'Alpha', background_color: '#222222' });
            mask('birefnet-foreground-matte', port(matte, 1));
        }
        if (families.includes('pose')) {
            const dw = add('DWPreprocessor', { image, detect_hand: 'enable', detect_body: 'enable', detect_face: 'enable', resolution: 768,
                bbox_detector: 'yolox_l.onnx', pose_estimator: 'dw-ll_ucoco_384_bs5.torchscript.pt', scale_stick_for_xinsr_cn: 'disable' });
            picture('dwpose-render', dw);
            keypoints('dwpose-keypoints', port(dw, 1));
            const model = shared('sdpose', 'CheckpointLoaderSimple', { ckpt_name: 'sdpose_wholebody_fp16.safetensors' });
            const sd = add('SDPoseKeypointExtractor', { model, vae: port(model, 2), image, batch_size: 1 });
            const overlay = add('SDPoseDrawKeypoints', { keypoints: sd, draw_body: true, draw_hands: true, draw_face: true,
                draw_feet: true, stick_width: 4, face_point_size: 2, score_threshold: 0.4, draw_head: true });
            picture('sdpose-render', overlay);
            keypoints('sdpose-keypoints', sd);
        }
        if (families.includes('sam3d')) {
            const model = shared('sam3d', 'SAM3DBody_Loader', { model_file: 'sam_3d_body_dinov3_int8_convrot.safetensors' });
            const pose = add('SAM3DBody_Predict', { sam3d_body_model: model, image, run_hand_refinement: true, fov: 0, batch_size: 1 });
            const skeleton = add('BuildPoseFile', { pose_data: pose, format: 'glb', fps: 24, camera_translation: 'off', track_index: 0,
                'format.mesh_style': 'openpose', 'format.mesh_style.marker_radius_m': 0.01, 'format.mesh_style.stick_radius_m': 0.008,
                'format.mesh_style.include_hands': true, 'format.mesh_style.hand_marker_radius_m': 0.005, 'format.mesh_style.hand_stick_radius_m': 0.003,
                'format.mesh_style.face_style': 'disabled', 'format.mesh_style.face_marker_radius_m': 0, 'format.bone_smooth_window': 0 });
            save('sam3d-skeleton', 'Preview3D', () => ({ model_file: skeleton }), 'glb');
            const common = { pose_data: pose, width: 0, height: 0, 'render_style.person_palette_falloff': 0.6 };
            picture('sam3d-openpose-projection', add('SAM3DBody_Render', { ...common, render_style: 'openpose_2d',
                'render_style.marker_radius_px': 4, 'render_style.stick_width_px': 4, 'render_style.limb_alpha': 0.7,
                'render_style.face_style': 'disabled', 'render_style.hand_style': 'openpose' }));
            picture('sam3d-projected-body-depth', add('SAM3DBody_Render', { ...common, render_style: 'mesh', 'render_style.shader': 'depth',
                'render_style.opacity': 1, 'render_style.region': 'full_body' }));
        }
        if (families.includes('dapro')) {
            for (const variant of ['l', 'h']) {
                const model = shared('depthpro2-' + variant, 'DepthPro2Loader', { model: 'depthpro2-' + variant, precision: variant === 'l' ? 'fp32' : 'auto', device: variant === 'l' ? 'cpu' : 'auto' });
                const depth = add('DepthPro2Estimate', { model, image, estimate_focal_length: true, focal_length_mm: 0, focal_length_px: 0, max_size: 640 });
                save('depthpro2-' + variant + '-meters', 'DepthPro2SaveFloat', filename_prefix => ({
                    depth: port(depth, 1), filename_prefix, focal_length_px: port(depth, 2), format: 'tiff', sky_value: 0,
                }), 'tif');
                relativeDepth('depthpro2-' + variant + '-preview', depth);
                mask('depthpro2-' + variant + '-sky-mask', port(depth, 3));
            }
        }
        if (families.includes('da3mono')) {
            const model = shared('da3mono', 'LoadDA3Model', { model_name: 'By Use/Depth Estimation/Depth Anything 3/depth_anything_3_mono_large.safetensors', weight_dtype: 'default' });
            const geometry = add('DA3Inference', { da3_model: model, image, resolution: 756, resize_method: 'upper_bound_resize', mode: 'mono' });
            relativeDepth('da3mono-relative-depth', add('DA3Render', { da3_geometry: geometry, output: 'depth', 'output.normalization': 'v2_style', 'output.apply_sky_clip': false }));
            relativeDepth('da3mono-sky-probability', add('DA3Render', { da3_geometry: geometry, output: 'sky_mask', 'output.colored': false }));
        }
        if (families.includes('da3nested')) {
            const model = shared('da3nested', 'DownloadAndLoadDepthAnythingV3Model', { model: 'By Use/Depth Estimation/Depth Anything 3 Transformers/DA3NESTED-GIANT-LARGE-1.1/model.safetensors', precision: 'auto', attention: 'sdpa' });
            const depth = add('DepthAnything_V3', { da3_model: model, images: image, normalization_mode: 'V2-Style', resize_method: 'resize', invert_depth: false, keep_model_size: false });
            relativeDepth('da3nested-relative-depth', depth);
            relativeDepth('da3nested-confidence', port(depth, 1));
            text('da3nested-extrinsics', port(depth, 5));
            text('da3nested-intrinsics', port(depth, 6));
            mask('da3nested-sky-mask', port(depth, 7));
        }
        if (families.includes('florence')) {
            const model = shared('florence', 'Florence2ModelLoader', { model: 'Florence-2-base-ft', precision: 'fp16', convert_to_safetensors: false });
            const settings = { image, florence2_model: model, text_input: '', fill_mask: true, keep_model_loaded: true,
                max_new_tokens: 256, num_beams: 3, do_sample: false, output_mask_select: '', seed: 1 };
            const caption = add('Florence2Run', { ...settings, task: 'more_detailed_caption' });
            text('florence-caption', port(caption, 2));
            const regions = add('Florence2Run', { ...settings, task: 'dense_region_caption' });
            text('florence-region-captions', port(regions, 2));
            text('florence-region-boxes', port(regions, 3), true);
            const clothes = add('Florence2Run', { ...settings, task: 'referring_expression_segmentation', text_input: 'the briefs' });
            mask('florence-briefs-mask', port(clothes, 1));
            text('florence-briefs-regions', port(clothes, 3), true);
        }
        if (families.includes('llamacpp')) {
            for (const model of ['qwen4-35b-a3b-q8', 'joycaption-q4', 'joycaption-iq4', 'joycaption-f16']) {
                const caption = add('LlamaCppChat', { model, image, max_tokens: 140, temperature: 0, max_continuations: 0,
                    prompt: 'Write one short dataset caption describing only visible framing, pose, camera view, clothing and background. Do not infer hidden features or identity.',
                    instructions: 'Return only the grounded natural-language caption.' });
                text('llamacpp-' + model + '-caption', caption);
            }
        }
    }
    return { prompt, artifacts, files, root };
}

export function datasetImageRecord(image, details = {}) {
    const path = [image.subfolder, image.filename].filter(Boolean).join('/');
    const type = image.type || 'output';
    return { path, type, name: path + ' [' + type + ']', ...details };
}

export function readEvidenceOutputs(plan, history) {
    const found = [];
    const missing = [];
    for (const [id, expected] of Object.entries(plan.artifacts)) {
        const output = history.outputs?.[id] || {};
        const modelText = Array.isArray(output.text) ? output.text.join('\n') : null;
        const files = Object.values(output).flatMap(value => Array.isArray(value) ? value : [])
            .filter(file => (typeof file?.filename === 'string' || typeof file?.name === 'string') && file.type === 'output')
            .map(file => ({ filename: file.filename ?? file.name, subfolder: file.subfolder || '', type: 'output' }));
        const onlyName = output.result?.[0];
        if (expected.extension === 'glb' && typeof onlyName === 'string' && /^[^/]+\.glb$/u.test(onlyName)) {
            files.push({ filename: onlyName, subfolder: '', type: 'output' });
        }
        const sidecar = ['json', 'tif'].includes(expected.extension);
        if (sidecar && history.status?.status_str === 'success') {
            const separator = expected.prefix.lastIndexOf('/');
            files.push({ filename: expected.prefix.slice(separator + 1) + '_00001.' + expected.extension,
                subfolder: expected.prefix.slice(0, separator), type: 'output' });
        }
        const artifact = { ...expected, output_node: id, files, text: modelText };
        if (files.length || modelText !== null) found.push(artifact);
        else missing.push(artifact);
    }
    return { found, missing };
}

export function coveredCandidatePoints(prompt) {
    function unique(type, suffix) {
        const refs = Object.keys(prompt).filter(id => prompt[id].class_type === type && id.split(':').at(-1) === suffix);
        if (refs.length !== 1) throw new Error('Missing candidate workflow node ' + suffix);
        return refs[0];
    }
    return {
        plan: unique('SubjectCandidatePlan', '847'),
        encoder: unique('TextEncodeQwenImage21', '852'),
        author: unique('LlamaCppChat', '11055'),
        faceCrop: unique('CropByBBoxes', '874'),
        faceDetection: unique('SAM3_Detect', '873'),
    };
}

export function attachCoveredCandidateSource(prompt, reference, batchProfile) {
    const ids = coveredCandidatePoints(prompt);
    const id = 'dataset_covered_current_frame';
    if (prompt[id]) throw new Error('Candidate reference name is occupied.');
    const input = [id, 0];
    prompt[id] = { class_type: 'LoadImage', inputs: { image: reference.name } };
    prompt[ids.plan].inputs.profile =
        'Photoreal adult character portrait set. ' + batchProfile +
        ' Keep opaque, full-coverage charcoal briefs and dark hiking boots in all images. ' +
        'Keep the waist and hips covered on every side. Prefer a neutral studio backdrop and complete head-to-boots framing. ' +
        'Follow the requested camera angle and standing pose while retaining the same build and identity as the covered image.';
    prompt[ids.encoder].inputs['images.image_1'] = input;
    prompt[ids.encoder].inputs['images.image_2'] = [ids.faceCrop, 0];
    prompt[ids.faceDetection].inputs.image = input;
    prompt[ids.faceCrop].inputs.image = input;
    prompt[ids.author].inputs.image = [ids.faceCrop, 0];
    prompt[ids.author].inputs.instructions += ' Every image must retain full-coverage opaque charcoal briefs and boots. Return only the renderer prompt.';
}
