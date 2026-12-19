# The community Qwen-Image-2.1 VAE

Checked 2026-12-20.

## Result

The single-file VAE in the community repo is the **base Qwen-Image-2.1 VAE, stored in bf16**. It has no other changes.

- Community file: `KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF`, `vae/qwen_image_2.1_vae_bf16.safetensors`. It is 0.68 GB, in ComfyUI (Wan 2.2) naming, bf16. Its sha256 starts with `bb21f747`.
- Base folder: `Qwen/Qwen-Image-2.1`, `vae/`. It is 1.35 GB, in diffusers naming, fp32. Its sha256 starts with `a07a1b7c`.

All 238 community tensors are bit-identical to the base tensors cast to bf16. In bf16, the encode and decode outputs are also bit-identical. The app loads the pipeline in bf16 (`app.py`, `dtype=torch.bfloat16`), so the community VAE gives the same images as the base VAE.

## Decision: the app does not use it

Owner decision, 2026-12-20. The app and the notebook keep the base `vae/` folder. The reasons are:

1. It changes no image, because the app already runs the VAE in bf16.
2. It saves no Drive space. The default model list downloads the whole base repo, and that includes the base `vae/` folder.

If you put the community file in `model_urls.txt`, it is downloaded and kept, but it is not used. This is the rule for every single file in the list.

The code that would convert a listed single-file VAE when the notebook runs is kept on branch `20261220-032223-vae-single-file-convert`. That code is in `model_list.convert_single_file_vaes`. It is not merged, and the notebook does not call it.

## The converter

`tools/convert_comfy_vae.py` converts the community file into a diffusers `AutoencoderKLQwenImage21` folder. The app does not import it, and the notebook does not download it.

Run it from `qwen-image-gradio/`:

```bash
uv run python tools/convert_comfy_vae.py \
    --input  qwen_image_2.1_vae_bf16.safetensors \
    --config config.json \
    --output out_dir
```

`--config` is the base repo's `vae/config.json`. A copy is in `tests/data/qwen21_vae_config.json`.

What it does:

- **Names:** it renames each tensor from the nested Wan 2.2 names to the diffusers names. For example, `decoder.upsamples.N.upsamples.M.residual.2` becomes `decoder.up_blocks.N.resnets.M.conv1`, and `conv1`/`conv2` become `quant_conv`/`post_quant_conv`. The rules come from diffusers' `convert_vae_22` and `convert_wan_vae_to_diffusers`.
- **Shapes:** 76 of the 88 convolution weights are 5-D, with a time axis of size 1, for example `(1152, 1152, 1, 3, 3)`. The converter removes that axis. Nothing else is reshaped.
- **dtype:** the output keeps the input dtype, bf16. It does not cast, so it changes no value.
- **Refusals:** it stops with exit code 2 and writes nothing in these cases:
  - a name it cannot map
  - two names that map to the same target
  - a model tensor that no input tensor covers
  - a shape mismatch
  - a 5-D weight whose time axis is not 1
- **Determinism:** two runs gave byte-identical output.

## Evidence

| Check | Result | Who ran it |
|---|---|---|
| Downloads against the sha256 that Hugging Face publishes | both match | pi; the values were checked again here |
| Mapping by rule against mapping by data (bit patterns) | 238/238 agree, 0 ties | pi |
| Strict load of the converted folder | 0 missing, 0 unexpected, 0 mismatched | pi, then repeated by the Apps Claude session |
| Converted tensors against base cast to bf16 | 238/238 equal | pi, then repeated by the Apps Claude session |
| Encode then decode, base bf16 against converted bf16 | bit-identical | pi |
| Encode then decode, base fp32 against converted bf16 | 49.3 dB PSNR (bf16 rounding only) | pi |

The tests run offline and need no weights:

- `tests/test_convert_comfy_vae.py`: the rename and squeeze rules on small made-up tensors (23 tests).
- `tests/test_convert_comfy_vae_real_layout.py`: the rules on the real names and shapes of both files (`tests/data/qwen21_vae_shapes.json`). It also checks that the installed diffusers builds exactly the base layout. If a diffusers update changes the VAE class, this test fails before a conversion does.

## Limits

- No full image generation was run with the converted VAE. Nothing was run on Colab.
- Only one 512×512 test image was used, with no tiling and batch size 1.
- ComfyUI's own loader was not read.
- One idea was not tried. A bf16 copy of the base VAE (`save_pretrained` after a bf16 load) would be 0.68 GB instead of 1.35 GB on Drive. It needs no converter. It saves space only if the model list stops downloading the base `vae/` folder.
