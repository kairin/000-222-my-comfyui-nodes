# The community Qwen-Image-2.1 VAE

Checked 2026-12-20.

## Result

The single-file VAE in the community repo is the **base Qwen-Image-2.1 VAE, stored in bf16**. It has no other changes.

- Community file: `KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF`, `vae/qwen_image_2.1_vae_bf16.safetensors`. It is 0.68 GB, in ComfyUI (Wan 2.2) naming, bf16. Its sha256 starts with `bb21f747`.
- Base folder: `Qwen/Qwen-Image-2.1`, `vae/`. It is 1.35 GB, in diffusers naming, fp32. Its sha256 starts with `a07a1b7c`.

All 238 community tensors are bit-identical to the base tensors cast to bf16. In bf16, the encode and decode outputs are also bit-identical. The app loads the pipeline in bf16 (`app.py`, `dtype=torch.bfloat16`), so the community VAE gives the same images as the base VAE.

## Decision: the original is the default, the community VAE is a choice to compare

Owner decision, 2026-12-20. This replaces an earlier decision on the same day not to use the community VAE at all. The original VAE (the base `vae/` folder) stays the default, because the community VAE changes no image and saves no Drive space while the list downloads the whole base repo. The community VAE is available as a second choice, so you can compare the two on real generations.

How to use it:

1. In `qwen-models/model_urls.txt` on Drive, add this line after the base model (the default list has it as a comment):
   `https://huggingface.co/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors`
2. Run the notebook. Step 8 downloads the file with the ledger rules and converts it once into `vae_diffusers/qwen_image_2.1_vae_bf16/` next to it on Drive. The conversion and a strict-load check run through uv in the app's environment from step 6 (`UV_APP`, the same command that starts the app). A new conversion is written to a `.tmp` folder and replaces the old folder only after the strict load passes; if anything fails, the `.tmp` folder is removed, the old folder stays, and the app offers only the original VAE (step 8 prints a warning). A later run reuses the folder when `converted.json` still matches the file that Hugging Face publishes, the converter script and the base VAE config (all three by SHA-256); a reuse writes nothing, so it needs no free Drive space. Folders made before this record existed are converted once more.
3. In the app, a **VAE** choice appears. With **original**, nothing changes. With the community VAE, the app runs the denoising once and decodes the same latents with both VAEs. The result is the community image. Only the decoders are compared: the latents are scaled with the original VAE's settings, and in edit mode the reference images are encoded by the original VAE. The status line says whether the two images are identical, and if not, gives the maximum and mean pixel difference and the PSNR. Both images and the numbers are saved in `outputs/`.

Any other single-file VAE in ComfyUI (Wan 2.2) naming works the same way, if it has the Qwen-Image-2.1 layout. The converter refuses any other layout.

An earlier design, in which a listed community VAE replaced the original, is kept unmerged on branch `20261220-032223-vae-single-file-convert`.

## The converter

`tools/convert_comfy_vae.py` converts the community file into a diffusers `AutoencoderKLQwenImage21` folder. The notebook downloads it in step 5 (checked against its stored SHA-256) and runs it in step 8, in the app's uv environment. The app does not import it.

To run it by hand, from `qwen-image-gradio/`:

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
| Notebook path: download with the ledger, convert and strict-load in a separate interpreter, run twice | converted once (6 s), then reused (0 s); strict load 0/0/0 | Apps Claude session |
| Real generation through `app.generate` (512×512, 12 steps, seed 42, no LoRA, local GB10 GPU): community VAE against the original on the same latents | every pixel equal (RGBA) | Apps Claude session |
| The same seed again, a new denoising run with the original VAE | every pixel equal to both images above | Apps Claude session |

The tests run offline and need no weights:

- `tests/test_convert_comfy_vae.py`: the rename and squeeze rules on small made-up tensors (23 tests).
- `tests/test_convert_comfy_vae_real_layout.py`: the rules on the real names and shapes of both files (`tests/data/qwen21_vae_shapes.json`). It also checks that the installed diffusers builds exactly the base layout. If a diffusers update changes the VAE class, this test fails before a conversion does.
- `tests/test_vae_single_file.py`: conversion in the model list. It covers converting once and then reusing, converting again when the input, the output, the converter or the base config changes, keeping nothing after a failed strict load, a strict check that raises (the old folder stays) or a refused conversion, no conversion needed on a reuse run, a single-file target never becoming the default VAE (even with a config beside it), and the original staying the default. `tests/test_uv_runner.py`: the two wrappers (`uv_convert`, `uv_strict_check`) start with the given uv command, refuse a command that does not start with uv or uvx, and work in a real child process.
- `tests/test_app_vae.py`: the VAE choice in the app, with a fake pipeline. It checks one denoising run, the same latents for both VAEs, the pixel difference, the saved files, and that an unknown choice falls back to the original.

## Limits

- One real generation was run, on a local GB10 GPU, not on Colab. The VAE choice was not tried with reference images (edit mode), with LoRAs switched on, with `OFFLOAD = True`, or at other sizes.
- The encode and decode test used one 512×512 test image, with no tiling and batch size 1.
- ComfyUI's own loader was not read.
- One idea was not tried. A bf16 copy of the base VAE (`save_pretrained` after a bf16 load) would be 0.68 GB instead of 1.35 GB on Drive. It needs no converter. It saves space only if the model list stops downloading the base `vae/` folder.
