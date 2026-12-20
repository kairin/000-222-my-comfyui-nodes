# Qwen-Image-2.1-Turbo as a variant of the standard model

The standard model is [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), the first line of the model
list. [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) is an 8-step checkpoint of the same
pipeline (`QwenImage21Pipeline`). With `TURBO = True` in step 7 (the default), the notebook also downloads Turbo and the
app offers it as a **Model** choice next to the standard model.

## What is downloaded (14.9 GB)

`model_list.TURBO_URLS`: Turbo's `transformer/` (2 parts, 9.97 + 4.26 GB), `vae/` (0.68 GB, to Drive like the
standard VAE), `scheduler/`, `processor/` and `model_index.json`. Not its text encoder (one 17.5 GB file) and not its
example images.

## How it is mapped

Step 8 builds a second pipeline folder, `/content/models/pipeline-turbo`, from symlinks (`model_list.assemble_variant`):
Turbo's own transformer, VAE, scheduler, processor and `model_index.json`, and the standard model's text encoder. A
variant is not a line of the model list, so it never replaces a part of the standard model. The Turbo VAE is also
offered as a VAE choice, to compare it with the standard VAE on the same latents.

The app keeps one pipeline in memory. Choosing the other model frees the current one and loads the other (a couple of
minutes); switched-on LoRAs load again into the new pipeline.

## Why the standard text encoder is used

- Both text encoders have the same 750 tensors with the same names, shapes and dtype (BF16). 60 random tensors (14.1
  MiB per side, read with HTTP range requests on 20 December 2026) are byte-identical.
- The tokenizers have the same vocabulary, merges and 26 special tokens, and give the same token ids for test prompts.
  Turbo's processor files are a newer transformers save; the variant uses them.
- The transformer and VAE configs are the same as the standard ones (only the diffusers version differs), so the
  weights fit the same classes.

## Settings (from the official workflows)

- [QwenLM/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1) README: Turbo uses its saved 8-step schedule
  (`sample_sigmas` in its `model_index.json`, read by the pipeline) and CFG 1. Setting `num_inference_steps` does not
  change it, so the app ignores the Steps setting for Turbo and shows "8 steps" in the status line and the `.json`
  record. The README's Turbo calls pass `use_kv_cache=True`; the pipeline's default is already `True`.
- The standard model: 40 steps, CFG 1 (`true_cfg_scale` > 1 only together with a negative prompt), as in the README and
  the [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen-Image-2.1). The recipe does not cover Turbo or LoRAs.
- Turbo's scheduler config turns dynamic shifting off (`use_dynamic_shifting: false`, `shift_terminal: null`).

## Not tested yet

Generation with Turbo on a Colab GPU. The download selection was checked against the real Hugging Face listing
(11 files, 14.92 GB, no text encoder file), and the mapping and the app's model choice have unit tests.
