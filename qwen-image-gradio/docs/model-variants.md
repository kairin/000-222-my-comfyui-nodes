# Model variants: a second model next to the standard model

Every model URL of the Gradio notebook is in one file on your Drive, `MyDrive/ComfyUI/colab-data/models/model_urls.txt`. The notebook
and the app name no model, so a model that is taken down later is not named in the repository. The list file says how
to write it; if it is missing, step 7 makes it with instructions only and stops until you add the URLs.

## The list file

```text
https://huggingface.co/OWNER/REPO                      <- the standard model: the full pipeline
[Fast (8 steps)]                                       <- a model variant: the name the app shows
https://huggingface.co/OWNER/REPO2/tree/main/transformer
https://huggingface.co/OWNER/REPO2/tree/main/vae
https://huggingface.co/OWNER/REPO2/tree/main/scheduler
https://huggingface.co/OWNER/REPO2/tree/main/processor
https://huggingface.co/OWNER/REPO2/blob/main/model_index.json
```

- The URLs before the first `[name]` line are the standard model (`model_list.read_sections`).
- A `[name]` line starts a model variant. Its URLs are only the parts that differ from the standard model.
- A part comes from the variant only when its folder has a `.json` config. Every other part, for example the text
  encoder, comes from the standard model.
- To turn a variant off, put a `#` before each of its lines: the `[name]` line and its URLs. If only the `[name]`
  line had a `#`, its URLs would become part of the standard model.

## How a variant is built and used

- **Step 8** downloads and checks a variant's files with the same rules as the standard model: the hf CLI, the sizes
  and SHA-256 hashes that Hugging Face publishes, and the ledgers. A variant's `vae/` goes to Drive, like the
  standard VAE, each in its own repo's folder.
- **Pipeline folder:** step 8 builds a second pipeline folder from symlinks, `/content/models/pipeline-<name>`
  (`model_list.assemble_variant`). It holds the variant's own parts and the standard model's other parts. It refuses
  a variant whose `model_index.json` names another pipeline class.
- **Never an override:** a variant never replaces a part of the standard model.
- **VAE choice:** a variant's own VAE is also offered as a VAE choice, to compare it with the standard VAE on the same
  latents.
- **Model choice:** the app offers each variant as a **Model** choice, under its `[name]`.
- **Switching:** the app keeps one pipeline in memory. Choosing another model frees the current one and loads the
  other, which takes a couple of minutes. Switched-on LoRAs load again into the new pipeline.
- **Saved schedule:** a variant whose `model_index.json` holds a saved schedule (`sample_sigmas`, for example 8 steps)
  runs that schedule, so the Steps setting is not used for it. The status line, the progress bar and the `.json`
  record show the model and the real number of steps.

## A shared text encoder (checked 2026-12-20)

An official 8-step checkpoint of the same pipeline was checked against the standard model:

- **Text encoder:** both have the same 750 tensors, with the same names, shapes and dtype (BF16). 60 random tensors
  (14.1 MiB per side, read with HTTP range requests) are byte-identical.
- **Tokenizer:** the vocabulary, the merges and the 26 special tokens are the same. Both give the same token ids for
  the test prompts.
- **Configs:** the transformer and VAE configs equal the standard ones; only the diffusers version differs.
- **Result:** its list section leaves out its 17.5 GB text encoder, and the variant uses the standard text encoder.

The pipeline's official README gives the settings: the 8-step checkpoint uses its saved schedule and CFG 1, and the
standard model uses 40 steps and CFG 1.

## Not tested yet

Generation with a variant on a Colab GPU. The mapping, the download selection and the app's model choice have unit
tests (`tests/test_model_list.py`, `tests/test_notebook_download_only.py`, `tests/test_app_models.py`).
