# Where this code comes from

`tabs/relsgg/` is the inference part of the `relsgg` package of **RelateAnything** by Maëlic Neau
([code](https://github.com/Maelic/RelateAnything), [paper](https://arxiv.org/abs/2609.12552)), under the Apache
License 2.0 (`LICENSE`, unchanged: "Copyright 2026 Maelic Neau").

It was copied on 2026-12-20 from the copy vendored in the Hugging Face Space
[`hugging-apps/relateanything-demo`](https://huggingface.co/spaces/hugging-apps/relateanything-demo) (Space commit
`92e890746ac48450538d986b12fa366ca820cd01`; the Space's `LICENSE_relsgg` is `LICENSE` here). The weights it loads,
[`maelic/relsgg-vits16plus`](https://huggingface.co/maelic/relsgg-vits16plus), are not part of this code: they are a
derivative of Meta DINOv3 and are under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).

## What was copied

`__init__.py`, `api.py`, `checkpoint.py`, `config.py`, `decompose.py`, `scoring.py`, `vocabulary.py`,
`corpus_type_map.json`, `model/` (`backbone`, `deformable`, `geometry`, `pooling`, `relsgg`, `sampler`, `transformer`,
`vocab_head`), `text/student.py`, and `data/rasters.py` (now `rasters.py`). Not copied: `paths.py`, `data/` (datasets
and loaders), and the training package the model's training code imports.

## What was changed

- **Loading (safety):** `checkpoint.load_checkpoint` and `text/student.py` read the `.pth` / `.pt` files with
  `torch.load(weights_only=True)` (upstream: `weights_only=False`, the full unpickler). `model.pth` also carries two
  training leftovers in its `args`: a NumPy int64 array (`_source_of_index`) and a torch dtype. The dtype is allowed by
  `weights_only` as it is; the four NumPy names are mapped to an inert placeholder (`checkpoint._Dropped`), so nothing
  from NumPy runs and any other global still stops the load.
- `checkpoint.py`: only released checkpoints (with an embedded `backbone_config`) are accepted, so the gated DINOv3
  tower is never downloaded; the backbone config goes to a temporary folder that is removed after use; the
  vocabulary-sized buffers (`vocab_head.W`, `vocab_head.alpha`, `W_obj`) are skipped on load, since
  `set_vocabulary` replaces them; the load is strict otherwise.
- `api.py`: no `from_pretrained` (the caller downloads the files) and no `full_vocabulary` (it read
  `predicate_embeddings.npz` with `allow_pickle=True`); `encode()` returns the embeddings of a vocabulary (CPU) so
  they can be computed once and installed later with `set_vocabulary(..., embeddings=...)`; `predict` runs on the
  device the model is on; the corpus type map is read with a context manager.
- `text/student.py`: a loaded student is kept and reused (`load_student`); encoding runs on the CPU; no `hf://`
  download; no `save`.
- `model/relsgg.py`: inference only. `install_losses`, `set_object_vocabulary`, the training helpers and the training
  objective in `forward` are removed (they imported the training package); `forward(targets=...)` raises.
- `decompose.py`: `corpus_spatial_map` (built the map from a training data pack) is removed.
- Formatting: the Space copy had lost the space in relative imports (`from.config`) and in some slices; restored.
  `zip(..., strict=True)` in `RelSGG.predict`; an `assert` became a `ValueError`.
