# spark_gnm_reconstruct

Opt-in ComfyUI V3 wrapper for Google GNM (`https://github.com/google/GNM@aa3c115`, weights `google/gnm-v4`), licensed under **Apache-2.0**.

GPL-3.0 third-party wrappers (such as `1038lab/ComfyUI-GNM`) are **not** used in this package. No JAX, Mitsuba, Dr.Jit, or LLVM dependencies are pulled into default PyTorch environments, and the node never performs silent external downloads.

## Opt-in install

```bash
python3 node_library/install.py <custom_nodes> spark_gnm_reconstruct --apply
```

## Status

`GNMReconstruct` provides schema parity with `scripts/colab_stage_pipeline.py` (`build_stage_prompt` for `gnm_reconstruct`) and fails closed with an actionable `RuntimeError` until Apache-2.0 Google GNM and local `google/gnm-v4` weights are explicitly installed and verified.
