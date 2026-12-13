# Find a missing model

ComfyUI nodes search specific model directories.
For example, a node that searches `diffusion_models/` can miss a complete model in `diffusers/`.

1. Search for part of the model name.

   ```bash
   comfygo models -f Qwen-Image
   ```

2. Examine the proposed links.

   ```bash
   comfygo models reconcile -f Qwen-Image
   ```

3. If the paths are correct, create the links.

   ```bash
   comfygo models reconcile -f Qwen-Image --apply
   ```

4. Repeat the search to examine the result.

The command creates symbolic links in `.comfygo_views`. It does not copy model weights.
The normal launch and restart commands create links for complete model directories that they can identify.

## Model descriptions

The [model library design](model-library.md) gives each model a directory and a `comfygo-model.json` file.
The file describes the model. The registry uses the description to create views for older nodes.
At startup, `comfygo_model_registry` registers the views with ComfyUI.
