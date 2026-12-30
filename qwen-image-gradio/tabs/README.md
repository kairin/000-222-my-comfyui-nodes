# Tool modules (one tab each)

Every tool of the Vision Lab is one Python module in `tabs/`, shown as its own tab. The tabs sit in groups (outer
tabs: Generate, Detect & segment, Sort & check, Dataset & train): `app.py` lists the modules of each group in `GROUPS`,
and `tabs/layout.py` builds each one inside `with gr.Tab(module.TAB_LABEL, id=module.TAB_ID):` in its group. A
"Send this image to" button opens the target's group and then its tab (`Layout.select`). The same modules run in the
Qwen-Image Colab app too, so a module must not depend on ZeroGPU or on `app.py`.

## Colab photo history

Follow [the shared Drive contract](../../docs/colab.md#photo-history). Use standard image, gallery and image-file inputs so [the private upload hooks](photo_events.py) can archive direct uploads. Register synchronous analysis callbacks in `ANALYSIS`. Generators call [`photo_history.record`](photo_history.py) for each completed image with its effective settings. Keep navigation, previews, selection and approval separate. Never put an API key or access token in settings.

## The contract

```python
TAB_ID = "sam3_concept"       # unique, lowercase, no spaces
TAB_LABEL = "Concept segmentation"
TAKES_IMAGE = True            # optional: other tabs can send it an image
LIST_INPUT = False            # optional: True if its image input is a gallery (the image is sent as a list)

def build() -> dict:
    """Builds the tab's UI and wires its events. Returns {"image_in": <component>} if TAKES_IMAGE, so an image
    can be sent here ("Send this image to" under a generated image), else {}. A tab that makes images may also
    return "image_out" and "send" ({tab_id: button}, from ui.send_row) for its own send buttons."""
```

- **Style:** use `ui_style` only (see `DESIGN.md`): `ui.tool_header(title, summary, chips, details)` first, then
  inputs in the left column and outputs in the right one, `ui.run_button(...)` for the one action that runs the
  model, `ui.status()` for the result line (`model | what it found | seconds`). No colors or CSS in tool code.
- **API:** the function a run button calls is public: a clear name with the tool as prefix (`sam3_concept`,
  `yolo_image`), type hints and a Google-style docstring (Args/Returns). Gradio shows it as an API endpoint and an
  MCP tool. UI-only events (a note that follows a choice) use `api_visibility="private"`.
- **GPU:** decorate the function that touches the GPU with `tabs.gpu.GPU(duration=...)` (ZeroGPU on a Space, a no-op
  elsewhere). Give a realistic duration; a callable for input-dependent work. Inside it, move a model to the GPU with
  `with tabs.gpu.on_gpu(model) as dev:` (it goes back to the CPU afterwards). Never return CUDA tensors.
- **Models:** small models (up to a few GB) are loaded in CPU memory, in bf16 where the model allows it, the first
  time they are needed (under a lock) or at import. Never `.to("cuda")` at module scope: on ZeroGPU that would put
  them on the GPU of every worker, next to Ideogram's 38 GB. Downloads happen in the main process, outside GPU time.
  Gated repos read the `HF_TOKEN` environment variable by themselves.
- **Where models are kept:** get every model through `tabs.common`: `model_repo(repo_id, allow_patterns)` for a
  Hugging Face repo, `small_model_path(folder, name)` for another small file (then download it to that path if it is
  missing). With `LAB_SMALL_MODELS_DIR` set (Colab: a Google Drive folder) the files stay there between sessions and
  are downloaded once. Fetch only the files the tab uses (`allow_patterns`), never a whole repo with several formats.
- **Files:** use `tabs.common` (`open_rgb`, `save_png`, `path_of`). Write results to new temporary files (one per
  call), never to fixed paths.
- **Errors:** `raise gr.Error("what to do")` for anything the user can fix (no image, no prompt, a bad value).

## Adding a tool

1. Write `tabs/<name>.py` to the contract (copy `tabs/yolo26.py`).
2. Add it to a group in `GROUPS` in `app.py`, and its packages to `requirements.txt` (the Space) and, in the Qwen-Image
   app, to `pyproject.toml`, the notebook's step 6 `REQUIREMENTS` and `scripts/notebook_version.py` (app files).
3. Add a line to the README's feature list.
