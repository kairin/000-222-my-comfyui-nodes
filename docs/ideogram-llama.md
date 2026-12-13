# Ideogram 4.6 Text Encoding via llama.cpp

This document describes the patched `llama.cpp` endpoint (`patches/llama-ideogram.patch`, pinned to `ggml-org/llama.cpp` commit `e339c7d31`) and the `LlamaCppIdeogramEncode` ComfyUI node. Together they allow the Spark `llama.cpp` router to return Ideogram 4.6 conditioning tensors directly, without loading a local Qwen3-VL-8B CLIP encoder on the ComfyUI host.

No automated deployment is included. Building on the Spark and restarting live services remain explicit owner actions.

## Workflow Split: Planner vs Encoder

Keep prompt planning and text encoding as separate nodes:

1. **Planner (`LlamaCppChat` -> `JsonExtractString`)**: sends the prompt and optional image to `http://127.0.0.1:18200/v1/chat/completions`, then extracts `edit_caption`.
2. **Encoder (`LlamaCppIdeogramEncode`)**: takes `edit_caption` as `text`, tokenizes it locally with ComfyUI's `Ideogram4Tokenizer` (`node_library/language/llama_cpp_chat/ideogram_tokens.py`), requests raw layer inputs from `POST http://127.0.0.1:18200/ideogram/encode` (`ideogram_wire.py`), interleaves `[13, T, 4096]` into `[1, T, 53248]` (`index = h * 13 + tap`, `torch.float32`, CPU), and returns `(CONDITIONING,)`.
3. **Downstream**: connect `CONDITIONING` to `ReferenceMultiLatent` or `BasicGuider`.

`LlamaCppIdeogramEncode` (`node_library/language/llama_cpp_chat/ideogram_encode.py`) has inputs `text` (`STRING`) and `model` (`STRING`, default `qwen3-vl-8b-abliterated-q4`). It omits `seed` and `not_idempotent` so ComfyUI caches unchanged prompts. The returned conditioning matches native `Ideogram4TEModel` metadata:

```python
[[cond, {"pooled_output": None, "attention_mask": torch.ones((1, T), dtype=torch.long)}]]
```

## Wire Protocol (`POST /ideogram/encode`)

- **URL**: `http://127.0.0.1:18200/ideogram/encode` (loopback only)
- **Request**: `Content-Type: application/json`

```json
{
  "model": "qwen3-vl-8b-abliterated-q4",
  "tokens": [151644, 8948, 198],
  "layers": [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36]
}
```

- `tokens`: `1..512` non-negative 32-bit integer token IDs produced by ComfyUI's `Ideogram4Tokenizer` (template `"<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"` unless `text` already starts with `"<|im_start|>"`, weights disabled, no BOS/EOS/padding).
- `layers`: exact list `[1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36]`. Taps `1..34` are layer inputs; tap `36` is the raw output of layer 35 (`t_layer_inp[n_layer]`) before `output_norm`.
- **Response**: HTTP `200`, `Content-Type: application/octet-stream`, exact little-endian `float32` array of shape `[13, T, 4096]` in tap-major order (`T * 13 * 4096 * 4` bytes; maximum `109,051,904` bytes at `T = 512`).
- **Client guards (`ideogram_wire.py`)**: uses `http.client.HTTPConnection` directly to `127.0.0.1:18200` with no proxy env vars, no redirects (3xx rejected), 120 s default timeout, strict `Content-Length` and byte-count checks, `torch.isfinite` validation, and sanitized errors (never logs prompt text or secrets).

## Spark Server Patch (`patches/llama-ideogram.patch`)

The patch targets `ggml-org/llama.cpp` pinned at commit `e339c7d31` (matching Spark build `b13002`):

- `src/models/qwen3vl.cpp`: records `res->t_layer_inp[n_layer]` (tap 36) before `model.output_norm` and before `inp_out_ids` row selection when layer-36 extraction is enabled, keeping all `T` token rows intact.
- `tools/server/ideogram-encode.h` and router/server handlers: validates `qwen3vl` decoder architecture, `36` layers, `n_embd == 4096`, and `1..512` in-vocab token IDs; creates an isolated `llama_context` over the already-loaded `llama_model` weights; decodes all `T` tokens; and returns raw `[13, T, 4096]` little-endian `float32` bytes. Invalid inputs return HTTP errors and never reach `GGML_ABORT`. Normal chat contexts remain unmodified.

### Building on the Spark (Owner Action)

1. Check out `ggml-org/llama.cpp` at `e339c7d31` on the Spark host.
2. Verify the patch applies cleanly before building:

```bash
git apply --check /path/to/patches/llama-ideogram.patch
git apply /path/to/patches/llama-ideogram.patch
```

3. Build `llama-server` using the Spark's CUDA/GB10 build configuration (preserving any existing `nvfp4-compat` flags or patches).
4. Stage the new binary in a new directory (for example `~/.local/share/llama.cpp/b13002-ideogram/llama-server`) rather than overwriting `~/.local/share/llama.cpp/b13002-nvfp4-compat/llama-server` in place.
5. Update the `ExecStart` path in `spark-llama-router.service` and restart only when idle:

```bash
systemctl --user daemon-reload
systemctl --user restart spark-llama-router.service
```

## ComfyUI Host Setup and Loopback-Only Tunnel

1. Keep the SSH tunnel bound to loopback only on the ComfyUI host:

```bash
ssh -N -L 127.0.0.1:18200:127.0.0.1:18200 <spark-host>
```

Never bind `0.0.0.0` or expose port `18200` to the LAN.

2. Install or sync `node_library/language/llama_cpp_chat` into `$COMFYUI_DIR/custom_nodes/` and restart ComfyUI when idle:

```bash
uv run --no-project python node_library/install.py "$COMFYUI_DIR/custom_nodes" llama_cpp_chat --apply
```

The installer keeps existing packages. For an upgrade, back up the installed package and sync the reviewed files into it before restarting. Preload the named model. Embedded padding tokens require the native encoder.

3. In the workflow, wire `JsonExtractString` (`edit_caption`) into `LlamaCppIdeogramEncode` and connect its `CONDITIONING` output to `ReferenceMultiLatent` / `BasicGuider`.

## Fallback

- **Primary fallback (`SparkTextEncode`)**: `custom_nodes/spark_text_encoder` over loopback port `18246` runs ComfyUI's native Qwen3-VL-8B encoder on the Spark independently of `llama.cpp`.
- **Secondary fallback (local CLIP)**: `CLIPLoader` (`type=ideogram4`) with an 8B `qwen3vl_8b_*` model + `CLIPTextEncode`. Do not use Qwen3-VL-4B encoders; their hidden size (`2560`) fails in `llm_cond_norm` (expects `53248 = 13 * 4096`).

## CPU vs Live Limits

- **No deployments**: this worktree does not deploy to the Spark or live MSI ComfyUI host, does not modify shared installs, and does not queue live workflows.
- **Verified offline / CPU**: `ideogram_tokens.py`, `ideogram_wire.py`, `ideogram_encode.py`, unit tests, and `scripts/compare_ideogram.py` run offline on CPU using mocked HTTP or ComfyUI's local `Ideogram4Tokenizer` without GPU weights.
- **Not yet run on Spark / live GPU**:
  - Compiling and running `patches/llama-ideogram.patch` on the Spark GB10 `spark-llama-router.service` (including `nvfp4-compat` interaction).
  - Numerical comparison between `qwen3-vl-8b-abliterated-q4` GGUF taps and native `qwen3vl_8b_int8_convrot.safetensors` (`SparkTextEncode`).
  - End-to-end Ideogram 4.6 image generation on the ComfyUI RTX 5090 host.

## Test Plan

1. **Repository quality gate**:

```bash
./scripts/verify-quality.sh
```

2. **Offline unit tests** (using the ComfyUI test environment for `torch` and `comfy` tokenizer imports):

```bash
uv run --no-project --python ~/.local/share/comfyui-test/venv/bin/python python -B -m unittest discover -s tests -p 'test_ideogram*.py'
```

For the CPU integration check, point LLAMA_SRC at the pinned patched source and LLAMA_SERVER at its built executable. The script generates a temporary synthetic 36-block GGUF, verifies all taps against an independent NumPy recurrence and exercises the binary client, concurrent requests and deterministic text completion directly and through the router. It requires NumPy, PyTorch and the gguf-py dependencies. This does not validate real weights or image quality.

```bash
PYTHONPATH="$LLAMA_SRC/gguf-py" uv run --no-project --python ~/.local/share/comfyui-test/venv/bin/python python -B scripts/ideogram_cpu_smoke.py "$LLAMA_SERVER"
```

3. **Offline numerical comparison**:

```bash
uv run --no-project --python ~/.local/share/comfyui-test/venv/bin/python \
  scripts/compare_ideogram.py --help
```

Compare candidate `[1, T, 53248]` arrays against raw `[1, 13, T, 4096]` reference arrays and separate token ID arrays to verify interleaving, finite values, and per-tap tolerances.

4. **Owner-approved Spark / live acceptance** (after building and restarting `spark-llama-router.service`):
   - Verify `POST http://127.0.0.1:18200/ideogram/encode` returns `[13, T, 4096]` float32 bytes for valid tokens and HTTP 4xx errors for invalid layers, out-of-range token IDs, >512 tokens, or unloaded/non-`qwen3vl` models without crashing the router.
   - Verify concurrent `/v1/chat/completions` requests succeed before, during, and after `/ideogram/encode`.
   - Compare `LlamaCppIdeogramEncode` conditioning tensors against `SparkTextEncode` (`127.0.0.1:18246`) for the same `edit_caption`, then run one end-to-end Ideogram 4.6 edit workflow on the ComfyUI host.

## Recovery Plan

1. **Spark `llama-server`**: keep `~/.local/share/llama.cpp/b13002-nvfp4-compat/llama-server` intact. To roll back, restore the original `ExecStart` in `spark-llama-router.service`, run `systemctl --user daemon-reload && systemctl --user restart spark-llama-router.service`, and verify `/v1/models` and `/v1/chat/completions`.
2. **ComfyUI workflow**: reconnect `JsonExtractString` (`edit_caption`) to `SparkTextEncode` (`127.0.0.1:18246`) or local `CLIPTextEncode` (8B `ideogram4`) while keeping the `LlamaCppChat` planner unchanged. If a workflow JSON was modified, restore a saved checkpoint with `comfygo workflow checkpoint list` and `comfygo workflow checkpoint restore --id <checkpoint_id> --output <path>`.
