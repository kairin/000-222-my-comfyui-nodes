# Ideogram 4.6 Text Encoding via llama.cpp

This document describes the patched `llama.cpp` endpoint (`patches/llama-ideogram.patch`, pinned to `ggml-org/llama.cpp` commit `e339c7d31`) and the `LlamaCppIdeogramEncode` ComfyUI node. Together they let the Spark `llama.cpp` router return Ideogram 4.6 conditioning tensors directly, without a local Qwen3-VL-8B CLIP encoder on the ComfyUI host.

No automated deployment is included. Building on the Spark and restarting live services remain explicit owner actions.

## Feature 010 Decision (2026-12-14)

- **Status**: `patches/llama-ideogram.patch` and `LlamaCppIdeogramEncode` are **optional and experimental**.
- **Owner goal**: offload planning, vision, chat, and conditioning to Spark with minimal downstream patch maintenance.
- **Hybrid baseline**: use standard upstream `llama.cpp` interfaces for planning, vision, and chat, and use native `SparkTextEncode` (`custom_nodes/spark_text_encoder`, loopback port `18246`) for diffusion conditioning.
- **2026-12-14 visual vs numerical evidence**: the owner judged `3` portrait pairs close using fixed captions and replayed F16 tensors (supervised visual evaluation only). `4` of `6` distinct prompts passed provisional numerical checks, while repeated text and the synthetic GPU control failed. Direct integration remains unverified. Keep existing thresholds, source, regression tests, and historical evidence.
- **Downstream patch discipline (`R10`)**: demonstrate the production path without the patch. Any required downstream patch must document a capability gap, measured benefit, independent review, regression tests, and a retirement plan.
- **Dynamo backend gate (`R11`)**: adopt Dynamo with a named inference backend only when it covers every required Spark role on GB10 and both efficiency and reliability improve reproducibly under `specs/010-distributed-encoding/checks.md`. A tie, missing evidence, or failure on either axis retains the hybrid baseline. Production cutover remains a separate owner action.
- **Network link observation**: `1 Gbps` observed on both hosts is a link observation only, not a throughput measurement.

## Workflow Split: Chat Planner vs Ideogram Encoder

Keep prompt generation and text encoding as separate nodes with independent model selection:

1. **Planner (`LlamaCppChat` -> `JsonExtractString`)**: sends the prompt and optional image to `http://127.0.0.1:18200/v1/chat/completions`, then extracts `edit_caption`. The user can select any `llama.cpp` chat model in `LlamaCppChat`, including uncensored models.
2. **Encoder (`LlamaCppIdeogramEncode`)**: takes `edit_caption` as `text`. It tokenizes locally with ComfyUI's `Ideogram4Tokenizer` (`node_library/language/llama_cpp_chat/ideogram_tokens.py`), sends tokens to `POST http://127.0.0.1:18200/ideogram/encode` (`ideogram_wire.py`), interleaves `[13, T, 4096]` into `[1, T, 53248]` (`index = h * 13 + tap`, `torch.float32`, CPU), and returns `(CONDITIONING,)`.
3. **Encoder model requirement**: `LlamaCppIdeogramEncode` requires a compatible 36-layer `qwen3vl` 8B (`n_embd=4096`) model in `llama.cpp`. Do not assume an arbitrary chat model is a valid Ideogram encoder.
4. **Downstream**: connect `CONDITIONING` to `ReferenceMultiLatent` or `BasicGuider`.

`LlamaCppIdeogramEncode` (`node_library/language/llama_cpp_chat/ideogram_encode.py`) has inputs `text` (`STRING`), `model` (`STRING`, default `qwen3-vl-8b-abliterated-q4`), and `load_model_if_needed` (`BOOLEAN`, default `False`). It omits `seed` and `not_idempotent` so ComfyUI caches unchanged prompts. The returned conditioning matches native `Ideogram4TEModel` metadata:

```python
[[cond, {"pooled_output": None, "attention_mask": torch.ones((1, T), dtype=torch.long)}]]
```

## Wire Protocol (`POST /ideogram/encode`)

- **URL**: `http://127.0.0.1:18200/ideogram/encode` (loopback only).
- **Literal `--host` rule**: the server registers `/ideogram/encode` only when every `--host` value is literally `127.0.0.1`, `::1`, or `[::1]`. Starting the server with `localhost`, `0.0.0.0`, or a LAN address omits the route and returns HTTP `404`.
- **Model load ownership (`load_model_if_needed`)**:
  - When `load_model_if_needed` is `False` (default), the node keeps `autoload=false` and sends no `GET /v1/models` or `POST /models/load` requests. `/ideogram/encode` never autoloads a model. The operator must preload the encoder model or enable `load_model_if_needed`.
  - When `load_model_if_needed` is `True`, the node checks `GET /v1/models` on `127.0.0.1:18200` for an exact registered model ID. It skips loading in single-model direct mode (no status field) or when the model is already loaded. Otherwise it calls `POST /models/load` and polls until loaded. It never calls `/models/unload` and never falls back to another model.
  - **Router residency and resource limits**: `LlamaCppChat` loads only its own chat model. Do not assume that both the chat model and the 8B encoder model fit in memory at the same time. Check `--models-max`, the host memory budget, and idle unload settings on the Spark router.
- **Request**: `Content-Type: application/json`

```json
{
  "model": "qwen3-vl-8b-abliterated-q4",
  "tokens": [151644, 8948, 198],
  "layers": [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36]
}
```

- `tokens`: `1..512` non-negative 32-bit integer token IDs from ComfyUI's `Ideogram4Tokenizer`. The tokenizer uses `"<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"` unless `text` already starts with `"<|im_start|>"`. Weights, BOS, EOS, and padding are disabled.
- `layers`: exact list `[1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36]`. Taps `1..34` are layer inputs. Tap `36` is the raw output of layer 35 (`t_layer_inp[n_layer]`) before `output_norm`.
- **Response**: HTTP `200`, `Content-Type: application/octet-stream`, exact little-endian `float32` array of shape `[13, T, 4096]` in tap-major order (`T * 13 * 4096 * 4` bytes, maximum `109,051,904` bytes at `T = 512`).
- **Client guards and errors (`ideogram_wire.py`)**: uses `http.client.HTTPConnection` directly to `127.0.0.1:18200` with no proxy env vars, no redirects (3xx rejected), 120 s default timeout, strict `Content-Length` and byte-count checks, and `torch.isfinite` validation. On HTTP `404`, the error states the literal `--host` loopback requirement (`127.0.0.1`, `::1`, or `[::1]`, not `localhost`) alongside checking the model and patch. On known server errors (`model is not loaded`, `model mismatch`, `context limit`, `unsupported Ideogram model or token sequence`, `invalid Ideogram request`), `ideogram_wire.py` surfaces a bounded sanitized message (`<= 120` chars). Untrusted server errors never echo model names or paths (`model '...' not found` surfaces only as `unknown model`), and the client never logs prompt text or secrets.

## Spark Server Patch (`patches/llama-ideogram.patch`)

The patch targets `ggml-org/llama.cpp` pinned at commit `e339c7d31` (matching Spark build `b13002`):

- `src/models/qwen3vl.cpp`: records `res->t_layer_inp[n_layer]` (tap 36) before `model.output_norm` and before `inp_out_ids` row selection when layer-36 extraction is enabled, keeping all `T` token rows intact.
- `tools/server/ideogram-encode.h` and router/server handlers: validates `qwen3vl` decoder architecture, `36` layers, `n_embd == 4096`, and `1..512` in-vocab token IDs. It creates an isolated `llama_context` over the already-loaded `llama_model` weights with `LLAMA_FLASH_ATTN_TYPE_DISABLED` and `GGML_TYPE_F32` KV cache (`type_k` and `type_v`) so attention matches `float32` native precision without altering normal chat contexts. Invalid inputs return HTTP errors and never reach `GGML_ABORT`.

### Building on the Spark (Owner Action)

1. Read the current Spark service `ExecStart` and `--host` flags before building or deploying:

```bash
systemctl --user cat spark-llama-router.service
```

Confirm that the router uses literal `127.0.0.1`, `::1`, or `[::1]` for `--host` (not `localhost`, `0.0.0.0`, or a LAN address).

2. Check out `ggml-org/llama.cpp` at `e339c7d31` on the Spark host.
3. Verify the patch applies cleanly before building:

```bash
git apply --check /path/to/patches/llama-ideogram.patch
git apply /path/to/patches/llama-ideogram.patch
```

4. Build `llama-server` using the Spark's CUDA/GB10 build configuration (preserving any existing `nvfp4-compat` flags or patches).
5. Stage the new binary in a new directory (for example `~/.local/share/llama.cpp/b13002-ideogram/llama-server`) rather than overwriting `~/.local/share/llama.cpp/b13002-nvfp4-compat/llama-server` in place.
6. Update the `ExecStart` path in `spark-llama-router.service` and restart only when idle:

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

The installer keeps existing packages. For an upgrade, back up the installed package and sync the reviewed files into it before restarting. Preload the named encoder model on the Spark before running. Embedded padding tokens require the native encoder.

3. In the workflow, wire `JsonExtractString` (`edit_caption`) into `LlamaCppIdeogramEncode` and connect its `CONDITIONING` output to `ReferenceMultiLatent` or `BasicGuider`.

## Fallback

- **Primary fallback (`SparkTextEncode`)**: `custom_nodes/spark_text_encoder` over loopback port `18246` runs ComfyUI's native Qwen3-VL-8B encoder on the Spark independently of `llama.cpp`.
- **Secondary fallback (local CLIP)**: `CLIPLoader` (`type=ideogram4`) with an 8B `qwen3vl_8b_*` model + `CLIPTextEncode`. Do not use Qwen3-VL-4B encoders. Their hidden size (`2560`) fails in `llm_cond_norm` (expects `53248 = 13 * 4096`).

## CPU vs Live Limits

- **No deployments**: this worktree does not deploy to the Spark or live MSI ComfyUI host, does not modify shared installs, and does not queue live workflows.
- **Verified offline / CPU**: `ideogram_tokens.py`, `ideogram_wire.py`, `ideogram_encode.py`, unit tests, `scripts/ideogram_cpu_smoke.py`, and `scripts/compare_ideogram.py` run offline on CPU. With the F3 CPU synthetic fixture (`T=4`, 36-layer synthetic F32 weights with `head_count=2`, `head_count_kv=1`, `head_dim=64`, `intermediate_size=32`, CPU only) and `LLAMA_FLASH_ATTN_TYPE_DISABLED` plus `GGML_TYPE_F32` KV cache, measured max absolute error is `5.36e-7` to `5.23e-6` with min tap cosine `1.000000000`. A separate private review check (`#313`) measured `9.5e-6` max absolute error at `T=37` against native `Ideogram4TEModel`.
- **Unmeasured (`T=512`, GPU/CUDA, real weights)**:
  - `T=512` full-sequence parity, GPU/CUDA execution, and compiling or running `patches/llama-ideogram.patch` on the Spark GB10 `spark-llama-router.service` (including `nvfp4-compat` interaction).
  - Numerical comparison between real `qwen3-vl-8b-abliterated-q4` GGUF taps and native `qwen3vl_8b_int8_convrot.safetensors` (`SparkTextEncode`).
  - End-to-end Ideogram 4.6 image generation on the ComfyUI RTX 5090 host.

Never claim that quantized or modified models pass without measured parity.

## Acceptance Profiles (`scripts/compare_ideogram.py`)

`scripts/compare_ideogram.py` provides three acceptance profiles:

- `same-weights` (default): `atol=5e-3`, `rtol=1e-2`, `min_cosine=0.9999`, `max_rel_l2=0.01`. Use this for identical-weight `float32` comparisons.
- `strict`: `atol=1e-4`, `rtol=1e-3`, `min_cosine=0.99999`, `max_rel_l2=1e-3`. Use this for exact F32-KV synthetic parity.
- `real-weights`: `min_cosine=0.98`, `max_rel_l2=0.25`, with elementwise `allclose` disabled unless the caller passes `--atol` or `--rtol`. These `real-weights` thresholds are **provisional** (uncalibrated until measured on real weights). Any `real-weights` acceptance claim requires both measured numerical parity and a paired Ideogram 4.6 image check.

All profiles reject non-finite values and must fail on the three negative controls: concatenated tap-major layout, taps shifted by one, and a changed token ID.

## Test Plan

1. **Repository quality gate**:

```bash
./scripts/verify-quality.sh
```

2. **Offline unit tests** (using the ComfyUI test environment for `torch`, `numpy`, and `comfy` tokenizer imports):

```bash
uv run --no-project --python ~/.local/share/comfyui-test/venv/bin/python python -B -m unittest discover -s tests -p 'test_ideogram*.py'
```

For the CPU integration check, point `LLAMA_SRC` at the pinned patched source and `LLAMA_SERVER` at its built executable. The script generates a temporary synthetic 36-block GGUF with non-zero attention weights, verifies all taps against an independent reference, and exercises the binary client, concurrent requests, and deterministic text completion directly and through the router. It requires NumPy, PyTorch, and the `gguf-py` dependencies. This does not validate real weights or image quality.

```bash
PYTHONPATH="$LLAMA_SRC/gguf-py" uv run --no-project --python ~/.local/share/comfyui-test/venv/bin/python python -B scripts/ideogram_cpu_smoke.py "$LLAMA_SERVER"
```

3. **Offline numerical comparison**:

```bash
uv run --no-project --python ~/.local/share/comfyui-test/venv/bin/python \
  scripts/compare_ideogram.py candidate.npy reference_raw.npy \
  --profile real-weights \
  --candidate-tokens cand_ids.npy --reference-tokens ref_ids.npy
```

4. **Owner-approved Spark / live acceptance** (after building and restarting `spark-llama-router.service`):
   - Verify `POST http://127.0.0.1:18200/ideogram/encode` returns `[13, T, 4096]` `float32` bytes for valid tokens and HTTP `4xx` errors for invalid layers, out-of-range token IDs, `>512` tokens, or unloaded/non-`qwen3vl` models without crashing the router.
   - Verify concurrent `/v1/chat/completions` requests succeed before, during, and after `/ideogram/encode`.
   - Compare `LlamaCppIdeogramEncode` conditioning tensors against `SparkTextEncode` (`127.0.0.1:18246`) for the same `edit_caption` using `--profile real-weights`.
   - Run one paired Ideogram 4.6 edit workflow on the ComfyUI host to confirm image quality before accepting real Spark weights.

## Recovery Plan

1. **Spark `llama-server`**: keep `~/.local/share/llama.cpp/b13002-nvfp4-compat/llama-server` intact. To roll back, restore the original `ExecStart` in `spark-llama-router.service`, run `systemctl --user daemon-reload && systemctl --user restart spark-llama-router.service`, and verify `/v1/models` and `/v1/chat/completions`.
2. **ComfyUI workflow**: reconnect `JsonExtractString` (`edit_caption`) to `SparkTextEncode` (`127.0.0.1:18246`) or local `CLIPTextEncode` (8B `ideogram4`) while keeping the `LlamaCppChat` planner unchanged. If a workflow JSON was modified, restore a saved checkpoint with `comfygo workflow checkpoint list` and `comfygo workflow checkpoint restore --id <checkpoint_id> --output <path>`.
