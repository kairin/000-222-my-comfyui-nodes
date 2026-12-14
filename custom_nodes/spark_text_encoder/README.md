# Spark Text Encode

Use a second GPU machine for native ComfyUI prompt encoding. The client returns
`CONDITIONING` and the exact text sent to the base encoder. The image sampler,
reference latents and VAE stay on the ComfyUI host. The service is independent
of llama.cpp. Its first supported profile is Ideogram 4.6.

## Server installation

Use the same trusted ComfyUI release on both hosts. The tested combination is
ComfyUI 0.48.2, Python 3.12 on Linux ARM64, PyTorch 2.12.1 with CUDA 13.0,
torchvision 0.27.1 and transformers 5.12.1. Adjust the wheel source if your
hardware requires a different build. Start at the root of this repository.

```bash
base="$HOME/.local/share/spark-text-encoder"
mkdir -p "$base/weights" "$HOME/.config/systemd/user"
cp -R custom_nodes/spark_text_encoder "$base/"
cp "$base/spark_text_encoder/systemd/spark-text-encoder.service" "$HOME/.config/systemd/user/"
cd "$base"
git clone --depth 1 --branch v0.48.2 https://github.com/Comfy-Org/ComfyUI.git core
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
grep -v '^comfyui-' core/requirements.txt > deps.txt
uv pip install --python .venv/bin/python -r deps.txt transformers==5.12.1
```

Place the [encoder and Magic Prompt adapter](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)
in `weights/` under their original filenames, subject to their license.
Use absolute paths in the server configuration. The client can select profile
names only. Set the correct path to uv in the example unit if needed.

```bash
cat > profiles.json <<EOF_CONFIG
{"ideogram46":{
  "type":"IDEOGRAM4",
  "files":["$PWD/weights/qwen3vl_8b_int8_convrot.safetensors"],
  "magic_lora":"$PWD/weights/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
}}
EOF_CONFIG
systemctl --user daemon-reload
systemctl --user enable --now spark-text-encoder
curl -fsS http://127.0.0.1:18246/health
```

The health check confirms the process responds. The first request loads the
weights. Restart the service after changing weights or profiles. The single
worker serializes requests and holds the last encoder in memory. Stop the
service to release GPU memory. Use only on trusted machines. The service
binds to loopback and trusts local users. Never expose its port to the LAN.

## ComfyUI installation

1. Copy this directory as `custom_nodes/spark_text_encoder` in ComfyUI.
2. Configure the SSH alias `spark-encoder-host` for your server. Verify the
   host key and confirm that batch SSH works. Install the tunnel unit from
   the repository root and restart ComfyUI when idle.

```bash
mkdir -p "$HOME/.config/systemd/user"
cp custom_nodes/spark_text_encoder/systemd/spark-text-encoder-tunnel.service "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable --now spark-text-encoder-tunnel
curl -fsS http://127.0.0.1:18246/health
```

3. Duplicate the local workflow. Replace its CLIP loader, Magic Prompt
   branch and CLIP Text Encode with **Spark Text Encode**. Connect the
   prompt, dimensions and Magic Prompt toggle. Connect conditioning to
   BasicGuider for generation or ReferenceMultiLatent for editing.
   Connect expanded_text to PreviewAny. For edits also send the reference
   image to the node. The image is used only for Magic Prompt. Keep local
   reference conditioning in place.
4. Test a short fixed prompt with Magic Prompt off. Ideogram returns 53,248
   features per token. Then test with it on. The native LoRA modifies
   prompt generation only. The original encoder reads the expanded caption.
   Use the original local workflow when the server is unavailable.

The tunnel carries prompt text, optional RGB tensors and conditioning. No
pickle or client-supplied model paths are accepted. Messages are limited
to 512 MiB. Native output metadata must contain tensors or JSON values.
Profiles for other CLIP types need their own compatibility tests, particularly
for multimodal inputs, custom tokenizers, embeddings and scheduled LoRAs.
Only the Ideogram profile is validated here.

Run transport tests from the repository root with ComfyUI's environment.

```bash
uv run --no-project --python "$COMFYUI_DIR/.venv/bin/python" python -m unittest discover -s tests -p test_spark_text_encoder.py
```

## Verified native routing (opt-in)

Keep ComfyUI in charge of sampling and decoding. The planner may use the
standard llama.cpp interface independently. This node needs neither a
patched llama.cpp server nor a cloud account. It does not call Dynamo,
download models, start an SSH connection or allocate a GPU on another
provider. The [Feature 010 decision record](../../specs/010-distributed-encoding/plan.md)
sets the tests required before a change of provider.

With neither variable set, existing workflows continue to send one request
to the original SSH forward on port 18246. Keep the client and server on
matching ComfyUI releases. Roll out the server side first.

1. Give the worker a unique name through `SPARK_ENCODER_WORKER` in its
   service environment, for example `spark`. The worker hashes its profile
   files at startup. Check the release and compare each hash with a trusted
   source, including the Magic Prompt LoRA when configured. After changing
   weights or adapters, revalidate the files and restart the worker before
   accepting new verified requests.
2. Review `GET /v1/status` through each separately authenticated local
   SSH forward. Use the profile's identity and the local port to create
   the operator file following the [JSON example](../../specs/010-distributed-encoding/contracts.md).
   The example contains a dummy digest. Use the actual ordered hashes,
   including the LoRA hash if present. A null LoRA requires Magic Prompt off.
   Keep the file outside the repository and writable only by the operator.
3. Set `SPARK_ENCODER_ROUTES` in the ComfyUI process to the absolute path
   of that JSON file. Start with one entry. A second entry must have a
   different worker name and local port but the same release, type and
   weight hashes. A workflow selects a profile and cannot set the address.
   No cloud or public endpoint belongs in this list.
4. Validate the configured view and a known synthetic caption before using
   a real input. A fresh capability check is advisory. Only the worker lock
   admits a request. An explicitly busy worker may be skipped. Once execution
   is uncertain, record the request ID and check the worker before deciding
   whether to submit again. No automatic resubmission or change of provider
   occurs in that case. Never share prompts or images in failure reports.

To roll back, remove the client variable and restart the client when idle.
Restore the original single forward. The upgraded server accepts legacy
requests. Removing the server variable on its next restart also disables
the verified identity advertisement. An explicit switch to the local
workflow remains available. Use that workflow if the remote service fails.
