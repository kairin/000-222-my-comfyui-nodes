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
