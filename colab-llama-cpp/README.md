# llama.cpp on Colab

Open [`llama-cpp-colab.ipynb`](llama-cpp-colab.ipynb) in Google Colab, select a GPU runtime, and run its setup and launch cells. The notebook builds the upstream CUDA `llama-server` in the Colab VM and opens a password-protected Gradio prompt editor.

Paste a Hugging Face model, folder, or `.gguf` file URL into Gradio. The app lists matching GGUF files and downloads the selected file with the official Hugging Face Hub client. The notebook also installs the `hf` CLI for interactive model and authentication tasks. A complete file already in that runtime is reused. Model files stay under `/content/llama-gguf`; a new Colab runtime downloads them again. The notebook does not mount Drive or copy weights to Drive.

For private or gated repositories, add an `HF_TOKEN` secret in Colab. `LLAMA_APP_PASSWORD` (or `QWEN_APP_PASSWORD`) can set the Gradio login password. Without either secret, setup generates a temporary password and prints it in the cell output.

The app accepts GGUF files only. Model repositories containing only safetensors are not compatible with llama.cpp until converted to GGUF.
