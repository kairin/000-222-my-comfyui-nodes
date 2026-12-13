# AI CLI Image Generator

[Download the example workflow](cli-image.json). This optional Linux package runs a local coding agent with the account of the ComfyUI service user. Each generation can consume account quota. The node cannot verify the price, model version or remaining allowance.

## Set up a trusted server

1. Copy `custom_nodes/spark_cli_image`, `spark_reference_sheet` and `spark_civitai_export` from this repository into the ComfyUI custom nodes directory. Use the current formatter for CLI metadata.
2. Install the selected CLI as `~/.local/bin/codex` or `~/.local/bin/agy`. Sign in as the service user.
3. Restrict access to trusted users. Anyone who can submit a graph can turn on the node and run an agent under this account. The agent can read local files. Use only trusted prompts and references.
4. Set `SPARK_ALLOW_CLI_IMAGES=1` in the ComfyUI service environment and restart the service. Remove this setting and restart to disable CLI access.

## Run the example

When either switch is off, the node shows both settings in CLI run details. It skips generation and saving.

Select a reference and enter the brief on Reference Sheet. Check the prompt and the preview. The generator receives the composite. For text alone, disconnect both generator inputs and enter the prompt directly. Select the provider and turn on **enabled** before you run. Change **run_id** to request another result with the same inputs. This number controls the ComfyUI cache. It does not set a seed.

```mermaid
flowchart LR
    A[/Images and brief/] --> B[[Reference Sheet]]
    B --> P[/Preview and prompt/]
    B --> C{CLI provider}
    C --> D[[Codex]]
    C --> E[[Antigravity]]
    D --> F[Validate image]
    E --> F
    F --> G[(Save Image)]
    G --> H[[Civitai export]]
    F --> I[/Run details/]
```

The CLI receives a temporary work directory and a limited environment. The node removes the work directory after each run. CLI history and provider copies can persist. Antigravity can return a JPEG in the conversation folder. The adapter checks only the returned conversation ID when the work directory has no result.

The node makes no automatic retries. Check account usage before you retry an interrupted job. The export records the provider and available prompt. It cannot recover a hidden model name, sampler or seed.
