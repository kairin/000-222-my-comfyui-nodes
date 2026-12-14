# ComfyUI selector contract

Read the router through GET `/v1/models`. Interpret `data[].id` and `architecture.input_modalities`. The editor reads `GET /llama-benchmark/models` and expects `models` and `vision_models`. The latter contains verified image-capable IDs. Refresh may not load a model, submit a prompt or alter graph links.

`SparkPromptModels` takes `default_model`, `description_model`, `enhancement_model` and `final_model`. Each role resolves to one STRING ID. Connect each enabled role to the receiving node's `model_override` or Chat's `benchmark_model`. Leave unused outputs unconnected. Preserve the existing benchmark Skip control and Seedream dashboard inheritance.

Validate the effective choice for the active request. Identify the failed role or node and model when the choice is unavailable or unsuitable. Explicit selections must not fall back to another alias.

For text-only legacy Krea requests, absence of the newer Chat validator preserves the existing default request. For any request carrying an image, the validator is mandatory and must approve advertised image input before image encoding or HTTP submission. Absence of callable validation is an incompatibility, not unknown permission.

Normalize router status to a nonempty advertised string value or `unknown`. Null, missing, malformed and empty status are `unknown`. Unknown is not loaded and may enter the existing bounded load-and-poll path. Inventory rendering, initial load detection and polling use the same normalization rule. A request may issue no more than one model load, and normalization must not weaken the existing deadline or terminal error handling.
