# Selector inventory and decisions

| Existing path under node_library | Observed behavior | Decision |
| --- | --- | --- |
| language/spark_krea_llama/__init__.py | KreaLocalPrompt fixes the alias. KreaDescribeFiveImages calls it for each occupied slot. | Append optional choices and preserve old calls. |
| language/llama_cpp_chat/__init__.py | Chat reads router IDs. A wired benchmark_model takes precedence. | Reuse the string input for stage selection. Preserve control-row behavior. |
| language/llama_cpp_chat/web/model-dropdowns.js | Chat and SparkLlamaModel refresh IDs and log failures to console. | Extend the existing refresh action and surface errors in the editor. |
| generation/seedream_catalog/studies_models.py | Reference slots and final prompt inherit a dashboard default. | Retain per-slot selections and dashboard inheritance. |

Use advertised input modalities for image support. An ID substring cannot prove a projector is available. Reuse graph connections so users can omit a stage without paying for it. A replacement monolithic generator would duplicate prompt execution and risk changing existing conditioning.

## Adversarial review decisions

| Finding | Evidence | Decision and smallest solution |
| --- | --- | --- |
| AR-01 · unverified standalone image submission | With a missing or older Chat registration, Krea encoded and posted the default image request without a capability lookup. | Before image encoding, require a callable Chat capability validator. Reject with an update/install diagnostic when it is absent. Preserve the existing legacy text-only default request. |
| AR-02 · null model status crash | The editor mapped null status to unknown, while Chat execution called `.get` on null and failed before load. | Add one status normalizer used by inventory, initial load state and polling. Only a nonempty string is a known status. Unknown is not loaded. Loading remains bounded, issues no duplicate load and ends in the existing controlled error when status never becomes loaded. |
| AR-03 · possible stale converted-widget label | A JavaScript mock displayed the local model for a direct converted `model` input. Supported override paths and the existing editor tests passed. | Keep provisional. First confirm the installed ComfyUI version supports that converted combo connection. Reproduce in a running workflow copy before defining a correction. Do not widen linked-input semantics from unsupported mock evidence. |

Alternatives rejected for AR-01 include trusting the historical default alias and sending the image to discover compatibility at runtime. Neither supplies capability evidence before transmission. Alternatives rejected for AR-02 include special-casing only the first status read, because polling would retain the same unsafe shape.
