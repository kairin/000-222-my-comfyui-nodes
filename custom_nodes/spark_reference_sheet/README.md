# Reference Sheet and Seedream estimates

Assign one role to each active photo. Select Skip to omit a slot. Folder
selections replace individual inputs in A, B, C order. Replace character
uses one base photo and one or more identity references. Its optional target
box is relative to the base photo in left, top, right, bottom order from 0 to
999. Only the preview shows the target outline.

## Price comparison

The four local Seedream flows use the submissionProviders property to identify
the selector and two provider nodes. The panel on each enabled submission
subgraph requests a [Router estimate](https://docs.comfy.org/development/comfy-router/reference#pre-flight-cost-estimates)
for Seedream 5.5 at the selected size. It compares one sheet with the active
photo count, using placeholder URLs. The server reads COMFY_API_KEY or
`~/.config/comfyui/comfy-api-key`. No reference files or user prompts go
to the estimate endpoint. The server caches quotes for five minutes.
Estimate requests a refresh with a five-second minimum interval.

The panel shows a Router list-price comparison for both routes. The direct
endpoint is assumed to serve Seedream 5.5. The actual provider charge can
differ. Generate asks for confirmation and queues the entire workflow once.
Use only one active Seedream flow with that button. ComfyUI's normal Run
control operates independently.
