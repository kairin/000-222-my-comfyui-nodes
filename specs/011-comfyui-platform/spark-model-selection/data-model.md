# State and validation

- A router entry has a stable string ID and capability evidence from advertised input modalities. Unknown evidence cannot verify a new image choice.
- A workflow stores its default and three independently inherited or explicit choices. A connected stage override wins over a local widget. With no override, legacy nodes retain their original default.
- A refresh updates available choices independently of the stored selection. Failure leaves a stale view. A missing selection stays visible until restored or replaced. Recovery revalidates the original selection.
- Model status is a nonempty advertised string or `unknown`. Null, missing, malformed and empty values normalize to `unknown`. Unknown is not loaded and may transition through the existing bounded load path to loaded, terminal failure or timeout. One request issues no more than one model load.
- The description produces text from an image. Enhancement and formatting consume text. The graph routes the last active output to the existing native encoder.
