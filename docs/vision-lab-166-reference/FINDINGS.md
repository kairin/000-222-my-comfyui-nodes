# Vision Lab #166 CPU preview findings

## What the evidence establishes

The reference capture came from a layout-only CPU preview. Before shutdown,
the app root and `/config` both returned HTTP 200. The configuration reported
818 components and 251 event bindings.

Two different logs have different, non-conflicting counts.

- The earlier supplied validation log contained **3 tracebacks**.
- A separate CPU preview session on 31 December 2026 contained **11
  tracebacks**.

Both runs reported the same deliberate layout-preview message.
`Layout preview only. This action requires the full notebook.` The count of 11
belongs to a different session from the earlier count of 3. The later session
did not record which control triggered each event or an event timestamp.

The later local DBOS inspection recorded the operator workflow as `SUCCESS`.
Its output value was not read.

## What the evidence does not establish

The preview replaced Python actions with the deliberate error and suppressed
load and timer callbacks. It therefore establishes interface coverage rather
than successful inference or backend operations.

- Drive was not mounted, and no Drive read was established.
- No model load, dataset operation, output save, inference, or training run
  was established.
- No tunnel, model, dataset, training, or Drive failure was established.
- The 38 captures cover 36 main interface views and 2 supplemental settings
  views. Repeated parent views and browser-revealed controls remain UI evidence
  only.

Raw runtime logs, browser profiles, prompts, private paths, session identifiers,
and user data are intentionally excluded from this reference.
