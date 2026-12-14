# Choose Spark models for image prompts

This implements the [011 follow-on](../workstreams.md#proposed-follow-on--choose-spark-models-for-image-prompts) independently of the 173 inherited tasks. Existing 008 graphs, 009 migration decisions and 010 conditioning stay in place.

## US1 · Choose a model for each active stage (P1)

As a workflow author, I can select a vision model for descriptions and separate language models for enhancement and final formatting. I can also keep the workflow default.

- **FR-01** Preserve existing node IDs, positional inputs, saved selections and default `krea-qwen27b` requests. Expose an override on both previously fixed Spark prompt nodes.
- **FR-02** Resolve each role independently. Preserve explicit dashboard and benchmark overrides and make the effective model identifiable. A bypassed stage makes no request. Only the description stage needs the image in the example chain.
- **SC-01** A simulated three-stage chain uses the three selected IDs in order. Changing just the middle selection changes only that request. Legacy inputs still produce the original prompt payload.

## US2 · Refresh without losing work (P1)

As an operator, I can refresh router choices without starting inference or losing my workflow.

- **FR-03** Read the configured Spark inventory. Offer verified image input for descriptions and suitable text models for text stages. Distinguish unknown vision support from confirmed support.
- **FR-04** Preserve saved selections through refresh, outage, recovery and reopen. Show stale state and identify unavailable or incompatible selections by stage. Prevent affected requests until resolved. Never silently replace a selection.
- **SC-02** Simulated additions, removals, outages and recovery produce zero model loads or generations on refresh. A saved workflow recovers the same three selections. An incompatible choice sends no image.

## US3 · Fail safely when router evidence is incomplete (P1)

As a workflow author, I receive an actionable error before any image leaves the process when image capability cannot be verified, and an incomplete router status never crashes execution.

- **FR-05** An image request must require current, callable capability validation. A missing or older Chat integration may retain the legacy text-only default request, but it must reject an image before encoding or submission and identify how to restore verification.
- **FR-06** Missing, null and unknown model status must have one stable meaning across inventory display, initial load decisions and load polling. These states must never raise an attribute or type error.
- **SC-03** Offline regressions prove that missing or older validation sends zero image requests, legacy text-only behavior remains byte-for-byte equivalent at the request boundary, null status follows the documented load path, and repeated unknown status ends with the documented timeout or load error.

## US4 · Accept the workflow without risking the original (P1)

As an operator, I can validate independent model selection on a recoverable workflow copy and leave the original workflow, diffusion checkpoint and encoder unchanged.

- **FR-07** Live acceptance must begin only after AR-01 and AR-02 pass independent re-review and the operator authorizes a named workflow copy. Capture the original and copy state, a usable backup and a rollback procedure before runtime changes.
- **FR-08** The copy must preserve three independent selections across save and reopen, survive inventory addition, removal, overlapping refresh, outage and recovery without refresh-triggered loading or generation, and use the selected effective resources in order with the image present only in the first stage. The newest refresh and user choice must win. The diffusion checkpoint, encoder and original workflow must remain unchanged.
- **SC-04** One evidence record identifies authorization, source and copy fingerprints, backup and rollback result, persisted selections, refresh request counts, effective model/resource order, image placement and unchanged original conditioning. Any failed boundary stops acceptance without changing the original.

## Review item resolved by evidence

AR-03 used an invalid STRING-to-COMBO connection. A fresh CPU runtime validator check returned false for STRING-to-COMBO and true for STRING-to-STRING. The supported `model_override` and `benchmark_model` inputs are STRING-to-STRING. Record this as evidence only. It authorizes no editor change and is distinct from live editor acceptance.

## Scope

Local implementation and offline tests cover the correction scenarios. Authorized live acceptance applies only to a recoverable workflow copy. Model downloads, publication and editing the original workflow remain outside scope. AR-01 and AR-02 block live acceptance until their regressions and independent re-review pass.
