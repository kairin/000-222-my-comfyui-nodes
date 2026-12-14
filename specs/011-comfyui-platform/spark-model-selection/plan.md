# Implementation plan for Spark prompt selection

15 December 2026 · [Specification](spec.md) · [Tasks](tasks.md)

## Summary and technical context

Use existing Python ComfyUI nodes and a JavaScript editor extension. Share router inventory across the controls, persist choices in the workflow and keep inference in the existing nodes. Use bounded local requests and offline fixtures. No new service or model storage is needed.

The adversarial review added two blocking corrections. Krea image submission must stop before encoding when the registered Chat node cannot verify capability. Router status must be normalized once and reused by the editor, initial load decision and polling. Legacy text-only default requests remain compatible. Runtime type evidence closed AR-03 without an editor change.

## Constitution check

Before and after design, the work stays in the repository, retains the existing launch and sync procedure and requires no core patch, remote writes, secrets or dependency upgrade. Use uv for Python checks. Document user-facing changes in the changelog and keep release protections intact. Deployment requires a backend restart and editor reload.

## Structure and sequence

1. Review [existing controls](research.md) and the [selection state](data-model.md).
2. Implement [contracts/selectors.md](contracts/selectors.md) in node_library/language/llama_cpp_chat and node_library/language/spark_krea_llama. Preserve Seedream defaults and benchmark precedence.
3. Extend the editor refresh action in llama_cpp_chat/web. Validate missing, stale and restored selections.
4. Correct AR-01 in the Krea request boundary. Require callable capability validation for image input and retain the legacy text-only default path.
5. Correct AR-02 with one status-normalization helper. Accept only a nonempty string status value. Treat every other shape as unknown and not loaded, issue at most one load request, poll within the existing deadline and end in the existing controlled error path.
6. Have an independent reviewer bind the exact final revision, including untracked feature files, rerun focused and shared checks and reproduce the former failure boundaries.
7. After explicit live authority, create a recoverable workflow copy and execute the granular persistence, refresh, routing and rollback gates in [quickstart.md](quickstart.md).

## Correction gates

- AR-01 covers absent, older, noncallable, rejecting and exception-raising validators. No rejected image is encoded or posted. A validator returning `None` still means success. Text-only endpoint and payload remain unchanged, and approved image input still succeeds.
- AR-02 covers null, missing, malformed and empty nested status values in editor, initial and polling paths. Unknown may become loaded, existing loaded skips loading, persistent unknown respects one continuous fake-clock deadline across requests and polling, failed/error are terminal, no request loads more than once and no failed path generates.
- AR-03 is complete evidence only. Actual CPU validation rejects STRING-to-COMBO and accepts STRING-to-STRING, matching the supported override contract.
- Live refresh includes overlapping responses and removed resources. A late older response cannot overwrite the newest inventory or user choice.
- Live acceptance stops at the first missing authority, recovery, persistence, refresh, routing or unchanged-original proof. A passing final gate needs every granular result.
