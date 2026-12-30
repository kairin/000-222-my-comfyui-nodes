# Validate the Spark selectors

## Contributor checks

From the repository root run `uv run --no-project --with pytest python -m pytest -q` for the registry suite. Run `node --test tests/spark_model_dropdowns.test.mjs` for the editor. Run `uv run --no-project --with pytest --with numpy --with pillow --with requests python -m pytest -q tests/test_spark_krea_selection.py` for legacy compatibility. Use synthetic images, mocked router inventory and a simulated completion endpoint.

Before implementing AR-01, add failing cases for missing and older Chat registrations with image input. Each case must observe zero encoding/submission POSTs and an actionable compatibility error. Keep a text-only default case that observes the original single POST and payload.

Before implementing AR-02, add failing cases where status is null at the initial read and during polling. One sequence must become loaded and complete. One sequence must stay unknown and end in the documented bounded error. Neither may produce `AttributeError` or `TypeError`. Assert one model-load request at most and patch the clock so the persistent-unknown test proves the existing deadline without waiting in real time.

## Editor acceptance on a workflow copy

After an authorized sync and backend restart, reload ComfyUI. Open a copy of a workflow and confirm the original Krea node still defaults to `krea-qwen27b`. Add SparkPromptModels. Connect description to the image node, enhancement and final formatting to two text nodes, then chain their text outputs to the original encoder. Use the [example roles](../workstreams.md#example-acceptance-run) only when compatible.

Save and reopen the copy. Change the middle model and verify the other two remain selected. Refresh with an added model, a removed selection and an outage. Check that no work starts and stale selections stay visible. Restore the router, refresh and confirm recovery. With authorized test inputs, inspect execution order and confirm only the first call carries an image. Leave the original checkpoint and encoder unchanged.

## Verification record

On 15 December 2026 the shared baseline passed with zero missing checks. The registry suite passed 132 tests. All 18 Spark Python checks passed (eight Krea, seven inventory and three existing encoder checks), along with five JavaScript editor simulations and five node library checks. To repeat the Spark suite with a ComfyUI Python environment, run `uv run --no-project --python "$COMFY_PYTHON" python -m unittest discover -s tests -p 'test_spark*.py'`.

Real ComfyUI CPU validation with mocked HTTP accepted wired overrides of stale local values and rejected invalid token limits. Two simulated chains changed only the middle model and sent an image only to the first stage. A read-only Spark inventory check found 21 IDs, 18 advertising image input. These counts can change.

Live workflow-copy save/reopen, deployment and inference remain unverified. See T012.

On 31 December 2026 offline checks passed for AR-01 and AR-02. New regressions reproduced each reviewed failure before the fixes. After the fixes, `pytest` passed 30 tests and 28 subtests across three files. The suite covered 12 Krea checks, 13 inventory checks, and five node library checks. All five JavaScript editor tests in `tests/spark_model_dropdowns.test.mjs` passed. `ruff check` passed on all five edited Python files.

The AR-01 checks confirmed zero image encoding or HTTP posts when `LlamaCppChat` lacks callable `validate_model`. Legacy text-only `krea-qwen27b` requests kept the original payload. The AR-02 checks normalized null, empty, whitespace, missing, and non-string status values to `unknown`. Null-to-loaded transitions loaded once and completed once. Persistent `unknown` status loaded once and raised `RuntimeError` at the 600 s fake-clock deadline.

Live workflow-copy acceptance in T012 remains open until independent re-review and live authorization pass. AR-03 in T018 also remains open. First check whether the installed ComfyUI version supports the converted combo connection. If it does, record displayed, serialized, and effective model IDs in the live workflow copy. Unsupported synthetic connections create no warning or code change.
