# Producer evidence for 010 and 011

## Verified conditioning · 010 T002, R1–6

These synthetic examples describe the metadata inside the existing bounded envelopes. They are test fixtures, never a record of an operator's input. The legacy path retains one request without a probe. For opt-in verified operation, pin the worker independently and require a fresh status. A minimal status projection is shown below.

```json
{"busy":false,"profiles":{"ideogram46":{"type":"IDEOGRAM4"}},"identities":{"ideogram46":{"version":1,"worker":"spark-a","release":"0.48.2","type":"IDEOGRAM4","sha256":["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"],"lora_sha256":null}}}
```

Request options for text only, with no input tensors follow.

```json
{"profile":"ideogram46","text":"x","magic_prompt":false,"verified":{"request_id":"11111111111111111111111111111111","profile":"ideogram46","identity":{"version":1,"worker":"spark-a","release":"0.48.2","type":"IDEOGRAM4","sha256":["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"],"lora_sha256":null}}}
```

The synthetic reply fixture uses a single tensor named `0` filled with ones. Its complete response body has X-Spark-SHA256 `a19cf3d52be3ea43acdc8e6dd7b151328feb7d57ffa942463026ecdc8f258daa` in 010 tests/test_spark_verified_wire.py. This example tests transport binding only.

```json
{"rows":[{}],"caption":"caption","verified":{"request_id":"11111111111111111111111111111111","profile":"ideogram46","identity":{"version":1,"worker":"spark-a","release":"0.48.2","type":"IDEOGRAM4","sha256":["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"],"lora_sha256":null}},"verified_rows":[{"shape":[1,2,53248],"dtype":"float32"}]}
```

Changing any pinned weight, including replacing the first digest with 64 b characters, disqualifies that worker before submission. A null adapter cannot satisfy Magic Prompt. A matching encoder identity establishes no separate vision-planning capability. Image conditioning is distinct from visual analysis. Require separate capability and identity evidence for vision. Never advertise a vision planner from this status or infer import parity from a successful response.

| Observation | Producer interpretation |
| --- | --- |
| Pre-dispatch unavailable or mismatched | No body submitted. May try the next eligible route. |
| 503 with explicit busy admission | No execution. May advance once to the next eligible route. |
| 409 with X-Spark-Admission set to identity-rejected during pre-run verification | Refused. Stop without retry. |
| Unmarked 409, lost reply, other ambiguous failure, invalid digest or invalid reply tensors | Hold and retain route and request ID. No retries or implicit local fallback. |
| Valid bound result | Only accept matching identity, digest and finite compatible row data. |

## Storage ownership

The original 010 R13 standalone procedure uses direct pinned Hub downloads for fresh VMs and excludes weights from its Drive bundle. The separate manager specification in 000-111-google-colab, 001 FR-015–020, requires verified shared private Drive inventory including weights by default. It permits explicitly approved temporary locations and exact missing-file acquisition in an already authorized session. The standalone procedure cannot establish manager readiness. Never use its no-weight rule to remove staged manager assets or silently substitute its download path for an approved manager inventory. No storage migration, session allocation or manager code change follows from this review.

## Character batch acknowledgements · 010 T031

The producer keeps the existing content-based job ID in job.json. In that job's folder, each acknowledged submission creates submission-0001.json, submission-0002.json and so on before the first history poll for that submission. An example using a synthetic job hash follows.

```json
{"job_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","prompt_id":"p1","submission":1}
```

The ordinal starts at one per job. Detection and rendering may have different prompt IDs. Import the complete sequence using job ID and ordinal, preserving the acknowledged ID. A receipt establishes acknowledgement only. Verify history and durable output checksums before marking completion. If acknowledgement is absent, the receipt cannot be written, or a result is uncertain, hold for reconciliation. Never infer that a missing receipt permits another submission. No automatic requeue or overwrite is authorized.
