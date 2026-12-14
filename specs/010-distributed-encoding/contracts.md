# Verified native protocol v1 (T002)

The operator sets SPARK_ENCODER_ROUTES to an absolute local JSON file path on the client. Absence selects unchanged legacy mode. Each key is a profile. Each value is an ordered list of one or two records with distinct loopback ports and worker names. Each record contains port and identity. Identities must match across candidates except worker. Example using synthetic hashes:

```json
{"ideogram46":[{"port":18246,"identity":{"version":1,"worker":"spark","release":"0.48.2","type":"IDEOGRAM4","sha256":["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"],"lora_sha256":null}}]}
```

Server opt-in via SPARK_ENCODER_WORKER (short ASCII identifier). Obtain release from comfyui_version.__version__ in the service environment. Hash actual files once at startup. Detect replacement before status, under lock before execution and after execution. Changed artifacts disable verified mode for that profile until restart. Old clients still work.

GET /v1/status adds busy (boolean) and identities (profile to identity) to legacy status on verified servers. Probe fresh before every attempt. Never submit on mismatch, missing identity, unsupported type, busy, malformed probe, or absent adapter when magic_prompt is true. Client configuration is trusted, workflow values cannot supply endpoints.

POST /v1/encode uses the existing bounded envelope plus options["verified"] = {"request_id":32 lowercase hex characters,"profile":"ideogram46","identity":the pinned identity}. Echo this object in result metadata under verified. Also include verified_rows, an ordered list of {"shape":[1,T,53248],"dtype":"float32"} per conditioning row. Accept float32, float16, bfloat16 and finite tensors with positive T. Preserve legacy caption, rows and masks. SHA-256 of exact response body in X-Spark-SHA256. SSH authenticates the peer.

| Observation | Action |
| --- | --- |
| Unreachable before POST or mismatched probe (e.g. actual hash begins b instead of a) | Skip with redacted reason. No body submitted. |
| Lock busy | Server returns 503 with X-Spark-Admission: busy before execution. Only this explicit rejection may advance after submission. |
| Identity mismatch under lock | Reject with 409 and no execution. Client stops. |
| Timeout, disconnect, unmarked 503, invalid reply, unexpected status after submission | Hold with request ID. No replay or hidden provider change. |
| Valid reply | Check ID, profile, worker, hashes, digest and tensor properties. Return original node outputs. |

Only verified client calls use the additional fields. Use short probes and bounded total wall time. Only the explicitly configured port at 127.0.0.1 is allowed. No automatic retry after uncertainty.
