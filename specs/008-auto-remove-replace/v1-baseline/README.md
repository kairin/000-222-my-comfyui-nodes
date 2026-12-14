# Baseline v1 Sources

This folder holds the baseline v1 files from `v1-scratch/`.

## File Fingerprints

| File | Scratch SHA-256 | Kept SHA-256 |
|---|---|---|
| `build.py` | `d8fb46b83483bcd96c61050e0413f54a100c9c42a709cd978f7cd812ef6fb19e` | `d8fb46b83483bcd96c61050e0413f54a100c9c42a709cd978f7cd812ef6fb19e` |
| `spec.py` | `8120f78ab45f0b95e240693f1084be7b535823c9662d922a5aa773456f00cfca` | `33f731c84e5abcc551248a0d375411cfe2f3f095e9d4439ff7de36221509eff4` |
| `sysprompt.txt` | `4fed2f3c1297627f1725497032c083afa542693db55c5aed8272144edc40e545` | `4fed2f3c1297627f1725497032c083afa542693db55c5aed8272144edc40e545` |
| `sysdesc.txt` | `1a8de550b88e50129846a3b45f816aef5e845273671071b57f79e6e54a598b70` | `1a8de550b88e50129846a3b45f816aef5e845273671071b57f79e6e54a598b70` |

## Workflow Fingerprint

The v1 workflow JSON (`Auto_Remove_Replace.json`) has SHA-256 `5cee0afa23ad08ae4d1a586195b2214b6c82e2610bd9bf244c53545629be1a05`.

## Changes in `spec.py`

`build.py`, `sysprompt.txt`, and `sysdesc.txt` match the scratch copies byte for byte.
Only six values changed in `spec.py`:
- The two default image names became `photo.png` and `reference.png`.
- The four model values lost their folder prefixes and kept their file names.
