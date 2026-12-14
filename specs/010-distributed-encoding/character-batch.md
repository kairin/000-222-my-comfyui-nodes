# Ideogram 4.6 character replacement

One command processes the list sequentially. Detection and generation are
separate queue submissions so ambiguous targets can stop before sampling.
Use a single writer. Keep source photos outside the output folder.

## Prepare before GPU allocation

Create a fully transitive, hash-pinned lock of extra wheels for the matching
Python, CUDA-enabled Torch version, architecture and libc. Include custom node
dependencies, the Drive auth client and image libraries. On a matching CPU
machine run `python scripts/colab_preflight.py build extras extras.lock`.
Keep the printed digest separately and stage extras under Ideogram/Runtime.
Confirm hf is already available on the target base image or prepare its
standalone executable ahead of time. Never install packages on a GPU runtime.
Copy extras to local scratch, verify before enabling them, then use them in the
ComfyUI and batch processes. Copy and verification still consume VM time.

```sh
ROOT=/content/drive/MyDrive/Ideogram
cp -R "$ROOT/Runtime/extras" /content/extras
python scripts/colab_preflight.py verify /content/extras "${EXTRAS_DIGEST:?}" || exit 1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/content/extras/packages${PYTHONPATH:+:$PYTHONPATH}"
```

## Prepare the runtime

Use a clean, reviewed ComfyUI distribution with the same SAM 3.1, Ideogram
4.6 BF16, Qwen3-VL 8B encoder and FLUX.2 VAE filenames as the loaders in
scripts/character_graph.py and scripts/character_batch.py. The NAS label is
a relative model subfolder. Exclude weights from the bundle. Each new VM downloads them directly from Hugging Face.
Do not copy an entire workstation, credentials, history, symlinks or private
configuration. Include reviewed custom nodes and pinned dependencies.
Inventory checks file integrity, not model compatibility or licensing.

From the repository run the first command locally. Keep the manifest outside
the bundle and retain a trusted local copy. After approving the upload, GPU,
budget and runtime, use a named Colab session with the intended Google Drive
account. Use the official Colab CLI's drivemount and ssh commands. A Drive
mount exposes other files to runtime code. Use an isolated copy if that access
is unacceptable. Never publish a ComfyUI endpoint.

```sh
python scripts/colab_prepare.py inventory bundle --output inventory.json
# In the approved runtime with the reviewed scripts and trusted manifest
ROOT=/content/drive/MyDrive/Ideogram
python scripts/colab_prepare.py prepare "$ROOT/bundle" inventory.json /content/worker
```

Follow the generated COLAB_SETUP.md for reviewed dependencies. Complete the Hugging Face step below before starting the server. Start
ComfyUI from /content/worker/ComfyUI with
`python main.py --listen 127.0.0.1 --port 8188 --output-directory "$ROOT/Results/run-01/Raw"`.
Check the drive mount before startup. Use exactly this output directory
for run-01. Check available GPU memory and actual node support. Do not
run the batch against a shared queue.

## Run

Place jobs.json at the project root. Set RESULTS_ID to the ID of the Results
folder on Drive. Authorize read-only Drive metadata access for the verifier
separately from the mount. Keep credentials out of the bundle. The runner
checks a marker against the Drive API before queueing and verifies remote
sizes and SHA-256 values after each job. On failure keep the VM running
while reconciling unsynced files. No automatic shutdown. Never treat the VM
as storage. Only stop after all jobs are accounted for, the queue is empty
and the final Drive check passes. Forced termination can lose unsynced data.

Use the same run directory and frozen model manifest on resume. Version 2
uses image content, caption, seed, selection mode and mask instead of the
source filename. Never resume a legacy run under the new key scheme. Set authorized to true only for permitted
inputs. Use a clean, single-character reference. The first example opts in
to automatic selection only for a known solo portrait. SAM can miss people.
For groups, supply a reviewed source-size black and white mask with only
the selected person white. Omit both selection fields for a detection draft.

```json
[
  {"source":"Inputs/solo.png","reference":"References/hero.png","authorized":true,"single_person":true,"seed":42},
  {"source":"Inputs/group.png","reference":"References/hero.png","authorized":true,"mask":"Masks/selected.png","seed":43}
]
```

```sh
python scripts/character_batch.py "$ROOT/jobs.json" /content/worker/ComfyUI "$ROOT/Results/run-01" --drive-results-id "${RESULTS_ID:?}"
```

Each job has a hash directory. Review candidate masks, raw renders and
result.png. A done marker verifies the result bytes. It does not certify
identity. A submission error stops the batch. Inspect ComfyUI history and
the run folder before retrying. Existing incomplete directories are held.
Use a new run for changed runtime versions. Confirm Drive sync independently
before ending the session and verify shutdown and unit usage.

## Live acceptance

Start with synthetic inputs. Check a single subject, a selected subject in
a group, a missing target and an interrupted run. Require one output for each
accepted edit, no duplicate on resume, same dimensions and exact RGB outside
the mask. Compare reference resemblance, pose, action, boundary seams and
bystanders by eye. Reject visual failures even when the pixel check passes.
An initial mask clips changes to the existing silhouette. Different outfits,
hair or body shapes can require a deliberately expanded mask.

## Required model preparation with the Colab and Hugging Face CLIs

1. Stage the runtime without weights. Never restore models from Drive.
   Before launching ComfyUI, verify the official `hf` CLI is on the runtime
   PATH. Check the account, mounting permissions and budget first.
2. Grant the trusted notebook access to a read-only Colab Secret named
   `HF_TOKEN`. Accept any gated model terms for that Hugging Face account.
   Never put the token in a CLI argument, Drive, bundle or source file.
   CLI kernels without notebook secret access must stop. Test this in the
   intended session before committing to a long run.
3. Place the reviewed list at MyDrive/Ideogram/models.json. Each array item
   has repo (owner/name), revision (full 40-character commit), file (Hub
   path), target (relative to ComfyUI/models), bytes (integer) and sha256
   (64 lowercase hex digits). Use the exact loader paths. GGUF planner
   variants, including uncensored models, can be staged under llm/. They
   need their own compatible loader and do not replace Ideogram conditioning.
4. Keep the approved list locally. From the repository on the workstation,
   select an existing idle session with Drive mounted. Run the following
   commands after approving the transfer. Replace SESSION with its name.

```sh
colab sessions
python scripts/colab_models.py SESSION "$(sha256sum models.json | cut -d' ' -f1)"
```

The wrapper checks session status, then uses colab exec. It creates a
nonsecret .env in MyDrive/Ideogram and rejects unexpected settings. Each
missing file downloads via hf download into temporary runtime storage.
Existing files must match. A verified file is linked into place without
overwriting. A rerun rechecks completed files. Downloaded weights expire
with the VM. PASS confirms integrity of listed weights only. Confirm node
compatibility, remaining disk, GPU fit and a test image separately.

### Mandatory SSH access

Use an existing approved session. Confirm an interactive shell with
`colab ssh -s SESSION`, exit, and reconnect. Never use bare SSH or proxy
auto-creation for recovery. The model launcher requires two successful
`colab ssh -s SESSION -- cat /proc/sys/kernel/random/boot_id` calls and
checks the same boot ID inside the kernel before touching Drive or fetching
weights. This checks continuity, not a substitute for SSH authentication.
If access fails, stop and check the session. Do not allocate a replacement.

## Optional gold hoop and cross finishing pass

Place the reference alongside the batch manifest. For a reviewed adult-only job,
add these fields to its JSON object.

```json
{
  "jewellery_reference": "gold-hoop-cross-reference.png",
  "all_visible_men_are_adults": true
}
```

Omit both fields to keep the original job and cache key. Enabled jobs use
matched-pair-v2 so an older clipped result cannot satisfy the new job.

SAM 3.1 finds the men and two visible anchors per subject. Ideogram 4.6
renders a full reference edit per person. SAM then segments gold jewellery
on the raw render. The runner ranks nearby vertical detections by width
then height, crops one piece and places that same piece at both anchors.
A pendant may extend past the torso. The runner rejects off-frame placements
and overlap with another detected man. It checks both copies against the
raw template and checks every pixel outside their combined mask.

Include ComfyUI ImageToMask, ImageCrop, CropMask and ImageCompositeMasked.
Each job saves raw renders, SAM candidates, the selected RGB mask, paired
mask, coordinates, reference digest, model, seed and matched PNG in Results.
Drive verification covers these files. A missing pair or failed pixel check
requires review. Inspect subject count, chain completeness, lighting and
occlusion before accepting a batch. Geometry alone cannot verify a cross.
Completed jobs with verified result hashes skip generation on rerun.
Interrupted jobs remain held for inspection.

## Training candidates and depth comparisons

For a reviewed source add the following fields to its authorized manifest
entry. Use the actual reviewed candidate IDs for that image. Put the original
and its matching Review folder under the manifest directory.

```json
{
  "variation_mode": "training",
  "boxes": "Review/000/boxes.json",
  "approved_ids": [1],
  "seed": 3510
}
```

The runner checks the original filename, SHA-256 and size. It reuses SAM
candidate masks and the stored nearest IDs for apple-h, apple-l, mono,
nested, v2 and the largest-area baseline. Ties, missing or unapproved
subjects stay in review. A supplied full-size edit mask limits the character
edit to its intersection with the resized SAM mask. Supply that mask to
protect clothing. The separate optional jewellery pass targets all detected
men. Depth selects subjects and does not condition the diffusion model.

Training uses the base seed plus branch index modulo 2^63. For a controlled
comparison set variation_mode to comparison. Matching seeds and masks share
a cached result. Omit variation_mode for the original single-job behaviour.
Each variants-*.json report maps branches to result directories (id/result.png),
seeds and exact RGB duplicates within the job. Review candidates visually for
near duplicates and identity drift. Keep each source SHA-256 in one dataset
split. The report does not certify any image for training.
