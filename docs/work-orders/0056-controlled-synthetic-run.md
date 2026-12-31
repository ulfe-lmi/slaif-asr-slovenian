# Work Order 0056 — One fixed-schedule Surface08 synthetic diagnostic

Status: `DIAGNOSTIC_ONLY`. The human lead approved protocol implementation on
2026-12-31. A separate review is required before invoking the GPU readiness
probe. Training requires separate authorization after that probe and CPU data
verification. Keep all data, checkpoints and execution output in private local
storage. The accepted parent remains `none`.

## Fixed training protocol

- Start at the untouched NVIDIA Nemotron 3.5 ASR Streaming 0.6B checkpoint,
  revision `3fc30f3e2ae5d78d462441f3ce89dda694f89bd7`, SHA-256
  `210214ed94039bf6bfbb9a047c7fa289628db75b103e2bf6381fa78285436a74`.
  Use NeMo `8044a3924bfcfe8ef71d792bb73bf274fe853575`.
- Train exactly 633,400,352 parameters under [ADR 0010](../adr/0010-wo0056-surface08.md).
  The four groups are RNNT decoder (14,940,160), RNNT joint (9,455,648),
  encoder layers 0–23 (604,545,024), and the proven `prompt_kernel`
  (4,459,520). Keep the preprocessor and encoder modules outside the 24
  blocks in evaluation mode. The authorized blocks, decoder, joint, and
  fusion bridge use Experiment 0031 training-mode semantics. Check every
  parameter and buffer against the base. Allow running-statistic changes
  only under the authorized modules and account for them separately.
  Preserve prompt identity and tokenizer configuration.
- AdamW with Experiment 0031 learning rates of 5e-4 for each of decoder
  and joint, 5e-6 for all encoder layers, and 5e-5 for fusion. Use betas
  0.9 and 0.999, epsilon 1e-8, zero
  weight decay, seed 1234, FP32, TF32 disabled, no scheduler or clipping.
- Effective batch eight. Probe physical batch two with four accumulation
  steps as in Experiment 0031. Fall back to one with eight accumulation steps
  only on CUDA OOM. Divide the sum of utterance losses by eight
  across the full accumulation group. Lock the passing physical batch before
  training. A training-time OOM fails the run. This diagnostic makes no
  minibatch equivalence claim.
- Consume both verified WO0055 waves once, four rounds per wave. Each round
  has 16,000 v5 exposures. Use precisely 32,000 diversely filtered texts from
  the previously accepted v5 source. Each text has four distinct rendered
  styles, one F and one M in each wave. All eight presets contribute equally
  within each wave. No v5 text key repeats in a round. If the optional supplement qualifies, mix in 792
  exposures per round (one per supplement text). Select the first 792 of
  the 794 approved originals by ascending SHA-256 of UTF-8
  `wo55:<candidate_id>`. Require each selected original in all eight voices
  with F1–F4 in wave 1 and M1–M4 in wave 2, 792 per preset. Require separate manifests and admission evidence for
  the supplement, internal TTS and ASR training rights as confirmed by the
  human lead, and joint text, family, protected-overlap and audio admission.
  Lock exactly one plan in the committed WO0056 admission certificate:
  128,000 exposures and 16,000 optimizer steps for v5 only, or
  134,336 exposures and 16,792 optimizer steps with the supplement.
  The supplemented round has 16,792 exposures and 2,099 optimizer steps. A failed or unavailable supplement can
  be excluded only before that certificate is issued. Keep only the final checkpoint.
  An interrupted run may resume only from the latest complete private
  recovery state under the same run lock, with the same model, optimizer,
  scheduler state (none), RNG state and OTF exposure cursor. Keep one rolling
  two-slot recovery record at round boundaries. Neither slot is an evaluation
  candidate. Remove recovery snapshots after verifying the final checkpoint.
  A restart from the base as a new run is outside this authorization.
- Shuffle the v5 keys deterministically within each wave using seed 1234.
  Assign the female clips to four equal key groups and the male clips to
  the next group cyclically. This spreads the two clips for each source
  across different rounds. Sort each mixed
  round by duration after membership is fixed and form similar-length
  groups of eight, shuffle groups and shuffle within groups. Use the standard
  transcript-preserving eleven-profile OTF path from PR #54 at
  `a7597b683530bdf0307756610730aafd79d0e479`. Each exposure has a fixed
  identity independent of physical batch size. Use three worker processes
  and bounded ordered prefetch of 16 microbatches.

## CPU preflight and run identity

Use the verified WO0055 audio certificate, exact local manifests, and the
original committed v5 text identity. Keep the original unchanged. Require
the private complete membership JSONL from the curated WO0055 selector and
verify the projection as the original rows minus the excluded entries
without content edits. Bind the original source hash, complete membership
hash, original and selected human review digests, selector receipt, projected
text hash and approved size of 32,000 to the curated WO0055 certificate and the independently locked
WO0056 admission certificate. Require the projected corpus to pass the
structural, protected-overlap and linguistic checks in a fresh standalone
32,000-training-row and 96-holdout-row report. The original full v5 source
failed the fresh 5% concentration and fuzzy checks and is not an input plan. Validate one clip per wave per source
key, distinct voices across waves, voice balance in each wave, exact text,
PCM16 mono 16 kHz, duration and every whole-WAV hash. Verify the original
ordered FLEURS-v2 and ARTUR-J certificates against all local references and
waveforms. Verify the certified 96-row independent holdout and its text/family
disjointness from v5. Include the certified paired F5 and M5 views when
available and verify both before including them. Bind these inputs, the OTF
profile and code revisions, training settings, ordered exposures, hardware,
software, the probe result and the batch shape in a private immutable run lock
before step one. The delegated admission must pin the immutable runner
revision, execution identity hash, probe receipt hash, and exact exposure
plan. Use the runner's `check-lock` stage on CPU to recompute the lock with
the admitted artifacts and probe receipt. Run the independent CPU `verify`
stage while approval is pending once the certificates are available. Wave
intake verifies every final PCM waveform and native hash in bounded blocks
with eight CPU workers, then consumes the results in manifest order. The
training preflight repeats the checks before acquiring the GPU lock.
The `check-lock` stage neither claims the run nor
opens the GPU lock. Training must reproduce that candidate lock against the
actual device before its first update. Use the admitted runner revision from
a detached checkout for recovery. Store the admission in a separate
committed evidence checkout so adding evidence cannot move the runner.

## Runtime and execution

Use physical A100 GPU 1 only, PCI bus ordering, logical CUDA device 0, the
isolated Python 3.12 environment, PyTorch 2.7.1+cu126, pinned NeMo and CUDA
12.6 nvcc build 12.6.85. Verify compiler version and runtime identities. The isolated runtime copies
the calibrated WO0050 Python environment, uses its existing package versions,
and adds only the separate CUDA 12.6 compiler prefix. The runner checks the
training and evaluation package pins. CPU compilation proves the compiler
can target SM80. The GPU probe verifies the actual installed RNNT kernel.
The readiness probe restores the verified base and exercises forward and
backward on dummy waveforms and token IDs, with at most 20 seconds of audio and 128 target tokens per item,
finite loss and gradient checks, and peak device memory. It reads no dataset,
takes no optimizer step. It exercises the pinned OTF worker on a generated
dummy waveform, the actual batch assembly, a separate worst-case dummy
tensor batch, and save/restore into a fresh base instance. The dummy recovery
file is discarded after the probe. Check sdist/wheel and CUDA
package identities locally. NeMo is Apache-2.0, PyTorch uses a BSD-style license,
and CUDA components remain under the [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/index.html).
The external environment and all licensed binaries stay outside Git.

## Final evaluation

WO0050's original-gate recipe at `7fd3594041b13443d202262562b260d64dc8902d`
is the reference. Replay the final checkpoint and untouched base on the same
verified inputs with batch size one, no bucketing, cache-aware context
`[56, 3]`, target `sl-SI`, FP32 and TF32 disabled. Report each real gate and
each synthetic view separately with raw and normalized corpus WER/CER,
normalized edit counts, empties, RTF, peak memory and input/checkpoint hashes.
Use no controller, early stopping, per-round validation or model selection.
Real speech remains validation-only. The result is a diagnostic only and
confers no training eligibility, checkpoint acceptance or release approval.

## Verification

Run the focused CPU tests, tracked Python compilation, repository hygiene and
Git whitespace checks. GPU readiness and the full run have separate evidence
and must remain unrun until authorized. Report missing data as blocked.

## Pretraining fidelity audit

WO0055 Stage 9 certifies audio admission only. Its expected certificate declares
internal diagnostic scope, `training_authorized=false`, `training_eligible=false`
and `pronunciation_review=PENDING`. Verify its final schema against the supplied
certificate before training.

Run the frozen untouched base and pinned WO0050 MediaAtlas on the same 256
synthetic clips per source, eight clips per voice and source duration quartile,
selected before scoring. Use the same normalizer and cache-aware `[56, 3]`
evaluator. MediaAtlas (`texdata/nemotron-3.5-asr-streaming-slovenian`, revision
`f7fbbac2fa61b95cc94e952d1fd6414c7cbb1c9e`, checkpoint SHA-256
`a844bc9adb4228880a51e3b0f92e334766e62e40b5d70afb2b467c4e1c3c8e96`) reports
training on real ARTUR and Common Voice. Keep it external and diagnostic.
Its scores and hypotheses never enter training, change text, or select
membership. Keep the untouched-base measurements separately.

After protocol review, run the supplement audit first under the shared GPU 1
lock when the standalone 6,336-clip Stage 9 receipt passes CPU verification.
It requires neither the v5 input nor the combined validation report. Run the
v5 audit only after the projected 32,000-text source passes its own Stage 9
verification. Run one source per invocation. Both sample membership and eight
random listening controls (one per preset per source) are score-independent.
Flag either model's normalized empty hypothesis and MediaAtlas normalized
WER of at least 40% for private listening. These flags are triage cues and
do not establish a synthesis error. Provide a private anonymized listening
index with relative audio links, target transcripts and both hypotheses.
Only aggregate audit evidence and digests may enter Git.

The named delegated reviewer authorized by the human lead may decide fidelity
and approve WO0056 training in a separate committed privacy-safe admission
certificate. Record the reviewer type, method, and decision provenance. Claim
listening only if it actually occurred and identify who or what did it. Bind
the exact private WO0055 certificate digest, data identities, audit receipt,
exposure plan hash and counts, and pronunciation/fidelity decision to this
one diagnostic. Keep training eligibility false. The private-to-public bridge is the
SHA-256 of each exact private certificate and validation receipt in the
committed WO0056 admission certificate. For the supplement, bind the combined
32,792-training-row and 96-holdout-row validation report and reject any
native or final waveform digest shared across the two training manifests.
Raw certificates that
contain hardware identifiers and private outputs remain local. Git evidence
may contain aggregate metrics and hashes.

During training, the shared live reporter emits step 1 and every 50 optimizer
steps with loss, exposures per second, allocated and reserved VRAM, and OTF
ready rate. The final integrity receipt requires a parameter change in each
of the four authorized groups and a stable tokenizer hash from serialized
SentencePiece bytes independent of restore-time paths.
