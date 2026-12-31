# Work Order 0056 — Fixed Scale8000 decoder and joint diagnostic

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
- Train exactly 24,395,808 decoder and joint parameters with audio-conditioned
  RNNT loss. Keep all other modules in evaluation mode and all buffers fixed.
  Disable SpecAugment. Check frozen tensor and buffer bytes against the base.
- AdamW with learning rate 0.001, betas 0.9 and 0.999, epsilon 1e-8, zero
  weight decay, seed 1234, FP32, TF32 disabled, no scheduler or clipping.
- Effective batch eight. Probe physical batch eight first, followed by four,
  two and one only on CUDA OOM. Divide the sum of utterance losses by eight
  across the full accumulation group. Lock the passing physical batch before
  training. A training-time OOM fails the run. This diagnostic makes no
  minibatch equivalence claim.
- Consume both verified WO0055 waves once, four rounds per wave. Each round
  has 16,000 exposures and 2,000 optimizer steps. Eight rounds total 128,000
  exposures and 16,000 steps. Keep only the final checkpoint. Failed or
  interrupted training requires a fresh run from the untouched base.
- Shuffle wave membership deterministically using seed 1234. For each round,
  sort locally by duration after membership is fixed, form balanced-length
  groups of eight, shuffle groups and shuffle within groups. Use the standard
  transcript-preserving eleven-profile OTF path from PR #54 at
  `a7597b683530bdf0307756610730aafd79d0e479`. Each exposure has a fixed
  identity independent of physical batch size. Use three worker processes
  and bounded ordered prefetch of 16 microbatches.

## CPU preflight and run identity

Use the committed WO0055 audio certificate, the original committed v5 text
identity and the exact local manifests. Validate one clip per wave per source
key, distinct voices across waves, voice balance in each wave, exact text,
PCM16 mono 16 kHz, duration and every whole-WAV hash. Verify the original
ordered FLEURS-v2 and ARTUR-J certificates against all local references and
waveforms. Verify the certified 96-row independent holdout and its text/family
disjointness from v5. Include the certified paired F5 and M5 views when
available and verify both before including them. Bind these inputs, the OTF
profile and code revisions, training settings, ordered exposures, hardware,
software, the probe result and the batch shape in a private immutable run lock
before step one.

## Runtime and execution

Use physical A100 GPU 1 only, PCI bus ordering, logical CUDA device 0, the
isolated Python 3.12 environment, PyTorch 2.7.1+cu126, pinned NeMo and CUDA
12.6 nvcc build 12.6.85. Verify compiler version and runtime identities.
The readiness probe restores the verified base and exercises forward and
backward on dummy waveforms and token IDs, with a predeclared length envelope,
finite loss and gradient checks, and peak device memory. It reads no dataset,
takes no optimizer step and writes no checkpoint. Check sdist/wheel and CUDA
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
