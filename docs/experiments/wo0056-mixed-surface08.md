# WO0056 mixed Surface08 diagnostic

**Disposition** — `DIAGNOSTIC_ONLY`, `accepted_parent=none`. The final checkpoint remains private. This evidence confers no checkpoint acceptance, promotion, general training eligibility, or release approval.

The single mixed diagnostic adapted NVIDIA Nemotron 3.5 ASR Streaming 0.6B from its untouched parent. Only the RNNT decoder and joint, encoder blocks 0–23, and the proven prompt fusion kernel were trainable. The frontend, tokenizer, and prompt identity stayed fixed.

## Inventory and identity

| Item | Identity or count |
| --- | --- |
| Untouched parent SHA-256 | `210214ed94039bf6bfbb9a047c7fa289628db75b103e2bf6381fa78285436a74` |
| Final checkpoint SHA-256 | `61b52af3ee290bb7f89784916a43fa0ed6e3da590f01fe1ef58905f09a847f51` |
| Final checkpoint bytes | `2553098240` |
| Parent run lock SHA-256 | `4a2def9a81e6cb1aa6ce4624143178768d10614c6992f244ff5511eae83c6be1` |
| Ordered exposure plan SHA-256 | `f7ed040f1791620e08e67b2fa78654cdcf98b4489ed506edd85134c1f6c9f6bd` |
| Admission commit / SHA-256 | `ca9989812106edfdc390d30ca4678e623defd8f8 / 540413c26e21450c548e3802fd613f017829f9a4e887f06475d10a22f651b740` |
| Approved erratum commit / SHA-256 | `46d066cecb5e0b548efe84ebb2aa0ca89709981a / 0994eadd63fa89a407abdacca0d9f4ae5da7a702508c7d6ab8bd58c811772c8a` |
| Original round-0 recovery state SHA-256 | `a1a82a733c2c3693ffc23b772e570d5fa19ff90d3c0531a8d53e034904b41931` |
| Final training receipt SHA-256 | `b9cbd8b8ee656c263dfa83534de37d2b592d79c445da9009dc3063463101edde` |
| Final evaluation receipt SHA-256 | `720d3a5524bcc7b4fe26040c23a2ff45cf816e603b6ed28ccd783cf5357b9727` |
| WO0050 reused base replay SHA-256 | `bc79412bd4fe3dbc6c72bb6d16b1a66c675716bff30c681432ad6298c006934a` |
| Curated v5 / Mistral supplement semantic targets | `32,000 / 792` |
| Curated v5 / Mistral supplement waveforms | `128,000 / 6,336` |

The [machine-readable evidence](wo0056-mixed-surface08.json) also binds both WO0055 certificates, manifest and projection digests, protected input identities, paired fidelity receipts, and each ordered evaluation scope.

## Training and recovery

The guarded run used a single NVIDIA A100-SXM4-80GB on physical GPU 1
(logical `cuda:0`), FP32 with TF32 disabled, seed 1234, physical batch 2 and
four accumulation passes. AdamW trained 633,400,352 parameters with rates of
0.0005 for the decoder and joint, 0.000005 for the encoder blocks and 0.00005
for the fusion kernel. It used betas 0.9 and 0.999, epsilon 1e-8, and zero
weight decay. D / J / E / F denote those four parameter groups. It consumed 134,336 exposures in eight equal rounds, yielding 16,792 optimizer steps. Objective, data, schedule, device, model initialization and optimizer were fixed across recovery.

| Round | Exposures | Steps | Mean RNNT loss | Round seconds | OTF ready % | Changed parameter tensors D / J / E / F | Changed running-stat buffers |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 16,792 | 2,099 | 5.324521 | 1265.8 | 99.988 | 9 / 6 / 624 / 4 | 0 |
| 2 | 16,792 | 2,099 | 3.208121 | 1127.1 | 99.988 | 9 / 6 / 624 / 4 | 0 |
| 3 | 16,792 | 2,099 | 2.768652 | 1150.6 | 99.988 | 9 / 6 / 624 / 4 | 0 |
| 4 | 16,792 | 2,099 | 2.428116 | 1118.8 | 99.988 | 9 / 6 / 624 / 4 | 0 |
| 5 | 16,792 | 2,099 | 2.193922 | 1117.0 | 99.988 | 9 / 6 / 624 / 4 | 0 |
| 6 | 16,792 | 2,099 | 2.023525 | 1150.7 | 99.988 | 9 / 6 / 624 / 4 | 0 |
| 7 | 16,792 | 2,099 | 1.922916 | 1143.1 | 99.988 | 9 / 6 / 624 / 4 | 0 |
| 8 | 16,792 | 2,099 | 1.796914 | 1155.4 | 99.988 | 9 / 6 / 624 / 4 | 0 |

Summed round wall time was 9,228.5 s. Training-stage wall time was 9,400.8 s, including rolling checkpoint writes. These are wall times, with no kernel busy-time measurement. PyTorch peak allocated memory was 18,788.1 MiB. The largest logged reserved-memory sample was 72,500.0 MiB.

The original guard rejected the microbatch leading into round 1, step 528, on a 131-token target. Step 500 was the last logged update. The fixed schedule places 527 optimizer steps before that rejection. The only complete recovery state was round 0, so no partial-round optimizer work was retained. The approved erratum resumed from that exact state under the immutable parent lock and kept the original failed-run artifacts.

The CPU proof checked every exposure and bounded the longest transformed waveform at 327,497 samples. The corrected 336,000-sample and 131-token dummy probe passed at physical batch 2, verified recovery, and made zero parameter updates. The original and resumed current loss and rolling mean loss matched exactly at all 11 logged points through step 500. This comparison checks the recovery and establishes no minibatch equivalence claim.

## Matched final replay

Batch 1, unbucketed, cache-aware context `[56, 3]` (nominal 320 ms), target `sl-SI`, FP32, TF32 disabled. The normalized view uses `sl-asr-normalization-v1`. No controller or interim replay was used. FLEURS-v2 and ARTUR-J are validation-only real gates. Piper, F5, and M5 replay the same 96 independent synthetic targets per view.

| Scope | Arm | Rows | Raw WER / CER % | Raw D / I / S | Raw empty | Normalized WER / CER % | Normalized D / I / S | Normalized empty |
| --- | --- | ---: | --- | --- | ---: | --- | --- | ---: |
| fleurs-sl-si-test-full-v2 | base | 834 | 62.722 / 19.659 | 1155 / 688 / 8486 | 1 | 52.703 / 16.423 | 1194 / 688 / 6823 | 1 |
| fleurs-sl-si-test-full-v2 | final | 834 | 54.834 / 18.114 | 992 / 786 / 7252 | 0 | 44.548 / 15.225 | 1003 / 763 / 5592 | 0 |
| artur-j-public-gate-v1 | base | 256 | 74.585 / 32.234 | 426 / 94 / 1188 | 12 | 67.453 / 29.016 | 424 / 99 / 1021 | 12 |
| artur-j-public-gate-v1 | final | 256 | 54.716 / 15.814 | 190 / 79 / 984 | 0 | 42.551 / 12.477 | 184 / 80 / 710 | 0 |
| synthetic-holdout-piper | base | 96 | 85.670 / 48.956 | 154 / 38 / 358 | 17 | 84.317 / 47.295 | 153 / 42 / 348 | 17 |
| synthetic-holdout-piper | final | 96 | 28.193 / 8.761 | 18 / 20 / 143 | 0 | 25.155 / 7.345 | 19 / 19 / 124 | 0 |
| synthetic-holdout-F5 | base | 96 | 65.888 / 27.068 | 158 / 14 / 251 | 12 | 58.230 / 24.727 | 160 / 15 / 200 | 12 |
| synthetic-holdout-F5 | final | 96 | 7.632 / 2.116 | 6 / 4 / 39 | 0 | 5.590 / 1.710 | 6 / 4 / 26 | 0 |
| synthetic-holdout-M5 | base | 96 | 67.134 / 32.601 | 186 / 8 / 237 | 17 | 61.180 / 30.838 | 188 / 9 / 197 | 17 |
| synthetic-holdout-M5 | final | 96 | 6.542 / 1.980 | 7 / 5 / 30 | 0 | 4.658 / 1.626 | 7 / 5 / 18 | 0 |

## Interpretation

Against the matched untouched base, normalized WER fell by 8.155 percentage
points on FLEURS-v2 and 24.902 on ARTUR-J. Empty hypotheses across the two
real gates fell from 13 to zero.

The comparison with historical Surface07 is mixed. Experiment 0028 reported
42.090% FLEURS-v2 and 47.532% ARTUR-J WER, versus 44.548% and 42.551% for
WO0056. Both evaluations used unbucketed batch 1, context `[56, 3]`, and the
same normalizer. Experiment 0028 replayed a preselected Surface07 checkpoint
from the fixed scale-2000 augmentation recipe on an RTX 3090. WO0056 used
the final fixed-round Surface08 checkpoint from curated v5 plus Mistral with
standard OTF augmentation on an A100. [Surface07 training and selection](0027-fixed-scale2000-surface07-topencoder-fusion.md) · [Experiment 0028 canonical replay](0028-surface07-canonical-batch1-evaluation.md)

Experiment 0031's 39.353% FLEURS-v2 and 39.974% ARTUR-J WER came from a
duration-bucketed batch-32 directional replay of controller-selected round 5,
using its original scale-8000 clean audio and OTF recipe. The different
batching, data, and selection protocol preclude a direct ranking against
WO0056's fixed-final batch-1 result. The mixed recipe gives no isolated
estimate of the Mistral supplement's effect or basis for promotion.
[Experiment 0031 pinned report](https://github.com/ulfe-lmi/slaif-asr-slovenian/blob/a7597b683530bdf0307756610730aafd79d0e479/docs/experiments/0031-surface08-scale8000-otf-augmented.md)

## WO0050 baseline parity

The fresh untouched-base aggregate SHA-256 is `bc79412bd4fe3dbc6c72bb6d16b1a66c675716bff30c681432ad6298c006934a`. Both canonical gate replays exactly matched every historical committed raw and normalized metric field, including empties and edit totals. All 1,090 reference–hypothesis pairs also matched the private historical replays. The historical aggregates omitted raw per-operation word counts. The table’s raw D / I / S values were recomputed from those exact matching predictions.

Replay timing covers each joined pass, including model loading, decoding and output. The two real gates were timed together in each real pass. The three synthetic views were timed together in each synthetic pass.

| Replay pass | Rows | Audio seconds | Wall seconds | RTF | Peak sampled device MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| base real | 1090 | 9222.7 | 1032.0 | 0.112 | 5,491 |
| final real | 1090 | 9222.7 | 983.8 | 0.107 | 5,445 |
| base synthetic | 288 | 914.9 | 223.7 | 0.245 | 5,455 |
| final synthetic | 288 | 914.9 | 194.2 | 0.212 | 5,491 |

The curated and supplemental fidelity reviews authorize only this noisy synthetic diagnostic. Prosodic variation, short-command ambiguity, nonidiomatic source wording, reduced articulation and isolated degradation remain limitations. Synthetic replay is diagnostic. The real-gate comparison does not imply promotion or production readiness.

## Replay recovery boundary

If replay fails, archive the prior private replay outputs and logs intact, then create fresh output subdirectories for the same evaluation stage. Recheck the original lock, approved erratum, final checkpoint hash, evaluation identities, baseline aggregate hash and shared GPU lock. A retry is final-checkpoint replay only. The training claim and completed checkpoint remain fixed.

## Executed commands

Paths in these commands are represented by private environment variables.
The exact launcher scripts and local logs remain with the run. The two
launcher invocations used detached, clean worktrees for the runner,
admission, erratum, OTF dependency, evaluation recipe, and NeMo. The shared
GPU lock was acquired inside each GPU stage.

- Original runner `103299605c579d006c757aea26cf0af0c1078d09` and admission `ca9989812106edfdc390d30ca4678e623defd8f8`
- Repaired runner `d65f50fdbdf9f334294079c45f2288b15b89ab87` and approved erratum `46d066cecb5e0b548efe84ebb2aa0ca89709981a`
- OTF dependency PR #54 `a7597b683530bdf0307756610730aafd79d0e479`
- WO0050 canonical cache-aware recipe `7fd3594041b13443d202262562b260d64dc8902d`
- NeMo `8044a3924bfcfe8ef71d792bb73bf274fe853575`
- NVIDIA base revision `3fc30f3e2ae5d78d462441f3ce89dda694f89bd7`
- WO0055 input evidence PR #63 `79e05ea6ca1d5aec239da00f5fa3de36a8a2c5f9`
- Python 3.12.16, PyTorch 2.7.1+cu126, CUDA runtime 12.6, nvcc 12.6.85

The CPU and GPU stages used the same isolated Python package set. The
machine-readable report includes the package versions and the nvcc binary
hash. The original canonical real-gate base replay used the calibrated
WO0050 cache-aware environment with the pinned recipe and checkpoint.
The final evaluation reused its digest-bound real-gate aggregate.

The initial probe and both fidelity audits preceded admission. Each required
its approved detached runner, the pinned runtime and model files above,
private output directories, and the shared GPU 1 lock. The initial dummy
probe used the original 320,000-sample and 128-token envelope without reading
a dataset or applying optimizer updates. The supplement audit required its
standalone 6,336-clip Stage 9 certificate, rights and text receipts, plus the
pinned protected indexes. The v5 audit required the curated 128,000-clip
Stage 9 certificate, original and selected text and review evidence, private
membership, and its standalone official validation. Each audited 256
synthetic clips with both the untouched base and pinned MediaAtlas, under the
same batch-1 cache-aware settings. MediaAtlas was an external recognizer with
real-speech training provenance. Its checkpoint at revision
`f7fbbac2fa61b95cc94e952d1fd6414c7cbb1c9e` had SHA-256
`a844bc9adb4228880a51e3b0f92e334766e62e40b5d70afb2b467c4e1c3c8e96`.

The lock deliberately binds this run's evidence, device, and exact artifacts.
It is intentionally non-reusable as-is from a clean checkout. Initializing a
new run requires fresh authorization, preflight, and a new admission and
lock. The recovery erratum covers only the original interrupted run.


```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2
export CUDA_HOME="$WO56_CUDA" CUDA_PATH="$WO56_CUDA"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/nvvm/lib64:$CUDA_HOME/lib"
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export WO56_OTF_ROOT

v="$WO55_ROOT/v5-32000"
a="$WO55_ROOT/supplement/audio"
t="$WO55_ROOT/supplement/standalone"
common=(--output "$WO56_RUN_ROOT" --checkpoint "$BASE_CHECKPOINT"
  --eval-root "$WO50_RECIPE_ROOT" --nemo-root "$NEMO_ROOT"
  --gate-runs "$WO50_BASE_REPLAY_ROOT" --synthetic-runs "$WO50_SYNTHETIC_ROOT"
  --holdout-text "$WO55_ROOT/inputs/accepted-holdout.local.jsonl")
v5_inputs=(--wo55-certificate "$v/audio/certificate.json"
  --manifest "$v/audio/training-audio-manifest.local.jsonl"
  --text "$v/selected-training.local.jsonl" --membership "$v/membership.local.jsonl"
  --selection "$v/selection.aggregate.json" --selected-review "$v/original-reviews-subset.local.jsonl"
  --original-text "$WO55_ROOT/inputs/fixed-combined-training-text.local.jsonl"
  --original-review "$WO55_ROOT/inputs/whole-file-text-decisions.local.jsonl"
  --text-validation "$v/official/base/validation.json")
supplement_inputs=(--supplement-certificate "$a/certificate.json" --supplement-manifest "$a/training-audio-manifest.local.jsonl"
  --supplement-text "$WO55_ROOT/supplement/inputs/approved-originals.local.jsonl"
  --supplement-selected "$t/selected-supplement.local.jsonl" --supplement-rights "$t/rights.local.json"
  --supplement-standalone-validation "$t/text-validation.json")
protected=(--protected-index "$WO55_ROOT/inputs/artur-j-public-gate-v1.index.json"
  --protected-index "$WO55_ROOT/inputs/fleurs-sl-si-test-full-v2.index.json")
inputs=("${v5_inputs[@]}" --joint-validation "$v/official/joint/validation.json"
  "${supplement_inputs[@]}" "${protected[@]}")
original_rev=103299605c579d006c757aea26cf0af0c1078d09
repair_rev=d65f50fdbdf9f334294079c45f2288b15b89ab87

# Original no-update dummy probe, before admission.
initial_probe_rev=bf9d21feea7ccfbff15df80443e20bd13a441da3
cd "$WO56_INITIAL_PROBE_RUNNER"
export PYTHONPATH="$WO56_INITIAL_PROBE_RUNNER:$WO56_NEMO_IMPORT_ROOT"
CUDA_VISIBLE_DEVICES=1 "$WO56_PYTHON" scripts/run_wo56.py probe \
  --output "$WO56_RUN_ROOT" --checkpoint "$BASE_CHECKPOINT" \
  --eval-root "$WO50_RECIPE_ROOT" --nemo-root "$NEMO_ROOT" \
  --approved-commit "$initial_probe_rev" --gpu-lock "$GPU1_LOCK"

# Standalone supplement fidelity audit, before mixed admission.
supplement_audit_rev=e296fea841914c7e76377ec54ef7d42dd152c2d6
cd "$WO56_SUPPLEMENT_AUDIT_RUNNER"
export PYTHONPATH="$WO56_SUPPLEMENT_AUDIT_RUNNER:$WO56_NEMO_IMPORT_ROOT"
CUDA_VISIBLE_DEVICES=1 "$WO56_PYTHON" scripts/run_wo56.py audit \
  --audit-source supplement --output "$WO56_RUN_ROOT" --checkpoint "$BASE_CHECKPOINT" \
  --mediaatlas-checkpoint "$MEDIAATLAS_CHECKPOINT" \
  --eval-root "$WO50_RECIPE_ROOT" --nemo-root "$NEMO_ROOT" \
  --approved-commit "$supplement_audit_rev" --gpu-lock "$GPU1_LOCK" \
  "${supplement_inputs[@]}" "${protected[@]}"

# Curated v5 fidelity audit, after v5 Stage 9 and before mixed admission.
v5_audit_rev=7a6b558d8b212660629fc6d03c6f27136a32c7f8
cd "$WO56_V5_AUDIT_RUNNER"
export PYTHONPATH="$WO56_V5_AUDIT_RUNNER:$WO56_NEMO_IMPORT_ROOT"
CUDA_VISIBLE_DEVICES=1 "$WO56_PYTHON" scripts/run_wo56.py audit \
  --audit-source v5 --output "$WO56_RUN_ROOT" --checkpoint "$BASE_CHECKPOINT" \
  --mediaatlas-checkpoint "$MEDIAATLAS_CHECKPOINT" \
  --eval-root "$WO50_RECIPE_ROOT" --nemo-root "$NEMO_ROOT" \
  --approved-commit "$v5_audit_rev" --gpu-lock "$GPU1_LOCK" \
  "${v5_inputs[@]}" "${protected[@]}"

# Original launcher, which stopped at the original batch guard.
cd "$WO56_ORIGINAL_RUNNER"
export PYTHONPATH="$WO56_ORIGINAL_RUNNER:$WO56_NEMO_IMPORT_ROOT"
CUDA_VISIBLE_DEVICES="" "$WO56_PYTHON" scripts/run_wo56.py check-lock \
  "${common[@]}" "${inputs[@]}" --admission "$WO56_ADMISSION"
CUDA_VISIBLE_DEVICES=1 "$WO56_PYTHON" scripts/run_wo56.py train \
  "${common[@]}" "${inputs[@]}" --admission "$WO56_ADMISSION" \
  --approved-commit "$original_rev" --gpu-lock "$GPU1_LOCK"

# Envelope proof and corrected dummy probe on the repaired runner.
cd "$WO56_REPAIRED_RUNNER"
export PYTHONPATH="$WO56_REPAIRED_RUNNER:$WO56_NEMO_IMPORT_ROOT"
CUDA_VISIBLE_DEVICES="" "$WO56_PYTHON" scripts/check_wo56_envelope.py \
  --checkpoint "$BASE_CHECKPOINT" --eval-root "$WO50_RECIPE_ROOT" --nemo-root "$NEMO_ROOT" \
  --admission "$WO56_ADMISSION" --run-lock "$WO56_RUN_ROOT/run-lock.local.json" \
  --v5 "$v/audio/training-audio-manifest.local.jsonl" \
  --supplement "$a/training-audio-manifest.local.jsonl" --output "$WO56_ENVELOPE_PROOF"
CUDA_VISIBLE_DEVICES=1 "$WO56_PYTHON" scripts/run_wo56.py probe \
  --output "$WO56_CORRECTED_PROBE_ROOT" --checkpoint "$BASE_CHECKPOINT" \
  --eval-root "$WO50_RECIPE_ROOT" --nemo-root "$NEMO_ROOT" \
  --approved-commit "$repair_rev" --gpu-lock "$GPU1_LOCK"

# Approved same-run recovery, followed by final-checkpoint replay.
repair=(--admission "$WO56_ADMISSION" --recovery-erratum "$WO56_APPROVED_ERRATUM"
  --erratum-probe "$WO56_CORRECTED_PROBE_ROOT/probe.local.json"
  --envelope-proof "$WO56_ENVELOPE_PROOF" --gpu-lock "$GPU1_LOCK")
CUDA_VISIBLE_DEVICES="" "$WO56_PYTHON" scripts/run_wo56.py check-lock \
  "${common[@]}" "${inputs[@]}" "${repair[@]}"
CUDA_VISIBLE_DEVICES=1 "$WO56_PYTHON" scripts/run_wo56.py train \
  "${common[@]}" "${inputs[@]}" "${repair[@]}" --approved-commit "$repair_rev" --resume
CUDA_VISIBLE_DEVICES=1 "$WO56_PYTHON" scripts/run_wo56.py evaluate \
  "${common[@]}" "${repair[@]}" --approved-commit "$repair_rev" --base-report "$WO50_BASE_AGGREGATE"

# The previously completed real-gate base arm.
cd "$WO50_RECIPE_ROOT"
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 \
  PYTHONPATH="$WO50_RECIPE_ROOT:$WO50_NEMO_SOURCE" \
  flock -x "$GPU1_LOCK" "$WO50_PYTHON" scripts/compare_streaming_asr.py base 320 \
  --runs "$WO50_BASE_REPLAY_ROOT" --gate fleurs-sl-si-test-full-v2 --gate artur-j-public-gate-v1
```


## Verification

- On the isolated repaired runner, `CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests` ran 599 tests with zero failures, errors, or skips.
- Tracked-Python compilation, shell syntax, and the repository hygiene checker passed on the repaired runner.
- The final aggregate extraction recomputed both score views and word-edit categories from the private predictions and verified the committed input identities, original recovery files, final checkpoint digest, and matching baseline.
- Final Markdown and JSON passed Git whitespace, repository hygiene, and targeted private-path and credential scans.
