# Paired Slovenian synthesis at two speaking rates

**DIAGNOSTIC_ONLY.** The [protocol](../work-orders/0053-slovenian-rate-pairs.md)
produced 64,000 additional WAVs
(73.70 hours) on the same 16,000 approved sentences.
These are additional acoustic variants. The number of independent texts
and the inventory of speakers did not increase. No ASR model was evaluated
or updated.

## Inventory

| Pass | Rate | Retained | Hours | Minimum seconds | Maximum seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Initial | 0.90 | 16000 | 21.052 | 1.499 | 23.385 |
| Initial | 1.20 | 16000 | 15.789 | 1.124 | 17.539 |
| Complement | 0.90 | 16000 | 21.064 | 1.414 | 22.818 |
| Complement | 1.20 | 16000 | 15.798 | 1.060 | 17.114 |

The [first receipt](0053-v4-rate-pairs.json) and [complementary receipt](0053-v4-rate-pairs-complement.json)
give duration distributions per preset, artifact digests, code revisions,
model hashes, provider lists and GPU statistics. The original clean library
already includes all eight Supertonic training presets and Piper. Each new
pair uses one preset. The second pass swaps the M and F series with the
same preset number. Each source group assigns 50 texts to each preset per
pass. F5 and M5 remain reserved.

All inputs have role `selected_training`. The unmodified GaMS v4 source
passed whole-file human review, 16,000 of 16,000. The original
`training-text-validator-v1` report at `713648a213c291fde5cf568ac57317de891e98a4`
uses canonical config SHA256
`1ec084569b4d0129606d1c062e2b45418e6f50829bb1a6e944e57fd9c1a05705`.
It records 16,000 unique values in each of surface, number masked, entity
masked and carrier stripped views. Largest discovered family size one.
No metadata leaks, protected surface or number-masked matches, cross-partition
exact, skeleton or family collisions, or fuzzy pairs needing review were
reported against the original partition plan with 96 independent holdout
rows. This work rechecked source hashes and row schema. It inherited the
original checks without reusing the holdout or generating new text.

The existing waveform thresholds check duration, levels, clipping, active
samples and leading and trailing silence. Each slow file must exceed its
paired fast file in frames. Any failure removes both rates. The first pass
excluded 0 pairs and the second excluded 0.
Final waveform hashes were compared within each pass, against the 320,000
earlier v4 views and, for the complement, against all first-pass renders.
The delivered files were independently decoded and verified. All 64,000
final hashes were distinct with no matches to the previous inventory.
Each preset contributed 8,000 WAVs across both passes.

The original clean recording fell strictly between the two new durations
in all 16,000 comparisons in each pass. Median ratios to clean were
1.166713 and 0.875035
(initial), 1.166712 and 0.875035
(complement), slow then fast. Matching used candidate identity, preset,
text hash, source and utterance families. Duration does not establish
pronunciation quality.

## Concurrent synthesis on one A100

Each timed run used the same 16 complete batches spanning short through
long utterances, with original global indices and seeds. Each instance ran
four CUDA-primary ORT sessions with one intra-op and one inter-op thread
per session. Eight CPU processes in total handled WAV conversion and
measurement. Timings include process startup, synthesis, file writing
and screening. The benchmark files are separate and do not enter either
inventory.

| Instances | Files/s | Seconds | Mean GPU % | Median GPU % | Peak MiB | Native / final hash differences |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.3327 | 122.889 | 42.3 | 33 | 5253 | 0 / 0 |
| 2 | 12.3154 | 83.148 | 41.3 | 28 | 6951 | 0 / 0 |
| 4 | 17.1252 | 59.795 | 53.8 | 67 | 11325 | 0 / 0 |
| 8 | 18.5597 | 55.173 | 60.7 | 90 | 18613 | 0 / 0 |

All four settings matched all 1,024 sampled files and pair decisions.
Eight instances reached 2.23 times the single-instance throughput
on this sample. The long tail has a higher memory requirement. The
complementary pass used eight instances for 440 batches, then closed
that pool and ran two instances for the final 60. The two production
passes have different voice assignments and thread settings, so use the
matched benchmark above for throughput comparisons.

| Full render | Seconds | Files/s | Mean GPU % | Median GPU % | Peak MiB | Mean watts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 2565.356 | 12.47 | 46.8 | 46 | 18563 | 129.4 |
| Complement | 1027.426 | 31.15 | 92.4 | 100 | 26353 | 210.0 |

Only physical GPU 1 was visible as cuda:0, verified by UUID. Hardware
was A100-SXM4-80GB. PyTorch 2.7.1+cu126 with CUDA 12.6 performed the
device probe. The pinned ONNX graphs ran with TF32 override disabled,
no manual precision conversion and CUDA as the primary execution provider.
ORT reported CPU placement for some operations. Provider fallback on
failure was disabled. Across the first 700 seconds of the complementary
run, including startup,
610 device samples averaged 97.964% utilization. This descriptive window
precedes the transition to two instances. To reproduce it, take the
arithmetic mean of the utilization column for elapsed time below 700
in the second monitor CSV (SHA256
`f0f7cd228cd0f8e9108e1d59bcd149af7baaa3609028930e1e5721140054e503`).
These device-wide samples do not establish peak compute or power.

Supertonic 3 at `724fb5abbf5502583fb520898d45929e62f02c0b` used explicit
Slovenian, eight steps, seed 5301 and deterministic length-sorted
batches of 32. Seed derivation binds batch membership, preset and global
batch index. Both rates use the same per-batch seed. Only the synthesis
speed parameter changes within each pair. The 44.1 kHz PCM16 output is
converted with repeatable SoX dither to 16 kHz mono PCM16.

## Reproduce the run

Use an isolated clean checkout with the private, hash-verified input files
`fixed-combined-training-text.local.jsonl`, `text-validation.local.json` and
`all-views.local.jsonl` in `runs/inputs`. Stage all 16 model assets at the
relative location in [the pinned config](../../configs/tts/supertonic3_sl_multivoice_v1.json).
The script verifies the asset tree before rendering. Keep SoX 14.4.2 on PATH
with its libraries available. The sibling ASR environment supplies only the
PyTorch device probe. Reinstall the GPU runtime last because the CPU wheel
shares its Python module. Python 3.12.16 on the GPU host, 3.12.15 for CPU CI.

```bash
umask 077
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv venv --python 3.12 --seed .venv-supertonic
uv pip install --python .venv-supertonic/bin/python -e . -r requirements/supertonic3.txt numpy==2.2.6
uv pip install --python .venv-supertonic/bin/python --reinstall --no-deps onnxruntime-gpu==1.23.2
uv pip check --python .venv-supertonic/bin/python
.venv-supertonic/bin/python scripts/build_slovenian_rate_pairs.py --gpu-python ../repo/.venv/bin/python --smoke
.venv-supertonic/bin/python scripts/build_slovenian_rate_pairs.py --gpu-python ../repo/.venv/bin/python
```

The smoke test uses every 500th row after assignment and length sorting.
All 64 smoke files passed. They stay separate. Both commands require fresh
output directories. The initial render used commit
`10dbe2267c30b591f3c9b4e8326869137e5f212d`. Use commit
`7ad1a259da7c3914762c2f02ab6d408687b26825` for the parallel run. In a separate
clean worktree using the same inputs, assets and environment, make the original
output available as `runs/sl-v4-rate-pairs-v1` and use the measured digest.

```bash
.venv-supertonic/bin/python scripts/build_slovenian_rate_pairs.py \
  --gpu-python ../repo/.venv/bin/python \
  --parallel-from 830766244ced2fa2cbad874fd8e49d530efbbaf085647345dc16b78fddf5e66a
```

The original private manifest contains host paths. Its hash identifies this
run, so moving files or repeating stochastic computation can change hashes.

To verify a copy of **this run**, retain the original private candidate manifest
unchanged. Transfer only retained final WAVs under the same relative `audio`
tree. Place both original source manifests beside it in a private directory.
Use the revision containing the [aggregate run record](0053-v4-rate-pairs.json).
A different run needs its own reviewed record.

```bash
bank=runs/sl-v4-rate-pairs-v1
python3.12 -m scripts.verify_slovenian_rate_pairs --bank "$bank" \
  --source "$bank/fixed-combined-training-text.local.jsonl" \
  --prior "$bank/all-views.local.jsonl"
python3.12 -m scripts.verify_slovenian_rate_pairs --bank "$bank-complement" --complement \
  --source "$bank/fixed-combined-training-text.local.jsonl" \
  --prior "$bank/all-views.local.jsonl"
```

The verifier checks the source, prior inventory, waveform policy and original
manifest against recorded digests. It reconstructs the pairing, decodes and
rehashes every final WAV, compares the measured statistics and rebinds audio
paths in `verified.local.jsonl`. Each view has a unique ID and a shared
candidate key. `comparison.json` holds aggregate matched duration ratios.
`listen.local.tsv` interleaves source groups and preset voices. Its decision
columns start blank. The verifier refuses to replace an existing review.

## Scope and next decision

The source [text certificate](../data-certificates/sl-corpus-v4-gams-16000-text-v1.json)
has SHA256 `6c58986e51eea9b2448f2bfc84642f98c3eefc393914a4b080a1dedbddcadeb4`.
The [previous acoustic certificate](../data-certificates/sl-corpus-v4-scale2000-audio-v1.json)
has SHA256 `1651353ac2b0f1e74b8ecc3414534e7ec3161b3ed8f70bfa6b6eb0e0c2b986ab`.
Neither certificate approves these new recordings. Supertonic 3 weights are
subject to BigScience OpenRAIL-M. Keep all generated data internal. There
was no voice cloning, new human recording, real speech input, protected
reference prompt, holdout reuse, model update or publication.

No pronunciation or listening review has run. Check both rates against the
transcript, especially endings, partial words and pauses. A human disposition,
acoustic admission and an explicit subsequent work order are still needed.
Any future diagnostic should hold text, voice, exposure count and optimization
budget constant while substituting these rates for matched clean recordings.
No training schedule, new acceptance certificate or ASR improvement claim
is issued here.
