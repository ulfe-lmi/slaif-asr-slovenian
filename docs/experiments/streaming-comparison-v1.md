# Streaming replay results

[Protocol and commands](../streaming-comparison.md) · [Aggregate measurements](streaming-comparison-v1.json)

Completed evaluation with 24 of 24 feasible real-gate measurements
and 9 of nine synthetic measurements.
The original FLEURS-v2 test split has 834 occurrences. The recovered ARTUR-J
gate has 256 clips. All match the original ordered content certificates.
The Experiment 0031 round 5 checkpoint is ENVIRONMENT_BLOCKED. A search
across the three local SSDs and the project archive did not recover it.
No other model or training run was substituted.

Entries are **normalized corpus WER / CER in percent / empty count**.
Use the JSON for raw and normalized edit totals, input fingerprints,
checkpoint hashes, exact contexts and code revisions. The MediaAtlas model
used real ARTUR and Common Voice data. Its ARTUR-J overlap is unknown.
Interpret its results as an external reference, with no synthetic-only claim.

## Original real gates

| Nominal ms | Candidate | FLEURS-v2 | ARTUR-J |
| ---: | --- | ---: | ---: |
| 320 | base | 52.703 / 16.423 / 1 | 67.453 / 29.016 / 12 |
| 320 | mediaatlas | 33.039 / 11.631 / 0 | 25.732 / 7.021 / 0 |
| 320 | unified | 40.147 / 18.108 / 7 | 55.745 / 30.835 / 26 |
| 160 | base | 53.502 / 17.141 / 0 | 69.026 / 28.882 / 12 |
| 160 | mediaatlas | 33.904 / 11.903 / 0 | 27.348 / 7.650 / 0 |
| 160 | unified | 44.996 / 20.794 / 10 | 62.516 / 36.921 / 40 |
| 560 | base | 51.819 / 16.240 / 1 | 65.837 / 27.650 / 16 |
| 560 | mediaatlas | 32.294 / 11.442 / 0 | 24.421 / 6.447 / 0 |
| 560 | unified | 35.642 / 15.200 / 5 | 49.934 / 26.242 / 27 |
| 1120 | base | 50.378 / 15.719 / 0 | 64.220 / 27.891 / 13 |
| 1120 | mediaatlas | 31.598 / 11.251 / 0 | 23.198 / 6.143 / 0 |
| 1120 | unified | 30.920 / 12.093 / 2 | 44.736 / 23.461 / 22 |

### Interpretation

At 320 ms Unified reduced WER relative to the NVIDIA base by 12.556
percentage points on FLEURS and 11.708 on ARTUR-J. Its CER increased
on both gates and it returned 33 empty transcripts in total versus 13
for the base. At 560 ms Unified had lower WER and CER on both gates
than the corresponding base run, although 32 transcripts were empty.
At 1120 ms Unified had the lowest observed FLEURS WER (30.920%),
while MediaAtlas had the lowest CER there. The small WER difference
does not establish statistical superiority. No streaming setting or
checkpoint was selected on these data.

Treat the base 160 ms and MediaAtlas non-default cache contexts as
exploratory. The base checkpoint lists right contexts 3, 0, 6 and 13.
MediaAtlas lists only 3. Although the NVIDIA model card describes a
160 ms setting, the pinned NeMo encoder warns when the requested value
is absent from the checkpoint list. Its set_default_att_context_size
method applies the value and rebuilds streaming parameters after warning.
The nominal settings do not measure conversational latency.

The 320 ms base reproduced the [historical FLEURS-v2 baseline](0028-surface07-canonical-batch1-evaluation.md)
at 52.703% WER, 16.423% CER and one empty hypothesis. Use the repository
scorer after ID alignment. NeMo's internal progress WER includes sentinel
IDs used to bind predictions and is unsuitable for reporting.

## Separate SoX reconstruction

Only the early replays below used the repeatable 256-clip diagnostic. The
audio hashes differ from the original gate. Never pool these with ARTUR-J.

| Nominal ms | Candidate | SoX diagnostic |
| ---: | --- | ---: |
| 320 | base | 67.890 / 29.434 / 12 |
| 320 | mediaatlas | 25.732 / 6.999 / 0 |

## Synthetic holdout

All three columns reuse the same 96 approved sentences at 320 ms. The two Supertonic presets do not establish independent speakers.

| Candidate | Piper | Supertonic F5 | Supertonic M5 |
| --- | ---: | ---: | ---: |
| base | 84.317 / 47.295 / 17 | 58.230 / 24.727 / 12 | 61.180 / 30.838 / 17 |
| mediaatlas | 20.963 / 6.056 / 0 | 9.783 / 2.495 / 0 | 9.006 / 2.271 / 0 |
| unified | 68.478 / 29.745 / 3 | 27.795 / 10.345 / 1 | 34.783 / 14.606 / 3 |

Each column covers the same 644 normalized reference words. All three
recognizers made more word errors on Piper than either Supertonic preset.
The gap between Piper and F5 ranged from 11.180 to 40.683 percentage
points. This is a joint effect of rendering, preset, timing and recognizer.
It cannot establish which engine produces better training data.

For a future synthetic-only study, keep engines and presets as separate
reporting groups. Compare equal text and exposure budgets on an independently
approved training pool, keeping all acoustic variants of one utterance
together. Do not rank or feed back individual holdout errors into generation.

## Throughput

RTF and sampled peak MiB apply to the whole process, including model load.
The 320 ms measurements have different process boundaries. These are file
throughput measurements, unsuitable for comparing live token latency.

| Candidate | Nominal ms | Inputs | Wall s | RTF | Peak MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| base | 320 | SoX diagnostic | 250.9 | 0.239 | 5445 |
| base | 320 | FLEURS | 889.8 | 0.109 | 5501 |
| mediaatlas | 320 | SoX diagnostic + FLEURS | 1048.5 | 0.114 | 5511 |
| base | 1120 | ARTUR-J + FLEURS | 471.1 | 0.051 | 5529 |
| base | 160 | ARTUR-J + FLEURS | 1919.4 | 0.208 | 5471 |
| base | 320 | ARTUR-J | 256.0 | 0.244 | 5449 |
| base | 320 | F5 + M5 + piper | 227.7 | 0.249 | 5449 |
| base | 560 | ARTUR-J + FLEURS | 707.5 | 0.077 | 5451 |
| mediaatlas | 1120 | ARTUR-J + FLEURS | 432.6 | 0.047 | 5513 |
| mediaatlas | 160 | ARTUR-J + FLEURS | 1905.3 | 0.207 | 5495 |
| mediaatlas | 320 | ARTUR-J | 217.0 | 0.207 | 5445 |
| mediaatlas | 320 | F5 + M5 + piper | 202.6 | 0.221 | 5485 |
| mediaatlas | 560 | ARTUR-J + FLEURS | 673.2 | 0.073 | 5467 |
| unified | 1120 | ARTUR-J + FLEURS | 573.0 | 0.062 | 5373 |
| unified | 160 | ARTUR-J + FLEURS | 3286.8 | 0.356 | 5393 |
| unified | 320 | ARTUR-J + FLEURS | 3279.1 | 0.356 | 5373 |
| unified | 320 | F5 + M5 + piper | 420.2 | 0.459 | 5367 |
| unified | 560 | ARTUR-J + FLEURS | 1655.6 | 0.180 | 5393 |

Python 3.12.16, PyTorch 2.7.1+cu126, CUDA 12.6, driver 570.153.02,
A100-SXM4-80GB physical GPU 1 only. FP32, TF32 disabled, batch size one.
The first base FLEURS replay used f0ff671. The later f167b92 amendment
adds the separately pinned diagnostic input with no change to scoring or
model settings. The paired synthetic replay uses c0df231. Cache and Unified
environments used Lightning 2.4.0 and 2.6.6 respectively. Training,
checkpoint acceptance and model release were outside scope. No choice of
weights was made from these measurements.

## Verification

The 18 subprocesses completed 14,456 file replays, including 512 separate
SoX diagnostics and 864 synthetic replays. The maximum sampled allocation
was 5,529 MiB on the device. All checks used physical GPU 1 mapped to
logical cuda:0. No other physical device was selected.

With the editable package installed in a clean Python 3.12 environment,
`python -m unittest discover -s tests` ran 536 tests with 9 skips and
no errors or failures. All six focused tests passed. Compilation of all
tracked Python files, the repository size and secret checks, and
`git diff --check` passed. No separate static type checker is configured.
An earlier system-Python 3.14 run failed outside the supported version
range due to missing audioop and an uninstalled package.
