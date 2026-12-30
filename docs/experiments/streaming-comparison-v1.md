# Streaming replay results

[Protocol and commands](../streaming-comparison.md) · [Aggregate measurements](streaming-comparison-v1.json)

Interim evaluation with 6 of 24 feasible real-gate measurements
and 0 of nine synthetic measurements. Missing cells are pending.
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

Pending the original real-gate replays.

## Throughput

RTF and sampled peak MiB apply to the whole process, including model load.
The 320 ms measurements have different process boundaries. These are file
throughput measurements, unsuitable for comparing live token latency.

| Candidate | Nominal ms | Inputs | Wall s | RTF | Peak MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| base | 320 | SoX diagnostic | 250.9 | 0.239 | 5445 |
| base | 320 | FLEURS | 889.8 | 0.109 | 5501 |
| mediaatlas | 320 | SoX diagnostic + FLEURS | 1048.5 | 0.114 | 5511 |
| base | 320 | ARTUR-J | 256.0 | 0.244 | 5449 |
| mediaatlas | 320 | ARTUR-J | 217.0 | 0.207 | 5445 |
| unified | 320 | ARTUR-J + FLEURS | 3279.1 | 0.356 | 5373 |

Python 3.12.16, PyTorch 2.7.1+cu126, CUDA 12.6, driver 570.153.02,
A100-SXM4-80GB physical GPU 1 only. FP32, TF32 disabled, batch size one.
The first base FLEURS replay used f0ff671. The later f167b92 amendment
adds the separately pinned diagnostic input with no change to scoring or
model settings. The paired synthetic replay uses c0df231. Cache and Unified
environments used Lightning 2.4.0 and 2.6.6 respectively. Training,
checkpoint acceptance and model release were outside scope. No choice of
weights was made from these measurements.
