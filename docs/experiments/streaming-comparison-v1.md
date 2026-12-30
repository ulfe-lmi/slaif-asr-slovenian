# Streaming replay results

[Protocol and commands](../streaming-comparison.md) · [Aggregate measurements](streaming-comparison-v1.json)

Interim evaluation with 2 of 24 feasible dataset measurements recorded.
Unlisted combinations are pending. The original FLEURS-v2 test split has 834
occurrences. ARTUR here means **only the separate 256-row repeatable SoX
diagnostic**. The original ARTUR-J gate and Experiment 0031 round 5 checkpoint
are ENVIRONMENT_BLOCKED. The latter was not replaced or reconstructed.
The published MediaAtlas model used real ARTUR and Common Voice data.
Do not infer an uncontaminated ARTUR ranking or a synthetic-only result for it.

Entries are normalized corpus WER / CER in percent, lower is better. A dash
means the dataset was outside that invocation. RTF and sampled peak MiB apply
to the whole subprocess. These are file throughput measurements. The original
320 ms base run was split across two processes. For exact raw metrics, edit
counts, empty predictions, timing, checkpoint and input fingerprints, see the
JSON. Records are grouped by invocation, with no speed adjustment.

| Nominal ms | Candidate | FLEURS-v2 | ARTUR diagnostic | Wall s | RTF | Peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 320 | base | — | 67.890 / 29.434 | 250.9 | 0.239 | 5445 |
| 320 | base | 52.703 / 16.423 | — | 889.8 | 0.109 | 5501 |

The 320 ms base reproduced the [historical FLEURS-v2 baseline](0028-surface07-canonical-batch1-evaluation.md)
at 52.703% WER, 16.423% CER and one empty hypothesis. Use the repository
scorer after ID alignment. NeMo's internal progress WER includes sentinel
IDs used to bind predictions and is unsuitable for reporting.

Python 3.12.16, PyTorch 2.7.1+cu126, CUDA 12.6, driver 570.153.02,
A100-SXM4-80GB physical GPU 1 only. FP32, TF32 disabled, batch size one.
The first base FLEURS replay used f0ff671. The later f167b92 amendment
adds the separately pinned diagnostic input with no change to scoring or
model settings. Cache and Unified environments used Lightning 2.4.0 and
2.6.6 respectively. Training, checkpoint acceptance and model release were
outside scope. No choice of weights was made from these measurements.
