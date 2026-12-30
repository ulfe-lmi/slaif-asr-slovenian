# Work Order 0050 — Slovenian streaming inference comparison

Evaluation only under ADRs 0002, 0007 and 0008 and the data and evaluation policies.
Compare the original NVIDIA Nemotron 3.5 ASR Streaming 0.6B, the fixed synthetic
SLAIF Experiment 0031 round 5 challenger from PR #54 if recoverable, MediaAtlas
Slovenian v3 and NVIDIA Labs Unified 0.6B. Preserve the existing base and tokenizer.
No training, controller-dev access, gate-based tuning, promotion or publication.

## Fixed protocol

Use only physical A100 GPU 1, CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=1,
logical cuda:0, FP32, TF32 disabled, batch 1, no duration reordering. Use the
pinned models and contexts in configs/evaluation/streaming_comparison_v1.json.
Compare 320 ms first, then 160, 560 and 1120 ms. Cache-aware arms use sl-SI.
Unified uses sl and NeMo Speech 3.1.0 buffered stateful RNNT inference, with
left, chunk and right durations in seconds. Its language prompt requires the
newer script. Use separate environments for the two Apache-2.0 NeMo revisions.
Report nominal latency separately from measured file throughput. A file replay
does not measure live token emission or microphone latency.

Verify the full ordered FLEURS-v2 and ARTUR-J gates independently against
committed sample IDs, reference hashes, durations and WAV hashes, including after
relocation. Preserve actual local manifest digests. Only aggregate metrics may
leave the execution workspace. Treat MediaAtlas ARTUR-J overlap as unknown.
For each available arm report raw and sl-asr-normalization-v1 corpus WER/CER,
word edit counts, empties, elapsed time, real-time factor and sampled GPU peak.
Missing inputs are blocked, never replace a missing checkpoint with another round.
Check the runner with CPU unit tests, repository hygiene, compile, git diff --check
and a real GPU run. Log exact commands, revisions, availability and limitations.

## Reconstruction amendment before ARTUR-J replay

The original ARTUR-J WAVs are unavailable and the default SoX trim changes
bytes across invocations. Keep that gate blocked. Separately report a diagnostic
replay with SOX_OPTS=-R (SoX 14.4.2) using the same builder in runs/repeatable.
Two builds must match the new pinned ordered content digest. Require all
non-audio selection fields and the entire reference file to match the original.
Preserve all original gate restrictions, including validation-only use.
Never use this replay as canonical gate evidence or compare it to historical
ARTUR-J numbers as if the inputs were identical.

## Recovery amendment during the first two 320 ms runs

The original manifest was recovered from read-only storage. Its entire
pre-relocation digest matched, as did the reference file and 256 of 256 WAVs.
Return to the original two-gate protocol for every model and context. Complete
the in-flight diagnostic runs and keep them separate. Replay original ARTUR-J
at 320 ms separately for base and MediaAtlas. Reuse their verified FLEURS
measurements. All remaining invocations use both original gates.

## Paired synthetic diagnostic after the real replays

Measure sensitivity to rendering on the recovered, independently reviewed
corpus-v2 synthetic holdout. Only reuse the existing AUDIO_ACCEPTED Piper
manifest and Supertonic 3 holdout manifest. Verify the approved digests,
all WAVs, the same 96 text identities and references for each of Piper,
Supertonic F5 and M5. Run the fixed candidate models at 320 ms once per
available checkpoint, under the same runtime and scoring rules as above.
Report each style separately, count texts once, and never interpret the
288 files as independent utterances or evidence of real-speech improvement.
No new synthesis, no resolver for real references in synthetic mode, no
holdout steering or selection, no training and no acceptance decision.
Require negative tests for identity and partition violations and a GPU replay.
