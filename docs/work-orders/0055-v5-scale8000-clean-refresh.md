# Work Order 0055 — Scale8000 clean audio refresh

**Status `DIAGNOSTIC_ONLY`.** The delegated reviewer specified the design on 2026-12-31. Synthesis
requires that reviewer to release the exact protocol commit. No training, GPU evaluation, publication or checkpoint
selection is in scope. ADRs [0006](../adr/0006-training-data-admission-policy.md),
[0007](../adr/0007-slovenian-first-synthetic-development-strategy.md) and
[0008](../adr/0008-artur-controller-dev-run-control.md), the
[data policy](../data-policy.md) and [training-data constitution](../training-data-constitution.md)
govern the run.

## Source and rights

Use the exact 64,000 human-reviewed GaMS v5 Scale8000 selected-training
records bound by the [WO0027 certificate](../data-certificates/sl-corpus-v5-scale8000-dataset-v1.json).
This includes 16,000 inherited v4 rows and 48,000 v5 additions. Keep the
original whole-file approval expansion and the source, generation, text and
family fields private and byte-preserved. The legacy NAS clean audio is
incomplete. None of its clips enter the refresh.

The pinned GaMS3-12B-Instruct card names the Gemma terms. Section 3.3 of the
Gemma terms disclaims Google claims to generated output and assigns
responsibility for later use to the user. Prior project approval covers the
exact internal v5 text subset. Apply the original use restrictions and keep
text, audio and derived checkpoints internal. [Pinned GaMS model card](https://huggingface.co/cjvt/GaMS3-12B-Instruct/tree/1d0b27af5748784482600d24779409e7e1dc9adc) · [Gemma terms](https://gemma.ai/resources/terms/)

Use the MIT-licensed Supertonic package separately from the OpenRAIL weights
and preset assets. The pinned model's LICENSE identifies BigScience Open
RAIL-M. Sections 5 and 6 govern use restrictions and outputs. The published
terms support this internal diagnostic subject to compliance with the use
restrictions. Third-party output rights, voice/personality rights, release
rights and downstream distribution obligations remain outside this approval.
Use only local synthesis with the eight fixed presets. [Pinned Supertonic license](https://huggingface.co/Supertone/supertonic-3/resolve/724fb5abbf5502583fb520898d45929e62f02c0b/LICENSE)

The separate [WO0054 aggregate report](../data-reports/0054-ai-linguistic-review-validation.json)
records 794 unchanged AI-approved Mistral candidate texts validated alongside
96 independently human-reviewed holdout texts. The other 710 recommendations
were 204 label checks, 155 revisions and 351 set-asides. A subsequent
operator decision confirmed internal rights for the 794 original texts.
The [separate supplement](0055-supplement-mistral-clean-views.md) has its own
combined validation and approval gates. The 64,000-row base run remains GaMS-only.

## Intake and render

Set `REFRESH_ROOT` to the project user's private runtime directory. Use
private staging with read-only `sudo -n cat` for the
two original v5 files and the two independent holdout files. The project
user owns the staged files, with mode 0600 and private directories at 0700.
The two read-only hash indexes come from the previous draft run and are
pinned by bytes and protected gate reference identity. This uses no real
speech, reference text, controller data or ASR feedback. No holdout records
enter synthesis. The holdout manifest starts `078fab68` and its original
human decisions start `f09fe275`. Full digests are in the runner.

Run the exact unchanged text-validator implementation and config jointly on
the 64,000 original v5 records and the 96 original synthetic holdout records.
The transient review input preserves both original decision streams. Require
all 64,096 decisions to match and all checks to pass, including protected
surface/number masks and cross-partition overlap and fuzzy similarity. A
failure blocks synthesis for review. Keep row-level diagnostics private.

The recipe makes 128,000 clips in two waves of 64,000. Each wave gets one clip
per original source key, with exactly 8,000 clips per preset across F1–F4
and M1–M4. Stable source-family ordering and SHA-256 ordering within families
assign the presets cyclically. The second wave switches each row to the
other preset series. Held-out F5 and M5 are excluded from rendering. Use
Supertonic 3 at revision `724fb5abbf5502583fb520898d45929e62f02c0b`, language
`sl`, eight steps, speed 1.05, batch 32 and seed namespace 5501. Order by
character length, then candidate ID, and derive each seed from the stable
wave and batch identity.

Reuse the WO0053 helper pinned at `abc317f4e488e53ffaf7779ddfca6250fcf55c95`
for waveform writes and quality checks, GPU mapping and batch sharding.
Use the same Supertonic 1.3.1, ONNX Runtime GPU 1.23.2, NumPy 2.2.6,
soundfile 0.14.0, model asset-tree digest and SoX 14.4.2 with
`SOX_OPTS=-R`. Require A100 physical GPU 1, `CUDA_VISIBLE_DEVICES=1`,
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, and the operator-supplied physical GPU UUID.
Check physical UUID against PyTorch logical CUDA 0 in the separate ASR
environment. Every fresh worker checks the same visible mask and physical
UUID before opening four CUDA-primary ONNX sessions on logical device 0.
Workers use one intra-op and one inter-op thread. The eight-worker phase is
capped at the first 88% of length-ordered batches and ends earlier above
160 characters. Start a fresh pool with at most two workers for the tail.
The 160-character limit is a conservative new cutoff. WO0053 measured the
88% tail boundary on a different corpus and does not establish v5 memory or
throughput.

A run lock prevents overlapping commands. Each batch becomes durable as a
directory after its receipt and WAVs have been written. Resume verifies
completed batch receipts and reproduces missing batches with the original
plan, voice and seed. Wave 2 can start after wave 1 receipts are complete.
Reuse the render-time final waveform measurements. Finalization performs
one independent parallel full audit across both waves, with 12 CPU workers
by default and a cap of 16, subject to CPU quota and affinity. Native checks
read the WAV header and last frame and verify the whole-file SHA-256. The
final WAVs get all original sample-based checks. Interrupted temporary
directories are outside the inventory. Outliers and checksum or provenance
failures block certification and remain available for review. Do not retry failed quality checks to select a
better sample. Stop on repeated memory or provider failures and review the
concurrency plan.

## Stage 9 and WO0056 interface

Audit each native and final WAV against its receipt and exact planned source,
voice and transcript. Validate PCM16 mono at 44.1 kHz native and 16 kHz final,
SoX conversion success, duration, silence, clipping, peak and RMS, and batch
provider success. Apply the unchanged
[`synthetic_audio_v1.json`](../../configs/data_quality/synthetic_audio_v1.json)
waveform bounds. Verify unique clip IDs and distinct native and final WAV
digests across both waves, as well as exact membership and voice balance.
Only private outlier reports contain row identifiers. Waveform screening
cannot establish pronunciation or transcript fidelity. Require a separately
documented fidelity review and WO0056 authorization before training. The delegated reviewer will handle that fidelity review under
WO0056.

The private `training-audio-manifest.local.jsonl` contains one row per clip,
ordered by wave then source key.

| Field | Contract |
| --- | --- |
| `source_key`, `candidate_id` | Unchanged v5 candidate ID, twice per key |
| `clip_id` | String `<source_key>:<voice_style_id>`, globally unique |
| `wave` | Integer 1 or 2 |
| `text`, `lang` | Exact approved target string, language `sl` |
| `audio_filepath`, `audio_sha256`, `duration` | Absolute 16 kHz WAV path, whole-file SHA-256, seconds |
| `voice_style_id`, `partition_role` | Planned preset, `selected_training` |
| `source_family_id`, `template_family_id`, `utterance_family_id` | Original v5 family fields |
| `target_text_sha256`, `batch_index`, `batch_sha256`, `seed` | Transcript and batch provenance |

The runner also includes native WAV, generator asset and CUDA provenance.
It publishes `certificate.json` last. WO0056 must verify its independently
pinned digest and require `schema_version="1.0"`, `work_order="0055"`,
`scope="DIAGNOSTIC_ONLY"`, `audio_status="STAGE9_PASSED"`,
`training_work_order="0056"` and `internal_only=true`. Bind
`manifest_sha256`, `input_sha256`, `text_validation_sha256`,
`repository_revision`, `model_revision`, `asset_tree_sha256`, and the
`stage9` thresholds and zero-outlier result. Require 64,000 semantic rows,
96 comparison holdout rows, 128,000 manifest rows, 64,000 clips per wave and
8,000 per preset in each wave. Require physical selector `1` and match the GPU device identity against
the private run receipt. Keep the hardware identifier out of committed
aggregate evidence. Verify unique two-clip membership and restrict the
manifest to synthetic training. This evidence certificate emits
`training_authorized=false`, `training_eligible=false` and
`pronunciation_review="PENDING"`. WO0056 needs its own approved decision
and the committed privacy-safe evidence digest before training.

## Execution and verification

Run against the reviewed clean commit. Materialize the pinned
helper by writing `git show abc317f4e488e53ffaf7779ddfca6250fcf55c95:scripts/build_slovenian_rate_pairs.py`
to `$REFRESH_ROOT/inputs/wo53.py` with umask 077. Keep the WO0053 environment and
verified assets external. Invoke the runner with `PYTHONPATH=.` and
`PYTHONDONTWRITEBYTECODE=1`.

1. Stage the six read-only inputs under `$REFRESH_ROOT/inputs` and run
   `python scripts/run_v5_refresh.py preflight` on CPU.
2. After the delegated reviewer releases the commit and the GPU is available, run
   `python scripts/run_v5_refresh.py render --wave 1 --approved-commit <commit> --gpu-uuid <uuid> --gpu-python <asr-python> --assets <model-dir>`
   with the pinned Supertonic Python and GPU 1 environment. Repeat for wave 2.
3. Run `python scripts/run_v5_refresh.py finalize` on CPU with the same
   pinned runtime. The initial text-preflight commit `fa4d015` remains valid
   for the audio audit performance revision. The runner verifies the original
   report and unchanged validator implementation, config and protected
   metadata. The certificate records both revisions. Review both outlier files and the certificate. Commit
   privacy-safe aggregate evidence only after the actual outcome is known.
4. Verify CPU unit tests, shell syntax, tracked Python compilation and Git
   whitespace before review. Record GPU execution, stages and checks as
   pending until they run.
