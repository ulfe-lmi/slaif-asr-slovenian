# Work Order 0053 — Additional synthetic training views

The operator requested actual additional training data. Generate local audio
candidates for future synthetic-only diagnostics. No ASR model or parameter is
in scope. Follow ADRs 0006–0008, the data policy and training-data constitution.
No holdout predictions, real speech, real references or Mistral drafts may
inform rendering or membership. No selection by ASR difficulty.

## Fixed inputs and design

Reuse exactly the 16,000 GaMS v4 selected_training sentences in the committed
sl-corpus-v4-gams-16000-text-v1 certificate. Require TEXT_ACCEPTED, the original
whole-file human approval, original validation report and original text hashes.
The existing source covers 40 groups of 400, was checked against the protected
indexes and independent synthetic holdout, and has full linguistic review.
Inherit source, register, target text, review, family, partition and generator
provenance unchanged. No new text, authentic data, controller, gate, blind test,
or holdout construction. Reject any changed input. This is a separate view
bank, never a new independent corpus or an automatic training schedule.

The nine existing clean voices cover the default rates. Add a matched
within-preset pair per text at Supertonic 3 speed 0.90 and 1.20 to cover
slower deliberate speech and faster conversational speech. Vary duration at
synthesis, preserving the original string and model. Assign exactly 50 texts
per M1–M4 and F1–F4 preset within each source group by stable hash ordering.
M5 and F5 stay excluded. Target 32,000 additional recordings. No voice
cloning or custom styles. Reuse the pinned external Supertonic 1.3.1,
Supertonic 3 assets, eight steps and explicit sl language with a dedicated
rate-pair configuration. Seed 5301 and deterministic length-sorted batches of
32 with recorded per-batch seeds. Physical A100 GPU 1 only, CUDA device 0
after visibility restriction. Require the shared policy and CUDA primary
provider for every ONNX session. CPU is only for orchestration, conversion
and checks. No silent fallback.

## Verification and release boundary

Use the existing synthetic_audio_v1 thresholds for 16 kHz mono PCM16.
Record native 44.1 kHz hashes and ordered conversion, check duration, levels,
clipping, active and boundary silence, transcript and family identity,
duplicates within the new bank and against the hash-verified 320,000 v4
views. Require both rates and a longer slow rendering for every pair.
Quarantine a failing pair together and report the shortfall. No silent retries
or threshold relaxation. Do not claim acoustic acceptance on incomplete
checks. A separately authorized audit of pronunciation and transcript fidelity
is needed before training. Neither training eligibility nor model use, real
speech quality, additional speakers, publication or licensing exceptions follow.

Keep all text, WAVs, paths, manifests, per-row failures and logs private.
Maintain the Supertonic OpenRAIL-M restrictions and the repository's internal
usage boundary. Only code, tests, protocol and privacy-safe aggregate evidence
enter Git. Run focused CPU tests including refusal cases, a pinned GPU run,
full unit discovery, tracked Python compilation, repository checks and
git diff --check. Document any environment block, counts, hashes, durations
by rate and preset, failures and limitations in the agent report.

## Additional verification before delivery

Before inspecting the production results, specify a descriptive duration
comparison for every retained pair. Match the v4 clean view on candidate,
source and utterance family, target hash and preset. Report frame-count
ratios to that view and the count that strictly bracket it. Do not select,
retry, exclude or approve anything based on this comparison. No audio from
another partition and no ASR output enters this check. Verify the transferred
WAVs independently and create a private listening sheet with blank decisions.

## Operator amendment for concurrent synthesis

The operator asked to use concurrent synthesizer instances on physical A100
GPU 1. Preserve the running render at its committed revision. Once it
finishes, benchmark 1, 2, 4 and 8 independent Supertonic instances in fresh
processes, each with single-thread ORT sessions. Use the same 16 complete
batches spaced across the length-ordered plan including its endpoints.
Keep the original batch indices, seeds, rate and voice assignments. Measure
end-to-end wall time including startup, writing both WAVs and screening.
Report device utilization, memory, clips per second and native and final
hash agreement against the original. No other GPU workloads during timing.
Benchmark replicas never enter the candidate inventory.

If a setting reproduces all sampled native and final files and dispositions,
use the fastest such setting for a separate, complementary production pass.
Swap M1–M4 with F1–F4 respectively within the original assignments. Use
the same assignment order, global batch IDs, seed derivation, speeds and
screening. This supplies the other preset series for each sentence without
changing the text, linguistic counts or held-out voices. Prohibit collisions
against both previous inventories. Record the second run separately and
verify the delivered copy against its own receipt. Keep all restrictions
above. No model training, exposure schedule or audio acceptance decision.

Before starting the benchmark we observed single-instance memory grow
from below 4 GiB through batch 440 to over 16 GiB near the end. Eight
concurrent long batches could exhaust the device. Release the first pool
after 440 batches and run the last 60 using the fastest equivalent tested
setting up to two instances. Benchmark batches remain spaced across the
whole plan, so only one worker gets the longest batch.
