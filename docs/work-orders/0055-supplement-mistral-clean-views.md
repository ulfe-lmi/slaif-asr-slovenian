# WO0055 supplement — Internal Mistral clean audio

**Certified outcome.** The standalone bank contains 6,336 Stage 9-passed
clips from 792 unchanged source texts. The later curated joint text
validation passed, as did the audit for native and final WAV digest overlap
between the two certified banks. WO0056 still owns fidelity review and
training authorization.

[Exact reproduction commands](0055-reproduction.md) ·
[Curated WO0055 plan](0055-curated-v5-32000.md) ·
[Standalone audio evidence](../data-reports/0055-standalone-supplement-audio.json) ·
[Diversity and blind review](../data-reports/0055-text-diversity-and-blind-review.md)

**Scope `DIAGNOSTIC_ONLY`.** The GaMS v5 base refresh takes priority. This
supplement has a separate validation gate and is outside the base job and its
manifest. Supplement GPU execution requires the delegated reviewer's separate
approval. A failed supplement check does not change the base decision.

## Scoped provenance and rights

The operator identifies the research deployment as Mistral 5 Nano, with
unknown weight revision, and confirms internal TTS and ASR training rights
and permission for distillation in this deployment. This scope covers only
the 794 exact unchanged AI-approved texts with SHA-256
`42b998338222dfc65b42b1840716c5419180691d50fc506177592103cc2482ad`.
Keep the source metadata, alias, license marker and original hashes unchanged.
Keep deployment routing and credentials private. Record the scoped decision
in a separate private rights sidecar. No public checkpoint identity, rights
for the other 710 draft rows or publication rights are asserted.

WO0054 AI linguistic approval remains distinct from v5 human review and from
the later operator rights attestation. The planned use consumes text outputs
and uses ordinary RNNT ASR loss. Teacher weights, logits, and an additional
distillation loss remain outside scope. The delegated WO0056 fidelity review
and separate training authorization still apply.

## Exact intake and synthesis plan

Order the 794 originals by ascending SHA-256 of UTF-8
`"wo55:" + candidate_id`. Retain the first 792 and set the last two aside
solely for batching. Verify complete original AI review coverage and each
source-row byte hash before choosing any row. Preserve matching original
review bytes and the original v5 and holdout review bytes. A derived
training-role projection changes only the supplement partition role and
keeps the original source marker untouched.

Run the exact unchanged text validator with the original config and both
pinned protected indexes on 64,792 training-side texts (64,000 exact v5,
792 projected supplement) and 96 independent holdout texts. Require 64,888
matching review decisions and all checks to pass before mixed training. No
threshold changes or other membership adjustments. Report failure first
and preserve private review evidence. No Mistral corpus reaches the base
manifest. Execute the CPU gate with
`python scripts/preflight_v5_refresh_supplement.py --root "$REFRESH_ROOT"`.

Apply the base Supertonic 3 recipe and CUDA isolation. Plan 6,336 clips
across two waves of 3,168, with four F presets per source in wave 1 and four
M presets in wave 2. Each wave has 99 batches of 32 and 792 clips per preset.
Keep all eight style views attached to their original source key. Apply the
base per-clip Stage 9 checks and disallow duplicate WAV digests within the
supplement. Before mixing, compare against the certified refreshed v5 manifest
and require zero WAV digest overlap.

The supplement uses the base manifest fields, including integer `wave`,
under a separate private root. Its certificate adds the original supplement
source/review and scoped rights hashes, selected digest and standalone
validator report digest while retaining the base geometry and provenance
fields. A later mixed-training review must bind the successful joint validator
report digest and the base manifest SHA-256 separately. Expected values are 792 supplement semantic rows,
96 comparison holdout rows, 6,336 manifest rows and 3,168 per wave with the
four planned presets. Model training and promotion remain separate decisions.

## Standalone synthesis review

The same unchanged validator can first assess the exact 792 supplement texts
and the 96 original holdout rows with both protected indexes and all 888
matching decisions. Run the preflight with `--standalone` in parallel with
the joint check. A standalone pass may support separately approved synthesis.
The independent joint 64,792+96 verdict is mandatory before the supplemental
audio can enter mixed training, regardless of render order. Use the same
operator-managed exclusive GPU 1 lock for both render waves.

The standalone check returned machine `TEXT_ACCEPTED` with 792 candidate
texts, 96 independent holdout texts and 888 matching original decisions.
Protected, cross-partition and fuzzy checks reported zero hits. The base and
joint gates run independently.

Use `scripts/run_v5_refresh_supplement.py render --approved-commit <commit>
--gpu-python <asr-python> --assets <model-dir>` in the pinned WO0053
environment. The runner acquires the common `$REFRESH_ROOT/gpu1.lock` once
around both waves. It records wall time and physical-GPU metrics in the
private supplement audio directory and releases the lock before CPU
`finalize`. The output is a standalone diagnostic audio certificate only.
