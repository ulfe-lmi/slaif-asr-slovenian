# WO0058 — Review and text validation for WO0057

This work order covers text only. Keep the existing 32,000 GaMS v5 originals
and 792 Mistral originals byte-preserved. The target is 4,096 additional
reviewed originals and 36,888 distinct training-side texts in a joint check
with the same 96 independent synthetic holdout rows. Both protected indexes
remain mandatory. Holdout rows never enter review packets or selection.
No synthesis, model work, generation, publication, or release is in scope.

The inputs use the draft procedure from [PR #60](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/60)
at `55d9d27469a126cb7a64e1691ab51b77ccc46d96`, the delegated review policy
from [PR #62](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/62) at
`a7768b1974af76e3b69683ae549ac89921e726f5`, and the protected corpus and
exact-prefix procedure from [PR #63](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/63)
at `79e05ea6ca1d5aec239da00f5fa3de36a8a2c5f9`. The operator confirmed
internal reuse and distillation rights for outputs of this same research
deployment. Mistral 5 Nano is operator-attested and the exact weight revision
is unknown. Preserve the original license marker and separate operator
rights attestation. No redistribution rights are inferred.

## Intake and review

Keep the ignored admission directory at mode 0700 and private inputs and
outputs at 0600. The sibling worktree contains code, tests and aggregate
evidence. The generator owns the rest of the run directory. Review one
immutable snapshot at a time, checking its candidate and frozen plan hashes
against the WO0057 handoff. No row from an earlier snapshot may disappear or
change bytes. Blocking a later snapshot does not discard earlier decisions.

The prefilter excludes digit and metadata carriers, explicit generator
boilerplate, schema and provenance failures, protected surface and masked
hits, cross-bank source or family conflicts, and exact or fuzzy overlaps.
Later colliding rows yield to previously packeted rows. Read-only synthetic
inputs and the pinned hash-only protected indexes suffice. Spelled numbers
remain eligible. The prefilter uses the official fingerprints, a conservative
4.8% carrier budget, and the exact rarest-first prefix enumeration from PR #63
with unchanged Jaccard scoring. The pilot also gets standalone structural
checks before packets. These screens provide no linguistic approval.

Corpus balance uses the provisional domain and register cells, with source
overflows constrained by the text checks. Rank equal cells by deterministic
candidate hashing under `wo58` and interleave underrepresented domains and
registers. Short questions are capped at one quarter of the target and
any one register at 30%. The pilot contributes no more than 320 possible
originals, under 8% of the target. An accepted text must retain its exact
wording and all attribution. There is no automatic linguistic approval.

Issue up to eight packets per wave, four by default, with 176 rows per packet
by default and 160–200 supported. A final remainder may be smaller. The
number of outstanding or deferred rows plus prior accepts reserves space
against the 4,096 target. Review copies contain each exact original with a
sequential number and stable provisional domain and register codes. Compact
legends use the frozen 32-domain, eight-register matrix. A private key
binds packet text SHA-256, source SHA-256, plan SHA-256, ID, and original row
digest. Handoff uses the packet number and a unique key SHA-256 prefix.

Use one private instruction block per packet. The reviewer can send several
blocks together. The agent records these directly after checking the exact
packet and the decision source.

```text
grammar: 4, 17
semantics: 21
label: 38
revise: 41
defer: 46
rest: ACCEPT
```

Other categories are `accept`, `unnatural`, `template`, `metadata`,
`duplicate` and `transcription`. The reviewer supplies the explicit
`rest: ACCEPT` instruction if they accept the remaining rows. Without it,
unlisted rows remain pending. A defer is unresolved and may receive a
later decision. A final disposition is immutable. Record the reviewer type,
identity, date, exact original hash and packet binding. Attribute delegated
Astra review as AI. Record a human review only when attested as such.
Revisions do not enter this corpus.

## Commands

Set these variables to their authorized private values. The prior staging
folder contains the pinned files named in `PINS` in the runner. This
includes the exact 32,000-row v5 projection and its human reviews, 792-row
supplement projection and original AI decisions, the holdout and its human
review, the two hash indexes, and the prior joint receipt. No WAVs, real
speech manifests, or credentials are required.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
umask 077
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" stage-prior "$PINNED_STAGE"
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" screen "$PILOT_SNAPSHOT" \
  --sha256 "$PILOT_SHA256" --plan "$WO57_PLAN" --plan-sha256 "$PLAN_SHA256" --pilot
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" packet --count 4 --size 176
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" record \
  --packet "$PACKET_ID" --key-sha256 "$PACKET_KEY_PREFIX" --decisions "$PRIVATE_DECISIONS" \
  --reviewer-type "$REVIEWER_TYPE" --reviewer "$REVIEWER_IDENTITY" --date "$REVIEW_DATE"
```

Screen `pilot-snapshot/` first, followed by `checkpoint-0128/`,
`checkpoint-0256/` through `checkpoint-1024/`. Use each published directory’s
`candidates.local.jsonl`, receipt digest and the same plan, omitting `--pilot`
for later checkpoints. Verify each manifest is a byte-for-byte extension of its
predecessor. Then issue further waves as capacity allows. The workflow never
reissues an already packeted row. Shortfalls do not authorize generation or
backfill. The pilot informs whether the 10,240 requested lines are enough.
The planning yield is 40%, and any expansion estimate must use observed
screening and reviewer disposition rates.

Once the reviewer explicitly accepts 4,096 rows reconciled to the final
generation hash, run the two separate canonical checks.

```bash
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" validate \
  --scope new --final-sha256 "$FINAL_CANDIDATE_SHA256"
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" validate \
  --scope joint --final-sha256 "$FINAL_CANDIDATE_SHA256"
```

The new and joint checks use unmodified official enumeration and thresholds,
both original gate indexes, and all applicable original review decisions.
Only an exact pass on both scopes supports text admission. Private projections,
review decisions, near-match records and packet text stay outside Git.

## Pinned scale amendment and checkpoint watching

The approved WO0057 scale amendment is pinned at
`1f2bd261bce7b585f30f6d44be1a4ddbc903c048`. It keeps the frozen plan and
pilot bytes, and uses `wo0057-sl-growth-prompt-v2` for later calls only.
Its committed approval SHA-256 is
`d9151aa5b586a4b5326aa68057db2d142a207c63c306169182917940ece96915`.
The suffix SHA-256 is
`d0ef01cccd07b3450735bc132c509a8fa7e2d772c032035ad02de2b2e4c6ee8b`.

Before the first post-pilot screen, copy the exact committed approval under
the private admission root. Each new packet first balances membership and
then groups its chosen rows contiguously by original call, preserving the
stable labels and exact utterances. Previously issued packets retain their
original line numbers and digests.

```bash
scale_rev=1f2bd261bce7b585f30f6d44be1a4ddbc903c048
git -C "$WO57_CHECKOUT" show "$scale_rev:docs/work-orders/0057-scale-approval.json" \
  > "$ADMISSION/scale-approval.local.json"
chmod 600 "$ADMISSION/scale-approval.local.json"

for count in $(seq 128 128 1024); do
  printf -v checkpoint 'checkpoint-%04d' "$count"
  snap="$WO57_RUN/$checkpoint"
  until test -s "$snap/snapshot.json"; do sleep 15; done
  candidate_sha=$(jq -er '.["candidates.local.jsonl"]' "$snap/snapshot.json")
  plan_sha=$(jq -er '.plan_sha256' "$snap/snapshot.json")
  python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" screen \
    "$snap/candidates.local.jsonl" --sha256 "$candidate_sha" \
    --plan "$WO57_RUN/plan.local.json" --plan-sha256 "$plan_sha"
  python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" packet --count 8 --size 176
done
```

A blocked screen stops this loop and preserves the earlier ledger. If all
remaining acceptance slots are reserved, wait for explicit decisions to
free capacity before issuing more packets. Final canonical comparisons
can run in separate private CPU processes after staging the same
content-addressed prior inputs, final snapshot and packet ledger. GPU
visibility stays disabled.

For isolated CPU execution, freeze the reviewed 4,096 originals and their
exact decisions from the final local snapshot. Transfer only the three files
in `frozen/` to the private CPU run root, with the same prior inputs verified
there. Keep the unaccepted generator corpus and all unrelated decision
records local.

```bash
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" freeze \
  --final-sha256 "$FINAL_CANDIDATE_SHA256"
sha256sum "$ADMISSION/frozen/freeze.json"

# In the second private CPU environment after staging the pinned prior files
python3.12 scripts/review_mistral_growth.py --root "$CPU_ADMISSION" validate \
  --scope new --final-sha256 "$FINAL_CANDIDATE_SHA256" --freeze-sha256 "$FREEZE_SHA256" &
new_pid=$!
python3.12 scripts/review_mistral_growth.py --root "$CPU_ADMISSION" validate \
  --scope joint --final-sha256 "$FINAL_CANDIDATE_SHA256" --freeze-sha256 "$FREEZE_SHA256" &
joint_pid=$!
wait "$new_pid"
wait "$joint_pid"
```

The capsule binds every transferred original to an explicit acceptance and
the final immutable generator snapshot. It carries a pending status. Both
canonical reports must pass independently before text admission.

## First qualifying checkpoint and lexical novelty

The delegated reviewer may choose the first published scale checkpoint that
contains 4,096 explicitly accepted originals. Freeze by the full candidate
manifest digest of that checkpoint. Each private screen receipt is retained
by digest alongside the byte-preserved snapshot. Reviews bind exact original
row hashes. Later draft suffixes can be screened without altering the packet
keys, reviews or frozen capsule. A different checkpoint cannot overwrite an
existing freeze.

Two originals withheld from the pilot batch because of pilot-only carrier
concentration became reviewable after the larger checkpoint-0128
distribution passed screening. They were never previously packeted or
reviewed. Their original bytes and pilot provenance were preserved.

Prepare CPU readiness without starting the official validators. Before
freeze, readiness reports the exact staged prior, original decisions,
protected indexes, holdout and unchanged configuration. After transfer of
the frozen originals and their exact decisions, readiness also binds both
projected training manifests and review sets by digest and produces
`novelty.aggregate.json`.

```bash
python3.12 scripts/review_mistral_growth.py --root "$CPU_ADMISSION" readiness

# After the delegated reviewer selects the qualifying checkpoint
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" freeze \
  --final-sha256 "$QUALIFYING_CANDIDATE_SHA256"
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" readiness \
  --final-sha256 "$QUALIFYING_CANDIDATE_SHA256" --freeze-sha256 "$FREEZE_SHA256"

# Once the exact frozen capsule is staged on the CPU host
python3.12 scripts/review_mistral_growth.py --root "$CPU_ADMISSION" readiness \
  --final-sha256 "$QUALIFYING_CANDIDATE_SHA256" --freeze-sha256 "$FREEZE_SHA256"
```

The novelty report counts distinct normalized whitespace-delimited word
types in the entire pinned 32,792-text prior bank and the frozen accepted
bank. It reports shared and new-only type counts, their share and occurrence
counts, affected row counts, and accepted domain, register and prompt-revision
distributions. It emits no word lists or excerpts. Normalized word forms
can include inflections and proper names. They do not measure semantic
novelty, linguistic quality, or ASR benefit. Domain and register distributions
use provenance labels that remain provisional. The full banks differ in size.
This analysis does not affect screening or acceptance.

Do not start either canonical validation command until explicitly instructed.
Readiness and novelty reports are not official admissions.

## Prospective coverage through checkpoint-1024

The scaled call order rotates register within each domain every 128 calls.
After checkpoint-0256, preserve the existing issued packets and every
disposition. Continue screening every sealed checkpoint as it arrives.
The earlier unrestricted checkpoint packet loop is superseded.

Starting at checkpoint-0384, rank eligible unissued rows by the lowest
accepted-plus-pending count in their domain–register cell. Outstanding
and deferred rows count as pending. Explicit rejects do not count.
Break ties with the existing deterministic candidate ordering. Reserve
one provisional slot in the cell after selecting each row for a packet.
Group the chosen rows by call for the reading copy as before. This
prioritizes coverage across all 256 provisional cells while preserving
every screening rule and the overall 4,096-acceptance cap.

Issue one wave of up to four packets of 160 at each of checkpoints 0384,
0512, 0640, 0768 and 0896. A shortfall in eligible rows or remaining
acceptance slots can make the wave smaller. Screen later checkpoints
while reviews are pending. Wait for earlier outstanding or deferred
decisions before issuing a new wave so it uses the observed ledger.
At checkpoint-1024, issue against the remaining acceptance slots and
repeat after dispositions if needed. No early freeze is planned.

```bash
python3.12 scripts/review_mistral_growth.py --root "$ADMISSION" issue-wave \
  --checkpoint "$CHECKPOINT"
```

Per-checkpoint issuance receipts prevent a second interim wave. A cell
with no qualifying or accepted rows is reported as a coverage gap.
Final validation still requires explicit authorization.

## Final checkpoint short-question allocation amendment

After packet 37, pause issuance and keep all issued originals, packet keys,
and explicit decisions fixed. The original checkpoint-1024 screen found
that the short-question budget left D02/R07 without eligible rows.

Re-run the same deterministic screen on checkpoint-1024 using
`screen --amend-coverage` with its original receipt and plan digests. Fix
issued rows first, retain existing eligible non-short rows and eligible
rows in unrepresented cells, then give eligible short-question budget
contenders in unrepresented cells priority over unissued short questions
in represented cells. Only short questions previously excluded under the
budget qualify for re-entry. Other prior exclusions are preserved. Every
candidate still faces the same fingerprint, fuzzy, protected, carrier,
register and short-question checks. The short-question cap remains 1,024.

The original screen receipt, aggregate and source bytes remain unchanged.
A separate amendment receipt binds the initial evidence, issued IDs,
explicit ledger and revised membership. New packet keys bind that revised
screen. The final top-up uses the existing coverage-first issuance rule.
A screen that recovers no rows, or would move an issued row or any
non-short row, leaves issuance paused for review.

## Frozen checkpoint-1024 outcome

[WO0057 generation evidence (#65)](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/65)
records 9,242 draft originals. The final WO0058 prefilter excluded 271,
leaving 8,971 eligible for review. The reviewer explicitly graded 5,998.
The other 2,973 eligible drafts remain unreviewed and unavailable for
admission or downstream use. Packet 22 contained an execution-agent
transcription error. The ledger was corrected back to the original reviewer
instruction before freeze, with the superseded record and correction
digests preserved privately.

The delegated GPT-6.3 Astra high AI reviewer explicitly accepted 4,096
unchanged originals and rejected 1,902. No decisions were deferred or
pending. The accepted bank represents all 32 provisional domains, eight
registers and 256 domain–register cells. The short-question reallocation
preserved the original cap and each earlier packet and decision hash.

After the delegated reviewer authorized official validation, both unchanged
canonical scopes ran concurrently on isolated CPU. The 4,096+96 new scope
and the 36,888+96 joint scope returned `TEXT_ACCEPTED`. Both had zero
protected index hits, cross-partition overlaps and fuzzy review findings.
The frozen bank added 3,697 normalized word types relative to the 32,792-text
prior bank. The [sanitized evidence report](../data-reports/0058-mistral-growth-text-validation.json)
records the scope and freeze digests, dispositions, distributions and
lexical comparison. This result is limited to text-stage admission.

## Verification for review

On the reviewed branch, run the focused and full CPU checks in the Python
3.12 environment. Check the validator and its config against the merge base
so the operational prefilter changes cannot alter the canonical check.

```bash
python3.12 -m venv .venv
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
.venv/bin/python -m unittest discover -s tests -p test_mistral_growth_review.py
.venv/bin/python -m unittest discover -s tests
git ls-files -z '*.py' | xargs -0 .venv/bin/python -m py_compile
.venv/bin/python scripts/check_repository.py
for script in scripts/*.sh; do bash -n "$script" || exit; done
git diff --check origin/main...HEAD
git diff --exit-code origin/main...HEAD -- slaif_asr/data_quality.py \
  scripts/validate_training_corpus.py configs/data_quality
```

The Markdown link check verifies every relative target in this work order,
and its Bash command blocks pass `bash -n`. The branch-history scan uses
`git rev-list origin/main..HEAD`, `git diff-tree --name-only -r` and
`git cat-file blob` to inspect every unique changed blob, including
superseded versions. It checks for private paths, credentials, actual
device identifiers, candidate IDs, forbidden corpus or model artifact
extensions, binary blobs and files of 1 MiB or more. No matches were found.
The repository has no configured standalone formatter, linter or static
type checker. Those checks are unconfigured. GPU, audio and training
tests are out of scope for this text-only work order.

Final local Python 3.12.15 results were 10 focused tests passed and 540
full-suite tests run in 192.709 seconds, with 9 skipped and no failures.
Tracked Python compilation, repository hygiene, shell syntax, Markdown
links, whitespace, and the unchanged-validator comparison passed.
