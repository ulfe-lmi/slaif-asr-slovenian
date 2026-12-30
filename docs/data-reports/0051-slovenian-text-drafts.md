# Mistral Slovenian text diversity pilot

## Expanded review pool

The [independent expansion](0051-expanded-draft.json) at `e233db0` produced
**1,504 unapproved drafts** from 1,600 requested lines. Of 160 requests across
20 domains and eight registers, 151 returned ten lines each. Nine were
incomplete and six lines failed formatting. No retries or backfill. The
shortfall to eight drafts in every cell was 72. This is a new candidate
partition, separate from both pilots. Do not concatenate the outputs.

The validator returned DRAFT. All four fingerprint views had 1,504 unique
values. There were no protected matches, metadata leaks or fuzzy review
pairs. No human review has occurred. The most frequent two-word opening
appeared 42 times (2.79%). The 17,416 normalized tokens included 5,627
different forms and 13,213 distinct adjacent word pairs. The median sentence
had 12 words, with a range of 4–25. The requested styles and phenomena have
not been linguistically verified.

| Requested speaking situation | Retained |
| --- | ---: |
| Conversational question or request | 200 |
| Spontaneous explanation | 190 |
| Prepared speech | 178 |
| Command or warning | 200 |
| Past event | 156 |
| Radio interview | 190 |
| Meeting disagreement | 200 |
| Quantity, date or time | 190 |

Use the protocol below with `python scripts/generate_slovenian_draft.py --expanded`,
`id=sl-mistral-expanded-v1` for validation, and
`python scripts/review_slovenian_draft.py --expanded` to prepare a blank sheet.
The larger pool used seeds 5300–5459 and a 10,240-token response limit.
Review every sentence before any new admission decision. No rights or
acoustic authorization follows from these counts.

## Initial pilots

**Keep the second pilot as a draft for native review.** It contains 220
sentences in 22 of 24 requested cells. Short school requests and prepared
municipal remarks are missing. The first pool is rejected. Neither is
eligible for synthesis. The [aggregate evidence](0051-slovenian-text-drafts.json)
binds both local manifests, validation reports, reference identities and the
unchanged quality configuration.

| Measure | First pool | Independent follow-up |
| --- | ---: | ---: |
| Requested / generated / retained for validation | 240 / 230 / 230 | 240 / 220 / 220 |
| Missing responses / retries / line rejections | 1 / 0 / 0 | 2 / 0 / 0 |
| Shortfall to eight drafts per cell | 8 | 16 |
| Word tokens / distinct normalized forms | 2,822 / 1,429 | 2,577 / 1,313 |
| Distinct two-word openings | 175 | 196 |
| Most frequent opening | 17 (7.39%) | 7 (3.18%) |
| Distinct normalized bigrams | 2,383 | 2,196 |
| Word count min / median / max | 4 / 12 / 21 | 4 / 11 / 21 |
| Protected surface or number-masked matches | 0 | 0 |
| Human reviews / accepted rows | 0 / 0 | 0 / 0 |
| Validator result | TEXT_REJECTED | DRAFT |

Literal uniqueness was misleading in the first pool. One opening exceeded
the fixed 5% threshold and two repeated internal sequences needed review.
The second prompt asked for distinct first words and more varied clause
placements. Opening concentration fell, but the seeds and completed cells also
changed. The experiment measures surface diversity only. Inflected forms count
separately. No conclusion about grammatical correctness or ASR performance
follows. Incomplete responses were discarded in full and not replaced.

The follow-up validation exited 0 with DRAFT. Run
`python scripts/review_slovenian_draft.py` once to create the private TSV and
JSONL review templates. The script checks the candidate digest against the
validation report and refuses to overwrite a review directory. Keep outcomes
empty until a native reviewer judges each row per section 11 of the training
data constitution. Compare the requested features in the candidate metadata
separately after the initial reading. The generation source also requires
rights review before admission.

## Protocol and provenance

See [WO 0051](../work-orders/0051-slovenian-text-draft.md).
Two independent sets of 24 requests were sent to the operator-authorized
Mistral 5 Nano deployment on 2026-12-30. Its mutable model alias is recorded
locally, with no verified weight revision, output-rights clearance, or sampling
reproducibility guarantee. Each set targets ten proposals and at least eight
reviewable drafts in each of 24 cells. Domain counts in the JSON follow the
order short requests, conversational explanations, prepared remarks.
Human review is mandatory for each row. Requested linguistic features are
unverified. Neither set is a holdout or acoustic source.

Use Python 3.12 with this repository installed in editable mode. Supply
`DRAFT_API_BASE`, `DRAFT_MODEL` and `DRAFT_API_KEY` through a private
process environment. Never include a key in command history. The script sends
only the hard-coded prompts with seed and decoding settings over HTTPS. No
examples, real text, corpus excerpts or gate-derived feedback were sent.
Generate in an empty private runs directory.

```bash
umask 077
python scripts/generate_slovenian_draft.py
```

The first pilot used commit `92687fd` for seed 5100 and got an incomplete
response for 5101. For the continuation at `c71f955`, the local launcher
returned the saved normalized first response only after exact request equality,
raised `IncompleteResponse` for seed 5101 and submitted seeds 5102 through 5123
once. This preserved the original responses without retrying either request.
Validation used `033e571`. The follow-up used `59a1f47` for all steps. Both
pools use temperature 0.75 and low reasoning effort. Do not mix their records.

The reference indexes are local only. First verify every ordered ID and
reference digest and the complete local reference-file digest against the
committed gate metadata. The index builder needs the matching local builder
metadata because an absolute WAV path changes the manifest hash. Only reference
identity is relevant here. This does not certify rebuilt ARTUR-J waveforms.

```bash
for g in fleurs-sl-si-test-full-v2 artur-j-public-gate-v1
do
  python scripts/build_protected_text_index.py \
    --manifest "$gate_root/$g/manifest.jsonl" --metadata "$metadata_root/$g.metadata.json" \
    --output "runs/$g.index.json"
done
id=sl-mistral-draft-v2
d=runs/$id
python scripts/validate_training_corpus.py \
  --config configs/data_quality/training_text_v1.json --corpus-id "$id" \
  --partition synthetic_candidate="$d/candidates.local.jsonl" \
  --protected-index runs/fleurs-sl-si-test-full-v2.index.json \
  --protected-index runs/artur-j-public-gate-v1.index.json \
  --output-report "$d/validation.json" --local-review-output "$d/fuzzy.local.jsonl" \
  --require-status DRAFT
```

Use the v1 ID to replay the first validation. Its exit code was 1 because the
required DRAFT status was not met. The diversity counts use normalized words
and bigrams within sentences. No cross-partition comparison is possible within
a single candidate-only pool, even when the validator emits PASSED for that
empty comparison. Only surface and number-masked protected hashes are checked.
No review outcome, data acceptance certificate, speaker, audio, training,
scoring, promotion or publication resulted from this pilot.
