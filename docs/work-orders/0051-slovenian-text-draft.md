# Work Order 0051 — Slovenian text diversity pilot

Can an independently prompted language model supply varied forms of everyday
spoken Slovenian without recurring sentence frames? Authentic Slovenian gate
text is protected. No rights-cleared authentic training input is supplied.
Synthetic prompts let us explicitly request scarce constructions while keeping
real recordings and references entirely local. No ASR model surface is involved.

## Fixed design

Use the operator's Mistral 5 Nano deployment through chat completions. The
provider exposes a mutable alias, with no verified weight revision. Record the
actual identifier, seeds, requests and output hashes locally. No reproducibility
claim about resampling, redistribution rights or admission beyond DRAFT.
Keep the six-line connectivity probe separate and discard it.

Generate ten standalone sentences for each of eight domains and three speaking
situations, targeting at least eight usable drafts per cell (192 from 240).
Use travel, household repair, gardening, education, culture, local government,
food and recreation. In each domain request short conversational questions
or requests (4–11 words), spontaneous explanations (10–19) and prepared public
speech (16–30). Rotate dual agreement, negation, spelled numbers, conditional
clauses, case government and clitic placement. Labels describe requests only.
One generator source, no examples, no external context, no retry or backfill.
Assign IDs outside text. Preserve prompt families as conservative groups.

Use a single synthetic_candidate partition. No holdout, training, calibration,
controller, blind test, TTS, ASR scoring, adaptation or acoustic diversity.
A future holdout needs an independent source and cross-family checks. No real
speech or derivatives go to the generator. Check local reference hashes for
both immutable gates using the official index builder and verified reference
sets. No real-gate error feedback.

## Checks and boundaries

Reject malformed lines, markup, digits, metadata, length violations and duplicate
surfaces before writing candidates. Apply scripts/validate_training_corpus.py
and configs/data_quality/training_text_v1.json unchanged. Check surface, number
and entity masking, carrier stripping, discovered families and all configured
overlap checks. Zero protected collisions or leakage. Carrier and family
concentration limits are 5% with the configured minimum counts. Review token
Jaccard ≥ 0.72 or character Jaccard ≥ 0.8. Require independent human Slovenian
review of every retained sentence for grammar, meaning, register, requested
features, privacy and artificial repetition. Missing reviews block admission.
Quarantine failed outputs and retire on contamination or unresolved provenance.
Never lower thresholds for shortfall.

Only code, tests, this protocol and privacy-safe aggregate draft evidence in Git.
No acceptance certificate is issued here. Future TTS requires a new work order,
rights review and TEXT_ACCEPTED. Scoring requires AUDIO_ACCEPTED and separate
authorization. Training requires certification and TRAINING_ELIGIBLE. No claims
of linguistic correctness, acoustic diversity, ASR gain or release suitability.

## Transport amendment after two requests

The first request completed and the second returned an incomplete response.
Keep the first response unchanged, skip the second cell entirely and continue
the remaining 22 cells once with an 8192-token response budget (previously
4096). Keep the prompts, seeds and all quality thresholds unchanged. Record
incomplete responses as missing cells. Do not retry or fill any shortfalls.

## Independent follow-up after rejection of v1

Freeze v1 as TEXT_REJECTED after 17 of 230 sentences shared a two-word
opening. Test one fresh v2 pool under the identical 24-cell matrix, operator
deployment, screening, quality config, protected indexes and review policy
above. Request ten per cell with 8192 response tokens, seeds 5200–5223.
Add explicit variation of first words, speech acts and clause positions.
Give the generator no text examples or feedback from individual outputs.
No v1 text, prompt completions or rows may enter the second pool as input.
Do not combine pools or use one as a holdout. Record the full outcome even if
v2 also fails. This changes seeds and prompts, so it cannot establish a
causal effect. Both experiments stop at unapproved text.

## Operator-requested larger draft

After both pilots, expand the v2 strategy as one new candidate-only draft,
sl-mistral-expanded-v1. Can a single deployment cover more domains and
discourse functions while remaining below the same repetition thresholds?
Use 20 domains and eight registers enumerated in the committed plan. Request
ten items per cell (1,600 total), targeting eight reviewable drafts per cell.
Use seeds 5300 through 5459, temperature 0.75, low reasoning effort and
up to 10,240 response tokens. One sequential request per cell. Do not retry
truncation, fill deficits, reuse pilot rows or change thresholds. Retain the
same reference protections, schema, review requirements, provisional rights
status and prohibitions as the pilots. Only aggregate evidence enters Git.
Require all rows to be reviewed before any subsequent admission decision.
Run focused tests, the official validator, private review preparation only
if DRAFT with protected checks passed, and repository CI.
