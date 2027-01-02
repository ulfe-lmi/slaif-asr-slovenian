# WO0059 — Slovenian linguistic diversity pilot

Test whether phenomenon-specific prompts yield idiomatic spoken Slovenian
that covers forms and utterance lengths beyond domain and register labels.
This is a candidate-only pilot. The operator must explicitly approve the
committed protocol and frozen plan before the first provider call. The
planning objective of 32,768 approved rows across eight later batches
requires a separate amendment. This order has a hard limit of 48 calls
and 576 requested lines.

Use the same operator-confirmed private Mistral 5 Nano research route as
WO0057. The deployed weight revision is unknown. Use low effort,
temperature 0.75, seeds 590001–590048, and a 12,288-token output cap in the
operator-confirmed 32K context. The service receives only the frozen cell's
instructions. Existing sentences, examples, transcripts, reference data
and ASR feedback are excluded. Route details and credentials stay private.
The previously confirmed rights cover internal research uses under the same
route. This order authorizes text generation only.
[WO0057 generation](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/65)

## Coverage and screening

Each of six domains crosses each of eight phenomena once. Each block of
eight calls includes all eight phenomena and all six domains.

| Code | Domain |
| --- | --- |
| D01 | Travel and lodging |
| D02 | Sports commentary and results |
| D03 | Workplace meetings and projects |
| D04 | Market prices and orders |
| D05 | Radio interviews and local events |
| D06 | Family plans and everyday coordination |

| Code | Words | Primary target |
| --- | --- | --- |
| P01 | 2–5 | Contextual spoken replies including particles, minimum six characters |
| P02 | 6–16 | Natural self-repair or change of mind within one turn |
| P03 | 6–16 | Clear dual verb agreement with variation in tense and gender |
| P04 | 6–16 | Two or more adjacent weak clitics including a pronoun, in idiomatic order |
| P05 | 6–17 | Explicitly negated transitive verb with a genitive direct object |
| P06 | 6–18 | Meaningful time, price, measure, or count written in words and declined |
| P07 | 8–18 | Natural conditional with `bi` |
| P08 | 18–30 | Flowing multi-clause interview or narrative with a relative, temporal, or reporting construction |

Different spoken registers are scheduled across cells. Prompts require intact
diacritics, prohibit repetitive templates and dangerous advice, and exclude
names, digits, abbreviations, and metadata. The pinned WO0051 screen and
canonical schema enforce mechanical format and length checks, including the
canonical 240-character maximum. Mechanical screening does not verify the
primary phenomenon or its naturalness. The operator personally confirms the
primary target by row. WO0060 owns admission and comparison against the
36,888 previously accepted synthetic texts and independent protected scopes.
Reject unsuitable rows and report any shortfall.
[WO0051 screening](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/60),
[WO0054 review policy](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/62),
[WO0058 prior text](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/66)

## Execution and handoff

The exclusive process lock covers preparation, submission, and snapshot
publication. One blocking request is sent at a time. Persist an in-flight
receipt before each request and wait for its response before proceeding.
An incomplete response contributes no rows. A transport error, malformed
provider response, or HTTP error stops submission. No retry is automatic.
An unresolved receipt blocks resumption. A clean interruption between
requests resumes only unattempted cells.

Use the ignored operator-selected `runs/sl-mistral-diversity-v1` directory
in the original checkout at mode 0700. `plan.local.json` binds the matrix,
prompts, seeds, settings, and revisions. Private call receipts are kept in
`calls/`. The immutable `pilot-snapshot/` follows WO0057: `snapshot.json`
binds the plan, read-only `candidates.local.jsonl`, and read-only
`generation.aggregate.json` by SHA-256. Schema 2.0 candidate records use
stable `diversity59-<seed>-<line>` IDs, equal spoken and target text, and
provisional `generation.phenomenon`, `generation.domain_code`, and
`generation.register`. The top-level phenomena list remains empty pending
review. All rows remain `DRAFT`. Only aggregate evidence and hashes may
enter Git. No synthesis, training, scoring, or publication is authorized.

## Verification and command contract

From the committed WO0059 checkout, set `WO59_RUN` to the authorized
absolute run directory and the two repository variables to local checkouts
containing the pinned Git objects. Preparation never invokes the provider.

```bash
PYTHONPATH=. python scripts/generate_mistral_diversity.py \
  --root "$WO59_RUN" --growth-repo "$WO57_REPO" --prepare
```

Only after explicit approval of the printed plan hash, supply the existing
private profile through a credential-local process environment and run:

```bash
PYTHONPATH=. python scripts/generate_mistral_diversity.py \
  --root "$WO59_RUN" --growth-repo "$WO57_REPO" --draft-repo "$WO51_REPO" \
  --approved-plan-sha256 "$WO59_APPROVED_PLAN_SHA256"
```

Run the focused serial, plan, and stop-on-error tests before requesting the
operator's GO. Report the frozen plan hash and skipped or unrun checks.

## Bounded recovery after the first HTTP failure

The first request returned HTTP 502 and stopped the run. The failed
receipt remains part of the frozen pilot and no lines are attributed to
that cell. After at least 90 seconds and a check for active generators,
one same-route models GET returned HTTP 200 and listed the authorized
model. That result describes model listing availability at that moment.

The recovery amendment binds the original plan, parent runner, first
failed receipt and status by hash. After separate explicit approval to
resume, use the historical command with the original plan hash and
`--recovery docs/work-orders/0059-recovery.json`. The runner skips the
bound first cell and submits only the remaining unattempted cells,
up to 47 further requests, serially. A second unresolved receipt blocks
continuation. No replacement cell or retry is authorized. The final
draft receipt counts the failed cell and the original 576 requested
lines as planned capacity, of which at most 564 lines can come from the
47 remaining calls.

## Continuation after the second HTTP failure

The approved recovery made one request, which also returned HTTP 502
and stopped the runner. Both failed receipts remain unchanged. The earlier
one-receipt amendment is historical and cannot authorize continuation.
The committed `0059-recovery-two.json` binds both failed receipts in
original plan order and the original plan SHA-256. It preserves the
48-cell cap and leaves up to 46 unattempted cells, for at most 552
remaining lines. A new unresolved receipt stops the run and blocks
further continuation. No cell is replaced or retried.

This amendment provides a local continuation path and does not authorize
a generation launch. Following fresh operator approval, use the historical
command with the original plan hash and
`--recovery docs/work-orders/0059-recovery-two.json`. Use the same
credential-local route and an exclusive lock covering the full serial run.
The pilot snapshot remains unavailable until the bounded pilot is complete.
