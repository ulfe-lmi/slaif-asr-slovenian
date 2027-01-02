# WO0060 — Slovenian linguistic diversity pilot admission

## Amended baseline and recovery

WO0059 stopped after the first 12 outcomes became terminal: eight
complete, two incomplete and two HTTP 502. These calls are permanently
excluded from admission. The amended pilot is limited to calls 13–48,
with at most 432 originals. The committed amendment runner is
`7cf5bf4532bc2b957d7663e8c22f6d0c328ea0b0`; the frozen amendment SHA-256 is
`08959e8fd71596c4ef821786489080c870b4768cf6da925063dc1c4f0d452883`.
The original plan digest and recovery revision
`e00632fcadbb41d54f54d251a63fdd1ce9989356` remain pinned. Intake verifies
the read-only published snapshot, the amendment and all 48 ordered
receipt hashes. It checks every handed-off candidate against its amended
call receipt and binds the amendment in private packet keys. The first
12 receipt files are used only for provenance.

Use the 38,555 training-side texts validated in
[WO0062 #68](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/68):
the 36,888 WO0058 texts and all 1,667 unchanged WO0062 accepted originals.
Require the approved WO0062 freeze
`d50bca74313c9d0b10607fb3a74d97ac2c02c18a260a4174611afd917b3c4a3f`,
training projection
`6ab9c06ff720309b92370c4785be8e34a9ec176920c8f0b73ee2abac7379661c`,
and combined review input
`65ac790f62c47003bddda34bffd3eaf1efeee1c0151e34d224647ee31e0b19da`.
Verify the original 96-row holdout and its human reviews, both pinned
protected indexes, the WO0062 frozen originals and AI review sidecar, and
the successful official joint report. The initial 36,888-row gap audit
remains historical and unchanged. WO0062 continues to pin the earlier
shared workflow at `7482789af037252876a7367712b2dcfee858cb6d`.


This CPU-only pilot reviews the output of the 48 planned WO0059 calls, one
per phenomenon–domain cell and up to 12 drafts each. The goal is at least 256
approvals if the output supports that many. Every screened survivor receives
an individual disposition. There is no acceptance cutoff, quota or minimum
guarantee. Later generation batches require a separate order.

Use local WO0059 revision `dd3d4d9229958ecf309e33d1544a87c064bde467` and its
approved frozen plan. Use WO0058 [#66](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/66)
revision `9078f8bef2fb83417b423a15b2af21a045a06a00` and the prior inputs
referenced there. The exact joint 36,888-row training text projection has
SHA-256 `7543dc60613a89b4dbc2bba2cf3ef4d95753cd00db7b93704888d8565ebb48c6`.
The original review sidecars, independent 96-row holdout and its human
review sidecar, and both protected hash indexes remain pinned. Use holdout
and protected indexes only as overlap gates. Policy and lineage are in #62,
#63, #65 and #66. Follow ADRs 0005–0007 and the data policy and constitution.

The operator attested Mistral 5 Nano on research infrastructure and
confirmed internal TTS, ASR training and distillation rights for this
deployment. The exact weights are unknown. Original draft license metadata
is preserved. This work order authorizes text review only. Audio, training,
provider calls and public redistribution are outside scope.

## Aggregate gap audit
Reproduce with `PYTHONPATH=. python3.12 scripts/audit_slovenian_diversity.py "$WO58_ADMISSION"`.

Percentages are per sentence with the repository Slovenian normalizer.
Question punctuation uses originals. These are overlapping lexical or
positional proxies for linguistic phenomena.

| Proxy | Prior 32,792 | WO0058 4,096 |
| --- | ---: | ---: |
| 2–5 words or shorter | 22.64% | 4.64% |
| 6–11 words | 65.03% | 69.85% |
| 12–17 words | 10.53% | 25.34% |
| 18+ words | 1.80% | 0.17% |
| Question mark | 24.72% | 15.04% |
| Question opens with ali/a | 17.07% | 2.10% |
| Question opens with a wh-word | 5.32% | 9.08% |
| Other question-marked form | 2.32% | 3.86% |
| Listed dual marker | 2.93% | 0.59% |
| Negator or negative indefinite | 9.25% | 11.69% |
| Adjacent clitic-compatible tokens, including a weak pronoun or reflexive | 9.51% | 7.18% |
| Spelled numeral token | 5.87% | 0.73% |
| Time-unit or clock phrase | 0.53% | 0.00% |
| bi | 8.40% | 1.61% |
| ki | 3.61% | 3.32% |
| Broad conversational repair cue | 0.63% | 0.05% |
| Explicit repair cue | 0.00% | 0.00% |
| Colloquial opening particle | 0.03% | 0.32% |

Dual proxy counts in the same order are `sva` 62/15, `bova` 5/4, `sta`
885/3, `midva` 15/2, `midve` 0/0, `vidva` 48/0 and `vidve` 0/0. In
particular, `sta` drives much of the prior dual proxy. The negation proxy
does not measure genitive objects. The clock proxy includes durations. Broad
repairs include ordinary uses of `mislim`, `pravzaprav` and `oziroma`.
The explicit probe covers `pardon` and phrases such as `hotel sem reči`
and `bolje rečeno`. The colloquial probe covers openings such as `ja`,
`aha`, `hm`, `okej`, `itak` and `ej`.

## Intake and review

The generator publishes `pilot-snapshot/{snapshot.json,generation.aggregate.json,candidates.local.jsonl}`
beside `plan.local.json` in the ignored original run directory. The reviewer
owns only `admission/` (0700). Packet text and keys live in `admission/pilot/`
and are private (0600). Initial publication is atomic. Packets contain at
most 150 originals ordered by primary phenomenon and domain. Handoff uses
the packet number and a unique key digest prefix. Review both naturalness
and whether the intended primary phenomenon is clearly present.

Screening verifies provenance, word bounds and the canonical schema. It
rejects digits, metadata, boilerplate, exact/family/fuzzy collisions,
protected hash hits and concentrated carriers. The fuzzy prefilter uses
the WO0058 common rarest-first order with the same prefix bound and restricts
enumeration to pairs touching the new bank. Jaccard checks use the unchanged
implementation and thresholds. Candidate selection and pruning use deterministic
ordering. Screens supply no linguistic disposition.

Use WO0058 decision blocks. `label:` covers domain failure and
`phenomenon:` covers the intended primary phenomenon, both mapped to the
canonical label rejection class. `rest: ACCEPT` explicitly applies to
unlisted pending rows in that packet. Record delegated GPT-6.3 Astra high
review as AI. Record a human review only when attested. Final dispositions
bind the original row digest and cannot be overwritten.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
umask 077
mkdir -m 700 -p "$ADMISSION"
python3.12 scripts/review_mistral_diversity.py --root "$ADMISSION" issue \
  --snapshot "$RUN/pilot-snapshot" --plan "$RUN/plan.local.json" \
  --plan-sha c06f4b2377d26514aa4116305299a6b5135948c898b3e16f5464412664ced88f \
  --source-sha "$PUBLISHED_CANDIDATE_SHA256" --wo58 "$WO58_ADMISSION" --wo62 "$WO62_RESERVE_V2"
python3.12 scripts/review_mistral_diversity.py --root "$ADMISSION" record \
  --packet "$PACKET_ID" --key-sha "$PACKET_KEY_PREFIX" --decisions "$PRIVATE_DECISIONS" \
  --reviewer-type AI --reviewer "$REVIEWER" --date "$REVIEW_DATE"
python3.12 scripts/review_mistral_diversity.py --root "$ADMISSION" readiness
```

Only after explicit approval of the freeze digest, run each canonical scope.
The new scope receives every approved original and the 96 original holdout
rows. The joint scope adds the pinned 38,555 rows and their reviews. Both run
the unchanged official validator with both protected index files. Preserve
membership on failure and report before any amendment.

```bash
python3.12 scripts/review_mistral_diversity.py --root "$ADMISSION" validate \
  --scope new --wo58 "$WO58_ADMISSION" --wo62 "$WO62_RESERVE_V2" --approved-freeze-sha "$APPROVED_FREEZE_SHA"
python3.12 scripts/review_mistral_diversity.py --root "$ADMISSION" validate \
  --scope joint --wo58 "$WO58_ADMISSION" --wo62 "$WO62_RESERVE_V2" --approved-freeze-sha "$APPROVED_FREEZE_SHA"
```

## Execution status and local dependencies

The original WO0059 pilot stopped at call 12. The amended plan is frozen
and awaits generation and final snapshot publication. Official validation
requires separate authorization after review. WO0062 pins the shared
workflow implementation at `7482789af037252876a7367712b2dcfee858cb6d`.

A clean checkout needs only this branch to run the unit tests. Before
private integration in a checkout missing the prerequisite objects, fetch
the reviewed code refs and verify the pins. These commands fetch code only.

```bash
git fetch origin refs/pull/66/head
git cat-file -e '9078f8bef2fb83417b423a15b2af21a045a06a00^{commit}'
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
  python3.12 -m unittest discover -s tests -p test_wo60_diversity.py
```
