# WO0062 — Private WO0057 reserve text review

Review only unused originals from the final WO0057 snapshot. WO0058’s final
screen left 2,973 unissued eligible rows. Exclude the 57 that appear in any
earlier exclusion receipt. Reconcile all 42 packet keys and all 5,998 prior
decisions. Verify the frozen receipt, original bytes and historical exclusion
membership before screening the 2,916 remaining originals.

Pin [#66](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/66) at
`9078f8bef2fb83417b423a15b2af21a045a06a00` and use the exact approved
36,888-row training-side bank with SHA-256
`7543dc60613a89b4dbc2bba2cf3ef4d95753cd00db7b93704888d8565ebb48c6`.
The original review sidecars, independent synthetic holdout and its human
review, and both protected index identities remain pinned. Use the holdout
and protected indexes as overlap gates only. The runner resolves shared
screening and review functions from the pinned local WO0060 Git object listed
in `WORKFLOW`. No provider calls, GPU, real data access, audio or training
are authorized. Deployment rights are the scoped internal rights documented
in [#63](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/63) and
[#65](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/65).

## Same-call training siblings

The initial 36-row screening used a blanket source-family conflict rule.
Its unreviewed output remains immutable in `admission/reserve/`. The
delegated reviewer authorized a second screen in `admission/reserve-v2/`.
A reserve original may share a source family only when its WO0057 call
identity, seed, prompt revision, request hash and output hash match every
member of that source family in the pinned training bank. Any holdout
member or unrelated prior member blocks the exception. Source ID, utterance
family, template, structural fingerprints, concentration, protected hash
and fuzzy checks remain in force. The packet membership and original text
stay immutable after issue. Only the second screen can be reviewed.

## Private commands

Use the original ignored `runs/sl-mistral-reserve-v1/admission` directory
for `ADMISSION`, mode 0700, and the original WO0058 admission directory
for `WO58_ADMISSION`. Packets contain up to 150 numbered exact originals,
grouped by register then domain, with the original WO0058 code legend.
Match the packet identifier and unique key digest prefix. The reviewer
can use the same category syntax and explicit `rest: ACCEPT` as WO0058.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
umask 077
mkdir -p -m 700 "$ADMISSION"
python3.12 scripts/review_mistral_reserve.py --root "$ADMISSION" issue --wo58 "$WO58_ADMISSION"
python3.12 scripts/review_mistral_reserve.py --root "$ADMISSION" record \
  --packet "$PACKET_ID" --key-sha "$PACKET_KEY_PREFIX" --decisions "$PRIVATE_DECISIONS" \
  --reviewer-type "$REVIEWER_TYPE" --reviewer "$REVIEWER" --date "$REVIEW_DATE"
python3.12 scripts/review_mistral_reserve.py --root "$ADMISSION" readiness
```

Record only explicit dispositions of the attributed reviewer. A pending
row has no acceptance. Readiness requires a final disposition for every
eligible original and emits the exact freeze digest. If WO0060 proceeds
in parallel, cross-check the two frozen approved memberships before a
combined admission claim. Official validation and any membership response
to a failed check require separate instructions.

## Corrected screen and validation preparation

The corrected screen had 2,916 eligible originals, including 2,879 covered
by the same-call exception, in 20 packets. The review source projection
SHA-256 is `01e0e5f5a468042d412595604f71bef393f30d7b3468ffb00c409b94ba4c781c`.
Nineteen packets contain 150 rows and the final packet has 66. Preserve full
reviewer submissions privately alongside any parser-ready body that omits
the already-verified packet header.

After explicit freeze authorization, the two commands can run concurrently.
The new scope receives approved WO0062 originals plus the 96 original
holdout rows. The joint scope adds the pinned 36,888 training-side rows
and original reviews. Both run the unchanged official validator with both
pinned protected indexes. A separate mixed claim that includes WO0060
requires cross-checking both expansions.

```bash
python3.12 scripts/review_mistral_reserve.py --root "$ADMISSION" validate \
  --scope new --wo58 "$WO58_ADMISSION" --approved-freeze-sha "$APPROVED_FREEZE_SHA"
python3.12 scripts/review_mistral_reserve.py --root "$ADMISSION" validate \
  --scope joint --wo58 "$WO58_ADMISSION" --approved-freeze-sha "$APPROVED_FREEZE_SHA"
```

## Checkout prerequisites

The unit tests run in an isolated checkout of this branch. Private intake
and validation also require the reviewed WO0058 code and the WO0060 shared
implementation. Fetch code refs if the local object database lacks either
pin. The official command uses the `WORKFLOW` commit even if the WO0060
branch has subsequent documentation or tests.

```bash
git fetch origin refs/pull/66/head refs/heads/exp/sl-diversity-admission
git cat-file -e '9078f8bef2fb83417b423a15b2af21a045a06a00^{commit}'
git cat-file -e '7482789af037252876a7367712b2dcfee858cb6d^{commit}'
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
  python3.12 -m unittest discover -s tests -p test_wo62_reserve.py
```

## Frozen review evidence

All 2,916 originals received individual AI decisions. The delegated
GPT-6.3 Astra high reviewer accepted 1,667 and rejected 1,249. The private
accepted originals and review sidecar are byte-bound to the authorized
freeze. The official runs were launched at
`3c2283d8bbd9f17c37145c2fd16fe830e3aab4b7` with the shared implementation
from [#67](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/67).
The new scope returned `TEXT_ACCEPTED` with 1,667 training-side rows and
96 independent holdout rows. Joint validation status and exact input/report
digests are in the [aggregate evidence](../data-reports/0062-slovenian-reserve-text-validation.json).

The accepted reserve covers 32 domains, eight registers and 176 domain–register
cells. It adds 995 normalized word types relative to the 36,888 prior rows.
These are surface word types, including inflections. They are descriptive
coverage measures and do not establish acoustic benefit.

Preserve the exact accepted originals and review sidecar privately under
`reserve-v2/frozen/` with the same approved freeze SHA-256:

```bash
python3.12 scripts/review_mistral_reserve.py --root "$ADMISSION" preserve \
  --wo58 "$WO58_ADMISSION" --approved-freeze-sha "$APPROVED_FREEZE_SHA"
```

The joint scope returned `TEXT_ACCEPTED` with 38,555 training-side rows
and 96 independent holdout rows. Both reports match the pinned configuration,
input partition hashes, review counts and protected index identities. Every
check passed and neither scope had a fuzzy pair requiring review.

The Python 3.12 full suite ran 532 tests with 523 passing and nine skipped.
The focused suite passed in an archive-only checkout. Tracked Python
compilation, repository hygiene, shell syntax and whitespace checks passed.
Format/lint and type checking are unconfigured. GPU checks are out of scope.
