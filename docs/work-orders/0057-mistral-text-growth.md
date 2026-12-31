# WO0057 — Slovenian Mistral text growth

Under operator direction, the supervising reviewer initially authorized a
32-call text-only pilot at ten requested lines per call within a frozen
1,024-cell plan. The reviewed scale amendment superseded the pilot-only
decision and authorized the remaining 992 calls. The committed scale
decision binds the original plan, completed pilot snapshot, and exact
prompt suffix. The planning target is 4,096 new reviewed distinct sentences
from 10,240 requested lines, alongside 792 previously approved originals.
A shortfall does not authorize backfill or weaker checks.

Use the same operator-authorized private Mistral 5 Nano profile as
WO0051, whose generator is pinned at `55d9d27469a126cb7a64e1691ab51b77ccc46d96`
(PR #60). The deployed weight revision is unknown. Use low effort,
temperature 0.75, a 10,240-token output cap, and fresh seeds 570001–571024.
Use private environment credentials and the same HTTPS chat interface. No
examples, existing text, protected references, or ASR-derived steering may
enter any outgoing prompt. The project lead confirms internal TTS, ASR and
distillation rights for the deployment output under the scoped precedent in
PR #63. Publication and release are outside this authorization. Keep rights
provenance separate from the model's unverified weight revision.

The versioned matrix spans 32 domains, eight registers, and four distinct
situations for each register. The pilot takes one cell per domain, four per
register, and eight per situation index. Use standalone natural speech
acts and varied Slovenian syntax. The matrix includes conversational
questions and answers, requests and instructions, everyday conversations,
factual explanations, constructive technical and civic descriptions, and
short narrative observations. Labels are provisional prompts. Review must
confirm the actual content, logic, language, and register.

Start at concurrency 2. Pilot concurrency can be set up to 4, with a future
absolute cap of 8 only in the absence of overload. Honor bounded shared
429 backoff. Stop new submissions on a transport or service blocker. Keep
per-call receipts and treat a request left in flight without a response as
ambiguous. Completed calls and ambiguous requests are not resubmitted.
Accept a response for screening only when the provider marks it complete.
A short complete response yields only available lines. A truncated response
contributes no rows. Export deterministically in call and source-line order.

## Private handoff

The user-designated ignored run root has mode 0700. Use:

- `plan.local.json` for the frozen complete matrix and pilot order.
- `calls/<call-id>.json` for private call status, accepted-response lines,
  and request and response hashes. Keep endpoint, deployment alias and
  credentials out of these files and console output.
- `candidates.local.jsonl` for schema 2.0 `synthetic_candidate` records.
  Stable row IDs use `growth57-<seed>-<line>`. Source family binds the
  generation call, utterance family identifies the row, and the declared
  template family is unset. Targets exactly match spoken text. Generation
  provenance records the public model description, unknown weight revision,
  prompt revision, seed, provisional register and situation, and exact
  request-byte and response-text SHA-256 digests.
- `generation.aggregate.json` for sanitized coverage and rejection counts,
  effective pilot limit, and SHA-256 of the plan and candidate bytes.
- `pilot-snapshot/` for the write-once WO0058 handoff of the candidate JSONL
  and aggregate receipt. `snapshot.json` binds both files and the frozen plan
  by SHA-256. The snapshot contains no endpoint, private alias or credential.

The WO0057 generation outputs remain `DRAFT`. Reuse the pinned WO0051 screening logic and the
repository record validator. Full structural and fuzzy validation, local
protected-reference and prior-pool overlap checks, and independent row-by-row
linguistic review remain prerequisites to admission. The delegated AI review
authorization is documented in WO0054 / PR #62. Any eventual reuse of the
previous 792 requires the joint collection checks. Draft yield is separate
from reviewed acceptance. This order authorizes no audio, GPU work, scoring,
training, publication, or release.

## Verification

Run the focused planner, screening, resume, backoff and ordering tests.
Verify Git whitespace, repository hygiene, ignored private output and the
sanitized pilot receipt. Commit the protocol before any requests. Pause at
the pilot boundary for strategic review.

## Scale checkpoints

Scale requires a separate committed decision bound to the exact pilot index
and frozen plan hashes. The scale order is a deterministic permutation of
the frozen matrix. It starts with the pilot and adds 32-call blocks with one
call per domain, four per register, and eight per situation index. Within the
full stream, the first occurrence of a screened surface form wins. A
checkpoint manifest must preserve the previous manifest byte for byte as a
prefix.

At cumulative call counts 128, 256, and every subsequent multiple of 128 up
to 1024, the runner publishes a write-once `checkpoint-NNNN/` using the
pilot snapshot file contract. The aggregate also binds the previous snapshot
index and the ordered private call receipt hashes. Readers use snapshot
directories for WO0058 and verify their index before review. Live export
files may be replaced as checkpoints advance.

An approved pilot qualifies scale to start at four workers, subject to the
command's worker cap. After the first 128 post-pilot requests, scale may
increase to eight only with no service error, timeout, or rate limit and
median call latency at or below 30 seconds. A slower median keeps concurrency
at four. An isolated length-limited response does not signal overload.
A rate-limit retry reduces concurrency to two at the next boundary and
backoff applies immediately. An unresolved service error or timeout stops
submission. Later checkpoint intervals apply the same latency and retry
policy. Resumption submits only calls without a persisted receipt.

## Reviewed scale amendment

Of 319 pilot drafts, 317 passed the initial structural prefilter. The
supervising reviewer linguistically approved 179 of those 317 unchanged
and rejected 138. The two pilot-only concentration exclusions became
reviewable at 128 calls, when the larger distribution passed the
concentration check. The supervising reviewer authorized up to 992
further calls under operator direction. The remaining requests append
the exact UTF-8 suffix in the runner to their frozen base prompts. The
committed scale decision binds the suffix digest, revision, original plan,
and pilot snapshot. The suffix asks for direct conversational speech,
limits the specified causal and contrast constructions to two sentences
per response, and asks for varied syntax and a silent grammar and logic
check. The provider receives only the amended prompt for its cell. The
matrix, seeds, earlier requests, and pilot snapshot remain unchanged.
WO0058 consumes the same schema and can group on
`generation.prompt_revision`. The 4,096 target refers to reviewed rows.
