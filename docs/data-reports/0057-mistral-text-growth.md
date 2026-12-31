# WO0057 — Mistral Slovenian text growth evidence

WO0057 generated a text-only draft pool for independent WO0058 review. The
supervising reviewer scoped the pilot and approved the scale amendment under
operator direction. The scale decision supersedes the pilot-only boundary.

## Reproduction and scope

| Input | Exact revision or digest |
| --- | --- |
| Starting main | `32ee3af9fa70f9da3e6ecf0f37a877d63c2cf4bc` |
| Pilot runner | `57039de80f115e11d8e211db80dc0cecc8fb153d` |
| Scale runner and authorization | `1f2bd261bce7b585f30f6d44be1a4ddbc903c048` |
| Pinned WO0051 screening dependency | `55d9d27469a126cb7a64e1691ab51b77ccc46d96` ([PR #60](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/60)) |
| Frozen plan SHA-256 | `0ed8eda137f0dda737975cc25076451a5de56842fa65eb0a34f688004f82709a` |
| Scale prompt suffix SHA-256 | `d0ef01cccd07b3450735bc132c509a8fa7e2d772c032035ad02de2b2e4c6ee8b` |

The commands below describe the historical invocations at their respective
pins. Supply the private profile to the child process through
`DRAFT_API_BASE`, `DRAFT_API_KEY`, and `DRAFT_MODEL`. Set
`WO57_RUN` to the authorized ignored run directory and `WO51_REPO` to
a local repository containing the pinned WO0051 object. The scale command
requires the exact bound pilot snapshot and plan. Replaying provider
generation would require fresh authorization. The deployed Mistral 5 Nano
weight revision is unknown, so the recorded parameters and seeds cannot
establish byte-identical provider output.

```bash
PYTHONPATH=. python scripts/generate_mistral_growth.py \
  --root "$WO57_RUN" --prior-repo "$WO51_REPO" --workers 2

PYTHONPATH=. python scripts/generate_mistral_growth.py \
  --root "$WO57_RUN" --prior-repo "$WO51_REPO" \
  --scale-approval docs/work-orders/0057-scale-approval.json
```

Pilot rows record `wo0057-sl-growth-prompt-v1`. Scale rows use the
same schema 2.0 and record `wo0057-sl-growth-prompt-v2`. Scale appended
only the approved instructions to each frozen cell's prompt. It reused
the matrix and seeds and sent no existing sentences, protected
references, or ASR-derived steering. The operator confirmed internal
TTS, ASR training, and distillation rights under the scoped precedent.
WO0057 authorizes generation only, with no public corpus or model
release. [PR #63](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/63)

## Results and handoff

| Phase | Calls | Complete | Incomplete | Requested lines | Screened input lines | Draft rows retained | Format rejects | Length rejects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot | 32 | 32 | 0 | 320 | 320 | 319 | 0 | 1 |
| Scale | 992 | 906 | 86 | 9,920 | 9,060 | 8,923 | 120 | 17 |
| Total | 1,024 | 938 | 86 | 10,240 | 9,380 | 9,242 | 120 | 18 |

No requests were retried. The 86 responses classified as incomplete
contributed zero rows. The runner groups incomplete responses without
retaining individual provider finish reasons. The first 128 scale calls
had a median of 27.647 seconds and qualified for eight workers. The
full scale median was 31.377 seconds. The runner reevaluated concurrency
at later boundaries.

The pilot covered one call per domain, four per register, and eight per
situation index. The full plan covered each of 1,024 distinct cells once,
with 32 calls per domain, 128 per register and 256 per situation index.
The retained draft pool covers all 32 domains (236–319 rows each), eight
registers (1,063–1,249 rows each), and 32 named register situations
(208–320 rows each). Labels are provisional and these counts measure
coverage of prompting choices.

| Cumulative calls | Draft rows | Snapshot index SHA-256 |
| ---: | ---: | --- |
| 32 | 319 | `52141f6dbb3abf888b3dd260e05128c76651551d763310a5ded6a3092c6fd2af` |
| 128 | 1,161 | `78ecc23ac439b1cc8ca49925e7e5a199476698b4dc04363c0a71f711c9bf80c3` |
| 256 | 2,327 | `97b0eed41ccb9c41c78cf03dad16adfcedc8e9a9ed9c80f6a4b075c3e55f057f` |
| 384 | 3,454 | `12452e70183c201a20627ddd8c21cf477c0284bf8baa51b7c87167df245c9958` |
| 512 | 4,594 | `954d62eab8505fa8ae4dd66e984d54e5cbc326382db3ff6864facb677127e6a8` |
| 640 | 5,721 | `4c71e4a399143fd2faad861d57bcc160213b9a70823043842c9fa348e7aa1d47` |
| 768 | 6,938 | `09ec914ac128c24d73d8f80c2a5fb658c7ffa79cd777c0f7c516496d8112be81` |
| 896 | 8,124 | `a47c2be6e5f8e5260b39b2bdb09b21050b393731665005d029d544ae88fffacd` |
| 1,024 | 9,242 | `e7b306ae5b0edfaa59b888e1c4acccf21af8256d767b482382121d2673ac41c4` |

| Private snapshot component | SHA-256 |
| --- | --- |
| Pilot candidate JSONL | `519bda07d99eb8c6a46992d1e9bb5048e07c61c480fde414c81ab37cb491df2e` |
| Pilot aggregate receipt | `b721f29ca032ba6c1ad5bf376c113f49e0d008de8415a4be95ff53ca6ac992d9` |
| Final candidate JSONL | `88e842b7bef9c6aa81fb03b39ae0482134fe4e1e6a137d912ef7da96416565a9` |
| Final aggregate receipt | `dc6e2de589932b12ea1058bae66db85d96737f906b7bd5f7ad1578ad5102c210` |
| Ordered private call receipt digest | `40defecd9645d7cbe99fe6ddd37c990918f8cdb2c9ab1a1a274399af6dfeb7ed` |

Private verification checked all 1,024 receipts against the plan, revision
assignments, all nine read-only snapshot indexes, every previous-snapshot and
receipt digest, byte-prefix stability, and uniqueness of candidate IDs and
screened surface forms. The final WO0058 handoff uses `checkpoint-1024/`
within the authorized private run directory.

In the initial pilot review, 317 of 319 drafts passed the structural
prefilter. Of those 317, the supervising reviewer linguistically approved
179 unchanged and rejected 138. The two pilot-only concentration
exclusions became reviewable at 128 calls, when the larger distribution
passed the concentration check. The reviewer flagged repetitive causal
endings, helper-like speech, and agreement errors. The amended prompt
addresses those findings.
WO0057 classifies all 9,242 rows as `DRAFT`. WO0058 owns the independent
row review, structural and fuzzy validation, prior-pool overlap checks,
and the review yield against the 4,096 target. The 792 previously approved
originals are outside the counts above and require joint collection checks
for reuse. The delegated AI review boundary is documented separately.
[PR #62](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/62)

## Verification

- `.venv/bin/python -m unittest discover -s tests` on Python 3.12.15
  ran 537 tests, with 528 passed and 9 skipped. An initial run on the
  unsupported system Python 3.13 without the repository venv had five
  environment errors, covering the missing venv and removed `audioop`.
- `.venv/bin/python -m unittest discover -s tests -p test_mistral_growth.py`
  passed all seven focused tests.
- `git ls-files -z '*.py' | xargs -0 .venv/bin/python -m py_compile`
  passed for 180 tracked Python files. `bash -n` passed on each of the
  18 shell scripts in `scripts/`.
- Repository hygiene, Git whitespace, and staged artifact and secret
  pattern scans passed. The private run root is Git-ignored.
- GPU tests and training were outside WO0057. The live CPU-side provider
  generation and snapshot verification supply integration evidence.
