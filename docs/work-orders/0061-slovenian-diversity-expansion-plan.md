# WO0061 — Slovenian linguistic diversity expansion plan

This planning-only work order records a deterministic CPU schedule for a
possible next phase. It grants zero authorization for provider calls,
generation, training, scoring, or synthesis. The schedule contains topic
and intent labels only. No prompts, sentences, references, credentials,
or service integration are included.

## Budget and balance

Eight blocks each cover 32 domains with eight cells per domain and 32
planned lines per cell. The ceiling is 2,048 serial calls and 65,536
candidate lines. Each block contains eight 32-call slices. In each
slice, every domain occurs once and every intent occurs twice. Each of
the 512 domain–intent pairs occurs four times, once in each of the
domain's four settings. Every domain visits all four settings in its
first four slices and visits each setting once again before block end. All six WO0059 domains are retained. The other
26 emphasize concrete coordination, institutional interaction, and
public-speech settings. P01–P08 preserve the WO0059 phenomena. P09–P16
cover open questions, yes/no or alternative questions, requests, live
observations, single speaker turns in a conversation (P13), explanations,
extended accounts, and past-tense anecdotes. P13 excludes concatenated
dialogue and speaker labels. For sensitive contexts, future prompts must
exclude medical, voting, legal or emergency advice, dates and factual
claims. Planned labels describe intent and remain
provisional until verified in actual reviewed text.

The eventual objective is 32,768 net approved distinct rows. If the
1,667-row reserve is validated and admitted, the remaining target ceiling
is 31,101 including any future accepted pilot rows. Recompute the deficit
from the actual admitted reserve and pilot counts before setting a launch
budget. The planning ratio is an allowance for rejects, not a measured
yield. The current plan contains zero generated lines and zero approved
rows. [WO0059 pilot](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/69),
[prior growth admission](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/66),
[reserve admission](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/68)

## Adaptive review checkpoints

1. Before any launch, review the actual WO0059/WO0060 pilot findings,
   independent protected-scope checks and reserve disposition. Record any
   revised matrix as a new version with its own digest and budget. Obtain
   a separate generation authorization for any work outside existing scope.
   Review may be delegated under WO0054 / PR #62. Within an authorized
   scope, these review checkpoints do not require renewed user approval.
2. Before authorizing the rest of the first block, inspect the first
   balanced 32 calls for actual primary-intent coverage, linguistic quality,
   novel setting coverage, format and repetition. Check review yield and
   service stop conditions. Record gaps and pause for approval of any
   changes. Preserve any executed prefix and its receipts.
3. Before each subsequent block, review independent row and collection
   outcomes, approved distinct yield and remaining quota. Admit only
   separately reviewed originals that pass structural, family,
   protected-reference and cross-partition gates. Never relax those gates
   to fill the target. Preserve all prior decisions and record any
   shortfall. Further generation and downstream use require separate
   authorization.
   [WO0060 admission](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/67)

## Reproduction and evidence

```bash
python3.12 scripts/plan_slovenian_diversity_expansion.py
python3.12 scripts/plan_slovenian_diversity_expansion.py --matrix
python3.12 -m unittest discover -s tests -p test_slovenian_diversity_expansion.py
```

The canonical SHA-256 of compact key-sorted UTF-8 matrix JSON, before
the CLI's newline, is
`c73492437f69571c18061da66d7b1c23427d89c24d8fe65a3ca93206b43aca6b`.
The matrix planning IDs and seeds are unique and fixed within this
revision. Five focused CPU tests verify the 2,048-cell budget, 64
balanced slices, all 512 pairs, early setting coverage, deterministic digest and zero execution
or admission counts. Python compilation, repository hygiene, Git
whitespace and privacy/artifact scans passed. GPU and service tests are
outside this order.
