# WO0056 supplement fidelity disposition

**Decision** — GPT-6.3 Astra high, acting as the delegated AI reviewer, approved
supplement fidelity for the single WO0056 diagnostic. The reviewer reported
direct listening to 42 distinct synthetic WAVs. This records the supplement
fidelity decision. The curated v5 fidelity decision and WO0056 training
admission remain pending.

The paired audit replayed 256 distinct supplement WAVs through the untouched
NVIDIA Nemotron base and the pinned external MediaAtlas model. The same WAVs
and references were used for both replays at batch one, cache-aware context
`[56, 3]`, under the WO0050 recipe. MediaAtlas reports real-speech training
and serves only as an external diagnostic recognizer. Scores and hypotheses
were used for review triage only.

The sample contained 98 distinct targets because duration ranks overlapped
across presets. The AI reviewer listened to all 30 flagged clips, eight
preset controls, and seven additional recordings of one flagged target.
Three controls were also flagged, giving 35 distinct WAVs before the
seven same-target variants.

The reviewer heard frequent word-boundary errors in the recognizer outputs,
some compressed articulation, and one likely isolated missing syllable in a
final word. The reviewer heard that word intact in the other seven presets
for the same target. The listening review found no evidence of systematic text
substitution or truncation in the reviewed material. These are observations
from a targeted review with repeated targets. They support diagnostic use of
noisy synthetic audio and do not estimate defect prevalence in the collection.

| Model | Normalized WER | Normalized CER | Empty | Word deletions | Word insertions | Word substitutions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched base | 38.240% | 10.277% | 3 | 253 | 93 | 758 |
| External MediaAtlas | 12.816% | 1.890% | 0 | 59 | 39 | 272 |

Both normalized summaries use 2,887 reference words under
`sl-asr-normalization-v1`. Both models recorded word deletions on 44 clips
and word insertions on 18 clips. These ASR edit counts are diagnostic signals.

## Bound evidence

- WO0055 supplement Stage 9 certificate SHA-256 `d3072b884362979e19e90934539021d37b660e9be63a03dea39f3d86629e021a`.
- Certified supplement manifest SHA-256 `63eba8b178cdcb12f57d8cc71929a411e48891dd8347d4981afec61634f9e0d4`.
- Paired audit receipt SHA-256 `038363430333b714990ba8bf79cb36cc45650b5b4655f88357672838d6b22bb7`.
- Ordered audit sample SHA-256 `1b015805fbd5a8fb3e58d5cc60ea58296854778c5aeb88ab09579eeb1dd67b2c`.
- Pinned evaluator revision `7fd3594041b13443d202262562b260d64dc8902d` and NeMo revision `8044a3924bfcfe8ef71d792bb73bf274fe853575`.

Keep the certified 792-source, 6,336-clip supplement membership intact for the
admitted diagnostic plan if the remaining requirements pass. The fidelity
decision confers neither training authorization nor general training
eligibility. Review artifacts remain private.
