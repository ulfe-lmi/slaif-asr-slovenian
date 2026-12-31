# WO0055 text diagnostics

The comparison uses `sl-asr-normalization-v1` and 792 sentences per sample.
For each historical group, 30 samples draw uniformly without replacement
within each sample, using seed 551230. The token comparison draws 5,000
occurrences without replacement from each sample's pooled tokens using seed
551231. Historical values below are medians, with observed ranges where shown.

| Metric | Selected Mistral | GaMS v4 prefix | GaMS v5 additions |
| --- | ---: | ---: | ---: |
| Token p10 / p50 / p90 | 6 / 12 / 16 | 4 / 7 / 12 | 5 / 7 / 12 |
| Unique types per 5,000 tokens | 2,339 | 2,045 (1,958–2,136) | 2,027 (1,980–2,101) |
| Distinct bigrams | 87.6% | 78.4% (77.0–80.0%) | 77.3% (76.4–78.8%) |
| Distinct trigrams | 98.2% | 93.3% (92.4–94.8%) | 92.7% (92.0–94.0%) |
| Most frequent two-word opening | 2.0% | 5.2% (4.2–6.7%) | 12.8% (9.8–14.6%) |
| Ten most frequent two-word openings | 8.5% | 19.9% (17.9–21.8%) | 29.9% (27.1–33.0%) |
| Questions | 20.7% | 24.7% (21.0–27.4%) | 32.6% (29.2–35.2%) |

The 792 selected Mistral texts contribute 959 normalized token types absent
from all 64,000 historical GaMS v5 texts, a 3.44% vocabulary increase by this
surface-form definition. The 1,504-row original Mistral draft has 2,386 types
per 5,000 sampled tokens, 83.0% distinct bigrams and 97.3% distinct trigrams.
Its sentence count and selection differ from the matched comparison.

An independent seed, 551232, sampled 50 rows uniformly without replacement
from each group and shuffled the 150 rows together. The reviewer recorded
decisions before seeing the key. Possible recognition from earlier review
limits blinding. This small diagnostic spot review establishes neither
readmission nor model quality.

| Source | Major defects | Milder concerns | No salient defect |
| --- | ---: | ---: | ---: |
| Selected Mistral | 0 | 0 | 50 |
| Historical v4 prefix | 2 | 3 | 45 |
| Historical v5 additions | 2 | 8 | 40 |

The reviewed selected sample looks more diverse and drew fewer objections
than either historical sample. Different selection, register and length
distributions limit attribution to a generator. No original text or review
decision was edited. The 15 historical flags are excluded from the revised
v5 selection. The private evidence binds the blinded file, key, decisions
and exclusion membership by SHA-256.
