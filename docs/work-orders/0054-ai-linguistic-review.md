# Work Order 0054 — AI linguistic review of synthetic Slovenian candidate text

## Decision and rationale

On 2026-12-31 the human lead authorized GPT-6.3 Astra high to approve
synthetic Slovenian candidate text linguistically after independent row-by-row
review. Its documented approval is sufficient without native-speaker signoff.
The standing permission avoids duplicating a complete linguistic review.
Identify GPT-6.3 Astra high as an AI reviewer. This decision supersedes draft
Work Order 0051’s requirement for independent **human** Slovenian linguistic
review on this track. Its full-coverage and independence requirements still apply.

## Evidence required

Record the reviewer type, exact model/configuration, decision date and review
revision, and the human authorization for using this reviewer. Preserve all
outcomes by candidate ID, including mixed accept, reject, and revise decisions,
bound to the exact reviewed corpus SHA-256 and row count. Hash and count any
accepted subset separately and preserve its lineage to the reviewed originals.
Verify labels during review where automated checks are unreliable. Revised text
requires fresh review and fingerprints. Independently validate the accepted
collection and rerun cross-partition and protected-reference checks before
text admission.

## Claim and scope

For `sl-mistral-expanded-v1`, 794 of 1,504 unchanged original rows received
linguistic approval. That count describes only the linguistic review outcome
for those exact rows. Any text admission still requires independent
collection checks, source rights and provenance, and the applicable
partition and leakage checks. Keep the synthetic holdout independent and
diagnostic and real Slovenian speech validation-only under the existing
governance. Acoustic validation, training authorization and certification,
real-speech acceptance, and release gates each retain their existing criteria.

This implementation updates policy documentation. Verify consistent reviewer,
evidence and gate language across the affected documents, check links and Git
whitespace, and scan the patch for secrets, private data, and large artifacts.
