"""Private combined text admission for the separate WO0055 supplement."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from slaif_asr.data_quality import (
    assert_privacy_safe_report, atomic_write_json, atomic_write_jsonl, canonical_json_sha256,
    load_json, load_linguistic_reviews, sha256_file, sha256_text, validate_corpus,
)
from scripts import run_v5_refresh as base

SOURCE = "approved-originals.local.jsonl"
AI_REVIEW = "ai-linguistic-review.local.jsonl"
SUPPLEMENT_INPUTS = {
    SOURCE: "42b998338222dfc65b42b1840716c5419180691d50fc506177592103cc2482ad",
    AI_REVIEW: "fd930f732cded20322a52f683ed134bdc86ffc7351410927515747eafaaeade9",
}
APPROVED_ROWS = 794
SUPPLEMENT_ROWS = 792


def approved_subset(directory):
    base.private_path(directory, 0o700)
    for name, digest in SUPPLEMENT_INPUTS.items():
        path = directory / name
        base.private_path(path, 0o600)
        if sha256_file(path) != digest:
            raise ValueError(f"Supplement input hash mismatch: {name}")
    originals = (directory / SOURCE).read_bytes().splitlines(keepends=True)
    records = {row["candidate_id"]: (row, hashlib.sha256(line).hexdigest())
               for line in originals for row in (json.loads(line),)}
    review_lines = (directory / AI_REVIEW).read_bytes().splitlines(keepends=True)
    reviews = {row["candidate_id"]: (row, line) for line in review_lines for row in (json.loads(line),)}
    if len(originals) != APPROVED_ROWS or len(review_lines) != APPROVED_ROWS or len(records) != APPROVED_ROWS:
        raise ValueError("Unexpected approved source count")
    if records.keys() != reviews.keys() or len(reviews) != APPROVED_ROWS:
        raise ValueError("AI review coverage mismatch")
    for key, (row, digest) in records.items():
        review, _ = reviews[key]
        if (row["partition_role"], row["license"], row["spoken_text"]) != (
            "synthetic_candidate", "unverified-local-review-only", row["target_text"]
        ) or (review["outcome"], review["reviewer_type"], review["reviewer_model"],
              review["source_row_byte_sha256"]) != ("ACCEPT", "AI", "GPT-6.3 Astra high", digest):
            raise ValueError("AI review lineage mismatch")
    keys = sorted(records, key=lambda key: (sha256_text(f"wo55:{key}"), key))
    selected = [{**records[key][0], "partition_role": "selected_training"} for key in keys[:SUPPLEMENT_ROWS]]
    return selected, [reviews[key][1] for key in keys[:SUPPLEMENT_ROWS]], keys[SUPPLEMENT_ROWS:]


def plan_batches(rows, wave):
    if wave not in (1, 2):
        raise ValueError("Invalid supplement wave")
    voices = base.STYLES[:4] if wave == 1 else base.STYLES[4:]
    ordered = sorted(rows, key=lambda row: (len(row["target_text"]), row["candidate_id"]))
    # Format one complete batch per eight consecutive source rows. Each
    # batch has eight clips per preset and no held-out style.
    clips = [(row, voice) for row in ordered for voice in voices]
    if not clips or len(clips) % base.BATCH:
        raise ValueError("Unexpected supplement batch remainder")
    return [(index // base.BATCH, clips[index:index + base.BATCH])
            for index in range(0, len(clips), base.BATCH)]


def preflight(root, supplement, commit, standalone=False):
    v5_rows = base.verify_inputs(root)
    rows, review_lines, batching_exclusions = approved_subset(root / "supplement" / "inputs")
    if {row["candidate_id"] for row in v5_rows} & {row["candidate_id"] for row in rows}:
        raise ValueError("v5 and supplement candidate ID collision")
    selected = supplement / "selected-supplement.local.jsonl"
    atomic_write_jsonl(selected, rows)
    # Bind the authorization without amending the original source or review rows.
    atomic_write_json(supplement / "rights.local.json", {
        "work_order": "0055-supplement", "decision_date": "2026-12-31",
        "authority": "OPERATOR_CONFIRMED", "deployment": "operator-attested Mistral 5 Nano on research infrastructure",
        "weight_revision": None, "approved_originals_sha256": SUPPLEMENT_INPUTS[SOURCE],
        "ai_review_sha256": SUPPLEMENT_INPUTS[AI_REVIEW], "rights_scope_rows": APPROVED_ROWS,
        "internal_tts": True, "internal_asr_training": True, "distillation_permitted": True,
        "publication_authorized": False, "actual_usage": "text outputs only, RNNT ASR loss",
        "original_license_field": "unverified-local-review-only",
        "selected_rows": len(rows), "selected_sha256": sha256_file(selected),
        "batching_excluded_candidate_ids": batching_exclusions,
    })
    inputs = root / "inputs"
    policy = load_json(base.TEXT_CONFIG)
    with tempfile.TemporaryDirectory(dir=supplement) as staging:
        transient = Path(staging)
        train = transient / "combined-training.local.jsonl"
        with train.open("wb") as stream:
            if not standalone:
                original = (inputs / base.TEXT).read_bytes()
                stream.write(original if original.endswith(b"\n") else original + b"\n")
            stream.write(selected.read_bytes())
        combined = transient / "combined-review.local.jsonl"
        with combined.open("wb") as stream:
            source_review = () if standalone else ((inputs / base.REVIEW).read_bytes(),)
            for review in (*source_review, *review_lines, (inputs / base.HOLDOUT_REVIEW).read_bytes()):
                stream.write(review if review.endswith(b"\n") else review + b"\n")
        report, issues = validate_corpus(
            corpus_id=("sl-wo0055-supplement-standalone" if standalone
                       else "sl-corpus-v5-scale8000-refresh-supplement"), config=policy,
            config_sha256=canonical_json_sha256(policy),
            retired_registry=load_json(base.TEXT_CONFIG.with_name("retired_corpora.json")),
            partitions={"selected_training": train, "synthetic_holdout": inputs / base.HOLDOUT},
            linguistic_review_path=combined, protected_index_paths=[inputs / name for name in base.INDEXES],
            repository_revision=commit,
        )
        report["combined_review_sha256"] = sha256_file(combined)
    assert_privacy_safe_report(report)
    atomic_write_json(supplement / "text-validation.json", report)
    atomic_write_jsonl(supplement / "text-review-items.local.jsonl", issues)
    expected = SUPPLEMENT_ROWS + (0 if standalone else base.ROWS)
    if (report["final_text_status"] != "TEXT_ACCEPTED"
            or report["row_counts"] != {"selected_training": expected, "synthetic_holdout": base.HOLDOUT_ROWS}
            or report["linguistic_review"]["outcome_counts"] != {"ACCEPT": expected + base.HOLDOUT_ROWS}
            or any(status != "PASSED" for status in report["checks"].values())):
        raise ValueError("Combined supplement text validation did not pass")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("REFRESH_ROOT"))
    parser.add_argument("--standalone", action="store_true")
    args = parser.parse_args()
    if args.root is None or not args.root.is_absolute():
        parser.error("set REFRESH_ROOT or --root")
    os.umask(0o077)
    commit = base.git("rev-parse", "HEAD")
    if base.git("status", "--porcelain", "-uno"):
        raise ValueError("Commit tracked changes before execution")
    base.private_path(args.root, 0o700)
    supplement = args.root / "supplement"
    if args.standalone:
        supplement = supplement / "standalone"
        supplement.mkdir(mode=0o700, exist_ok=True)
    with base.locked(supplement):
        preflight(args.root, supplement, commit, standalone=args.standalone)
    print("WO0055 supplement CPU preflight passed")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"WO0055 supplement blocked ({type(exc).__name__}). Review private stage evidence.", file=sys.stderr)
        sys.exit(1)
