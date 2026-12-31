"""Recreate private WO0055 historical prefix and quarantine artifacts."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from scripts import preflight_v5_refresh_supplement as supplement
from scripts import run_v5_refresh as base
from scripts import select_v5_refresh_subset as selection
from slaif_asr import data_quality as quality

ORIGINAL_PREFIX_REVISION = "ae735cc70c813f0db4164ae9e50bd579d49ac65f"
EXPECTED_PAIR_SHA = "fca538712bd465d2769aac0aab6a8e5a3a1580f3c2b3877063ffd3dfbee0b265"
EXPECTED_REPORT_SHA = {
    "v5": "e39df2d286fd6d5e4cae9c2f5dce78bfd62e5892601cef82a05b30f870b781a4",
    "joint": "1e759494fe6d10eca377dfe52e2488caf697641e966bcc6538d59cdddd61262b",
}


def prefix(root, out, scope):
    source = root / "inputs"
    config = quality.load_json(base.TEXT_CONFIG)
    thresholds = config["similarity"]
    if min(thresholds["token_jaccard_review_threshold"], thresholds["character_jaccard_review_threshold"]) < .72:
        raise ValueError("Unexpected original Jaccard thresholds")
    with tempfile.TemporaryDirectory(dir=out) as name:
        work = Path(name)
        training = source / base.TEXT
        extra_reviews = []
        if scope == "joint":
            addon, extra_reviews, _ = supplement.approved_subset(root / "supplement" / "inputs")
            projected = work / "supplement.local.jsonl"
            quality.atomic_write_jsonl(projected, addon)
            joined = work / "training.local.jsonl"
            original = training.read_bytes()
            joined.write_bytes(original + (b"" if original.endswith(b"\n") else b"\n") + projected.read_bytes())
            training = joined
        review = work / "review.local.jsonl"
        with review.open("wb") as stream:
            for content in ((source / base.REVIEW).read_bytes(), *extra_reviews,
                            (source / base.HOLDOUT_REVIEW).read_bytes()):
                stream.write(content if content.endswith(b"\n") else content + b"\n")
        with patch.object(quality, "candidate_pairs_from_shingles", selection.prefix_pairs):
            report, items = quality.validate_corpus(
                corpus_id=f"wo0055-{scope}-exact-prefix-diagnostic",
                config=config, config_sha256=quality.canonical_json_sha256(config),
                retired_registry=quality.load_json(base.TEXT_CONFIG.with_name("retired_corpora.json")),
                partitions={"selected_training": training, "synthetic_holdout": source / base.HOLDOUT},
                linguistic_review_path=review, protected_index_paths=[source / item for item in base.INDEXES],
                repository_revision=ORIGINAL_PREFIX_REVISION,
            )
    quality.assert_privacy_safe_report(report)
    report_path = out / "validation.diagnostic.json"
    items_path = out / "review-items.local.jsonl"
    quality.atomic_write_json(report_path, report)
    quality.atomic_write_jsonl(items_path, items)
    if quality.sha256_file(report_path) != EXPECTED_REPORT_SHA[scope] or quality.sha256_file(items_path) != EXPECTED_PAIR_SHA:
        raise ValueError("Recreated historical diagnostic digest differs")
    print(f"WO0055 {scope} original prefix digests match", flush=True)


def quarantine(root, out, rows):
    directory = root / "supplement"
    decision = quality.load_json(directory / "blind-review-decisions.local.json")
    blind = directory / "blinded.local.jsonl"
    blind_key = directory / "blind-key.local.json"
    if decision["sample_sha256"] != quality.sha256_file(blind) or decision["blind_key_sha256"] != quality.sha256_file(blind_key):
        raise ValueError("Private blind evidence does not match the recorded review")
    sample = {row["i"]: row["text"] for row in quality.load_jsonl(blind)}
    sources = quality.load_json(blind_key)
    major, milder = set(decision["major_indices"]), set(decision["milder_indices"])
    if len(major | milder) != 15 or major & milder:
        raise ValueError("Unexpected review decisions")
    by_text = {}
    for index, row in enumerate(rows):
        by_text.setdefault(row["target_text"], []).append((index, row["candidate_id"]))
    exclusions = []
    for number in sorted(major | milder):
        group = sources[str(number)]
        matches = [(index, key) for index, key in by_text.get(sample[number], [])
                   if (group == "gams_v4_prefix" and index < 16000)
                   or (group == "gams_v5_additions" and index >= 16000)]
        if len(matches) != 1:
            raise ValueError("Private blind row could not be joined uniquely")
        exclusions.append({"candidate_id": matches[0][1],
                           "reason": "blind_review_major" if number in major else "blind_review_milder"})
    exclude_ids = {row["candidate_id"] for row in exclusions}
    keys = sorted((row["candidate_id"] for row in rows if row["candidate_id"] not in exclude_ids),
                  key=lambda key: (quality.sha256_text(f"wo55-v5-quarantine:{key}"), key))
    exclusions.extend({"candidate_id": key, "reason": "batch_alignment_hash_order"} for key in keys[:17])
    output = out / "exclusions.local.jsonl"
    quality.atomic_write_jsonl(output, exclusions)
    if quality.sha256_file(output) != selection.QUARANTINE_SHA:
        raise ValueError("Recreated quarantine digest differs")
    print("WO0055 original quarantine digest matches", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("v5", "joint", "quarantine"))
    parser.add_argument("--root", type=Path, default=os.getenv("REFRESH_ROOT"))
    args = parser.parse_args()
    if args.root is None or not args.root.is_absolute():
        parser.error("set REFRESH_ROOT or --root")
    os.umask(0o077)
    rows = base.verify_inputs(args.root)
    directory = args.root / "recreated-diagnostics"
    directory.mkdir(mode=0o700, exist_ok=True)
    base.private_path(directory, 0o700)
    out = directory / args.scope
    out.mkdir(mode=0o700, exist_ok=True)
    with base.locked(out):
        if args.scope == "quarantine":
            quarantine(args.root, out, rows)
        else:
            prefix(args.root, out, args.scope)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"WO0055 private reproduction blocked ({type(exc).__name__})") from None
