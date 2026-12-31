"""Private deterministic WO0055 historical-v5 curation and text gates."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from unittest.mock import patch

from scripts import preflight_v5_refresh_supplement as supplement
from scripts import run_v5_refresh as base
from slaif_asr import data_quality as quality

TARGET = 32000
CARRIER_CAP = 47 * TARGET // 1000
QUARANTINE_SHA = "b13633570a14c9c2198af700480926828aa924fe2151f05e57463b398bdca070"
SEED = "wo55-v5-32k"


def prefix_pairs(items):
    counts = Counter(token for shingles in items.values() for token in shingles)
    postings = defaultdict(list)
    pairs = set()
    for candidate_id, shingles in items.items():
        size = len(shingles)
        prefix_size = size - 7 * size // 10 + 1
        prefix = sorted(shingles, key=lambda token: (counts[token], token))[:prefix_size]
        for token in prefix:
            for other_id, other_size in postings[token]:
                if 100 * min(size, other_size) >= 72 * max(size, other_size):
                    pairs.add(tuple(sorted((candidate_id, other_id))))
            postings[token].append((candidate_id, size))
    return pairs


def order_key(key):
    return quality.sha256_text(f"{SEED}:{key}"), key


def carrier_features(row, config):
    text = quality.entity_masked_form(row["target_text"], tuple(row["entities"]))
    tokens = quality._tokens(text)
    result = Counter()
    bounds = config["carrier_detection"]
    for size in range(bounds["min_tokens"], bounds["max_tokens"] + 1):
        if len(tokens) >= size:
            prefix, suffix = tuple(tokens[:size]), tuple(tokens[-size:])
            result.update([("prefix", prefix), ("suffix", suffix)])
            if len(tokens) >= size * 2:
                result[("frame", (prefix, suffix))] += 1
            result.update(("internal", tuple(tokens[i:i + size])) for i in range(len(tokens) - size + 1))
    return result


def diagnostic_exclusions(root, source_ids):
    removed = set()
    digests = {}
    for scope in ("v5", "joint"):
        directory = root / "prefix-diagnostics" / scope
        report_path = directory / "validation.diagnostic.json"
        pairs = directory / "review-items.local.jsonl"
        report = quality.load_json(report_path)
        expected = base.ROWS + (supplement.SUPPLEMENT_ROWS if scope == "joint" else 0)
        if (report["corpus_id"] != f"wo0055-{scope}-exact-prefix-diagnostic"
                or report["configuration_sha256"] != quality.canonical_json_sha256(quality.load_json(base.TEXT_CONFIG))
                or report["row_counts"] != {"selected_training": expected, "synthetic_holdout": base.HOLDOUT_ROWS}
                or report["input_partition_byte_hashes"]["synthetic_holdout"] != base.INPUT_HASHES[base.HOLDOUT]
                or report["fuzzy_review_pair_counts"]["pairs_requiring_review"] != len(quality.load_jsonl(pairs))
                or (scope == "v5" and report["input_partition_byte_hashes"]["selected_training"] != base.INPUT_HASHES[base.TEXT])):
            raise ValueError("Unexpected original prefix diagnostic")
        for pair in quality.load_jsonl(pairs):
            removed.update({pair["left_candidate_id"], pair["right_candidate_id"]} & source_ids)
        for issue in report["issues"]:
            if (issue["check"] in {"cross_partition", "protected_indexes", "template_family_discovery"}
                    or issue["code"].endswith("_collision")):
                removed.update({issue.get("candidate_id"), issue.get("related_candidate_id")} & source_ids)
        digests[scope] = {"report_sha256": quality.sha256_file(report_path), "pairs_sha256": quality.sha256_file(pairs)}
    return removed, digests


def complete_collisions(root, config):
    inputs = root / "inputs"
    records, issues = quality.load_partition_records(
        {"selected_training": inputs / base.TEXT, "synthetic_holdout": inputs / base.HOLDOUT}, config
    )
    if issues:
        raise ValueError("Unexpected original source schema issue")
    fingerprints, _, _ = quality.compute_fingerprints(records, config)
    train = records["selected_training"]
    collisions = set()
    for view in ("surface", "number_masked", "entity_masked", "carrier_stripped"):
        groups = defaultdict(list)
        for row in train:
            groups[getattr(fingerprints[row.candidate_id], view)].append(row.candidate_id)
        collisions.update(key for members in groups.values() if len(members) > 1 for key in members)
    return collisions


def balance(rows, addon, rejected, config):
    groups = defaultdict(list)
    strata = {}
    cohort = {}
    for index, row in enumerate(rows):
        key = row["candidate_id"]
        cohort[key] = "v4" if index < 16000 else "v5_additions"
        strata[key] = (cohort[key], row["domain"], row["source_family_id"])
        if key not in rejected:
            groups[strata[key]].append(row)
    source_counts = Counter(strata.values())
    quotas = {stratum: count * TARGET // len(rows) for stratum, count in source_counts.items()}
    for stratum in sorted(quotas, key=lambda item: (-(source_counts[item] * TARGET % len(rows)), item))[
        :TARGET - sum(quotas.values())
    ]:
        quotas[stratum] += 1

    global_counts = Counter()
    for members in groups.values():
        for row in members:
            global_counts.update(carrier_features(row, config))
    for row in addon:
        global_counts.update(carrier_features(row, config))
    dominant = {feature for feature, count in global_counts.items() if count > CARRIER_CAP}
    used = Counter()
    for row in addon:
        used.update({feature: count for feature, count in carrier_features(row, config).items() if feature in dominant})
    queues = {stratum: deque(sorted(members, key=lambda row: order_key(row["candidate_id"])))
              for stratum, members in groups.items()}
    accepted = set()
    by_stratum = Counter()
    constrained = set()

    def take(stratum):
        queue = queues.get(stratum, ())
        while queue:
            row = queue.popleft()
            key = row["candidate_id"]
            features = {feature: count for feature, count in carrier_features(row, config).items() if feature in dominant}
            if any(used[feature] + count > CARRIER_CAP for feature, count in features.items()):
                constrained.add(key)
                continue
            accepted.add(key)
            by_stratum[stratum] += 1
            used.update(features)
            return True
        return False

    # Fill original proportional quotas in round-robin order. Redistribute
    # shortfalls deterministically to the most underrepresented viable strata.
    strata_order = sorted(quotas)
    while True:
        progressed = [take(stratum) for stratum in strata_order if by_stratum[stratum] < quotas[stratum]]
        if not any(progressed):
            break
    while len(accepted) < TARGET:
        viable = [stratum for stratum in strata_order if queues.get(stratum)]
        if not viable:
            break
        stratum = min(viable, key=lambda key: ((by_stratum[key] + 1) / source_counts[key], key))
        take(stratum)
    cohorts = Counter(cohort[key] for key in accepted)
    domain_counts = Counter()
    for key in accepted:
        domain_counts[strata[key][1]] += 1
    return accepted, constrained, {
        "cohorts": dict(cohorts), "domain_counts": dict(domain_counts),
        "represented_strata": len(by_stratum), "original_strata": len(quotas),
        "eligible_before_carrier_caps": sum(len(members) for members in groups.values()),
        "carrier_sensitive_features": len(dominant), "largest_tracked_carrier_count_including_supplement": max(used.values(), default=0),
        "carrier_absolute_cap": CARRIER_CAP, "carrier_cap_fraction_of_target": CARRIER_CAP / TARGET,
    }


def prepare(root, out, commit):
    rows = base.verify_inputs(root)
    config = quality.load_json(base.TEXT_CONFIG)
    addon, _, _ = supplement.approved_subset(root / "supplement" / "inputs")
    all_ids = {row["candidate_id"] for row in rows}
    previous = root / "v5-quarantine" / "exclusions.local.jsonl"
    if quality.sha256_file(previous) != QUARANTINE_SHA:
        raise ValueError("Blind review quarantine digest mismatch")
    blind = {row["candidate_id"] for row in quality.load_jsonl(previous) if row["reason"].startswith("blind_review_")}
    if len(blind) != 15 or not blind <= all_ids:
        raise ValueError("Blind-review membership mismatch")
    diagnostic, diagnostic_digests = diagnostic_exclusions(root, all_ids)
    exact = complete_collisions(root, config)
    carrier_patterns = [re.compile(pattern, re.I) for pattern in config["carrier_detection"]["prohibited_patterns"]]
    hygiene = {row["candidate_id"] for row in rows if quality.metadata_leakage(row["target_text"])
               or any(char.isdigit() for char in row["target_text"])
               or any(pattern.search(quality.number_masked_form(row["target_text"])) for pattern in carrier_patterns)}
    rejected = blind | diagnostic | exact | hygiene
    accepted, constrained, diversity = balance(rows, addon, rejected, config)
    report = {
        "selector_revision": commit, "seed_namespace": SEED, "target_rows": TARGET, "viable_selected_rows": len(accepted),
        "source_sha256": base.INPUT_HASHES[base.TEXT], "original_review_sha256": base.INPUT_HASHES[base.REVIEW],
        "blind_review_exclusion_sha256": QUARANTINE_SHA, "diagnostic_sha256": diagnostic_digests,
        "exclusion_counts": {"blind_review": len(blind), "diagnostic_conflict_endpoints": len(diagnostic),
                             "all_exact_collision_members": len(exact), "digits_metadata_prohibited_carrier": len(hygiene),
                             "combined_pre_exclusions": len(rejected), "carrier_cap_blocks": len(constrained)},
        "diversity": diversity,
    }
    quality.atomic_write_json(out / "selection.aggregate.json", report)
    if len(accepted) != TARGET:
        raise ValueError("Target not feasible under the deterministic quota and carrier constraints")
    if blind & accepted or len(accepted) % base.BATCH:
        raise ValueError("Selected corpus violates the quarantine or batch boundary")
    inputs = root / "inputs"
    for filename, output in (
        (base.TEXT, "selected-training.local.jsonl"),
        (base.REVIEW, "original-reviews-subset.local.jsonl"),
    ):
        original = (inputs / filename).read_bytes().splitlines(keepends=True)
        kept = [line for line in original if json.loads(line)["candidate_id"] in accepted]
        if len(kept) != TARGET:
            raise ValueError("Text or original review selection count mismatch")
        path = out / output
        path.write_bytes(b"".join(kept))
        path.chmod(0o600)
        report[f"{output}_sha256"] = quality.sha256_file(path)
    private_membership = [
        {"candidate_id": row["candidate_id"],
         "disposition": ("SELECTED" if row["candidate_id"] in accepted else "EXCLUDED"),
         "reasons": [reason for reason, keys in (
             ("blind_review", blind), ("diagnostic_conflict", diagnostic), ("exact_collision", exact),
             ("digits_metadata_prohibited_carrier", hygiene), ("carrier_budget", constrained)
         ) if row["candidate_id"] in keys]}
        for row in rows
    ]
    membership_path = out / "membership.local.jsonl"
    quality.atomic_write_jsonl(membership_path, private_membership)
    report["membership_sha256"] = quality.sha256_file(membership_path)
    quality.atomic_write_json(out / "selection.aggregate.json", report)


def validate(root, out, scope, diagnostic, commit):
    data = root / "inputs"
    selection = quality.load_json(out / "selection.aggregate.json")
    training = out / "selected-training.local.jsonl"
    original_reviews = out / "original-reviews-subset.local.jsonl"
    for path in (training, original_reviews):
        if quality.sha256_file(path) != selection[f"{path.name}_sha256"]:
            raise ValueError("Subset provenance mismatch")
    target = out / ("prefix" if diagnostic else "official") / scope
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    config = quality.load_json(base.TEXT_CONFIG)
    with base.locked(target), tempfile.TemporaryDirectory(dir=target) as name:
        work = Path(name)
        extra_reviews = []
        if scope == "joint":
            addon, extra_reviews, _ = supplement.approved_subset(root / "supplement" / "inputs")
            projected = work / "supplement.local.jsonl"
            quality.atomic_write_jsonl(projected, addon)
            joined = work / "training.local.jsonl"
            joined.write_bytes(training.read_bytes() + projected.read_bytes())
            training = joined

        combined = work / "reviews.local.jsonl"
        with combined.open("wb") as stream:
            for content in (original_reviews.read_bytes(), *extra_reviews, (data / base.HOLDOUT_REVIEW).read_bytes()):
                stream.write(content if content.endswith(b"\n") else content + b"\n")

        def run():
            return quality.validate_corpus(
                corpus_id=f"wo0055-32000-{scope}-{'prefix-diagnostic' if diagnostic else 'official'}",
                config=config, config_sha256=quality.canonical_json_sha256(config),
                retired_registry=quality.load_json(base.TEXT_CONFIG.with_name("retired_corpora.json")),
                partitions={"selected_training": training, "synthetic_holdout": data / base.HOLDOUT},
                linguistic_review_path=combined, protected_index_paths=[data / member for member in base.INDEXES],
                repository_revision=commit,
            )

        if diagnostic:
            assert min(config["similarity"]["token_jaccard_review_threshold"],
                       config["similarity"]["character_jaccard_review_threshold"]) >= 0.72
            with patch.object(quality, "candidate_pairs_from_shingles", prefix_pairs):
                report, evidence = run()
        else:
            report, evidence = run()
        quality.assert_privacy_safe_report(report)
        quality.atomic_write_json(target / "validation.json", report)
        quality.atomic_write_jsonl(target / "review-items.local.jsonl", evidence)
        status = report["final_text_status"]
        print(f"WO0055 subset {scope} {'diagnostic' if diagnostic else 'official'} {status}", flush=True)
        return status == "TEXT_ACCEPTED" and all(status == "PASSED" for status in report["checks"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "prefix", "official"))
    parser.add_argument("--scope", choices=("base", "joint"))
    parser.add_argument("--root", type=Path, default=os.getenv("REFRESH_ROOT"))
    args = parser.parse_args()
    if args.root is None or not args.root.is_absolute():
        parser.error("set REFRESH_ROOT or --root")
    if args.stage != "prepare" and not args.scope:
        parser.error("--scope is required for validation")
    os.umask(0o077)
    commit = base.git("rev-parse", "HEAD")
    if base.git("status", "--porcelain", "-uno"):
        raise ValueError("Commit tracked changes before execution")
    out = args.root / "v5-32000"
    out.mkdir(mode=0o700, exist_ok=True)
    base.private_path(out, 0o700)
    if args.stage == "prepare":
        with base.locked(out):
            prepare(args.root, out, commit)
    elif not validate(args.root, out, args.scope, args.stage == "prefix", commit):
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"WO0055 subset blocked ({type(exc).__name__})", file=sys.stderr)
        sys.exit(1)
