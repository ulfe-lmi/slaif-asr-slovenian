"""WO0060 pilot text intake and separate, explicitly authorized CPU validation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from unittest.mock import patch

from slaif_asr import data_quality as dq
from slaif_asr.config import REPO_ROOT

WO59 = "dd3d4d9229958ecf309e33d1544a87c064bde467"
WO59_RECOVERY = "e00632fcadbb41d54f54d251a63fdd1ce9989356"
WO59_FAILED_RECEIPTS = (
    "886bd27a2723aaded9a63687a1e2b4e30fd5088461f520f47b1e46ad24601d93",
    "fcc974b52f72cfd8c05130c59beb57e82cdaa6c7227bfcd3c7412030b7eaa73e",
)
PLAN_SHA = "c06f4b2377d26514aa4116305299a6b5135948c898b3e16f5464412664ced88f"
PIN = "9078f8bef2fb83417b423a15b2af21a045a06a00"
JOINT_SHA = "7543dc60613a89b4dbc2bba2cf3ef4d95753cd00db7b93704888d8565ebb48c6"
RESERVE_FREEZE = "d50bca74313c9d0b10607fb3a74d97ac2c02c18a260a4174611afd917b3c4a3f"
BASELINE_SHA = "6ab9c06ff720309b92370c4785be8e34a9ec176920c8f0b73ee2abac7379661c"
BASELINE_REVIEW_SHA = "65ac790f62c47003bddda34bffd3eaf1efeee1c0151e34d224647ee31e0b19da"
RESERVE_REPORT_SHA = "83389923b346cfccf3bbfce31be8dea1616d45fb47e377b48befa4a44d8697b0"
RESERVE_RECEIPT_SHA = "6d305851badf5ea56584b0e86edabfa6b4d4fcbef5d69741c4f96f362c4f731a"
RESERVE_PINS = {
    "reviewed-originals.local.jsonl": "fdcdf55bb24fb4dc3f3307878703508f3df3602e8262dafbfd25bc881550c049",
    "reviewed-decisions.local.jsonl": "1977a38fa1bb0ff5f0799779814ebbd603ecf8c76f76c65d500ef29923a53858",
}
FROZEN_PINS = {
    "reviewed-originals.local.jsonl": "acd95ad7af1d181aee6f324b0acaf1461b80a3f4702a594cf4a16c93fb6da8a6",
    "reviewed-decisions.local.jsonl": "e4168782e8810428fc1ad802b41c1fa9501705882ca3dfeb35b962b765621fbe",
}
DOMAIN = dict(zip((f"D{i:02}" for i in range(1, 7)), (
    "travel and lodging", "sports commentary and results", "workplace meetings and projects",
    "market prices and orders", "radio interviews and local events", "family plans and everyday coordination",
), strict=True))
PHENOMENA = dict(zip((f"P{i:02}" for i in range(1, 9)), (
    (2, 5, "contextual spoken reply"), (6, 16, "self-repair or change of mind"),
    (6, 16, "clear dual verb agreement"), (6, 16, "contiguous idiomatic weak clitics"),
    (6, 17, "negative transitive with genitive direct object"), (6, 18, "spelled quantities or time"),
    (8, 18, "conditional with bi"), (18, 30, "flowing multi-clause interview or narrative"),
), strict=True))


def pinned_helpers():
    path = "scripts/review_mistral_growth.py"
    source = subprocess.check_output(["git", "show", f"{PIN}:{path}"], cwd=REPO_ROOT)
    helpers = {"__name__": "pinned_wo58"}
    exec(compile(source, path, "exec"), helpers, helpers)
    helpers["CATEGORIES"] = {**helpers["CATEGORIES"], "phenomenon": "REJECT_DOMAIN"}
    return argparse.Namespace(**helpers)


def prior_bank(h, wo58):
    prior, holdout, training, reviews, holdout_reviews, indexes = h.verify_prior(wo58)
    frozen = wo58 / "frozen"
    artifacts = {}
    for name, expected in FROZEN_PINS.items():
        path = frozen / name
        h.private(path, 0o600)
        raw = path.read_bytes()
        if h.digest_line(raw) != expected:
            raise ValueError("WO0058 frozen artifact mismatch")
        artifacts[name] = raw
    originals, review = artifacts.values()
    addon = h.checked_review_rows(originals, review)
    training = h.joins(training, h.project(addon))
    if addon.keys() & (prior.keys() | holdout.keys()) or h.digest_line(training) != JOINT_SHA:
        raise ValueError("WO0058 joint membership mismatch")
    return prior | addon, holdout, training, h.joins(reviews, review), holdout_reviews, indexes


def approved_baseline(h, wo58, reserve):
    prior, holdout, training, reviews, holdout_reviews, indexes = prior_bank(h, wo58)
    h.private(reserve, 0o700)
    h.private(reserve / "frozen", 0o700)

    def checked(path, expected):
        h.private(path, 0o600)
        raw = path.read_bytes()
        if h.digest_line(raw) != expected:
            raise ValueError(f"WO0062 artifact mismatch: {path.name}")
        return raw

    receipt = json.loads(checked(reserve / "frozen/readiness.aggregate.json", RESERVE_RECEIPT_SHA))
    report = json.loads(checked(reserve / "joint-validation.json", RESERVE_REPORT_SHA))
    originals, sidecar = (checked(reserve / "frozen" / name, sha) for name, sha in RESERVE_PINS.items())
    added, decisions = h.read_rows(originals), h.read_rows(sidecar)
    training = h.joins(training, h.project(added))
    reviews = h.joins(reviews, sidecar)
    if (len(added) != 1667 or len(prior) != 36888 or len(holdout) != 96
            or added.keys() & (prior.keys() | holdout.keys()) or added.keys() != decisions.keys()
            or any(decisions[key][0]["outcome"] != "ACCEPT" or decisions[key][0]["reviewer_type"] != "AI"
                   or decisions[key][0]["original_row_sha256"] != h.digest_line(line)
                   for key, (_, line) in added.items())
            or receipt["freeze_sha256"] != RESERVE_FREEZE or receipt["prior_sha256"] != JOINT_SHA
            or h.digest_line(training) != BASELINE_SHA or h.digest_line(reviews) != BASELINE_REVIEW_SHA
            or report["final_text_status"] != "TEXT_ACCEPTED"
            or report["row_counts"] != {h.ROLE: 38555, "synthetic_holdout": 96}
            or report["input_partition_byte_hashes"] != {
                h.ROLE: BASELINE_SHA, "synthetic_holdout": h.PINS["holdout.local.jsonl"]}
            or report["linguistic_review"]["outcome_counts"] != {"ACCEPT": 38651}
            or report["configuration_sha256"] != dq.canonical_json_sha256(dq.load_json(h.POLICY))
            or report["protected_indexes"] != [index.public_identity() for index in indexes]
            or any(value != "PASSED" for value in report["checks"].values())):
        raise ValueError("WO0062 approved baseline or review reconciliation mismatch")
    return prior | added, holdout, training, reviews, holdout_reviews, indexes


def cell(row):
    generation = row["generation"]
    return generation["phenomenon"], generation["domain_code"]


WO59_AMENDMENT_REV = "7cf5bf4532bc2b957d7663e8c22f6d0c328ea0b0"
WO59_AMENDMENT_SHA = "08959e8fd71596c4ef821786489080c870b4768cf6da925063dc1c4f0d452883"
PREFIX_CALLS = 12
AMENDED_PROMPT = "wo0059-sl-diversity-prompt-v2"


def amended_calls(h, root, matrix, summary, plan_sha):
    path = root / "amendment.local.json"
    h.private(path, 0o600)
    raw = path.read_bytes()
    amend_sha = h.digest_line(raw)
    amendment = json.loads(raw)
    revision = amendment["code_revision"]
    prefix, suffix = matrix[:PREFIX_CALLS], matrix[PREFIX_CALLS:]
    changed = amendment["matrix"]
    if (amend_sha != WO59_AMENDMENT_SHA or summary["amendment_sha256"] != amend_sha or summary["excluded_prefix_calls"] != PREFIX_CALLS
            or summary["requested"] != 576 or summary["amended_requested"] != 432
            or amendment["original_plan_sha256"] != plan_sha
            or amendment["excluded_prefix_calls"] != PREFIX_CALLS or amendment["remaining_call_limit"] != 36
            or amendment["prompt_revision"] != AMENDED_PROMPT or len(changed) != 36
            or revision != WO59_AMENDMENT_REV
            or any(
                new.get("prompt_revision") != AMENDED_PROMPT
                or {field: value for field, value in new.items() if field not in {"prompt", "prompt_revision"}}
                != {field: value for field, value in old.items() if field != "prompt"}
                or not new["prompt"].startswith(old["prompt"] + " ")
                for old, new in zip(suffix, changed, strict=True))):
        raise ValueError("WO0059 amendment or call boundary mismatch")
    receipts, hashes = {}, []
    for item in matrix:
        call_id = item["call_id"]
        if not re.fullmatch(r"diversity59-[0-9]+", call_id):
            raise ValueError("Invalid call identity")
        receipt = root / "calls" / f"{call_id}.json"
        h.private(receipt, 0o600)
        receipt_raw = receipt.read_bytes()
        hashes.append(h.digest_line(receipt_raw))
        receipts[call_id] = json.loads(receipt_raw)
    if hashes[:2] != list(WO59_FAILED_RECEIPTS):
        raise ValueError("WO0059 recovery receipt mismatch")
    excluded = [{"call_id": item["call_id"], "status": receipts[item["call_id"]]["status"], "sha256": sha}
                for item, sha in zip(prefix, hashes[:PREFIX_CALLS], strict=True)]
    suffix_receipts = {item["call_id"]: receipts[item["call_id"]] for item in suffix}
    if (excluded != amendment["prefix_receipts"]
            or Counter(item["status"] for item in excluded) != {"complete": 8, "incomplete": 2, "http_502": 2}
            or h.digest_line(json.dumps(hashes).encode()) != summary["ordered_call_receipts_sha256"]
            or Counter(record["status"] for record in receipts.values()) != summary["call_status"]
            or any(key != record["call_id"] for key, record in receipts.items())
            or any(record["status"] not in {"complete", "incomplete"} or record["prompt_revision"] != AMENDED_PROMPT
                   for record in suffix_receipts.values())):
        raise ValueError("WO0059 amendment receipt chain mismatch")
    return {item["call_id"]: item for item in changed}, suffix_receipts, amend_sha, revision


def load_pilot(h, snapshot, plan, source_sha, plan_sha):
    h.private(snapshot, 0o500)
    receipt_path = snapshot / "snapshot.json"
    aggregate_path = snapshot / "generation.aggregate.json"
    candidate_path = snapshot / "candidates.local.jsonl"
    for path in (receipt_path, aggregate_path, candidate_path):
        h.private(path, 0o400)
    h.private(plan, 0o600)
    receipt, agg, raw, plan_raw = (path.read_bytes() for path in
                                   (receipt_path, aggregate_path, candidate_path, plan))
    metadata, summary, planned = map(json.loads, (receipt, agg, plan_raw))
    if (snapshot.name != "pilot-snapshot" or plan_sha != PLAN_SHA
            or planned["code_revision"] != WO59 or planned["lines_per_call"] != 12
            or h.digest_line(raw) != source_sha or metadata[candidate_path.name] != source_sha
            or summary["manifest_sha256"] != source_sha or h.digest_line(plan_raw) != plan_sha
            or metadata["plan_sha256"] != plan_sha or metadata[aggregate_path.name] != h.digest_line(agg)
            or (raw and not raw.endswith(b"\n"))):
        raise ValueError("WO0059 pilot snapshot or plan digest mismatch")
    matrix = planned["matrix"]
    calls = {item["call_id"]: item for item in matrix}
    if (len(matrix) != 48 or len(calls) != 48 or
            Counter((item["phenomenon"], item["domain_code"]) for item in matrix) !=
            Counter({(p, d): 1 for p in PHENOMENA for d in DOMAIN})):
        raise ValueError("Expected one planned call per phenomenon and domain")
    permitted, call_receipts, amend_sha, revision = amended_calls(h, snapshot.parent, matrix, summary, plan_sha)
    rows = h.read_rows(raw)
    if (summary["retained"] != len(rows) or len(rows) > 432
            or any(row.get("source_family_id") not in permitted for row, _ in rows.values())):
        raise ValueError("Unexpected pilot membership outside calls 13–48")
    by_call = Counter(row["source_family_id"] for row, _ in rows.values())
    if any(n > 12 for n in by_call.values()):
        raise ValueError("Pilot call exceeds 12 lines")
    line_maps = {key: dict(record.get("lines", [])) for key, record in call_receipts.items()}
    for key, (row, _) in rows.items():
        call_id = row["source_family_id"]
        generation = row["generation"]
        call_record = call_receipts[call_id]
        if (not re.fullmatch(re.escape(call_id) + r"-(?:0[1-9]|[1-9][0-9]+)", key)
                or row["target_text"] != line_maps[call_id].get(int(key.rsplit("-", 1)[1]))
                or generation["prompt_revision"] != AMENDED_PROMPT
                or any(generation[field] != call_record[field] for field in ("request_sha256", "output_sha256"))):
            raise ValueError("Candidate disagrees with amended generation receipt")
    binding = {"amendment_sha256": amend_sha, "amendment_revision": revision,
               "excluded_prefix_calls": PREFIX_CALLS, "receipt_sha256": h.digest_line(receipt),
               "ordered_call_receipts_sha256": summary["ordered_call_receipts_sha256"],
               "recovery_revision": WO59_RECOVERY}
    return raw, rows, permitted, AMENDED_PROMPT, binding


def provenance(row, calls, prompt):
    gen = row.get("generation", {})
    call = calls.get(row.get("source_family_id"))
    if call is None:
        return False
    return (row.get("partition_role") == "synthetic_candidate"
            and re.fullmatch(re.escape(call["call_id"]) + r"-(?:0[1-9]|[1-9][0-9]+)", row["candidate_id"])
            and row.get("source_id") == row["candidate_id"]
            and row.get("utterance_family_id") == row["candidate_id"]
            and row.get("domain") == call["domain"]
            and gen.get("register") == call["register"]
            and row.get("template_family_id") is None
            and row.get("spoken_text") == row.get("target_text")
            and gen.get("model") == "Mistral 5 Nano" and gen.get("revision") is None
            and gen.get("prompt_revision") == prompt and gen.get("labels_provisional") is True
            and all(gen.get(field) == call[field] for field in ("seed", "phenomenon", "domain_code"))
            and all(re.fullmatch(r"[a-f0-9]{64}", str(gen.get(field)))
                    for field in ("request_sha256", "output_sha256")))


def prune_carriers(h, rows, kept, config):
    # The pinned algorithm balances by provisional label. Use phenomenon as the
    # balance axis without changing the saved rows or their fingerprints.
    views = {key: ({**rows[key][0], "generation": {
        **rows[key][0]["generation"], "register": cell(rows[key][0])[0]}}, rows[key][1]) for key in kept}
    return h.prune_pilot_carriers(views, kept, config)


def relevant_prefix_pairs(items, candidates):
    """The WO0058 common prefix order, retaining pairs involving new rows."""
    counts = Counter(token for shingles in items.values() for token in shingles)
    postings = defaultdict(list)

    def prefix(key):
        shingles = items[key]
        return sorted(shingles, key=lambda token: (counts[token], token))[:len(shingles) - 7 * len(shingles) // 10 + 1]

    for key in candidates:
        for token in prefix(key):
            postings[token].append(key)
    pairs = set()
    for key, shingles in items.items():
        size = len(shingles)
        for token in prefix(key):
            for other in postings[token]:
                other_size = len(items[other])
                if key != other and 100 * min(size, other_size) >= 72 * max(size, other_size):
                    pairs.add(tuple(sorted((key, other))))
    return pairs


def screen_rows(h, rows, calls, prompt, prior, holdout, indexes, config, *, reserve=False):
    baseline = prior | holdout
    families = {family for row, _ in baseline.values() for family in h.family_keys(row)}
    candidates, rejected = {}, {}
    prohibited = [re.compile(pattern, re.I) for pattern in config["carrier_detection"]["prohibited_patterns"]]
    for key, (row, _) in rows.items():
        if key in baseline or (not reserve and not provenance(row, calls, prompt)):
            rejected[key] = "provenance_or_id"
            continue
        if any(family in families for family in h.family_keys(row)):
            rejected[key] = "baseline_family"
            continue
        try:
            candidate = h.record(row, config)
        except (ValueError, KeyError, TypeError):
            rejected[key] = "schema"
            continue
        text = row["target_text"]
        surface = dq.surface_form(text)
        if (dq.metadata_leakage(text) or h.BOILERPLATE.search(surface) or re.search(r"[<>\x00-\x1f]|\d", text)
                or any(pattern.search(dq.number_masked_form(text)) for pattern in prohibited)):
            rejected[key] = "metadata_or_boilerplate"
            continue
        lo, hi = (2, 40) if reserve else PHENOMENA[cell(row)[0]][:2]
        if not lo <= len(surface.split()) <= hi:
            rejected[key] = "phenomenon_word_range"
            continue
        candidates[key] = candidate
    hold = [h.record(row, config, "synthetic_holdout") for row, _ in holdout.values()]
    base = [h.record(row, config) for row, _ in prior.values()]
    subset = {h.ROLE: list(candidates.values()), "synthetic_holdout": hold}
    combined = {**subset, h.ROLE: base + subset[h.ROLE]}
    fps = [dq.compute_fingerprints(partitions, config)[0] for partitions in (combined, subset)]
    for issue in dq.validate_protected_indexes(subset, indexes, config)[0]:
        if issue.candidate_id in candidates:
            rejected[issue.candidate_id] = "protected_overlap"
    thresholds = config["similarity"]
    if min(thresholds.values()) < .72:
        raise ValueError("Unexpected Jaccard threshold")
    with patch.object(dq, "candidate_pairs_from_shingles",
                      lambda items: relevant_prefix_pairs(items, candidates)):
        _, fuzzy, _ = dq.fuzzy_similarity_issues(combined, fps[0], config, {})
    neighbors = defaultdict(set)
    for pair in fuzzy:
        left, right = pair["left_candidate_id"], pair["right_candidate_id"]
        neighbors[left].add(right)
        neighbors[right].add(left)
    occupied = {(view, field, value) for view, fingerprints in enumerate(fps)
                for key in baseline.keys() & fingerprints.keys() for field, value in vars(fingerprints[key]).items()}
    kept = []
    taken = set(baseline)
    old_carriers = Counter(feature for row, _ in prior.values() for feature in h.carrier_features(row, config))
    added_carriers = Counter()
    budget = int(len(prior) * .048)
    for key in sorted(candidates, key=lambda key: dq.sha256_text(f"wo60:{key}")):
        if key in rejected:
            continue
        signatures = {(view, field, value) for view, fingerprints in enumerate(fps)
                      for field, value in vars(fingerprints[key]).items()}
        features = Counter(h.carrier_features(rows[key][0], config))
        if signatures & occupied or neighbors[key] & taken:
            rejected[key] = "exact_or_fuzzy"
        elif any(old_carriers[f] + added_carriers[f] + n > budget for f, n in features.items()):
            rejected[key] = "joint_carrier_budget"
        else:
            kept.append(key)
            taken.add(key)
            occupied.update(signatures)
            added_carriers.update(features)
    removed = h.prune_pilot_carriers(rows, kept, config) if reserve else prune_carriers(h, rows, kept, config)
    for key in removed:
        rejected[key] = "pilot_carrier_concentration"
    kept = [key for key in kept if key not in rejected]
    if kept:
        subset[h.ROLE] = [candidates[key] for key in kept]
        fingerprints, carriers, _ = dq.compute_fingerprints(subset, config)
        issues = (carriers + dq.validate_exact_groups(subset, fingerprints, {}, config)
                  + dq.validate_template_families(subset, fingerprints, {}, config)[0]
                  + dq.validate_cross_partition(subset, fingerprints))
        if issues:
            raise ValueError("Residual pilot structural issues: " +
                             str(dict(Counter(issue.code for issue in issues))))
    return kept, rejected


def issue(h, root, args):
    raw, rows, calls, prompt, binding = load_pilot(
        h, args.snapshot, args.plan, args.source_sha, args.plan_sha)
    prior, holdout, _, _, _, indexes = approved_baseline(h, args.wo58, args.wo62)
    kept, excluded = screen_rows(h, rows, calls, prompt, prior, holdout, indexes, dq.load_json(h.POLICY))
    ordered = sorted(kept, key=lambda key: cell(rows[key][0]))
    with tempfile.TemporaryDirectory(dir=root) as temp:
        staging = Path(temp) / "pilot"
        staging.mkdir(mode=0o700)
        dq.atomic_write_text(staging / "originals.local.jsonl", raw.decode())
        dq.atomic_write_json(staging / "screen.local.json", {
            "eligible": ordered, "excluded": excluded, "source_sha256": args.source_sha,
            "plan_sha256": args.plan_sha, "prior_sha256": BASELINE_SHA,
            "prior_freeze_sha256": RESERVE_FREEZE, "handoff": binding,
        })
        summaries = []
        for offset in range(0, len(ordered), 150):
            packet = f"{offset // 150 + 1:04d}"
            keys = ordered[offset:offset + 150]
            entries = []
            lines = [*(f"{p} {info[2]}" for p, info in PHENOMENA.items()),
                     *(f"{d} {label}" for d, label in DOMAIN.items()), ""]
            for i, key in enumerate(keys, 1):
                row, line = rows[key]
                p, d = cell(row)
                lines.append(f"{i}. [{p}/{d}] {row['target_text']}")
                entries.append({"index": i, "candidate_id": key, "original_row_sha256": h.digest_line(line)})
            text = staging / f"packet-{packet}.txt"
            keyfile = staging / f"packet-{packet}.key.local.json"
            dq.atomic_write_text(text, "\n".join(lines) + "\n")
            dq.atomic_write_json(keyfile, {
                "packet_id": packet, "source_sha256": args.source_sha, "plan_sha256": args.plan_sha,
                "text_sha256": dq.sha256_file(text), "rows": entries,
                "prior_sha256": BASELINE_SHA, "prior_freeze_sha256": RESERVE_FREEZE,
                "handoff": binding,
            })
            summaries.append({"packet": packet, "key_prefix": dq.sha256_file(keyfile)[:12], "rows": len(keys)})
        os.rename(staging, root / "pilot")
    print(json.dumps({"drafts": len(rows), "eligible": len(kept),
                      "exclusions": Counter(excluded.values()), "packets": summaries}))


def pilot_inputs(h, pilot):
    state = dq.load_json(pilot / "screen.local.json")
    raw = (pilot / "originals.local.jsonl").read_bytes()
    if h.digest_line(raw) != state["source_sha256"]:
        raise ValueError("Original pilot digest mismatch")
    return state, h.read_rows(raw)


def ledger(pilot):
    result = {}
    for path in sorted(pilot.glob("decision-*.local.json")):
        for entry in dq.load_json(path)["decisions"]:
            key = entry["candidate_id"]
            if key in result and result[key]["outcome"] != "DEFER":
                raise ValueError("Duplicate final decision")
            result[key] = entry
    return result


def review(h, pilot, args, *, work_order="0060"):
    state, rows = pilot_inputs(h, pilot)
    existing = ledger(pilot)
    if not re.fullmatch(r"\d{4}", args.packet) or not re.fullmatch(r"[a-f0-9]{12,64}", args.key_sha):
        raise ValueError("Invalid packet identifier or digest")
    if not args.reviewer.strip():
        raise ValueError("Reviewer attribution is required")
    date.fromisoformat(args.date)
    keyfile = pilot / f"packet-{args.packet}.key.local.json"
    digest = dq.sha256_file(keyfile)
    packet = dq.load_json(keyfile)
    if ([keyfile] != [p for p in pilot.glob("packet-*.key.local.json") if dq.sha256_file(p).startswith(args.key_sha)]
            or packet["source_sha256"] != state["source_sha256"] or packet["plan_sha256"] != state["plan_sha256"]
            or packet["prior_sha256"] != state["prior_sha256"]
            or packet["prior_freeze_sha256"] != state["prior_freeze_sha256"]
            or packet["handoff"] != state["handoff"]
            or dq.sha256_file(pilot / f"packet-{args.packet}.txt") != packet["text_sha256"]):
        raise ValueError("Packet bindings differ")
    indexed = {entry["index"]: entry for entry in packet["rows"]}
    pending = {i for i, e in indexed.items() if existing.get(e["candidate_id"], {}).get("outcome") in (None, "DEFER")}
    h.private(args.decisions, 0o600)
    message = args.decisions.read_bytes()
    graded = h.dispositions(message.decode(), pending)
    result = []
    for i, outcome in sorted(graded.items()):
        entry = indexed[i]
        key = entry["candidate_id"]
        if key not in state["eligible"] or entry["original_row_sha256"] != h.digest_line(rows[key][1]):
            raise ValueError("Packet item does not bind an eligible original")
        result.append({**entry, "outcome": outcome, "review_revision": f"wo{work_order}-packet-{args.packet}",
                       "reason_codes": [] if outcome == "ACCEPT" else [outcome],
                       "minimal_pair_approved": False, "reviewer_type": args.reviewer_type,
                       "reviewer_identity": args.reviewer, "decision_date": args.date})
    sequence = len(list(pilot.glob("decision-*.local.json"))) + 1
    dq.atomic_write_json(pilot / f"decision-{sequence:04}.local.json", {
        "packet_key_sha256": digest, "submitted_sha256": h.digest_line(message), "decisions": result,
    })
    print(json.dumps({"recorded": len(result), "counts": Counter(e["outcome"] for e in ledger(pilot).values())}))


def freeze(h, pilot):
    state, rows = pilot_inputs(h, pilot)
    reviews = ledger(pilot)
    if reviews.keys() != set(state["eligible"]) or any(e["outcome"] == "DEFER" for e in reviews.values()):
        raise ValueError("Every eligible original needs a finalized review")
    for key, entry in reviews.items():
        if entry["original_row_sha256"] != h.digest_line(rows[key][1]):
            raise ValueError("Review does not match the original")
    accepted = {key: rows[key] for key in rows if reviews.get(key, {}).get("outcome") == "ACCEPT"}
    review_bytes = b"".join((json.dumps(reviews[key], sort_keys=True) + "\n").encode() for key in accepted)
    receipt = {"source_sha256": state["source_sha256"], "plan_sha256": state["plan_sha256"],
               "prior_sha256": state["prior_sha256"], "prior_freeze_sha256": state["prior_freeze_sha256"],
               "handoff": state["handoff"],
               "accepted": len(accepted),
               "originals_sha256": h.digest_line(h.joins(*(line for _, line in accepted.values()))),
               "reviews_sha256": h.digest_line(review_bytes),
               "dispositions_sha256": dq.canonical_json_sha256(reviews)}
    print(json.dumps({**receipt, "freeze_sha256": dq.canonical_json_sha256(receipt)}))
    return accepted, review_bytes, receipt


def validate(h, pilot, args, accepted, new_reviews, *, work_order="0060"):
    prior, holdout, text, reviews, holdout_reviews, _ = approved_baseline(h, args.wo58, args.wo62)
    if not accepted or accepted.keys() & (prior.keys() | holdout.keys()):
        raise ValueError("Empty or overlapping pilot")
    joint = args.scope == "joint"
    source = args.wo58 / "prior"
    config = dq.load_json(h.POLICY)
    with tempfile.TemporaryDirectory(dir=pilot) as temp:
        train, review_path = Path(temp) / "training.jsonl", Path(temp) / "reviews.jsonl"
        train.write_bytes(h.joins(text if joint else b"", h.project(accepted)))
        review_path.write_bytes(h.joins(reviews if joint else holdout_reviews, new_reviews))
        report, issues = dq.validate_corpus(
            corpus_id=f"wo{work_order}-{args.scope}", config=config, config_sha256=dq.canonical_json_sha256(config),
            retired_registry=dq.load_json(h.POLICY.with_name("retired_corpora.json")),
            partitions={h.ROLE: train, "synthetic_holdout": source / "holdout.local.jsonl"},
            linguistic_review_path=review_path, protected_index_paths=[source / name for name in h.INDEX_NAMES],
            repository_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        )
    dq.assert_privacy_safe_report(report)
    dq.atomic_write_json(pilot / f"{args.scope}-validation.json", report)
    dq.atomic_write_jsonl(pilot / f"{args.scope}-issues.local.jsonl", issues)
    expected = len(accepted) + (len(prior) if joint else 0)
    if (report["final_text_status"] != "TEXT_ACCEPTED"
            or report["row_counts"] != {h.ROLE: expected, "synthetic_holdout": 96}
            or report["linguistic_review"]["outcome_counts"] != {"ACCEPT": expected + 96}
            or any(value != "PASSED" for value in report["checks"].values())):
        raise ValueError("Canonical text validation failed; membership preserved")
    print(f"{args.scope}: TEXT_ACCEPTED, {expected} training rows and 96 holdout rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    intake = commands.add_parser("issue")
    for name in ("snapshot", "plan", "wo58", "wo62"):
        intake.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source-sha", "plan-sha"):
        intake.add_argument(f"--{name}", required=True)
    recording = commands.add_parser("record")
    for name in ("packet", "key-sha", "reviewer", "date"):
        recording.add_argument(f"--{name}", required=True)
    recording.add_argument("--reviewer-type", choices=("AI", "HUMAN"), required=True)
    recording.add_argument("--decisions", type=Path, required=True)
    commands.add_parser("readiness")
    validation = commands.add_parser("validate")
    validation.add_argument("--scope", choices=("new", "joint"), required=True)
    validation.add_argument("--wo58", type=Path, required=True)
    validation.add_argument("--wo62", type=Path, required=True)
    validation.add_argument("--approved-freeze-sha", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    h = pinned_helpers()
    h.private(args.root, 0o700)
    pilot = args.root / "pilot"
    with (args.root / ".review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if args.command in {"readiness", "validate"} else fcntl.LOCK_EX)
        if args.command == "issue":
            if pilot.exists():
                raise ValueError("Pilot already issued")
            issue(h, args.root, args)
        elif args.command == "record":
            review(h, pilot, args)
        else:
            accepted, reviews, receipt = freeze(h, pilot)
            if args.command == "validate":
                if args.approved_freeze_sha != dq.canonical_json_sha256(receipt):
                    raise ValueError("Validation authorization does not match the reviewed freeze")
                if receipt["prior_sha256"] != BASELINE_SHA or receipt["prior_freeze_sha256"] != RESERVE_FREEZE:
                    raise ValueError("Review does not bind the amended baseline")
                validate(h, pilot, args, accepted, reviews)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        # External parser exceptions can include a private input value.
        raise SystemExit(f"WO0060 blocked ({type(error).__name__}).") from None
