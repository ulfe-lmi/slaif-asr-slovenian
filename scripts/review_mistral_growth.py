"""WO0058 private text screening, packet decisions, and canonical validation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import fcntl
import hashlib
import heapq
from itertools import islice
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

from slaif_asr import data_quality as dq
from slaif_asr.config import REPO_ROOT
from slaif_asr.real_eval import NORMALIZER_VERSION

TARGET = 4096
PRIOR_ROWS = 32792
HOLDOUT_ROWS = 96
PILOT_PROMPT = "wo0057-sl-growth-prompt-v1"
SCALE_PROMPT = "wo0057-sl-growth-prompt-v2"
SCALE_REVISION = "1f2bd261bce7b585f30f6d44be1a4ddbc903c048"
SCALE_APPROVAL_SHA = "d9151aa5b586a4b5326aa68057db2d142a207c63c306169182917940ece96915"
SCALE_SUFFIX_SHA = "d0ef01cccd07b3450735bc132c509a8fa7e2d772c032035ad02de2b2e4c6ee8b"
POLICY = REPO_ROOT / "configs/data_quality/training_text_v1.json"
ROLE = "selected_training"
PINS = {
    "v5.local.jsonl": "27fe9c4171dc46049c99b25c2e1d4e0ac278c6decc20e37ac7467799eceff038",
    "v5-review.local.jsonl": "7087c1bd7f0e95acc564d2b385c6941aef8747c6e94960b81cc9fcf0053b7310",
    "supplement.local.jsonl": "5efea133753d60bd226e30c6e8500f0349153812a864df43369ed0f5704f4f10",
    "supplement-review.local.jsonl": "fd930f732cded20322a52f683ed134bdc86ffc7351410927515747eafaaeade9",
    "holdout.local.jsonl": "078fab68fe82914fb1dfb0755c3fcc3f1603dae2dc52adf9397c9d5080c08fc5",
    "holdout-review.local.jsonl": "f09fe275911134c9ce1bfd76358035d4ead2678cc85960a4335f85ad9681e471",
    "artur-j-public-gate-v1.index.json": "514aabe4a7b76aa93223a7543d59ad3758860fa2873e4f8122b35e1236a6eaad",
    "fleurs-sl-si-test-full-v2.index.json": "a5467700d3118c3082985b75b4219d722769b8f5714a8734488e8e806121786b",
    "prior-joint-validation.json": "043214a730c227abfd4d06c5b4c392c9d22065ab3b1c11451236e4d1aae8b1be",
}
INDEX_NAMES = tuple(name for name in PINS if name.endswith(".index.json"))
CATEGORIES = {
    "accept": "ACCEPT", "grammar": "REJECT_GRAMMAR", "semantics": "REJECT_SEMANTICS",
    "unnatural": "REJECT_UNNATURAL", "template": "REJECT_TEMPLATE",
    "metadata": "REJECT_METADATA_LEAK", "duplicate": "REJECT_DUPLICATE",
    "label": "REJECT_DOMAIN", "transcription": "REJECT_TRANSCRIPTION",
    "revise": "REVISE_AND_REREVIEW", "defer": "DEFER",
}
BOILERPLATE = re.compile(
    r"^(?:tukaj (?:je|so) (?:primer\w*|stavk\w*|poved\w*)|"
    r"spodaj (?:je|so) (?:primer\w*|stavk\w*|poved\w*)|"
    r"kot (?:jezikovni model|umetna inteligenca))\b"
)


def private(path, mode):
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o777 != mode:
        raise ValueError(f"Unexpected private permissions for {path.name}")


def digest_line(line):
    return hashlib.sha256(line).hexdigest()


def read_rows(raw):
    result = {}
    for line in raw.splitlines(keepends=True):
        row = json.loads(line)
        key = row["candidate_id"]
        if key in result:
            raise ValueError("Duplicate candidate ID")
        result[key] = (row, line)
    return result


def joins(*parts):
    return b"".join(part if not part or part.endswith(b"\n") else part + b"\n" for part in parts)


def stage_prior(root, source):
    files = root / "prior"
    files.mkdir(mode=0o700, exist_ok=True)
    private(files, 0o700)
    for name, sha in PINS.items():
        incoming = source / name
        private(incoming, 0o600)
        if dq.sha256_file(incoming) != sha:
            raise ValueError(f"Unexpected prior digest for {name}")
        target = files / name
        if not target.exists():
            dq.atomic_write_text(target, incoming.read_bytes().decode("utf-8"))
    verify_prior(root)


def verify_prior(root):
    files = root / "prior"
    private(files, 0o700)
    for name, expected in PINS.items():
        file = files / name
        private(file, 0o600)
        if dq.sha256_file(file) != expected:
            raise ValueError(f"Prior file mismatch: {name}")
    v5, addon, holdout = (read_rows((files / name).read_bytes()) for name in (
        "v5.local.jsonl", "supplement.local.jsonl", "holdout.local.jsonl"))
    if (len(v5), len(addon), len(holdout)) != (32000, 792, HOLDOUT_ROWS) or (
        len(v5.keys() | addon.keys() | holdout.keys()) != PRIOR_ROWS + HOLDOUT_ROWS
    ):
        raise ValueError("Wrong pinned prior or holdout membership")
    reviews = []
    for rows, name in ((v5, "v5-review.local.jsonl"), (addon, "supplement-review.local.jsonl"),
                       (holdout, "holdout-review.local.jsonl")):
        reviewed = read_rows((files / name).read_bytes())
        accepted = dq.load_linguistic_reviews(files / name)
        if not rows.keys() <= reviewed.keys() or (
            name != "supplement-review.local.jsonl" and rows.keys() != reviewed.keys()
        ) or any(accepted[key].outcome != "ACCEPT" for key in rows):
            raise ValueError("Prior review coverage mismatch")
        if name == "supplement-review.local.jsonl" and any(reviewed[key][0]["reviewer_type"] != "AI" for key in rows):
            raise ValueError("Prior AI attribution mismatch")
        reviews.append(joins(*(line for key, (_, line) in reviewed.items() if key in rows)))
    text = joins((files / "v5.local.jsonl").read_bytes(), (files / "supplement.local.jsonl").read_bytes())
    report = dq.load_json(files / "prior-joint-validation.json")
    indexes = [dq.load_protected_index(files / name) for name in INDEX_NAMES]
    if (report["final_text_status"] != "TEXT_ACCEPTED"
            or report["input_partition_byte_hashes"][ROLE] != digest_line(text)
            or report["input_partition_byte_hashes"]["synthetic_holdout"] != PINS["holdout.local.jsonl"]
            or sorted(report["protected_indexes"], key=lambda entry: entry["gate_id"]) !=
            sorted((index.public_identity() for index in indexes), key=lambda entry: entry["gate_id"])):
        raise ValueError("Prior certified joint text or index mismatch")
    for index in indexes:
        pinned = dq.load_json(REPO_ROOT / "docs/evaluation-gates" / f"{index.gate_id}.metadata.json")
        if (index.reference_manifest_sha256 != pinned["reference_manifest_sha256"]
                or index.reference_manifest_sha256 != index.metadata_reference_manifest_sha256
                or index.manifest_sha256 != index.metadata_manifest_sha256):
            raise ValueError("Protected gate reference identity mismatch")
    return v5 | addon, holdout, text, joins(*reviews), reviews[-1], indexes


def prefix_pairs(items):
    """Use the exact rarest-first prefilter used by PR #63."""
    counts = Counter(token for shingles in items.values() for token in shingles)
    postings = defaultdict(list)
    pairs = set()
    for candidate_id, shingles in items.items():
        size = len(shingles)
        prefix_size = size - 7 * size // 10 + 1
        for token in sorted(shingles, key=lambda token: (counts[token], token))[:prefix_size]:
            for other_id, other_size in postings[token]:
                if 100 * min(size, other_size) >= 72 * max(size, other_size):
                    pairs.add(tuple(sorted((candidate_id, other_id))))
            postings[token].append((candidate_id, size))
    return pairs


def record(row, config, role=ROLE):
    return dq.validate_text_record({**row, "partition_role": role}, expected_role=role, config=config)


def provenance_ok(row, expected_prompt):
    generation = row.get("generation", {})
    matched = re.fullmatch(r"(growth57-(57\d{4}))-\d{2}", row["candidate_id"])
    return (matched is not None and 570001 <= int(matched[2]) <= 571024
            and generation.get("seed") == int(matched[2])
            and row.get("source_family_id") == matched[1]
            and row.get("utterance_family_id") == row["candidate_id"]
            and row.get("partition_role") == "synthetic_candidate"
            and row.get("template_family_id") is None
            and row.get("spoken_text") == row.get("target_text")
            and generation.get("model") == "Mistral 5 Nano"
            and generation.get("prompt_revision") == expected_prompt
            and generation.get("revision") is None and generation.get("labels_provisional") is True
            and all(isinstance(generation.get(field), str) and generation[field]
                    for field in ("model", "prompt_revision", "register", "situation"))
            and all(re.fullmatch(r"[a-f0-9]{64}", str(generation.get(field)))
                    for field in ("request_sha256", "output_sha256")))


def family_keys(row):
    for name in ("source_id", "source_family_id", "utterance_family_id", "template_family_id"):
        if row.get(name):
            yield name, row[name]


def carrier_features(row, config):
    tokens = dq.entity_masked_form(row["target_text"], tuple(row["entities"])).split()
    bounds = config["carrier_detection"]
    for size in range(bounds["min_tokens"], bounds["max_tokens"] + 1):
        if len(tokens) >= size:
            prefix, suffix = tuple(tokens[:size]), tuple(tokens[-size:])
            yield "prefix", prefix
            yield "suffix", suffix
            if len(tokens) >= 2 * size:
                yield "frame", (prefix, suffix)
            for position in range(len(tokens) - size + 1):
                yield "internal", tuple(tokens[position:position + size])


def balance(keys, rows):
    groups = defaultdict(list)
    for key in keys:
        row = rows[key][0]
        groups[row["generation"]["register"], row["domain"]].append(key)
    queues = {cell: deque(sorted(members, key=lambda key: dq.sha256_text(f"wo58:{key}")))
              for cell, members in groups.items()}
    registers, domains = Counter(), Counter()
    while queues:
        cell = min(queues, key=lambda cell: (registers[cell[0]], domains[cell[1]], cell))
        yield queues[cell].popleft()
        registers[cell[0]] += 1
        domains[cell[1]] += 1
        if not queues[cell]:
            del queues[cell]


def packet_keys(root):
    return [dq.load_json(path) for path in sorted(root.glob("packet-*.key.local.json"))]


def decisions(root):
    result = {}
    for path in sorted(root.glob("decision-*.local.json")):
        for row in dq.load_json(path)["decisions"]:
            key = row["candidate_id"]
            if key in result:
                if result[key]["outcome"] != "DEFER":
                    raise ValueError("A final decision was unexpectedly overwritten")
            result[key] = row
    return result


def snapshot_rows(root, state):
    path = root / "snapshots" / f"{state['source_sha256']}.local.jsonl"
    if dq.sha256_file(path) != state["source_sha256"]:
        raise ValueError("Snapshot changed")
    return state, read_rows(path.read_bytes())


def current(root):
    return snapshot_rows(root, dq.load_json(root / "screen.local.json"))


def preserve_screen(root, state):
    directory = root / "screen-receipts"
    directory.mkdir(mode=0o700, exist_ok=True)
    receipt = directory / f"{state['source_sha256']}.json"
    if receipt.exists():
        if dq.load_json(receipt) != state:
            raise ValueError("A published checkpoint screen cannot be replaced")
    else:
        dq.atomic_write_json(receipt, state)


def screen(root, source, expected_sha, pilot, plan_path, plan_sha, *, amend_coverage=False):
    folder = source.parent
    if (source.name != "candidates.local.jsonl"
            or (folder.name != "pilot-snapshot" if pilot else not re.fullmatch(r"checkpoint-\d{4}", folder.name))):
        raise ValueError("Use a published immutable WO0057 snapshot")
    receipt_path = folder / "snapshot.json"
    receipt = dq.load_json(receipt_path)
    aggregate = folder / "generation.aggregate.json"
    raw = source.read_bytes()
    if (digest_line(raw) != expected_sha or not raw.endswith(b"\n")
            or receipt[source.name] != expected_sha or receipt["plan_sha256"] != plan_sha
            or receipt[aggregate.name] != dq.sha256_file(aggregate)):
        raise ValueError("Snapshot unstable or does not match the generator receipt")
    if dq.load_json(aggregate)["manifest_sha256"] != expected_sha:
        raise ValueError("Generator aggregate does not bind candidate bytes")
    rows = read_rows(raw)
    plan_bytes = plan_path.read_bytes()
    if digest_line(plan_bytes) != plan_sha:
        raise ValueError("Generator plan digest mismatch")
    plan = json.loads(plan_bytes)
    cells = {cell["call_id"]: cell for cell in plan["matrix"]}
    if len(cells) != 1024 or plan["prompt_revision"] != PILOT_PROMPT:
        raise ValueError("Unexpected WO0057 full matrix")
    if not pilot:
        approval_path = root / "scale-approval.local.json"
        private(approval_path, 0o600)
        if dq.sha256_file(approval_path) != SCALE_APPROVAL_SHA:
            raise ValueError("WO0057 scale approval digest mismatch")
        approval = dq.load_json(approval_path)
        if (approval["plan_sha256"] != plan_sha or approval["prompt_revision"] != SCALE_PROMPT
                or approval["suffix_sha256"] != SCALE_SUFFIX_SHA
                or approval["pilot_snapshot_sha256"] != dq.sha256_file(folder.parent / "pilot-snapshot/snapshot.json")):
            raise ValueError("Scale approval does not bind this plan and pilot")
    labels = {
        axis: {value: f"{prefix}{i:02d}" for i, value in enumerate(
            sorted({cell[axis] for cell in cells.values()}), 1)}
        for axis, prefix in (("domain", "D"), ("register", "R"))
    }
    if len(rows) > (320 if pilot else 10240):
        raise ValueError("Snapshot outside WO0057 bounds")
    initial = None
    if (root / "screen.local.json").exists():
        state, old = current(root)
        if state.get("coverage_amendment"):
            if expected_sha == state["source_sha256"] and not amend_coverage:
                return
            raise ValueError("The final checkpoint has already received its coverage amendment")
        preserve_screen(root, state)
        if amend_coverage:
            if folder.name != "checkpoint-1024" or expected_sha != state["source_sha256"]:
                raise ValueError("Coverage amendment requires the current screened final checkpoint")
            initial = state
        elif expected_sha == state["source_sha256"]:
            return
        previous = root / "snapshots" / f"{state['source_sha256']}.local.jsonl"
        if plan_sha != state["plan_sha256"] or not raw.startswith(previous.read_bytes()) or any(
            key not in rows or rows[key][1] != line for key, (_, line) in old.items()
        ):
            raise ValueError("An earlier original was altered or removed")
        pilot_ids = set(state["pilot_ids"])
    else:
        if amend_coverage:
            raise ValueError("Initial screen evidence is required")
        pilot_ids = set(rows) if pilot else set()
    issued = {entry["candidate_id"] for packet in packet_keys(root) for entry in packet["rows"]}
    prior, holdout, _, _, _, indexes = verify_prior(root)
    config = dq.load_json(POLICY)
    baseline = prior | holdout
    prior_families = {item for row, _ in baseline.values() for item in family_keys(row)}
    prior_records = [record(row, config) for row, _ in prior.values()]
    holdout_records = [record(row, config, "synthetic_holdout") for row, _ in holdout.values()]
    rejects = {}
    candidates = {}
    prohibited = [re.compile(pattern, re.I) for pattern in config["carrier_detection"]["prohibited_patterns"]]
    for key, (row, _) in rows.items():
        text = row["target_text"]
        cell = cells.get(row.get("source_family_id"), {})
        expected_prompt = PILOT_PROMPT if cell.get("pilot") else SCALE_PROMPT
        if (not provenance_ok(row, expected_prompt) or key in baseline or not cell
                or (pilot and cell.get("pilot") is not True)
                or row["domain"] != cell["domain"]
                or any(row["generation"][field] != cell[field] for field in ("seed", "register", "situation"))):
            rejects[key] = "provenance_or_id"
        elif (dq.metadata_leakage(text) or BOILERPLATE.search(dq.surface_form(text))
              or re.search(r"[<>\x00-\x1f]|\d", text)
              or any(pattern.search(dq.number_masked_form(text)) for pattern in prohibited)):
            rejects[key] = "metadata_or_boilerplate"
        elif any(item in prior_families for item in family_keys(row)):
            rejects[key] = "prior_or_holdout_family"
        else:
            try:
                candidates[key] = record(row, config)
            except ValueError:
                rejects[key] = "schema"
    combined = {ROLE: prior_records + list(candidates.values()), "synthetic_holdout": holdout_records}
    subset = {ROLE: list(candidates.values()), "synthetic_holdout": holdout_records}
    all_fps = [dq.compute_fingerprints(partitions, config)[0] for partitions in (combined, subset)]
    for issue in dq.validate_protected_indexes(subset, indexes, config)[0]:
        if issue.candidate_id in candidates:
            rejects[issue.candidate_id] = "protected_overlap"
    thresholds = config["similarity"]
    if min(thresholds["token_jaccard_review_threshold"], thresholds["character_jaccard_review_threshold"]) < .72:
        raise ValueError("Unexpected Jaccard threshold")
    with patch.object(dq, "candidate_pairs_from_shingles", prefix_pairs):
        _, fuzzy, _ = dq.fuzzy_similarity_issues(combined, all_fps[0], config, {})
    neighbors = defaultdict(set)
    for pair in fuzzy:
        left, right = pair["left_candidate_id"], pair["right_candidate_id"]
        if left in candidates:
            neighbors[left].add(right)
        if right in candidates:
            neighbors[right].add(left)
    occupied = set()
    taken = set(baseline)
    for view, fps in enumerate(all_fps):
        for key in baseline.keys() & fps.keys():
            occupied.update((view, field, value) for field, value in vars(fps[key]).items())
    baseline_carriers = Counter(feature for row, _ in prior.values() for feature in carrier_features(row, config))
    carriers = Counter()
    registers, short_questions, pilot_count = Counter(), 0, 0
    kept = []
    # Earlier packet membership has priority over all subsequent snapshots.
    ranked = list(balance(issued, rows))
    if initial is None:
        ranked.extend(balance(candidates.keys() - issued, rows))
    else:
        ledger = decisions(root)
        retained, gap, donors = coverage_rescreen_order(initial, rows, issued, ledger)
        ranked.extend(retained)
        ranked.extend(gap)
        ranked.extend(donors)
        for key in initial["excluded"].keys() - set(gap):
            rejects[key] = initial["excluded"][key]
    for key in ranked:
        if key in rejects:
            continue
        row = rows[key][0]
        signatures = {(view, field, value) for view, fps in enumerate(all_fps)
                      for field, value in vars(fps[key]).items()}
        register = row["generation"]["register"]
        short = is_short_question(row)
        features = Counter(carrier_features(row, config))
        if signatures & occupied or neighbors[key] & taken:
            rejects[key] = "exact_family_or_fuzzy_conflict"
        elif any(carriers[feat] + amount > int(TARGET * .048)
                 or carriers[feat] + baseline_carriers[feat] + amount > int((PRIOR_ROWS + TARGET) * .048)
                 for feat, amount in features.items()):
            rejects[key] = "carrier_budget"
        elif (registers[register] >= TARGET * .30 or (short and short_questions >= TARGET // 4)
              or (key in pilot_ids and pilot_count >= 320)):
            rejects[key] = "register_or_pilot_budget"
        else:
            kept.append(key)
            taken.add(key)
            occupied.update(signatures)
            carriers.update(features)
            registers[register] += 1
            short_questions += int(short)
            pilot_count += int(key in pilot_ids)
    if not issued <= set(kept):
        raise ValueError("Later snapshot conflicts with issued evidence; keep the prior review intact")
    destination = root / "snapshots"
    destination.mkdir(mode=0o700, exist_ok=True)
    if initial is None:
        dq.atomic_write_text(destination / f"{expected_sha}.local.jsonl", raw.decode("utf-8"))
    if pilot and kept:
        removed = prune_pilot_carriers(rows, kept, config)
        if removed & issued:
            raise ValueError("Pilot carrier repair would alter issued membership")
        for key in removed:
            rejects[key] = "pilot_carrier_concentration"
        kept = [key for key in kept if key not in removed]
        if kept:
            pilot_precheck(root, rows, kept, config)
        pilot_count = len(set(kept) & pilot_ids)
        registers = Counter(rows[key][0]["generation"]["register"] for key in kept)
        short_questions = sum(rows[key][0]["target_text"].endswith("?")
                              and len(dq.surface_form(rows[key][0]["target_text"]).split()) <= 11 for key in kept)
    state = {
        "source_sha256": expected_sha, "plan_sha256": plan_sha, "labels": labels,
        "snapshot_receipt_sha256": dq.sha256_file(receipt_path), "snapshot_name": folder.name,
        "pilot_ids": sorted(pilot_ids), "eligible": kept, "excluded": rejects,
    }
    aggregate = {
        "status": "REVIEW_PENDING", "source_sha256": expected_sha, "plan_sha256": plan_sha,
        "scale_revision": None if pilot else SCALE_REVISION,
        "scale_approval_sha256": None if pilot else SCALE_APPROVAL_SHA,
        "source_rows": len(rows), "eligible_rows": len(kept),
        "pilot_eligible": pilot_count, "domains": len({rows[key][0]["domain"] for key in kept}),
        "registers": dict(registers), "short_questions": short_questions,
        "exclusion_counts": dict(Counter(rejects.values())),
    }
    if initial is None:
        preserve_screen(root, state)
        dq.atomic_write_json(root / "screen.aggregate.json", aggregate)
    else:
        added = set(kept) - set(initial["eligible"])
        removed = set(initial["eligible"]) - set(kept)
        if not added:
            raise ValueError("No unrepresented cell can be recovered within existing screening limits")
        if not added <= set(gap) or not removed <= set(donors) or issued & (added | removed):
            raise ValueError("Coverage amendment attempted to alter protected membership")
        for key in removed:
            state["excluded"][key] = "short_question_coverage_reallocation"
        amendment = {
            "initial_screen_sha256": dq.sha256_file(root / "screen-receipts" / f"{expected_sha}.json"),
            "initial_aggregate_sha256": dq.sha256_file(root / "screen.aggregate.json"),
            "issued_ids_sha256": dq.canonical_json_sha256(sorted(issued)),
            "decision_ledger_sha256": dq.canonical_json_sha256(ledger),
            "added_count": len(added), "removed_count": len(removed),
            "recovered_cells": sorted({row_cell(rows[key][0]) for key in added}),
            "short_question_cap": TARGET // 4,
        }
        state["coverage_amendment"] = amendment
        aggregate["coverage_amendment"] = amendment
        aggregate["exclusion_counts"] = dict(Counter(state["excluded"].values()))
        dq.atomic_write_json(root / "checkpoint-1024-coverage-amendment.local.json", state)
        dq.atomic_write_json(root / "checkpoint-1024-coverage-amendment.aggregate.json", aggregate)
    dq.atomic_write_json(root / "screen.local.json", state)


def is_short_question(row):
    text = row["target_text"]
    return text.endswith("?") and len(dq.surface_form(text).split()) <= 11


def row_cell(row):
    return row["domain"], row["generation"]["register"]


def coverage_rescreen_order(initial, rows, issued, ledger):
    represented = {row_cell(rows[key][0]) for key in issued
                   if key not in ledger or ledger[key]["outcome"] in {"ACCEPT", "DEFER"}}
    original = [key for key in initial["eligible"] if key not in issued]
    # Keep every existing non-short row and existing viable rows in gaps.
    retained = [key for key in original if not is_short_question(rows[key][0])
                or row_cell(rows[key][0]) not in represented]
    donors = set(original) - set(retained)
    gap = {key for key, reason in initial["excluded"].items()
           if reason == "register_or_pilot_budget" and key not in issued
           and is_short_question(rows[key][0]) and row_cell(rows[key][0]) not in represented}
    return retained, list(cell_order(gap, rows, issued, ledger)), list(cell_order(donors, rows, issued, ledger))


def prune_pilot_carriers(rows, keys, config):
    """Drop concentrated features before issuing any pilot review packet."""
    active = set(keys)
    features = {key: Counter(carrier_features(rows[key][0], config)) for key in keys}
    counts = Counter()
    members = defaultdict(set)
    registers, domains = Counter(), Counter()
    for key in keys:
        row = rows[key][0]
        counts.update(features[key])
        for feature in features[key]:
            members[feature].add(key)
        registers[row["generation"]["register"]] += 1
        domains[row["domain"]] += 1
    settings = config["carrier_detection"]
    priority = sorted(counts, key=repr)
    while active:
        largest = max(priority, key=counts.__getitem__, default=None)
        if largest is None or counts[largest] < settings["min_count"] or (
            counts[largest] / len(active) <= settings["max_fraction"]
        ):
            break
        key = max(members[largest] & active, key=lambda member: (
            registers[rows[member][0]["generation"]["register"]],
            domains[rows[member][0]["domain"]],
            features[member][largest],
            dq.sha256_text(f"wo58-pilot-carrier:{member}"),
        ))
        active.remove(key)
        row = rows[key][0]
        counts.subtract(features[key])
        registers[row["generation"]["register"]] -= 1
        domains[row["domain"]] -= 1
    return set(keys) - active


def pilot_precheck(root, rows, kept, config):
    source = root / "prior"
    records = {ROLE: [record(rows[key][0], config) for key in kept],
               "synthetic_holdout": [record(row, config, "synthetic_holdout")
                                     for row, _ in read_rows((source / "holdout.local.jsonl").read_bytes()).values()]}
    fingerprints, carriers, _ = dq.compute_fingerprints(records, config)
    issues = (carriers + dq.validate_exact_groups(records, fingerprints, {}, config)
              + dq.validate_template_families(records, fingerprints, {}, config)[0]
              + dq.validate_cross_partition(records, fingerprints))
    with patch.object(dq, "candidate_pairs_from_shingles", prefix_pairs):
        fuzzy, _, _ = dq.fuzzy_similarity_issues(records, fingerprints, config, {})
    counts = dict(Counter(item.code for item in issues + fuzzy))
    dq.atomic_write_json(root / "pilot-structural.aggregate.json", {
        "rows": len(kept), "holdout_rows": HOLDOUT_ROWS, "structural_issues": counts,
        "status": "BLOCKED" if counts else "SCREENED_FOR_REVIEW",
    })
    if counts:
        raise ValueError("Pilot structural screening requires review")


def write_packet(root, state, rows, keys, number, *, wave=None):
    packet_id = f"{number:04d}"
    label = state["labels"]
    domains = {rows[key][0]["domain"] for key in keys}
    registers = {rows[key][0]["generation"]["register"] for key in keys}
    legend = ["Legends describe proposed content and register."]
    for axis, values in (("domain", domains), ("register", registers)):
        legend.extend(f"{label[axis][value]} {value}" for value in sorted(values))
    grouped = defaultdict(list)
    for key in keys:
        grouped[rows[key][0]["source_family_id"]].append(key)
    entries, lines = [], []
    grouped_keys = [key for group in grouped.values() for key in group]
    for index, key in enumerate(grouped_keys, 1):
        row, line = rows[key]
        entries.append({"index": index, "candidate_id": key, "original_row_sha256": digest_line(line)})
        domain = label["domain"][row["domain"]]
        register = label["register"][row["generation"]["register"]]
        lines.append(f"{index}. [{domain}/{register}] {row['target_text']}")
    out = root / f"packet-{packet_id}.txt"
    keyfile = root / f"packet-{packet_id}.key.local.json"
    if out.exists() or keyfile.exists():
        raise FileExistsError("Packet receipt already exists")
    dq.atomic_write_text(out, "\n".join(legend + [""] + lines) + "\n")
    dq.atomic_write_json(keyfile, {
        "packet_id": packet_id, "text_sha256": dq.sha256_file(out),
        "snapshot_sha256": state["source_sha256"], "plan_sha256": state["plan_sha256"], "rows": entries,
        **({"issuance_checkpoint": wave} if wave else {}),
        **({"screen_sha256": dq.canonical_json_sha256(state)} if state.get("coverage_amendment") else {}),
    })
    print(f"Packet {packet_id}@{dq.sha256_file(keyfile)[:12]}: {len(entries)} rows.")


def packet_budget(existing, ledger):
    committed = sum(row["outcome"] == "ACCEPT" for row in ledger.values())
    reserved = sum(key not in ledger or ledger[key]["outcome"] == "DEFER" for key in existing)
    return max(0, TARGET - committed - reserved)


def issue_packets(root, size, count):
    state, rows = current(root)
    packets = packet_keys(root)
    existing = {entry["candidate_id"] for packet in packets for entry in packet["rows"]}
    budget = packet_budget(existing, decisions(root))
    keys = list(balance((key for key in state["eligible"] if key not in existing), rows))[:min(budget, size * count)]
    if not keys:
        raise ValueError("No outstanding candidate rows or unreserved acceptance budget")
    for start in range(0, len(keys), size):
        write_packet(root, state, rows, keys[start:start + size], len(packets) + start // size + 1)


ISSUANCE_CHECKPOINTS = tuple(f"checkpoint-{number:04d}" for number in range(384, 1025, 128))
WAVE_SIZE = 640
PACKET_SIZE = 160


def cell_order(keys, rows, issued, ledger):
    """Prioritize cells with the fewest accepts and unresolved issued rows."""
    def cell(key):
        row = rows[key][0]
        return row["domain"], row["generation"]["register"]

    counts = Counter(cell(key) for key in issued if key not in ledger
                     or ledger[key]["outcome"] in {"ACCEPT", "DEFER"})
    queues = defaultdict(deque)
    for position, key in enumerate(balance(keys, rows)):
        queues[cell(key)].append((position, key))
    ranking = [(counts[group], queue[0][0], group) for group, queue in queues.items()]
    heapq.heapify(ranking)
    while ranking:
        _, _, group = heapq.heappop(ranking)
        queue = queues[group]
        _, key = queue.popleft()
        yield key
        counts[group] += 1
        if queue:
            heapq.heappush(ranking, (counts[group], queue[0][0], group))


def issue_wave(root, checkpoint):
    if checkpoint not in ISSUANCE_CHECKPOINTS:
        raise ValueError("Checkpoint is outside the prospective issuance plan")
    current_state, current_rows = current(root)
    if current_state["snapshot_name"] < checkpoint:
        print(f"{checkpoint}: awaiting successful screen")
        return
    if current_state["snapshot_name"] == checkpoint:
        state = current_state
    else:
        matches = [state for path in (root / "screen-receipts").glob("*.json")
                   if (state := dq.load_json(path)).get("snapshot_name") == checkpoint]
        if len(matches) != 1:
            raise ValueError("Expected exactly one successful historical screen")
        state = matches[0]
    packets = packet_keys(root)
    entries = [row for packet in packets for row in packet["rows"]]
    issued = {row["candidate_id"] for row in entries}
    ledger = decisions(root)
    wave_packets = [packet for packet in packets if packet.get("issuance_checkpoint") == checkpoint]
    wave_ids = {row["candidate_id"] for packet in wave_packets for row in packet["rows"]}
    terminal = checkpoint == ISSUANCE_CHECKPOINTS[-1]
    receipt = root / f"{checkpoint}-issuance.aggregate.json"
    if receipt.exists():
        return
    # An interrupted issuance may complete the same wave, but a new wave waits
    # for the earlier decisions so projected counts reflect the observed ledger.
    pending = {key for key in issued if key not in ledger or ledger[key]["outcome"] == "DEFER"}
    if pending - (set() if terminal else wave_ids):
        print(f"{checkpoint}: awaiting earlier packet decisions")
        return
    available = packet_budget(issued, ledger)
    maximum = available if terminal else min(available, WAVE_SIZE - len(wave_ids))
    ranked = cell_order(set(state["eligible"]) - issued, current_rows, issued, ledger)
    chosen = list(islice(ranked, maximum))
    for start in range(0, len(chosen), PACKET_SIZE):
        write_packet(root, state, current_rows, chosen[start:start + PACKET_SIZE],
                     len(packets) + start // PACKET_SIZE + 1, wave=checkpoint)
    if not terminal or not chosen:
        outcome = "ISSUED" if chosen or wave_ids else "NO_AVAILABLE_ROWS_OR_SLOTS"
        dq.atomic_write_json(receipt, {
            "checkpoint": checkpoint, "snapshot_sha256": state["source_sha256"],
            "status": outcome, "rows_issued": len(wave_ids) + len(chosen),
        })
    print(f"{checkpoint}: issued {len(chosen)} additional rows")


def review_status(root):
    state = dq.load_json(root / "screen.local.json")
    ledger = decisions(root)
    existing = {entry["candidate_id"] for packet in packet_keys(root) for entry in packet["rows"]}
    available = min(len(set(state["eligible"]) - existing), packet_budget(existing, ledger))
    return {
        "snapshot_name": state.get("snapshot_name", "pilot-snapshot"),
        "issued": len(existing),
        "not_yet_decided": len(existing - ledger.keys()),
        "deferred": sum(row["outcome"] == "DEFER" for row in ledger.values()),
        "accepted": sum(row["outcome"] == "ACCEPT" for row in ledger.values()),
        "rejected": sum(row["outcome"] not in {"ACCEPT", "DEFER"} for row in ledger.values()),
        "available_to_issue": available,
    }


def dispositions(message, indexes):
    entered = {}
    rest = False
    for line in message.splitlines():
        if not line.strip():
            continue
        category, values = (part.strip() for part in line.split(":", 1))
        if category.casefold() == "rest" and values == "ACCEPT" and not rest:
            rest = True
            continue
        outcome = CATEGORIES[category.casefold()]
        for value in re.split(r"[,\s]+", values):
            index = int(value)
            if index not in indexes or index in entered:
                raise ValueError("Index outside packet or repeated")
            entered[index] = outcome
    if rest:
        entered.update({index: "ACCEPT" for index in indexes - entered.keys()})
    if not entered:
        raise ValueError("No explicit dispositions")
    return entered


def record_packet(root, args):
    packet_id = args.packet
    if not re.fullmatch(r"\d{4}", packet_id):
        raise ValueError("Invalid packet ID")
    keyfile = root / f"packet-{packet_id}.key.local.json"
    digest = dq.sha256_file(keyfile)
    matching_keys = [path for path in root.glob("packet-*.key.local.json")
                     if dq.sha256_file(path).startswith(args.key_sha256)]
    if (not re.fullmatch(r"[a-f0-9]{12,64}", args.key_sha256) or not digest.startswith(args.key_sha256)
            or matching_keys != [keyfile]):
        raise ValueError("Different or ambiguous packet key prefix")
    packet = dq.load_json(keyfile)
    if dq.sha256_file(root / f"packet-{packet_id}.txt") != packet["text_sha256"]:
        raise ValueError("Different packet text")
    private(args.decisions, 0o600)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.date) or not args.reviewer.strip():
        raise ValueError("Reviewer attribution and date are required")
    _, rows = current(root)
    existing = decisions(root)
    indexed = {entry["index"]: entry for entry in packet["rows"]}
    pending = {i for i, entry in indexed.items() if entry["candidate_id"] not in existing
               or existing[entry["candidate_id"]]["outcome"] == "DEFER"}
    graded = dispositions(args.decisions.read_text(), pending)
    if (sum(row["outcome"] == "ACCEPT" for row in existing.values())
            + sum(outcome == "ACCEPT" for outcome in graded.values()) > TARGET):
        raise ValueError("The explicit decisions exceed the target")
    result = []
    for index, outcome in sorted(graded.items()):
        entry = indexed[index]
        key = entry["candidate_id"]
        if digest_line(rows[key][1]) != entry["original_row_sha256"]:
            raise ValueError("Changed original row")
        result.append({
            **entry, "outcome": outcome, "review_revision": f"wo0058-packet-{packet_id}",
            "reason_codes": [] if outcome == "ACCEPT" else [outcome], "minimal_pair_approved": False,
            "reviewer_type": args.reviewer_type, "reviewer_identity": args.reviewer,
            "decision_date": args.date,
        })
    payload = {"packet_id": packet_id, "packet_key_sha256": digest,
               "packet_text_sha256": packet["text_sha256"],
               "submitted_sha256": dq.sha256_file(args.decisions), "decisions": result}
    sequence = len(list(root.glob("decision-*.local.json"))) + 1
    dq.atomic_write_json(root / f"decision-{sequence:04d}.local.json", payload)
    print(json.dumps({"recorded": len(result), "counts": dict(Counter(row["outcome"] for row in result))}))


def approved_originals(root, final_sha):
    if not re.fullmatch(r"[a-f0-9]{64}", final_sha):
        raise ValueError("A full published checkpoint hash is required")
    state = dq.load_json(root / "screen.local.json")
    if final_sha != state["source_sha256"]:
        state = dq.load_json(root / "screen-receipts" / f"{final_sha}.json")
    if final_sha != state["source_sha256"] or state["snapshot_name"] not in {
        f"checkpoint-{count:04d}" for count in range(128, 1025, 128)
    }:
        raise ValueError("Review rows have not been reconciled to a published scale checkpoint")
    _, rows = snapshot_rows(root, state)
    ledger = decisions(root)
    accepted = [key for key in rows if key in ledger and ledger[key]["outcome"] == "ACCEPT"]
    if len(accepted) != TARGET or not set(accepted) <= set(state["eligible"]):
        raise ValueError("Exact reviewed target has not been reached")
    if any(ledger[key]["original_row_sha256"] != digest_line(rows[key][1]) for key in accepted):
        raise ValueError("Reviewed bytes differ from the final source snapshot")
    return state, joins(*(rows[key][1] for key in accepted)), joins(*(
        (json.dumps(ledger[key], sort_keys=True) + "\n").encode() for key in accepted
    ))


def freeze(root, final_sha):
    state, originals, reviews = approved_originals(root, final_sha)
    destination = root / "frozen"
    destination.mkdir(mode=0o700, exist_ok=True)
    private(destination, 0o700)
    receipt = {
        "work_order": "0058", "status": "REVIEWED_PENDING_CANONICAL_VALIDATION",
        "source_sha256": final_sha, "plan_sha256": state["plan_sha256"],
        "checkpoint": state["snapshot_name"], "screen_sha256": dq.canonical_json_sha256(state),
        "snapshot_receipt_sha256": state["snapshot_receipt_sha256"],
        "scale_approval_sha256": SCALE_APPROVAL_SHA, "accepted_rows": TARGET,
        "reviewed_originals_sha256": digest_line(originals),
        "reviewed_decisions_sha256": digest_line(reviews),
    }
    receipt_path = destination / "freeze.json"
    if receipt_path.exists() and dq.load_json(receipt_path) != receipt:
        raise ValueError("A different review capsule is already frozen")
    dq.atomic_write_text(destination / "reviewed-originals.local.jsonl", originals.decode("utf-8"))
    dq.atomic_write_text(destination / "reviewed-decisions.local.jsonl", reviews.decode("utf-8"))
    dq.atomic_write_json(receipt_path, receipt)
    print(f"Frozen {TARGET} originals for official validation.")


def read_frozen(root, final_sha, freeze_sha):
    directory = root / "frozen"
    private(directory, 0o700)
    receipt_path = directory / "freeze.json"
    originals_path = directory / "reviewed-originals.local.jsonl"
    reviews_path = directory / "reviewed-decisions.local.jsonl"
    for path in (receipt_path, originals_path, reviews_path):
        private(path, 0o600)
    if dq.sha256_file(receipt_path) != freeze_sha:
        raise ValueError("Frozen review receipt digest mismatch")
    receipt = dq.load_json(receipt_path)
    originals, reviews = originals_path.read_bytes(), reviews_path.read_bytes()
    if (receipt["work_order"] != "0058" or receipt["source_sha256"] != final_sha
            or receipt["scale_approval_sha256"] != SCALE_APPROVAL_SHA or receipt["accepted_rows"] != TARGET
            or receipt["reviewed_originals_sha256"] != digest_line(originals)
            or receipt["reviewed_decisions_sha256"] != digest_line(reviews)):
        raise ValueError("Frozen originals or reviewer decisions failed provenance checks")
    return originals, reviews


def checked_review_rows(originals, reviews):
    rows, ledger = read_rows(originals), read_rows(reviews)
    if len(rows) != TARGET or rows.keys() != ledger.keys() or any(
        ledger[key][0]["outcome"] != "ACCEPT"
        or ledger[key][0]["original_row_sha256"] != digest_line(line)
        for key, (_, line) in rows.items()
    ):
        raise ValueError("Frozen review coverage or unchanged original hashes differ")
    return rows


def novelty_metrics(new, prior):
    prior_types = {word for row, _ in prior.values() for word in dq.surface_form(row["target_text"]).split()}
    new_tokens = [dq.surface_form(row["target_text"]).split() for row, _ in new.values()]
    new_types = {word for words in new_tokens for word in words}
    additions = new_types - prior_types
    return {
        "normalizer": NORMALIZER_VERSION,
        "prior_rows": len(prior), "accepted_new_rows": len(new),
        "prior_word_types": len(prior_types), "accepted_new_bank_word_types": len(new_types),
        "new_only_word_types": len(additions), "shared_word_types": len(new_types & prior_types),
        "combined_word_types": len(prior_types | new_types),
        "accepted_new_token_count": sum(map(len, new_tokens)),
        "new_only_type_token_occurrences": sum(word in additions for words in new_tokens for word in words),
        "accepted_rows_with_new_only_type": sum(any(word in additions for word in words) for words in new_tokens),
        "new_only_share_of_accepted_bank_types": round(len(additions) / max(1, len(new_types)), 6),
        "prior_vocabulary_growth_fraction": round(len(additions) / max(1, len(prior_types)), 6),
        "accepted_domain_distribution": dict(Counter(row["domain"] for row, _ in new.values())),
        "accepted_register_distribution": dict(Counter(row["generation"]["register"] for row, _ in new.values())),
        "accepted_prompt_revision_distribution": dict(Counter(row["generation"]["prompt_revision"] for row, _ in new.values())),
        "accepted_domain_register_cells": len({(row["domain"], row["generation"]["register"]) for row, _ in new.values()}),
    }


def project(rows):
    return joins(*((json.dumps({**row, "partition_role": ROLE}, ensure_ascii=False, sort_keys=True) + "\n").encode()
                   for row, _ in rows.values()))


def readiness(root, final_sha=None, freeze_sha=None):
    prior_rows, holdout, prior_bytes, joint_prior_reviews, holdout_reviews, indexes = verify_prior(root)
    result = {
        "work_order": "0058", "status": "PRIOR_STAGED_WAITING_FOR_FREEZE",
        "canonical_validation": "NOT_RUN",
        "config_sha256": dq.canonical_json_sha256(dq.load_json(POLICY)),
        "prior_input_sha256": PINS,
        "prior_training_text_sha256": digest_line(prior_bytes),
        "prior_rows": len(prior_rows), "holdout_rows": len(holdout),
        "expected_training_rows": {"new": TARGET, "joint": PRIOR_ROWS + TARGET},
        "protected_indexes": [index.public_identity() for index in indexes],
    }
    if bool(final_sha) != bool(freeze_sha):
        raise ValueError("Frozen readiness needs both digests")
    if freeze_sha:
        originals, decisions_data = read_frozen(root, final_sha, freeze_sha)
        accepted = checked_review_rows(originals, decisions_data)
        if accepted.keys() & (prior_rows.keys() | holdout.keys()):
            raise ValueError("Frozen accepted IDs overlap an existing partition")
        new_projected = project(accepted)
        novelty = novelty_metrics(accepted, prior_rows)
        novelty.update({
            "source_sha256": final_sha, "freeze_sha256": freeze_sha,
            "prior_training_text_sha256": result["prior_training_text_sha256"],
            "scope": "accepted original texts only, before canonical validation",
        })
        dq.atomic_write_json(root / "novelty.aggregate.json", novelty)
        result.update({
            "status": "FROZEN_INPUTS_READY_AWAITING_VALIDATION_AUTHORIZATION",
            "source_sha256": final_sha, "freeze_sha256": freeze_sha,
            "novelty_report_sha256": dq.sha256_file(root / "novelty.aggregate.json"),
            "scopes": {
                "new": {"training_text_sha256": digest_line(new_projected),
                        "reviews_sha256": digest_line(joins(holdout_reviews, decisions_data))},
                "joint": {"training_text_sha256": digest_line(joins(prior_bytes, new_projected)),
                          "reviews_sha256": digest_line(joins(joint_prior_reviews, decisions_data))},
            },
        })
    dq.atomic_write_json(root / "canonical-readiness.aggregate.json", result)
    print(result["status"])


def validate(root, scope, final_sha, freeze_sha=None):
    if freeze_sha:
        originals, new_reviews = read_frozen(root, final_sha, freeze_sha)
    else:
        _, originals, new_reviews = approved_originals(root, final_sha)
    rows = checked_review_rows(originals, new_reviews)
    _, _, prior, all_reviews, holdout_reviews, _ = verify_prior(root)
    source = root / "prior"
    config = dq.load_json(POLICY)
    with tempfile.TemporaryDirectory(dir=root) as staging:
        staging = Path(staging)
        train = staging / "train.jsonl"
        reviews = staging / "reviews.jsonl"
        addon = project(rows)
        train.write_bytes(joins(prior if scope == "joint" else b"", addon))
        reviews.write_bytes(joins(all_reviews if scope == "joint" else holdout_reviews, new_reviews))
        report, issues = dq.validate_corpus(
            corpus_id=f"wo0058-{scope}", config=config, config_sha256=dq.canonical_json_sha256(config),
            retired_registry=dq.load_json(POLICY.with_name("retired_corpora.json")),
            partitions={ROLE: train, "synthetic_holdout": source / "holdout.local.jsonl"},
            linguistic_review_path=reviews, protected_index_paths=[source / name for name in INDEX_NAMES],
            repository_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        )
        dq.assert_privacy_safe_report(report)
        dq.atomic_write_json(root / f"{scope}-validation.json", report)
        dq.atomic_write_jsonl(root / f"{scope}-review-items.local.jsonl", issues)
        expected = TARGET + (PRIOR_ROWS if scope == "joint" else 0)
        if (report["final_text_status"] != "TEXT_ACCEPTED" or report["row_counts"] != {ROLE: expected, "synthetic_holdout": 96}
                or report["linguistic_review"]["outcome_counts"] != {"ACCEPT": expected + 96}
                or any(result != "PASSED" for result in report["checks"].values())):
            raise ValueError("Canonical text validation failed")
        if scope == "new":
            dq.atomic_write_text(root / "reviewed-originals.local.jsonl", originals.decode())
            dq.atomic_write_text(root / "reviewed-decisions.local.jsonl", new_reviews.decode())
    print(f"WO0058 {scope}: official TEXT_ACCEPTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    sub = parser.add_subparsers(dest="stage", required=True)
    prior = sub.add_parser("stage-prior")
    prior.add_argument("source", type=Path)
    prepare = sub.add_parser("screen")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("--sha256", required=True)
    prepare.add_argument("--pilot", action="store_true")
    prepare.add_argument("--amend-coverage", action="store_true")
    prepare.add_argument("--plan", type=Path, required=True)
    prepare.add_argument("--plan-sha256", required=True)
    packet = sub.add_parser("packet")
    packet.add_argument("--size", type=int, default=176, choices=range(160, 201), metavar="160–200")
    packet.add_argument("--count", type=int, default=4, choices=range(1, 9))
    review = sub.add_parser("record")
    review.add_argument("--packet", required=True)
    review.add_argument("--key-sha256", required=True)
    review.add_argument("--decisions", type=Path, required=True)
    review.add_argument("--reviewer-type", choices=("human", "AI"), required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--date", required=True)
    wave = sub.add_parser("issue-wave")
    wave.add_argument("--checkpoint", choices=ISSUANCE_CHECKPOINTS, required=True)
    sub.add_parser("status")
    ready = sub.add_parser("readiness")
    ready.add_argument("--final-sha256")
    ready.add_argument("--freeze-sha256")
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--final-sha256", required=True)
    final = sub.add_parser("validate")
    final.add_argument("--scope", choices=("new", "joint"), required=True)
    final.add_argument("--final-sha256", required=True)
    final.add_argument("--freeze-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root
    private(root, 0o700)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if args.stage in {"status", "validate"} else fcntl.LOCK_EX)
        if args.stage == "stage-prior":
            stage_prior(root, args.source)
        elif args.stage == "screen":
            screen(root, args.source, args.sha256, args.pilot, args.plan, args.plan_sha256,
                   amend_coverage=args.amend_coverage)
        elif args.stage == "packet":
            issue_packets(root, args.size, args.count)
        elif args.stage == "record":
            record_packet(root, args)
        elif args.stage == "issue-wave":
            issue_wave(root, args.checkpoint)
        elif args.stage == "status":
            print(json.dumps(review_status(root), sort_keys=True))
        elif args.stage == "freeze":
            freeze(root, args.final_sha256)
        elif args.stage == "readiness":
            readiness(root, args.final_sha256, args.freeze_sha256)
        else:
            validate(root, args.scope, args.final_sha256, args.freeze_sha256)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"WO0058 blocked ({type(exc).__name__}); check the private stage evidence.", file=sys.stderr)
        sys.exit(1)
