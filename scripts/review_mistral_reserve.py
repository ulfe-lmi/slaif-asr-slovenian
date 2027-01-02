"""WO0062 private reserve review of previously unissued WO0057 originals."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import fcntl
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile

from slaif_asr import data_quality as dq
from slaif_asr.config import REPO_ROOT

WORKFLOW = "7482789af037252876a7367712b2dcfee858cb6d"
FINAL_SHA = "88e842b7bef9c6aa81fb03b39ae0482134fe4e1e6a137d912ef7da96416565a9"
FREEZE_SHA = "b04885940b9fde2d4a09ec96b76c09ba56cacff3f18dc3cde92c70cff86d44d5"
ISSUED_SHA = "9bd8a6ed3c2ff42a522a204b2be5ff5cef795cd89a605d4a8db7dcc6da45c2fe"
HISTORIC_EXCLUSIONS_SHA = "98a5bdcd56eca833a73f583203c0857ee5bf8ad431cfc50aaef2003c4a4b8f06"


def workflow():
    path = "scripts/review_mistral_diversity.py"
    source = subprocess.check_output(["git", "show", f"{WORKFLOW}:{path}"], cwd=REPO_ROOT)
    namespace = {"__name__": "pinned_wo60"}
    exec(compile(source, path, "exec"), namespace, namespace)
    return argparse.Namespace(**namespace)


def reserve_inputs(h, wo58):
    h.private(wo58, 0o700)
    h.read_frozen(wo58, FINAL_SHA, FREEZE_SHA)
    frozen = dq.load_json(wo58 / "frozen/freeze.json")
    screen = dq.load_json(wo58 / "checkpoint-1024-coverage-amendment.local.json")
    if dq.canonical_json_sha256(screen) != frozen["screen_sha256"] or screen["source_sha256"] != FINAL_SHA:
        raise ValueError("Frozen screening state differs")
    _, originals = h.snapshot_rows(wo58, screen)
    issued = {}
    packets = h.packet_keys(wo58)
    for packet in packets:
        if packet["plan_sha256"] != screen["plan_sha256"]:
            raise ValueError("Prior packet plan mismatch")
        if dq.sha256_file(wo58 / f"packet-{packet['packet_id']}.txt") != packet["text_sha256"]:
            raise ValueError("Prior packet content mismatch")
        for entry in packet["rows"]:
            key = entry["candidate_id"]
            if key in issued or h.digest_line(originals[key][1]) != entry["original_row_sha256"]:
                raise ValueError("Prior packet membership mismatch")
            issued[key] = entry
    ledger = h.decisions(wo58)
    if (len(packets) != 42 or issued.keys() != ledger.keys()
            or dq.canonical_json_sha256(sorted(issued)) != ISSUED_SHA
            or any(e["outcome"] == "DEFER" or e["original_row_sha256"] != issued[key]["original_row_sha256"]
                   for key, e in ledger.items())):
        raise ValueError("Prior issued and reviewed membership differs")
    prior_exclusions = set().union(*(dq.load_json(path)["excluded"]
                                     for path in (wo58 / "screen-receipts").glob("*.json")))
    if dq.canonical_json_sha256(sorted(prior_exclusions)) != HISTORIC_EXCLUSIONS_SHA:
        raise ValueError("Historical exclusion membership differs")
    final_unreviewed = set(screen["eligible"]) - issued.keys()
    reserve = final_unreviewed - prior_exclusions - screen["excluded"].keys()
    if (len(originals), len(final_unreviewed), len(reserve)) != (9242, 2973, 2916):
        raise ValueError("Unexpected reserve counts")
    return screen, {key: pair for key, pair in originals.items() if key in reserve}


def call_signature(row):
    """Recognize only unchanged-shape WO0057 training-side or reserve originals."""
    key = row.get("candidate_id", "")
    match = re.fullmatch(r"(growth57-(57[0-9]{4}))-[0-9]{2}", key)
    generation = row.get("generation", {})
    if (match is None or not 570001 <= int(match[2]) <= 571024
            or row.get("source_family_id") != match[1]
            or row.get("source_id") != key or row.get("utterance_family_id") != key
            or row.get("partition_role") not in {"synthetic_candidate", "selected_training"}
            or generation.get("seed") != int(match[2]) or generation.get("model") != "Mistral 5 Nano"
            or generation.get("revision") is not None
            or generation.get("prompt_revision") not in {"wo0057-sl-growth-prompt-v1", "wo0057-sl-growth-prompt-v2"}
            or any(not re.fullmatch(r"[a-f0-9]{64}", str(generation.get(field)))
                   for field in ("request_sha256", "output_sha256"))):
        return None
    return (generation["seed"], generation["prompt_revision"], generation["request_sha256"],
            generation["output_sha256"])


def training_siblings(rows, prior, holdout):
    signatures = {}
    for row, _ in prior.values():
        family = row.get("source_family_id")
        if family:
            signatures.setdefault(family, set()).add(call_signature(row))
    held_families = {row.get("source_family_id") for row, _ in holdout.values()}
    return {key for key, (row, _) in rows.items()
            if (signature := call_signature(row)) is not None
            and (family := row["source_family_id"]) not in held_families
            and signatures.get(family) == {signature}}


def family_filter(h, permitted):
    original = h.family_keys

    def keys(row):
        return (pair for pair in original(row)
                if pair[0] != "source_family_id" or row["candidate_id"] not in permitted)

    return keys


def issue(w, h, root, wo58):
    state, rows = reserve_inputs(h, wo58)
    prior, holdout, _, _, _, indexes = w.prior_bank(h, wo58)
    permitted = training_siblings(rows, prior, holdout)
    screening = argparse.Namespace(**vars(h))
    screening.family_keys = family_filter(h, permitted)
    kept, excluded = w.screen_rows(screening, rows, {}, None, prior, holdout, indexes,
                                  dq.load_json(h.POLICY), reserve=True)
    labels = state["labels"]

    def order(key):
        row = rows[key][0]
        return (labels["register"][row["generation"]["register"]], labels["domain"][row["domain"]],
                dq.sha256_text(f"wo62:{key}"))

    ordered = sorted(kept, key=order)
    raw = h.joins(*(line for _, line in rows.values()))
    reserve_sha = h.digest_line(raw)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        staging = Path(temp) / "reserve"
        staging.mkdir(mode=0o700)
        dq.atomic_write_text(staging / "originals.local.jsonl", raw.decode())
        dq.atomic_write_json(staging / "screen.local.json", {
            "eligible": ordered, "excluded": excluded, "source_sha256": reserve_sha,
            "plan_sha256": state["plan_sha256"], "parent_snapshot_sha256": FINAL_SHA,
            "prior_sha256": w.JOINT_SHA, "prior_issued_sha256": ISSUED_SHA,
            "prior_excludes_sha256": HISTORIC_EXCLUSIONS_SHA,
            "training_sibling_rows": len(permitted), "supersedes": "reserve",
        })
        summaries = []
        for offset in range(0, len(ordered), 150):
            packet = f"{offset // 150 + 1:04d}"
            keys = ordered[offset:offset + 150]
            batch = {key: rows[key] for key in keys}
            with redirect_stdout(io.StringIO()):
                h.write_packet(staging, {**state, "source_sha256": reserve_sha, "coverage_amendment": False},
                               batch, keys, int(packet))
            # Bind both the reserve bytes and the original full checkpoint.
            keyfile = staging / f"packet-{packet}.key.local.json"
            payload = dq.load_json(keyfile)
            payload.update(source_sha256=reserve_sha, parent_snapshot_sha256=FINAL_SHA)
            dq.atomic_write_json(keyfile, payload)
            summaries.append({"packet": packet, "key_prefix": dq.sha256_file(keyfile)[:12], "rows": len(keys)})
        os.rename(staging, root / "reserve-v2")
    print(json.dumps({"reserve_originals": len(rows), "eligible": len(kept), "training_siblings": len(permitted),
                      "exclusions": Counter(excluded.values()), "packets": summaries,
                      "reserve_sha256": reserve_sha}))


def preserve(w, h, reserve, args, accepted, new_reviews, receipt):
    prior, holdout, training, reviews, holdout_reviews, indexes = w.prior_bank(h, args.wo58)
    raw = h.joins(*(line for _, line in accepted.values()))
    projection = h.project(accepted)
    evidence = {
        **receipt, "freeze_sha256": dq.canonical_json_sha256(receipt),
        "protected_indexes": [index.public_identity() for index in indexes],
        "holdout_rows": len(holdout),
        "holdout_sha256": h.PINS["holdout.local.jsonl"],
        "holdout_review_sha256": h.PINS["holdout-review.local.jsonl"],
        "configuration_sha256": dq.canonical_json_sha256(dq.load_json(h.POLICY)),
        "novelty": h.novelty_metrics(accepted, prior),
        "scopes": {
            "new": {"training_rows": len(accepted), "training_sha256": h.digest_line(projection),
                    "reviews_sha256": h.digest_line(h.joins(holdout_reviews, new_reviews))},
            "joint": {"training_rows": len(prior) + len(accepted),
                      "training_sha256": h.digest_line(h.joins(training, projection)),
                      "reviews_sha256": h.digest_line(h.joins(reviews, new_reviews))},
        },
    }
    destination = reserve / "frozen"
    if destination.exists():
        if (dq.load_json(destination / "readiness.aggregate.json") != evidence
                or (destination / "reviewed-originals.local.jsonl").read_bytes() != raw
                or (destination / "reviewed-decisions.local.jsonl").read_bytes() != new_reviews):
            raise ValueError("Existing frozen review differs")
        return
    with tempfile.TemporaryDirectory(dir=reserve) as temp:
        staging = Path(temp) / "frozen"
        staging.mkdir(mode=0o700)
        dq.atomic_write_text(staging / "reviewed-originals.local.jsonl", raw.decode())
        dq.atomic_write_text(staging / "reviewed-decisions.local.jsonl", new_reviews.decode())
        dq.atomic_write_json(staging / "readiness.aggregate.json", evidence)
        os.rename(staging, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("issue").add_argument("--wo58", type=Path, required=True)
    review = commands.add_parser("record")
    for flag in ("packet", "key-sha", "reviewer", "date"):
        review.add_argument(f"--{flag}", required=True)
    review.add_argument("--reviewer-type", choices=("AI", "HUMAN"), required=True)
    review.add_argument("--decisions", type=Path, required=True)
    commands.add_parser("readiness")
    validation = commands.add_parser("validate")
    validation.add_argument("--scope", choices=("new", "joint"), required=True)
    validation.add_argument("--wo58", type=Path, required=True)
    validation.add_argument("--approved-freeze-sha", required=True)
    preservation = commands.add_parser("preserve")
    preservation.add_argument("--wo58", type=Path, required=True)
    preservation.add_argument("--approved-freeze-sha", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    w = workflow()
    h = w.pinned_helpers()
    h.CATEGORIES.pop("phenomenon")
    root = args.root
    h.private(root, 0o700)
    reserve = root / "reserve-v2"
    with (root / ".review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if args.command in {"readiness", "validate", "preserve"} else fcntl.LOCK_EX)
        if args.command == "issue":
            if reserve.exists():
                raise ValueError("Reserve packets already issued")
            issue(w, h, root, args.wo58)
        elif args.command == "record":
            w.review(h, reserve, args, work_order="0062")
        else:
            accepted, reviews, receipt = w.freeze(h, reserve)
            if args.command in {"validate", "preserve"}:
                if args.approved_freeze_sha != dq.canonical_json_sha256(receipt):
                    raise ValueError("Validation authorization does not match the reviewed freeze")
                if args.command == "preserve":
                    preserve(w, h, reserve, args, accepted, reviews, receipt)
                else:
                    w.validate(h, reserve, args, accepted, reviews, work_order="0062")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"WO0062 blocked ({type(error).__name__}).") from None
