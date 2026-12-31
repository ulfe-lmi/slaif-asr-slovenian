"""WO0055 revised 32k-source diagnostic renderer and private audio certification."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

from scripts import preflight_v5_refresh_supplement as supplement
from scripts import run_v5_refresh as base
from scripts import run_v5_refresh_supplement as audio_engine
from scripts import select_v5_refresh_subset as selection
from slaif_asr import data_quality as quality
from slaif_asr import supertonic3_tts as st


def plan_batches(rows, wave):
    if wave not in (1, 2) or not rows or len(rows) * 2 % base.BATCH:
        raise ValueError("Invalid curated wave geometry")
    ordered = sorted(rows, key=lambda row: (row["source_family_id"], selection.order_key(row["candidate_id"])))
    clips = []
    offset = wave - 1
    for index, row in enumerate(ordered):
        clips.extend([(row, base.STYLES[(index % 4 + offset) % 4]),
                      (row, base.STYLES[4 + (index // 4 + offset) % 4])])
    clips.sort(key=lambda pair: (len(pair[0]["target_text"]), pair[0]["candidate_id"], pair[1]))
    return [(index // base.BATCH, clips[index:index + base.BATCH]) for index in range(0, len(clips), base.BATCH)]


def verified_text(root):
    base.verify_inputs(root)
    directory = root / "v5-32000"
    choice = quality.load_json(directory / "selection.aggregate.json")
    selected = directory / "selected-training.local.jsonl"
    reviews = directory / "original-reviews-subset.local.jsonl"
    membership = directory / "membership.local.jsonl"
    for path in (selected, reviews, membership):
        base.private_path(path, 0o600)
    selected_sha, reviews_sha, membership_sha = map(quality.sha256_file, (selected, reviews, membership))
    if (choice[f"{selected.name}_sha256"] != selected_sha or choice[f"{reviews.name}_sha256"] != reviews_sha
            or choice["membership_sha256"] != membership_sha or choice["viable_selected_rows"] != selection.TARGET
            or choice["source_sha256"] != base.INPUT_HASHES[base.TEXT]
            or choice["original_review_sha256"] != base.INPUT_HASHES[base.REVIEW]):
        raise ValueError("Curated selection provenance mismatch")
    rows = quality.load_jsonl(selected)
    decisions = quality.load_linguistic_reviews(reviews)
    ids = {row["candidate_id"] for row in rows}
    if (len(rows) != selection.TARGET or len(ids) != selection.TARGET or ids != decisions.keys()
            or any(review.outcome != "ACCEPT" for review in decisions.values())):
        raise ValueError("Curated human review coverage mismatch")
    addon, _, _ = supplement.approved_subset(root / "supplement" / "inputs")
    joint_sha = hashlib.sha256()
    joint_sha.update(selected.read_bytes())
    for row in addon:
        joint_sha.update((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode())
    reports = {}
    config_sha = quality.canonical_json_sha256(quality.load_json(base.TEXT_CONFIG))
    for scope, count, partition_hash in (
        ("base", selection.TARGET, selected_sha), ("joint", selection.TARGET + len(addon), joint_sha.hexdigest())
    ):
        path = directory / "official" / scope / "validation.json"
        base.private_path(path, 0o600)
        report = quality.load_json(path)
        if (report["corpus_id"] != f"wo0055-32000-{scope}-official"
                or report["repository_revision"] != choice["selector_revision"]
                or report["configuration_sha256"] != config_sha
                or report["final_text_status"] != "TEXT_ACCEPTED"
                or report["row_counts"] != {"selected_training": count, "synthetic_holdout": base.HOLDOUT_ROWS}
                or report["linguistic_review"]["outcome_counts"] != {"ACCEPT": count + base.HOLDOUT_ROWS}
                or report["input_partition_byte_hashes"] != {
                    "selected_training": partition_hash, "synthetic_holdout": base.INPUT_HASHES[base.HOLDOUT]}
                or not report["checks"] or any(value != "PASSED" for value in report["checks"].values())
                or report["protected_indexes"] != [
                    quality.load_protected_index(root / "inputs" / name).public_identity() for name in base.INDEXES
                ]):
            raise ValueError("Canonical curated text gate failed")
        reports[scope] = quality.sha256_file(path)
    return rows, {
        "selected_sha256": selected_sha, "selected_human_review_sha256": reviews_sha,
        "membership_sha256": membership_sha, "selection_sha256": quality.sha256_file(directory / "selection.aggregate.json"),
        "selector_revision": choice["selector_revision"], "canonical_text_validation_sha256": reports,
    }


def verify_collection(records):
    counts = Counter((item["wave"], item["voice_style_id"]) for item in records)
    for field in ("clip_id", "audio_sha256", "native_audio_sha256"):
        if len({item[field] for item in records}) != len(records):
            raise ValueError(f"Duplicate curated {field}")
    expected = {(wave, style): selection.TARGET // 4 for wave in (1, 2) for style in base.STYLES}
    if counts != expected:
        raise ValueError("Incomplete or unbalanced curated wave")
    groups = {}
    for item in records:
        groups.setdefault(item["source_key"], []).append(item)
    if len(groups) != selection.TARGET or any(
        len(clips) != 4 or len({clip["voice_style_id"] for clip in clips}) != 4
        or len({clip["target_text_sha256"] for clip in clips}) != 1
        or {(clip["wave"], clip["voice_style_id"][0]) for clip in clips} != {(1, "F"), (1, "M"), (2, "F"), (2, "M")}
        for clips in groups.values()
    ):
        raise ValueError("Invalid curated four-view source grouping")
    return {str(wave): {style: counts[wave, style] for style in base.STYLES} for wave in (1, 2)}


def finalize(root, audio, rows, provenance, workers, commit):
    run = quality.load_json(audio / "run.json")
    if (run["commit"] != commit or run["quality_sha256"] != quality.sha256_file(base.QUALITY)
            or any(run.get(key) != value for key, value in provenance.items())):
        raise ValueError("Curated render receipt mismatch")
    certificate_path = audio / "certificate.json"
    if certificate_path.exists():
        raise FileExistsError("Curated certificate already exists")
    records = base.audit_waves(audio, [(wave, plan_batches(rows, wave)) for wave in (1, 2)], run, workers)
    balance = verify_collection(records)
    cross_bank = "PENDING_STANDALONE_SUPPLEMENT_CERTIFICATE"
    supplement_audio = root / "supplement" / "audio"
    supplement_cert = supplement_audio / "certificate.json"
    supplement_digest = None
    if supplement_cert.exists():
        addon = quality.load_json(supplement_cert)
        manifest_path = supplement_audio / base.MANIFEST
        supplement_digest = quality.sha256_file(manifest_path)
        if addon["audio_status"] != "STAGE9_PASSED" or addon["manifest_sha256"] != supplement_digest:
            raise ValueError("Supplement audio evidence mismatch")
        supplement_rows = quality.load_jsonl(manifest_path)
        if any({row[field] for row in records} & {row[field] for row in supplement_rows}
               for field in ("audio_sha256", "native_audio_sha256")):
            raise ValueError("Cross-bank acoustic collision")
        cross_bank = "PASSED"
    records.sort(key=lambda item: (item["wave"], item["source_key"], item["voice_style_id"]))
    manifest = audio / base.MANIFEST
    quality.atomic_write_jsonl(manifest, records)
    quality.atomic_write_json(certificate_path, {
        "schema_version": "1.0", "work_order": "0055", "scope": "DIAGNOSTIC_ONLY",
        "audio_status": "STAGE9_PASSED", "training_work_order": "0056", "internal_only": True,
        "training_authorized": False, "training_eligible": False, "pronunciation_review": "PENDING",
        "semantic_rows": selection.TARGET, "holdout_rows": base.HOLDOUT_ROWS,
        "audio_rows": len(records), "clips_per_wave": 2 * selection.TARGET, "voice_counts_by_wave": balance,
        "manifest_sha256": quality.sha256_file(manifest), "repository_revision": commit,
        "input_sha256": base.INPUT_HASHES, **provenance,
        "text_validation_sha256": provenance["canonical_text_validation_sha256"]["base"],
        "stage9": {"status": "PASSED", "thresholds_sha256": run["quality_sha256"], "outlier_count": 0,
                   "checks": ["membership", "provenance", "provider", "format", "duration", "silence", "amplitude",
                              "clipping", "native_and_final_digest", "uniqueness", "voice_balance"]},
        "cross_bank_wav_digest_check": cross_bank, "supplement_manifest_sha256": supplement_digest,
        "duration_seconds": round(sum(item["duration"] for item in records), 3),
        "model_revision": base.MODEL_REVISION, "asset_tree_sha256": base.ASSET_SHA,
        "recipe": {"language": "sl", "steps": 8, "speed": 1.05, "seed": base.SEED, "batch_size": base.BATCH},
        "gpu_uuid": run["gpu_uuid"], "physical_gpu_selector": "1", "versions": run["versions"],
        "sox": run["sox"], "sox_opts": run["sox_opts"], "wo53_dependency": base.WO53,
        "run_receipt_sha256": quality.canonical_json_sha256(run),
        "render_summary": quality.load_json(audio / "render-summary.json"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "finalize"))
    parser.add_argument("--root", type=Path, default=os.getenv("REFRESH_ROOT"))
    parser.add_argument("--approved-commit")
    parser.add_argument("--gpu-python", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--audit-workers", type=int, choices=range(1, 17), default=12)
    args = parser.parse_args()
    if args.root is None or not args.root.is_absolute():
        parser.error("set REFRESH_ROOT or --root")
    os.umask(0o077)
    commit = base.git("rev-parse", "HEAD")
    if base.git("status", "--porcelain", "-uno"):
        raise ValueError("Commit tracked changes before execution")
    if args.stage == "render":
        st.maybe_reexec_with_supertonic_cuda_libraries(st.load_supertonic_config())
    rows, provenance = verified_text(args.root)
    audio = args.root / "v5-32000" / "audio"
    audio.mkdir(mode=0o700, exist_ok=True)
    with base.locked(audio):
        if args.stage == "render":
            audio_engine.render(args.root, audio, rows, provenance, args, commit,
                                batch_plan=plan_batches, label="WO0055 curated v5")
        else:
            finalize(args.root, audio, rows, provenance, args.audit_workers, commit)
    print(f"WO0055 curated v5 {args.stage} completed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"WO0055 curated v5 blocked ({type(exc).__name__})", file=sys.stderr)
        sys.exit(1)
