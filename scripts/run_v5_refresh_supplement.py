"""Render and audit the standalone WO0055 supplement under a separate root."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import importlib.metadata
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

from slaif_asr import supertonic3_tts as st
from slaif_asr.acoustic_quality import GpuMonitor, monitor_summary
from slaif_asr.data_quality import atomic_write_json, atomic_write_jsonl, canonical_json_sha256, load_json, sha256_file
from slaif_asr.tts import sox_version
from scripts import preflight_v5_refresh_supplement as text
from scripts import run_v5_refresh as base

STANDALONE_REVISION = "ae735cc70c813f0db4164ae9e50bd579d49ac65f"


def verified_standalone(root):
    directory = root / "supplement" / "standalone"
    base.private_path(directory, 0o700)
    selected, _, excluded = text.approved_subset(root / "supplement" / "inputs")
    rights_path = directory / "rights.local.json"
    selected_path = directory / "selected-supplement.local.jsonl"
    report_path = directory / "text-validation.json"
    for path in (rights_path, selected_path, report_path):
        base.private_path(path, 0o600)
    rights = load_json(rights_path)
    report = load_json(report_path)
    selected_digest = sha256_file(selected_path)
    if (rights.get("authority") != "OPERATOR_CONFIRMED" or not rights.get("internal_tts")
            or not rights.get("internal_asr_training") or not rights.get("distillation_permitted")
            or rights.get("publication_authorized") or rights.get("selected_sha256") != selected_digest
            or rights.get("batching_excluded_candidate_ids") != excluded
            or base.load_jsonl(selected_path) != selected):
        raise ValueError("Supplement rights sidecar mismatch")
    if (report["repository_revision"] != STANDALONE_REVISION or report["final_text_status"] != "TEXT_ACCEPTED"
            or report["configuration_sha256"] != canonical_json_sha256(load_json(base.TEXT_CONFIG))
            or report["input_partition_byte_hashes"] != {
                "selected_training": selected_digest, "synthetic_holdout": base.INPUT_HASHES[base.HOLDOUT]}
            or report["row_counts"] != {"selected_training": text.SUPPLEMENT_ROWS,
                                       "synthetic_holdout": base.HOLDOUT_ROWS}
            or report["linguistic_review"]["outcome_counts"] != {"ACCEPT": text.SUPPLEMENT_ROWS + base.HOLDOUT_ROWS}
            or not report["checks"] or any(value != "PASSED" for value in report["checks"].values())
            or report["protected_indexes"] != [
                base.load_protected_index(root / "inputs" / name).public_identity() for name in base.INDEXES
            ]):
        raise ValueError("Standalone supplement text gate did not pass")
    return selected, {"standalone_text_validation_sha256": sha256_file(report_path),
                      "selected_sha256": selected_digest, "rights_sha256": sha256_file(rights_path)}


def verify_collection(records):
    pairs = Counter((item["wave"], item["voice_style_id"]) for item in records)
    for field in ("clip_id", "audio_sha256", "native_audio_sha256"):
        if len({item[field] for item in records}) != len(records):
            raise ValueError(f"Duplicate supplement {field}")
    expected = {(wave, style): text.SUPPLEMENT_ROWS for wave, styles in (
        (1, base.STYLES[:4]), (2, base.STYLES[4:])
    ) for style in styles}
    if pairs != expected:
        raise ValueError("Incomplete or unbalanced supplement wave")
    by_key = {}
    for item in records:
        by_key.setdefault(item["source_key"], []).append(item)
    if len(by_key) != text.SUPPLEMENT_ROWS or any(
        len(clips) != 8 or {item["voice_style_id"] for item in clips} != set(base.STYLES)
        or len({item["target_text_sha256"] for item in clips}) != 1
        for clips in by_key.values()
    ):
        raise ValueError("Invalid supplement source grouping")
    return {str(wave): {style: pairs[wave, style] for w, style in expected if w == wave} for wave in (1, 2)}


def prepare_dependency(root, audio):
    base.helper(root)
    directory = audio / "inputs"
    directory.mkdir(mode=0o700, exist_ok=True)
    base.private_path(directory, 0o700)
    target = directory / "wo53.py"
    if not target.exists():
        target.touch(mode=0o600, exist_ok=False)
        target.chmod(0o600)
        shutil.copyfile(root / "inputs" / "wo53.py", target)
    return base.helper(audio)


def render(root, audio, rows, provenance, args, commit, *, batch_plan=text.plan_batches,
           label="WO0055 supplement"):
    if args.approved_commit != commit or not args.gpu_python or not args.assets:
        raise ValueError("Reviewed commit and pinned runtime paths required")
    wo53 = prepare_dependency(root, audio)
    config = st.load_supertonic_config()
    config["model"]["local_dir"] = str(args.assets.resolve(strict=True))
    versions = {name: importlib.metadata.version(name) for name in base.VERSIONS}
    assets = st.verify_assets(config)
    os.environ["SOX_OPTS"] = "-R"
    sox = sox_version()
    if (versions != base.VERSIONS or assets["asset_tree_sha256"] != base.ASSET_SHA
            or assets["model_revision"] != base.MODEL_REVISION or "SoX v14.4.2" not in sox):
        raise ValueError("Pinned environment or assets mismatch")
    lock_path = root / "gpu1.lock"
    base.private_path(lock_path, 0o600)
    print(f"{label} waiting for shared GPU1 lock", flush=True)
    with lock_path.open("a") as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        print(f"{label} acquired shared GPU1 lock", flush=True)
        uuid = base.physical_uuid()
        hardware = wo53.check_gpu(args.gpu_python)
        if base.physical_uuid() != uuid:
            raise ValueError("Physical GPU UUID changed during verification")
        run = {"commit": commit, **provenance, "gpu_uuid": uuid, "hardware": hardware, "assets": assets,
               "versions": versions, "sox": sox, "sox_opts": "-R", "quality_sha256": base.sha256_file(base.QUALITY),
               "dependency": base.WO53}
        receipt = audio / "run.json"
        if receipt.exists():
            if load_json(receipt) != run:
                raise ValueError("Supplement run provenance changed")
        else:
            atomic_write_json(receipt, run)
        start = time.monotonic()
        monitor_path = audio / "gpu1-monitor.local.csv"
        with GpuMonitor(monitor_path, physical_selector="1", interval_seconds=2):
            for wave in (1, 2):
                start_wave = time.monotonic()
                print(f"{label} wave {wave} started", flush=True)
                batches = batch_plan(rows, wave)
                wave_root = audio / f"wave-{wave}"
                wave_root.mkdir(mode=0o700, exist_ok=True)
                completed = base.completed_batches(audio, wave, batches, run)
                for stage, limit in zip(base.stage_sets(batches), (8, 2)):
                    pending = [batch for batch in stage if batch[0] not in completed]
                    if pending:
                        instances = next(count for count in (8, 4, 2, 1) if count <= min(limit, len(pending)))
                        with ProcessPoolExecutor(max_workers=instances, mp_context=multiprocessing.get_context("spawn")) as pool:
                            futures = [pool.submit(base.render_worker, audio, wave, shard, config, run)
                                       for shard in wo53.split_batches(pending, instances)]
                            for future in futures:
                                future.result()
                base.completed_batches(audio, wave, batches, run, require_all=True)
                print(f"{label} wave {wave} complete in {time.monotonic()-start_wave:.1f} s", flush=True)
        atomic_write_json(audio / "render-summary.json", {
            "render_seconds": round(time.monotonic() - start, 3), "monitor": monitor_summary(monitor_path),
        })


def finalize(audio, rows, provenance, commit, workers):
    run = load_json(audio / "run.json")
    if (run["commit"] != commit or run["quality_sha256"] != sha256_file(base.QUALITY)
            or any(run.get(key) != value for key, value in provenance.items())):
        raise ValueError("Supplement run receipt mismatch")
    certificate_path = audio / "certificate.json"
    if certificate_path.exists():
        raise FileExistsError("Supplement certificate already exists")
    records = base.audit_waves(audio, [(wave, text.plan_batches(rows, wave)) for wave in (1, 2)], run, workers)
    try:
        balance = verify_collection(records)
    except ValueError as exc:
        atomic_write_json(audio / "collection-outliers.local.json", {"reason": str(exc)})
        raise
    records.sort(key=lambda row: (row["wave"], row["source_key"], row["voice_style_id"]))
    manifest = audio / base.MANIFEST
    atomic_write_jsonl(manifest, records)
    atomic_write_json(certificate_path, {
        "schema_version": "1.0", "work_order": "0055-supplement", "scope": "DIAGNOSTIC_ONLY",
        "audio_status": "STAGE9_PASSED", "training_work_order": "0056", "internal_only": True,
        "training_authorized": False, "training_eligible": False, "pronunciation_review": "PENDING",
        "mixed_training_joint_text_review": "REQUIRED",
        "mixed_training_base_wav_overlap_review": "REQUIRED",
        "repository_revision": commit, "text_validation_revision": STANDALONE_REVISION,
        "semantic_rows": text.SUPPLEMENT_ROWS, "holdout_rows": base.HOLDOUT_ROWS, "audio_rows": len(records),
        "clips_per_wave": text.SUPPLEMENT_ROWS * 4, "voice_counts_by_wave": balance,
        "duration_seconds": round(sum(row["duration"] for row in records), 3),
        "manifest_sha256": sha256_file(manifest), "text_validation_sha256": provenance["standalone_text_validation_sha256"],
        "input_sha256": {**text.SUPPLEMENT_INPUTS, **{name: base.INPUT_HASHES[name] for name in (
            base.HOLDOUT, base.HOLDOUT_REVIEW, *base.INDEXES
        )}}, **provenance,
        "stage9": {"status": "PASSED", "thresholds_sha256": run["quality_sha256"], "outlier_count": 0,
                   "checks": ["membership", "provenance", "provider", "format", "duration", "silence", "amplitude",
                              "clipping", "native_and_final_digest", "uniqueness", "voice_balance"]},
        "model_revision": base.MODEL_REVISION, "asset_tree_sha256": base.ASSET_SHA,
        "recipe": {"language": "sl", "steps": 8, "speed": 1.05, "seed": base.SEED, "batch_size": base.BATCH},
        "gpu_uuid": run["gpu_uuid"], "physical_gpu_selector": "1", "versions": run["versions"],
        "sox": run["sox"], "sox_opts": run["sox_opts"], "wo53_dependency": base.WO53,
        "run_receipt_sha256": canonical_json_sha256(run),
        "render_summary": load_json(audio / "render-summary.json"),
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
    rows, provenance = verified_standalone(args.root)
    audio = args.root / "supplement" / "audio"
    audio.mkdir(mode=0o700, exist_ok=True)
    with base.locked(audio):
        if args.stage == "render":
            render(args.root, audio, rows, provenance, args, commit)
        else:
            finalize(audio, rows, provenance, commit, args.audit_workers)
    print(f"WO0055 supplement {args.stage} completed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"WO0055 supplement blocked ({type(exc).__name__}). Review private stage evidence.", file=sys.stderr)
        sys.exit(1)
