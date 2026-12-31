"""WO0055 private text preflight, resumable synthesis and Stage 9 certification."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import importlib.metadata
import importlib.util
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import wave as wav_file
from wave import Error as WaveError
from types import SimpleNamespace

from slaif_asr import supertonic3_tts as st
from slaif_asr.acoustic_quality import read_audio_stats
from slaif_asr.config import REPO_ROOT
from slaif_asr.data_quality import (
    assert_privacy_safe_report, atomic_write_json, atomic_write_jsonl, canonical_json_sha256,
    load_json, load_jsonl, load_linguistic_reviews, load_protected_index, sha256_file,
    sha256_text, validate_corpus,
)
from slaif_asr.tts import sox_version

TEXT_CONFIG = REPO_ROOT / "configs/data_quality/training_text_v1.json"
QUALITY = REPO_ROOT / "configs/data_quality/synthetic_audio_v1.json"
INPUT_HASHES = {
    "fixed-combined-training-text.local.jsonl": "e76e55ffd12cfa0000a27579566f0a0604a49376a993027663c082cbefd1aadd",
    "whole-file-text-decisions.local.jsonl": "074445cd15911e78c2f14106df951cef395d903927d5948c5ce30afef82d9551",
    "accepted-holdout.local.jsonl": "078fab68fe82914fb1dfb0755c3fcc3f1603dae2dc52adf9397c9d5080c08fc5",
    "accepted-holdout-linguistic-review.local.jsonl": "f09fe275911134c9ce1bfd76358035d4ead2678cc85960a4335f85ad9681e471",
    "artur-j-public-gate-v1.index.json": "514aabe4a7b76aa93223a7543d59ad3758860fa2873e4f8122b35e1236a6eaad",
    "fleurs-sl-si-test-full-v2.index.json": "a5467700d3118c3082985b75b4219d722769b8f5714a8734488e8e806121786b",
}
TEXT, REVIEW, HOLDOUT, HOLDOUT_REVIEW, *INDEXES = INPUT_HASHES
WO53 = "abc317f4e488e53ffaf7779ddfca6250fcf55c95"
HELPER_SHA = "339f4e96920e399d6abc6fdd762bbb03181a866bef030f001556de0b3e1282c2"
ASSET_SHA = "c2ef7787750f10636ba30fbe426411802c09fdc0764e2935cca51be42d906136"
VERSIONS = {"supertonic": "1.3.1", "onnxruntime-gpu": "1.23.2", "numpy": "2.2.6", "soundfile": "0.14.0"}
MODEL_REVISION = "724fb5abbf5502583fb520898d45929e62f02c0b"
TEXT_PREFLIGHT_REVISION = "fa4d015778ff71dc3c48defe77025949e4f7f04c"
ROWS = 64000
HOLDOUT_ROWS = 96
BATCH = 32
SEED = 5501
STYLES = ("F1", "F2", "F3", "F4", "M1", "M2", "M3", "M4")
MANIFEST = "training-audio-manifest.local.jsonl"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def private_path(path, mode):
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o777 != mode:
        raise ValueError(f"Unexpected ownership or permissions for {path.name}")


@contextmanager
def locked(root):
    private_path(root, 0o700)
    if root.resolve() != root:
        raise ValueError("Symlink in runtime root")
    with (root / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def verify_inputs(root):
    inputs = root / "inputs"
    private_path(inputs, 0o700)
    for name, digest in INPUT_HASHES.items():
        path = inputs / name
        private_path(path, 0o600)
        if sha256_file(path) != digest:
            raise ValueError(f"Input digest mismatch: {name}")
    cert = load_json(REPO_ROOT / "docs/data-certificates/sl-corpus-v5-scale8000-dataset-v1.json")
    decision = cert["review_decision"]
    if (cert["text_status"], decision["outcome"], decision["bound_rows"], decision["bound_corpus_sha256"]) != (
        "TEXT_ACCEPTED", "ACCEPT", ROWS, INPUT_HASHES[TEXT]
    ):
        raise ValueError("Original v5 decision mismatch")
    rows = load_jsonl(inputs / TEXT)
    holdout = load_jsonl(inputs / HOLDOUT)
    expected_ids = set()
    for data, name, role, count in (
        (rows, REVIEW, "selected_training", ROWS),
        (holdout, HOLDOUT_REVIEW, "synthetic_holdout", HOLDOUT_ROWS),
    ):
        ids = {row["candidate_id"] for row in data}
        reviews = load_linguistic_reviews(inputs / name)
        if (len(data) != count or len(ids) != count or ids != reviews.keys() or ids & expected_ids
                or any(row["partition_role"] != role or row["spoken_text"] != row["target_text"] for row in data)
                or any(review.outcome != "ACCEPT" for review in reviews.values())):
            raise ValueError("Partition/review coverage mismatch")
        expected_ids.update(ids)
    if any((row["review_revision"], row["reviewer_approval"]) != (decision["review_revision"], decision["decision_id"])
           for row in load_jsonl(inputs / REVIEW)):
        raise ValueError("Original review lineage mismatch")
    for name in INDEXES:
        index = load_protected_index(inputs / name)
        meta = load_json(REPO_ROOT / "docs/evaluation-gates" / f"{index.gate_id}.metadata.json")
        if (name != f"{index.gate_id}.index.json"
                or index.manifest_sha256 != index.metadata_manifest_sha256
                or index.reference_manifest_sha256 != index.metadata_reference_manifest_sha256
                or index.reference_manifest_sha256 != meta["reference_manifest_sha256"]):
            raise ValueError("Protected index identity mismatch")
    return rows


def preflight(root, commit):
    inputs = root / "inputs"
    policy = load_json(TEXT_CONFIG)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        combined = Path(tmp) / "combined-reviews.local.jsonl"
        with combined.open("wb") as stream:
            for name in (REVIEW, HOLDOUT_REVIEW):
                original = (inputs / name).read_bytes()
                stream.write(original if original.endswith(b"\n") else original + b"\n")
        report, issues = validate_corpus(
            corpus_id="sl-corpus-v5-scale8000-refresh-v1", config=policy,
            config_sha256=canonical_json_sha256(policy),
            retired_registry=load_json(TEXT_CONFIG.with_name("retired_corpora.json")),
            partitions={"selected_training": inputs / TEXT, "synthetic_holdout": inputs / HOLDOUT},
            linguistic_review_path=combined, protected_index_paths=[inputs / name for name in INDEXES],
            repository_revision=commit,
        )
    assert_privacy_safe_report(report)
    atomic_write_json(root / "text-validation.json", report)
    atomic_write_jsonl(root / "text-review-items.local.jsonl", issues)
    require_preflight(root, commit)


def require_preflight(root, commit):
    path = root / "text-validation.json"
    private_path(path, 0o600)
    report = load_json(path)
    text_revision = report["repository_revision"]
    if text_revision == TEXT_PREFLIGHT_REVISION and text_revision != commit:
        if git("diff", text_revision, commit, "--", "slaif_asr", "configs/data_quality", "docs/evaluation-gates"):
            raise ValueError("Text validator inputs or implementation changed")
    elif text_revision != commit:
        raise ValueError("Unexpected text preflight revision")
    if (report["final_text_status"] != "TEXT_ACCEPTED"
            or report["configuration_sha256"] != canonical_json_sha256(load_json(TEXT_CONFIG))
            or report["row_counts"] != {"selected_training": ROWS, "synthetic_holdout": HOLDOUT_ROWS}
            or report["linguistic_review"]["outcome_counts"] != {"ACCEPT": ROWS + HOLDOUT_ROWS}
            or report["input_partition_byte_hashes"] != {"selected_training": INPUT_HASHES[TEXT],
                                                        "synthetic_holdout": INPUT_HASHES[HOLDOUT]}
            or report["checks"].keys() != {"retired_hash_checks", "record_schema", "metadata_leakage",
                                           "fingerprints", "carrier_detection", "template_family_discovery",
                                           "cross_partition", "fuzzy_similarity", "protected_indexes",
                                           "linguistic_review"}
            or any(value != "PASSED" for value in report["checks"].values())
            or report["protected_indexes"] != [
                load_protected_index(root / "inputs" / name).public_identity() for name in INDEXES
            ]):
        raise ValueError("Joint text validation did not pass all checks")
    return sha256_file(path)


def plan_batches(rows, wave):
    if wave not in (1, 2) or not rows or len(rows) % BATCH:
        raise ValueError("Unexpected wave or incomplete batch")
    # Keep each source family contiguous for round-robin assignment, then sort by length.
    ordered = sorted(rows, key=lambda row: (
        row["source_family_id"], sha256_text(f"{SEED}:{row['candidate_id']}")
    ))
    offset = 0 if wave == 1 else 4
    pairs = [(row, STYLES[(index + offset) % 8]) for index, row in enumerate(ordered)]
    pairs.sort(key=lambda item: (len(item[0]["target_text"]), item[0]["candidate_id"]))
    return [(index // BATCH, pairs[index:index + BATCH]) for index in range(0, len(pairs), BATCH)]


def batch_identity(wave, index, pairs):
    digest = canonical_json_sha256([(row["candidate_id"], voice) for row, voice in pairs])
    seed = st.deterministic_batch_seed(experiment_seed=SEED, batch_index=(wave - 1) * (ROWS // BATCH) + index,
                                      identity_sha256=digest)
    return digest, seed


def physical_uuid():
    if (os.getenv("CUDA_VISIBLE_DEVICES"), os.getenv("CUDA_DEVICE_ORDER")) != ("1", "PCI_BUS_ID"):
        raise ValueError("Physical GPU 1 binding required")
    result = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", result):
        raise ValueError("Invalid physical GPU UUID")
    return result


def helper(root):
    path = root / "inputs" / "wo53.py"
    private_path(path, 0o600)
    if sha256_file(path) != HELPER_SHA:
        raise ValueError("WO0053 helper digest mismatch")
    spec = importlib.util.spec_from_file_location("wo53", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clip_fields(row, voice, wave, index, digest, seed):
    key = row["candidate_id"]
    return {
        "clip_id": f"{key}:{voice}", "source_key": key, "candidate_id": key,
        "wave": wave, "text": row["target_text"], "lang": "sl", "voice_style_id": voice,
        "partition_role": "selected_training", "source_family_id": row["source_family_id"],
        "template_family_id": row["template_family_id"], "utterance_family_id": row["utterance_family_id"],
        "target_text_sha256": sha256_text(row["target_text"]), "batch_index": index,
        "batch_sha256": digest, "seed": seed, "speed": 1.05, "steps": 8,
        "model_revision": MODEL_REVISION, "asset_tree_sha256": ASSET_SHA,
    }


def batch_dir(root, wave, index):
    return root / f"wave-{wave}" / f"batch-{index:04d}"


def render_worker(root, wave, batches, config, run):
    import numpy as np
    from supertonic import TTS

    if physical_uuid() != run["gpu_uuid"]:
        raise ValueError("Worker GPU UUID mismatch")
    wo53 = helper(root)
    st.assert_supertonic_runtime_environment(config)
    st.configure_supertonic_onnx_providers(config)
    tts = TTS(model=config["model"]["name"], model_dir=str(st.model_dir(config)),
              auto_download=False, intra_op_num_threads=1, inter_op_num_threads=1)
    providers = st.supertonic_session_provider_summary(tts, config)
    sessions = (tts.model.dp_ort, tts.model.text_enc_ort, tts.model.vector_est_ort, tts.model.vocoder_ort)
    if tts.sample_rate != 44100 or any(
        session.get_provider_options().get("CUDAExecutionProvider", {}).get("device_id") != "0"
        for session in sessions
    ):
        raise ValueError("Unexpected CUDA device or native rate")
    styles = {voice: tts.get_voice_style(voice) for voice in STYLES}
    quality = load_json(QUALITY)
    for index, pairs in batches:
        destination = batch_dir(root, wave, index)
        digest, seed = batch_identity(wave, index, pairs)
        with tempfile.TemporaryDirectory(prefix=".interrupted-", dir=destination.parent) as tmp:
            stage = Path(tmp) / "batch"
            stage.mkdir(mode=0o700)
            texts = [row["target_text"] for row, _ in pairs]
            style = st._style_batch(styles, [voice for _, voice in pairs])
            np.random.seed(seed)
            waves, durations = tts.model(texts, style, total_step=8, speed=1.05, lang="sl")
            if len(waves) != BATCH or len(durations) != BATCH:
                raise ValueError("Incomplete synthesis batch")
            records = []
            for slot, (row, voice) in enumerate(pairs):
                samples = st._waveform_for_row(waves, durations, slot, 44100).copy()
                if not np.isfinite(samples).all():
                    raise ValueError("Non-finite samples")
                native, final = f"{slot:02d}.native.wav", f"{slot:02d}.wav"
                stats = wo53.save_wave(stage / native, stage / final, samples)
                record = clip_fields(row, voice, wave, index, digest, seed)
                record.update(stats)
                record["native_audio_filepath"] = str(destination / native)
                record["audio_filepath"] = str(destination / final)
                record["gpu_uuid"] = run["gpu_uuid"]
                record["execution_provider"] = "CUDAExecutionProvider"
                for name in (native, final):
                    (stage / name).chmod(0o600)
                record["outliers"] = wo53.problems(SimpleNamespace(**stats), quality)
                records.append(record)
            atomic_write_jsonl(stage / "clips.local.jsonl", records)
            atomic_write_json(stage / "receipt.json", {
                "run_sha256": canonical_json_sha256(run), "batch_sha256": digest, "providers": providers,
            })
            if destination.exists():
                raise FileExistsError("Batch already committed")
            stage.rename(destination)


def stage_sets(batches):
    # WO0053's eighth-session limit ended at 88% of its length-ordered plan.
    # An additional local length guard drops the session count earlier when needed.
    cut = len(batches) * 88 // 100
    short = [batch for index, batch in enumerate(batches)
             if index < cut and max(len(row["target_text"]) for row, _ in batch[1]) <= 160]
    return (short, batches[len(short):])


def render(root, wave, rows, args, commit, preflight_sha):
    if args.approved_commit != commit or not args.gpu_python or not args.gpu_uuid:
        raise ValueError("Reviewed commit, GPU probe Python and expected GPU UUID required")
    if physical_uuid() != args.gpu_uuid:
        raise ValueError("Expected physical GPU UUID mismatch")
    wo53 = helper(root)
    if shutil.disk_usage(root).free < 16 * 1024**3:
        raise ValueError("Insufficient free space to start or resume a render")
    config = st.load_supertonic_config()
    config["model"]["local_dir"] = str(args.assets.resolve(strict=True))
    st.maybe_reexec_with_supertonic_cuda_libraries(config)
    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    assets = st.verify_assets(config)
    os.environ["SOX_OPTS"] = "-R"
    sox = sox_version()
    if (versions != VERSIONS or assets["asset_tree_sha256"] != ASSET_SHA
            or assets["model_revision"] != MODEL_REVISION or "SoX v14.4.2" not in sox):
        raise ValueError("Pinned environment or assets mismatch")
    hardware = wo53.check_gpu(args.gpu_python)
    if physical_uuid() != args.gpu_uuid:
        raise ValueError("Physical GPU UUID changed during verification")
    run = {"commit": commit, "text_validation_sha256": preflight_sha, "gpu_uuid": args.gpu_uuid,
           "hardware": hardware, "assets": assets, "versions": versions, "sox": sox,
           "sox_opts": "-R", "quality_sha256": sha256_file(QUALITY), "dependency": WO53}
    receipt = root / "run.json"
    if receipt.exists():
        if load_json(receipt) != run:
            raise ValueError("Run provenance changed")
    else:
        atomic_write_json(receipt, run)
    if wave == 2:
        completed_batches(root, 1, plan_batches(rows, 1), run, require_all=True)
    wave_root = root / f"wave-{wave}"
    wave_root.mkdir(mode=0o700, exist_ok=True)
    private_path(wave_root, 0o700)
    batches = plan_batches(rows, wave)
    completed = completed_batches(root, wave, batches, run)
    for stage, limit in zip(stage_sets(batches), (8, 2)):
        pending = [batch for batch in stage if batch[0] not in completed]
        if pending:
            instances = next(count for count in (8, 4, 2, 1) if count <= min(limit, len(pending)))
            with ProcessPoolExecutor(max_workers=instances, mp_context=multiprocessing.get_context("spawn")) as pool:
                tasks = [pool.submit(render_worker, root, wave, shard, config, run)
                         for shard in wo53.split_batches(pending, instances)]
                for task in tasks:
                    task.result()
    completed_batches(root, wave, batches, run, require_all=True)


def check_batch_receipt(directory, digest, run_hash):
    private_path(directory, 0o700)
    for name in ("receipt.json", "clips.local.jsonl"):
        private_path(directory / name, 0o600)
    receipt = load_json(directory / "receipt.json")
    sessions = receipt["providers"]["sessions"]
    if (receipt["run_sha256"] != run_hash or receipt["batch_sha256"] != digest
            or sessions.keys() != {"duration_predictor", "text_encoder", "vector_estimator", "vocoder"}
            or any(not value or value[0] != "CUDAExecutionProvider" for value in sessions.values())):
        raise ValueError("Batch receipt mismatch")


def completed_batches(root, wave, batches, run, require_all=False):
    wave_root = root / f"wave-{wave}"
    private_path(wave_root, 0o700)
    entries = {entry.name for entry in wave_root.glob("batch-*")}
    expected = {batch_dir(root, wave, index).name for index, _ in batches}
    if entries - expected or (require_all and entries != expected):
        raise ValueError("Unexpected batch inventory")
    completed = set()
    run_hash = canonical_json_sha256(run)
    for index, pairs in batches:
        directory = batch_dir(root, wave, index)
        if directory.name in entries:
            digest, _ = batch_identity(wave, index, pairs)
            check_batch_receipt(directory, digest, run_hash)
            completed.add(index)
    return completed


def native_header(path):
    with wav_file.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (44100, 1, 2, "NONE"):
            raise ValueError("Unexpected native WAV format")
        frames = wav.getnframes()
        if frames <= 0:
            raise ValueError("Empty native WAV")
        wav.setpos(frames - 1)
        if len(wav.readframes(1)) != 2:
            raise ValueError("Truncated native WAV")
        return frames


def audit_shard(root, wave, batches, run):
    wo53 = helper(root)
    quality = load_json(QUALITY)
    run_hash = canonical_json_sha256(run)
    records, outliers = [], []
    for index, pairs in batches:
        directory = batch_dir(root, wave, index)
        digest, seed = batch_identity(wave, index, pairs)
        check_batch_receipt(directory, digest, run_hash)
        clips = load_jsonl(directory / "clips.local.jsonl")
        if len(clips) != BATCH:
            raise ValueError("Incomplete batch receipt")
        for slot, ((row, voice), clip) in enumerate(zip(pairs, clips)):
            expected_fields = clip_fields(row, voice, wave, index, digest, seed)
            if (any(clip[key] != value for key, value in expected_fields.items())
                    or clip["gpu_uuid"] != run["gpu_uuid"] or clip["execution_provider"] != "CUDAExecutionProvider"):
                raise ValueError("Clip provenance mismatch")
            final = directory / f"{slot:02d}.wav"
            native = directory / f"{slot:02d}.native.wav"
            private_path(final, 0o600)
            private_path(native, 0o600)
            try:
                stats = read_audio_stats(final)
                native_frames = native_header(native)
                native_sha = sha256_file(native)
            except (OSError, ValueError, EOFError, WaveError):
                outliers.append({"clip_id": clip["clip_id"], "wave": wave, "reasons": ["invalid_wav"]})
                continue
            if (clip["audio_filepath"] != str(final) or clip["native_audio_filepath"] != str(native)
                    or clip["audio_sha256"] != stats.sha256 or clip["native_audio_sha256"] != native_sha
                    or clip["duration"] != round(stats.duration_seconds, 6)):
                raise ValueError("WAV identity mismatch")
            reasons = wo53.problems(stats, quality)
            if abs(stats.frames - native_frames * 16000 / 44100) > 1:
                reasons.append("conversion_frame_count")
            if reasons:
                outliers.append({"clip_id": clip["clip_id"], "wave": wave, "reasons": reasons})
            records.append(clip)
    return records, outliers


def audit_waves(root, waves, run, worker_limit):
    records, outliers = [], {}
    worker_count = min(worker_limit, len(os.sched_getaffinity(0)))
    quota_path = Path("/sys/fs/cgroup/cpu.max")
    if quota_path.is_file():
        quota, period = quota_path.read_text().split()
        if quota != "max":
            worker_count = min(worker_count, max(1, int(quota) // int(period)))
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = []
        for wave, batches in waves:
            completed_batches(root, wave, batches, run, require_all=True)
            outliers[wave] = []
            for slot in range(worker_count):
                shard = batches[slot::worker_count]
                if shard:
                    tasks.append((wave, pool.submit(audit_shard, root, wave, shard, run)))
        for wave, task in tasks:
            clips, problems = task.result()
            records.extend(clips)
            outliers[wave].extend(problems)
    for wave, problems in outliers.items():
        atomic_write_jsonl(root / f"wave-{wave}-outliers.local.jsonl", problems)
    if any(outliers.values()):
        raise ValueError("Stage 9 waveform outliers require review")
    return records


def verify_collection(records):
    waves = Counter((item["wave"], item["voice_style_id"]) for item in records)
    for field in ("clip_id", "audio_sha256", "native_audio_sha256"):
        if len({item[field] for item in records}) != len(records):
            raise ValueError(f"Duplicate {field}")
    if waves != Counter({(wave, voice): ROWS // 8 for wave in (1, 2) for voice in STYLES}):
        raise ValueError("Incomplete or unbalanced wave")
    by_key = {}
    for item in records:
        by_key.setdefault(item["source_key"], []).append(item)
    if len(by_key) != ROWS or any(
        len(pair) != 2 or {clip["wave"] for clip in pair} != {1, 2}
        or {clip["voice_style_id"][0] for clip in pair} != {"F", "M"}
        or pair[0]["target_text_sha256"] != pair[1]["target_text_sha256"]
        for pair in by_key.values()
    ):
        raise ValueError("Invalid source pair")
    return {str(wave): {voice: waves[wave, voice] for voice in STYLES} for wave in (1, 2)}


def finalize(root, rows, commit, preflight_sha, audit_workers):
    run = load_json(root / "run.json")
    if (run["commit"], run["text_validation_sha256"], run["quality_sha256"], run["dependency"]) != (
        commit, preflight_sha, sha256_file(QUALITY), WO53
    ):
        raise ValueError("Run receipt mismatch")
    if (root / "certificate.json").exists():
        raise FileExistsError("Certificate already exists")
    records = audit_waves(root, [(wave, plan_batches(rows, wave)) for wave in (1, 2)], run, audit_workers)
    try:
        balance = verify_collection(records)
    except ValueError as exc:
        atomic_write_json(root / "collection-outliers.local.json", {"reason": str(exc)})
        raise
    records.sort(key=lambda row: (row["wave"], row["source_key"]))
    certificate = {
        "schema_version": "1.0", "work_order": "0055", "scope": "DIAGNOSTIC_ONLY",
        "audio_status": "STAGE9_PASSED", "training_work_order": "0056",
        "training_authorized": False, "training_eligible": False, "internal_only": True,
        "pronunciation_review": "PENDING", "repository_revision": commit,
        "semantic_rows": ROWS, "holdout_rows": HOLDOUT_ROWS, "audio_rows": len(records),
        "clips_per_wave": ROWS, "voice_counts_by_wave": balance,
        "text_validation_sha256": preflight_sha, "input_sha256": INPUT_HASHES,
        "text_validation_revision": load_json(root / "text-validation.json")["repository_revision"],
        "stage9": {"status": "PASSED", "checks": ["membership", "provenance", "provider", "format", "duration",
                    "silence", "amplitude", "clipping", "native_and_final_digest", "uniqueness", "voice_balance"],
                   "thresholds_sha256": sha256_file(QUALITY), "outlier_count": 0},
        "duration_seconds": round(sum(row["duration"] for row in records), 3),
        "model_revision": MODEL_REVISION, "asset_tree_sha256": ASSET_SHA,
        "recipe": {"language": "sl", "steps": 8, "speed": 1.05, "seed": SEED, "batch_size": BATCH},
        "gpu_uuid": run["gpu_uuid"], "physical_gpu_selector": "1",
        "versions": run["versions"], "sox": run["sox"], "sox_opts": run["sox_opts"],
        "wo53_dependency": WO53, "run_receipt_sha256": canonical_json_sha256(run),
    }
    # Publish the certificate last. A manifest alone cannot authorize runner intake.
    atomic_write_jsonl(root / MANIFEST, records)
    certificate["manifest_sha256"] = sha256_file(root / MANIFEST)
    certificate["text_checks"] = load_json(root / "text-validation.json")["checks"]
    certificate["licensing"] = {"text_model": "Gemma Terms of Use", "tts_assets": "BigScience Open RAIL-M",
                                "redistribution_authorized": False}
    atomic_write_json(root / "certificate.json", certificate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "render", "finalize"))
    parser.add_argument("--root", type=Path, default=os.getenv("REFRESH_ROOT"))
    parser.add_argument("--approved-commit")
    parser.add_argument("--wave", type=int, choices=(1, 2))
    parser.add_argument("--audit-workers", type=int, choices=range(1, 17), default=12)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--gpu-python", type=Path)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    if args.root is None or not args.root.is_absolute():
        parser.error("set REFRESH_ROOT or --root to a private absolute directory")
    if args.stage == "render" and (args.wave is None or args.assets is None):
        parser.error("render requires --wave and --assets")
    os.umask(0o077)
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "-uno"):
        raise ValueError("Commit tracked changes before execution")
    with locked(args.root):
        rows = verify_inputs(args.root)
        if args.stage == "preflight":
            preflight(args.root, commit)
        else:
            report_sha = require_preflight(args.root, commit)
            if args.stage == "render":
                render(args.root, args.wave, rows, args, commit, report_sha)
            else:
                finalize(args.root, rows, commit, report_sha, args.audit_workers)
    print(f"WO0055 {args.stage} completed")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Runtime and validator exceptions may contain transcripts or private paths.
        print(f"WO0055 blocked ({type(exc).__name__}). Review private stage evidence.", file=sys.stderr)
        sys.exit(1)
