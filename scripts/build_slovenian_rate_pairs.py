"""WO 0053. Generate additional native-rate audio for the approved v4 text only."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import subprocess
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from slaif_asr import supertonic3_tts as st
from slaif_asr.acoustic_quality import GpuMonitor, distribution, monitor_summary, read_audio_stats
from slaif_asr.batched_streaming import ensure_gpu_idle
from slaif_asr.config import REPO_ROOT
from slaif_asr.data_quality import (
    atomic_write_json, atomic_write_jsonl, canonical_json_sha256, load_json,
    load_jsonl, sha256_file, sha256_text, validate_text_record,
)
from slaif_asr.tts import convert_to_16k_pcm, sox_version

CERTS = REPO_ROOT / "docs/data-certificates"
INPUTS = REPO_ROOT / "runs/inputs"
OUTPUT = REPO_ROOT / "runs/sl-v4-rate-pairs-v1"
QUALITY = REPO_ROOT / "configs/data_quality/synthetic_audio_v1.json"
TEXT_CONFIG = REPO_ROOT / "configs/data_quality/training_text_v1.json"
SPEEDS = {"deliberate": 0.90, "brisk": 1.20}
SEED = 5301
BATCH = 32


def require_digest(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"Unverified input: {path.name}")


def assign_styles(rows: list[dict]) -> list[tuple[dict, str]]:
    """One reproducible counterbalanced style per source, shared across rates."""
    groups = defaultdict(list)
    for row in rows:
        if row["partition_role"] != "selected_training" or row["spoken_text"] != row["target_text"]:
            raise ValueError("Unexpected partition or transcript mismatch")
        groups[row["source_family_id"]].append(row)
    if len({r["candidate_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate")
    pairs = []
    for group in groups.values():
        if len(group) % len(st.TRAINING_STYLES):
            raise ValueError("Unbalanced source group")
        ordered = sorted(group, key=lambda r: sha256_text(f"{SEED}-{r['candidate_id']}"))
        pairs.extend((r, st.TRAINING_STYLES[i % len(st.TRAINING_STYLES)]) for i, r in enumerate(ordered))
    return sorted(pairs, key=lambda p: (len(p[0]["target_text"]), p[0]["candidate_id"]))


def verified_plan():
    text = load_json(CERTS / "sl-corpus-v4-gams-16000-text-v1.json")
    audio = load_json(CERTS / "sl-corpus-v4-scale2000-audio-v1.json")
    source = INPUTS / "fixed-combined-training-text.local.jsonl"
    report = INPUTS / "text-validation.local.json"
    previous = INPUTS / "all-views.local.jsonl"
    require_digest(source, text["fixed_text_sha256"])
    require_digest(report, text["validator"]["report_sha256"])
    require_digest(previous, audio["hashes"]["all_views_sha256"])
    review = text["whole_file_decision"]
    valid = load_json(report)
    policy = load_json(TEXT_CONFIG)
    if not (text["status"] == valid["final_text_status"] == "TEXT_ACCEPTED"
            and audio["status"] == "AUDIO_ACCEPTED" and review["outcome"] == "ACCEPT"
            and review["row_count"] == text["linguistic_review"]["accepted"] == 16000
            and review["corpus_sha256"] == audio["fixed_text_sha256"] == text["fixed_text_sha256"]
            and valid["configuration_sha256"] == canonical_json_sha256(policy)
            and all(status == "PASSED" for status in valid["checks"].values())):
        raise ValueError("Incomplete v4 admission evidence")
    rows = load_jsonl(source)
    if len(rows) != 16000 or set(Counter(r["source_family_id"] for r in rows).values()) != {400}:
        raise ValueError("Unexpected group size")
    for row in rows:
        validate_text_record(row, expected_role="selected_training", config=policy)
    with previous.open(encoding="utf-8") as stream:
        hashes = {json.loads(line)["audio_sha256"] for line in stream}
    if len(hashes) != 320000:
        raise ValueError("Incomplete prior view bank")
    return assign_styles(rows), hashes, text, audio


def check_gpu(python: Path) -> dict:
    if (os.getenv("CUDA_VISIBLE_DEVICES"), os.getenv("CUDA_DEVICE_ORDER")) != ("1", "PCI_BUS_ID"):
        raise RuntimeError("Physical GPU 1 only")
    ensure_gpu_idle(physical_gpu_index="1", max_memory_mib=1024, max_utilization_percent=5)
    # Keep PyTorch in the existing ASR environment, separate from ONNX Runtime.
    probe = """
import json, torch
from slaif_asr.gpu_policy import require_single_visible_cuda
gpu = require_single_visible_cuda(allowed_name_fragments=["A100"])
print(json.dumps([gpu.to_dict(), str(torch.cuda.get_device_properties(0).uuid), torch.__version__]))
"""
    hardware, uuid, torch = json.loads(subprocess.check_output([str(python), "-c", probe], text=True))
    physical = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if uuid.removeprefix("GPU-") != physical.removeprefix("GPU-"):
        raise RuntimeError("Logical device 0 did not match physical GPU 1")
    return {**hardware, "torch_probe_version": torch}


def problems(stats, quality: dict) -> list[str]:
    bounds = quality["duration_bounds_seconds"]
    limits = quality["waveform_thresholds"]
    reasons = []
    if (stats.sample_rate, stats.channels, stats.sample_width) != (16000, 1, 2):
        reasons.append("format")
    if not bounds["minimum"] <= stats.duration_seconds <= bounds["maximum"]:
        reasons.append("duration")
    for key in ("peak_ratio", "rms_ratio", "active_frame_fraction"):
        if getattr(stats, key) < limits["minimum_" + key]:
            reasons.append(key)
    for key in ("clipping_fraction", "leading_silence_seconds", "trailing_silence_seconds"):
        if getattr(stats, key) > limits["maximum_" + key]:
            reasons.append(key)
    return reasons


def save_wave(native: Path, final: Path, samples) -> dict:
    if native.exists() or final.exists():
        raise FileExistsError("Refusing to overwrite an existing render")
    st._write_native_wav(native, samples, 44100)
    convert_to_16k_pcm(native, final)
    stats = read_audio_stats(final)
    return dict(audio_filepath=str(final), native_audio_filepath=str(native),
                native_audio_sha256=sha256_file(native), audio_sha256=stats.sha256,
                duration=round(stats.duration_seconds, 6), **asdict(stats))


def render(batches, config, root: Path, instances=0):
    import numpy as np
    from supertonic import TTS

    st.assert_supertonic_runtime_environment(config)
    st.configure_supertonic_onnx_providers(config)
    threads = {"intra_op_num_threads": 1, "inter_op_num_threads": 1} if instances else {}
    tts = TTS(model=config["model"]["name"], model_dir=str(st.model_dir(config)),
              auto_download=False, **threads)
    providers = st.supertonic_session_provider_summary(tts, config)
    if tts.sample_rate != 44100:
        raise ValueError("Unexpected native rate")
    styles = {s: tts.get_voice_style(s) for s in st.TRAINING_STYLES}
    pending = deque()
    completed = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=8 // (instances or 1),
                             mp_context=multiprocessing.get_context("spawn")) as workers:
        for pos, (index, batch) in enumerate(batches):
            texts = [row["target_text"] for row, _ in batch]
            style = st._style_batch(styles, [s for _, s in batch])
            identity = canonical_json_sha256([(r["candidate_id"], s) for r, s in batch])
            seed = st.deterministic_batch_seed(experiment_seed=SEED, batch_index=index, identity_sha256=identity)
            for label, speed in SPEEDS.items():
                np.random.seed(seed)
                waves, durations = tts.model(texts, style, total_step=8, speed=speed, lang="sl")
                if len(waves) != len(batch) or len(durations) != len(batch):
                    raise ValueError("Incomplete synthesis batch")
                for i, (row, voice) in enumerate(batch):
                    samples = st._waveform_for_row(waves, durations, i, 44100).copy()
                    if not np.isfinite(samples).all():
                        raise ValueError("Non-finite samples")
                    relative = Path(label) / voice / (sha256_text(row["candidate_id"]) + ".wav")
                    future = workers.submit(save_wave, root / "native" / relative, root / "audio" / relative, samples)
                    meta = dict(candidate_id=row["candidate_id"], voice=voice, rate=label,
                                speed=speed, batch=index, seed=seed, batch_sha256=identity,
                                target_text_sha256=sha256_text(texts[i]))
                    pending.append((meta, future))
            while len(pending) > 256 or (pending and pos + 1 == len(batches)):
                meta, future = pending.popleft()
                completed.append({**meta, **future.result()})
            if pos % 10 == 0:
                print(f"Worker {os.getpid()} batch {pos+1}/{len(batches)} in {time.monotonic()-start:.1f}s", flush=True)
    return completed, providers


def complementary(plan):
    return [(row, ("F" if style[0] == "M" else "M") + style[1:]) for row, style in plan]


def numbered_batches(plan):
    if not plan or len(plan) % BATCH:
        raise ValueError("Unexpected partial batch")
    return list(enumerate(plan[i:i + BATCH] for i in range(0, len(plan), BATCH)))


def split_batches(batches, instances):
    if instances not in (1, 2, 4, 8) or len(batches) < instances:
        raise ValueError("Invalid synthesizer count")
    return [batches[i::instances] for i in range(instances)]


def concurrent_render(batches, config, root, instances):
    # Spawn fresh CUDA contexts. Every child inherits the single-device mask
    # verified against the physical UUID by check_gpu before launching.
    shards = split_batches(batches, instances)
    with ProcessPoolExecutor(max_workers=instances, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(render, shard, config, root, instances) for shard in shards]
        results = [job.result() for job in jobs]
    providers = results[0][1]
    if any(p != providers for _, p in results):
        raise ValueError("Inconsistent worker providers")
    outputs = [row for rows, _ in results for row in rows]
    return sorted(outputs, key=lambda row: row["batch"]), providers


def compare_outputs(outputs, baseline):
    def key(row):
        return row["candidate_id"], row["rate"]

    expected = {key(row): row for row in baseline}
    if (len(outputs) != len(baseline) or len(expected) != len(baseline)
            or set(expected) != {key(row) for row in outputs}):
        raise ValueError("Different benchmark membership")
    for row in outputs:
        for field in ("voice", "speed", "seed", "batch", "batch_sha256", "target_text_sha256"):
            if row[field] != expected[key(row)][field]:
                raise ValueError("Inconsistent benchmark assignment")
    return {f"{k}_mismatches": sum(row[k] != expected[key(row)][k] for row in outputs)
            for k in ("native_audio_sha256", "audio_sha256")}


def benchmark(batches, config, root, baseline, previous, quality):
    indices = [round(i * (len(batches) - 1) / 15) for i in range(16)]
    subset = [batches[i] for i in indices]
    plan = [pair for _, batch in subset for pair in batch]
    reference = [r for r in baseline if r["batch"] in indices]
    _, exclusions = screen_pairs(plan, reference, previous, quality)
    results = []
    for count in (1, 2, 4, 8):
        target = root / f"benchmark-{count}"
        monitor = target / "gpu.local.csv"
        started = time.monotonic()
        with GpuMonitor(monitor, physical_selector="1", interval_seconds=0.25):
            outputs, _ = concurrent_render(subset, config, target, count)
            _, excluded = screen_pairs(plan, outputs, previous, quality)
        elapsed = time.monotonic() - started
        comparison = compare_outputs(outputs, reference)
        result = dict(instances=count, files=len(outputs), wall_seconds=round(elapsed, 3),
                      files_per_second=round(len(outputs) / elapsed, 4),
                      monitor=monitor_summary(monitor), **comparison,
                      equivalent=excluded == exclusions and not any(comparison.values()))
        atomic_write_json(target / "timing.json", result)
        results.append(result)
        print(json.dumps(result), flush=True)
    eligible = [r for r in results if r["equivalent"]]
    if not eligible:
        raise ValueError("No equivalent setting for the complementary pass")
    winner = max(eligible, key=lambda r: r["files_per_second"])
    tail = [r for r in eligible if r["instances"] <= 2]
    if not tail:
        raise ValueError("No equivalent setting with sufficient long-batch memory headroom")
    return dict(batch_indices=indices, results=results, instances=winner["instances"],
                tail_start=440, tail_instances=max(tail, key=lambda r: r["files_per_second"])["instances"])


def screen_pairs(plan, outputs, previous, quality):
    from slaif_asr.acoustic_quality import AudioStats

    texts = {row["candidate_id"]: (row, voice) for row, voice in plan}
    pairs = defaultdict(dict)
    counts = Counter(out["audio_sha256"] for out in outputs)
    if len({r["audio_filepath"] for r in outputs}) != len(outputs):
        raise ValueError("Repeated file path")
    for out in outputs:
        uid, rate = out["candidate_id"], out["rate"]
        if uid not in texts or rate not in SPEEDS or rate in pairs[uid]:
            raise ValueError("Unexpected or duplicate pairing")
        row, voice = texts[uid]
        if (voice != out["voice"] or out["speed"] != SPEEDS[rate]
                or out["target_text_sha256"] != sha256_text(row["target_text"])):
            raise ValueError("Pair does not match approved input")
        pairs[uid][rate] = out
    accepted, excluded = [], []
    for uid, (row, voice) in texts.items():
        pair = pairs[uid]
        if set(pair) != set(SPEEDS):
            raise ValueError("Incomplete rate pair")
        reasons = set()
        if pair["deliberate"]["frames"] <= pair["brisk"]["frames"]:
            reasons.add("duration_order")
        for out in pair.values():
            if out["audio_sha256"] in previous or counts[out["audio_sha256"]] != 1:
                reasons.add("duplicate_waveform")
            stats = AudioStats(**{key: out[key] for key in AudioStats.__annotations__})
            reasons.update(problems(stats, quality))
        if reasons:
            excluded.append({"candidate_id": uid, "reasons": sorted(reasons)})
            continue
        for rate in SPEEDS:
            accepted.append({
                **pair[rate], "text": row["target_text"], "target_lang": "sl-SI",
                "source_type": "synthetic_tts", "partition_role": row["partition_role"],
                "source_id": row["source_id"], "source_family_id": row["source_family_id"],
                "utterance_family_id": row["utterance_family_id"], "domain": row["domain"],
                "generation": row["generation"], "license": "BigScience OpenRAIL-M (internal only)",
                "engine": "Supertone/supertonic-3",
            })
    return accepted, excluded


def summarize(rows):
    by_style = defaultdict(list)
    for row in rows:
        by_style[(row["voice"], row["rate"])].append(row["duration"])
    return {
        f"{style}-{rate}": {**distribution(values), "total_seconds": round(sum(values), 6)}
        for (style, rate), values in sorted(by_style.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-python", type=Path, required=True, help="Python in the pinned ASR environment")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Separate 32-pair runtime check")
    mode.add_argument("--parallel-from", metavar="SHA256",
                      help="First pass summary digest for concurrency test and complementary run")
    args = parser.parse_args()
    os.umask(0o077)
    config = st.load_supertonic_config()
    st.assert_supertonic_runtime_environment(config)
    st.maybe_reexec_with_supertonic_cuda_libraries(config)
    versions = {name: version(name) for name in ("supertonic", "onnxruntime-gpu", "numpy", "soundfile")}
    if versions["supertonic"] != "1.3.1" or versions["onnxruntime-gpu"] != "1.23.2":
        raise RuntimeError("Unexpected synthesis environment")
    if subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=REPO_ROOT):
        raise RuntimeError("Commit tracked changes before rendering")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    os.environ["SOX_OPTS"] = "-R"
    converter = sox_version()
    if "SoX v14.4.2" not in converter:
        raise RuntimeError("Expected SoX 14.4.2 with repeatable dither")
    assets = st.verify_assets(config)
    if assets["asset_tree_sha256"] != load_json(st.SUPER_AUDIO_CERTIFICATE_PATH)["tts"]["asset_tree_sha256"]:
        raise ValueError("Unexpected model assets")
    plan, previous, text, audio = verified_plan()
    root = OUTPUT.with_name(OUTPUT.name + "-smoke") if args.smoke else OUTPUT
    if args.smoke:
        plan = plan[::500]
    if args.parallel_from:
        root = OUTPUT.with_name(OUTPUT.name + "-complement")
        require_digest(OUTPUT / "summary.json", args.parallel_from)
        first = load_json(OUTPUT / "summary.json")
        if (first["smoke"] or first["rendered"] != len(plan) * 2
                or first["approved_text_sha256"] != text["fixed_text_sha256"]
                or first["quality_config_sha256"] != sha256_file(QUALITY)
                or first["assets"] != assets or first["versions"] != versions):
            raise ValueError("Invalid first production run")
        require_digest(OUTPUT / "renders.local.jsonl", first["renders_sha256"])
        baseline = load_jsonl(OUTPUT / "renders.local.jsonl")
    hardware = check_gpu(args.gpu_python)
    quality = load_json(QUALITY)
    root.mkdir(mode=0o700, exist_ok=False)
    concurrency = None
    if args.parallel_from:
        concurrency = benchmark(numbered_batches(plan), config, root, baseline, previous, quality)
        previous.update(row["audio_sha256"] for row in baseline)
        plan = complementary(plan)
    batches = numbered_batches(plan)
    started = time.monotonic()
    monitor = root / "gpu.local.csv"
    with GpuMonitor(monitor, physical_selector="1", interval_seconds=1):
        if concurrency:
            cut = concurrency["tail_start"]
            outputs, providers = concurrent_render(batches[:cut], config, root, concurrency["instances"])
            tail, other = concurrent_render(batches[cut:], config, root, concurrency["tail_instances"])
            if providers != other:
                raise ValueError("Inconsistent providers across batch sizes")
            outputs.extend(tail)
        else:
            outputs, providers = render(batches, config, root)
    elapsed = time.monotonic() - started
    atomic_write_jsonl(root / "renders.local.jsonl", outputs)
    accepted, excluded = screen_pairs(plan, outputs, previous, quality)
    if args.smoke and excluded:
        raise ValueError("Smoke test has failed waveform checks")
    manifest = root / ("smoke.local.jsonl" if args.smoke else "candidates.local.jsonl")
    atomic_write_jsonl(root / "excluded.local.jsonl", excluded)
    atomic_write_jsonl(manifest, accepted)
    result = {
        "work_order": "0053", "repository_commit": commit, "smoke": args.smoke,
        "status": "DIAGNOSTIC_ONLY", "training_authorized": False,
        "approved_text_sha256": text["fixed_text_sha256"],
        "text_validation_sha256": text["validator"]["report_sha256"],
        "previous_views_sha256": audio["hashes"]["all_views_sha256"],
        "quality_config_sha256": sha256_file(QUALITY),
        "manifest_sha256": sha256_file(manifest), "renders_sha256": sha256_file(root / "renders.local.jsonl"),
        "planned_texts": len(plan), "rendered": len(outputs), "retained": len(accepted),
        "excluded_pairs": len(excluded), "pair_reasons": dict(Counter(x for r in excluded for x in r["reasons"])),
        "duration_seconds": summarize(accepted), "total_hours": round(sum(r["duration"] for r in accepted) / 3600, 6),
        "distinct_texts": len({r["target_text_sha256"] for r in accepted}),
        "distinct_families": len({r["utterance_family_id"] for r in accepted}),
        "distinct_wavs": len({r["audio_sha256"] for r in accepted}),
        "domains": len({r["domain"] for r in accepted}),
        "assets": assets, "versions": versions, "hardware": hardware, "providers": providers,
        "monitor": monitor_summary(monitor), "wall_seconds": round(elapsed, 3),
        "speed": SPEEDS, "steps": 8, "batch_size": BATCH, "seed": SEED,
        "conversion": [converter, "SOX_OPTS=-R", "44100 Hz PCM16 to 16000 Hz mono PCM16"],
        "pronunciation_review": "NOT_RUN",
    }
    if concurrency:
        result.update(first_summary_sha256=args.parallel_from, concurrency=concurrency)
    st.assert_public_payload_safe(result)
    atomic_write_json(root / "summary.json", result)
    print(f"Retained {len(accepted)} views, excluded {len(excluded)} pairs")
    if not accepted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
