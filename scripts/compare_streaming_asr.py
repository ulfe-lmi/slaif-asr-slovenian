"""WO 0050. Replay one pinned model and latency, exporting only aggregate data."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from slaif_asr.batched_streaming import (
    StreamingRecord, build_nemo_command, ensure_gpu_idle, file_sha256,
    make_batches, metrics_for, newest_streaming_output, parse_sentinel_predictions,
    read_json, read_jsonl, run_subprocess_with_monitor, validate_prediction_ids,
    write_nemo_manifest,
)
from slaif_asr.config import REPO_ROOT
from slaif_asr.gpu_policy import require_single_visible_cuda
from slaif_asr.metrics import raw_word_edit_counts
from slaif_asr.real_eval import (
    atomic_write_json, normalize_sl_asr_text, public_manifest_hash, stable_text_hash,
)
from slaif_asr.tts import validate_wav

CONFIG = REPO_ROOT / "configs/evaluation/streaming_comparison_v1.json"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def repeatable_certificate(original: dict, rebuilt: dict, digest: str) -> dict:
    """Only audio hashes may differ, and even those are pinned for this diagnostic."""
    def selection(meta):
        return [{k: v for k, v in row.items() if k != "audio_sha256"} for row in meta["selected"]]

    if (original["gate_id"] != rebuilt["gate_id"] or selection(original) != selection(rebuilt)
            or original["reference_manifest_sha256"] != rebuilt["reference_manifest_sha256"]
            or public_manifest_hash(rebuilt["selected"]) != digest):
        raise ValueError("Unverified diagnostic reconstruction")
    return {**original, "selected": rebuilt["selected"], "public_metadata_hash": digest}


def verify_gate(root: Path, meta: dict) -> list[StreamingRecord]:
    """Absolute paths can change. Bind every sample to the ordered public certificate."""
    gate = meta["gate_id"]
    selected = meta["selected"]
    if public_manifest_hash(selected) != meta["public_metadata_hash"]:
        raise ValueError("Invalid gate certificate")
    if file_sha256(root / "references.local.jsonl") != meta["reference_manifest_sha256"]:
        raise ValueError("Unverified gate references")
    rows = read_jsonl(root / "manifest.jsonl")
    if len(rows) != len(selected) or not rows:
        raise ValueError("Incomplete gate")
    records = []
    for i, (row, expected) in enumerate(zip(rows, selected, strict=True)):
        if (row["dataset"] != gate or row["partition_role"] != "immutable_real_gate"
                or row["source_type"] != "public_real" or row["target_lang"] != "sl-SI"
                or row["sample_id"] != expected["sample_id"]
                or stable_text_hash(row["text"]) != expected["reference_sha256"]
                or row["duration"] != expected["duration_seconds"]):
            raise ValueError(f"{gate} metadata mismatch at index {i}")
        wav = Path(row["audio_filepath"])
        if not wav.is_absolute():
            raise ValueError("Expected an absolute local WAV path")
        info = validate_wav(wav, sample_rate=16000)
        if info.sha256 != expected["audio_sha256"] or round(info.duration_seconds, 6) != row["duration"]:
            raise ValueError(f"{gate} audio mismatch at index {i}")
        records.append(StreamingRecord(row["sample_id"], str(wav), row["duration"], row["text"], i, row))
    return records


PIPER = "sl-corpus-v2-independent-synthetic-holdout-v1"
SUPERTONIC = "sl-corpus-v2-supertonic3-multivoice-v1"


def paired_views(piper: list[dict], supertonic: list[dict]) -> dict[str, list[dict]]:
    views = {"piper": piper, "F5": [], "M5": []}
    references = {r["candidate_id"]: r for r in piper}
    if not references or len(references) != len(piper):
        raise ValueError("Missing or repeated reference identity")
    for row in supertonic:
        style = row["voice_style_id"]
        if style not in ("F5", "M5"):
            raise ValueError("Unexpected voice")
        views[style].append(row)
    for style, rows in views.items():
        key = "candidate_id" if style == "piper" else "source_key"
        by_id = {r[key]: r for r in rows}
        if len(by_id) != len(rows) or by_id.keys() != references.keys():
            raise ValueError("Incomplete or repeated paired identity")
        ordered = []
        for uid, ref in references.items():
            row = by_id[uid]
            if (row["partition_role"] != "synthetic_holdout" or row["source_type"] != "synthetic_tts"
                    or row["target_text_sha256"] != stable_text_hash(ref["text"])
                    or row["utterance_family_id"] != ref["utterance_family_id"]):
                raise ValueError("Synthetic holdout identity mismatch")
            ordered.append({**row, "text": ref["text"]})
        views[style] = ordered
    return views


def synthetic_splits(runs: Path) -> tuple[dict, dict]:
    certificates = REPO_ROOT / "docs/data-certificates"
    p = read_json(certificates / f"{PIPER}-audio.json")
    s = read_json(certificates / "sl-corpus-v2-supertonic3-multivoice-audio-v1.json")
    if p["status"] != "AUDIO_ACCEPTED" or s["status"] != "AUDIO_ACCEPTED":
        raise ValueError("Missing audio acceptance")
    data = runs / "data-quality"
    piper = data / PIPER / "audio-manifest.local.jsonl"
    supertonic = data / SUPERTONIC / "holdout-audio-manifest.local.jsonl"
    if (file_sha256(piper) != p["audio_manifest_sha256"]
            or file_sha256(supertonic) != s["hashes"]["holdout_audio_manifest_sha256"]):
        raise ValueError("Unexpected synthetic manifest")
    views = paired_views(read_jsonl(piper), read_jsonl(supertonic))
    splits, fingerprints = {}, {}
    seen = set()
    for style, rows in views.items():
        if len(rows) != 96:
            raise ValueError("Expected 96 holdout texts")
        folder = (piper.parent / "audio/final-16000" if style == "piper" else
                  supertonic.parent / "final-16000/synthetic_holdout" / style)
        name = f"synthetic-holdout-{style}"
        records = []
        for i, row in enumerate(rows):
            wav = folder / Path(row["audio_filepath"]).name
            info = validate_wav(wav, sample_rate=16000)
            if (info.sha256 != row["audio_sha256"] or info.sha256 in seen
                    or abs(info.duration_seconds - row["duration_seconds"]) > 0.000001):
                raise ValueError("Synthetic waveform mismatch")
            seen.add(info.sha256)
            records.append(StreamingRecord(f"{style}-{i}", str(wav), row["duration_seconds"], row["text"], i, row))
        splits[name] = records
        fingerprints[name] = {
            "manifest_sha256": file_sha256(piper if style == "piper" else supertonic),
            "ordered_content_sha256": public_manifest_hash([
                {k: row[k] for k in ("audio_sha256", "target_text_sha256")} for row in rows
            ]),
        }
    return splits, fingerprints


def aggregate(records: list[StreamingRecord], predictions: dict[str, str]) -> dict:
    metrics = metrics_for(records, predictions)
    counts = [raw_word_edit_counts(normalize_sl_asr_text(r.reference),
                                   normalize_sl_asr_text(predictions[r.sample_id])) for r in records]
    for key in ("substitutions", "deletions", "insertions"):
        metrics["normalized"][key] = sum(getattr(c, key) for c in counts)
    return metrics


def unified_command(script: Path, model: Path, manifest: Path, output: Path, seconds: list) -> list[str]:
    left, chunk, right = seconds
    return [
        sys.executable, str(script), f"model_path={model}", f"dataset_manifest={manifest}",
        f"output_filename={output}", "batch_size=1", "sort_by_duration=false", "target_lang=sl",
        "cuda=0", "compute_dtype=float32", "matmul_precision=highest", "calculate_wer=false",
        "simulated=false", "att_context_size_as_chunk=true", f"left_context_secs={left}",
        f"chunk_secs={chunk}", f"right_context_secs={right}",
    ]


def device_info() -> dict:
    if (os.getenv("CUDA_VISIBLE_DEVICES"), os.getenv("CUDA_DEVICE_ORDER"),
            os.getenv("NVIDIA_TF32_OVERRIDE")) != ("1", "PCI_BUS_ID", "0"):
        raise RuntimeError("Expected GPU 1 in PCI order with TF32 disabled")
    hardware = require_single_visible_cuda(allowed_name_fragments=["A100"])
    import torch

    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") != uuid.removeprefix("GPU-"):
        raise RuntimeError("Logical cuda:0 does not match physical GPU 1")
    return {**hardware.to_dict(), "torch": torch.__version__, "precision": "fp32", "tf32": False}


def main() -> None:
    config = read_json(CONFIG)
    diagnostic = config["repeatable_artur"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=config["models"])
    parser.add_argument("latency_ms", choices=config["latencies_ms"])
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--gate", choices=[*config["gates"], diagnostic["label"]], action="append")
    inputs.add_argument("--synthetic-holdout", action="store_true")
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    args = parser.parse_args()
    if args.synthetic_holdout and args.latency_ms != "320":
        parser.error("Synthetic diagnostic is fixed at 320 ms")
    runs = args.runs.resolve()
    model = config["models"][args.candidate]
    checkpoint = REPO_ROOT / "models/checkpoints" / model["filename"]
    if not checkpoint.is_file():
        raise SystemExit(f"ENVIRONMENT_BLOCKED missing {args.candidate} checkpoint")
    if file_sha256(checkpoint) != model["sha256"]:
        raise ValueError("Unexpected checkpoint")
    unified = args.candidate == "unified"
    nemo = REPO_ROOT / ".external" / ("Speech" if unified else "NeMo")
    revision = config["unified_revision" if unified else "cache_revision"]
    if git(nemo, "rev-parse", "HEAD") != revision or git(nemo, "status", "--porcelain", "-uno"):
        raise ValueError("Unexpected NeMo revision or tracked changes")
    commit = git(REPO_ROOT, "rev-parse", "HEAD")
    if git(REPO_ROOT, "status", "--porcelain", "-uno"):
        raise ValueError("Commit tracked changes before replay")
    import nemo as toolkit

    if Path(toolkit.__file__).resolve().parent.parent != nemo.resolve():
        raise RuntimeError("Use the pinned editable NeMo installation")
    context = config["latencies_ms"][args.latency_ms]
    gates = [] if args.synthetic_holdout else args.gate or config["gates"]
    if len(set(gates)) != len(gates):
        parser.error("Duplicate gate")
    splits, fingerprints = synthetic_splits(runs) if args.synthetic_holdout else ({}, {})
    for gate in gates:
        source = diagnostic["source"] if gate == diagnostic["label"] else gate
        meta = read_json(REPO_ROOT / "docs/evaluation-gates" / f"{source}.metadata.json")
        root = runs / "evaluation-gates" / gate
        if gate == diagnostic["label"]:
            root = runs / "repeatable" / source
            rebuilt = read_json(runs / "repeatable" / f"{source}.metadata.json")
            meta = repeatable_certificate(meta, rebuilt, diagnostic["ordered_content_sha256"])
        splits[gate] = verify_gate(root, meta)
        fingerprints[gate] = dict(manifest_sha256=file_sha256(root / "manifest.jsonl"),
                                  ordered_content_sha256=meta["public_metadata_hash"])
    records = [r for split in splits.values() for r in split]
    if len(set(r.sample_id for r in records)) != len(records):
        raise ValueError("Duplicate sample IDs")
    ensure_gpu_idle(physical_gpu_index="1", max_memory_mib=1024, max_utilization_percent=5)
    hardware = device_info()
    folder = runs / "comparison-v1" / args.candidate / args.latency_ms
    if args.synthetic_holdout:
        folder /= "paired-synthetic"
    if args.gate:
        folder /= "+".join(gates)
    folder.mkdir(parents=True, exist_ok=False)
    manifest = folder / "input.local.jsonl"
    write_nemo_manifest(manifest, make_batches(records, batch_size=1, bucketed=False))
    scripts = nemo / "examples/asr"
    if unified:
        output = folder / "buffered.local.jsonl"
        script = scripts / "asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py"
        command = unified_command(script, checkpoint, manifest, output, context["buffered_seconds"])
    else:
        script = scripts / "asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py"
        command = build_nemo_command(
            python_executable=Path(sys.executable), nemo_script=script, checkpoint=checkpoint,
            manifest=manifest, output_path=folder, batch_size=1, context=context["cache"],
        )
    execution = run_subprocess_with_monitor(
        command, env=os.environ.copy(), log_path=folder / "nemo.log",
        monitor_csv=folder / "gpu.local.csv", physical_gpu_index="1", monitor_interval_seconds=0.5,
    )
    if execution["exit_status"]:
        raise RuntimeError(f"NeMo replay {execution['status']}")
    if not unified:
        output = newest_streaming_output(folder)
    if any(not isinstance(row.get("pred_text"), str) for row in read_jsonl(output)):
        raise ValueError("Missing or invalid prediction text")
    predictions = parse_sentinel_predictions(output)
    validate_prediction_ids(predictions, records)
    wall = execution["wall_time_seconds"]
    seconds = sum(r.duration for r in records)
    report = {
        "candidate": args.candidate, "checkpoint": model, "hardware": hardware,
        "repository_commit": commit, "nemo_revision": revision,
        "config_sha256": file_sha256(CONFIG), "batch_size": 1, "duration_bucketing": False,
        "nominal_ms": int(args.latency_ms), "target_lang": "sl" if unified else "sl-SI",
        "context": {"buffered_seconds": context["buffered_seconds"]} if unified else {"cache": context["cache"]},
        "wall_seconds": wall, "audio_seconds": round(seconds, 6), "rtf": round(wall / seconds, 6),
        "peak_mib": execution["monitor"]["peak_memory_mib"] if execution["monitor"]["sample_count"] else None,
        "gates": {gate: {**fingerprints[gate], "rows": len(split),
                         **aggregate(split, {r.sample_id: predictions[r.sample_id] for r in split})}
                  for gate, split in splits.items()},
    }
    atomic_write_json(folder / "aggregate.json", report)
    print(f"Completed {args.candidate} at {args.latency_ms} ms, {len(records)} rows")


if __name__ == "__main__":
    main()
