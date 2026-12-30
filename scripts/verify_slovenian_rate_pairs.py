"""Recheck a private copy of WO 0053 audio and bind paths to this machine."""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from scripts.build_slovenian_rate_pairs import CERTS, QUALITY, SPEEDS, assign_styles, problems, require_digest
from slaif_asr.acoustic_quality import read_audio_stats
from slaif_asr.config import REPO_ROOT
from slaif_asr.data_quality import atomic_write_jsonl, load_json, load_jsonl, sha256_file, sha256_text

RECEIPT = REPO_ROOT / "docs/data-reports/0053-v4-rate-pairs.json"


def verify_file(task):
    path, row, policy = task
    stats = read_audio_stats(path)
    if (stats.sha256 != row["audio_sha256"] or problems(stats, policy)
            or round(stats.duration_seconds, 6) != row["duration"]
            or any(row[field] != value for field, value in asdict(stats).items())):
        raise ValueError("Audio does not match the recorded waveform checks")
    return str(path)


def index_pairs(rows, plan):
    expected = {r["candidate_id"]: (r, style) for r, style in plan}
    pairs = {}
    seen = set()
    for row in rows:
        key, rate = row["candidate_id"], row["rate"]
        pair = pairs.setdefault(key, {})
        source, style = expected[key]
        if (row["voice"] != style or rate not in SPEEDS or row["speed"] != SPEEDS[rate]
                or row["partition_role"] != "selected_training" or row["source_type"] != "synthetic_tts"
                or row["text"] != source["target_text"] or row["target_text_sha256"] != sha256_text(row["text"])
                or any(row[k] != source[k] for k in ("source_id", "source_family_id", "utterance_family_id", "domain"))
                or row["audio_sha256"] in seen or rate in pair):
            raise ValueError("Unverified candidate or duplicate recording")
        seen.add(row["audio_sha256"])
        pair[rate] = row
    if not pairs or any(set(pair) != set(SPEEDS) or pair["deliberate"]["frames"] <= pair["brisk"]["frames"]
                        for pair in pairs.values()):
        raise ValueError("Missing or inverted pair")
    return pairs


def review_order(pairs):
    """Interleave groups and voices, avoiding the length-sorted synthesis order."""
    cells = defaultdict(list)
    for key, pair in pairs.items():
        row = pair["deliberate"]
        cells[row["source_family_id"], row["voice"]].append((sha256_text(key), pair))
    for cell in cells.values():
        cell.sort(key=lambda item: item[0], reverse=True)
    while cells:
        for key in sorted(cells):
            yield cells[key].pop()[1]
            if not cells[key]:
                del cells[key]


def write_review(path, pairs):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["text", "voice", *SPEEDS, "both_match_text", "pronunciation", "notes"])
        for pair in review_order(pairs):
            row = pair["deliberate"]
            text = row["text"]
            if text.lstrip().startswith(("=", "+", "-", "@")):
                text = "'" + text
            writer.writerow([text, row["voice"], *(pair[r]["audio_filepath"] for r in SPEEDS), "", "", ""])


def verify(bank: Path, source: Path):
    bank = bank.resolve()
    receipt = load_json(RECEIPT)
    cert = load_json(CERTS / "sl-corpus-v4-gams-16000-text-v1.json")
    require_digest(source, cert["fixed_text_sha256"])
    require_digest(QUALITY, receipt["quality_config_sha256"])
    policy = load_json(QUALITY)
    original = bank / "candidates.local.jsonl"
    require_digest(original, receipt["manifest_sha256"])
    rows = load_jsonl(original)
    pairs = index_pairs(rows, assign_styles(load_jsonl(source)))
    if (receipt["smoke"] or len(rows) != receipt["retained"]
            or len(pairs) + receipt["excluded_pairs"] != 16000):
        raise ValueError("Invalid production counts")
    tasks = []
    for row in rows:
        wav = bank / "audio" / row["rate"] / row["voice"] / (sha256_text(row["candidate_id"]) + ".wav")
        if not wav.resolve().is_relative_to(bank):
            raise ValueError("Audio path outside private bank")
        tasks.append((wav, row, policy))
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as workers:
        for row, path in zip(rows, workers.map(verify_file, tasks, chunksize=48), strict=True):
            row["audio_filepath"] = path
            del row["native_audio_filepath"]
    localized = bank / "verified.local.jsonl"
    review = bank / "listen.local.tsv"
    if localized.exists() or review.exists():
        raise FileExistsError("Preserve the previous review and verified manifest")
    write_review(review, pairs)
    atomic_write_jsonl(localized, rows)
    print(f"Verified {len(rows)} recordings and {len(pairs)} text pairs, SHA256 {sha256_file(localized)}")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    verify(args.bank, args.source)
