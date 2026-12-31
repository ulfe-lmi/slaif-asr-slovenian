"""CPU verification and fixed scheduling for WO0056."""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import random
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterator

from slaif_asr.batched_streaming import file_sha256
from slaif_asr.data_quality import number_masked_form, surface_form
from slaif_asr.tts import WavInfo, validate_wav

CORPUS_SHA = "e76e55ffd12cfa0000a27579566f0a0604a49376a993027663c082cbefd1aadd"
OTF_REV = "a7597b683530bdf0307756610730aafd79d0e479"
EVAL_REV = "7fd3594041b13443d202262562b260d64dc8902d"
PROFILE_SHA = "ee93dce63a0b5f47b4bc2426d932fe04ccc4a161e13d40349578afabe4fdce40"
VOICES = tuple(f"{gender}{number}" for gender in "FM" for number in range(1, 5))
SEED = 1234
ORIGINAL_ROWS = 64_000
PROJECTED_ROWS = 32_000
ROUNDS = 8
ROUND_SIZE = 16_000
BATCH = 8
PROBE_SHAPES = (2, 1)
SUPPLEMENT_ROWS = 792
WAV_VERIFY_WORKERS = 8
WAV_VERIFY_BLOCK = 256


@dataclass(frozen=True)
class Clip:
    key: str
    voice: str
    wave: int
    audio: Path
    sha: str
    text: str
    duration: float
    native_sha: str = ""


def canonical_sha(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def json_rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def git_head(root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def require_clean_pin(root: Path, revision: str) -> None:
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"]
    )
    if git_head(root) != revision or status:
        raise ValueError("Pinned source checkout is not clean at its required revision")


def committed_json(path: Path) -> dict:
    checked = path.resolve(strict=True)
    root = Path(subprocess.check_output(
        ["git", "-C", str(checked.parent), "rev-parse", "--show-toplevel"], text=True,
    ).strip())
    committed = subprocess.check_output(
        ["git", "-C", str(root), "show", f"HEAD:{checked.relative_to(root)}"]
    )
    if committed != checked.read_bytes():
        raise ValueError("Certificate must match its committed bytes")
    return json.loads(committed)


def verify_projection(original: Path, membership: Path, text: Path) -> tuple[int, dict]:
    if file_sha256(original) != CORPUS_SHA:
        raise ValueError("Original v5 source hash mismatch")
    originals = list(json_rows(original))
    originals_by_id = {row["candidate_id"]: row for row in originals}
    entries = list(json_rows(membership))
    dispositions = {row["candidate_id"]: row["disposition"] for row in entries}
    if (len(originals) != ORIGINAL_ROWS or len(originals_by_id) != ORIGINAL_ROWS
            or len(entries) != ORIGINAL_ROWS or dispositions.keys() != originals_by_id.keys()
            or set(dispositions.values()) != {"SELECTED", "EXCLUDED"}):
        raise ValueError("Membership must give one quarantine/selection decision per original")
    reviewed = {key for key, decision in dispositions.items() if decision == "SELECTED"}
    projected = list(json_rows(text))
    retained_ids = {row["candidate_id"] for row in projected}
    count = len(reviewed)
    if (count != PROJECTED_ROWS or len(projected) != count or retained_ids != reviewed
            or any(row != originals_by_id[row["candidate_id"]] for row in projected)):
        raise ValueError("Projected membership, content or size differs from the original minus exclusions")
    if any(row["disposition"] == "SELECTED" and "blind_review" in row.get("reasons", []) for row in entries):
        raise ValueError("Projection retains a quarantined blind-review row")
    projected_sha = file_sha256(text)
    return count, {"original_text_sha256": CORPUS_SHA, "membership_sha256": file_sha256(membership),
                   "projected_text_sha256": projected_sha, "projected_rows": count}


def validate_wo55(certificate: dict, manifest: Path, text_validation: Path, projection: dict,
                   selection: Path, original_review: Path, selected_review: Path) -> None:
    required = {
        "schema_version": "1.0", "work_order": "0055", "scope": "DIAGNOSTIC_ONLY",
        "audio_status": "STAGE9_PASSED", "training_work_order": "0056",
        "internal_only": True, "training_authorized": False, "training_eligible": False,
        "pronunciation_review": "PENDING",
    }
    if any(type(certificate.get(key)) is not type(expected) or certificate[key] != expected
           for key, expected in required.items()):
        raise ValueError("Unexpected WO0055 certificate status")
    if certificate.get("stage9", {}).get("status") != "PASSED" or certificate["stage9"].get("outlier_count") != 0:
        raise ValueError("Missing WO0055 Stage 9 evidence")
    expected_review = "074445cd15911e78c2f14106df951cef395d903927d5948c5ce30afef82d9551"
    count = projection["projected_rows"]
    choice = json.loads(selection.read_bytes())
    selection_sha = file_sha256(selection)
    selected_review_sha = file_sha256(selected_review)
    if (certificate["input_sha256"].get("fixed-combined-training-text.local.jsonl") != CORPUS_SHA
            or certificate["input_sha256"].get("whole-file-text-decisions.local.jsonl") != expected_review
            or file_sha256(original_review) != expected_review
            or choice.get("original_review_sha256") != expected_review
            or choice.get("source_sha256") != CORPUS_SHA
            or certificate.get("selection_sha256") != selection_sha
            or certificate.get("selected_sha256") != projection["projected_text_sha256"]
            or choice.get("selected-training.local.jsonl_sha256") != projection["projected_text_sha256"]
            or certificate.get("membership_sha256") != projection["membership_sha256"]
            or choice.get("membership_sha256") != projection["membership_sha256"]
            or certificate.get("selected_human_review_sha256") != selected_review_sha
            or choice.get("original-reviews-subset.local.jsonl_sha256") != selected_review_sha
            or certificate.get("selector_revision") != choice.get("selector_revision")
            or choice.get("viable_selected_rows") != count
            or (certificate.get("semantic_rows"), certificate.get("holdout_rows"), certificate.get("audio_rows"),
                certificate.get("clips_per_wave")) != (count, 96, 4 * count, 2 * count)):
        raise ValueError("WO0055 certificate does not bind the unchanged curated text and reviews")
    report = json.loads(text_validation.read_bytes())
    if (report.get("corpus_id") != "wo0055-32000-base-official"
            or report.get("repository_revision") != certificate["selector_revision"]
            or certificate["canonical_text_validation_sha256"].get("base") != file_sha256(text_validation)
            or certificate["canonical_text_validation_sha256"].get("joint") is None
            or certificate.get("text_validation_sha256") != file_sha256(text_validation)
            or file_sha256(manifest) != certificate.get("manifest_sha256")):
        raise ValueError("WO0055 source or manifest hash mismatch")
    for field in ("repository_revision", "selector_revision", "model_revision", "asset_tree_sha256"):
        value = certificate.get(field)
        length = 64 if field.endswith("sha256") else 40
        if not isinstance(value, str) or len(value) != length or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Missing WO0055 revision or asset identity")


def inspect_waveform_pair(paths: tuple[str, str]) -> tuple[Path, WavInfo, str]:
    path, native = map(Path, paths)
    if not path.is_absolute():
        raise ValueError("Training audio path must be absolute")
    path = path.resolve(strict=True)
    info = validate_wav(path, sample_rate=16_000)
    if not native.is_absolute() or not native.is_file():
        raise ValueError("Expected complete native audio evidence")
    return path, info, file_sha256(native)


def verified_waveform_rows(manifest: Path, workers: int) -> Iterator[tuple[dict, tuple[Path, WavInfo, str]]]:
    if not 1 <= workers <= WAV_VERIFY_WORKERS:
        raise ValueError("Invalid CPU WAV verification worker count")
    if workers == 1:
        for row in json_rows(manifest):
            yield row, inspect_waveform_pair((row["audio_filepath"], row["native_audio_filepath"]))
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        # Keep memory and queued work bounded. map yields in manifest order,
        # regardless of which worker finishes a waveform first.
        entries = json_rows(manifest)
        while block := tuple(islice(entries, WAV_VERIFY_BLOCK)):
            paths = ((row["audio_filepath"], row["native_audio_filepath"]) for row in block)
            yield from zip(block, pool.map(inspect_waveform_pair, paths, chunksize=4), strict=True)


def read_clips(manifest: Path, text: Path, *, rows: int = PROJECTED_ROWS,
               supplemental: bool = False, workers: int = WAV_VERIFY_WORKERS) -> tuple[list[Clip], list[dict]]:
    originals = list(json_rows(text))
    by_key = {row["candidate_id"]: row for row in originals}
    if supplemental:
        if len(originals) != 794 or len(by_key) != 794:
            raise ValueError("Supplement requires the complete approved 794-row source")
        keys = sorted(by_key, key=lambda key: hashlib.sha256(f"wo55:{key}".encode()).hexdigest())[:rows]
        by_key = {key: by_key[key] for key in keys}
        originals = list(by_key.values())
    if len(originals) != rows or len(by_key) != rows:
        raise ValueError("Invalid v5 text membership")
    waves: dict[tuple[str, int], set[str]] = {}
    per_wave = 4 if supplemental else 2
    balance: Counter = Counter()
    seen_audio: set[Path] = set()
    seen_hashes: set[str] = set()
    seen_native: set[str] = set()
    clips = []
    for row, (path, info, native_sha) in verified_waveform_rows(manifest, workers):
        key, wave, voice = row["source_key"], row["wave"], row["voice_style_id"]
        source = by_key.get(key)
        if (source is None or type(wave) is not int or wave not in (1, 2) or voice not in VOICES
                or row["clip_id"] != f"{key}:{voice}"
                or row["text"] != source["target_text"] or row["lang"] != "sl"
                or row["partition_role"] != "selected_training"):
            raise ValueError("Invalid training clip identity, partition or transcript")
        if supplemental and voice[0] != ("F" if wave == 1 else "M"):
            raise ValueError("Supplement requires F1–F4 in wave 1 and M1–M4 in wave 2")
        if native_sha != row["native_audio_sha256"] or native_sha in seen_native:
            raise ValueError("Invalid or repeated native waveform")
        duration = row["duration"]
        if (type(duration) not in (float, int) or not math.isfinite(duration) or duration <= 0
                or abs(duration - info.duration_seconds) > 0.000001
                or info.sha256 != row["audio_sha256"] or path in seen_audio or info.sha256 in seen_hashes):
            raise ValueError("Invalid or repeated training waveform")
        styles = waves.setdefault((key, wave), set())
        if voice in styles:
            raise ValueError("Repeated voice for one source and wave")
        styles.add(voice)
        balance[wave, voice] += 1
        seen_audio.add(path)
        seen_hashes.add(info.sha256)
        seen_native.add(native_sha)
        clips.append(Clip(key, voice, wave, path, info.sha256, row["text"], duration, native_sha))
    if len(clips) != 2 * per_wave * rows or any(
        len(waves.get((key, 1), ())) != per_wave or len(waves.get((key, 2), ())) != per_wave
        or waves[key, 1] & waves[key, 2]
        or (not supplemental and any({style[0] for style in waves[key, wave]} != {"F", "M"}
                                     for wave in (1, 2)))
        for key in by_key
    ):
        raise ValueError("Expected two complete waves with distinct voices")
    expected = {(wave, voice): rows if supplemental else 2 * rows // len(VOICES)
                for wave in (1, 2) for voice in VOICES
                if not supplemental or voice[0] == ("F" if wave == 1 else "M")}
    if balance != Counter(expected):
        raise ValueError("Training wave voice counts are unbalanced")
    return clips, originals


def check_holdout_independence(training: list[dict], holdout: list[dict]) -> None:
    for field in ("candidate_id", "source_id", "source_family_id", "utterance_family_id", "template_family_id"):
        if ({row[field] for row in training if row.get(field)}
                & {row[field] for row in holdout if row.get(field)}):
            raise ValueError("Training and holdout identity or family overlap")
    for normalize in (surface_form, number_masked_form):
        if ({normalize(row["target_text"]) for row in training}
                & {normalize(row["target_text"]) for row in holdout}):
            raise ValueError("Training and holdout text overlap")


def exposure_plan(clips: list[Clip], supplement: list[Clip] = (), *, round_size: int = ROUND_SIZE) -> list[list[Clip]]:
    if round_size % BATCH or len(clips) != ROUNDS * round_size:
        raise ValueError("Invalid exposure count")
    extras: list[list[Clip]] = [[] for _ in range(ROUNDS)]
    if supplement:
        by_wave: dict[tuple[int, str], list[Clip]] = {}
        for clip in supplement:
            by_wave.setdefault((clip.wave, clip.key), []).append(clip)
        for (wave, key), members in sorted(by_wave.items()):
            if wave not in (1, 2) or len(members) != 4:
                raise ValueError("Incomplete supplement wave")
            ordered = sorted(members, key=lambda clip: clip.voice)
            random.Random(f"{SEED}:{wave}:{key}").shuffle(ordered)
            for offset, clip in enumerate(ordered):
                extras[(wave - 1) * 4 + offset].append(clip)
        if any(len(group) != SUPPLEMENT_ROWS for group in extras):
            raise ValueError("Invalid supplemental exposure count")
    result = []
    for wave in (1, 2):
        pairs: dict[str, dict[str, Clip]] = {}
        for clip in clips:
            if clip.wave != wave:
                continue
            styles = pairs.setdefault(clip.key, {})
            gender = clip.voice[0]
            if gender not in {"F", "M"} or gender in styles:
                raise ValueError("Invalid v5 female/male clip pairing")
            styles[gender] = clip
        if len(pairs) != 2 * round_size or any(pair.keys() != {"F", "M"} for pair in pairs.values()):
            raise ValueError("Incomplete v5 wave")
        keys = sorted(pairs)
        random.Random(SEED + wave).shuffle(keys)
        assignments: list[list[Clip]] = [[] for _ in range(4)]
        for index, key in enumerate(keys):
            slot = index // (round_size // 2)
            assignments[slot].append(pairs[key]["F"])
            assignments[(slot + 1) % 4].append(pairs[key]["M"])
        for assigned in assignments:
            if len(assigned) != round_size or len({clip.key for clip in assigned}) != round_size:
                raise ValueError("A round repeats or omits v5 membership")
            ordered = sorted(assigned + extras[len(result)], key=lambda clip: clip.duration)
            groups = [ordered[i:i + BATCH] for i in range(0, len(ordered), BATCH)]
            rng = random.Random(SEED + len(result))
            rng.shuffle(groups)
            for group in groups:
                rng.shuffle(group)
            result.append([clip for group in groups for clip in group])
    return result


def audit_sample(clips: list[Clip]) -> list[Clip]:
    sample = []
    for voice in VOICES:
        ordered = sorted((c for c in clips if c.voice == voice), key=lambda c: (c.duration, c.key))
        for quartile in range(4):
            start = len(ordered) * quartile // 4
            end = len(ordered) * (quartile + 1) // 4
            sample.extend(random.Random(SEED + quartile).sample(ordered[start:end], 8))
    return sample


def select_probe_shape(attempts: list[dict]) -> int:
    if not attempts or len(attempts) > len(PROBE_SHAPES):
        raise ValueError("Missing or invalid readiness attempts")
    for shape, attempt in zip(PROBE_SHAPES, attempts):
        last = attempt is attempts[-1]
        if attempt.get("batch") != shape or attempt.get("status") != ("PASSED" if last else "CUDA_OOM"):
            raise ValueError("Readiness fallback is permitted only after CUDA OOM")
    if attempts[-1].get("recovery_verified") is not True:
        raise ValueError("Readiness did not verify recovery")
    return attempts[-1]["batch"]
