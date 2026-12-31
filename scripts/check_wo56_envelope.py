"""CPU-only proof of the batch-size envelope for the locked WO0056 schedule."""
from __future__ import annotations

import argparse
import ast
import math
import os
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path


LENGTH_PRESERVING = {
    "procedural_room_impulse_response", "environmental_background_noise",
    "coloured_electrical_noise", "microphone_channel_filtering",
    "codec_sample_rate_simulation", "gain_dynamic_range_variation",
    "compound_realistic_condition",
}


def resampled_frames(frames: int, ratio: float) -> int:
    fraction = Fraction(float(ratio)).limit_denominator(1000)
    return (frames * fraction.numerator + fraction.denominator - 1) // fraction.denominator


def transformed_frame_bound(frames: int, profile: str, params: dict) -> int:
    """Match the pinned OTF transform's length math without materializing its audio."""
    if profile in LENGTH_PRESERVING:
        return frames
    if profile == "coupled_speed_pitch_resampling":
        return resampled_frames(frames, float(params["rate"]))
    if profile == "tempo_preserving_pitch":
        factor = float(params["tempo_factor"])
        # The pinned implementation selects 0.98 or 1.02 in this interval.
        return resampled_frames(frames, 1 / (0.98 if 0.98 < factor < 1.02 else factor))
    if profile == "mild_pitch_formant_vtlp_proxy":
        semitone_ratio = math.pow(2.0, float(params["pitch_semitones"]) / 12.0)
        pitched = resampled_frames(frames, 1 / semitone_ratio)
        return resampled_frames(pitched, frames / pitched)
    if profile == "timing_silence_variation":
        leading = round(16000 * float(params["leading_silence_seconds"]))
        trailing = round(16000 * float(params["trailing_silence_seconds"]))
        shift = round(16000 * float(params["time_shift_seconds"]))
        return frames + leading + trailing + max(shift, 0)
    raise ValueError(f"Unknown pinned OTF profile: {profile}")


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run envelope verification with CUDA hidden")
    import run_wo56 as runner
    from controlled_synthetic_inputs import Clip, canonical_sha, exposure_plan, git_head, json_rows
    from nemo.collections.asr.models import ASRModel
    from slaif_asr.corpus_v2_training import token_ids
    from slaif_asr.otf_augmentation_dataset import CleanAudioRecord, prepare_virtual_sample, virtual_augmentation_spec

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "eval-root", "nemo-root", "admission", "run-lock", "v5", "supplement", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    runner.trusted_sources(args)
    admission = runner.committed_json(args.admission)
    lock = runner.read_json(args.run_lock)
    if (lock["admission_sha256"] != runner.file_sha256(args.admission)
            or lock["plan_sha256"] != admission["plan_sha256"]):
        raise ValueError("Original lock and admission disagree")
    locked_inputs = admission["inputs"]
    if (runner.file_sha256(args.v5) != locked_inputs["v5"]["manifest_sha256"]
            or runner.file_sha256(args.supplement) != locked_inputs["supplement"]["supplement_manifest_sha256"]):
        raise ValueError("Envelope inputs differ from the committed manifests")

    def read_bank(path):
        return [Clip(r["source_key"], r["voice_style_id"], r["wave"], Path(r["audio_filepath"]),
                     r["audio_sha256"], r["text"], r["duration"], r["native_audio_sha256"])
                for r in json_rows(path)]

    plan = exposure_plan(read_bank(args.v5), read_bank(args.supplement))
    if runner.schedule_sha(plan) != lock["plan_sha256"]:
        raise ValueError("Envelope plan differs from the original lock")
    model = ASRModel.restore_from(str(args.checkpoint), map_location="cpu").eval()
    sizes = {text: len(token_ids(model, text)) for text in {c.text for row in plan for c in row}}
    tokenizer_sha = runner.hashlib.sha256(model.tokenizer.tokenizer.serialized_model_proto()).hexdigest()
    profiles = runner.read_json(runner.OTF / "configs/augmentation/scale200_transcript_preserving_v1.json")[
        "augmentation_profiles"
    ]
    max_frames = 0
    profile_counts: Counter = Counter()
    flagged = []
    first_failed_microbatch = None
    for r, row in enumerate(plan):
        for j, c in enumerate(row):
            record = CleanAudioRecord(c.key, c.voice, c.sha, c.audio, c.duration, c.text)
            spec = virtual_augmentation_spec(
                record, r * len(row) + j, profiles, corpus_id="sl-corpus-v5-scale8000-training-v1",
                augmentation_key="scale8000-otf-transcript-preserving-v1",
                algorithm_version="otf-transcript-preserving-v1",
            )
            # Full WAV verification already binds this duration to the header
            # within one microsecond, far below half a 16 kHz sample.
            frames = round(c.duration * 16000)
            bound = transformed_frame_bound(frames, spec.profile_id, spec.parameters)
            max_frames = max(max_frames, bound)
            profile_counts[spec.profile_id] += 1
            if bound > 320000 or sizes[c.text] > 128:
                if first_failed_microbatch is None:
                    first_failed_microbatch = (r, (j // 2) * 2)
                flagged.append({
                    "round": r + 1, "step_in_round": j // 8 + 1,
                    "frames_bound": bound, "tokens": sizes[c.text], "profile": spec.profile_id,
                })
    if first_failed_microbatch is None:
        raise ValueError("The original guard failure was not reproduced in the locked plan")
    # Replay the original batch guard on the exact failing microbatch. The
    # expected exception occurs before either tensor can be sent to a device.
    original_source = subprocess.check_output(
        ["git", "-C", str(runner.ROOT), "show", f"{admission['runner_revision']}:scripts/run_wo56.py"],
        text=True,
    )
    guard = next(node for node in ast.parse(original_source).body
                 if isinstance(node, ast.FunctionDef) and node.name == "prepare_batch")
    namespace = {"MAX_SAMPLES": 320000, "MAX_TOKENS": 128}
    exec(compile(ast.Module(body=[guard], type_ignores=[]), "<original WO0056 batch guard>", "exec"), namespace)
    import torch

    r, start = first_failed_microbatch
    pair = plan[r][start:start + 2]
    waves = [
        prepare_virtual_sample(
            CleanAudioRecord(c.key, c.voice, c.sha, c.audio, c.duration, c.text),
            r * len(plan[r]) + start + offset, profiles,
            corpus_id="sl-corpus-v5-scale8000-training-v1",
            augmentation_key="scale8000-otf-transcript-preserving-v1",
            algorithm_version="otf-transcript-preserving-v1",
        ).waveform for offset, c in enumerate(pair)
    ]
    try:
        namespace["prepare_batch"](model, waves, [c.text for c in pair], torch)
    except ValueError as error:
        if str(error) != "Prepared batch outside the readiness envelope":
            raise
        reproduced = str(error)
    else:
        raise ValueError("The original guard allowed the expected failing microbatch")
    proof = {
        "schema_version": "wo0056-envelope-proof-v1", "runner_revision": git_head(runner.ROOT),
        "parent_lock_sha256": canonical_sha(lock), "admission_sha256": lock["admission_sha256"],
        "plan_sha256": lock["plan_sha256"], "base_checkpoint_sha256": runner.BASE_SHA,
        "tokenizer_model_sha256": tokenizer_sha, "otf_revision": runner.OTF_REV,
        "profile_sha256": runner.PROFILE_SHA, "exposures_checked": sum(profile_counts.values()),
        "distinct_targets_checked": len(sizes), "profile_counts": dict(profile_counts),
        "max_target_tokens": max(sizes.values()), "max_transformed_frames_bound": max_frames,
        "original_envelope_violations": flagged,
        "reproduced_original_guard_failure": {
            "round": r + 1, "step_in_round": start // 8 + 1, "microbatch_in_round": start // 2 + 1,
            "message": reproduced, "target_tokens": [sizes[c.text] for c in pair],
        },
    }
    if (max_frames > runner.MAX_SAMPLES or max(sizes.values()) > runner.MAX_TOKENS):
        raise ValueError("The corrected guard does not cover the full locked schedule")
    runner.atomic_write_json(args.output, proof)
    print(f"CPU envelope verified across {proof['exposures_checked']} exposures.")


if __name__ == "__main__":
    main()
