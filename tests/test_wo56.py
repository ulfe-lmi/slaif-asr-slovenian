from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from controlled_synthetic_inputs import (
    Clip, VOICES, audit_sample, check_holdout_independence, exposure_plan,
    read_clips, select_probe_shape,
)
from run_wo56 import BASE_SHA, EVAL_REV, GATES, NEMO_REV, verified_base_report


def fixture_clip(key: str, voice: str, wave_index: int, duration: float = 1) -> Clip:
    identifier = f"{key}:{voice}:{wave_index}"
    return Clip(key, voice, wave_index, Path(f"{identifier}.wav"), identifier,
                "Preizkus.", duration, f"native:{identifier}")


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.base = [
            fixture_clip(str(i), VOICES[(i + wave_index) % 8], wave_index, 1 + i / 32)
            for wave_index in (1, 2) for i in range(32)
        ]

    def test_wave_schedule_independent_of_manifest_order(self):
        plan = exposure_plan(self.base, round_size=8)
        self.assertEqual(plan, exposure_plan(self.base[::-1], round_size=8))
        self.assertEqual([len(batch) for batch in plan], [8] * 8)
        self.assertEqual(set(sum(plan, [])), set(self.base))
        self.assertEqual([batch[0].wave for batch in plan], [1] * 4 + [2] * 4)

    def test_supplement_spreads_every_text_across_all_rounds(self):
        supplement = [
            fixture_clip(f"extra-{i}", voice, 1 if voice.startswith("F") else 2, 1 + i / 8)
            for i in range(8) for voice in VOICES
        ]
        with patch("controlled_synthetic_inputs.SUPPLEMENT_ROWS", 8):
            plan = exposure_plan(self.base, supplement, round_size=8)
        self.assertEqual([len(batch) for batch in plan], [16] * 8)
        self.assertEqual(set(sum(plan, [])), set(self.base + supplement))
        for batch in plan:
            self.assertEqual({clip.key for clip in batch if clip.key.startswith("extra-")},
                             {f"extra-{i}" for i in range(8)})

    def test_audit_fixed_voice_and_quartile_coverage(self):
        clips = [fixture_clip(f"clip-{i}", voice, 1, duration=i + 1)
                 for voice in VOICES for i in range(48)]
        sample = audit_sample(clips)
        self.assertEqual(sample, audit_sample(list(reversed(clips))))
        for voice in VOICES:
            for quartile in range(4):
                self.assertEqual(sum(clip.voice == voice and quartile * 12 < clip.duration
                                     <= (quartile + 1) * 12 for clip in sample), 8)

    def test_only_oom_can_change_physical_batch(self):
        passed = {"batch": 2, "status": "PASSED", "recovery_verified": True}
        self.assertEqual(select_probe_shape([passed]), 2)
        fallback = {"batch": 1, "status": "PASSED", "recovery_verified": True}
        self.assertEqual(select_probe_shape([{"batch": 2, "status": "CUDA_OOM"}, fallback]), 1)
        for attempts in ([fallback], [{**passed, "recovery_verified": False}],
                         [{"batch": 2, "status": "FAILED"}, fallback]):
            with self.subTest(attempts=attempts), self.assertRaises(ValueError):
                select_probe_shape(attempts)

    def test_optional_null_family_is_not_an_overlap(self):
        training = [{"target_text": "Danes dežuje.", "template_family_id": None}]
        holdout = [{"target_text": "Otroci berejo.", "template_family_id": None}]
        check_holdout_independence(training, holdout)
        with self.assertRaises(ValueError):
            check_holdout_independence(training, [{"target_text": "DANES DEŽUJE!"}])


class ManifestTests(unittest.TestCase):
    def test_supplement_uses_female_first_and_male_second_and_rejects_digest_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            originals = [{"candidate_id": str(i), "target_text": f"Preizkus {i}."} for i in range(794)]
            text = root / "text.jsonl"
            text.write_text("".join(json.dumps(row) + "\n" for row in originals))
            original = min(originals, key=lambda row: hashlib.sha256(
                f"wo55:{row['candidate_id']}".encode()).hexdigest())
            rows = []
            for index, voice in enumerate(VOICES):
                files = []
                for waveform_kind in ("final", "native"):
                    path = root / f"{voice}-{waveform_kind}.wav"
                    with wave.open(str(path), "wb") as stream:
                        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                        offset = 1 if waveform_kind == "final" else 10
                        stream.writeframes(bytes((index + offset, 0)) * 160)
                    files.append((path, hashlib.sha256(path.read_bytes()).hexdigest()))
                (final, final_sha), (native, native_sha) = files
                key = original["candidate_id"]
                rows.append(dict(source_key=key, clip_id=f"{key}:{voice}", wave=1 if index < 4 else 2,
                                 voice_style_id=voice, lang="sl", duration=0.01,
                                 partition_role="selected_training", text=original["target_text"],
                                 audio_filepath=str(final), audio_sha256=final_sha,
                                 native_audio_filepath=str(native), native_audio_sha256=native_sha))
            manifest = root / "manifest.jsonl"

            def check():
                manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
                return read_clips(manifest, text, rows=1, supplemental=True)

            clips, accepted = check()
            self.assertEqual(len(clips), 8)
            self.assertEqual(accepted, [original])
            rows[0]["wave"] = 2
            with self.assertRaisesRegex(ValueError, "Supplement requires"):
                check()
            rows[0]["wave"] = 1
            rows[0]["native_audio_sha256"] = rows[1]["native_audio_sha256"]
            with self.assertRaisesRegex(ValueError, "native waveform"):
                check()


class BaseEvidenceTests(unittest.TestCase):
    def test_reuse_requires_the_same_protocol_and_canonical_content(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "aggregate.json"
            identities = {gate: {"rows": count, "ordered_content_sha256": gate}
                          for gate, count in GATES.items()}
            payload = dict(candidate="base", checkpoint={"sha256": BASE_SHA},
                           repository_commit=EVAL_REV, nemo_revision=NEMO_REV,
                           context={"cache": [56, 3]}, batch_size=1, duration_bucketing=False,
                           target_lang="sl-SI", hardware={"precision": "fp32", "tf32": False},
                           gates=identities)
            report.write_text(json.dumps(payload))
            self.assertEqual(verified_base_report(report, identities), payload)
            report.write_text(json.dumps({**payload, "batch_size": 8}))
            with self.assertRaises(ValueError):
                verified_base_report(report, identities)
            report.write_text(json.dumps(payload))
            changed = {gate: {**identity, "ordered_content_sha256": "wrong"}
                       for gate, identity in identities.items()}
            with self.assertRaises(ValueError):
                verified_base_report(report, changed)


if __name__ == "__main__":
    unittest.main()
