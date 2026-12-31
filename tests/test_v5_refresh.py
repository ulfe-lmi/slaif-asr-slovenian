from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace
import wave
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_v5_refresh as refresh
from slaif_asr.acoustic_quality import read_audio_stats


def fixture():
    return [
        {"candidate_id": f"synthetic-{index}", "source_family_id": f"group-{index // 8}",
         "template_family_id": f"template-{index}", "utterance_family_id": f"utterance-{index}",
         "target_text": "Preizkus domačega govora."}
        for index in range(32)
    ]


def reviewed_clips(rows):
    records = []
    for wave in (1, 2):
        for index, batch in refresh.plan_batches(rows, wave):
            digest, seed = refresh.batch_identity(wave, index, batch)
            for row, voice in batch:
                clip = refresh.clip_fields(row, voice, wave, index, digest, seed)
                clip["audio_sha256"] = f"final-{clip['clip_id']}"
                clip["native_audio_sha256"] = f"native-{clip['clip_id']}"
                records.append(clip)
    return records


class V5RefreshTest(unittest.TestCase):
    def test_wave_assignments_are_stable_balanced_and_complementary(self):
        rows = fixture()
        clips = reviewed_clips(rows)
        self.assertEqual(clips, reviewed_clips(list(reversed(rows))))
        for wave in (1, 2):
            wave_clips = [clip for clip in clips if clip["wave"] == wave]
            self.assertEqual(Counter(clip["voice_style_id"] for clip in wave_clips),
                             {voice: 4 for voice in refresh.STYLES})
        with patch.object(refresh, "ROWS", len(rows)):
            self.assertEqual(refresh.verify_collection(clips)["2"]["F1"], 4)
        self.assertNotEqual(clips[0]["seed"], clips[32]["seed"])

    def test_validation_rejects_duplicate_audio_missing_clips_and_same_series_pairs(self):
        rows = fixture()
        clips = reviewed_clips(rows)
        with patch.object(refresh, "ROWS", len(rows)):
            with self.assertRaisesRegex(ValueError, "unbalanced"):
                refresh.verify_collection(clips[:-1])
            bad = [dict(clip) for clip in clips]
            bad[-1]["audio_sha256"] = bad[0]["audio_sha256"]
            with self.assertRaisesRegex(ValueError, "Duplicate audio"):
                refresh.verify_collection(bad)
            bad = [dict(clip) for clip in clips]
            female = next(clip for clip in bad[32:] if clip["voice_style_id"].startswith("F"))
            male = next(clip for clip in bad[32:] if clip["voice_style_id"].startswith("M"))
            female["voice_style_id"], male["voice_style_id"] = male["voice_style_id"], female["voice_style_id"]
            with self.assertRaisesRegex(ValueError, "Invalid source pair"):
                refresh.verify_collection(bad)

    def test_tail_switches_earlier_for_long_text(self):
        rows = fixture() * 4
        rows[-1] = {**rows[-1], "target_text": "x" * 161}
        batches = refresh.plan_batches(rows, 1)
        head, tail = refresh.stage_sets(batches)
        self.assertEqual(len(head), 3)
        self.assertEqual(len(tail), 1)
        self.assertEqual(head + tail, batches)

    def test_gpu_binding_fails_before_invoking_nvidia_smi(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}):
            with patch.object(refresh.subprocess, "check_output") as command:
                with self.assertRaisesRegex(ValueError, "GPU 1"):
                    refresh.physical_uuid()
                command.assert_not_called()

    def test_gpu_binding_reads_only_physical_one_uuid(self):
        expected = "GPU-12345678-1234-1234-1234-123456789abc"
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}):
            with patch.object(refresh.subprocess, "check_output", return_value=expected + "\n") as command:
                self.assertEqual(refresh.physical_uuid(), expected)
                command.assert_called_once_with(
                    ["nvidia-smi", "-i", "1", "--query-gpu=uuid", "--format=csv,noheader"], text=True
                )

    def test_reused_final_stats_and_native_header_match_full_read(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "native.wav"
            with wave.open(str(target), "wb") as stream:
                stream.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                stream.writeframes(b"\x10\x07\xf0\xf8" * 4410)
            original = read_audio_stats(target)
            self.assertEqual(refresh.native_header(target), original.frames)
            self.assertEqual(refresh.sha256_file(target), original.sha256)
            cached = SimpleNamespace(**asdict(original))
            self.assertEqual(vars(cached), vars(read_audio_stats(target)))
            target.write_bytes(target.read_bytes()[:-2])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                refresh.native_header(target)

    def test_input_mode_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "manifest"
            target.touch(mode=0o600)
            refresh.private_path(target, 0o600)
            target.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "permissions"):
                refresh.private_path(target, 0o600)
            link = Path(folder) / "link"
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "permissions"):
                refresh.private_path(link, 0o600)


if __name__ == "__main__":
    unittest.main()
