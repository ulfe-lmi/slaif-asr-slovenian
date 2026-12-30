import csv
import tempfile
import unittest
import wave
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from scripts import build_slovenian_rate_pairs as pairs
from scripts import verify_slovenian_rate_pairs as verify
from slaif_asr.data_quality import load_json, sha256_text


def example(i):
    return dict(candidate_id=f"fixture-{i}", spoken_text="Dober dan.", target_text="Dober dan.",
                partition_role="selected_training", source_family_id="family", source_id="source",
                utterance_family_id=f"group-{i}", domain="fixture", generation={})


def recording(label):
    frames = 32000 if label == "deliberate" else 24000
    return dict(candidate_id="fixture-0", rate=label, speed=pairs.SPEEDS[label], voice="M1",
                audio_filepath=label, audio_sha256=label, sha256=label, sample_rate=16000, frames=frames,
                channels=1, sample_width=2, duration_seconds=frames/16000, peak_ratio=0.51, rms_ratio=0.05,
                active_frame_fraction=0.6, clipping_fraction=0, leading_silence_seconds=0.1,
                trailing_silence_seconds=0.1, target_text_sha256=sha256_text("Dober dan."))


class RatePairTests(unittest.TestCase):
    def setUp(self):
        self.plan = [(example(0), "M1")]
        self.outputs = [recording(label) for label in pairs.SPEEDS]
        self.policy = load_json(pairs.QUALITY)

    def test_hash_order_and_balance(self):
        rows = [example(i) for i in range(400)]
        planned = pairs.assign_styles(rows)
        self.assertEqual(pairs.assign_styles(rows[::-1]), planned)
        self.assertEqual(pairs.Counter(v for _, v in planned), {v: 50 for v in pairs.st.TRAINING_STYLES})

    def test_complement_preserves_text_balance_and_changes_every_voice(self):
        plan = pairs.assign_styles([example(i) for i in range(400)])
        other = pairs.complementary(plan)
        self.assertEqual(pairs.complementary(other), plan)
        self.assertTrue(all(a == b and v != w for (a, v), (b, w) in zip(plan, other, strict=True)))
        self.assertEqual(pairs.Counter(v for _, v in other), {v: 50 for v in pairs.st.TRAINING_STYLES})

    def test_worker_count_preserves_all_batches_and_indices(self):
        batches = pairs.numbered_batches(list(range(16000)))
        for count in (1, 2, 4, 8):
            shards = pairs.split_batches(batches, count)
            self.assertEqual(len(shards), count)
            self.assertEqual(sorted(batch for shard in shards for batch in shard), batches)
        with self.assertRaises(ValueError):
            pairs.split_batches(batches, 16)
        with self.assertRaises(ValueError):
            pairs.numbered_batches(list(range(31)))

    def test_benchmark_checks_both_hashes_seed_and_membership(self):
        rows = [dict(r, native_audio_sha256="native", batch=1, batch_sha256="batch", seed=5)
                for r in self.outputs]
        self.assertFalse(any(pairs.compare_outputs(rows[::-1], rows).values()))
        for field in ("native_audio_sha256", "audio_sha256"):
            altered = [{**rows[0], field: "other"}, rows[1]]
            self.assertEqual(pairs.compare_outputs(altered, rows)[field + "_mismatches"], 1)
        for altered in ([rows[0]], [rows[1], rows[1]], [dict(rows[0], seed=2), rows[1]]):
            with self.assertRaises(ValueError):
                pairs.compare_outputs(altered, rows)

    def test_unbalanced_or_nontraining_inputs_fail_closed(self):
        rows = [example(i) for i in range(8)]
        for changes in (dict(partition_role="synthetic_holdout"), dict(target_text="Changed"),
                        dict(candidate_id=rows[1]["candidate_id"]), dict(source_family_id="other")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                pairs.assign_styles([{**rows[0], **changes}, *rows[1:]])

    def test_transcript_and_family_preserved(self):
        accepted, failed = pairs.screen_pairs(self.plan, self.outputs, set(), self.policy)
        self.assertEqual(failed, [])
        self.assertEqual(len(accepted), 2)
        for row in accepted:
            self.assertEqual(row["text"], "Dober dan.")
            self.assertEqual(row["utterance_family_id"], "group-0")
            self.assertEqual(row["partition_role"], "selected_training")

    def test_bad_waveform_quarantines_both(self):
        for changes in (dict(peak_ratio=0.0), dict(rms_ratio=0.0), dict(clipping_fraction=0.02),
                        dict(leading_silence_seconds=4), dict(trailing_silence_seconds=4),
                        dict(sample_rate=44100), dict(duration_seconds=32), dict(active_frame_fraction=0),
                        dict(frames=1), dict(audio_sha256="brisk")):
            with self.subTest(changes=changes):
                outputs = [{**self.outputs[0], **changes}, self.outputs[1]]
                accepted, failures = pairs.screen_pairs(self.plan, outputs, set(), self.policy)
                self.assertEqual(accepted, [])
                self.assertEqual(len(failures), 1)
        accepted, failures = pairs.screen_pairs(self.plan, self.outputs, {"brisk"}, self.policy)
        self.assertEqual(accepted, [])
        self.assertEqual(failures[0]["reasons"], ["duplicate_waveform"])

    def test_unpaired_or_mislinked_results_block(self):
        for changes in (dict(voice="M5"), dict(target_text_sha256="bad"), dict(rate="brisk"),
                        dict(audio_filepath="brisk"), dict(speed=1.05)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                pairs.screen_pairs(self.plan, [{**self.outputs[0], **changes}, self.outputs[1]], set(), self.policy)
        with self.assertRaises(ValueError):
            pairs.screen_pairs(self.plan, self.outputs[:1], set(), self.policy)

    def test_altered_input_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "fixture")
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                pairs.require_digest(path, sha256_text("original"))

    def test_wrong_device_fails_before_library_load(self):
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}):
            with self.assertRaises(RuntimeError):
                pairs.check_gpu(Path("unused"))

    def test_delivery_rejects_relabelled_or_missing_pairs(self):
        rows, _ = pairs.screen_pairs(self.plan, self.outputs, set(), self.policy)
        self.assertEqual(len(verify.index_pairs(rows, self.plan)), 1)
        for change in (dict(voice="M2"), dict(text="Changed"), dict(utterance_family_id="other"),
                       dict(audio_sha256="brisk"), dict(frames=1), dict(partition_role="holdout")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify.index_pairs([{**rows[0], **change}, rows[1]], self.plan)
        with self.assertRaises(ValueError):
            verify.index_pairs(rows[:1], self.plan)

    def test_delivery_recomputes_wav_properties_and_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "fixture.wav")
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", ""))
                stream.writeframes(b"\x00\x10\x00\xf0" * 8000)
            stats = verify.read_audio_stats(path)
            row = dict(asdict(stats), duration=1, audio_sha256=stats.sha256)
            self.assertEqual(verify.verify_file((path, row, self.policy)), str(path))
            with self.assertRaises(ValueError):
                verify.verify_file((path, dict(row, peak_ratio=0.1), self.policy))
            with path.open("r+b") as stream:
                stream.seek(-1, 2)
                stream.write(b"\xf1")
            with self.assertRaises(ValueError):
                verify.verify_file((path, row, self.policy))

    def test_comparison_requires_exactly_one_matching_clean_view(self):
        rows, _ = pairs.screen_pairs(self.plan, self.outputs, set(), self.policy)
        index = verify.index_pairs(rows, self.plan)
        prior = dict(rows[0], frames=28000, view_type="clean", voice="supertonic-M1", semantic_key="fixture-0")
        summary = verify.compare_clean(index, [dict(prior, view_type="augmented"), prior])
        self.assertEqual(summary["bracketed"], 1)
        self.assertEqual(summary["duration_ratio_to_clean"]["brisk"]["median"], round(24/28, 6))
        self.assertEqual(verify.compare_clean(index, [dict(prior, frames=33000)])["bracketed"], 0)
        for views in ([], [prior, prior], [dict(prior, voice="supertonic-M2")],
                      [dict(prior, sample_rate=44100)], [dict(prior, target_text_sha256="changed")]):
            with self.subTest(views=views), self.assertRaises(ValueError):
                verify.compare_clean(index, views)

    def test_review_spreads_coverage_and_never_approves_or_overwrites(self):
        rows, _ = pairs.screen_pairs(self.plan, self.outputs, set(), self.policy)
        index = {str(i): {r["rate"]: dict(r, voice=voice, text="=formula") for r in rows}
                 for i, voice in enumerate(("M1", "M1", "M2"))}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "review.tsv")
            verify.write_review(path, index)
            with path.open(encoding="utf-8", newline="") as stream:
                review = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual([r["voice"] for r in review], ["M1", "M2", "M1"])
            for record in review:
                self.assertEqual(record["text"], "'=formula")
                for field in ("both_match_text", "pronunciation", "notes"):
                    self.assertEqual(record[field], "")
            with self.assertRaises(FileExistsError):
                verify.write_review(path, index)
