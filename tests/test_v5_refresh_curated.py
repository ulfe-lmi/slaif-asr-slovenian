from collections import Counter
import unittest
from unittest.mock import patch

from scripts import run_v5_refresh as base
from scripts import run_v5_refresh_curated as curated
from scripts import select_v5_refresh_subset as select
from slaif_asr import data_quality as quality


def rows_for_test(count):
    return [
        {"candidate_id": f"synthetic-{index}", "source_family_id": f"group-{index // 8}",
         "template_family_id": f"template-{index}", "utterance_family_id": f"utterance-{index}",
         "domain": f"domain-{index // 8}", "entities": [],
         "target_text": "Preizkus domačega govora."}
        for index in range(count)
    ]


class CuratedTest(unittest.TestCase):
    def test_curated_waves_have_four_styles_and_exact_balance(self):
        rows = rows_for_test(32)
        clips = []
        for wave in (1, 2):
            batches = curated.plan_batches(rows, wave)
            self.assertEqual(len(batches), 2)
            self.assertEqual(batches, curated.plan_batches(list(reversed(rows)), wave))
            for index, pairs in batches:
                digest, seed = base.batch_identity(wave, index, pairs)
                for row, style in pairs:
                    clip = base.clip_fields(row, style, wave, index, digest, seed)
                    clip["audio_sha256"] = f"final-{clip['clip_id']}"
                    clip["native_audio_sha256"] = f"native-{clip['clip_id']}"
                    clips.append(clip)
            self.assertEqual(Counter(row["voice_style_id"] for row in clips if row["wave"] == wave),
                             {voice: 8 for voice in base.STYLES})
        with patch.object(select, "TARGET", 32):
            self.assertEqual(curated.verify_collection(clips)["1"]["F1"], 8)
            clips[1]["target_text_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "four-view"):
                curated.verify_collection(clips)

    def test_carrier_cap_accounts_for_supplement(self):
        rows = rows_for_test(32)
        config = quality.load_json(base.TEXT_CONFIG)
        with patch.object(select, "TARGET", 16), patch.object(select, "CARRIER_CAP", 12):
            selected, constrained, summary = select.balance(rows, rows[:2], {rows[-1]["candidate_id"]}, config)
        self.assertEqual(len(selected), 10)
        self.assertNotIn(rows[-1]["candidate_id"], selected)
        self.assertTrue(constrained)
        self.assertEqual(summary["largest_tracked_carrier_count_including_supplement"], 12)

    def test_prefix_pair_preserves_high_similarity_with_rare_shared_shingles(self):
        data = {
            "a": {str(token) for token in range(75)},
            "b": {str(token) for token in range(2, 77)},
            "c": {str(token) for token in range(70, 145)},
            "d": {str(token) for token in range(120, 151)},
        }
        original = quality.candidate_pairs_from_shingles(data)
        optimized = select.prefix_pairs(data)
        self.assertTrue(optimized <= original)
        self.assertTrue({(a, b) for a, b in original if quality.jaccard(data[a], data[b]) >= .72} <= optimized)


if __name__ == "__main__":
    unittest.main()
