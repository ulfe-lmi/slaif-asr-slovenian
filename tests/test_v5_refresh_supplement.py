from collections import Counter
import unittest
from unittest.mock import patch

from scripts import preflight_v5_refresh_supplement as plan
from scripts import run_v5_refresh as base
from scripts import run_v5_refresh_supplement as render


class SupplementTest(unittest.TestCase):
    def fixtures(self, number):
        return [
            {"candidate_id": f"synthetic-{index}", "source_family_id": "family",
             "template_family_id": f"template-{index}", "utterance_family_id": f"utterance-{index}",
             "target_text": "Preizkus domačega govora."}
            for index in range(number)
        ]

    def test_exact_wave_geometry_and_balance(self):
        rows = self.fixtures(plan.SUPPLEMENT_ROWS)
        for wave, styles in ((1, base.STYLES[:4]), (2, base.STYLES[4:])):
            batches = plan.plan_batches(rows, wave)
            self.assertEqual(len(batches), 99)
            self.assertTrue(all(len(pairs) == 32 for _, pairs in batches))
            self.assertEqual(batches, plan.plan_batches(list(reversed(rows)), wave))
            for _, pairs in batches:
                self.assertEqual(Counter(style for _, style in pairs), {style: 8 for style in styles})

    def test_collection_rejects_bad_membership_or_duplicate_audio(self):
        rows = self.fixtures(8)
        records = []
        for wave in (1, 2):
            for index, pairs in plan.plan_batches(rows, wave):
                digest, seed = base.batch_identity(wave, index, pairs)
                for row, style in pairs:
                    clip = base.clip_fields(row, style, wave, index, digest, seed)
                    clip["audio_sha256"] = f"final-{clip['clip_id']}"
                    clip["native_audio_sha256"] = f"native-{clip['clip_id']}"
                    records.append(clip)
        with patch.object(plan, "SUPPLEMENT_ROWS", 8):
            self.assertEqual(render.verify_collection(records)["2"]["M4"], 8)
            with self.assertRaisesRegex(ValueError, "unbalanced"):
                render.verify_collection(records[:-1])
            records[-1]["audio_sha256"] = records[0]["audio_sha256"]
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                render.verify_collection(records)


if __name__ == "__main__":
    unittest.main()
