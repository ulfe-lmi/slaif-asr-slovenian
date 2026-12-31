from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import review_mistral_growth as review
from slaif_asr import data_quality as dq


class GrowthReviewTest(unittest.TestCase):
    def test_exact_prefix_retains_all_qualifying_pairs(self):
        items = {str(i): {str(value) for value in range(i, i + 25)} for i in range(36)}
        baseline = dq.candidate_pairs_from_shingles(items)
        expected = {pair for pair in baseline if dq.jaccard(*(items[key] for key in pair)) >= .72}
        self.assertTrue(expected <= review.prefix_pairs(items) <= baseline)

    def test_dispositions_cover_rest_only_when_explicit(self):
        self.assertEqual(review.dispositions("grammar: 2\nrevise: 3", {1, 2, 3}),
                         {2: "REJECT_GRAMMAR", 3: "REVISE_AND_REREVIEW"})
        self.assertEqual(review.dispositions("label: 2\nrest: ACCEPT", {1, 2}),
                         {1: "ACCEPT", 2: "REJECT_DOMAIN"})
        with self.assertRaises(ValueError):
            review.dispositions("grammar: 1\nlabel: 1", {1})

    def test_packet_budget_reserves_unresolved_and_deferred_rows(self):
        with patch.object(review, "TARGET", 7):
            ledger = {"a": {"outcome": "ACCEPT"}, "b": {"outcome": "DEFER"},
                      "c": {"outcome": "REJECT_DOMAIN"}}
            self.assertEqual(review.packet_budget({"a", "b", "c", "d"}, ledger), 4)

    def test_frozen_review_binds_the_exact_transfer_bytes(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            with patch.object(review, "approved_originals", return_value=(
                    {"plan_sha256": "plan", "snapshot_receipt_sha256": "receipt"},
                    b'{"candidate_id":"fixture"}\n', b'{"outcome":"ACCEPT"}\n')):
                review.freeze(root, "final")
            receipt_sha = dq.sha256_file(root / "frozen/freeze.json")
            originals, _ = review.read_frozen(root, "final", receipt_sha)
            self.assertEqual(originals, b'{"candidate_id":"fixture"}\n')
            (root / "frozen/reviewed-originals.local.jsonl").write_text("different")
            with self.assertRaises(ValueError):
                review.read_frozen(root, "final", receipt_sha)

    def test_mixed_cells_are_served_with_stable_balance(self):
        rows = {str(i): ({"domain": f"domain-{i % 3}", "generation": {"register": f"register-{i % 2}"}}, b"")
                for i in range(36)}
        ordering = list(review.balance(rows, rows))
        self.assertEqual(ordering, list(review.balance(reversed(rows), rows)))
        first = [rows[key][0] for key in ordering[:6]]
        self.assertEqual(len({row["domain"] for row in first}), 3)
        self.assertEqual(len({row["generation"]["register"] for row in first}), 2)


if __name__ == "__main__":
    unittest.main()
