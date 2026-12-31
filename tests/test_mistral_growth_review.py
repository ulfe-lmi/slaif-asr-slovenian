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
                    {"plan_sha256": "plan", "snapshot_receipt_sha256": "receipt", "snapshot_name": "checkpoint-0768"},
                    b'{"candidate_id":"fixture"}\n', b'{"outcome":"ACCEPT"}\n')):
                review.freeze(root, "final")
            receipt_sha = dq.sha256_file(root / "frozen/freeze.json")
            originals, _ = review.read_frozen(root, "final", receipt_sha)
            self.assertEqual(originals, b'{"candidate_id":"fixture"}\n')
            (root / "frozen/reviewed-originals.local.jsonl").write_text("different")
            with self.assertRaises(ValueError):
                review.read_frozen(root, "final", receipt_sha)

    def test_earlier_checkpoint_can_freeze_after_later_drafts_arrive(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            early = b'{"candidate_id":"fixture"}\n'
            late = early + b'{"candidate_id":"later-draft"}\n'
            early_sha, late_sha = map(review.digest_line, (early, late))
            snapshots = root / "snapshots"
            snapshots.mkdir()
            (snapshots / f"{early_sha}.local.jsonl").write_bytes(early)
            (snapshots / f"{late_sha}.local.jsonl").write_bytes(late)
            state = {"source_sha256": early_sha, "snapshot_name": "checkpoint-0768", "eligible": ["fixture"]}
            review.preserve_screen(root, state)
            dq.atomic_write_json(root / "screen.local.json", {
                "source_sha256": late_sha, "snapshot_name": "checkpoint-0896", "eligible": ["fixture", "later-draft"],
            })
            decisions = {"fixture": {"outcome": "ACCEPT", "original_row_sha256": review.digest_line(early)}}
            with patch.object(review, "TARGET", 1), patch.object(review, "decisions", return_value=decisions):
                chosen, originals, _ = review.approved_originals(root, early_sha)
            self.assertEqual(chosen, state)
            self.assertEqual(originals, early)

    def test_novelty_reports_counts_without_listing_word_types(self):
        def row(text):
            return {"target_text": text, "domain": "sample-domain",
                    "generation": {"register": "sample-register", "prompt_revision": review.PILOT_PROMPT}}, b""
        result = review.novelty_metrics({"a": row("To je novo. Novo!")}, {"b": row("To je drugo.")})
        self.assertEqual(result["new_only_word_types"], 1)
        self.assertEqual(result["new_only_type_token_occurrences"], 2)
        self.assertEqual(result["accepted_new_bank_word_types"], 3)
        self.assertNotIn("novo", str(result))

    def test_cell_priority_counts_accepts_and_pending_but_ignores_rejections(self):
        rows = {key: ({"domain": domain, "generation": {"register": "reg"}}, b"")
                for key, domain in (("accept", "a"), ("pending", "a"), ("defer", "b"),
                                    ("rejected", "c"), ("a1", "a"), ("b1", "b"), ("c1", "c"))}
        ledger = {"accept": {"outcome": "ACCEPT"}, "defer": {"outcome": "DEFER"},
                  "rejected": {"outcome": "REJECT_GRAMMAR"}}
        issued = {"accept", "pending", "defer", "rejected"}
        self.assertEqual(list(review.cell_order(["a1", "b1", "c1"], rows, issued, ledger)), ["c1", "b1", "a1"])

    def test_followup_reallocates_only_unissued_short_question_slots(self):
        def row(domain, text):
            return {"domain": domain, "generation": {"register": "question"}, "target_text": text}, b""
        rows = {
            "issued": row("represented", "Ali prideš?"),
            "donor": row("represented", "Kdaj prideš?"),
            "retained": row("represented", "Tu je daljša poved."),
            "added": row("unrepresented", "Kje je vhod?"),
            "collision": row("unrepresented", "Kje je dvigalo?"),
        }
        initial = {
            "eligible": ["issued", "donor", "retained"],
            "excluded": {"added": "register_or_pilot_budget", "collision": "exact_family_or_fuzzy_conflict"},
        }
        order = review.coverage_rescreen_order(initial, rows, {"issued"}, {"issued": {"outcome": "ACCEPT"}})
        self.assertEqual(order, (["retained"], ["added"], ["donor"]))

    def test_wave_waits_on_pending_and_issues_only_once(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            checkpoint = "checkpoint-0384"
            rows = {str(i): ({"domain": "domain", "generation": {"register": "reg"}}, b"") for i in range(801)}
            state = {"snapshot_name": checkpoint, "source_sha256": "fixture",
                     "eligible": list(rows)}
            old = {"rows": [{"candidate_id": "0"}]}
            with patch.object(review, "current", return_value=(state, rows)), \
                    patch.object(review, "packet_keys", return_value=[old]), \
                    patch.object(review, "decisions", return_value={}) as decisions, \
                    patch.object(review, "write_packet") as write:
                review.issue_wave(root, checkpoint)
                write.assert_not_called()
                decisions.return_value = {"0": {"outcome": "ACCEPT"}}
                review.issue_wave(root, checkpoint)
                self.assertEqual([len(call.args[3]) for call in write.call_args_list], [160] * 4)
                review.issue_wave(root, checkpoint)
                self.assertEqual(write.call_count, 4)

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
