from types import SimpleNamespace
import unittest

from scripts.review_mistral_reserve import family_filter, training_siblings


def row(line, role="synthetic_candidate", **changes):
    family = "growth57-570031"
    key = f"{family}-{line:02}"
    return {
        "candidate_id": key, "source_id": key, "utterance_family_id": key,
        "source_family_id": family, "partition_role": role, "template_family_id": "template",
        "generation": {"model": "Mistral 5 Nano", "revision": None, "seed": 570031,
                       "prompt_revision": "wo0057-sl-growth-prompt-v1",
                       "request_sha256": "a" * 64, "output_sha256": "b" * 64},
        **changes,
    }


def rows(*items):
    return {r["candidate_id"]: (r, b"") for r in items}


class ReserveFamilyTests(unittest.TestCase):
    def test_only_same_call_training_side_sibling_can_share_source_family(self):
        candidate = row(2)
        prior = row(1, "selected_training")
        permitted = training_siblings(rows(candidate), rows(prior), {})
        self.assertEqual(permitted, {candidate["candidate_id"]})
        fields = ("source_id", "source_family_id", "utterance_family_id", "template_family_id")
        h = SimpleNamespace(family_keys=lambda record: ((field, record[field]) for field in fields))
        keys = family_filter(h, permitted)
        self.assertEqual(set(keys(candidate)), set(h.family_keys(candidate)) - {
            ("source_family_id", candidate["source_family_id"])})
        self.assertEqual(set(keys(prior)), set(h.family_keys(prior)))

    def test_holdout_other_provenance_and_other_prior_banks_are_blocked(self):
        candidate = row(2)
        prior = row(1, "selected_training")
        unrelated = row(3, "selected_training", generation={})
        changed = row(4, "selected_training", generation={**prior["generation"], "output_sha256": "c" * 64})
        held = row(5, "synthetic_holdout")
        for history, holdout in (
            (rows(prior), rows(held)), (rows(prior, unrelated), {}), (rows(changed), {}), ({}, {}),
        ):
            self.assertEqual(training_siblings(rows(candidate), history, holdout), set())
