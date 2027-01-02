import random
import unittest

from scripts.review_mistral_diversity import pinned_helpers, relevant_prefix_pairs


class DiversityScreenTests(unittest.TestCase):
    def test_prefix_pairs_match_pinned_algorithm_for_relevant_pairs(self):
        h = pinned_helpers()
        randomizer = random.Random(60)
        items = {str(i): set(randomizer.sample(range(25), randomizer.randrange(1, 21))) for i in range(75)}
        focus = {str(i) for i in range(10)}
        expected = {pair for pair in h.prefix_pairs(items) if focus.intersection(pair)}
        self.assertEqual(relevant_prefix_pairs(items, focus), expected)

    def test_dispositions_require_explicit_reviewer_instructions(self):
        h = pinned_helpers()
        self.assertEqual(h.dispositions("phenomenon: 2\nrest: ACCEPT", {1, 2}),
                         {1: "ACCEPT", 2: "REJECT_DOMAIN"})
        self.assertEqual(h.dispositions("accept: 1", {1, 2}), {1: "ACCEPT"})
        with self.assertRaises(ValueError):
            h.dispositions("accept: 1\nlabel: 1", {1, 2})


class AuditNumeralTests(unittest.TestCase):
    def test_numeric_compounds_have_genuine_number_prefixes(self):
        from scripts.audit_slovenian_diversity import NUM

        for word in ("mesto", "pogosto", "tisto", "testo"):
            self.assertIsNone(NUM.fullmatch(word), word)
        for word in ("dve", "petsto", "devetnajstih", "triindvajset", "dvajsetih", "milijonov"):
            self.assertIsNotNone(NUM.fullmatch(word), word)
