from itertools import combinations
import random
import unittest

from scripts.review_mistral_diversity import relevant_prefix_pairs


class DiversityScreenTests(unittest.TestCase):
    def test_prefix_pairs_find_every_relevant_pair_at_official_threshold(self):
        randomizer = random.Random(60)
        items = {str(i): set(randomizer.sample(range(25), randomizer.randrange(1, 21))) for i in range(75)}
        focus = {str(i) for i in range(10)}
        exact = {tuple(sorted((left, right))) for left, right in combinations(items, 2)
                 if {left, right} & focus and 100 * len(items[left] & items[right]) >=
                 72 * len(items[left] | items[right])}
        screened = relevant_prefix_pairs(items, focus)
        self.assertTrue(exact)
        self.assertLessEqual(exact, screened)
        self.assertTrue(all(focus.intersection(pair) for pair in screened))


class AuditNumeralTests(unittest.TestCase):
    def test_numeric_compounds_have_genuine_number_prefixes(self):
        from scripts.audit_slovenian_diversity import NUM

        for word in ("mesto", "pogosto", "tisto", "testo"):
            self.assertIsNone(NUM.fullmatch(word), word)
        for word in ("dve", "petsto", "devetnajstih", "triindvajset", "dvajsetih", "milijonov"):
            self.assertIsNotNone(NUM.fullmatch(word), word)
