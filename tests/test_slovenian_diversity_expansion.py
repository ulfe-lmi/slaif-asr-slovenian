from collections import Counter, defaultdict
import unittest

from scripts import plan_slovenian_diversity_expansion as plan


class DiversityExpansionPlanTests(unittest.TestCase):
    def setUp(self):
        self.calls = plan.schedule()

    def test_budget_and_unique_identities(self):
        self.assertEqual(len(self.calls), 2048)
        self.assertEqual(len({c["call_id"] for c in self.calls}), 2048)
        self.assertEqual([c["seed"] for c in self.calls], list(range(610001, 612049)))
        self.assertEqual(set(Counter(c["block"] for c in self.calls).values()), {256})
        self.assertEqual(sum(c["planned_lines"] for c in self.calls), 65536)

    def test_every_contiguous_scheduled_slice_balances_domain_and_intent(self):
        for start in range(0, 2048, 32):
            cells = self.calls[start:start + 32]
            self.assertEqual(len({c["domain_code"] for c in cells}), 32)
            intents = Counter(c["intent_code"] for c in cells)
            self.assertEqual(len(intents), 16)
            self.assertEqual(set(intents.values()), {2})
            self.assertEqual(len({(c["block"], c["slice"]) for c in cells}), 1)

    def test_every_pair_covers_four_distinct_settings(self):
        pairs = defaultdict(list)
        for cell in self.calls:
            pairs[cell["domain_code"], cell["intent_code"]].append(cell["setting"])
        self.assertEqual(len(pairs), 512)
        for domain in range(32):
            label, settings = plan.DOMAINS[domain]
            self.assertEqual(len(set(settings)), 4, label)
            for intent in range(16):
                values = pairs[f"D{domain + 1:02}", f"P{intent + 1:02}"]
                self.assertEqual(len(values), 4)
                self.assertEqual(set(values), set(settings))

    def test_all_settings_arrive_in_first_four_slices_and_repeat_once(self):
        for start in range(0, 2048, 256):
            block = self.calls[start:start + 256]
            for half in (block[:128], block[128:]):
                by_domain = defaultdict(list)
                for cell in half:
                    by_domain[cell["domain_code"]].append(cell["setting"])
                self.assertEqual(len(by_domain), 32)
                for domain, (_, settings) in enumerate(plan.DOMAINS, start=1):
                    self.assertEqual(Counter(by_domain[f"D{domain:02}"]), Counter(settings))

    def test_digest_and_no_execution_or_admission(self):
        data = plan.summary(self.calls)
        self.assertEqual(data["matrix_sha256"], "c73492437f69571c18061da66d7b1c23427d89c24d8fe65a3ca93206b43aca6b")
        self.assertEqual(data["remaining_if_reserve_validated"], 31101)
        self.assertEqual(data["generation_calls_authorized"], 0)
        self.assertEqual(data["lines_generated"], 0)
        self.assertEqual(data["rows_approved"], 0)
        self.assertTrue(all(set(c) == {"call_id", "seed", "block", "slice", "domain_code", "domain",
                                      "intent_code", "intent", "setting", "planned_lines"} for c in self.calls))


if __name__ == "__main__":
    unittest.main()
