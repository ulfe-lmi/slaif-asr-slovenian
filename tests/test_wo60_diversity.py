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


class SnapshotTests(unittest.TestCase):
    def test_recovery_snapshot_requires_published_modes_and_skipped_calls(self):
        import hashlib
        import json
        import os
        from pathlib import Path
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch

        from scripts import review_mistral_diversity as review

        def digest(raw):
            return hashlib.sha256(raw).hexdigest()

        def checked_mode(path, mode):
            if path.stat().st_mode & 0o777 != mode:
                raise ValueError("Unexpected mode")

        h = SimpleNamespace(private=checked_mode, digest_line=digest, read_rows=lambda raw: json.loads(raw))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = root / "plan.local.json"
            snapshot = root / "pilot-snapshot"
            snapshot.mkdir()
            cells = [(p, d) for p in review.PHENOMENA for d in review.DOMAIN]
            matrix = [{"phenomenon": p, "domain_code": d, "call_id": f"diversity59-{i}"}
                      for i, (p, d) in enumerate(cells, 1)]
            calls = root / "calls"
            calls.mkdir()
            failed_hashes = []
            for item in matrix[:2]:
                path = calls / (item["call_id"] + ".json")
                path.write_text('{"status":"http_502"}')
                path.chmod(0o600)
                failed_hashes.append(digest(path.read_bytes()))
            plan.write_text(json.dumps({"matrix": matrix, "prompt_revision": "example",
                                        "code_revision": review.WO59, "lines_per_call": 12}))
            plan.chmod(0o600)
            plan_sha = digest(plan.read_bytes())

            def publish(family):
                snapshot.chmod(0o700)
                raw = (json.dumps({"example": [{"source_family_id": family}, None]}) + "\n").encode()
                source_sha = digest(raw)
                summary = json.dumps({"manifest_sha256": source_sha, "retained": 1, "requested": 576,
                                      "call_status": {"complete": 46, "http_502": 2}}).encode()
                for name, content in (
                    ("candidates.local.jsonl", raw), ("generation.aggregate.json", summary),
                    ("snapshot.json", json.dumps({
                        "plan_sha256": plan_sha, "candidates.local.jsonl": source_sha,
                        "generation.aggregate.json": digest(summary),
                    }).encode()),
                ):
                    path = snapshot / name
                    if path.exists():
                        path.chmod(0o600)
                    path.write_bytes(content)
                    path.chmod(0o400)
                snapshot.chmod(0o500)
                return source_sha

            try:
                with patch.multiple(review, PLAN_SHA=plan_sha, WO59_FAILED_RECEIPTS=tuple(failed_hashes)):
                    source_sha = publish(matrix[2]["call_id"])
                    self.assertEqual(len(review.load_pilot(h, snapshot, plan, source_sha, plan_sha)[2]), 46)
                    source_sha = publish(matrix[0]["call_id"])
                    with self.assertRaisesRegex(ValueError, "skipped"):
                        review.load_pilot(h, snapshot, plan, source_sha, plan_sha)
            finally:
                os.chmod(snapshot, 0o700)
