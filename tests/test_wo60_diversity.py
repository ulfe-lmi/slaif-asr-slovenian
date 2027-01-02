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
    def test_only_complete_amended_snapshot_can_enter_review(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch

        from scripts import review_mistral_diversity as review

        def digest(raw):
            return hashlib.sha256(raw).hexdigest()

        def write(path, value, mode=0o600):
            if path.exists():
                path.chmod(0o600)
            raw = (json.dumps(value) + "\n").encode()
            path.write_bytes(raw)
            path.chmod(mode)
            return digest(raw)

        def checked_mode(path, mode):
            if path.stat().st_mode & 0o777 != mode:
                raise ValueError("Unexpected mode")

        h = SimpleNamespace(private=checked_mode, digest_line=digest,
                            read_rows=lambda raw: {row["candidate_id"]: (row, line) for line in raw.splitlines()
                                                   if (row := json.loads(line))})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = root / "plan.local.json"
            snapshot = root / "pilot-snapshot"
            snapshot.mkdir()
            calls = root / "calls"
            calls.mkdir()
            cells = [(p, d) for p in review.PHENOMENA for d in review.DOMAIN]
            matrix = [{"phenomenon": p, "domain_code": d, "call_id": f"diversity59-{i}", "prompt": "base"}
                      for i, (p, d) in enumerate(cells, 1)]
            plan_sha = write(plan, {"matrix": matrix, "code_revision": review.WO59, "lines_per_call": 12})
            prefix = []
            hashes = []
            statuses = ["http_502"] * 2 + ["incomplete"] * 2 + ["complete"] * 44
            for i, (item, status) in enumerate(zip(matrix, statuses, strict=True)):
                key = item["call_id"]
                record = {"call_id": key, "status": status, "prompt_revision": review.AMENDED_PROMPT,
                          "request_sha256": "a" * 64, "output_sha256": "b" * 64, "lines": [[1, "Example."]]}
                sha = write(calls / f"{key}.json", record)
                hashes.append(sha)
                if i < 12:
                    prefix.append({"call_id": key, "status": status, "sha256": sha})
            amendment_sha = write(root / "amendment.local.json", {
                "code_revision": review.WO59_AMENDMENT_REV, "original_plan_sha256": plan_sha,
                "excluded_prefix_calls": 12, "remaining_call_limit": 36,
                "prompt_revision": review.AMENDED_PROMPT, "prefix_receipts": prefix,
                "matrix": [{**item, "prompt": "base amended", "prompt_revision": review.AMENDED_PROMPT}
                           for item in matrix[12:]],
            })

            def publish(family, boundary=12):
                snapshot.chmod(0o700)
                sha = write(snapshot / "candidates.local.jsonl", {
                    "candidate_id": family + "-01", "source_family_id": family, "target_text": "Example.",
                    "generation": {"prompt_revision": review.AMENDED_PROMPT, "request_sha256": "a" * 64,
                                   "output_sha256": "b" * 64},
                }, 0o400)
                agg = write(snapshot / "generation.aggregate.json", {
                    "manifest_sha256": sha, "amendment_sha256": amendment_sha, "excluded_prefix_calls": boundary,
                    "retained": 1, "requested": 576, "amended_requested": 432,
                    "ordered_call_receipts_sha256": digest(json.dumps(hashes).encode()),
                    "call_status": {"complete": 44, "incomplete": 2, "http_502": 2},
                }, 0o400)
                write(snapshot / "snapshot.json", {
                    "plan_sha256": plan_sha, "candidates.local.jsonl": sha, "generation.aggregate.json": agg,
                }, 0o400)
                snapshot.chmod(0o500)
                return sha

            try:
                with patch.multiple(review, PLAN_SHA=plan_sha, WO59_FAILED_RECEIPTS=tuple(hashes[:2]),
                                    WO59_AMENDMENT_SHA=amendment_sha):
                    source_sha = publish(matrix[12]["call_id"])
                    self.assertEqual(len(review.load_pilot(h, snapshot, plan, source_sha, plan_sha)[2]), 36)
                    source_sha = publish(matrix[11]["call_id"])
                    with self.assertRaisesRegex(ValueError, "outside calls"):
                        review.load_pilot(h, snapshot, plan, source_sha, plan_sha)
                    source_sha = publish(matrix[12]["call_id"], boundary=2)
                    with self.assertRaisesRegex(ValueError, "boundary"):
                        review.load_pilot(h, snapshot, plan, source_sha, plan_sha)
                    snapshot.chmod(0o700)
                    with self.assertRaisesRegex(ValueError, "mode"):
                        review.load_pilot(h, snapshot, plan, source_sha, plan_sha)
            finally:
                snapshot.chmod(0o700)
