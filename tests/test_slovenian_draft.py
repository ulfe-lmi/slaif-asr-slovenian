import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts.generate_slovenian_draft import FEATURES, IncompleteResponse, NoRedirect, complete, generate, plan, screen
from scripts.review_slovenian_draft import prepare, summarize


class DraftTests(unittest.TestCase):
    def test_expanded_cells_are_distinct_from_pilot(self):
        cells = list(plan("fixture", expanded=True))
        self.assertEqual(len({(cell[0], cell[1]) for cell in cells}), 160)
        self.assertEqual([cell[-1]["seed"] for cell in cells], list(range(5300, 5460)))
        self.assertEqual({cell[-1]["max_tokens"] for cell in cells}, {10240})

    def test_summary_does_not_span_sentences_or_expose_tokens(self):
        result = summarize([dict(spoken_text="Še čaj?"), dict(spoken_text="Še žlico!")])
        self.assertEqual(result["distinct_word_forms"], 3)
        self.assertEqual(result["distinct_bigrams"], 2)
        self.assertEqual(result["rows_with_letter"], {"č": 1, "š": 2, "ž": 1})
        self.assertNotIn("čaj", json.dumps(result, ensure_ascii=False))

    def test_review_is_bound_to_checked_draft(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "pilot"
            result = generate(folder, "fixture", lambda payload: "Kdaj bova skupaj popravila stol?")
            report = {"input_partition_byte_hashes": {"synthetic_candidate": result["manifest_sha256"]},
                      "final_text_status": "DRAFT", "checks": {"protected_indexes": "PASSED"}}
            (folder / "validation.json").write_text(json.dumps(report))
            prepare(folder)
            self.assertTrue((folder / "review/linguistic-review-sheet.local.tsv").exists())
            with self.assertRaises(FileExistsError):
                prepare(folder)
            (folder / "candidates.local.jsonl").write_text("")
            with self.assertRaises(ValueError):
                prepare(folder)

    def test_plan_is_balanced_and_reproducible(self):
        requests = list(plan("fixture"))
        self.assertEqual(requests, list(plan("fixture")))
        self.assertEqual(len({(cell[0], cell[1]) for cell in requests}), 24)
        self.assertEqual(Counter(cell[2] for cell in requests), {name: 4 for name in FEATURES})
        self.assertEqual(len({cell[-1]["seed"] for cell in requests}), 24)

    def test_local_filter_and_accounting(self):
        text = "Kdaj bova skupaj popravila stol?"
        for invalid in ("1. " + text, "<div>" + text, "Pridi.", "Dva stavka. Še en."):
            self.assertTrue(screen(invalid, 4, 11, set()))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "pilot"
            result = generate(folder, "fixture", lambda payload: text + "\n" + text)
            self.assertEqual(result["retained"], 1)
            self.assertEqual(result["accepted"], 0)
            self.assertEqual(result["generated"], 1 + sum(result["rejected"].values()))
            row = json.loads((folder / "candidates.local.jsonl").read_text())
            self.assertEqual(row["target_text"], text)
            self.assertEqual(row["spoken_text"], text)
            self.assertNotIn(text, json.dumps(result))
            with self.assertRaises(FileExistsError):
                generate(folder, "fixture", lambda _: "")

    def test_truncated_cells_are_not_retried(self):
        requests = []

        def truncated(payload):
            requests.append(payload)
            raise IncompleteResponse()

        with tempfile.TemporaryDirectory() as temp:
            summary = generate(Path(temp) / "pilot", "fixture", truncated)
            self.assertEqual(summary["missing_cells"], 24)
            self.assertEqual(summary["retained"], 0)
            self.assertEqual(len(requests), 24)

    def test_transport_boundaries(self):
        self.assertIsNone(NoRedirect().redirect_request())
        with self.assertRaises(ValueError):
            complete("http://example.invalid", "fixture", {})
        with patch("urllib.request.build_opener") as opener:
            opener.return_value.open.side_effect = OSError("private")
            with self.assertRaisesRegex(RuntimeError, "^Chat completion request or response failed$"):
                complete("https://example.invalid", "fixture", {})
