import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts.generate_slovenian_draft import FEATURES, IncompleteResponse, NoRedirect, complete, generate, plan, screen


class DraftTests(unittest.TestCase):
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
