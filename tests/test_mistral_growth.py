import io
import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from scripts import generate_mistral_growth as growth


class GrowthTests(unittest.TestCase):
    def test_pilot_matrix_balanced_and_disjoint_seeds(self):
        matrix = growth.cells()
        pilot = [cell for cell in matrix if cell["pilot"]]
        self.assertEqual(len(matrix), 1024)
        self.assertEqual(len({c["seed"] for c in matrix}), 1024)
        self.assertEqual(set(Counter(c["domain"] for c in pilot).values()), {1})
        self.assertEqual(set(Counter(c["register"] for c in pilot).values()), {4})
        self.assertEqual(Counter((c["seed"] - 570001) % 4 for c in pilot), {k: 8 for k in range(4)})

    def test_snapshot_and_order_from_deterministic_receipts(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            sent = []

            def send(body):
                data = json.loads(body)
                sent.append(data["seed"])
                return {"status": "complete", "attempts": 1,
                        "content": "Otroci zjutraj odprejo vrata svetle šolske knjižnice."}

            args = dict(workers=2, code_revision="fixture")
            result = growth.coordinate(folder, "fixture", send, lambda *_: None, **args)
            self.assertEqual(len(sent), 32)
            self.assertEqual(result["retained"], 1)
            self.assertEqual(result["rejected"], {"duplicate": 31})
            snap = folder / "pilot-snapshot"
            index = growth.load_json(snap / "snapshot.json")
            self.assertEqual(index["candidates.local.jsonl"], result["manifest_sha256"])
            self.assertEqual(growth.coordinate(folder, "fixture", send, lambda *_: None, **args), result)
            self.assertEqual(len(sent), 32)
            with self.assertRaisesRegex(growth.Blocked, "frozen_plan_mismatch"):
                growth.coordinate(folder, "changed", send, lambda *_: None, **args)
            # Restore test fixture permissions for TemporaryDirectory cleanup.
            snap.chmod(0o700)

    def test_ambiguous_request_is_not_resubmitted(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            first = next(c for c in growth.cells() if c["pilot"])
            args = dict(workers=2, code_revision="fixture")
            (folder / "calls").mkdir()
            growth.atomic_write_json(folder / "calls" / f"{first['call_id']}.json", {"status": "in_flight"})
            calls = []

            def send(body):
                calls.append(json.loads(body)["seed"])
                return {"status": "incomplete", "attempts": 1}

            result = growth.coordinate(folder, "fixture", send, lambda *_: None, **args)
            self.assertEqual(len(calls), 31)
            self.assertNotIn(first["seed"], calls)
            self.assertEqual(result["call_status"], {"in_flight": 1, "incomplete": 31})
            (folder / "pilot-snapshot").chmod(0o700)

    def test_429_bounded_backoff(self):
        request_error = urllib.error.HTTPError("https://private.invalid", 429, "", {"Retry-After": "9"}, None)
        response = io.BytesIO(b'{"choices":[{"finish_reason":"stop","message":{"content":"Poved."}}]}')
        with patch.object(growth.urllib.request, "build_opener") as opener, patch.object(
            growth.time, "monotonic", side_effect=[0, 0, 0, 9],
        ), patch.object(growth.time, "sleep") as pause:
            opener.return_value.open.side_effect = [request_error, response]
            client = growth.Transport("https://private.invalid", "fixture", object)
            result = client.send(b"{}")
        self.assertEqual(result["attempts"], 2)
        pause.assert_called_once_with(9)


if __name__ == "__main__":
    unittest.main()
