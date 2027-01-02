from collections import Counter
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import URLError

from scripts import generate_mistral_diversity as pilot
from slaif_asr.data_quality import atomic_write_json, sha256_file


class DiversityTests(unittest.TestCase):
    def test_interleaved_full_matrix(self):
        cells = pilot.cells()
        self.assertEqual(len(cells), 48)
        self.assertEqual(len({c["seed"] for c in cells}), 48)
        self.assertEqual(len({(c["domain_code"], c["phenomenon"]) for c in cells}), 48)
        for start in range(0, 48, 8):
            block = cells[start:start + 8]
            self.assertEqual(len({c["phenomenon"] for c in block}), 8)
            self.assertEqual(len({c["domain_code"] for c in block}), 6)

    def test_wrong_approval_and_unresolved_request_block_without_replay(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            cells = pilot.cells()
            plan = dict(matrix=cells, max_tokens=12288, reasoning_effort="low", temperature=0.75)
            growth = SimpleNamespace(persist_receipt=atomic_write_json, digest=lambda _: "test")
            atomic_write_json(root / "plan.local.json", plan)
            sent = []

            def send(body):
                sent.append(json.loads(body))
                return {"status": "transport_or_response_ambiguous"}

            def run(approval):
                return pilot.run_pilot(root, plan, approval, "fixture", send, None, growth)

            with self.assertRaisesRegex(pilot.Blocked, "approval_hash"):
                run("invalid")
            self.assertEqual(sent, [])
            digest = sha256_file(root / "plan.local.json")
            with self.assertRaisesRegex(pilot.Blocked, "transport_or_response_ambiguous"):
                run(digest)
            with self.assertRaisesRegex(pilot.Blocked, "previous_call_unresolved"):
                run(digest)
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0]["max_tokens"], 12288)

    def test_calls_are_ordered_and_persisted_before_next_submission(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            cells = pilot.cells()
            plan = dict(matrix=cells, max_tokens=12288, reasoning_effort="low", temperature=0.75)
            growth = SimpleNamespace(persist_receipt=atomic_write_json, digest=lambda _: "test")
            atomic_write_json(root / "plan.local.json", plan)
            sent = []

            def send(body):
                data = json.loads(body)
                index = len(sent)
                self.assertEqual(data["seed"], cells[index]["seed"])
                self.assertEqual(data["messages"], [{"role": "user", "content": cells[index]["prompt"]}])
                statuses = Counter(json.loads(p.read_bytes())["status"] for p in (root / "calls").glob("*.json"))
                self.assertEqual(statuses["in_flight"], 1)
                self.assertEqual(statuses["incomplete"], index)
                sent.append(data)
                return {"status": "incomplete"}

            with patch.object(pilot, "export", return_value={"status": "DRAFT"}) as export:
                self.assertEqual(
                    pilot.run_pilot(root, plan, sha256_file(root / "plan.local.json"),
                                    "fixture", send, None, growth),
                    {"status": "DRAFT"},
                )
            self.assertEqual(len(sent), 48)
            export.assert_called_once()

    def test_recovery_skips_only_the_bound_http_failure(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            cells = pilot.cells()
            plan = dict(matrix=cells, max_tokens=12288, reasoning_effort="low", temperature=0.75)
            growth = SimpleNamespace(persist_receipt=atomic_write_json, digest=lambda _: "test")
            atomic_write_json(root / "plan.local.json", plan)
            approval = sha256_file(root / "plan.local.json")
            folder = root / "calls"
            folder.mkdir()
            failed = folder / f"{cells[0]['call_id']}.json"
            atomic_write_json(failed, {"status": "http_502"})
            original = failed.read_bytes()
            sent = []

            def send(body):
                sent.append(json.loads(body)["seed"])
                return {"status": "incomplete"}

            with patch.object(pilot, "export", return_value={"status": "DRAFT"}):
                pilot.run_pilot(root, plan, approval, "fixture", send, None, growth,
                                recovery_receipt=failed)
            self.assertEqual(sent, [cell["seed"] for cell in cells[1:]])
            self.assertEqual(failed.read_bytes(), original)
            other = folder / f"{cells[1]['call_id']}.json"
            atomic_write_json(other, {"status": "http_502"})
            with self.assertRaisesRegex(pilot.Blocked, "previous_call_unresolved"):
                pilot.run_pilot(root, plan, approval, "fixture", send, None, growth,
                                recovery_receipt=failed)
            self.assertEqual(len(sent), 47)

    def test_transport_timeout_has_one_attempt(self):
        with patch.object(pilot.request, "build_opener") as factory:
            factory.return_value.open.side_effect = URLError("fixture")
            send = pilot.serial_transport("https://example.invalid", "fixture", object)
            self.assertEqual(send(b"{}"), {"status": "transport_or_response_ambiguous"})
            factory.return_value.open.assert_called_once()


if __name__ == "__main__":
    unittest.main()
