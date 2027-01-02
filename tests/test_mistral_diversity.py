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

    def test_recovery_skips_only_two_bound_http_failures(self):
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
            second = folder / f"{cells[1]['call_id']}.json"
            atomic_write_json(second, {"status": "http_502"})
            bound = frozenset({failed, second})
            original = {path: path.read_bytes() for path in bound}
            sent = []

            def send(body):
                sent.append(json.loads(body)["seed"])
                return {"status": "incomplete"}

            with patch.object(pilot, "export", return_value={"status": "DRAFT"}):
                pilot.run_pilot(root, plan, approval, "fixture", send, None, growth,
                                recovery_receipts=bound)
            self.assertEqual(sent, [cell["seed"] for cell in cells[2:]])
            self.assertEqual({path: path.read_bytes() for path in bound}, original)
            other = folder / f"{cells[2]['call_id']}.json"
            atomic_write_json(other, {"status": "http_502"})
            with self.assertRaisesRegex(pilot.Blocked, "previous_call_unresolved"):
                pilot.run_pilot(root, plan, approval, "fixture", send, None, growth,
                                recovery_receipts=bound)
            self.assertEqual(len(sent), 46)

    def test_recovery_rejects_changed_receipt_and_historical_approval(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "calls"
            folder.mkdir()
            plan = {"code_revision": "fixture", "matrix": pilot.cells()}
            atomic_write_json(root / "plan.local.json", plan)
            receipts = [folder / f"{cell['call_id']}.json" for cell in plan["matrix"][:2]]
            for number, path in enumerate(receipts):
                atomic_write_json(path, {"status": "http_502", "fixture": number})
            approval = root / "approval.json"
            record = dict(work_order="0059", decision="SKIP_TWO_FAILED_CELLS", call_limit=48,
                          remaining_call_limit=46, parent_runner_revision="fixture",
                          plan_sha256=sha256_file(root / "plan.local.json"), failed_status="http_502",
                          failed_receipt_sha256=[sha256_file(path) for path in receipts])
            with patch.object(pilot, "REPO_ROOT", root), patch.object(
                    pilot.subprocess, "check_output", side_effect=lambda *a, **k: approval.read_bytes(),
            ), patch.object(pilot.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
                atomic_write_json(approval, {**record, "decision": "SKIP_ONE_FAILED_CELL"})
                with self.assertRaisesRegex(pilot.Blocked, "recovery_binding_mismatch"):
                    pilot.verify_recovery(root, approval, plan)
                atomic_write_json(approval, record)
                self.assertEqual(pilot.verify_recovery(root, approval, plan), frozenset(receipts))
                atomic_write_json(receipts[1], {"status": "http_502", "fixture": "changed"})
                with self.assertRaisesRegex(pilot.Blocked, "recovery_binding_mismatch"):
                    pilot.verify_recovery(root, approval, plan)

    def test_transport_timeout_has_one_attempt(self):
        with patch.object(pilot.request, "build_opener") as factory:
            factory.return_value.open.side_effect = URLError("fixture")
            send = pilot.serial_transport("https://example.invalid", "fixture", object)
            self.assertEqual(send(b"{}"), {"status": "transport_or_response_ambiguous"})
            factory.return_value.open.assert_called_once()


if __name__ == "__main__":
    unittest.main()
