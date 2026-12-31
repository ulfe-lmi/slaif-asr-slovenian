from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_wo56_envelope import transformed_frame_bound
from controlled_synthetic_inputs import canonical_sha
from slaif_asr.batched_streaming import file_sha256
import wo56_recovery_erratum as erratum


class FrameBoundsTests(unittest.TestCase):
    def test_rounding_tempo_and_silence_bounds(self):
        self.assertEqual(transformed_frame_bound(101, "coupled_speed_pitch_resampling", {"rate": 1.08}), 110)
        self.assertEqual(transformed_frame_bound(320000, "tempo_preserving_pitch", {"tempo_factor": 1.0}), 326531)
        self.assertEqual(transformed_frame_bound(320000, "timing_silence_variation", {
            "leading_silence_seconds": 0.1, "trailing_silence_seconds": 0.25, "time_shift_seconds": -0.1,
        }), 325600)
        with self.assertRaisesRegex(ValueError, "Unknown pinned OTF profile"):
            transformed_frame_bound(30, "unknown", {})


class RecoveryBindingTests(unittest.TestCase):
    def test_erratum_requires_parent_state_device_and_explicit_review(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            def write(name, contents):
                path = out / name
                path.write_text(json.dumps(contents))
                return path

            identity = {"runner_sha256": "new", "parent_sha256": "base", "otf_revision": "otf",
                        "profile_sha256": "profile", "seed": 1234}
            lock = {**identity, "runner_sha256": "old", "plan_sha256": "plan",
                    "hardware": {"device": "A100"}}
            write("run-lock.local.json", lock)
            parent = canonical_sha(lock)
            admission = write("admission.json", {})
            admission_sha = file_sha256(admission)
            proof = write("proof.json", {
                "schema_version": "wo0056-envelope-proof-v1", "runner_revision": "new-commit",
                "parent_lock_sha256": parent, "admission_sha256": admission_sha, "plan_sha256": "plan",
                "exposures_checked": 134336, "distinct_targets_checked": 32792, "base_checkpoint_sha256": "base",
                "otf_revision": "otf", "profile_sha256": "profile", "max_target_tokens": 131,
                "max_transformed_frames_bound": 327497, "reproduced_original_guard_failure": {
                    "round": 1, "step_in_round": 528, "message": "Prepared batch outside the readiness envelope",
                },
            })
            probe = write("probe.json", {
                "identity": identity, "hardware": lock["hardware"],
                "envelope": {"max_samples": 336000, "max_tokens": 131},
                "attempts": [{"batch": 2, "status": "PASSED", "recovery_verified": True}],
            })
            original = {"original_recovery_state_sha256": "round-zero"}
            document = {
                "schema_version": "wo0056-recovery-erratum-v1", "work_order": "0056",
                "status": "DIAGNOSTIC_ONLY", "parent_lock_sha256": parent, "admission_sha256": admission_sha,
                "parent_runner_revision": erratum.ORIGINAL_RUNNER, "repaired_runner_revision": "new-commit",
                "repaired_execution_identity_sha256": canonical_sha(identity), "plan_sha256": "plan",
                "envelope_proof_sha256": file_sha256(proof), "fresh_probe_sha256": file_sha256(probe),
                "max_samples": 336000, "max_tokens": 131, "physical_batch": 2, "completed_round": 0,
                "resume_authorized": False, **original,
            }
            record = write("erratum.json", document)
            args = SimpleNamespace(output=out, admission=admission, envelope_proof=proof,
                                   erratum_probe=probe, recovery_erratum=record, stage="check-lock")
            read = lambda path: json.loads(path.read_bytes())
            with patch.multiple(erratum, PARENT_LOCK_SHA=parent, ADMISSION_SHA=admission_sha,
                                committed_json=read), patch.object(erratum, "original_failure_binding",
                                                                 return_value=original) as bound:
                def check(**settings):
                    return erratum.validate_recovery_erratum(
                        args, settings.pop("identity", identity), read_json=read, max_frames=336000,
                        max_tokens=131, runner_revision=settings.pop("runner_revision", "new-commit"), **settings,
                    )

                self.assertEqual(check(), (lock, file_sha256(record)))
                args.stage = "train"
                with self.assertRaisesRegex(ValueError, "not approved optimization"):
                    check()
                with self.assertRaisesRegex(ValueError, "training configuration"):
                    check(identity={**identity, "seed": 17})
                with self.assertRaisesRegex(ValueError, "does not bind"):
                    check(runner_revision="other")
                write("erratum.json", {**document, "resume_authorized": True})
                with self.assertRaisesRegex(ValueError, "locked device"):
                    check(actual_hardware={"device": "other"})
                self.assertEqual(check(actual_hardware=lock["hardware"])[0], lock)
                bound.return_value = {"original_recovery_state_sha256": "tampered"}
                with self.assertRaisesRegex(ValueError, "does not bind"):
                    check()
                bound.return_value = original
                write("probe.json", {"identity": identity, "envelope": {"max_samples": 320000, "max_tokens": 128}})
                with self.assertRaisesRegex(ValueError, "does not bind"):
                    check()


if __name__ == "__main__":
    unittest.main()
