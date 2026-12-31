from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from controlled_synthetic_inputs import (
    Clip, VOICES, audit_sample, check_holdout_independence, exposure_plan,
    read_clips, select_probe_shape, verify_projection,
)
import run_wo56
from run_wo56 import (
    BASE_SHA, EVAL_REV, GATES, NEMO_REV, PRE_AUDIT_PROBE_COMMIT, RATES, ROOT, RUNNER_FILES,
    build_run_lock, fidelity_review_rows, readiness_matches, recover, save_recovery, schedule_sha, verified_base_report,
)
from controlled_synthetic_inputs import canonical_sha


def fixture_clip(key: str, voice: str, wave_index: int, duration: float = 1) -> Clip:
    identifier = f"{key}:{voice}:{wave_index}"
    return Clip(key, voice, wave_index, Path(f"{identifier}.wav"), identifier,
                "Preizkus.", duration, f"native:{identifier}")


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.base = [
            fixture_clip(str(i), f"{gender}{(i + wave_index) % 4 + 1}", wave_index, 1 + i / 16)
            for wave_index in (1, 2) for i in range(16) for gender in "FM"
        ]

    def test_wave_schedule_independent_of_manifest_order(self):
        plan = exposure_plan(self.base, round_size=8)
        self.assertEqual(plan, exposure_plan(self.base[::-1], round_size=8))
        self.assertEqual([len(batch) for batch in plan], [8] * 8)
        self.assertEqual(set(sum(plan, [])), set(self.base))
        self.assertEqual([batch[0].wave for batch in plan], [1] * 4 + [2] * 4)
        self.assertTrue(all(len({clip.key for clip in batch}) == 8 for batch in plan))

    def test_rejects_repeated_gender_pair_even_when_wave_cardinality_matches(self):
        changed = list(self.base)
        first = changed[0]
        changed[0] = fixture_clip(first.key, "M4", first.wave)
        with self.assertRaisesRegex(ValueError, "pairing"):
            exposure_plan(changed, round_size=8)

    def test_fixed_step_budget_with_or_without_supplement(self):
        from controlled_synthetic_inputs import BATCH, PROJECTED_ROWS, ROUNDS, ROUND_SIZE, SUPPLEMENT_ROWS

        self.assertEqual(PROJECTED_ROWS * 4, ROUND_SIZE * ROUNDS)
        self.assertEqual((ROUND_SIZE * ROUNDS) // BATCH, 16_000)
        self.assertEqual(((ROUND_SIZE + SUPPLEMENT_ROWS) * ROUNDS) // BATCH, 16_792)

    def test_supplement_spreads_every_text_across_all_rounds(self):
        supplement = [
            fixture_clip(f"extra-{i}", voice, 1 if voice.startswith("F") else 2, 1 + i / 8)
            for i in range(8) for voice in VOICES
        ]
        with patch("controlled_synthetic_inputs.SUPPLEMENT_ROWS", 8):
            plan = exposure_plan(self.base, supplement, round_size=8)
        self.assertEqual([len(batch) for batch in plan], [16] * 8)
        self.assertEqual(set(sum(plan, [])), set(self.base + supplement))
        for batch in plan:
            self.assertEqual({clip.key for clip in batch if clip.key.startswith("extra-")},
                             {f"extra-{i}" for i in range(8)})

    def test_audit_fixed_voice_and_quartile_coverage(self):
        clips = [fixture_clip(f"clip-{i}", voice, 1, duration=i + 1)
                 for voice in VOICES for i in range(48)]
        sample = audit_sample(clips)
        self.assertEqual(sample, audit_sample(list(reversed(clips))))
        for voice in VOICES:
            for quartile in range(4):
                self.assertEqual(sum(clip.voice == voice and quartile * 12 < clip.duration
                                     <= (quartile + 1) * 12 for clip in sample), 8)

    def test_only_oom_can_change_physical_batch(self):
        passed = {"batch": 2, "status": "PASSED", "recovery_verified": True}
        self.assertEqual(select_probe_shape([passed]), 2)
        fallback = {"batch": 1, "status": "PASSED", "recovery_verified": True}
        self.assertEqual(select_probe_shape([{"batch": 2, "status": "CUDA_OOM"}, fallback]), 1)
        for attempts in ([fallback], [{**passed, "recovery_verified": False}],
                         [{"batch": 2, "status": "FAILED"}, fallback]):
            with self.subTest(attempts=attempts), self.assertRaises(ValueError):
                select_probe_shape(attempts)

    def test_optional_null_family_is_not_an_overlap(self):
        training = [{"target_text": "Danes dežuje.", "template_family_id": None}]
        holdout = [{"target_text": "Otroci berejo.", "template_family_id": None}]
        check_holdout_independence(training, holdout)
        with self.assertRaises(ValueError):
            check_holdout_independence(training, [{"target_text": "DANES DEŽUJE!"}])


class RunLockTests(unittest.TestCase):
    def test_lock_requires_identical_admitted_runner_probe_and_exposure_order(self):
        plan = [[fixture_clip(f"test-{r}-{i}", "F1", 1) for i in range(8)] for r in range(8)]
        identity = {"runner_sha256": "immutable", "platform": "cpu-fixture"}
        admission = {
            "execution_identity_sha256": canonical_sha(identity), "plan_sha256": schedule_sha(plan),
            "runner_revision": "committed", "round_exposures": 8, "exposures": 64,
            "optimizer_steps": 8, "probe_sha256": "probe",
        }
        attempts = [{"batch": 2, "status": "PASSED", "recovery_verified": True}]

        def build(runtime=identity, exposures=plan, probe="probe"):
            return build_run_lock(runtime, {"gpu": "fixture"}, exposures, {"v5": "fixture"},
                                  {"gate": "fixture"}, admission, admission_sha="admission",
                                  probe_sha=probe, attempts=attempts, probe_identity=identity)

        self.assertEqual(build(), build())
        self.assertEqual(build()["admitted_runner_revision"], "committed")
        self.assertEqual(build()["physical_batch"], 2)
        with self.assertRaisesRegex(ValueError, "another immutable runner"):
            build(runtime={**identity, "runner_sha256": "changed"})
        with self.assertRaisesRegex(ValueError, "Exposure plan differs"):
            build(exposures=plan[::-1])
        with self.assertRaisesRegex(ValueError, "Readiness receipt differs"):
            build(probe="different")

    def test_cpu_lock_command_never_enters_gpu_runtime_or_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            paths = (
                "--output", "--checkpoint", "--eval-root", "--nemo-root", "--gate-runs",
                "--synthetic-runs", "--holdout-text", "--wo55-certificate", "--manifest",
                "--text", "--original-text", "--membership", "--selection", "--original-review",
                "--selected-review", "--text-validation", "--admission",
            )
            argv = ["run_wo56.py", "check-lock"]
            for arg in paths:
                argv += [arg, str(directory)]
            with patch.object(sys, "argv", argv), patch.multiple(
                run_wo56, trusted_sources=unittest.mock.DEFAULT,
                invocation_identity=unittest.mock.DEFAULT, evaluation_inputs=unittest.mock.DEFAULT,
                training_inputs=unittest.mock.DEFAULT, check_admission=unittest.mock.DEFAULT,
                exposure_plan=unittest.mock.DEFAULT, plan_run_lock=unittest.mock.DEFAULT,
                gpu_runtime=unittest.mock.DEFAULT, train=unittest.mock.DEFAULT,
            ) as calls, redirect_stdout(io.StringIO()) as output:
                calls["evaluation_inputs"].return_value = ({}, {}, [])
                calls["training_inputs"].return_value = ([], [], {"projection": {"projected_rows": 32_000}})
                calls["plan_run_lock"].return_value = {"candidate": "locked"}
                run_wo56.main()
                self.assertIn(canonical_sha({"candidate": "locked"}), output.getvalue())
                calls["check_admission"].assert_called_once()
                calls["plan_run_lock"].assert_called_once()
                calls["gpu_runtime"].assert_not_called()
                calls["train"].assert_not_called()
                self.assertFalse((directory / "run-lock.local.json").exists())


class FidelityTests(unittest.TestCase):
    def test_external_mismatches_flagged_but_controls_ignore_scores(self):
        rows = [dict(voice=voice, clip=f"{voice}-{i}", base_empty=False,
                     mediaatlas_empty=False, mediaatlas_wer=0, base_wer=99)
                for voice in VOICES for i in range(32)]
        self.assertEqual(len(fidelity_review_rows(rows)[0]), 0)
        controls = [row["clip"] for row in fidelity_review_rows(rows)[1]]
        rows[0]["mediaatlas_wer"] = 40
        rows[1]["base_empty"] = True
        rows[2]["mediaatlas_empty"] = True
        flagged, sampled = fidelity_review_rows(rows[::-1])
        self.assertEqual(len(flagged), 3)
        self.assertEqual(len(sampled), 8)
        self.assertEqual({row["voice"] for row in sampled}, set(VOICES))
        self.assertEqual([row["clip"] for row in sampled], controls)

    def test_original_readiness_does_not_cover_corrected_guard(self):
        # The CI checkout is shallow. Stand in for the historical runner's
        # exact guard values without requiring its Git objects in this unit test.
        blobs = {path: (ROOT / path).read_bytes() for path in RUNNER_FILES}
        script = "scripts/run_wo56.py"
        blobs[script] = blobs[script].replace(b"MAX_SAMPLES = 21 * 16_000", b"MAX_SAMPLES = 20 * 16_000")
        blobs[script] = blobs[script].replace(b"MAX_TOKENS = 131", b"MAX_TOKENS = 128")
        old = canonical_sha({path: hashlib.sha256(blob).hexdigest() for path, blob in blobs.items()})
        previous = {"runner_sha256": old, "cuda": "12.6"}
        current = {"runner_sha256": "new", "cuda": "12.6"}

        def historical_blob(command):
            revision, path = command[-1].split(":", 1)
            self.assertEqual(revision, PRE_AUDIT_PROBE_COMMIT)
            return blobs[path]

        with patch("run_wo56.subprocess.check_output", side_effect=historical_blob):
            self.assertFalse(readiness_matches(previous, current))
            self.assertFalse(readiness_matches(previous, {**current, "cuda": "12.2"}))
            self.assertFalse(readiness_matches({**previous, "runner_sha256": "unknown"}, current))


class ManifestTests(unittest.TestCase):
    def test_supplement_uses_female_first_and_male_second_and_rejects_digest_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            originals = [{"candidate_id": str(i), "target_text": f"Preizkus {i}."} for i in range(794)]
            text = root / "text.jsonl"
            text.write_text("".join(json.dumps(row) + "\n" for row in originals))
            original = min(originals, key=lambda row: hashlib.sha256(
                f"wo55:{row['candidate_id']}".encode()).hexdigest())
            rows = []
            for index, voice in enumerate(VOICES):
                files = []
                for waveform_kind in ("final", "native"):
                    path = root / f"{voice}-{waveform_kind}.wav"
                    with wave.open(str(path), "wb") as stream:
                        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                        offset = 1 if waveform_kind == "final" else 10
                        stream.writeframes(bytes((index + offset, 0)) * 160)
                    files.append((path, hashlib.sha256(path.read_bytes()).hexdigest()))
                (final, final_sha), (native, native_sha) = files
                key = original["candidate_id"]
                rows.append(dict(source_key=key, clip_id=f"{key}:{voice}", wave=1 if index < 4 else 2,
                                 voice_style_id=voice, lang="sl", duration=0.01,
                                 partition_role="selected_training", text=original["target_text"],
                                 audio_filepath=str(final), audio_sha256=final_sha,
                                 native_audio_filepath=str(native), native_audio_sha256=native_sha))
            manifest = root / "manifest.jsonl"

            def check(workers=1):
                manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
                return read_clips(manifest, text, rows=1, supplemental=True, workers=workers)

            clips, accepted = check()
            self.assertEqual(check(workers=2), (clips, accepted))
            self.assertEqual(len(clips), 8)
            self.assertEqual(accepted, [original])
            rows[0]["wave"] = 2
            with self.assertRaisesRegex(ValueError, "Supplement requires"):
                check()
            rows[0]["wave"] = 1
            rows[0]["native_audio_sha256"] = rows[1]["native_audio_sha256"]
            for workers in (1, 2):
                with self.assertRaisesRegex(ValueError, "native waveform"):
                    check(workers=workers)


class ProjectionTests(unittest.TestCase):
    def test_projection_binds_exact_original_rows_and_the_certified_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, excluded, projected = [root / name for name in ("original", "excluded", "projected")]
            rows = [json.dumps({"candidate_id": str(i), "target_text": "Preizkus."}) + "\n"
                    for i in range(64)]
            original.write_text("".join(rows))
            selected = "".join(rows[::2])
            projected.write_text(selected)
            decisions = [{"candidate_id": str(i), "disposition": "EXCLUDED" if i % 2 else "SELECTED"}
                         for i in range(64)]
            excluded.write_text("".join(json.dumps(row) + "\n" for row in decisions))
            with patch("controlled_synthetic_inputs.ORIGINAL_ROWS", 64), patch(
                "controlled_synthetic_inputs.PROJECTED_ROWS", 32,
            ), patch(
                "controlled_synthetic_inputs.CORPUS_SHA", hashlib.sha256(original.read_bytes()).hexdigest(),
            ):
                count, projection = verify_projection(original, excluded, projected)
                self.assertEqual(count, 32)
                self.assertEqual(projection["projected_text_sha256"], hashlib.sha256(selected.encode()).hexdigest())
                projected.write_text("".join(rows[::2][::-1]))
                self.assertNotEqual(projection, verify_projection(original, excluded, projected)[1])
                projected.write_text(selected.replace("Preizkus.", "Spremenjeno.", 1))
                with self.assertRaisesRegex(ValueError, "Projected membership"):
                    verify_projection(original, excluded, projected)
                projected.write_text(selected)
                with excluded.open("a") as stream:
                    stream.write(json.dumps(decisions[0]) + "\n")
                with self.assertRaisesRegex(ValueError, "one quarantine"):
                    verify_projection(original, excluded, projected)


class BaseEvidenceTests(unittest.TestCase):
    def test_reuse_requires_the_same_protocol_and_canonical_content(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "aggregate.json"
            identities = {gate: {"rows": count, "ordered_content_sha256": gate}
                          for gate, count in GATES.items()}
            payload = dict(candidate="base", checkpoint={"sha256": BASE_SHA},
                           repository_commit=EVAL_REV, nemo_revision=NEMO_REV,
                           context={"cache": [56, 3]}, batch_size=1, duration_bucketing=False,
                           target_lang="sl-SI", hardware={"precision": "fp32", "tf32": False},
                           gates=identities)
            report.write_text(json.dumps(payload))
            self.assertEqual(verified_base_report(report, identities), payload)
            report.write_text(json.dumps({**payload, "batch_size": 8}))
            with self.assertRaises(ValueError):
                verified_base_report(report, identities)
            report.write_text(json.dumps(payload))
            changed = {gate: {**identity, "ordered_content_sha256": "wrong"}
                       for gate, identity in identities.items()}
            with self.assertRaises(ValueError):
                verified_base_report(report, changed)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class RecoveryTests(unittest.TestCase):
    def test_round_state_restores_optimizer_rng_buffers_and_rejects_digest_drift(self):
        import torch

        model = torch.nn.Module()
        groups = []
        for name, rate in RATES.items():
            layer = torch.nn.Linear(2, 1)
            model.add_module(name, layer)
            groups.append({"name": name, "params": list(layer.parameters()), "lr": rate})
        model.register_buffer("volatile", torch.ones(1), persistent=False)
        optimizer = torch.optim.AdamW(groups, weight_decay=0)
        state_rng = torch.get_rng_state()
        history = [{"round": 1, "exposures": 8, "steps": 1}]
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory))
            with patch.object(torch.cuda, "get_rng_state", return_value=state_rng):
                save_recovery(args, torch, model=model, optimizer=optimizer, completed_round=1,
                              lock_sha="lock", history=history, round_length=8)
            model.volatile.zero_()
            with patch.object(torch.cuda, "set_rng_state") as restore_cuda:
                self.assertEqual(recover(args, torch, model, optimizer, lock_sha="lock", round_length=8),
                                 (1, history))
                self.assertTrue(torch.equal(restore_cuda.call_args.args[0], state_rng))
            self.assertEqual(float(model.volatile[0]), 1.0)
            self.assertTrue(torch.equal(torch.get_rng_state(), state_rng))
            with self.assertRaisesRegex(ValueError, "does not bind"):
                recover(args, torch, model, optimizer, lock_sha="another", round_length=8)
            with (args.output / "recovery/slot-1.local.pt").open("ab") as stream:
                stream.write(b"altered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                recover(args, torch, model, optimizer, lock_sha="lock", round_length=8)


if __name__ == "__main__":
    unittest.main()
