"""One-time, parent-lock-preserving WO0056 recovery erratum verification."""
from __future__ import annotations

from pathlib import Path

from controlled_synthetic_inputs import canonical_sha, committed_json, json_rows, select_probe_shape
from slaif_asr.batched_streaming import file_sha256

PARENT_LOCK_SHA = "4a2def9a81e6cb1aa6ce4624143178768d10614c6992f244ff5511eae83c6be1"
ADMISSION_SHA = "540413c26e21450c548e3802fd613f017829f9a4e887f06475d10a22f651b740"
ORIGINAL_RUNNER = "103299605c579d006c757aea26cf0af0c1078d09"


def expect_exact(actual: dict, expected: dict, message: str) -> None:
    if any(type(actual.get(key)) is not type(value) or actual[key] != value for key, value in expected.items()):
        raise ValueError(message)


def original_failure_binding(args, read_json) -> dict:
    run = args.output
    lock_file = run / "run-lock.local.json"
    marker_file = run / "recovery/complete.local.json"
    state_path = run / "recovery/slot-0.local.pt"
    claim_file = args.gpu_lock.resolve().parent / "wo0056-training-claim.local.json"
    original_log = run / "training.local.log"
    progress = run / "progress.local.ndjson"
    lock = read_json(lock_file)
    if canonical_sha(lock) != PARENT_LOCK_SHA or file_sha256(args.admission) != ADMISSION_SHA:
        raise ValueError("This erratum is limited to the exact original WO0056 lock and admission")
    marker = read_json(marker_file)
    expect_exact(marker, {"lock_sha": PARENT_LOCK_SHA, "round": 0, "slot": 0, "sha256": file_sha256(state_path)},
                 "Original round-0 recovery was altered")
    if read_json(claim_file) != {"run_lock_sha256": PARENT_LOCK_SHA, "private_run_root": str(run)}:
        raise ValueError("Original one-run claim does not bind this output root")
    stage = (run / "supervisor-state.local.tsv").read_text().strip().split("\t")[-1]
    if stage != "TRAIN_FAILED" or (run / "final-complete.local.json").exists():
        raise ValueError("Erratum requires failure of the original run before final checkpoint")
    if "WO0056 blocked (ValueError)." not in original_log.read_text().splitlines()[-1]:
        raise ValueError("Original supervisor did not record the expected guard failure")
    last_logged = max(r.get("step", 0) for r in json_rows(progress))
    if last_logged != 500:
        raise ValueError("Original progress differs from the verified round-1 interruption")
    return {
        "original_lock_file_sha256": file_sha256(lock_file),
        "original_claim_sha256": file_sha256(claim_file),
        "original_checkpoint_sha256": lock["parent_sha256"],
        "original_recovery_marker_sha256": file_sha256(marker_file),
        "original_recovery_state_sha256": marker["sha256"],
        "original_training_log_sha256": file_sha256(original_log),
        "original_progress_sha256": file_sha256(progress),
    }


def validate_recovery_erratum(args, identity, *, read_json, runner_revision, max_frames, max_tokens,
                              actual_hardware=None, check_original=True) -> tuple[dict, str]:
    erratum = committed_json(args.recovery_erratum)
    proof = read_json(args.envelope_proof)
    probe = read_json(args.erratum_probe)
    lock = read_json(args.output / "run-lock.local.json")
    if canonical_sha(lock) != PARENT_LOCK_SHA or file_sha256(args.admission) != ADMISSION_SHA:
        raise ValueError("Wrong immutable original lock or admission")
    parent_identity = {key: lock[key] for key in identity}
    if any(value != parent_identity[key] for key, value in identity.items() if key != "runner_sha256"):
        raise ValueError("The erratum changed the locked training configuration or runtime")
    fields = {
        "schema_version": "wo0056-recovery-erratum-v1", "work_order": "0056",
        "status": "DIAGNOSTIC_ONLY", "parent_lock_sha256": PARENT_LOCK_SHA,
        "admission_sha256": ADMISSION_SHA, "parent_runner_revision": ORIGINAL_RUNNER,
        "repaired_runner_revision": runner_revision, "repaired_execution_identity_sha256": canonical_sha(identity),
        "envelope_proof_sha256": file_sha256(args.envelope_proof),
        "fresh_probe_sha256": file_sha256(args.erratum_probe),
        "max_samples": max_frames, "max_tokens": max_tokens, "physical_batch": 2,
        "plan_sha256": lock["plan_sha256"], "completed_round": 0,
    }
    if check_original:
        fields.update(original_failure_binding(args, read_json))
    expect_exact(erratum, fields, "Erratum does not bind the exact recovery, runner, proof and probe")
    expect_exact(proof, {
        "schema_version": "wo0056-envelope-proof-v1", "runner_revision": runner_revision,
        "parent_lock_sha256": PARENT_LOCK_SHA, "admission_sha256": ADMISSION_SHA,
        "plan_sha256": lock["plan_sha256"], "exposures_checked": 134336,
        "distinct_targets_checked": 32792, "base_checkpoint_sha256": lock["parent_sha256"],
        "otf_revision": lock["otf_revision"], "profile_sha256": lock["profile_sha256"],
    }, "Wrong full-schedule envelope proof")
    expect_exact(proof["reproduced_original_guard_failure"], {
        "round": 1, "step_in_round": 528, "message": "Prepared batch outside the readiness envelope",
    }, "Wrong original guard failure proof")
    if not (320000 < proof["max_transformed_frames_bound"] <= max_frames
            and 128 < proof["max_target_tokens"] <= max_tokens):
        raise ValueError("The adjusted guard does not cover the demonstrated maxima")
    if (probe["identity"] != identity or probe["hardware"] != lock["hardware"]
            or probe["envelope"] != {"max_samples": max_frames, "max_tokens": max_tokens}
            or select_probe_shape(probe["attempts"]) != 2
            or (actual_hardware is not None and actual_hardware != lock["hardware"])):
        raise ValueError("Fresh probe did not establish the corrected envelope on the locked device")
    if args.stage in {"train", "evaluate"} and erratum.get("resume_authorized") is not True:
        raise ValueError("Reviewer has not approved optimization under this erratum")
    return lock, file_sha256(args.recovery_erratum)
