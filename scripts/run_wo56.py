"""WO0056 private preflight, readiness, fidelity audit, training and replay."""
from __future__ import annotations

import argparse
import ast
import fcntl
import gc
import hashlib
import html
import importlib.metadata
import json
import os
import random
import runpy
import subprocess
import sys
import time
from pathlib import Path

# Spawned OTF workers import the same pinned implementation as the parent.
ROOT = Path(__file__).resolve().parents[1]
OTF = Path(os.environ.get("WO56_OTF_ROOT", ROOT / ".external/wo56-otf")).resolve()
if OTF.is_dir():
    sys.path.insert(0, str(OTF))
else:
    sys.path.insert(0, str(ROOT))

from controlled_synthetic_inputs import (
    BATCH, EVAL_REV, OTF_REV, PROBE_SHAPES, PROFILE_SHA, ROUNDS, ROUND_SIZE,
    SEED, SUPPLEMENT_ROWS, audit_sample, canonical_sha, check_holdout_independence,
    committed_json, exposure_plan, git_head, json_rows, read_clips, require_clean_pin,
    select_probe_shape, validate_wo55, verify_projection,
)
from slaif_asr.batched_streaming import (
    NvidiaSmiMonitor, StreamingRecord, build_nemo_command, file_sha256, make_batches,
    newest_streaming_output, parse_monitor_csv, parse_sentinel_predictions,
    validate_prediction_ids, write_nemo_manifest,
)
from slaif_asr.data_quality import canonical_json_sha256, load_protected_index
from slaif_asr.real_eval import atomic_write_json, normalize_sl_asr_text
from slaif_asr.tts import validate_wav

BASE_SHA = "210214ed94039bf6bfbb9a047c7fa289628db75b103e2bf6381fa78285436a74"
NEMO_REV = "8044a3924bfcfe8ef71d792bb73bf274fe853575"
RATES = {"decoder": 5e-4, "joint": 5e-4, "encoder_all_layers": 5e-6, "fusion_bridge": 5e-5}
COUNTS = (14_940_160, 9_455_648, 604_545_024, 4_459_520)
MAX_SAMPLES = 21 * 16_000
MAX_TOKENS = 131
PIPER = "sl-corpus-v2-independent-synthetic-holdout-v1"
SUPERTONIC = "sl-corpus-v2-supertonic3-multivoice-v1"
HOLDOUT_SHA = "078fab68fe82914fb1dfb0755c3fcc3f1603dae2dc52adf9397c9d5080c08fc5"
GATES = {"fleurs-sl-si-test-full-v2": 834, "artur-j-public-gate-v1": 256}
PROTECTED_INDEX_SHA = {
    "artur-j-public-gate-v1.index.json": "514aabe4a7b76aa93223a7543d59ad3758860fa2873e4f8122b35e1236a6eaad",
    "fleurs-sl-si-test-full-v2.index.json": "a5467700d3118c3082985b75b4219d722769b8f5714a8734488e8e806121786b",
}
CORE_PREFIXES = ("decoder.", "joint.", "encoder.layers.", "prompt_kernel.")
PRE_AUDIT_PROBE_COMMIT = "bf9d21feea7ccfbff15df80443e20bd13a441da3"
RUNNER_FILES = (
    "scripts/run_wo56.py", "scripts/controlled_synthetic_inputs.py",
    "docs/work-orders/0056-controlled-synthetic-run.md", "docs/adr/0010-wo0056-surface08.md",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def trusted_sources(args) -> dict:
    require_clean_pin(OTF, OTF_REV)
    require_clean_pin(args.eval_root, EVAL_REV)
    require_clean_pin(args.nemo_root, NEMO_REV)
    require_clean_pin(ROOT, git_head(ROOT))
    if file_sha256(args.checkpoint) != BASE_SHA:
        raise ValueError("Unexpected untouched base checkpoint")
    profile = OTF / "configs/augmentation/scale200_transcript_preserving_v1.json"
    if file_sha256(profile) != PROFILE_SHA:
        raise ValueError("Unexpected augmentation profile")
    return runpy.run_path(str(args.eval_root / "scripts/compare_streaming_asr.py"))


def evaluation_inputs(args, recipe: dict) -> tuple[dict, dict, list[dict]]:
    splits, identities = {}, {}
    for gate, count in GATES.items():
        root = args.gate_runs / "evaluation-gates" / gate
        meta = read_json(args.eval_root / "docs/evaluation-gates" / f"{gate}.metadata.json")
        records = recipe["verify_gate"](root, meta)
        if len(records) != count:
            raise ValueError("Immutable gate incomplete")
        splits[gate] = records
        identities[gate] = {
            "manifest_sha256": file_sha256(root / "manifest.jsonl"),
            "ordered_content_sha256": meta["public_metadata_hash"],
            "rows": count,
        }

    if file_sha256(args.holdout_text) != HOLDOUT_SHA:
        raise ValueError("Wrong independent holdout text")
    holdout = list(json_rows(args.holdout_text))
    texts = {row["candidate_id"]: row for row in holdout}
    certificates = args.eval_root / "docs/data-certificates"
    piper = args.synthetic_runs / "data-quality" / PIPER / "audio-manifest.local.jsonl"
    supertonic = args.synthetic_runs / "data-quality" / SUPERTONIC / "holdout-audio-manifest.local.jsonl"
    cert = read_json(certificates / f"{PIPER}-audio.json")
    if len(holdout) != 96 or len(texts) != 96 or cert["status"] != "AUDIO_ACCEPTED":
        raise ValueError("Incomplete independent holdout")
    if file_sha256(piper) != cert["audio_manifest_sha256"]:
        raise ValueError("Incorrect certified Piper holdout")
    piper_rows = list(json_rows(piper))
    if (len(piper_rows) != 96 or {row["candidate_id"] for row in piper_rows} != texts.keys()
            or any(row["text"] != texts[row["candidate_id"]]["target_text"]
                   or row["utterance_family_id"] != texts[row["candidate_id"]]["utterance_family_id"]
                   or row["partition_role"] != "synthetic_holdout"
                   or row["source_type"] != "synthetic_tts" for row in piper_rows)):
        raise ValueError("Independent holdout membership or text mismatch")
    if supertonic.exists():
        # The exact WO0050 paired verifier requires both certified voices.
        recipe["synthetic_splits"].__globals__["REPO_ROOT"] = args.eval_root
        paired, digests = recipe["synthetic_splits"](args.synthetic_runs)
        splits.update(paired)
        identities.update({name: {**identity, "rows": 96} for name, identity in digests.items()})
    else:
        verified = []
        seen = set()
        for index, row in enumerate(piper_rows):
            path = piper.parent / "audio/final-16000" / Path(row["audio_filepath"]).name
            info = validate_wav(path, sample_rate=16_000)
            if (info.sha256 != row["audio_sha256"] or info.sha256 in seen
                    or abs(info.duration_seconds - row["duration_seconds"]) > 0.000001):
                raise ValueError("Independent holdout waveform mismatch")
            seen.add(info.sha256)
            verified.append(StreamingRecord(f"piper-{index}", str(path), row["duration_seconds"],
                                            row["text"], index, row))
        splits["synthetic-holdout-piper"] = verified
        identities["synthetic-holdout-piper"] = {
            "manifest_sha256": file_sha256(piper), "rows": 96,
            "ordered_content_sha256": recipe["public_manifest_hash"]([
                {key: row[key] for key in ("audio_sha256", "target_text_sha256")} for row in piper_rows
            ]),
        }
    return splits, identities, holdout


def v5_inputs(args) -> tuple:
    primary = read_json(args.wo55_certificate)
    count, projection = verify_projection(args.original_text, args.membership, args.text)
    validate_wo55(primary, args.manifest, args.text_validation, projection, args.selection,
                   args.original_review, args.selected_review)
    validate_text_receipt(read_json(args.text_validation), count, projection["projected_text_sha256"],
                          args.protected_index, primary["input_sha256"])
    base, originals = read_clips(args.manifest, args.text, rows=count)
    original_reviews = {row["candidate_id"]: row for row in json_rows(args.original_review)}
    selected_reviews = list(json_rows(args.selected_review))
    if (len(selected_reviews) != count
            or {row["candidate_id"] for row in selected_reviews} != {row["candidate_id"] for row in originals}
            or any(row["outcome"] != "ACCEPT" or row != original_reviews.get(row["candidate_id"])
                   for row in selected_reviews)):
        raise ValueError("Curated review must be the unchanged original human approval subset")
    identities = {
        "wo55_certificate_sha256": file_sha256(args.wo55_certificate),
        "manifest_sha256": file_sha256(args.manifest), "projection": projection,
        "text_validation_sha256": file_sha256(args.text_validation),
        "selection_sha256": file_sha256(args.selection), "selected_review_sha256": file_sha256(args.selected_review),
    }
    return base, originals, identities


def supplement_options(args) -> tuple:
    return (args.supplement_certificate, args.supplement_text, args.supplement_manifest,
            args.supplement_selected, args.supplement_rights, args.supplement_standalone_validation)


def validate_text_receipt(report: dict, count: int, text_sha: str,
                          index_paths: list[Path], certificate_inputs: dict) -> None:
    checks = {"retired_hash_checks", "record_schema", "metadata_leakage", "fingerprints",
              "carrier_detection", "template_family_discovery", "cross_partition",
              "fuzzy_similarity", "protected_indexes", "linguistic_review"}
    policy = read_json(ROOT / "configs/data_quality/training_text_v1.json")
    if (report.get("configuration_sha256") != canonical_json_sha256(policy)
            or report.get("final_text_status") != "TEXT_ACCEPTED"
            or report.get("row_counts") != {"selected_training": count, "synthetic_holdout": 96}
            or report.get("input_partition_byte_hashes") !=
            {"selected_training": text_sha, "synthetic_holdout": HOLDOUT_SHA}
            or report["linguistic_review"]["outcome_counts"] != {"ACCEPT": count + 96}
            or report["checks"].keys() != checks
            or any(status != "PASSED" for status in report["checks"].values())):
        raise ValueError("Text validation does not certify this training/holdout collection")
    indexes = report["protected_indexes"]
    if {entry["gate_id"] for entry in indexes} != set(GATES) or len(indexes) != len(GATES):
        raise ValueError("Text validation lacks both original protected-only indexes")
    if len(index_paths) != len(GATES) or {path.name for path in index_paths} != PROTECTED_INDEX_SHA.keys():
        raise ValueError("Provide both pinned private protected indexes")
    expected = {}
    for path in index_paths:
        if file_sha256(path) != PROTECTED_INDEX_SHA[path.name] or certificate_inputs.get(path.name) != PROTECTED_INDEX_SHA[path.name]:
            raise ValueError("Wrong pinned protected index digest")
        checked = load_protected_index(path).public_identity()
        expected[checked["gate_id"]] = checked
    for entry in indexes:
        gate = entry["gate_id"]
        metadata = read_json(ROOT / "docs/evaluation-gates" / f"{gate}.metadata.json")
        # A relocated manifest can have different path bytes. The exact index
        # and both original reference-manifest digests still must match.
        if (entry != expected[gate] or entry["manifest_sha256"] != entry["metadata_manifest_sha256"]
                or entry["reference_manifest_sha256"] != metadata["reference_manifest_sha256"]
                or entry["metadata_reference_manifest_sha256"] != metadata["reference_manifest_sha256"]
                or entry["row_count"] != GATES[gate]
                or entry["normalizer"] != "sl-asr-normalization-v1"):
            raise ValueError("Wrong immutable protected index identity")


def supplement_inputs(args) -> tuple:
    if not all(supplement_options(args)):
        raise ValueError("Supplement requires the complete standalone provenance")
    cert = read_json(args.supplement_certificate)
    originals_sha = "42b998338222dfc65b42b1840716c5419180691d50fc506177592103cc2482ad"
    selected_sha = file_sha256(args.supplement_selected)
    rights_sha = file_sha256(args.supplement_rights)
    standalone_sha = file_sha256(args.supplement_standalone_validation)
    expected = {
        "schema_version": "1.0", "work_order": "0055-supplement", "training_work_order": "0056",
        "scope": "DIAGNOSTIC_ONLY", "internal_only": True, "audio_status": "STAGE9_PASSED",
        "semantic_rows": SUPPLEMENT_ROWS, "holdout_rows": 96, "audio_rows": 6336,
        "training_authorized": False, "training_eligible": False, "pronunciation_review": "PENDING",
        "mixed_training_joint_text_review": "REQUIRED",
        "mixed_training_base_wav_overlap_review": "REQUIRED",
        "manifest_sha256": file_sha256(args.supplement_manifest), "selected_sha256": selected_sha,
        "rights_sha256": rights_sha, "text_validation_sha256": standalone_sha,
        "standalone_text_validation_sha256": standalone_sha,
        "model_revision": "724fb5abbf5502583fb520898d45929e62f02c0b",
        "asset_tree_sha256": "c2ef7787750f10636ba30fbe426411802c09fdc0764e2935cca51be42d906136",
    }
    if (any(cert.get(key) != value for key, value in expected.items())
            or cert["stage9"]["status"] != "PASSED" or cert["stage9"]["outlier_count"] != 0
            or cert["input_sha256"]["approved-originals.local.jsonl"] != originals_sha
            or file_sha256(args.supplement_text) != originals_sha):
        raise ValueError("Supplement certificate failed verification")
    rights = read_json(args.supplement_rights)
    if (rights.get("authority") != "OPERATOR_CONFIRMED" or rights.get("internal_tts") is not True
            or rights.get("internal_asr_training") is not True
            or rights.get("publication_authorized") is not False
            or rights.get("selected_sha256") != selected_sha
            or rights.get("approved_originals_sha256") != originals_sha):
        raise ValueError("Supplement rights decision is missing or mismatched")
    supplement, added = read_clips(
        args.supplement_manifest, args.supplement_text, rows=SUPPLEMENT_ROWS, supplemental=True,
    )
    if [{**row, "partition_role": "selected_training"} for row in added] != list(json_rows(args.supplement_selected)):
        raise ValueError("Supplement admitted text is not the fixed first 792 originals")
    validate_text_receipt(read_json(args.supplement_standalone_validation), SUPPLEMENT_ROWS,
                          selected_sha, args.protected_index, cert["input_sha256"])
    identities = {
        "supplement_certificate_sha256": file_sha256(args.supplement_certificate),
        "supplement_manifest_sha256": expected["manifest_sha256"],
        "supplement_text_sha256": originals_sha, "supplement_selected_sha256": selected_sha,
        "supplement_rights_sha256": rights_sha, "supplement_standalone_validation_sha256": standalone_sha,
    }
    return supplement, added, identities


def training_inputs(args, holdout: list[dict]) -> tuple:
    base, originals, v5_ids = v5_inputs(args)
    check_holdout_independence(originals, holdout)
    identities = {"v5": v5_ids}
    supplement = []
    if any(supplement_options(args)) or args.joint_validation:
        if not args.joint_validation:
            raise ValueError("Training with supplement requires passing joint text validation")
        supplement, added, supplement_ids = supplement_inputs(args)
        v5_bytes = args.text.read_bytes()
        combined = hashlib.sha256(
            (v5_bytes if v5_bytes.endswith(b"\n") else v5_bytes + b"\n") +
            args.supplement_selected.read_bytes()
        ).hexdigest()
        combined_report = read_json(args.joint_validation)
        primary_cert = read_json(args.wo55_certificate)
        if (primary_cert["canonical_text_validation_sha256"]["joint"] != file_sha256(args.joint_validation)
                or primary_cert.get("cross_bank_wav_digest_check") != "PASSED"
                or primary_cert.get("supplement_manifest_sha256") != supplement_ids["supplement_manifest_sha256"]
                or combined_report.get("corpus_id") != "wo0055-32000-joint-official"
                or combined_report.get("repository_revision") != primary_cert["selector_revision"]):
            raise ValueError("Curated and supplemental Stage 9 receipts do not certify the joint inputs")
        validate_text_receipt(combined_report, len(originals) + SUPPLEMENT_ROWS, combined,
                              args.protected_index, read_json(args.wo55_certificate)["input_sha256"])
        if combined_report["protected_indexes"] != read_json(args.text_validation)["protected_indexes"]:
            raise ValueError("Joint text validation used different protected indexes")
        check_holdout_independence(added, holdout)
        if {c.key for c in base} & {c.key for c in supplement}:
            raise ValueError("Supplement reuses a v5 candidate ID")
        if ({digest for c in base for digest in (c.sha, c.native_sha)}
                & {digest for c in supplement for digest in (c.sha, c.native_sha)}):
            raise ValueError("Supplement native or final audio overlaps v5")
        identities.update({"supplement": supplement_ids,
                           "joint_validation_sha256": file_sha256(args.joint_validation)})
    return base, supplement, identities


def invocation_identity(args) -> dict:
    packages = ("torch", "torchaudio", "numpy", "numba", "llvmlite", "cuda-bindings",
                "nemo_toolkit", "lightning", "scipy", "librosa", "soxr", "soundfile")
    cuda = Path(os.environ["CUDA_HOME"]).resolve()
    nvcc = cuda / "bin/nvcc"
    version = subprocess.check_output([str(nvcc), "--version"], text=True)
    if "V12.6.85" not in version or Path(os.environ["CUDA_PATH"]).resolve() != cuda:
        raise ValueError("Expected the pinned CUDA 12.6 compiler")
    if sys.version_info[:3] != (3, 12, 16):
        raise ValueError("Unexpected Python runtime")
    versions = {package: importlib.metadata.version(package) for package in packages}
    expected = {
        "torch": "2.7.1+cu126", "torchaudio": "2.7.1+cu126", "numpy": "2.2.6",
        "numba": "0.63.0b1", "llvmlite": "0.46.0", "cuda-bindings": "12.9.11",
        "nemo_toolkit": "3.1.0+8044a39", "lightning": "2.4.0", "scipy": "1.18.1",
        "librosa": "1.0.1", "soxr": "1.2.0", "soundfile": "0.14.0",
    }
    if versions != expected:
        raise ValueError("Isolated environment packages differ from the WO0056 pin")
    return {
        "runner_sha256": canonical_sha({
            path: file_sha256(ROOT / path) for path in RUNNER_FILES
        }), "otf_revision": OTF_REV, "evaluation_recipe": EVAL_REV,
        "nemo_revision": NEMO_REV, "parent_sha256": BASE_SHA, "profile_sha256": PROFILE_SHA,
        "nvcc_sha256": file_sha256(nvcc), "packages": versions,
        "precision": "FP32", "tf32": False, "seed": SEED,
        "surface": "SURFACE_08_FULL_ENCODER", "rates": RATES,
        "optimizer": "AdamW", "betas": [0.9, 0.999], "epsilon": 1e-8, "weight_decay": 0.0,
        "scheduler": "none", "gradient_clipping": "none", "effective_batch": BATCH,
    }


def gpu_runtime(args, recipe: dict) -> tuple:
    recipe["ensure_gpu_idle"](physical_gpu_index="1", max_memory_mib=1024, max_utilization_percent=5)
    hardware = recipe["device_info"]()
    import nemo
    import torch

    if Path(nemo.__file__).resolve().parent.parent != args.nemo_root.resolve():
        raise ValueError("NeMo imported from another checkout")
    if torch.__version__ != "2.7.1+cu126" or torch.version.cuda != "12.6":
        raise ValueError("Unexpected PyTorch CUDA build")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch, hardware


def restore_model(args):
    from nemo.collections.asr.models import ASRModel
    from slaif_asr.trainable_surface_sweep import (
        SURFACE08_ALLOWED_TRAINABLE_PREFIXES, configure_surface08_trainable,
    )

    if SURFACE08_ALLOWED_TRAINABLE_PREFIXES != CORE_PREFIXES:
        raise ValueError("Surface08 prefix drift")

    model = ASRModel.restore_from(str(args.checkpoint), map_location="cuda:0").float().eval()
    model.spec_augmentation = None
    surface = configure_surface08_trainable(model)
    if (surface.decoder_parameter_count, surface.joint_parameter_count,
        surface.encoder_all_layers_parameter_count, surface.fusion_bridge_parameter_count) != COUNTS:
        raise ValueError("Surface08 parameter counts differ from Experiment 0031")
    model.train()
    # Keep the parent encoder's training behavior while freezing its frontend and other children.
    for name, module in model.named_children():
        if name not in ("encoder", "decoder", "joint", "prompt_kernel"):
            module.eval()
    for name, module in model.encoder.named_children():
        if name != "layers":
            module.eval()
    loss = model.joint.loss if model.joint.fuse_loss_wer else model.loss
    loss.reduction = "mean_batch"
    return model


def tensor_hash(tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(f"{value.dtype}:{tuple(value.shape)}:".encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def snapshot(model) -> dict:
    from slaif_asr.prompt_column import derive_prompt_column_selection

    parameters = {name: tensor_hash(param) for name, param in model.named_parameters()}
    buffers = {name: tensor_hash(buffer) for name, buffer in model.named_buffers()}
    prompt = derive_prompt_column_selection(model, "sl-SI")
    from omegaconf import OmegaConf

    config = OmegaConf.to_container(model.cfg.tokenizer, resolve=True)
    for artifact in ("dir", "model_path", "vocab_path", "spe_tokenizer_vocab"):
        config.pop(artifact, None)
    model_proto = model.tokenizer.tokenizer.serialized_model_proto()
    if not model_proto:
        raise ValueError("Restored SentencePiece tokenizer contains no model bytes")
    settings = canonical_sha({
        "tokenizer_options": config, "tokenizer_sha256": hashlib.sha256(model_proto).hexdigest(),
        "defaults": OmegaConf.to_container(model.cfg.model_defaults, resolve=True),
        "prompt_index": prompt.prompt_index,
        "labels": list(model.cfg.labels),
    })
    return {"parameters": parameters, "buffers": buffers, "identity": settings}


def check_integrity(model, initial: dict, *, allow_updates: bool) -> dict:
    current = snapshot(model)
    if (current["identity"] != initial["identity"]
            or any(current[k].keys() != initial[k].keys() for k in ("parameters", "buffers"))):
        raise ValueError("Model or prompt/tokenizer identity changed")
    changed = {key: [name for name, digest in current[key].items() if digest != initial[key][name]]
               for key in ("parameters", "buffers")}
    params = dict(model.named_parameters())
    if any(not (allow_updates and params[name].requires_grad and name.startswith(CORE_PREFIXES))
           for name in changed["parameters"]):
        raise ValueError("Unauthorized parameter update")
    if any(not name.startswith(CORE_PREFIXES) or name.rsplit(".", 1)[-1]
           not in {"running_mean", "running_var", "num_batches_tracked"} for name in changed["buffers"]):
        raise ValueError("Unexpected buffer update")
    by_group = {
        group: sum(name.startswith(prefix) for name in changed["parameters"])
        for group, prefix in zip(("decoder", "joint", "encoder_all_layers", "fusion_bridge"), CORE_PREFIXES, strict=True)
    }
    return {"changed_trainable_tensors": len(changed["parameters"]),
            "changed_parameters_by_group": by_group,
            "changed_running_stat_buffers": len(changed["buffers"])}


def check_gradients(model) -> None:
    from slaif_asr.emission_rnnt_finetune import finite_grad_norm

    if any(param.grad is not None and not param.requires_grad for param in model.parameters()):
        raise ValueError("Gradient on a frozen parameter")
    params = trainable_parameters_surface08(model)
    if any(param.grad is None for param in params) or not finite_grad_norm(params)[1]:
        raise ValueError("Missing or non-finite trainable gradient")


def trainable_parameters_surface08(model) -> list:
    return [param for param in model.parameters() if param.requires_grad]


def backward(model, batch: tuple, prompt: int, torch) -> float:
    from slaif_asr.emission_rnnt_finetune import rnnt_audio_loss

    loss = rnnt_audio_loss(model, batch, prompt, frozen_encoder_no_grad=False)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite RNNT loss")
    scaled = loss * (batch[0].shape[0] / BATCH)
    scaled.backward()
    return float(scaled.detach())


def dummy_otf(scratch: Path, model, shape: int, prompt: int, torch) -> None:
    import wave
    import numpy as np
    from slaif_asr.otf_augmentation_dataset import CleanAudioRecord, MicrobatchTask, iter_prefetched_microbatches

    wave_path = scratch / "dummy.wav"
    pcm = (1800 * np.sin(np.arange(32_000) * (2 * np.pi * 220 / 16_000))).astype("<i2")
    with wave.open(str(wave_path), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())
    record = CleanAudioRecord("dummy", "F1", file_sha256(wave_path), wave_path, 2.0, "To je preizkus.")
    profiles = read_json(OTF / "configs/augmentation/scale200_transcript_preserving_v1.json")["augmentation_profiles"]
    tasks = [
        MicrobatchTask(index // shape, tuple((record, item) for item in range(index, index + shape)))
        for index in range(0, BATCH, shape)
    ]
    seen = 0
    for delivery in iter_prefetched_microbatches(
        tasks, profiles, num_workers=3, prefetch_microbatches=16,
        corpus_id="sl-corpus-v5-scale8000-training-v1",
        augmentation_key="scale8000-otf-transcript-preserving-v1",
        algorithm_version="otf-transcript-preserving-v1",
    ):
        batch = prepare_batch(model, delivery.prepared.waveforms, [record.transcript] * shape, torch)
        backward(model, batch, prompt, torch)
        seen += len(delivery.task.exposures)
    if seen != BATCH:
        raise ValueError("Dummy OTF probe lost an exposure")
    check_gradients(model)


def probe_recovery(scratch: Path, args, model, torch) -> None:
    from types import SimpleNamespace
    from slaif_asr.trainable_surface_sweep import surface08_optimizer_parameter_groups

    receipt = SimpleNamespace(output=scratch)
    optimizer = torch.optim.AdamW(surface08_optimizer_parameter_groups(model, RATES), weight_decay=0)
    saved = snapshot(model)
    lock_sha = canonical_sha({"purpose": "WO0056 dummy no-update recovery"})
    save_recovery(receipt, torch, model=model, optimizer=optimizer, completed_round=0,
                  lock_sha=lock_sha, history=[], round_length=ROUND_SIZE)
    expected_cpu = torch.rand(3)
    expected_cuda = torch.rand(3, device="cuda:0").cpu()
    # Restore a second model from the untouched base to exercise tokenizer extraction
    # paths independently, then load the exact no-update recovery state.
    restored = restore_model(args)
    resumed_optimizer = torch.optim.AdamW(surface08_optimizer_parameter_groups(restored, RATES), weight_decay=0)
    completed, history = recover(receipt, torch, restored, resumed_optimizer,
                                  lock_sha=lock_sha, round_length=ROUND_SIZE)
    if (completed or history or resumed_optimizer.state or snapshot(restored) != saved
            or not torch.equal(expected_cpu, torch.rand(3))
            or not torch.equal(expected_cuda, torch.rand(3, device="cuda:0").cpu())):
        raise ValueError("Dummy no-update checkpoint recovery mismatch")


def probe(args, recipe: dict, identity: dict) -> None:
    from tempfile import TemporaryDirectory
    from slaif_asr.prompt_column import derive_prompt_column_selection

    probe_path = args.output / "probe.local.json"
    if probe_path.exists():
        raise FileExistsError("Readiness output already exists")
    torch, hardware = gpu_runtime(args, recipe)
    attempts = []
    for shape in PROBE_SHAPES:
        model = restore_model(args)
        initial = snapshot(model)
        prompt = derive_prompt_column_selection(model, "sl-SI").prompt_index
        torch.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        signal = targets = counts = lengths = None
        recovered = False
        with TemporaryDirectory(dir=args.output, prefix="dummy-probe-") as directory:
            scratch = Path(directory)
            try:
                dummy_otf(scratch, model, shape, prompt, torch)
                model.zero_grad(set_to_none=True)
                signal = torch.randn((shape, MAX_SAMPLES), device="cuda:0") * 0.02
                targets = torch.ones((shape, MAX_TOKENS), device="cuda:0", dtype=torch.long)
                counts = torch.full((shape,), MAX_SAMPLES, device="cuda:0", dtype=torch.long)
                lengths = torch.full((shape,), MAX_TOKENS, device="cuda:0", dtype=torch.long)
                for _ in range(BATCH // shape):
                    backward(model, (signal, counts, targets, lengths), prompt, torch)
                check_gradients(model)
                torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                status = "CUDA_OOM"
            else:
                status = "PASSED"
                model.zero_grad(set_to_none=True)
                probe_recovery(scratch, args, model, torch)
                recovered = True
        integrity = check_integrity(model, initial, allow_updates=False)
        attempts.append({"batch": shape, "status": status, **integrity, "recovery_verified": recovered,
                         "peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1)})
        del model, signal, targets, counts, lengths
        gc.collect()
        torch.cuda.empty_cache()
        if status == "PASSED":
            break
    report = {"identity": identity, "attempts": attempts, "hardware": hardware,
              "envelope": {"max_samples": MAX_SAMPLES, "max_tokens": MAX_TOKENS}}
    atomic_write_json(probe_path, report)
    print(f"Readiness passed at physical batch {select_probe_shape(attempts)}.", flush=True)


def replay(args, recipe: dict, checkpoint: Path, splits: dict, output: Path, *, audit=False) -> dict:
    output.mkdir(mode=0o700)
    records = [record for group in splits.values() for record in group]
    manifest = output / "input.local.jsonl"
    write_nemo_manifest(manifest, make_batches(records, batch_size=1, bucketed=False))
    command = build_nemo_command(
        python_executable=Path(sys.executable), checkpoint=checkpoint, manifest=manifest,
        nemo_script=args.nemo_root / "examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py",
        output_path=output, batch_size=1, context=[56, 3],
    )
    monitor_file = output / "gpu.local.csv"
    start = time.monotonic()
    monitor = NvidiaSmiMonitor(physical_gpu_index="1", output_csv=monitor_file, interval_seconds=0.5)
    monitor.start()
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       pass_fds=(args.gpu_lock_fd,))
    finally:
        monitor.stop()
    elapsed = time.monotonic() - start
    prediction_path = newest_streaming_output(output)
    if any(not isinstance(row.get("pred_text"), str) for row in json_rows(prediction_path)):
        raise ValueError("Missing prediction text")
    predictions = parse_sentinel_predictions(prediction_path)
    validate_prediction_ids(predictions, records)
    metrics = {name: recipe["aggregate"](group, {r.sample_id: predictions[r.sample_id] for r in group})
               for name, group in splits.items()}
    telemetry = parse_monitor_csv(monitor_file)
    result = {
        "checkpoint_sha256": file_sha256(checkpoint), "metrics": metrics,
        "wall_seconds": round(elapsed, 6), "rtf": round(elapsed / sum(r.duration for r in records), 6),
        "peak_mib": telemetry["peak_memory_mib"] if telemetry["sample_count"] else None,
    }
    if audit:
        return result, predictions
    return result


def fidelity_review_rows(scores: list[dict]) -> tuple[list[dict], list[dict]]:
    flags = [row for row in scores if row["mediaatlas_empty"] or row["base_empty"]
             or row["mediaatlas_wer"] >= 40]
    flags.sort(key=lambda row: (not row["mediaatlas_empty"], -row["mediaatlas_wer"], row["clip"]))
    rng = random.Random(SEED)
    control = [rng.choice(sorted((row for row in scores if row["voice"] == voice),
                                 key=lambda row: row["clip"]))
               for voice in ("F1", "F2", "F3", "F4", "M1", "M2", "M3", "M4")]
    return flags, control


def mediaatlas_pin(args) -> dict:
    checked = read_json(args.eval_root / "configs/evaluation/streaming_comparison_v1.json")["models"]["mediaatlas"]
    if (checked["sha256"] != "a844bc9adb4228880a51e3b0f92e334766e62e40b5d70afb2b467c4e1c3c8e96"
            or file_sha256(args.mediaatlas_checkpoint) != checked["sha256"]):
        raise ValueError("Wrong pinned external MediaAtlas model")
    return checked


def make_audit(args, recipe: dict, clips, identities: dict, identity: dict, external: dict) -> None:
    audit_root = args.output / f"fidelity-{args.audit_source}"
    audit_root.mkdir(mode=0o700)
    audio = audit_root / "audio"
    audio.mkdir(mode=0o700)
    chosen = audit_sample(clips)
    records = []
    for index, clip in enumerate(chosen, 1):
        uid = f"clip-{index:04d}"
        local_file = audio / f"{uid}.wav"
        local_file.symlink_to(clip.audio)
        records.append(StreamingRecord(uid, str(local_file), clip.duration, clip.text, index, {}))
    models = {"base": args.checkpoint, "mediaatlas": args.mediaatlas_checkpoint}
    aggregate, predictions = {}, {}
    for model, checkpoint in models.items():
        aggregate[model], predictions[model] = replay(
            args, recipe, checkpoint, {"fidelity": records}, audit_root / f"replay-{model}", audit=True,
        )
    scores = []
    for record, clip in zip(records, chosen, strict=True):
        row = {"clip": record.sample_id, "voice": clip.voice, "wave": clip.wave,
               "audio_sha256": clip.sha, "duration": clip.duration}
        for model in models:
            hypothesis = predictions[model][record.sample_id]
            metrics = recipe["aggregate"]([record], {record.sample_id: hypothesis})
            row[f"{model}_wer"] = metrics["normalized"]["corpus_wer"]
            row[f"{model}_empty"] = not normalize_sl_asr_text(hypothesis)
        scores.append(row)
    flagged, representative = fidelity_review_rows(scores)
    references = {record.sample_id: record.reference for record in records}
    sections = []
    for title, subset in (("Flagged for review", flagged), ("Random controls by preset", representative)):
        entries = []
        for row in subset:
            clip_id = html.escape(row["clip"])
            entries.append(
                f'<li><a href="audio/{clip_id}.wav">{clip_id}</a> '
                f'{html.escape(row["voice"])} · Base WER {row["base_wer"]} · '
                f'MediaAtlas WER {row["mediaatlas_wer"]}'
                f'<dl><dt>Target</dt><dd>{html.escape(references[row["clip"]])}</dd>'
                f'<dt>Base</dt><dd>{html.escape(predictions["base"][row["clip"]])}</dd>'
                f'<dt>MediaAtlas</dt><dd>{html.escape(predictions["mediaatlas"][row["clip"]])}</dd></dl></li>'
            )
        sections.append(f"<h2>{title}</h2><ol>" + "\n".join(entries) + "</ol>")
    (audit_root / "review.local.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>WO0056 fidelity review</title>'
        '<h1>WO0056 private fidelity review</h1>'
        '<p>Both models replay the same clips. MediaAtlas used real speech in its published training history. '
        'Scores and hypotheses are diagnostic only.</p>' + "".join(sections), encoding="utf-8",
    )
    atomic_write_json(audit_root / "receipt.local.json", {
        "work_order": "0056", "source": args.audit_source, "identity": audit_identity(identity), "inputs": identities,
        "sample_sha256": canonical_sha([(clip.sha, clip.voice, clip.wave) for clip in chosen]),
        "audit": aggregate, "mediaatlas_pin": external, "scores": scores,
        "flagged": [row["clip"] for row in flagged],
        "preset_random_controls": [row["clip"] for row in representative],
    })
    print(f"Paired fidelity audit complete for {len(chosen)} clips. Delegated review pending.", flush=True)


def runtime_without_runner(identity: dict) -> dict:
    return {key: value for key, value in identity.items() if key != "runner_sha256"}


def ast_contract(source: str, names: set[str]) -> dict[str, str]:
    tree = ast.parse(source)
    result = {}
    for item in tree.body:
        if isinstance(item, ast.FunctionDef) and item.name in names:
            result[item.name] = ast.dump(item)
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    result[target.id] = ast.dump(item)
    if result.keys() != names:
        raise ValueError("Incomplete audited implementation scope")
    return result


def audit_identity(identity: dict) -> dict:
    audit_functions = {"fidelity_review_rows", "make_audit", "mediaatlas_pin", "replay"}
    return {
        **runtime_without_runner(identity),
        "audit_contract_sha256": canonical_sha({
            **ast_contract(Path(__file__).read_text(), audit_functions),
            **ast_contract((ROOT / "scripts/controlled_synthetic_inputs.py").read_text(), {"audit_sample"}),
        }),
    }


def readiness_matches(previous: dict, current: dict) -> bool:
    if previous == current:
        return True
    if runtime_without_runner(previous) != runtime_without_runner(current):
        return False

    def committed_blob(path: str) -> bytes:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"{PRE_AUDIT_PROBE_COMMIT}:{path}"]
        )

    approved_sha = canonical_sha({
        path: hashlib.sha256(committed_blob(path)).hexdigest() for path in RUNNER_FILES
    })
    if previous["runner_sha256"] != approved_sha:
        return False
    names = {
        "probe", "probe_recovery", "dummy_otf", "restore_model", "snapshot", "tensor_hash",
        "backward", "check_gradients", "trainable_parameters_surface08", "check_integrity",
        "prepare_batch", "save_recovery", "recover", "gpu_runtime", "MAX_SAMPLES", "MAX_TOKENS",
        "CORE_PREFIXES", "COUNTS", "RATES", "BASE_SHA", "NEMO_REV",
    }
    return (
        ast_contract(committed_blob("scripts/run_wo56.py").decode(), names)
        == ast_contract(Path(__file__).read_text(), names)
        and ast_contract(committed_blob("scripts/controlled_synthetic_inputs.py").decode(),
                         {"BATCH", "SEED", "PROBE_SHAPES", "ROUND_SIZE", "select_probe_shape"})
        == ast_contract((ROOT / "scripts/controlled_synthetic_inputs.py").read_text(),
                        {"BATCH", "SEED", "PROBE_SHAPES", "ROUND_SIZE", "select_probe_shape"})
    )


def schedule_sha(plan: list) -> str:
    return canonical_sha([[(clip.key, clip.wave, clip.voice, clip.sha) for clip in row] for row in plan])


def check_admission(args, identities: dict, eval_ids: dict, plan: list, identity: dict, sources: dict) -> dict:
    admission = committed_json(args.admission)
    audits = {}
    external_sha = "a844bc9adb4228880a51e3b0f92e334766e62e40b5d70afb2b467c4e1c3c8e96"
    for source in ("v5", "supplement"):
        if source not in identities:
            continue
        receipt = args.output / f"fidelity-{source}/receipt.local.json"
        audited = read_json(receipt)
        chosen_sha = canonical_sha([(clip.sha, clip.voice, clip.wave) for clip in audit_sample(sources[source])])
        if (audited.get("source") != source or audited.get("inputs") != identities[source]
                or audited.get("identity") != audit_identity(identity)
                or audited.get("sample_sha256") != chosen_sha or len(audited.get("scores", [])) != 256
                or len(audited.get("preset_random_controls", [])) != 8
                or audited["audit"]["base"]["checkpoint_sha256"] != BASE_SHA
                or audited["audit"]["mediaatlas"]["checkpoint_sha256"] != external_sha):
            raise ValueError("Paired fidelity audit belongs to another data or code identity")
        audits[source] = file_sha256(receipt)
    exposures = sum(map(len, plan))
    admission_identity = identity
    admission_revision = git_head(ROOT)
    if getattr(args, "recovery_erratum", None):
        from wo56_recovery_erratum import ORIGINAL_RUNNER
        parent = read_json(args.output / "run-lock.local.json")
        admission_identity = {key: parent[key] for key in identity}
        admission_revision = ORIGINAL_RUNNER
    expected = {
        "work_order": "0056", "status": "DIAGNOSTIC_ONLY", "training_authorized": True,
        "training_eligible": False, "accepted_parent": "none",
        "reviewer_role": "delegated_reviewer", "fidelity_decision": "ACCEPT",
        "pronunciation_review": "ACCEPT",
        "fidelity_audit_sha256_by_source": audits, "inputs": identities,
        "evaluation_inputs": eval_ids, "rounds": ROUNDS, "exposures": exposures,
        "optimizer_steps": exposures // BATCH, "plan_sha256": schedule_sha(plan),
        "round_exposures": len(plan[0]), "runner_revision": admission_revision,
        "execution_identity_sha256": canonical_sha(admission_identity),
        "probe_sha256": file_sha256(args.output / "probe.local.json"),
    }
    reviewer = admission.get("reviewer", {})
    if (any(type(admission.get(key)) is not type(value) or admission[key] != value
            for key, value in expected.items()) or not admission.get("decision_provenance")
            or reviewer.get("type") not in {"AI", "human"} or not reviewer.get("identity")
            or not reviewer.get("method")):
        raise ValueError("Missing or mismatched delegated WO0056 admission")
    return admission


def prepare_batch(model, waveforms, transcripts, torch) -> tuple:
    from slaif_asr.corpus_v2_training import token_ids

    signals = [torch.from_numpy(waveform) for waveform in waveforms]
    labels = [torch.tensor(token_ids(model, text), dtype=torch.long) for text in transcripts]
    if len(signals) != len(labels) or not signals or any(
        item.dtype != torch.float32 or item.ndim != 1 or not 0 < item.numel() <= MAX_SAMPLES
        for item in signals
    ) or any(item.numel() > MAX_TOKENS for item in labels):
        raise ValueError("Prepared batch outside the readiness envelope")
    pad = torch.nn.utils.rnn.pad_sequence
    return (pad(signals, batch_first=True).to("cuda:0"),
            torch.tensor([x.numel() for x in signals], device="cuda:0"),
            pad(labels, batch_first=True).to("cuda:0"),
            torch.tensor([x.numel() for x in labels], device="cuda:0"))


def save_recovery(args, torch, *, model, optimizer, completed_round, lock_sha, history, round_length) -> None:
    import numpy as np

    recovery = getattr(args, "erratum_recovery_root", None) or args.output / "recovery"
    recovery.mkdir(exist_ok=True, mode=0o700)
    # Alternate generations. Publish the completion marker only after the new
    # state is durable; the previous marker continues to name a valid state.
    path = recovery / f"slot-{completed_round % 2}.local.pt"
    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "buffers": dict(model.named_buffers()),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(0),
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
            "scheduler": None, "lock_sha": lock_sha, "completed_round": completed_round,
            "history": history, "otf_next_exposure": completed_round * round_length,
        }, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    marker = recovery / "complete.local.json"
    marker_pending = recovery / "complete-pending.local.json"
    with marker_pending.open("w", encoding="utf-8") as stream:
        json.dump({"slot": completed_round % 2, "round": completed_round,
                   "sha256": file_sha256(path), "lock_sha": lock_sha}, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    # Persist the new slot before publishing a marker that refers to it.
    directory_fd = os.open(recovery, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
        os.replace(marker_pending, marker)
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def recover(args, torch, model, optimizer, *, lock_sha: str, round_length: int) -> tuple:
    import numpy as np
    from slaif_asr.trainable_surface_sweep import verify_surface08_optimizer_scope

    folder = args.output / "recovery"
    marker = read_json(folder / "complete.local.json")
    completed = marker["round"]
    if (marker["lock_sha"] != lock_sha or type(completed) is not int or not 0 <= completed <= ROUNDS
            or marker["slot"] != completed % 2):
        raise ValueError("Recovery marker does not bind this run")
    path = folder / f"slot-{marker['slot']}.local.pt"
    if file_sha256(path) != marker["sha256"]:
        raise ValueError("Recovery checkpoint hash mismatch")
    state = torch.load(path, weights_only=False, map_location="cpu")
    if (state["lock_sha"] != lock_sha or state["completed_round"] != completed
            or state["scheduler"] is not None or len(state["history"]) != completed
            or state["otf_next_exposure"] != completed * round_length
            or any(row["round"] != index or row["exposures"] != round_length
                   or row["steps"] != round_length // BATCH
                   for index, row in enumerate(state["history"], 1))):
        raise ValueError("Recovery state is inconsistent with locked schedule")
    model.load_state_dict(state["model"], strict=True)
    buffers = dict(model.named_buffers())
    if buffers.keys() != state["buffers"].keys():
        raise ValueError("Recovery buffers differ from the pinned model")
    with torch.no_grad():
        for name, buffer in buffers.items():
            buffer.copy_(state["buffers"][name])
    optimizer.load_state_dict(state["optimizer"])
    verify_surface08_optimizer_scope(optimizer, model, RATES)
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"], 0)
    return completed, state["history"]

def build_run_lock(identity: dict, hardware: dict, plan: list, inputs: dict,
                   eval_ids: dict, admission: dict, *, admission_sha: str, probe_sha: str,
                   attempts: list[dict], probe_identity: dict) -> dict:
    if admission["execution_identity_sha256"] != canonical_sha(identity):
        raise ValueError("Admission is bound to another immutable runner/runtime")
    if admission["plan_sha256"] != schedule_sha(plan):
        raise ValueError("Exposure plan differs from the committed admission")
    if not readiness_matches(probe_identity, identity):
        raise ValueError("Readiness is stale or belongs to another execution identity")
    if admission["probe_sha256"] != probe_sha:
        raise ValueError("Readiness receipt differs from the committed admission")
    if (len(plan) != ROUNDS or any(len(round_clips) != admission["round_exposures"] for round_clips in plan)
            or sum(map(len, plan)) != admission["exposures"]
            or admission["exposures"] != admission["optimizer_steps"] * BATCH):
        raise ValueError("Exposure budget differs from the committed admission")
    return {
        **identity, "inputs": inputs, "evaluation_inputs": eval_ids,
        "plan_sha256": admission["plan_sha256"], "admitted_runner_revision": admission["runner_revision"],
        "admission_sha256": admission_sha, "probe_sha256": probe_sha,
        "hardware": hardware, "physical_batch": select_probe_shape(attempts), "rounds": ROUNDS,
        "exposures": admission["exposures"], "optimizer_steps": admission["optimizer_steps"],
    }


def plan_run_lock(args, identity: dict, plan: list, inputs: dict, eval_ids: dict,
                  admission: dict, *, actual_hardware: dict | None = None) -> dict:
    if getattr(args, "recovery_erratum", None):
        from wo56_recovery_erratum import validate_recovery_erratum

        lock, digest = validate_recovery_erratum(
            args, identity, read_json=read_json, runner_revision=git_head(ROOT),
            max_frames=MAX_SAMPLES, max_tokens=MAX_TOKENS, actual_hardware=actual_hardware,
        )
        if (lock["inputs"] != inputs or lock["evaluation_inputs"] != eval_ids
                or lock["plan_sha256"] != schedule_sha(plan) or lock["admission_sha256"] != file_sha256(args.admission)):
            raise ValueError("Reconstructed run inputs differ from the original locked plan")
        args.verified_erratum_sha256 = digest
        return lock
    probe_path = args.output / "probe.local.json"
    probe = read_json(probe_path)
    if actual_hardware is not None and probe["hardware"] != actual_hardware:
        raise ValueError("Training device differs from the verified readiness device")
    return build_run_lock(
        identity, probe["hardware"], plan, inputs, eval_ids, admission,
        admission_sha=file_sha256(args.admission), probe_sha=file_sha256(probe_path),
        attempts=probe["attempts"], probe_identity=probe["identity"],
    )


def train(args, torch, identity: dict, hardware: dict, plan: list, inputs: dict, eval_ids: dict, admission: dict):
    import numpy as np
    from slaif_asr.otf_augmentation_dataset import CleanAudioRecord, MicrobatchTask, iter_prefetched_microbatches
    from slaif_asr.prompt_column import derive_prompt_column_selection
    from slaif_asr.live_progress import LiveProgressReporter
    from slaif_asr.trainable_surface_sweep import (
        surface08_optimizer_parameter_groups, verify_surface08_optimizer_scope,
    )

    lock = plan_run_lock(args, identity, plan, inputs, eval_ids, admission, actual_hardware=hardware)
    shape = lock["physical_batch"]
    lock_sha = canonical_sha(lock)
    lock_path = args.output / "run-lock.local.json"
    final = args.output / "final.local.nemo"
    complete = args.output / "final-complete.local.json"
    if complete.exists() or (final.exists() and not args.resume):
        raise FileExistsError("Final checkpoint already exists")
    claim_path = args.gpu_lock.resolve().parent / "wo0056-training-claim.local.json"
    claim = {"run_lock_sha256": lock_sha, "private_run_root": str(args.output)}
    if args.resume:
        if read_json(claim_path) != claim or read_json(lock_path) != lock:
            raise ValueError("Cannot resume with altered run lock")
    else:
        if lock_path.exists() or claim_path.exists():
            raise FileExistsError("WO0056 permits one locked training run")
        with lock_path.open("x", encoding="utf-8") as stream:
            json.dump(lock, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        with claim_path.open("x", encoding="utf-8") as stream:
            json.dump(claim, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    model = restore_model(args)
    initial = snapshot(model)
    prompt = derive_prompt_column_selection(model, "sl-SI").prompt_index
    optimizer = torch.optim.AdamW(surface08_optimizer_parameter_groups(model, RATES),
                                  betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    verify_surface08_optimizer_scope(optimizer, model, RATES)
    completed, history = recover(args, torch, model, optimizer, lock_sha=lock_sha,
                                  round_length=len(plan[0])) if args.resume else (0, [])
    if getattr(args, "recovery_erratum", None):
        if completed != 0 or history or optimizer.state:
            raise ValueError("Erratum requires the complete original round-0 optimizer and RNG state")
        exact = check_integrity(model, initial, allow_updates=False)
        if exact["changed_running_stat_buffers"]:
            raise ValueError("Round-0 recovery differs from the original frozen buffers")
        with (args.output / "resume-erratum-v1.claim.local.json").open("x", encoding="utf-8") as stream:
            json.dump({"parent_lock_sha256": lock_sha,
                       "recovery_erratum_sha256": args.verified_erratum_sha256}, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        args.erratum_recovery_root = args.output / "recovery-erratum-v1"
    if not args.resume:
        save_recovery(args, torch, model=model, optimizer=optimizer, completed_round=0,
                      lock_sha=lock_sha, history=history, round_length=len(plan[0]))
    profiles = read_json(OTF / "configs/augmentation/scale200_transcript_preserving_v1.json")["augmentation_profiles"]
    reporter = LiveProgressReporter(stage="train", arm="wo0056_surface08",
                                    ndjson_path=args.output / ("progress-resume-erratum-v1.local.ndjson"
                                                               if getattr(args, "recovery_erratum", None) else "progress.local.ndjson"))
    reporter.start(message="Locked Surface08 run")
    for index, clips in enumerate(plan[completed:], completed):
        start = time.monotonic()
        exposures = [(CleanAudioRecord(c.key, c.voice, c.sha, c.audio, c.duration, c.text),
                      index * len(clips) + position) for position, c in enumerate(clips)]
        tasks = [MicrobatchTask(i // shape, tuple(exposures[i:i + shape]))
                 for i in range(0, len(exposures), shape)]
        batches = iter_prefetched_microbatches(
            tasks, profiles, num_workers=3, prefetch_microbatches=16,
            corpus_id="sl-corpus-v5-scale8000-training-v1",
            augmentation_key="scale8000-otf-transcript-preserving-v1",
            algorithm_version="otf-transcript-preserving-v1",
        )
        total_loss, last_loss, steps, delivered, ready = 0.0, 0.0, 0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for delivery in batches:
            items = delivery.task.exposures
            if len(items) != shape:
                raise ValueError("Incomplete physical microbatch")
            batch = prepare_batch(model, delivery.prepared.waveforms, [r.transcript for r, _ in items], torch)
            last_loss += backward(model, batch, prompt, torch)
            del batch
            delivered += shape
            ready += int(delivery.ready_without_wait)
            if delivered % BATCH == 0:
                check_gradients(model)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                total_loss += last_loss
                global_step = index * (len(clips) // BATCH) + steps
                if steps == 1 or global_step % 50 == 0:
                    reporter.progress(
                        epoch=index + 1, total_epochs=ROUNDS, step=global_step,
                        total_steps=admission["optimizer_steps"], current_loss=last_loss,
                        rolling_mean_loss=total_loss / steps,
                        examples_per_second=delivered / (time.monotonic() - start),
                        cuda_alloc_mib=torch.cuda.memory_allocated() / 1024**2,
                        cuda_reserved_mib=torch.cuda.memory_reserved() / 1024**2,
                        message=f"otf_ready_rate={ready / (delivered // shape):.4f}",
                    )
                last_loss = 0.0
        if delivered != len(clips) or steps != len(clips) // BATCH:
            raise ValueError("Training round did not exactly exhaust the locked schedule")
        integrity = check_integrity(model, initial, allow_updates=True)
        row = {"round": index + 1, "exposures": delivered, "steps": steps,
               "mean_loss": total_loss / steps, "ready_microbatch_rate": ready / len(tasks),
               "seconds": time.monotonic() - start, **integrity}
        history.append(row)
        save_recovery(args, torch, model=model, optimizer=optimizer, completed_round=index + 1,
                      lock_sha=lock_sha, history=history, round_length=len(plan[0]))
        print(f"Round {index + 1}/{ROUNDS} completed. Steps: {steps}.", flush=True)
    integrity = check_integrity(model, initial, allow_updates=True)
    if (sum(row["steps"] for row in history) != admission["optimizer_steps"]
            or sum(row["exposures"] for row in history) != admission["exposures"]
            or not all(integrity["changed_parameters_by_group"].values())):
        raise ValueError("Final schedule counts or parameter updates failed verification")
    pending = args.output / "final-pending.local.nemo"
    model.save_to(str(pending))
    with pending.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(pending, final)
    atomic_write_json(complete, {
        "lock_sha256": lock_sha, "checkpoint_sha256": file_sha256(final),
        "rounds": history, "integrity": integrity,
        "recovery_erratum_sha256": getattr(args, "verified_erratum_sha256", None),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
    })
    recovery = getattr(args, "erratum_recovery_root", None) or args.output / "recovery"
    for filename in ("slot-0.local.pt", "slot-1.local.pt", "complete.local.json"):
        (recovery / filename).unlink(missing_ok=True)
    reporter.complete(message="Final checkpoint completed and verified")


def verified_base_report(path: Path, eval_ids: dict) -> dict:
    report = read_json(path)
    if (report.get("candidate") != "base" or report["checkpoint"]["sha256"] != BASE_SHA
            or report.get("repository_commit") != EVAL_REV or report.get("nemo_revision") != NEMO_REV
            or report.get("context") != {"cache": [56, 3]} or report.get("batch_size") != 1
            or report.get("duration_bucketing") is not False or report.get("target_lang") != "sl-SI"
            or report["hardware"]["precision"] != "fp32" or report["hardware"]["tf32"] is not False
            or set(report["gates"]) != set(GATES)):
        raise ValueError("Existing base benchmark uses another protocol")
    for gate, split in report["gates"].items():
        if (split["ordered_content_sha256"] != eval_ids[gate]["ordered_content_sha256"]
                or split["rows"] != eval_ids[gate]["rows"]):
            raise ValueError("Existing base benchmark uses different gate content")
    return report


def evaluate(args, recipe: dict, splits: dict, identities: dict, identity: dict) -> None:
    lock = read_json(args.output / "run-lock.local.json")
    completed = read_json(args.output / "final-complete.local.json")
    final = args.output / "final.local.nemo"
    if getattr(args, "recovery_erratum", None):
        from wo56_recovery_erratum import validate_recovery_erratum

        _, digest = validate_recovery_erratum(
            args, identity, read_json=read_json, runner_revision=git_head(ROOT),
            max_frames=MAX_SAMPLES, max_tokens=MAX_TOKENS, check_original=False,
        )
        if completed.get("recovery_erratum_sha256") != digest:
            raise ValueError("Final receipt does not bind the approved erratum")
    if (completed["lock_sha256"] != canonical_sha(lock)
            or completed["checkpoint_sha256"] != file_sha256(final)
            or lock["evaluation_inputs"] != identities or lock["rounds"] != ROUNDS
            or len(completed["rounds"]) != ROUNDS
            or any(lock.get(key) != value for key, value in identity.items()
                   if key != "runner_sha256" or not getattr(args, "recovery_erratum", None))):
        raise ValueError("Final checkpoint does not match the fixed run")
    real = {key: splits[key] for key in GATES}
    synthetic = {key: value for key, value in splits.items() if key not in GATES}
    if args.base_report:
        base_real = verified_base_report(args.base_report, identities)
    else:
        base_real = replay(args, recipe, args.checkpoint, real, args.output / "eval-base-real")
    final_real = replay(args, recipe, final, real, args.output / "eval-final-real")
    base_synthetic = replay(args, recipe, args.checkpoint, synthetic, args.output / "eval-base-synthetic")
    final_synthetic = replay(args, recipe, final, synthetic, args.output / "eval-final-synthetic")
    atomic_write_json(args.output / "evaluation.local.json", {
        "status": "DIAGNOSTIC_ONLY", "accepted_parent": "none", "identities": identities,
        "context": [56, 3], "target_lang": "sl-SI", "batch_size": 1, "bucketing": False,
        "precision": "FP32", "tf32": False, "runtime": identity,
        "base_real": base_real, "final_real": final_real,
        "base_synthetic": base_synthetic, "final_synthetic": final_synthetic,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "check-lock", "probe", "audit", "train", "evaluate"))
    for name in ("output", "checkpoint", "eval-root", "nemo-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("gate-runs", "synthetic-runs", "holdout-text", "wo55-certificate", "manifest", "text", "original-text", "membership", "selection", "original-review", "selected-review",
                 "text-validation", "supplement-certificate", "supplement-text", "supplement-manifest",
                 "supplement-selected", "supplement-rights", "supplement-standalone-validation", "joint-validation", "admission", "base-report", "gpu-lock",
                 "mediaatlas-checkpoint", "recovery-erratum", "erratum-probe", "envelope-proof"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--protected-index", action="append", type=Path, default=[])
    parser.add_argument("--audit-source", choices=("supplement", "v5"))
    parser.add_argument("--approved-commit")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    erratum_args = (args.recovery_erratum, args.erratum_probe, args.envelope_proof)
    if any(erratum_args) and (not all(erratum_args) or not args.admission or not args.gpu_lock
                              or args.stage not in {"check-lock", "train", "evaluate"}):
        parser.error("Erratum verification requires its committed record, fresh probe, proof, parent admission and lock")
    if args.stage == "train" and (not args.resume or not args.recovery_erratum):
        parser.error("This amended runner permits optimization only with the approved erratum and --resume")
    if args.resume and args.stage != "train":
        parser.error("--resume is available for training only")
    if args.stage in ("verify", "check-lock", "train", "evaluate") and not (
        args.gate_runs and args.synthetic_runs and args.holdout_text
    ):
        parser.error("Both original gate roots and the certified synthetic text are required")
    if (args.stage in ("verify", "check-lock", "train") or args.stage == "audit" and args.audit_source == "v5") and not (
        args.wo55_certificate and args.manifest and args.text and args.original_text
        and args.membership and args.selection and args.original_review and args.selected_review
        and args.text_validation
    ):
        parser.error("WO0055 certificate and exact private inputs are required")
    if args.stage == "audit" and (not args.audit_source or not args.mediaatlas_checkpoint):
        parser.error("Audit requires one source and the pinned local MediaAtlas checkpoint")
    if args.stage in ("check-lock", "train") and args.admission is None:
        parser.error("A committed delegated admission decision is required")
    if args.stage not in ("verify", "check-lock") and (args.approved_commit != git_head(ROOT) or not args.gpu_lock):
        parser.error("GPU stages require an explicitly approved runner commit and the shared GPU lock")
    args.output = args.output.resolve()
    if args.output == ROOT or ROOT in args.output.parents:
        if not (ROOT / "runs" in args.output.parents):
            parser.error("Outputs inside the checkout must stay under an ignored runs directory")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.output.stat().st_uid != os.getuid() or args.output.stat().st_mode & 0o077:
        parser.error("The run root must be private and user-owned")

    with (args.output / ".wo56.lock").open("a") as local_lock:
        fcntl.flock(local_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recipe = trusted_sources(args)
        identity = invocation_identity(args)
        if args.stage in ("verify", "check-lock", "train", "evaluate"):
            splits, eval_ids, holdout = evaluation_inputs(args, recipe)
        if args.stage == "audit":
            if args.audit_source == "supplement":
                clips, _, inputs = supplement_inputs(args)
            else:
                clips, _, inputs = v5_inputs(args)
            external = mediaatlas_pin(args)
        if args.stage in ("verify", "check-lock", "train"):
            base, supplement, inputs = training_inputs(args, holdout)
            plan = exposure_plan(base, supplement)
        if args.stage == "verify":
            print(f"CPU verification passed. Planned exposures: {sum(map(len, plan))}.")
            print(f"Exposure plan SHA-256: {schedule_sha(plan)}")
            return
        if args.stage in ("check-lock", "train"):
            admission = check_admission(args, inputs, eval_ids, plan, identity, {"v5": base, "supplement": supplement})
            candidate = plan_run_lock(args, identity, plan, inputs, eval_ids, admission)
            if args.stage == "check-lock":
                print(f"CPU lock verification passed. Run lock SHA-256: {canonical_sha(candidate)}")
                return
        # Hold the same lock coordinated with WO0055 before any CUDA query.
        with args.gpu_lock.open("r+") as device_lock:
            fcntl.flock(device_lock, fcntl.LOCK_EX)
            args.gpu_lock_fd = device_lock.fileno()
            if args.stage == "probe":
                probe(args, recipe, identity)
            else:
                torch, hardware = gpu_runtime(args, recipe)
                if args.stage == "audit":
                    make_audit(args, recipe, clips, inputs, identity, external)
                elif args.stage == "train":
                    train(args, torch, identity, hardware, plan, inputs, eval_ids, admission)
                else:
                    evaluate(args, recipe, splits, eval_ids, identity)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Exception as error:
        print(f"WO0056 blocked ({type(error).__name__}). Check the private stage inputs and receipts.",
              file=sys.stderr, flush=True)
        raise SystemExit(1) from None
