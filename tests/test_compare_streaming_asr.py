import json
import tempfile
import unittest
import wave
from pathlib import Path

from scripts.compare_streaming_asr import aggregate, paired_views, repeatable_certificate, verify_gate
from slaif_asr.batched_streaming import file_sha256
from slaif_asr.real_eval import public_manifest_hash, stable_text_hash


class PairedHoldoutTest(unittest.TestCase):
    def setUp(self):
        self.piper = [
            dict(candidate_id=str(i), utterance_family_id=str(i), text=t, target_text_sha256=stable_text_hash(t),
                 partition_role="synthetic_holdout", source_type="synthetic_tts")
            for i, t in enumerate(("Dober dan!", "Lep večer!"))
        ]
        self.voices = [
            dict(source_key=r["candidate_id"], voice_style_id=style,
                 **{k: v for k, v in r.items() if k not in ("candidate_id", "text")})
            for style in ("M5", "F5") for r in reversed(self.piper)
        ]

    def test_orders_by_reference_identity(self):
        views = paired_views(self.piper, self.voices)
        for style in ("M5", "F5"):
            self.assertEqual([r["text"] for r in views[style]], [r["text"] for r in self.piper])

    def test_rejects_mismatched_family_role_text_or_membership(self):
        for patch in (dict(utterance_family_id="other"), dict(partition_role="selected_training"),
                      dict(target_text_sha256="bad"), dict(voice_style_id="M1"), dict(source_key="0")):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                paired_views(self.piper, [{**self.voices[0], **patch}, *self.voices[1:]])
        with self.assertRaises(ValueError):
            paired_views(self.piper, self.voices[:-1])


class RelocatedGateTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        ref = self.root / "references.local.jsonl"
        ref.write_text("{}\n")
        self.wav = self.root / "sample.wav"
        with wave.open(str(self.wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            stream.writeframes(bytes(3200))
        self.row = dict(audio_filepath=str(self.wav), dataset="fixture", duration=0.1,
                        partition_role="immutable_real_gate", source_type="public_real",
                        sample_id="a", target_lang="sl-SI", text="Dober dan!")
        self.manifest = self.root / "manifest.jsonl"
        self.manifest.write_text(json.dumps(self.row))
        selected = [dict(sample_id="a", duration_seconds=0.1, audio_sha256=file_sha256(self.wav),
                         reference_sha256=stable_text_hash(self.row["text"]))]
        self.meta = dict(gate_id="fixture", selected=selected, public_metadata_hash=public_manifest_hash(selected),
                         reference_manifest_sha256=file_sha256(ref))

    def test_relocation_and_edit_counts(self):
        records = verify_gate(self.root, self.meta)
        result = aggregate(records, {"a": "dober"})
        self.assertEqual(result["normalized"]["deletions"], 1)
        self.assertEqual(result["normalized"]["corpus_wer"], 50.0)
        self.assertEqual(result["raw"]["corpus_wer"], 100.0)
        self.assertNotIn("dober", json.dumps(result).lower())

    def test_changed_audio_same_duration(self):
        self.wav.write_bytes(self.wav.read_bytes()[:-2] + b"ab")
        with self.assertRaisesRegex(ValueError, "audio mismatch"):
            verify_gate(self.root, self.meta)

    def test_diagnostic_requires_separate_digest_and_identical_selection(self):
        def rebuilt(**overrides):
            return {**self.meta, "selected": [{**self.meta["selected"][0], **overrides}]}

        updated = rebuilt(audio_sha256="changed")
        digest = public_manifest_hash(updated["selected"])
        self.assertEqual(repeatable_certificate(self.meta, updated, digest)["public_metadata_hash"], digest)
        with self.assertRaises(ValueError):
            repeatable_certificate(self.meta, updated, self.meta["public_metadata_hash"])
        moved = rebuilt(start=0.1)
        with self.assertRaises(ValueError):
            repeatable_certificate(self.meta, moved, public_manifest_hash(moved["selected"]))

    def test_reference_and_role_substitution(self):
        for field, new in (("text", "Changed"), ("sample_id", "b"), ("partition_role", "synthetic_holdout")):
            with self.subTest(field=field):
                self.manifest.write_text(json.dumps({**self.row, field: new}))
                with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                    verify_gate(self.root, self.meta)
