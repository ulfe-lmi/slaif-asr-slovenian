# Slovenian speech sources for a synthetic-only ASR diagnostic

[WO 0052](../work-orders/0052-slovenian-tts-screen.md) screened four
published models on 2026-12-30. These findings are based on public model cards,
licenses and static JSON. None is newly approved for synthesis, training or
redistribution. The repository code remains Apache-2.0. Upstream labels alone
do not establish rights to use generated speech, reproduce a person's voice or
publish a downstream checkpoint.

## Which would add useful variation?

Start rights review with Coqui VITS for a different acoustic architecture and
Common Voice provenance. Check Gepard next for another grapheme-based family.
If the aim is many presets, Jade is worth testing with an explicit decoder
control. Record results per voice **and** per engine. Prompted voice variation
alone does not demonstrate independent speakers.

| Candidate | Verified input or dependency | Why it might help | What remains unresolved |
| --- | --- | --- | --- |
| [OpenVoiceOS Coqui VITS](https://huggingface.co/OpenVoiceOS-Model-Exports/vits-sl_si-cv-graphemes/blob/e33298489ab50aa7c011137c301b8efc33b38f64/README.md) | One speaker, 22.05 kHz, sl-SI graphemes. Lowercase č, š, ž map to 62, 74, 79. Uppercase variants have no direct IDs. | A different engine from Piper and Supertonic. Both the export and [Coqui index](https://github.com/coqui-ai/TTS/blob/dev/TTS/.models.json) declare BSD-3-Clause for this model. | Verify Common Voice source terms, speaker consent and export fidelity. Test case handling before sending proper nouns. Do not silently lowercase ASR targets. One additional voice has limited diversity. |
| [Gepard Slovenian](https://huggingface.co/texdata/Gepard-Slovenian-TTS/blob/cd7666910de8bbbb7caf4417763571eb6f3988c5/README.md) | Apache-2.0 weights. Grapheme prompts with a Slovenian tag. The config requires 22.05 kHz [NanoCodec](https://huggingface.co/nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps) under NVIDIA Open Model License. | Autoregressive synthesis with a different codec. No phonemizer needed according to the card. | ARTUR read speech origin, similar source risk to Piper. Review the external codec terms, voice provenance and safe non-cloning defaults. No real reference audio. |
| [Jade 1.1](https://huggingface.co/ETM-Network/jade-1.1/blob/1c58f45a5451b97beceedaebdd2c73c063392707/README.md) | [OpenRAIL-M](https://huggingface.co/ETM-Network/jade-1.1/blob/1c58f45a5451b97beceedaebdd2c73c063392707/LICENSE) with use restrictions. ONNX config lists sl, 9 voices and 44.1 kHz. Lowercase č, š, ž are representable after [NFKD decomposition](https://huggingface.co/ETM-Network/jade-1.1/blob/1c58f45a5451b97beceedaebdd2c73c063392707/DETAILS.md). | Multiple preset styles, a different text encoder and acoustic model. | Shares the Supertonic 3 decoder. [Attribution](https://huggingface.co/ETM-Network/jade-1.1/blob/1c58f45a5451b97beceedaebdd2c73c063392707/ATTRIBUTION.md) and the model card indicate parliamentary and machine-transcribed source material. Check Slovenian intelligibility, formal register bias, possible source overlap and all use restrictions. |
| [Maya1 Slovenian](https://huggingface.co/texdata/Maya1-Slovenian-TTS/blob/b33a0579d624b40d829262e26b23a5ebbe9e9b9e/README.md) | Apache-2.0 adapter, rank 128 LoRA on [Maya1](https://huggingface.co/maya-research/maya1). Requires Slovenian IPA, [eSpeak NG](https://github.com/espeak-ng/espeak-ng#license-information) GPL-3.0-or-later and [SNAC](https://huggingface.co/hubertsiuzdak/snac_24khz) MIT. | A phoneme front end and different codec may expose errors hidden by grapheme systems. | ARTUR read speech and speaker-specific conditioning. Defer pending permission for a non-identifying preset strategy. Review base and adapter terms separately. Keep GPL components external. |

Future evaluation needs a named work order, an authorized engine and a
hash-verified TEXT_ACCEPTED partition. Keep all variants of a sentence in the
same partition. Use equal text and exposure budgets per arm, verify duration,
non-silence, clipping, normalized audio format, content fidelity and systematic
pronunciation errors, then review aggregate differences by engine. Keep real
gate references, real audio and speaker identity out of generation. Neither
synthetic accuracy nor model-card results justify a real-speech improvement
claim. No audio, generated corpus, model code or weights were loaded for this
screen. All runtime, audio quality and ASR checks remain unrun.

## Replay the metadata checks

Run the following using Python 3.12. Download only the pinned public text
and metadata files. No third-party model code is executed.

```python
import hashlib
import json
import unicodedata
from urllib.request import urlopen

sources = {
    "texdata/Gepard-Slovenian-TTS": "cd7666910de8bbbb7caf4417763571eb6f3988c5",
    "texdata/Maya1-Slovenian-TTS": "b33a0579d624b40d829262e26b23a5ebbe9e9b9e",
    "ETM-Network/jade-1.1": "1c58f45a5451b97beceedaebdd2c73c063392707",
    "OpenVoiceOS-Model-Exports/vits-sl_si-cv-graphemes": "e33298489ab50aa7c011137c301b8efc33b38f64"
}
paths = ["gepard_config.json", "adapter_config.json", "onnx/raw/config.json", "config.json"]
for (repo, revision), path in zip(sources.items(), paths, strict=True):
    print(repo)
    for name in ("README.md", path):
        with urlopen(f"https://huggingface.co/{repo}/raw/{revision}/{name}", timeout=30) as f:
            data = f.read()
        print(name, hashlib.sha256(data).hexdigest())
    cfg = json.loads(data)
    if "codec" in cfg:
        print(cfg["codec"]["codec_id"], cfg["codec"]["sample_rate"])
    if "peft_type" in cfg:
        print(cfg["base_model_name_or_path"], cfg["peft_type"], cfg["r"])
    if "vocab" in cfg:
        assert "sl" in cfg["languages"]
        assert set(unicodedata.normalize("NFKD", "čšž")) <= set(cfg["vocab"])
        print(len(cfg["voices"]), cfg["sample_rate"])
    if "phoneme_id_map" in cfg:
        assert cfg["lang_code"] == "sl-SI"
        print([cfg["phoneme_id_map"].get(c) for c in "čšžČŠŽ"])
        print(cfg["num_speakers"], cfg["audio"]["sample_rate"])
```

The Python checks passed for all four configurations. Compare SHA256 values
in the following order.

| Model | README.md | Config |
| --- | --- | --- |
| Gepard | `3f67d48ca44f207fbddae4dc84921e19909505b2c6f58bb76f6a88d0234cd4e4` | `f6171c11fe7b6943762e07833eb03ed8bc285c3997d620a2127bed31ffa21c9a` |
| Maya1 | `a294c109b0d58e4a7e297f3280e4cf92527e7abbdec7b0a0c4bf72de375a4479` | `14e6b12171620bf79a4a649c308a31c45c951a9c81741aaa3cdac15e510539c4` |
| Jade | `8cfcd6bd2526675cae015c7beb27063ecdc40ebddceb7bcac7b89b6038c4c266` | `f0d70fd7605b1eacda0adf4c76bfc753b90f43a4a7107890f7b2ec3e722b190a` |
| Coqui | `56b1c1a311b18ec57e243cf0c103ef85fbe3c928336034d171c60af1eb2325f7` | `e7db9b36293cff372c0f0b98423cbaf8f191de913b401bda7e100290eefebdbd` |
