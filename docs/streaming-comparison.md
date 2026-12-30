# Replaying the Slovenian streaming comparison

See [WO 0050](work-orders/0050-slovenian-streaming-comparison.md) and the
[pins](../configs/evaluation/streaming_comparison_v1.json). This is an evaluation
of fixed weights. No parameter updates, selected checkpoint, new ASR parent,
training seeds, language-model rescoring, early stopping or publication.

## Environment

Use a fresh private Linux checkout. Install the two editable Apache-2.0
[NVIDIA NeMo Speech](https://github.com/NVIDIA-NeMo/Speech) checkouts at
`cache_revision` in `.external/NeMo` and `unified_revision` in
`.external/Speech`. Unified needs the buffered script's explicit language
prompt. Keep its Lightning and Hydra versions isolated. NumPy 2.2.6 (BSD-3-Clause)
restores compatibility with the upstream use of `row_stack`. These pins
are local to this experiment. Transitive packages are not fully locked.

```bash
umask 077
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2
uv venv --python 3.12 --seed .venv
uv pip install --python .venv/bin/python -e . -e '.external/NeMo[asr]' \
  -r requirements/runtime-cu126.txt -c requirements/runtime-cu126-constraints.txt \
  --index-strategy unsafe-best-match
uv venv --python 3.12 --seed .venv-unified
uv pip install --python .venv-unified/bin/python -e . -e '.external/Speech[asr]' \
  -r requirements/runtime-cu126.txt --index-strategy unsafe-best-match
for v in .venv .venv-unified
do
  uv pip install --python "$v/bin/python" numpy==2.2.6
  uv pip check --python "$v/bin/python"
done
```

Obtain the three public checkpoints at the exact pinned revisions in
`models/checkpoints`. Follow the terms for
[Nemotron 3.5](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b),
[MediaAtlas](https://huggingface.co/texdata/nemotron-3.5-asr-streaming-slovenian)
and [Unified](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b).
MediaAtlas reports real ARTUR and Common Voice training. Its ARTUR-J overlap
is unknown, so it is an external comparator only. The optional fourth arm
requires the exact Experiment 0031 round 5 local artifact from PR #54.
The runner checks each file digest before model restoration.

## Private inputs and recovery

The canonical ARTUR-J files were recovered after starting the first two
320 ms comparisons. The original manifest SHA256 was
`66691acd85107cc095ce648acca1f14b5cf0fd25ce1c355399283d3e7ab9a763`.
All 256 WAV identities and all references matched. Use these original inputs
for canonical replay. Copy the original manifest, references and audio to
private local scratch space. Preserve the manifest bytes separately and
rewrite only the absolute WAV path in each row to point to its local copy.
The runner checks every WAV and reference against the committed certificates.
The same file can have different path-dependent manifest hashes on different
machines. The ordered content digest must remain identical.

## Early reconstruction diagnostic

Use the repository gate builder from the checkout root. Keep existing original
gates intact and use a fresh output location for reconstruction. Cache the
pinned FLEURS archives locally first if running offline. Never commit builder
outputs. The ARTUR reconstruction used Ubuntu 22.04 SoX
`14.4.2+git20190427-2+deb11u2ubuntu0.22.04.1`, external to project code.

```bash
build=(.venv/bin/python scripts/build_real_evaluation_gates.py)
HF_HUB_OFFLINE=1 "${build[@]}" --gate fleurs --metadata-root runs/rebuilt
"${build[@]}" --gate artur --include-optional-artur-audio --metadata-root runs/rebuilt
for root in runs/repeatable runs/repeatable2
do
  SOX_OPTS=-R "${build[@]}" --gate artur --include-optional-artur-audio \
    --output-root "$root" --metadata-root "$root"
  grep public_metadata_hash "$root/artur-j-public-gate-v1.metadata.json"
done
```

Both printed digests must match the pinned diagnostic digest. The two builds
can share verified archives and extracted source files. The default SoX
invocation gave different hashes even on repeated trims of one segment.
The repeated builds with `-R` matched each other. All 256 selections matched
the original recording, transcript hash, time bounds, duration, ID and reference
hash, but **zero** reconstructed audio hashes matched the canonical certificate.
This disqualifies both builds as original-gate evidence.

## Early 320 ms commands

Only the first base and MediaAtlas invocations used the diagnostic.
Keep the two base 320 ms processes separate to reproduce the timing boundaries.
Use the same checkout for both environments or set `PYTHONPATH=$PWD` and
`--runs` to an existing private runs directory when sharing the inputs.
Each output directory is write-once. Never reuse failed or partial output.

```bash
f=fleurs-sl-si-test-full-v2
a=artur-j-sox-repeatable-diagnostic
runner=scripts/compare_streaming_asr.py
.venv/bin/python "$runner" base 320 --gate "$f"
.venv/bin/python "$runner" base 320 --gate "$a"
.venv/bin/python "$runner" mediaatlas 320 --gate "$f" --gate "$a"
```

## Canonical replay

Use the unmodified FLEURS-v2 files and the recovered ARTUR-J files under
`$original/evaluation-gates`. The two FLEURS results above retain their
original process boundaries. For a fresh run without the diagnostic, pass
both original gates for all models instead and report the changed timings.

```bash
a=artur-j-public-gate-v1
f=fleurs-sl-si-test-full-v2
runner=scripts/compare_streaming_asr.py
for ms in 320 160 560 1120
do
  for model in base mediaatlas unified
  do
    py=.venv/bin/python
    if [ "$model" = unified ]
    then py=.venv-unified/bin/python
    fi
    set -- --gate "$f" --gate "$a"
    if [ "$ms" = 320 ] && [ "$model" != unified ]
    then set -- --gate "$a"
    fi
    "$py" "$runner" "$model" "$ms" --runs "$original" "$@"
  done
done
```

## Paired synthetic holdout

Use existing, accepted files only. Copy the two byte-exact manifests and
corresponding 16 kHz holdout directories under `$original/data-quality` with
the corpus-relative layout preserved. See the [Piper certificate](data-certificates/sl-corpus-v2-independent-synthetic-holdout-v1-audio.json)
and [Supertonic certificate](data-certificates/sl-corpus-v2-supertonic3-multivoice-audio-v1.json).
The diagnostic pairs the same 96 texts across Piper, F5 and M5. It checks
text hashes, utterance families, holdout roles and WAV identities. These are
engine and preset comparisons. No new synthesis or adaptation is involved.

```bash
for model in base mediaatlas unified
do
  py=.venv/bin/python
  if [ "$model" = unified ]
  then py=.venv-unified/bin/python
  fi
  "$py" scripts/compare_streaming_asr.py "$model" 320 --runs "$original" --synthetic-holdout
done
```

Only `aggregate.json` is suitable for export after inspection. Input manifests,
subprocess logs, per-utterance predictions and monitor files remain private.
WER and CER are percentages from corpus edit totals, with the original and
`sl-asr-normalization-v1` views. Nominal milliseconds denote the cache chunk
or buffered chunk plus right context. The two engines have different streaming
implementations. The wall clock covers a full NeMo subprocess including load
and output, excluding preflight and local scoring. RTF divides that time by
audio duration. Do not compare split-process and joint-process timing as pure
decode speed. GPU memory is sampled every 0.5 s, so short spikes can be missed.
